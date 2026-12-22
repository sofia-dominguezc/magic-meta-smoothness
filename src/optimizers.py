"""Optimizer states: the model parameters + the optimizer's tensors, and the step on them (`OptimState.step`, a pure function
of the state and the batch loss, so that MAGIC can differentiate through it), with the learning rate schedule."""

import math
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import Callable, ClassVar, Iterator, Iterable, Mapping, Self, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.func import grad, jvp
from torch.utils._pytree import tree_map as tmap

from src.sdcp import diagonal_sdcp
from src.vectors import (
    Vector, bordered, closest_axes, closest_rotation, debiased_ema, dot, dots, gram, mix, newton_along, normalized, oscillation_step,
    pair_differences, per_eig_stats, power_iteration, scaled, stack, unstack,
)

Forward = Callable[[dict[str, Tensor], Tensor | None], tuple[Tensor, Tensor]]  # (params, example weights) -> (batch loss, outputs [B, C])
Grads = tuple[dict[str, Tensor], Tensor | None, Tensor | None]  # (grads, loss, outputs): no loss and outputs with saved gradients
StepOutput = tuple[dict[str, Tensor], Tensor | None, Tensor | None]  # (update = the step's direction: change of the params / -lr, loss, outputs)


def backward(stepped: "OptimState", d_stepped: "OptimState", inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """d_stepped -> d_inputs through the graph of `stepped` (kept)"""
    outputs, d_outputs = zip(*[(s, d) for s, d in zip(stepped, d_stepped) if s.requires_grad])  # (the others: constants of the step)
    return torch.autograd.grad(outputs, inputs, d_outputs, retain_graph=True, materialize_grads=True)


def grad_pullback(
    forward_fn: Forward, params: dict[str, Tensor], weights: Tensor, d_grads: dict[str, Tensor], forward_mode: bool = True
) -> tuple[dict[str, Tensor], Tensor]:
    """d_grads -> (d_params, d_weights) through the gradients of the loss `forward_fn(params, weights)[0]`, without a graph:
    the gradient of grads . d_grads, as a jvp of the loss (`forward_mode`) or from its gradient"""
    if forward_mode:
        grads_dot = lambda p, w: jvp(lambda q: forward_fn(q, w)[0], (p,), (d_grads,))[1]
    else:
        grads_dot = lambda p, w: dot(grad(lambda q: forward_fn(q, w)[0])(p), d_grads)
    return grad(grads_dot, argnums=(0, 1))(params, weights)


compiled_grad_pullback = torch.compile(grad_pullback)  # (module-level: one cache for every step's `forward_fn`)


class LossGrads(torch.autograd.Function):
    """The gradients of the loss `forward_fn(params, weights)[0]` to the params `names`, then the loss and outputs; `saved`: the
    gradients, known (then nothing else is returned). Differentiable in (params, weights) by `grad_pullback`: no loss graph is kept."""

    @staticmethod
    def forward(
        ctx, forward_fn: Forward, names: tuple[str, ...], saved: tuple[Tensor, ...] | None, compile: bool, forward_mode: bool,
        weights: Tensor, *params: Tensor,
    ):
        ctx.forward_fn, ctx.names, ctx.compile, ctx.forward_mode = forward_fn, names, compile, forward_mode
        ctx.save_for_backward(weights, *params)
        if saved is not None:
            return tuple(g.clone() for g in saved)
        with torch.enable_grad():
            leaves = [p.detach().requires_grad_() for p in params]
            loss, out = forward_fn(dict(zip(names, leaves)), weights.detach())
            grads = torch.autograd.grad(loss, leaves)
        loss, out = loss.detach(), out.detach()
        ctx.mark_non_differentiable(loss, out)
        return *grads, loss, out

    @staticmethod
    def backward(ctx, *d_outputs: Tensor):
        weights, *params = (tensor.detach() for tensor in ctx.saved_tensors)
        pullback = compiled_grad_pullback if ctx.compile else grad_pullback
        d_grads = dict(zip(ctx.names, d_outputs))  # (the first outputs)
        d_params, d_weights = pullback(ctx.forward_fn, dict(zip(ctx.names, params)), weights, d_grads, ctx.forward_mode)
        return None, None, None, None, None, d_weights, *d_params.values()


def state_field(init: Callable[["OptimState"], dict] | None = None, *, kind: str | None = None):
    """A dict field filled by `init(state)` when empty; `kind`: "group" (differentiable tensors) or "aux" (detached tensors)"""
    return field(default_factory=dict, metadata={"init": init, "kind": kind})


group = partial(state_field, kind="group")
aux = partial(state_field, kind="aux")
zeros_like_params = lambda state: tmap(torch.zeros_like, state.params)


def random_like_params(state: "OptimState", n: int | None = None) -> dict[str, Tensor]:
    """Seeded N(0, 1) tensors like the params ([n, *shape] with `n`)"""
    g = torch.Generator().manual_seed(0)
    shape = lambda p: p.shape if n is None else (n, *p.shape)
    return {k: torch.randn(shape(p), generator=g, dtype=torch.float32).to(p.device, p.dtype) for k, p in state.params.items()}


@dataclass(frozen=True)
class LRSchedule:
    """The learning rate at step t (`schedule(t)`): linear warmup to `lr` over `warmup` steps, then
    - "constant": lr
    - "cosine": from lr at step `warmup` to FINAL_FRACTION * lr at step `n_steps`
    """

    lr: float
    kind: str = "constant"
    warmup: int = 0
    n_steps: int = 0
    FINAL_FRACTION: ClassVar[float] = 0.1

    def __call__(self, t: int) -> float:
        if t < self.warmup:
            return self.lr * (t + 1) / self.warmup
        if self.kind == "constant":
            return self.lr
        assert self.kind == "cosine", self.kind
        progress = min(1.0, (t - self.warmup) / max(1, self.n_steps - self.warmup))
        cos = (1 + math.cos(math.pi * progress)) / 2
        return self.lr * (self.FINAL_FRACTION + (1 - self.FINAL_FRACTION) * cos)


@dataclass(kw_only=True)
class OptimState:
    """All model + optimizer state tensors as dict[str, Tensor] fields: `group` fields are differentiable (MAGIC
    backpropagates through them), `aux` fields are carried detached (`stats`: the scalars a step logs)"""

    FORWARD_MODE: ClassVar[bool] = True  # the backward of `LossGrads` through a jvp of the loss (faster), not through its gradient

    params: dict[str, Tensor] = field(metadata={"kind": "group"})  # model parameters
    lr: LRSchedule
    wd: float = 0.0  # weight decay
    compile: bool = False  # torch.compile the backward of `LossGrads`
    stats: dict[str, Tensor] = aux()
    saved_grads: dict[str, Tensor] = aux()  # gradients of the step that returned this state, stacked over its points

    def __post_init__(self):
        if isinstance(self.lr, dict):  # saved by `asdict`
            self.lr = LRSchedule(**self.lr)
        for f in fields(self):
            if f.metadata.get("init") is not None and not getattr(self, f.name):
                setattr(self, f.name, f.metadata["init"](self))

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if f.metadata.get("kind") == "group")

    @property
    def aux_groups(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if f.metadata.get("kind") == "aux")

    def __iter__(self) -> Iterator[Tensor]:
        """All differentiable state tensors"""
        return (t for name in self.groups for t in getattr(self, name).values())

    def unflatten(self, tensors: Iterable[Tensor]) -> Self:
        """Inverse of iterating: a state like this one holding `tensors` instead"""
        it = iter(tensors)
        return replace(self, **{name: {k: next(it) for k in getattr(self, name)} for name in self.groups})

    def apply(self, fn: Callable[[Tensor], Tensor]) -> Self:
        """A copy of the state with each tensor replaced by `fn(tensor)` (the aux ones: detached)"""
        new_state = {name: tmap(fn, getattr(self, name)) for name in self.groups}
        new_state |= {name: tmap(lambda t: fn(t).detach(), getattr(self, name)) for name in self.aux_groups}
        return replace(self, **new_state)

    def cotangent(self, d_params: dict[str, Tensor]) -> Self:
        """An OptimState [#fns, ...] with `d_params` in the `params` field and zero elsewhere"""
        n_fns = len(next(iter(d_params.values())))
        zero_state = self.apply(lambda t: t.new_zeros(n_fns, *t.shape))
        return replace(zero_state, params=d_params)

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, known: Self | None = None) -> tuple[Self, *StepOutput]:
        """Step `t` on the loss `forward_fn(params, weights)` -> (next state, update, loss and outputs at `params`).
        `known`: the state this step returned before; the step is then differentiable in the state and `weights` (by its
        differentiable functions: no loss graph) and reuses the gradients `known` saved (then no loss and outputs)"""
        saved = unstack(known.saved_grads) if known is not None and known.saved_grads else None
        outputs = [
            self._grads(forward_fn, point, weights, known is not None, saved and saved[i])
            for i, point in enumerate(self._points(t))
        ]
        grads = [point_grads for point_grads, _, _ in outputs]
        stepped, update = self._points_update(t, grads)
        return replace(stepped, saved_grads=tmap(torch.detach, stack(grads))), update, *outputs[0][1:]

    def _points(self, t: int) -> list[Vector]:
        """Where the step takes the loss gradient: `params` first"""
        return [self.params]

    def _points_update(self, t: int, point_grads: Sequence[Vector]) -> tuple[Self, Vector]:
        """(the state after step `t` with the gradients at each point, the update)"""
        return self._update(t, point_grads[0])

    def _grads(
        self, forward_fn: Forward, params: Vector, weights: Tensor | None, differentiable: bool = False, saved: Vector | None = None
    ) -> Grads:
        """The loss gradients at `params`: plain autograd, or the `differentiable` function `LossGrads` (`saved`: their known value)"""
        if not differentiable:
            loss, out = forward_fn(params, weights)
            return torch.autograd.grad(loss, params), loss, out
        saved_grads = None if saved is None else tuple(saved.values())
        config = (forward_fn, tuple(params), saved_grads, self.compile, self.FORWARD_MODE)
        outputs = LossGrads.apply(*config, weights, *params.values())
        loss, out = outputs[len(params) :] or (None, None)
        return dict(zip(params, outputs)), loss, out

    def _update(self, t: int, grads: dict[str, Tensor]) -> tuple[Self, dict[str, Tensor]]:
        """(the state after step `t` with the gradients `grads`, the update)"""
        raise NotImplementedError

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """Per-element step size P. The update is P * grad"""
        return {k: self.lr(t) for k in self.params}

    @property
    def stability_threshold(self) -> float:
        """The EoS condition is `max_eig(sqrt(P) H sqrt(P)) = stability_threshold`"""
        raise NotImplementedError


@dataclass(kw_only=True)
class SGDState(OptimState):
    def _update(self, t: int, grads: dict[str, Tensor]) -> tuple[Self, dict[str, Tensor]]:
        lr = self.lr(t)
        update = tmap(lambda p, g: g + self.wd * p, self.params, grads)
        return replace(self, params=tmap(lambda p, u: p - lr * u, self.params, update)), update

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class MomentumState(SGDState):
    """SGD along the EMA of the gradients (not debiased)"""

    MOMENTUM: ClassVar[float] = 0.9

    buffer: dict[str, Tensor] = group(zeros_like_params)

    def _update(self, t: int, grads: dict[str, Tensor]) -> tuple[Self, dict[str, Tensor]]:
        lr, decay = self.lr(t), self.MOMENTUM
        buffer = tmap(lambda buf, g, p: decay * buf + (1 - decay) * (g + self.wd * p), self.buffer, grads, self.params)
        params = tmap(lambda p, buf: p - lr * buf, self.params, buffer)
        return replace(self, params=params, buffer=buffer), buffer

    @property
    def stability_threshold(self) -> float:
        return 2 * (1 + self.MOMENTUM) / (1 - self.MOMENTUM)


@dataclass(kw_only=True)
class AdamState(OptimState):
    """Adam as in torch.optim.Adam (L2 weight decay), with the μP learning rates `lrs`."""

    BETAS: ClassVar[tuple[float, float]] = (0.9, 0.95)

    lr_mults: dict[str, float] = state_field(lambda state: {k: p.numel() ** -0.5 for k, p in state.params.items()})  # μP
    eps: float = 1e-8
    first_moment: dict[str, Tensor] = group(zeros_like_params)
    second_moment: dict[str, Tensor] = group(zeros_like_params)

    def _step_sizes(self, second_moment: dict[str, Tensor], t: int) -> dict[str, Tensor]:
        """Per-element step size of step t (the (t + 1)-th, for the bias correction)"""
        beta1, beta2, n_steps, lr = *self.BETAS, t + 1, self.lr(t)
        return {
            k: lr * self.lr_mults[k] / (1 - beta1**n_steps) / ((v / (1 - beta2**n_steps)).sqrt() + self.eps)
            for k, v in second_moment.items()
        }

    def _update(self, t: int, grads: dict[str, Tensor]) -> tuple[Self, dict[str, Tensor]]:
        beta1, beta2, lr = *self.BETAS, self.lr(t)
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        first_moment = tmap(lambda m, g: beta1 * m + (1 - beta1) * g, self.first_moment, reg_grads)
        second_moment = tmap(lambda v, g: beta2 * v + (1 - beta2) * g * g, self.second_moment, reg_grads)
        step_sizes = self._step_sizes(second_moment, t)
        update = tmap(lambda m, size: size / lr * m, first_moment, step_sizes)
        params = tmap(lambda p, u: p - lr * u, self.params, update)
        return replace(self, params=params, first_moment=first_moment, second_moment=second_moment), update

    def precond(self, t: int) -> dict[str, Tensor]:
        return self._step_sizes(self.second_moment, t)

    @property
    def stability_threshold(self) -> float:
        """Cohen et al. 2022, "Adaptive gradient methods at the edge of stability" """
        return 2 * (1 + self.BETAS[0]) / (1 - self.BETAS[0])


@dataclass(kw_only=True)
class PointsState(OptimState):
    """A flow by finite differences: gradients at `params` and at pairs of points around it"""

    def _pairs(self, offsets: Vector) -> list[Vector]:
        """`p`, then `p + o_i`, `p - o_i` for each of the stacked offsets"""
        shifted = lambda offset, sign: tmap(lambda p, o: p + sign * o, self.params, offset)
        return [self.params] + [shifted(offset, sign) for offset in unstack(offsets) for sign in (1, -1)]


@dataclass(kw_only=True)
class StaggeredFlowState(PointsState):
    """Central flow on k tracked eigvecs u_i from 2k + 1 gradients (at `p` and `p +- o_i u_i`), no higher derivatives.
    The offset o_i = the last oscillation std along u_i, at least the floor `BETA * lr * |last update|`.
    Eigenvalue i is capped at `2 (1 - GAP i) / lr`, so the oscillation covariance is diagonal on the eigvecs.
    One more eigvec is tracked once the last one oscillates."""

    BETA: ClassVar[float] = 0.5  # floor of the probe offsets: BETA * lr * |update|
    INITIAL_OFFSET: ClassVar[float] = 1e-2
    GAP: ClassVar[float] = 0.05  # between eigs
    EMA: ClassVar[float] = 0.9  # of the curvature gradients (0: off)

    # {name: [k, *shape]} orthonormal, k = 1 at the start
    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))
    # {"sigma": [k]} oscillation std along each eigvec
    sigma: dict[str, Tensor] = group(lambda state: {"sigma": next(iter(state.params.values())).new_zeros(1)})
    # {"floor": []} the smallest probe offset
    floor: dict[str, Tensor] = group(lambda state: {"floor": next(iter(state.params.values())).new_tensor(state.INITIAL_OFFSET)})
    # {name: [k, *shape]} weighted sums of the d(u_i^T H u_i)/d(params) (`debiased_ema`)
    curvature_ema: dict[str, Tensor] = group(lambda state: tmap(lambda p: p.new_zeros(0, *p.shape), state.params))
    # {"weight": [k]} total weight of each sum
    ema_weight: dict[str, Tensor] = aux(lambda state: {"weight": next(iter(state.params.values())).new_zeros(0)})

    def _offsets(self) -> Tensor:
        """The probe offset along each eigvec [k]"""
        return torch.maximum(self.sigma["sigma"], self.floor["floor"])

    def _points(self, t: int) -> list[Vector]:
        return self._pairs(scaled(self.eigvecs, self._offsets()))

    def _variances(self, t: int, curvatures: Tensor, curvature_grads: Vector, reg_grads: Vector) -> Tensor:
        """The oscillation variance along each eigvec [k]: keeps each curvature under its cap after the step"""
        lr = self.lr(t)
        staggering = 1 - self.GAP * torch.arange(len(curvatures), device=curvatures.device, dtype=curvatures.dtype)
        caps = 2 / lr * staggering - self.wd
        drift = dots(curvature_grads, reg_grads)  # of each curvature along the gradient step
        return diagonal_sdcp(caps - (curvatures - lr * drift), lr / 2 * gram(curvature_grads, curvature_grads))

    def _points_update(self, t: int, point_grads: Sequence[Vector]) -> tuple[Self, Vector]:
        lr = self.lr(t)
        H_offsets, curvature_steps = pair_differences(point_grads)
        offsets = self._offsets()
        H_eigvecs = scaled(H_offsets, 1 / offsets)
        curvatures = dots(self.eigvecs, H_eigvecs)  # [k] u_i^T H u_i
        curvature_grads = scaled(curvature_steps, 1 / offsets**2)  # d(u_i^T H u_i)/d(params)
        curvature_ema, weight = self.curvature_ema, self.ema_weight["weight"]
        if self.EMA:
            curvature_grads, curvature_ema, weight = debiased_ema(self.EMA, curvature_ema, weight, curvature_grads)

        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, point_grads[0])
        variances = self._variances(t, curvatures, curvature_grads, reg_grads)
        direction = oscillation_step(reg_grads, variances, curvature_grads)
        direction = newton_along(direction, self.eigvecs, lr * (curvatures + self.wd))
        params = tmap(lambda p, d: p - lr * d, self.params, direction)

        joins = bool(variances[-1] > 0)  # the last one oscillates: one more eigvec (the step's only CPU sync)
        sigmas = variances.clamp_min(1e-30).sqrt()  # (clamp: sqrt differentiable at 0)
        with torch.no_grad():
            alignment = curvatures / dots(H_eigvecs, H_eigvecs).sqrt()
            stats = per_eig_stats(sharpness=curvatures, oscillation=variances.sqrt(), eig_percentage=alignment)
        stepped = replace(
            self, params=params, eigvecs=power_iteration(H_eigvecs, joins),
            sigma={"sigma": F.pad(sigmas, (0, int(joins)))},
            floor={"floor": self.BETA * lr * dot(direction, direction).sqrt()},
            curvature_ema=curvature_ema, ema_weight={"weight": weight}, stats=stats,
        )
        return stepped, direction

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class FastFlowState(PointsState):
    """The Staggered Flow with every eigenvalue capped at `2 / lr` and no solve: k tracked eigvecs, 2k + 1 gradients at `p` and
    `p +- sigma_i v_i`. v_i = the axes of the oscillation covariance on the eigvecs, sigma_i^2 = its last variances (floored).
    The covariance takes one gradient step on the SDCP objective per step, with this step's curvature on the axes: each
    variance against its distance to the cap, the axes turn by the curvature between them. The last axis is a spare: in the
    covariance, out of the update."""

    EMA: ClassVar[float] = 0.9  # of the curvature gradients
    ALPHA: ClassVar[float] = 0.25  # the covariance's gradient step is preconditioned by ALPHA * lr * covariance
    BETA: ClassVar[float] = 0.5  # floor of the probe offsets: BETA * lr * |update|
    EIG_ENTRY: ClassVar[float] = 1.9  # the spare oscillates (one more eigvec is tracked) once lr * the smallest curvature reaches it
    INITIAL_OFFSET: ClassVar[float] = 1e-2

    # {name: [k, *shape]} orthonormal, k = 1 at the start
    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))
    # {"offsets": [k, k]} the offset of each probe pair on the eigvecs: rows sigma_i v_i, orthogonal
    offsets: dict[str, Tensor] = group(
        lambda state: {"offsets": next(iter(state.params.values())).new_full((1, 1), state.INITIAL_OFFSET)}
    )
    # {name: [k, *shape]} weighted sums of the d(v_i^T H v_i)/d(params) (`debiased_ema`)
    curvature_ema: dict[str, Tensor] = group(lambda state: tmap(lambda p: p.new_zeros(0, *p.shape), state.params))
    # {"weight": [k]} total weight of each sum
    ema_weight: dict[str, Tensor] = aux(lambda state: {"weight": next(iter(state.params.values())).new_zeros(0)})

    @property
    def n_eigs(self) -> int:
        return len(self.offsets["offsets"])

    def _points(self, t: int) -> list[Vector]:
        return self._pairs(mix(self.offsets["offsets"], self.eigvecs))

    def _axes(self) -> tuple[Tensor, Tensor]:
        """(the last variance along each axis [k], the axes on the eigvecs [k, k]: rows v_i)"""
        offsets = self.offsets["offsets"]
        variances = offsets.square().sum(1)
        return variances, offsets / variances.sqrt()[:, None]

    def _curvatures(self, point_grads: Sequence[Vector]) -> tuple[Vector, Tensor, Vector]:
        """From the probes: (the stacked H u_i, the Ritz matrix u_i^T H u_j [k, k], the stacked d(v_i^T H v_i)/d(params))"""
        H_offsets, curvature_steps = pair_differences(point_grads)
        H_eigvecs = mix(torch.linalg.inv_ex(self.offsets["offsets"]).inverse, H_offsets)
        ritz = gram(self.eigvecs, H_eigvecs)
        return H_eigvecs, (ritz + ritz.T) / 2, scaled(curvature_steps, 1 / self._axes()[0])

    def _turned(self, t: int, sdcp_grad: Tensor) -> tuple[Tensor, Tensor]:
        """A gradient step on the SDCP objective of the covariance on the axes (diagonal; the spare at its floor): (its
        eigenvalues [k], its eigenvectors on the eigvecs as rows [k, k], each matched to the closest axis).
        The turn keeps the axes along the eigenvectors of the curvature, the spare too."""
        variances, on_eigvecs = self._axes()
        scaled_grad = variances[:, None] * sdcp_grad
        covariance = torch.diag(variances) - self.ALPHA * self.lr(t) / 2 * (scaled_grad + scaled_grad.T)
        next_variances, turned = torch.linalg.eigh(covariance)
        order = closest_axes(turned)
        return next_variances[order], turned.T[order] @ on_eigvecs

    def _next_offsets(self, t: int, sdcp_grad: Tensor, floor: Tensor, next_eigvecs: Vector) -> Tensor:
        """The next probe offsets [k, k]: the turned axes times their stds (at least `floor`), on the next eigvecs"""
        k = self.n_eigs
        next_variances, next_axes = self._turned(t, sdcp_grad)
        next_sigmas = torch.maximum(next_variances.clamp_min(1e-30).sqrt(), floor)  # (clamp: sqrt differentiable at 0)
        transport = closest_rotation(gram(next_eigvecs, self.eigvecs)[:k, :k])
        return next_sigmas[:, None] * next_axes @ transport.T

    def _points_update(self, t: int, point_grads: Sequence[Vector]) -> tuple[Self, Vector]:
        lr = self.lr(t)
        last_variances, on_eigvecs = self._axes()
        axes = mix(on_eigvecs, self.eigvecs)
        H_eigvecs, ritz, step_grads = self._curvatures(point_grads)
        curvature = on_eigvecs @ ritz @ on_eigvecs.T  # v_i^T H v_j
        ema = debiased_ema(self.EMA, self.curvature_ema, self.ema_weight["weight"], step_grads)
        curvature_grads, curvature_ema, weight = ema

        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, point_grads[0])
        cap = torch.full_like(last_variances, 2 / lr - self.wd)
        sdcp_grad = torch.diag(cap) - curvature  # [k, k] of the SDCP objective, with this step's curvature (not the next one)
        variances = (last_variances * (1 - self.ALPHA * lr * sdcp_grad.diagonal())).clamp_min(0)  # one gradient step each
        variances = F.pad(variances[:-1], (0, 1))  # the spare: no force
        direction = oscillation_step(reg_grads, variances, curvature_grads)
        direction = newton_along(direction, axes, lr * (curvature.diagonal() + self.wd))
        params = tmap(lambda p, d: p - lr * d, self.params, direction)

        # the smallest curvature on the eigvecs near the cap: the spare starts to oscillate, one more eigvec is the spare
        joins = bool(lr * (torch.linalg.eigvalsh(ritz)[0] + self.wd) >= self.EIG_ENTRY)
        next_eigvecs = power_iteration(H_eigvecs, joins)
        floor = self.BETA * lr * dot(direction, direction).sqrt()
        next_offsets = self._next_offsets(t, sdcp_grad, floor, next_eigvecs)
        stats = self._stats(t, ritz, H_eigvecs, curvature, variances, next_offsets)
        stats |= self._force_norms(variances, step=step_grads, used=curvature_grads)
        stepped = replace(
            self, params=params, eigvecs=next_eigvecs,
            offsets={"offsets": bordered(next_offsets, floor) if joins else next_offsets},
            curvature_ema=curvature_ema, ema_weight={"weight": weight}, stats=stats,
        )
        return stepped, direction

    @torch.no_grad()
    def _stats(
        self, t: int, ritz: Tensor, H_eigvecs: Vector, curvature: Tensor, variances: Tensor, next_offsets: Tensor
    ) -> dict[str, Tensor]:
        """Per axis i (the last: the spare): "sharpness" = its curvature, "oscillation", "probe" = its next offset, "cap_excess" =
        (its curvature - the cap) / (2 / lr). Per eigvec: "ritz" = the eigenvalues on the eigvecs, largest
        first; "eig_residual" = the part of H u_i off the eigvecs"""
        residuals = tmap(lambda H_u, u: H_u - torch.tensordot(ritz, u, 1), H_eigvecs, self.eigvecs)
        return per_eig_stats(
            sharpness=curvature.diagonal(), oscillation=variances.sqrt(), probe=next_offsets.norm(dim=1),
            cap_excess=(curvature.diagonal() + self.wd) * self.lr(t) / 2 - 1, ritz=torch.linalg.eigvalsh(ritz).flip(0),
            eig_residual=(dots(residuals, residuals) / dots(H_eigvecs, H_eigvecs)).sqrt(),
        )

    @staticmethod
    @torch.no_grad()
    def _force_norms(variances: Tensor, **curvature_grads: Vector) -> dict[str, Tensor]:
        """ "force_norm/<name>" = |sum_i variance_i / 2 * d(curvature_i)/d(params)| with each set of curvature gradients"""
        forces = {name: mix(variances[None] / 2, C_grads) for name, C_grads in curvature_grads.items()}
        return {f"force_norm/{name}": dot(force, force).sqrt() for name, force in forces.items()}

    @property
    def stability_threshold(self) -> float:
        return 2.0
