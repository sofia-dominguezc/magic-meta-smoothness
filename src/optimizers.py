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

from src.objective import (
    Vector, dot, dots, gram, normalized, pair_differences,
    power_iteration, scaled, stack, unstack,
)

Forward = Callable[[dict[str, Tensor], Tensor | None], tuple[Tensor, Tensor]]  # (params, example weights) -> (batch loss, outputs [B, C])
Grads = tuple[dict[str, Tensor], Tensor | None, Tensor | None]  # (grads, loss, outputs): no loss and outputs with saved gradients
StepOutput = tuple[dict[str, Tensor], Tensor | None, Tensor | None]  # (update = the step's direction: change of the params / -lr, loss, outputs)


def backward(next_state: "OptimState", d_next_state: "OptimState", inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """d_next_state -> d_inputs through the graph of `next_state` (kept)"""
    outputs, d_outputs = zip(*[(s, d) for s, d in zip(next_state, d_next_state) if s.requires_grad])  # (the others: constants of the step)
    return torch.autograd.grad(outputs, inputs, d_outputs, retain_graph=True, materialize_grads=True)


def grad_pullback(
    forward_fn: Forward, params: dict[str, Tensor], weights: Tensor, d_grads: dict[str, Tensor]
) -> tuple[dict[str, Tensor], Tensor]:
    """d_grads -> (d_params, d_weights) through the gradients of the loss `forward_fn(params, weights)[0]`, without a graph:
    the gradient of grads . d_grads, a jvp of the loss"""
    grads_dot = lambda p, w: jvp(lambda q: forward_fn(q, w)[0], (p,), (d_grads,))[1]
    return grad(grads_dot, argnums=(0, 1))(params, weights)


compiled_grad_pullback = torch.compile(grad_pullback)  # (module-level: one cache for every step's `forward_fn`)


class LossGrads(torch.autograd.Function):
    """The gradients of the loss `forward_fn(params, weights)[0]` to the params `names`, then the loss and outputs; `saved`: the
    gradients, known (then nothing else is returned). Differentiable in (params, weights) by `grad_pullback`: no loss graph is kept."""

    @staticmethod
    def forward(
        ctx, forward_fn: Forward, names: tuple[str, ...], saved: tuple[Tensor, ...] | None, compile: bool,
        weights: Tensor, *params: Tensor,
    ):
        ctx.forward_fn, ctx.names, ctx.compile = forward_fn, names, compile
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
        d_params, d_weights = pullback(ctx.forward_fn, dict(zip(ctx.names, params)), weights, d_grads)
        return None, None, None, None, d_weights, *d_params.values()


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
    FINAL_FRACTION: ClassVar[float] = 0.0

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

    params: dict[str, Tensor] = field(metadata={"kind": "group"})  # model parameters
    lr: LRSchedule
    wd: float = 0.0  # weight decay
    compile: bool = False  # torch.compile the backward of `LossGrads`
    stats: dict[str, Tensor] = aux()
    saved_grads: dict[str, Tensor] = aux()  # gradients of the step that returned this state, stacked over its points [P, *shape]

    def __post_init__(self):
        if isinstance(self.lr, dict):  # saved by `asdict`
            self.lr = LRSchedule(**self.lr)
        for f in fields(self):
            if f.metadata.get("init") is not None and not getattr(self, f.name):
                setattr(self, f.name, f.metadata["init"](self))

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if f.metadata.get("kind") == "group")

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
        aux_groups = [f.name for f in fields(self) if f.metadata.get("kind") == "aux"]
        new_state |= {name: tmap(lambda t: fn(t).detach(), getattr(self, name)) for name in aux_groups}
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
        saved = unstack(known.saved_grads)[0] if known is not None and known.saved_grads else None
        grads, loss, out = self._grads(forward_fn, self.params, weights, known is not None, saved)
        next_state, update = self._update(t, grads)
        return replace(next_state, saved_grads=tmap(lambda g: g.detach()[None], grads)), update, loss, out

    def _grads(
        self, forward_fn: Forward, params: Vector, weights: Tensor | None, differentiable: bool = False, saved: Vector | None = None
    ) -> Grads:
        """The loss gradients at `params`: plain autograd, or the `differentiable` function `LossGrads` (`saved`: their known value)"""
        if not differentiable:
            loss, out = forward_fn(params, weights)
            return torch.autograd.grad(loss, params), loss, out
        saved_grads = None if saved is None else tuple(saved.values())
        outputs = LossGrads.apply(forward_fn, tuple(params), saved_grads, self.compile, weights, *params.values())
        loss, out = outputs[len(params):] or (None, None)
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
class FastFlowState(OptimState):
    """Central flow on the top Hessian subspace from 2k + 1 gradients (at `p` and `p +- probe_i`), every eigenvalue capped at `2 / lr`.
    The probes are GD's oscillations: each step grows them as a GD step would, then projects them on the next top subspace.

    - Critical probes: the rows of `sigma` on the first k - 1 eigvecs, the principal axes of the oscillation covariance times their stds.
    - Spare probe: the last eigvec times `lr * |gradient|`, without force. It joins `sigma` once its curvature reaches the cap.
    - Next eigvecs: Gram-Schmidt of the H probe_i (one power iteration of the subspace).
    - Drop: once the smallest critical probe is below the edge and `DROP` times smaller than the largest, the last critical eigvec is the spare again.
    """

    SUBSTEPS: ClassVar[int] = 1  # the probes' rate becomes ALPHA / SUBSTEPS
    ALPHA: ClassVar[float] = 0.4  # probes <- (1 - 2 ALPHA) probes + ALPHA lr H probes; 1: GD's own oscillation, lr H - I
    DROP: ClassVar[float] = 31.6  # largest / smallest critical probe above which the smallest is the spare again

    # {name: [k, *shape]} orthonormal, the spare last; k = 1 at the start
    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))
    # {"sigma": [k - 1, k - 1]} the critical probes on the first k - 1 eigvecs, orthogonal, largest first
    sigma: dict[str, Tensor] = group(lambda state: {"sigma": next(iter(state.params.values())).new_zeros(0, 0)})

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, known: Self | None = None) -> tuple[Self, *StepOutput]:
        saved = unstack(known.saved_grads) if known is not None and known.saved_grads else None
        grads_at = lambda index, point: self._grads(forward_fn, point, weights, known is not None, saved and saved[index])
        grads, loss, out = grads_at(0, self.params)
        probes = self._probes(t, grads)
        point_grads = [grads] + [grads_at(index + 1, point)[0] for index, point in enumerate(self._pairs(probes))]
        next_state, update = self._points_update(t, probes, point_grads)
        return replace(next_state, saved_grads=tmap(torch.detach, stack(point_grads))), update, loss, out

    def _probes(self, t: int, grads: Vector) -> Tensor:
        """The probes on the eigvecs [k, k]: `sigma`, then the spare at `lr * |gradient|`"""
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)
        return torch.block_diag(self.sigma["sigma"], self.lr(t) * dot(reg_grads, reg_grads).sqrt())

    def _pairs(self, probes: Tensor) -> list[Vector]:
        """`p + probe_i`, `p - probe_i` for each probe"""
        shifted = lambda offset, sign: tmap(lambda p, o: p + sign * o, self.params, offset)
        offsets = tmap(lambda u: torch.tensordot(probes, u, 1), self.eigvecs)
        return [shifted(offset, sign) for offset in unstack(offsets) for sign in (1, -1)]

    def _points_update(self, t: int, probes: Tensor, point_grads: Sequence[Vector]) -> tuple[Self, Vector]:
        """(the state after step `t`, the update) with the gradients at `p` and at the pairs of `probes`"""
        lr = self.lr(t)
        H_probes, curvature_steps = pair_differences(point_grads)
        squared_norms = probes.square().sum(1)
        on_eigvecs = gram(H_probes, self.eigvecs)  # [k, k] H probe_i on the eigvecs
        curvatures = (probes * on_eigvecs).sum(1) / squared_norms  # along each probe

        next_eigvecs, sigma, variances = self._next_probes(lr, probes, H_probes, curvatures)
        direction = self._direction(point_grads[0], scaled(curvature_steps, 1 / squared_norms), variances)
        params = tmap(lambda p, d: p - lr / self.SUBSTEPS * d, self.params, direction)

        with torch.no_grad():
            off_eigvecs = (1 - on_eigvecs.square().sum(1) / dots(H_probes, H_probes)).clamp_min(0).sqrt()
            per_probe = {"sharpness": curvatures, "oscillation": squared_norms[:-1].sqrt(), "eig_residual": off_eigvecs}
            stats = {f"{name}/{i + 1}": value for name, values in per_probe.items() for i, value in enumerate(values.unbind())}
        next_state = replace(self, params=params, eigvecs=next_eigvecs, sigma={"sigma": sigma}, stats=stats)
        return next_state, direction

    def _next_probes(self, lr: float, probes: Tensor, H_probes: Vector, curvatures: Tensor) -> tuple[Vector, Tensor, Tensor]:
        """(the next eigvecs, the next `sigma`, the variances [k] of the grown critical probes, 0 for the spare)"""
        n_critical = len(probes) - 1
        joins = bool(lr * (curvatures[-1] + self.wd) >= 2)  # the spare is critical: it oscillates, one more eigvec is the spare
        next_eigvecs = power_iteration(H_probes, joins)
        n_next = n_critical + joins
        rate = self.ALPHA / self.SUBSTEPS
        kept = (1 - 2 * rate + rate * lr * self.wd) * probes @ gram(self.eigvecs, next_eigvecs)
        grown = (kept + rate * lr * gram(H_probes, next_eigvecs))[:n_next, :n_next]  # a GD step, on the next critical eigvecs
        _, stds, axes = torch.linalg.svd(grown)  # the same covariance, on its principal axes
        sigma = stds[:, None] * axes
        shrinks = n_critical > 1 and not joins and bool(lr * (curvatures[-2] + self.wd) < 2)  # the smallest critical probe
        if shrinks and bool(self.DROP * stds[-1] < stds[0]):  # the last critical eigvec is the spare again, the spare is dropped
            next_eigvecs = tmap(lambda rows: rows[:-1], next_eigvecs)
            sigma = sigma[:-1, :-1]
        return next_eigvecs, sigma, F.pad(grown[:n_critical].square().sum(1), (0, 1))

    def _direction(self, grads: Vector, curvature_grads: Vector, variances: Tensor) -> Vector:
        """Gradient + force of the oscillations, but only half on the critical eigvecs"""
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)
        direction = tmap(lambda g, C_grad: g + torch.tensordot(variances / 2, C_grad, 1), reg_grads, curvature_grads)
        critical = tmap(lambda u: u[:-1], self.eigvecs)  # at the edge, where Euler's step flips the sign
        return tmap(lambda d, u: d - torch.tensordot(dots(critical, direction) / 2, u, 1), direction, critical)

    @property
    def stability_threshold(self) -> float:
        return 2.0
