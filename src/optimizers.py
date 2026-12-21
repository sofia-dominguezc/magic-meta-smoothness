"""Optimizer states: the model parameters + the optimizer's tensors, and the step on them (`OptimState.step`, a pure function
of the state and the batch loss, so that MAGIC can differentiate through it), with the learning rate schedule."""

import math
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import Callable, ClassVar, Iterator, Iterable, Mapping, Self, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.func import grad, jvp, vmap
from torch.utils._pytree import tree_map as tmap

from src.sdcp import diagonal_sdcp, floor_factor, sqrt_clamp

Forward = Callable[[dict[str, Tensor], Tensor | None], tuple[Tensor, Tensor]]  # (params, example weights) -> (batch loss, outputs [B, C])
StepOutput = tuple[dict[str, Tensor], Tensor, Tensor]  # (grads, loss, outputs)
Pullback = Callable[["OptimState"], tuple["OptimState", Tensor]]  # d_next_state -> (d_state, d_weights)


def dot(a: Mapping[str, Tensor], b: Mapping[str, Tensor]) -> Tensor:
    """<a, b> over all the tensors"""
    return sum((a[k] * b[k]).sum() for k in a)


def normalized(vector: dict[str, Tensor]) -> dict[str, Tensor]:
    norm = dot(vector, vector).sqrt()
    return tmap(lambda v: v / norm, vector)


def gram_schmidt(vectors: Sequence[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    basis: list[dict[str, Tensor]] = []
    for vector in vectors:
        for previous in basis:
            overlap = dot(previous, vector)
            vector = tmap(lambda v, u: v - overlap * u, vector, previous)
        basis.append(normalized(vector))
    return basis


def newton_along(direction: dict[str, Tensor], eigvecs: Sequence[dict[str, Tensor]], decays: Tensor) -> dict[str, Tensor]:
    """`direction` with its component along each eigvec scaled by `1 / max(decay, 1)` (`decays` [k] = step size * curvature):
    a step along it is the Newton step there, never longer than Euler's"""
    for eigvec, decay in zip(eigvecs, decays):
        correction = (1 / decay.clamp_min(1) - 1) * dot(eigvec, direction)
        direction = tmap(lambda d, u: d + correction * u, direction, eigvec)
    return direction


def eig_residual(eigvec: dict[str, Tensor], H_eigvec: dict[str, Tensor]) -> Tensor:
    """|H u - (u^T H u) u| / |H u|: the sine of the angle between u and H u"""
    curvature = dot(eigvec, H_eigvec)
    residual = tmap(lambda H_u, u: H_u - curvature * u, H_eigvec, eigvec)
    return (dot(residual, residual) / dot(H_eigvec, H_eigvec)).sqrt()


def stack(vectors: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """[{name: [*shape]}] -> {name: [k, *shape]}"""
    return tmap(lambda *v: torch.stack(v), *vectors)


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


def points_grad_pullback(
    forward_fn: Forward, points: dict[str, Tensor], weights: Tensor, d_grads: dict[str, Tensor], forward_mode: bool = True
) -> tuple[dict[str, Tensor], Tensor]:
    """`grad_pullback` at each of the stacked `points` {name: [P, *shape]}: (d_points, d_weights summed over the points)"""
    d_points, d_weights = vmap(lambda point, d: grad_pullback(forward_fn, point, weights, d, forward_mode))(points, d_grads)
    return d_points, d_weights.sum(0)


COMPILED = {fn: torch.compile(fn) for fn in (grad_pullback, points_grad_pullback)}  # (module-level: one cache for every step's `forward_fn`)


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

    FORWARD_MODE: ClassVar[bool] = True  # the second backward of `vjp` through a jvp of the loss (faster), not through its gradient

    params: dict[str, Tensor] = field(metadata={"kind": "group"})  # model parameters
    lr: LRSchedule
    wd: float = 0.0  # weight decay
    compile: bool = False  # torch.compile the second backward of `vjp`
    stats: dict[str, Tensor] = aux()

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

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """Step `t` on the loss `forward_fn(params, weights)`. `create_graph`: make the step differentiable"""
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=create_graph)
        return self._update(t, grads), grads, loss, out

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        """The state after step `t` with the gradients `grads`"""
        raise NotImplementedError

    def vjp(self, t: int, forward_fn: Forward, weights: Tensor, next_state: "OptimState | None" = None) -> Pullback:
        """The pullback of `step` at this state and `weights`: d_next_state -> (d_state, d_weights), one cotangent at a time.
        `next_state` = what `step` returned (detached), if known"""
        grads = torch.autograd.grad(forward_fn(self.params, weights)[0], self.params)
        grads = tmap(lambda g: g.detach().requires_grad_(), grads)
        return self._grads_pullback(self._update(t, grads), forward_fn, weights, [self.params], [grads])

    def _grads_pullback(
        self, stepped: "OptimState", forward_fn: Forward, weights: Tensor, points: Sequence[dict[str, Tensor]], point_grads: Sequence[dict[str, Tensor]]
    ) -> Pullback:
        """The pullback of a step that uses the loss only through `point_grads` (leaves of `stepped`) = its gradients at `points`
        (attached to the state): through `stepped` to each d_grads, then `grad_pullback` at each point (no loss graph kept)"""
        inputs = [*self, weights]
        grad_leaves = [g for grads in point_grads for g in grads.values()]
        detached_points = [tmap(Tensor.detach, point) for point in points]

        def pullback(d_stepped: OptimState) -> tuple[OptimState, Tensor]:
            d_inputs_and_grads = backward(stepped, d_stepped, [*inputs, *grad_leaves])
            d_inputs, d_grads = d_inputs_and_grads[: len(inputs)], iter(d_inputs_and_grads[len(inputs) :])
            d_point_grads = [{name: next(d_grads) for name in grads} for grads in point_grads]
            d_points, d_weights = self._points_grad_pullback(forward_fn, detached_points, weights.detach(), d_point_grads)
            through_points = torch.autograd.grad(
                [p for point in points for p in point.values()], inputs, [d for d_point in d_points for d in d_point.values()],
                retain_graph=True, materialize_grads=True,
            )
            d_inputs = [d + d_point for d, d_point in zip(d_inputs, through_points)]
            return self.unflatten(d_inputs[:-1]), d_inputs[-1] + d_weights

        return pullback

    def _points_grad_pullback(
        self, forward_fn: Forward, points: Sequence[dict[str, Tensor]], weights: Tensor, d_grads: Sequence[dict[str, Tensor]]
    ) -> tuple[list[dict[str, Tensor]], Tensor]:
        """`grad_pullback` at each point: (d_points, d_weights summed over the points)"""
        fn = COMPILED[grad_pullback] if self.compile else grad_pullback
        d_points, d_weights = zip(*(fn(forward_fn, point, weights, d, self.FORWARD_MODE) for point, d in zip(points, d_grads)))
        return list(d_points), sum(d_weights)

    def _pullback(self, stepped: "OptimState", weights: Tensor) -> Pullback:
        def pullback(d_stepped: OptimState) -> tuple[OptimState, Tensor]:
            *d_state, d_weights = backward(stepped, d_stepped, [*self, weights])
            return self.unflatten(d_state), d_weights

        return pullback

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """Per-element step size P. The update is P * grad"""
        return {k: self.lr(t) for k in self.params}

    @property
    def stability_threshold(self) -> float:
        """The EoS condition is `max_eig(sqrt(P) H sqrt(P)) = stability_threshold`"""
        raise NotImplementedError


@dataclass(kw_only=True)
class SGDState(OptimState):
    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        lr = self.lr(t)
        return replace(self, params=tmap(lambda p, g: p - lr * (g + self.wd * p), self.params, grads))

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class SGDMomentumState(SGDState):
    MOMENTUM: ClassVar[float] = 0.9

    buffer: dict[str, Tensor] = group(zeros_like_params)

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        buffer = tmap(lambda buf, g, p: self.MOMENTUM * buf + g + self.wd * p, self.buffer, grads, self.params)
        params = tmap(lambda p, buf: p - self.lr(t) * buf, self.params, buffer)
        return replace(self, params=params, buffer=buffer)

    @property
    def stability_threshold(self) -> float:
        return 2 * (1 + self.MOMENTUM)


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

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        beta1, beta2 = self.BETAS
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        first_moment = tmap(lambda m, g: beta1 * m + (1 - beta1) * g, self.first_moment, reg_grads)
        second_moment = tmap(lambda v, g: beta2 * v + (1 - beta2) * g * g, self.second_moment, reg_grads)
        step_sizes = self._step_sizes(second_moment, t)
        params = tmap(lambda p, m, size: p - size * m, self.params, first_moment, step_sizes)
        return replace(self, params=params, first_moment=first_moment, second_moment=second_moment)

    def precond(self, t: int) -> dict[str, Tensor]:
        return self._step_sizes(self.second_moment, t)

    @property
    def stability_threshold(self) -> float:
        """Cohen et al. 2022, "Adaptive gradient methods at the edge of stability" """
        return 2 * (1 + self.BETAS[0]) / (1 - self.BETAS[0])


@dataclass(kw_only=True)
class AntiMomentumState(SGDState):
    MOMENTUM: ClassVar[float] = 0.9

    buffer: dict[str, Tensor] = group(zeros_like_params)

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        buffer = tmap(lambda g, buf: self.MOMENTUM * -buf + (1 - self.MOMENTUM) * g, grads, self.buffer)
        params = tmap(lambda p, g, buf: p - self.lr(t) * (g - 0.5 * buf), self.params, grads, buffer)
        return replace(self, params=params, buffer=buffer)


def points_forward(forward_fn: Forward, points: dict[str, Tensor], weights: Tensor | None) -> tuple[Tensor, Tensor]:
    """`forward_fn` at each of the stacked `points` {name: [P, *shape]}: (losses [P], outputs [P, B, C])"""
    return vmap(lambda point: forward_fn(point, weights))(points)


compiled_points_forward = torch.compile(points_forward)  # (module-level: one cache for every step's `forward_fn`)


def grads_and_hvp(forward_fn: Forward, params: dict[str, Tensor], weights: Tensor | None, vector: dict[str, Tensor]) -> tuple[StepOutput, dict[str, Tensor]]:
    """(grads, loss, outputs) at `params` and the Hessian times `vector`, forward over reverse"""
    def loss_fn(point):
        loss, out = forward_fn(point, weights)
        return loss, (loss, out)

    def grads_fn(point):
        grads, (loss, out) = grad(loss_fn, has_aux=True)(point)
        return grads, (grads, loss, out)

    _, hvp, outputs = jvp(grads_fn, (params,), (vector,), has_aux=True)
    return outputs, hvp


compiled_grads_and_hvp = torch.compile(grads_and_hvp)  # (module-level: one cache for every step's `forward_fn`)


@dataclass(kw_only=True)
class PointsState(OptimState):
    """A step that uses the loss only through its gradients at `_points(t)`; `vjp` reads the gradients `step` stored and keeps no loss graph"""

    VMAPPED: ClassVar[bool] = False

    point_grads: dict[str, Tensor] = aux()  # gradients of the step that returned this state {name: [P, *shape]}

    def _points(self, t: int) -> list[dict[str, Tensor]]:
        raise NotImplementedError

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        """The state after step `t` with the gradients at each point"""
        raise NotImplementedError

    def _reported(self, outputs: Sequence[StepOutput]) -> StepOutput:
        """The (grads, loss, outputs) `step` returns: those at the first point"""
        return outputs[0]

    def _point_outputs(self, t: int, forward_fn: Forward, weights: Tensor | None, create_graph: bool = False) -> Iterator[StepOutput]:
        """(grads, loss, outputs) at each point"""
        if not self.VMAPPED:
            for point in self._points(t):
                loss, out = forward_fn(point, weights)
                yield torch.autograd.grad(loss, self.params, create_graph=create_graph), loss, out
            return
        points = stack(self._points(t))
        forward = compiled_points_forward if self.compile and not create_graph else points_forward  # (no double backward when compiled)
        losses, outs = forward(forward_fn, points, weights)
        grads = torch.autograd.grad(losses.sum(), points, create_graph=create_graph)  # each loss depends on its point only
        for i, (loss, out) in enumerate(zip(losses, outs)):
            yield {name: g[i] for name, g in grads.items()}, loss, out

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        outputs = list(self._point_outputs(t, forward_fn, weights, create_graph))
        grads = [point_grads for point_grads, _, _ in outputs]
        return replace(self._points_update(t, grads), point_grads=tmap(torch.detach, stack(grads))), *self._reported(outputs)

    def vjp(self, t: int, forward_fn: Forward, weights: Tensor, next_state: OptimState | None = None) -> Pullback:
        stored = next_state.point_grads if next_state is not None else {}
        if stored:
            grads = [{name: g[i] for name, g in stored.items()} for i in range(len(next(iter(stored.values()))))]
        else:
            grads = [g for g, _, _ in self._point_outputs(t, forward_fn, weights)]
        grads = [tmap(lambda g: g.detach().requires_grad_(), g) for g in grads]
        return self._grads_pullback(self._points_update(t, grads), forward_fn, weights, self._points(t), grads)

    def _points_grad_pullback(
        self, forward_fn: Forward, points: Sequence[dict[str, Tensor]], weights: Tensor, d_grads: Sequence[dict[str, Tensor]]
    ) -> tuple[list[dict[str, Tensor]], Tensor]:
        if not self.VMAPPED:
            return super()._points_grad_pullback(forward_fn, points, weights, d_grads)
        fn = COMPILED[points_grad_pullback] if self.compile else points_grad_pullback
        d_points, d_weights = fn(forward_fn, stack(points), weights, stack(d_grads), self.FORWARD_MODE)
        return [{name: d[i] for name, d in d_points.items()} for i in range(len(points))], d_weights


@dataclass(kw_only=True)
class StaggeredFlowState(PointsState):
    """Central flow on tracked eigenvectors u_i from `2k + 1` gradients (at `p` and `p +- EPS u_i`), no higher derivatives. Eigenvalue i is
    capped at `2 (1 - GAP i) / lr`, so the oscillation covariance is diagonal on the eigvecs (`diagonal_sdcp`). Starts with one eigvec and
    tracks one more once the last one oscillates."""

    EPS: ClassVar[float] = 1e-2  # float32 run used 1e-2, tf32 is best at 3e-2
    SUBSTEPS: ClassVar[int] = 1
    GAP: ClassVar[float] = 0.05  # between eigs
    EMA: ClassVar[float] = 0.9  # of the curvature gradients (0: off)

    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))  # {name: [k, *shape]} orthonormal, k = 1 at the start
    sigma: dict[str, Tensor] = group(lambda state: {"sigma": next(iter(state.params.values())).new_zeros(1)})  # [k] oscillation std along each eigvec
    curvature_ema: dict[str, Tensor] = group(  # {name: [k, *shape]} weighted sums of the d(u_i^T H u_i)/d(params); empty without EMA
        lambda state: {name: p.new_zeros(0, *p.shape) for name, p in state.params.items()} if state.EMA else {}
    )
    ema_weight: dict[str, Tensor] = aux(  # {"weight": [k]} total weight of each sum
        lambda state: {"weight": next(iter(state.params.values())).new_zeros(0)} if state.EMA else {}
    )

    @property
    def n_eigs(self) -> int:
        return len(next(iter(self.eigvecs.values())))

    def _averaged(self, curvature_grads: Sequence[dict[str, Tensor]]) -> tuple[list[dict[str, Tensor]], dict[str, Tensor], dict[str, Tensor]]:
        """(the average of each curvature gradient with this step's, the next `curvature_ema`, the next `ema_weight`)"""
        k = len(curvature_grads)
        grown = lambda rows: torch.cat([rows, rows.new_zeros(k - len(rows), *rows.shape[1:])])  # zero for a new eigvec
        sums = tmap(lambda rows, C_grad: self.EMA * grown(rows) + (1 - self.EMA) * C_grad, self.curvature_ema, stack(curvature_grads))
        weight = self.EMA * grown(self.ema_weight["weight"]) + (1 - self.EMA)
        return [tmap(lambda rows: rows[i] / weight[i], sums) for i in range(k)], sums, {"weight": weight}

    def _points(self, t: int) -> list[dict[str, Tensor]]:
        """`p`, then `p +- offset_i u_i` for each eigvec"""
        offsets = [tmap(lambda u: self.EPS * u[i], self.eigvecs) for i in range(self.n_eigs)]
        return [self.params] + [tmap(lambda p, o: p + sign * o, self.params, offset) for offset in offsets for sign in (1, -1)]

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, step_size = self.lr(t), self.lr(t) / self.SUBSTEPS
        grads, plus_grads, minus_grads = point_grads[0], point_grads[1::2], point_grads[2::2]
        k = len(plus_grads)
        eigvecs = [{name: u[i] for name, u in self.eigvecs.items()} for i in range(k)]
        H_eigvecs = [tmap(lambda gp, gm: (gp - gm) / (2 * self.EPS), plus, minus) for plus, minus in zip(plus_grads, minus_grads)]
        curvatures = torch.stack([dot(u, H_u) for u, H_u in zip(eigvecs, H_eigvecs)])  # [k] u_i^T H u_i
        curvature_grads = [  # d(u_i^T H u_i) / d(params)
            tmap(lambda gp, gm, g: (gp + gm - 2 * g) / self.EPS**2, plus, minus, grads) for plus, minus in zip(plus_grads, minus_grads)
        ]
        reg_grads, grad_state = self._drift_grads(tmap(lambda p, g: g + self.wd * p, self.params, grads))
        curvature_ema, ema_weight = self.curvature_ema, self.ema_weight
        if self.EMA:
            curvature_grads, curvature_ema, ema_weight = self._averaged(curvature_grads)

        drift = torch.stack([dot(C_grad, reg_grads) for C_grad in curvature_grads])  # [k]
        gram = torch.stack([torch.stack([dot(C_grad, other) for other in curvature_grads]) for C_grad in curvature_grads])  # [k, k]
        caps = 2 / lr * (1 - self.GAP * torch.arange(k).to(curvatures)) - self.wd
        variances = diagonal_sdcp(caps - (curvatures - step_size * drift), step_size / 2 * gram)  # along each eigvec
        direction = tmap(lambda g, *C_grads: g + sum(variance / 2 * C_grad for variance, C_grad in zip(variances, C_grads)), reg_grads, *curvature_grads)
        direction = newton_along(direction, eigvecs, step_size * (curvatures + self.wd))
        params = tmap(lambda p, d: p - step_size * d, self.params, direction)
        sigmas = variances.clamp_min(1e-30).sqrt()  # (clamp: sqrt differentiable at 0)

        if variances[-1] > 0:  # one more eigvec, from seeded noise
            generator = torch.Generator().manual_seed(k)
            H_eigvecs = H_eigvecs + [{name: torch.randn(p.shape, generator=generator).to(p) for name, p in self.params.items()}]
            sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
        with torch.no_grad():
            residuals = torch.stack([eig_residual(u, H_u) for u, H_u in zip(eigvecs, H_eigvecs)])
            per_eig = {"sharpness": curvatures, "oscillation": variances.sqrt(), "eig_residual": residuals}
            stats = {f"{name}/{i + 1}": value for name, values in per_eig.items() for i, value in enumerate(values.unbind())}
        return replace(
            self, params=params, eigvecs=stack(gram_schmidt(H_eigvecs)), sigma={"sigma": sigmas},
            curvature_ema=curvature_ema, ema_weight=ema_weight, stats=stats, **grad_state,
        )

    def _drift_grads(self, reg_grads: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict]:
        """(the gradient the SDCP and the update use, the fields it changes)"""
        return reg_grads, {}

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}

    @property
    def stability_threshold(self) -> float:
        return 2 / self.SUBSTEPS


@dataclass(kw_only=True)
class MomentumFlowState(StaggeredFlowState):
    """The Staggered Flow with the debiased EMA of the gradient over the steps in the SDCP and the update, the curvature gradients not averaged"""

    EMA: ClassVar[float] = 0.0
    GRAD_EMA: ClassVar[float] = 0.9

    grad_ema: dict[str, Tensor] = group(zeros_like_params)  # weighted sum (`averaged`)
    grad_weight: dict[str, Tensor] = aux(lambda state: {"weight": next(iter(state.params.values())).new_zeros(())})

    def _drift_grads(self, reg_grads: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict]:
        average, grad_ema, weight = averaged(self.GRAD_EMA, self.grad_ema, self.grad_weight["weight"], reg_grads)
        return average, {"grad_ema": grad_ema, "grad_weight": {"weight": weight}}


def closest_axes(turned: Tensor) -> list[int]:
    """The column of `turned` [n, n] (orthonormal) matched to each coordinate axis, largest |entries| first"""
    n, order = len(turned), [-1] * len(turned)
    for index in turned.abs().flatten().argsort(descending=True).tolist():
        axis, column = divmod(index, n)
        if order[axis] < 0 and column not in order:
            order[axis] = column
    return order


def gram(a: dict[str, Tensor], b: dict[str, Tensor]) -> Tensor:
    """<a_i, b_j> of the stacked vectors [ka, *shape], [kb, *shape] -> [ka, kb]"""
    return sum(a[name].flatten(1) @ b[name].flatten(1).T for name in a)


def mix(matrix: Tensor, vectors: dict[str, Tensor]) -> dict[str, Tensor]:
    """sum_j matrix[i, j] * vectors[j] of the stacked vectors"""
    return tmap(lambda v: torch.tensordot(matrix, v, 1), vectors)


def bordered(matrix: Tensor, corner: Tensor) -> Tensor:
    """[n, n] -> [n + 1, n + 1] block diagonal with `corner` as the last entry"""
    last = torch.zeros(len(matrix) + 1, device=matrix.device, dtype=matrix.dtype)
    last[-1] = 1
    return F.pad(matrix, (0, 1, 0, 1)) + corner * torch.outer(last, last)


def averaged(decay: float, totals: dict[str, Tensor], weight: Tensor, values: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor], Tensor]:
    """Debiased EMA of `values` over the steps: (the average, the next `totals`, the next `weight`)"""
    totals = tmap(lambda total, value: decay * total + (1 - decay) * value, totals, values)
    weight = decay * weight + (1 - decay)
    return tmap(lambda total: total / weight, totals), totals, weight


@dataclass(kw_only=True)
class EdgeFlowState(PointsState):
    """Central flow on k eigenvectors at the edge + a spare one, from 2 (k + 1) gradients (+ 1 with CENTER), no solve. The probes are
    `p +- sqrt(k) s_i`, s_i = the columns of a square root of the oscillation covariance: their mean gradient is the flow's direction
    with the covariance of the last step (minus the gradient at `p`: its force), their differences are the H s_i. The covariance takes
    a projected gradient step on the SDCP objective."""

    SUBSTEPS: ClassVar[int] = 1  # steps of size lr / SUBSTEPS per step of the config; the cap stays 2 / lr
    ALPHA: ClassVar[float] = 0.5  # the covariance's gradient step is preconditioned by ALPHA * lr * covariance
    BETA: ClassVar[float] = 0.5  # floor of the oscillation stds: BETA * lr * |mean gradient of the pairs|
    EIG_ENTRY: ClassVar[float] = 1.9
    INITIAL_SIGMA: ClassVar[float] = 1e-2
    CENTER: ClassVar[bool] = True  # also the gradient at `p`: the force apart from it
    NEWTON: ClassVar[bool] = True  # Newton step on the eigvecs
    FORCE_EMA: ClassVar[float] = 0.9  # EMA of the force over the steps (0: off; needs CENTER)
    SANDWICH: ClassVar[bool] = False  # covariance step X G X / (2 lr |force|^2): Newton along the covariance itself (needs CENTER)
    DIAGONAL: ClassVar[bool] = False  # SANDWICH with only the diagonal of G on the probes, its change = <pair force, update> (unlagged; needs CENTER)
    RATE_EMA: ClassVar[float] = 0.0  # the next curvature = this one + the EMA of its changes over the steps, not the last change (0: off)
    FACTOR: ClassVar[bool] = False  # gradient descent on a square root L of the covariance (`sigma`, not symmetric; L L^T never stepped on)
    SDCP_LAST_TWO: ClassVar[bool] = False  # the SDCP gradient averaged with the last step's, not the EMA (`sdcp_ema`: the last one)
    FORCE_LAST_TWO: ClassVar[bool] = False  # the force averaged with the last step's, not the EMA (`force_ema`: the last force)
    UPDATE_EMA: ClassVar[float] = 0.0  # EMA of the whole update direction (0: off)
    SDCP_EMA: ClassVar[float] = 0.0  # EMA of the SDCP objective's gradient (0: off)
    STAGGERED: ClassVar[float] = 0.0  # eigenvalue i capped at 2 (1 - STAGGERED i) / lr: the covariance is diagonal on the eigvecs (0: all at 2 / lr)
    RATIO: ClassVar[bool] = False  # force = mean of each pair's EMA force * its squared offset / the EMA of its squared offset (decay FORCE_EMA; needs CENTER, STAGGERED)
    UNIT_PROBES: ClassVar[bool] = False  # probes `p +- s_i`, not `p +- sqrt(k) s_i`: the force is the sum over the pairs, not their mean (needs CENTER)
    SECANT: ClassVar[bool] = False  # Newton step along the last displacement, its curvature from the change of the direction over it
    HVP: ClassVar[bool] = False  # the H u_i by forward mode at `p`, not from the pairs: no pair for the spare, 2k gradients, no `vjp` (needs CENTER)
    SIMPLEX: ClassVar[bool] = False  # k + 1 probes on a randomly rotated simplex (seeded by the step) + one for the spare, not pairs: k + 3 gradients (needs CENTER, UNIT_PROBES)
    SIMPLEX_PAIRED: ClassVar[bool] = False  # SIMPLEX with the opposite simplex on odd steps; the eigvecs only move there, by the average of the two steps' H u_i
    SIMPLEX_HOLD: ClassVar[bool] = False  # SIMPLEX_PAIRED where even steps act on the last odd step's Ritz matrix and force, odd steps on the pair's average force
    EXTRAPOLATE: ClassVar[bool] = True  # the SDCP gradient uses the curvature + its last change (False: the curvature of this step)
    CURVATURE_EMA: ClassVar[float] = 0.0  # debiased EMA of each pair's d(curvature along its offset)/d(params) = 2 pair force / |offset|^2, in the force and PREDICT (0: off; needs CENTER, UNIT_PROBES)
    UPDATE_FLOOR: ClassVar[bool] = False  # floor = BETA * lr * |update direction|, not of the pairs' mean gradient
    PREDICT: ClassVar[bool] = False  # the curvature's change from this step's pairs instead: -2 lr <pair force_i, update> along each offset, 0 between them (needs CENTER)
    HALF_PROBES: ClassVar[bool] = False  # one more probe `p +- s_i / 2` (random sign) per pair: removes the third-order error of H s_i, 3k + 3 gradients (needs CENTER)
    ANTI_MOMENTUM: ClassVar[float] = 0.0  # half of the alternating-sign EMA of the update direction is removed from it (0: off)

    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))  # {name: [k + 1, *shape]} orthonormal, the spare last
    sigma: dict[str, Tensor] = group(  # [k + 1, k + 1] symmetric square root of the covariance on the eigvecs (the spare: its offset)
        lambda state: {"sigma": next(iter(state.params.values())).new_full((1, 1), state.INITIAL_SIGMA)}
    )
    curvature: dict[str, Tensor] = group(lambda state: {"curvature": next(iter(state.params.values())).new_zeros(0, 0)})  # [k + 1, k + 1] U^T H U of the last step, on the eigvecs

    force_ema: dict[str, Tensor] = group(lambda state: zeros_like_params(state) if state.CENTER and (state.FORCE_EMA or state.FORCE_LAST_TWO) else {})  # weighted sums (`averaged`)
    update_ema: dict[str, Tensor] = group(lambda state: zeros_like_params(state) if state.UPDATE_EMA else {})
    ratio_force: dict[str, Tensor] = group(lambda state: tmap(lambda p: p.new_zeros(1, *p.shape), state.params) if state.RATIO else {})  # {name: [k + 1, *shape]} EMA of each pair's force
    ratio_offsets: dict[str, Tensor] = group(lambda state: {"offsets": next(iter(state.params.values())).new_zeros(1)} if state.RATIO else {})  # [k + 1] EMA of each pair's squared offset
    last_params: dict[str, Tensor] = group(lambda state: dict(state.params) if state.SECANT else {})
    last_direction: dict[str, Tensor] = group(lambda state: zeros_like_params(state) if state.SECANT else {})  # before the secant step
    anti_buffer: dict[str, Tensor] = group(lambda state: zeros_like_params(state) if state.ANTI_MOMENTUM else {})
    sdcp_ema: dict[str, Tensor] = group(lambda state: {"sdcp": next(iter(state.params.values())).new_zeros(0, 0)} if state.SDCP_EMA or state.SDCP_LAST_TWO else {})  # [k, k] on the eigvecs
    rate_ema: dict[str, Tensor] = group(lambda state: {"rate": next(iter(state.params.values())).new_zeros(1, 1)} if state.RATE_EMA else {})  # [k + 1, k + 1] on the eigvecs
    pair_force_ema: dict[str, Tensor] = group(lambda state: tmap(lambda p: p.new_zeros(0, *p.shape), state.params) if state.DIAGONAL or state.CURVATURE_EMA else {})  # {name: [k, *shape]} weighted sums
    even_force: dict[str, Tensor] = aux()  # SIMPLEX_HOLD: the even step's own force
    held_force: dict[str, Tensor] = aux()  # SIMPLEX_HOLD: the last pair's average force
    last_hvps: dict[str, Tensor] = aux()  # SIMPLEX_PAIRED: the H u_i of the even step {name: [k + 1, *shape]}
    ema_weight: dict[str, Tensor] = aux(
        lambda state: {name: next(iter(state.params.values())).new_zeros(()) for name in ("force", "update", "sdcp", "rate")} | {"pairs": next(iter(state.params.values())).new_zeros(0)}
    )

    @property
    def n_eigs(self) -> int:
        return len(self.sigma["sigma"])

    @property
    def _averaged_pairs(self) -> slice:
        """The probe pairs whose mean is the step: the k of the covariance (the spare's while k = 0)"""
        return slice(max(self.n_eigs - 1, 1))

    def _offset_matrix(self) -> Tensor:
        """[k + 1, k + 1] the offset of each probe pair on the eigvecs"""
        k = self.n_eigs - 1
        scale = self.sigma["sigma"].new_tensor([1.0 if self.UNIT_PROBES else k**0.5] * k + [1.0])
        return scale[:, None] * self.sigma["sigma"].T  # (the columns of the square root)

    def _simplex(self, t: int) -> tuple[Tensor, Tensor]:
        """[k + 1, k] vertices of a regular simplex rotated at random (orthonormal columns that sum to 0) and the sign of the spare's probe"""
        k, sigma = self.n_eigs - 1, self.sigma["sigma"]
        generator = torch.Generator().manual_seed(t // 2 if self.SIMPLEX_PAIRED else t)
        sign = 1 - 2 * torch.randint(2, (), generator=generator)
        vertices = torch.randn(k + 1, k, generator=generator, dtype=torch.float64)
        if k:
            Q, R = torch.linalg.qr(vertices - vertices.mean(0))
            vertices = Q * R.diagonal().sign()  # (uniform over the rotations and reflections)
        flip = -1 if self.SIMPLEX_PAIRED and t % 2 else 1
        return flip * vertices[: k + 1 if k else 0].to(sigma), flip * sign.to(sigma)

    def _half_signs(self, t: int) -> Tensor:
        """[k] random signs of the half-length probes"""
        signs = 1 - 2 * torch.randint(2, (self.n_eigs - 1,), generator=torch.Generator().manual_seed(t))
        return signs.to(self.sigma["sigma"])

    def _simplex_terms(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """(g + the force / k, the H u_i [k + 1]) from the gradients at `p`, the simplex and the spare's probe"""
        k, offsets, (vertices, sign) = self.n_eigs - 1, self._offset_matrix(), self._simplex(t)
        center, spare = point_grads[0], point_grads[-1]
        H_spare = tmap(lambda gs, g: sign * (gs - g) / offsets[k, k], spare, center)
        if not k:
            return center, stack([H_spare])
        vertex_grads = stack(point_grads[1:-1])
        H_eigvecs = mix(torch.linalg.inv(offsets[:k, :k]) @ vertices.T, vertex_grads)  # least squares of g_j = g + H offset_j
        mean_grads = tmap(lambda gv, g: g + (gv - g).sum(0) / k, vertex_grads, center)
        return mean_grads, tmap(lambda H_u, H_s: torch.cat([H_u, H_s[None]]), H_eigvecs, H_spare)

    def _points(self, t: int) -> list[dict[str, Tensor]]:
        """(`p` with CENTER, then) `p + offset_i`, `p - offset_i` for each pair; with HVP only the pairs of the k eigvecs;
        with SIMPLEX `p`, `p + vertex_j` (sum 0, sum of their outer products = the covariance), `p +- the spare's offset`"""
        if self.SIMPLEX:
            k, (vertices, sign) = self.n_eigs - 1, self._simplex(t)
            rows = torch.cat([F.pad(vertices @ self._offset_matrix()[:k, :k], (0, 1)), sign * self._offset_matrix()[k:]])
            offsets = mix(rows, self.eigvecs)
            return [self.params] + [tmap(lambda p, o: p + o[i], self.params, offsets) for i in range(len(rows))]
        offsets = mix(self._offset_matrix(), self.eigvecs)
        n_pairs = self.n_eigs - 1 if self.HVP else self.n_eigs
        center = [self.params] * (self.CENTER and not self.HVP)
        half = [tmap(lambda p, o: p + sign * o[i] / 2, self.params, offsets) for i, sign in enumerate(self._half_signs(t))] if self.HALF_PROBES else []
        return center + [tmap(lambda p, o: p + sign * o[i], self.params, offsets) for i in range(n_pairs) for sign in (1, -1)] + half

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        if not self.HVP:
            return super().step(t, forward_fn, weights, create_graph)
        fn, params = compiled_grads_and_hvp if self.compile else grads_and_hvp, tmap(torch.detach, self.params)
        eigvecs = [tmap(lambda u: u[i].clone(), self.eigvecs) for i in range(self.n_eigs)]  # (no views: one compilation)
        center, H_eigvecs = zip(*[fn(forward_fn, params, weights, eigvec) for eigvec in eigvecs])
        center, H_eigvecs = center[0], stack(H_eigvecs)
        pair_grads = [grads for grads, _, _ in self._point_outputs(t, forward_fn, weights)]
        return self._points_update(t, [center[0], *pair_grads], H_eigvecs), *center

    def _reported(self, outputs: Sequence[StepOutput]) -> StepOutput:
        """Those at `p`; without CENTER the mean over the averaged pairs, the loss without its rise from the oscillation, <H, covariance> / 2"""
        if self.CENTER:
            return outputs[0]
        grads, losses, outs = zip(*outputs)
        plus_grads, minus_grads = stack(grads[0::2]), stack(grads[1::2])
        pairs, offsets = self._averaged_pairs, mix(self._offset_matrix(), self.eigvecs)
        n_points = 2 * pairs.stop
        rise = sum(((plus_grads[name][pairs] - minus_grads[name][pairs]) * offset[pairs]).sum() for name, offset in offsets.items()) / (2 * n_points)
        mean_grads = tmap(lambda gp, gm: (gp[pairs] + gm[pairs]).mean(0) / 2, plus_grads, minus_grads)
        return mean_grads, torch.stack(losses[:n_points]).mean() - rise, torch.stack(outs[:n_points]).mean(0)

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]], H_eigvecs: dict[str, Tensor] | None = None) -> Self:
        """`H_eigvecs` {name: [k + 1, *shape]}: the exact H u_i (HVP), else from the pairs"""
        lr, step_size, k, pairs = self.lr(t), self.lr(t) / self.SUBSTEPS, self.n_eigs - 1, self._averaged_pairs
        if self.SIMPLEX:
            mean_grads, H_eigvecs = self._simplex_terms(t, point_grads)
        elif len(point_grads) > 1:
            pair_grads = point_grads[self.CENTER : len(point_grads) - k * self.HALF_PROBES]
            plus_grads, minus_grads = stack(pair_grads[0::2]), stack(pair_grads[1::2])
            mean_grads = tmap(lambda gp, gm: (gp[pairs] + gm[pairs]).mean(0) / 2, plus_grads, minus_grads)  # g + d<H, covariance>/d(params) / 2
        else:  # (HVP before the first eigvec: no pairs)
            mean_grads = point_grads[0]
        grads = point_grads[0] if self.CENTER else mean_grads
        force_ema, update_ema, sdcp_ema, rate_ema, ema_weight = self.force_ema, self.update_ema, self.sdcp_ema, self.rate_ema, dict(self.ema_weight)
        direction = tmap(lambda p, g: g + self.wd * p, self.params, mean_grads)
        ratio_force, ratio_offsets, pair_force_ema = self.ratio_force, self.ratio_offsets.get("offsets"), self.pair_force_ema
        if self.CENTER:
            n_summed = pairs.stop if self.UNIT_PROBES else 1
            step_force = force = tmap(lambda mean, g: n_summed * (mean - g), mean_grads, grads)
            even_force, held_force = self.even_force, self.held_force
            if self.SIMPLEX_HOLD and t % 2 == 0:
                even_force, step_force = step_force, held_force or step_force
            elif self.SIMPLEX_HOLD:  # (the third-order errors of opposite simplexes cancel)
                step_force = held_force = tmap(lambda f, even: (f + even) / 2, step_force, even_force) if even_force else step_force
                even_force = {}
            force = step_force
            if self.RATIO:
                pair_forces = tmap(lambda gp, gm, g: (gp + gm) / 2 - g, plus_grads, minus_grads, grads)
                squared_offsets = self._offset_matrix().square().sum(1)
                ratio_force = tmap(lambda total, f: self.FORCE_EMA * total + (1 - self.FORCE_EMA) * f, ratio_force, pair_forces)
                ratio_offsets = self.FORCE_EMA * ratio_offsets + (1 - self.FORCE_EMA) * squared_offsets
                scale = (squared_offsets / ratio_offsets)[pairs]
                force = tmap(lambda total: torch.tensordot(scale, total[pairs], 1) * n_summed / len(scale), ratio_force)
            elif self.FORCE_LAST_TWO:
                n_last = ema_weight["force"]  # 0 at the first step
                force = tmap(lambda f, last: (f + n_last * last) / (1 + n_last), step_force, force_ema)
                force_ema, ema_weight["force"] = step_force, torch.ones_like(n_last)
            elif self.FORCE_EMA:
                force, force_ema, ema_weight["force"] = averaged(self.FORCE_EMA, force_ema, ema_weight["force"], step_force)
            if self.CURVATURE_EMA and k:
                per_pair = lambda scale, like: scale.view(-1, *[1] * (like.ndim - 1))
                squared_offsets = self._offset_matrix()[:k, :k].square().sum(1)
                ema_weight["pairs"] = self.CURVATURE_EMA * ema_weight["pairs"] + (1 - self.CURVATURE_EMA)
                pair_force_ema = tmap(
                    lambda total, gp, gm, g: self.CURVATURE_EMA * total + (1 - self.CURVATURE_EMA) * (gp[:k] + gm[:k] - 2 * g) / per_pair(squared_offsets, total),
                    pair_force_ema, plus_grads, minus_grads, grads,
                )
                curvature_grads = tmap(lambda total: total / per_pair(ema_weight["pairs"], total), pair_force_ema)
                force = tmap(lambda C_grad: torch.tensordot(squared_offsets / 2, C_grad, 1), curvature_grads)
            direction = tmap(lambda p, g, f: g + f + self.wd * p, self.params, grads, force)
        if self.DIAGONAL and k:  # the force of each pair, k / 2 d(s_i^T H s_i)/d(params), averaged like the force
            ema_weight["pairs"] = self.FORCE_EMA * ema_weight["pairs"] + (1 - self.FORCE_EMA)
            pair_force_ema = tmap(lambda total, gp, gm, g: self.FORCE_EMA * total + (1 - self.FORCE_EMA) * ((gp[:k] + gm[:k]) / 2 - g), pair_force_ema, plus_grads, minus_grads, grads)
        if H_eigvecs is None:
            H_offsets = tmap(lambda gp, gm: (gp - gm) / 2, plus_grads, minus_grads)
            if self.HALF_PROBES and k:  # H s / 2 + third order / 8 from the half probe without its second order, known from the pair
                signs, half_grads = self._half_signs(t), stack(point_grads[-k:])
                def corrected(H_s, gp, gm, gh, g):
                    half = signs.view(-1, *[1] * g.ndim) * (gh - g - ((gp[:k] + gm[:k]) / 2 - g) / 4)
                    return torch.cat([(8 * half - H_s[:k]) / 3, H_s[k:]])
                H_offsets = tmap(corrected, H_offsets, plus_grads, minus_grads, half_grads, grads)
            H_eigvecs = mix(torch.linalg.inv(self._offset_matrix()), H_offsets)
        last_hvps, hold = self.last_hvps, self.SIMPLEX_PAIRED and t % 2 == 0  # (even step: the eigvecs wait for the opposite simplex)
        if self.SIMPLEX_PAIRED:
            H_eigvecs, last_hvps = (H_eigvecs, H_eigvecs) if hold or not last_hvps else (tmap(lambda H_u, last: (H_u + last) / 2, H_eigvecs, last_hvps), {})
        curvature = gram(self.eigvecs, H_eigvecs)
        curvature = (curvature + curvature.T) / 2  # [k + 1, k + 1] U^T H U
        if hold and self.SIMPLEX_HOLD and self.curvature["curvature"].shape == curvature.shape:
            curvature = self.curvature["curvature"]
        identity = torch.eye(k, device=curvature.device, dtype=curvature.dtype)

        if self.NEWTON and k:  # on the span of the k eigvecs
            active = tmap(lambda u: u[:k], self.eigvecs)
            components = sum((u * direction[name]).flatten(1).sum(1) for name, u in active.items())
            correction = torch.linalg.solve(step_size * (curvature[:k, :k] + self.wd * identity), components) - components
            direction = tmap(lambda d, u: d + torch.tensordot(correction, u, 1), direction, active)
        if self.NEWTON:  # along the spare, never longer than Euler's
            direction = newton_along(direction, [{name: u[k] for name, u in self.eigvecs.items()}], (step_size * (curvature[k, k] + self.wd))[None])
        if self.UPDATE_EMA:
            direction, update_ema, ema_weight["update"] = averaged(self.UPDATE_EMA, update_ema, ema_weight["update"], direction)
        last_params, last_direction, secant_decay = self.last_params, self.last_direction, None
        if self.SECANT:
            displacement = tmap(lambda p, last: p - last, self.params, last_params)
            last_params, last_direction, direction_change = self.params, direction, tmap(lambda d, last: d - last, direction, last_direction)
            if (length := dot(displacement, displacement).sqrt()) > 0:  # (0 at the first step)
                along = tmap(lambda v: v / length, displacement)
                secant_decay = step_size * dot(direction_change, along) / length
                direction = newton_along(direction, [along], secant_decay[None])
        anti_buffer = self.anti_buffer
        if self.ANTI_MOMENTUM:
            anti_buffer = tmap(lambda buf, d: -self.ANTI_MOMENTUM * buf + (1 - self.ANTI_MOMENTUM) * d, anti_buffer, direction)
            direction = tmap(lambda d, buf: d - 0.5 * buf, direction, anti_buffer)
        params = tmap(lambda p, d: p - step_size * d, self.params, direction)

        # gradient step on the SDCP objective: its gradient is (threshold - next curvature), the next curvature = this one + its last change
        last_curvature = self.curvature["curvature"]
        change_steps = 2 if self.SIMPLEX_HOLD else 1  # (held: the last curvature is two steps old)
        next_curvature = curvature + (curvature - last_curvature) / change_steps if last_curvature.numel() and self.EXTRAPOLATE else curvature
        if self.RATE_EMA and last_curvature.numel():
            rate, rate_ema, ema_weight["rate"] = averaged(self.RATE_EMA, rate_ema, ema_weight["rate"], {"rate": curvature - last_curvature})
            next_curvature = curvature + rate["rate"]
        if self.PREDICT and k:  # d(o_i^T H o_i)/d(params) = 2 pair force_i
            pair_forces = tmap(lambda gp, gm, g: (gp[:k] + gm[:k]) / 2 - g, plus_grads, minus_grads, grads)
            if self.CURVATURE_EMA:
                pair_forces = tmap(lambda C_grad: per_pair(squared_offsets / 2, C_grad) * C_grad, curvature_grads)
            offset_changes = -2 * step_size * sum((f * direction[name]).flatten(1).sum(1) for name, f in pair_forces.items())
            inverse = torch.linalg.inv(self._offset_matrix()[:k, :k])
            next_curvature = curvature + F.pad(inverse @ torch.diag(offset_changes) @ inverse.T, (0, 1, 0, 1))
        caps = 2 / lr * (1 - self.STAGGERED * torch.arange(k, device=curvature.device, dtype=curvature.dtype)) - self.wd
        sdcp_grad = torch.diag(caps) - next_curvature[:k, :k]
        if self.SDCP_LAST_TWO:
            n_last = ema_weight["sdcp"]  # 0 at the first step
            sdcp_grad, sdcp_ema = (sdcp_grad + n_last * sdcp_ema["sdcp"]) / (1 + n_last), {"sdcp": sdcp_grad}
            ema_weight["sdcp"] = torch.ones_like(n_last)
        elif self.SDCP_EMA:
            average, sdcp_ema, ema_weight["sdcp"] = averaged(self.SDCP_EMA, sdcp_ema, ema_weight["sdcp"], {"sdcp": sdcp_grad})
            sdcp_grad = average["sdcp"]
        root = self.sigma["sigma"][:k, :k]
        if self.FACTOR:
            root = root - self.ALPHA * step_size / 2 * sdcp_grad @ root
        covariance = root @ root.T
        if self.STAGGERED:
            covariance = torch.diag(root.diagonal().square() * (1 - self.ALPHA * step_size * sdcp_grad.diagonal()))
        elif self.DIAGONAL and k:
            curvature_change = -step_size * sum((total * direction[name]).flatten(1).sum(1) for name, total in pair_force_ema.items()) / ema_weight["pairs"] * 2 / k
            probe_grad = (root.T @ ((2 / lr - self.wd) * identity - curvature[:k, :k]) @ root).diagonal() - curvature_change  # s_i^T G s_i
            covariance = covariance - self.ALPHA * (root * probe_grad) @ root.T / (2 * lr * dot(force, force))
        elif self.SANDWICH:
            covariance = covariance - self.ALPHA * covariance @ sdcp_grad @ covariance / (2 * lr * dot(step_force, step_force))
        else:
            covariance = covariance - self.ALPHA * step_size / 2 * (covariance @ sdcp_grad + sdcp_grad @ covariance)
        floor_grads = direction if self.UPDATE_FLOOR else mean_grads
        floor = self.BETA * lr * dot(floor_grads, floor_grads).sqrt()

        next_eigvecs = [{name: H_u[i] for name, H_u in (self.eigvecs if hold else H_eigvecs).items()} for i in range(k + 1)]  # one power iteration
        if not hold and lr * (curvature[k, k] + self.wd) >= self.EIG_ENTRY * (1 - self.STAGGERED * k):  # the spare joins at the floor; a new spare from seeded noise
            covariance, root, k = bordered(covariance, floor**2), bordered(root, floor), k + 1
            sdcp_ema = tmap(lambda total: F.pad(total, (0, 1, 0, 1)), sdcp_ema)
            pair_force_ema = tmap(lambda total: torch.cat([total, torch.zeros_like(total[:1]) if len(total) else total.new_zeros(1, *total.shape[1:])]), pair_force_ema)
            ema_weight["pairs"] = F.pad(ema_weight["pairs"], (0, 1))
            if self.RATIO:
                ratio_force, ratio_offsets = tmap(lambda total: torch.cat([total, torch.zeros_like(total[:1])]), ratio_force), F.pad(ratio_offsets, (0, 1))
            generator = torch.Generator().manual_seed(k)
            next_eigvecs.append({name: torch.randn(p.shape, generator=generator).to(p) for name, p in self.params.items()})
        next_eigvecs = stack(gram_schmidt(next_eigvecs))
        rotation = gram(next_eigvecs, self.eigvecs)  # onto the next eigvecs
        if not self.STAGGERED:
            covariance = rotation[:k, :k] @ covariance @ rotation[:k, :k].T
        sdcp_ema = tmap(lambda total: rotation[:k, :k] @ total @ rotation[:k, :k].T, sdcp_ema)
        rate_ema = tmap(lambda total: rotation @ total @ rotation.T, rate_ema)
        sigma = bordered(floor * sqrt_clamp(covariance / floor**2) if k else covariance, floor)  # eigenvalues of the covariance >= floor^2
        if self.STAGGERED:
            sigma = bordered(torch.diag(covariance.diagonal().clamp_min(floor**2).sqrt()), floor)
        if self.FACTOR:  # the same on the square root: its singular values >= floor
            root = rotation[:k, :k] @ root
            sigma = bordered(floor_factor(root @ root.T / floor**2) @ root if k else root, floor)

        with torch.no_grad():
            residuals = tmap(lambda H_u, u: H_u - torch.tensordot(curvature, u, 1), H_eigvecs, self.eigvecs)  # off the eigvecs' span
            per_eig = {
                "ritz_eigs": torch.linalg.eigvalsh(curvature).flip(0),
                "oscillation": torch.linalg.svdvals(sigma),
                "eig_residual": (gram(residuals, residuals).diagonal() / gram(H_eigvecs, H_eigvecs).diagonal()).sqrt(),
            }
            stats = {f"{name}/{i + 1}": value for name, values in per_eig.items() for i, value in enumerate(values.unbind())}
            if secant_decay is not None:
                stats["secant_decay"] = secant_decay
            if self.CENTER:
                stats |= {"force_norm/step": dot(step_force, step_force).sqrt(), "force_norm/used": dot(force, force).sqrt()}
            next_covariance = sigma[:k, :k] @ sigma[:k, :k].T
            stds = next_covariance.diagonal().sqrt()
            stats |= {f"correlation/{i + 1}-{j + 1}": next_covariance[i, j] / (stds[i] * stds[j]) for i in range(k) for j in range(i + 1, k)}
        return replace(
            self, params=params, eigvecs=next_eigvecs, sigma={"sigma": sigma},
            curvature={"curvature": rotation @ curvature @ rotation.T},
            force_ema=force_ema, update_ema=update_ema, anti_buffer=anti_buffer, last_params=last_params, last_direction=last_direction,
            ratio_force=ratio_force, ratio_offsets={"offsets": ratio_offsets} if self.RATIO else {}, sdcp_ema=sdcp_ema, rate_ema=rate_ema, pair_force_ema=pair_force_ema, ema_weight=ema_weight, last_hvps=tmap(torch.detach, last_hvps),
            even_force=tmap(torch.detach, even_force) if self.CENTER else {}, held_force=tmap(torch.detach, held_force) if self.CENTER else {}, stats=stats,
        )

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}

    @property
    def stability_threshold(self) -> float:
        return 2 / self.SUBSTEPS


@dataclass(kw_only=True)
class ProbeFlowState(PointsState):
    """The Staggered Flow with every eigenvalue capped at 2 / lr: n tracked eigvecs, 2n + 1 gradients. The probes `p +- sigma_i v_i` are along
    the axes v_i of the oscillation covariance (orthonormal on the eigvecs); the d(v_i^T H v_i)/d(params) by central differences, averaged over
    the steps; the variances along the axes by `diagonal_sdcp`; the next axes = the eigenvectors of the covariance after a gradient step on
    the SDCP objective."""

    ALPHA: ClassVar[float] = 0.5  # the covariance's gradient step (it turns the axes) is preconditioned by ALPHA * lr * covariance
    BETA: ClassVar[float] = 0.5  # floor of the probe offsets and of the variances in that step: BETA * |update|
    EMA: ClassVar[float] = 0.9  # of the curvature gradients (0: off)
    INITIAL_OFFSET: ClassVar[float] = 1e-2

    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))  # {name: [n, *shape]} orthonormal, n = 1 at the start
    offsets: dict[str, Tensor] = group(  # [n, n] the offset of each probe pair on the eigvecs: sigma_i v_i (orthogonal rows)
        lambda state: {"offsets": next(iter(state.params.values())).new_full((1, 1), state.INITIAL_OFFSET)}
    )
    curvature_ema: dict[str, Tensor] = group(lambda state: tmap(lambda p: p.new_zeros(1, *p.shape), state.params))  # {name: [n, *shape]} weighted sums
    ema_weight: dict[str, Tensor] = aux(lambda state: {"weight": next(iter(state.params.values())).new_zeros(1)})  # [n] total weight of each sum

    @property
    def n_eigs(self) -> int:
        return len(self.offsets["offsets"])

    def _points(self, t: int) -> list[dict[str, Tensor]]:
        """`p`, then `p + offset_i`, `p - offset_i` for each pair"""
        offsets = mix(self.offsets["offsets"], self.eigvecs)
        return [self.params] + [tmap(lambda p, o: p + sign * o[i], self.params, offsets) for i in range(self.n_eigs) for sign in (1, -1)]

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, n, offsets = self.lr(t), self.n_eigs, self.offsets["offsets"]
        grads, plus_grads, minus_grads = point_grads[0], stack(point_grads[1::2]), stack(point_grads[2::2])
        per_pair = lambda scale, like: scale.view(-1, *[1] * (like.ndim - 1))
        probe_variances = offsets.square().sum(1)
        axes = offsets / probe_variances.sqrt()[:, None]  # rows v_i
        H_eigvecs = mix(torch.linalg.inv(offsets), tmap(lambda gp, gm: (gp - gm) / 2, plus_grads, minus_grads))
        curvature = gram(self.eigvecs, H_eigvecs)
        curvature = axes @ (curvature + curvature.T) / 2 @ axes.T  # [n, n] v_i^T H v_j
        step_grads = tmap(lambda gp, gm, g: (gp + gm - 2 * g) / per_pair(probe_variances, gp), plus_grads, minus_grads, grads)  # d(v_i^T H v_i)/d(params)
        curvature_ema = tmap(lambda total, C_grad: self.EMA * total + (1 - self.EMA) * C_grad, self.curvature_ema, step_grads)
        weight = self.EMA * self.ema_weight["weight"] + (1 - self.EMA)
        curvature_grads = tmap(lambda total: total / per_pair(weight, total), curvature_ema)
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)

        drift = sum((C_grad * reg_grads[name]).flatten(1).sum(1) for name, C_grad in curvature_grads.items())  # [n]
        slack = 2 / lr - self.wd - (curvature.diagonal() - lr * drift)
        variances = diagonal_sdcp(slack, lr / 2 * gram(curvature_grads, curvature_grads))  # along each axis
        direction = tmap(lambda g, C_grad: g + torch.tensordot(variances / 2, C_grad, 1), reg_grads, curvature_grads)
        probes = mix(axes, self.eigvecs)
        direction = newton_along(direction, [{name: v[i] for name, v in probes.items()} for i in range(n)], lr * (curvature.diagonal() + self.wd))
        params = tmap(lambda p, d: p - lr * d, self.params, direction)

        # gradient step of the covariance on the SDCP objective (on the axes; its gradient: cap - curvature), then its eigenvectors
        floor = self.BETA * lr * dot(direction, direction).sqrt()
        floored = variances.clamp_min(floor**2)
        scaled_grad = floored[:, None] * ((2 / lr - self.wd) * torch.eye(n).to(curvature) - curvature)
        next_variances, turned = torch.linalg.eigh(torch.diag(floored) - self.ALPHA * lr / 2 * (scaled_grad + scaled_grad.T))
        order = closest_axes(turned)
        next_offsets = next_variances[order].clamp_min(floor**2).sqrt()[:, None] * (turned.T[order] @ axes)

        next_eigvecs = [{name: H_u[i] for name, H_u in H_eigvecs.items()} for i in range(n)]  # one power iteration
        joins = bool((variances > 0).all())  # every axis oscillates: one more eigvec, from seeded noise
        if joins:
            generator = torch.Generator().manual_seed(n)
            next_eigvecs.append({name: torch.randn(p.shape, generator=generator).to(p) for name, p in self.params.items()})
        next_eigvecs = stack(gram_schmidt(next_eigvecs))
        rotation = gram(next_eigvecs, self.eigvecs)[:n, :n]  # onto the next eigvecs
        rotation = rotation @ (3 * torch.eye(n).to(rotation) - rotation.T @ rotation) / 2  # (closer to orthogonal: the rows stay orthogonal)
        next_offsets = next_offsets @ rotation.T
        if joins:
            next_offsets = bordered(next_offsets, floor)
            curvature_ema, weight = tmap(lambda total: torch.cat([total, torch.zeros_like(total[:1])]), curvature_ema), F.pad(weight, (0, 1))

        with torch.no_grad():
            residuals = tmap(lambda H_u, u: H_u - torch.tensordot(axes.T @ curvature @ axes, u, 1), H_eigvecs, self.eigvecs)  # off the eigvecs' span
            forces = [tmap(lambda C_grad: torch.tensordot(variances / 2, C_grad, 1), C_grads) for C_grads in (step_grads, curvature_grads)]
            per_eig = {
                "ritz_eigs": torch.linalg.eigvalsh(curvature).flip(0),
                "oscillation": variances.sqrt(),
                "probe": next_offsets.norm(dim=1),
                "eig_residual": (gram(residuals, residuals).diagonal() / gram(H_eigvecs, H_eigvecs).diagonal()).sqrt(),
            }
            stats = {f"{name}/{i + 1}": value for name, values in per_eig.items() for i, value in enumerate(values.unbind())}
            stats |= {f"force_norm/{name}": dot(force, force).sqrt() for name, force in zip(("step", "used"), forces)}
        return replace(
            self, params=params, eigvecs=next_eigvecs, offsets={"offsets": next_offsets}, curvature_ema=curvature_ema, ema_weight={"weight": weight}, stats=stats,
        )

    @property
    def stability_threshold(self) -> float:
        return 2.0
