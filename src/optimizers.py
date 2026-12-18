"""Optimizer states: the model parameters + the optimizer's tensors, and the step on them (`OptimState.step`, a pure function
of the state and the batch loss, so that MAGIC can differentiate through it), with the learning rate schedule."""

import math
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import Callable, ClassVar, Iterator, Iterable, Mapping, Self, Sequence

import torch
from torch import Tensor
from torch.func import grad, jvp, vmap
from torch.utils._pytree import tree_map as tmap

from src.sdcp import diagonal_sdcp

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
        lr = self.lr(t)
        buffer = tmap(lambda buf, g, p: self.MOMENTUM * buf + g + self.wd * p, self.buffer, grads, self.params)
        params = tmap(lambda p, buf: p - lr * buf, self.params, buffer)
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


def points_forward(forward_fn: Forward, points: dict[str, Tensor], weights: Tensor | None) -> tuple[Tensor, Tensor]:
    """`forward_fn` at each of the stacked `points` {name: [P, *shape]}: (losses [P], outputs [P, B, C])"""
    return vmap(lambda point: forward_fn(point, weights))(points)


compiled_points_forward = torch.compile(points_forward)  # (module-level: one cache for every step's `forward_fn`)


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
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)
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
            curvature_ema=curvature_ema, ema_weight=ema_weight, stats=stats,
        )

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}

    @property
    def stability_threshold(self) -> float:
        return 2 / self.SUBSTEPS


@dataclass(kw_only=True)
class EdgeFlowState(PointsState):
    """Central flow on one eigenvector u from 2 gradients, at `p +- sigma u`: their mean is the flow's direction with the variance
    of the last step, their difference is H u. The variance takes a gradient step on the SDCP objective."""

    ALPHA: ClassVar[float] = 1.0  # the variance's learning rate is ALPHA * lr * variance
    BETA: ClassVar[float] = 1.0  # sigma >= BETA * lr * |grads|
    INITIAL_SIGMA: ClassVar[float] = 1e-2  # of the first step only

    eigvecs: dict[str, Tensor] = group(lambda state: stack([normalized(random_like_params(state))]))  # {name: [1, *shape]} unit
    sigma: dict[str, Tensor] = group(lambda state: {"sigma": next(iter(state.params.values())).new_full((1,), state.INITIAL_SIGMA)})  # [1] oscillation std
    curvature: dict[str, Tensor] = group(lambda state: {"curvature": next(iter(state.params.values())).new_zeros(0)})  # [1] u^T H u of the last step, [0] before it

    def _points(self, t: int) -> list[dict[str, Tensor]]:
        """`p + sigma u`, `p - sigma u`"""
        offset = tmap(lambda u: self.sigma["sigma"] * u[0], self.eigvecs)
        return [tmap(lambda p, o: p + sign * o, self.params, offset) for sign in (1, -1)]

    def _reported(self, outputs: Sequence[StepOutput]) -> StepOutput:
        """The mean over the two points; the loss without its rise from the oscillation, sigma^2 / 2 * u^T H u"""
        (plus_grads, plus_loss, plus_out), (minus_grads, minus_loss, minus_out) = outputs
        eigvec = {name: u[0] for name, u in self.eigvecs.items()}
        rise = self.sigma["sigma"][0] / 4 * (dot(eigvec, plus_grads) - dot(eigvec, minus_grads))
        return tmap(lambda gp, gm: (gp + gm) / 2, plus_grads, minus_grads), (plus_loss + minus_loss) / 2 - rise, (plus_out + minus_out) / 2

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, sigma = self.lr(t), self.sigma["sigma"][0]
        plus_grads, minus_grads = point_grads
        eigvec = {name: u[0] for name, u in self.eigvecs.items()}
        grads = tmap(lambda gp, gm: (gp + gm) / 2, plus_grads, minus_grads)  # g + sigma^2 / 2 * d(u^T H u)/d(params)
        H_eigvec = tmap(lambda gp, gm: (gp - gm) / (2 * sigma), plus_grads, minus_grads)
        curvature = dot(eigvec, H_eigvec)  # u^T H u

        direction = tmap(lambda p, g: g + self.wd * p, self.params, grads)
        direction = newton_along(direction, [eigvec], (lr * (curvature + self.wd))[None])
        params = tmap(lambda p, d: p - lr * d, self.params, direction)

        # gradient step on the SDCP objective
        curvature_change = (curvature - self.curvature["curvature"]).sum()  # (0 at the first step)
        sdcp_grad = 2 / lr - self.wd - (curvature + curvature_change)
        variance = sigma**2 * (1 - self.ALPHA * lr * sdcp_grad)
        floor = self.BETA * lr * dot(grads, grads).sqrt()
        next_sigma = variance.clamp_min(floor**2).sqrt()

        with torch.no_grad():
            stats = {
                "sharpness/1": curvature, "oscillation/1": next_sigma,
                "eig_residual/1": eig_residual(eigvec, H_eigvec),
            }
        return replace(
            self, params=params, eigvecs=stack([normalized(H_eigvec)]), sigma={"sigma": next_sigma[None]},
            curvature={"curvature": curvature[None]}, stats=stats,
        )

    @property
    def stability_threshold(self) -> float:
        return 2
