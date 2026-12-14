"""Optimizer states: the model parameters + the optimizer's tensors, and the step on them (`OptimState.step`, a pure function
of the state and the batch loss, so that MAGIC can differentiate through it), with the learning rate schedule."""

import itertools
import math
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import Callable, ClassVar, Iterator, Iterable, Mapping, Self, Sequence

import torch
from torch import Tensor
from torch.utils._pytree import tree_map as tmap

from src.sdcp import diagonal_sdcp, sdcp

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


def stack(vectors: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """[{name: [*shape]}] -> {name: [k, *shape]}"""
    return tmap(lambda *v: torch.stack(v), *vectors)


def backward(stepped: "OptimState", d_stepped: "OptimState", inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """d_stepped -> d_inputs through the graph of `stepped` (kept)"""
    outputs, d_outputs = zip(*[(s, d) for s, d in zip(stepped, d_stepped) if s.requires_grad])  # (the others: constants of the step)
    return torch.autograd.grad(outputs, inputs, d_outputs, retain_graph=True, materialize_grads=True)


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


def random_basis(state: "OptimState") -> dict[str, Tensor]:
    """Seeded orthonormal vectors like the params {name: [N_EIGS, *shape]}"""
    noise = random_like_params(state, state.N_EIGS)
    return stack(gram_schmidt([{k: v[i] for k, v in noise.items()} for i in range(state.N_EIGS)]))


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

    params: dict[str, Tensor] = field(metadata={"kind": "group"})  # model parameters
    lr: LRSchedule
    wd: float = 0.0  # weight decay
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
        return self._pullback(self.step(t, forward_fn, weights, create_graph=True)[0], weights)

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


def floored(sigma: Tensor, min_std: float) -> Tensor:
    """`sigma` [k, k] with its singular values floored at `min_std` (the floor itself is not differentiated: straight-through)"""
    P, std, Qh = torch.linalg.svd(sigma.detach())
    return sigma + ((P * std.clamp_min(min_std)) @ Qh - sigma.detach())


@dataclass(kw_only=True)
class PointsState(OptimState):
    """A step that uses the loss only through its gradients at `_points()`, so `vjp` holds one loss graph at a time
    NOTE: every pullback call re-builds the graphs (only one at a time)
          a future extension should fix this
    NOTE: there's an extra "detached" forward to allow only one graph to be alive at a time
    """

    def _points(self) -> list[dict[str, Tensor]]:
        """The params the gradients are taken at, attached to the state"""
        raise NotImplementedError

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        """The state after step `t` with the gradients at each point"""
        raise NotImplementedError

    def _point_outputs(self, forward_fn: Forward, weights: Tensor | None, create_graph: bool = False) -> Iterator[StepOutput]:
        for point in self._points():
            loss, out = forward_fn(point, weights)
            yield torch.autograd.grad(loss, self.params, create_graph=create_graph), loss, out

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The outputs are averaged over the points"""
        grads, losses, outs = zip(*self._point_outputs(forward_fn, weights, create_graph))
        mean = lambda *values: sum(values) / len(values)
        return self._points_update(t, grads), tmap(mean, *grads), mean(*losses), mean(*outs)

    def vjp(self, t: int, forward_fn: Forward, weights: Tensor, next_state: OptimState | None = None) -> Pullback:
        """Sum over the points of (d_next_state -> d_grads, through `_points_update`) then (d_grads -> d_state, d_weights, through the point's graph)"""
        grads = [tmap(lambda g: g.detach().requires_grad_(), g) for g, _, _ in self._point_outputs(forward_fn, weights)]
        stepped = self._points_update(t, grads)
        inputs = [*self, weights]

        def pullback(d_stepped: OptimState) -> tuple[OptimState, Tensor]:
            d_inputs_and_grads = backward(stepped, d_stepped, [*inputs, *(g for point_grads in grads for g in point_grads.values())])
            d_inputs, d_grads = d_inputs_and_grads[: len(inputs)], iter(d_inputs_and_grads[len(inputs) :])
            for point_grads, _, _ in self._point_outputs(forward_fn, weights, create_graph=True):
                d_point_grads = [next(d_grads) for _ in point_grads]
                through_point = torch.autograd.grad(  # (retain_graph: the points share the graph of their offsets)
                    list(point_grads.values()), inputs, d_point_grads, retain_graph=True, materialize_grads=True
                )
                d_inputs = [d + d_point for d, d_point in zip(d_inputs, through_point)]
            return self.unflatten(d_inputs[:-1]), d_inputs[-1]

        return pullback


@dataclass(kw_only=True)
class EdgeFlowState(PointsState):
    """Edge Flow (Marion 2026, Algorithm 1) with two modifications:
        - Track the top N_EIGS eigenspace, with a full oscillation covariance on it
        - Approximate `Hv = (grad L(p + v) - grad L(p - v)) / 2`
    The cost is `2 * N_EIGS` model calls per step; no higher derivatives.
    """

    N_EIGS: ClassVar[int] = 2
    SUBSTEPS: ClassVar[int] = 1
    MIN_EPS: ClassVar[float] = 1e-3  # std floor of the oscillation

    eigvecs: dict[str, Tensor] = group(random_basis)  # {name: [k, *shape]} gram_schmidt basis of the eigenspace
    sigma: dict[str, Tensor] = group(lambda state: {"sigma": state.MIN_EPS * torch.eye(state.N_EIGS).to(next(iter(state.params.values())))})
    # {"sigma": [k, k]} the oscillation vectors (rows) on `eigvecs`: the covariance there is sigma^T sigma

    def _vectors(self) -> list[dict[str, Tensor]]:
        """The oscillation vectors: the rows of sigma on `eigvecs`"""
        return [tmap(lambda u: torch.tensordot(row, u, 1), self.eigvecs) for row in self.sigma["sigma"]]

    def _points(self) -> list[dict[str, Tensor]]:
        """`p +- sqrt(k) * v` for each oscillation vector: `E[d] = 0` and `E[dd^T] = sigma^T sigma` for the offsets `d^T eigvecs`"""
        scale = self.N_EIGS**0.5
        return [tmap(lambda p, v: p + sign * scale * v, self.params, vector) for vector in self._vectors() for sign in (1, -1)]

    @torch.no_grad()
    def _stats(self, sigma: Tensor, coefficients: Tensor, H_coefficients: Tensor) -> dict[str, Tensor]:
        """Along the principal oscillation directions w_i of `sigma` (its right singular vectors, largest std first):
        - sharpness/i: |H w_i|; eig_residual/i: sin of the angle between w_i and H w_i; sigma/i: the std
        `(H_)coefficients`: [k, k] of the oscillation vectors and H @ them on the new eigvecs"""
        P = torch.linalg.svd(sigma).U
        principal, H_principal = P.T @ coefficients, P.T @ H_coefficients  # rows: std_i * w_i and H of it
        norms, H_norms = principal.norm(dim=1), H_principal.norm(dim=1)
        cosine = (principal * H_principal).sum(1) / (norms * H_norms)
        per_eig = {"sharpness": H_norms / norms, "eig_residual": (1 - cosine.pow(2)).clamp_min(0).sqrt(), "sigma": norms}
        return {f"{name}/{i + 1}": s for name, values in per_eig.items() for i, s in enumerate(values.unbind())}

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, rho = self.lr(t), self.lr(t) / self.SUBSTEPS  # Edge-Flow step size
        vectors, scale = self._vectors(), self.N_EIGS**0.5
        H_vectors = [  # H v = (grad L(p + scale * v) - grad L(p - scale * v)) / (2 * scale)
            tmap(lambda plus, minus, v: (plus - minus) / (2 * scale) + self.wd * v, plus_grads, minus_grads, vector)
            for plus_grads, minus_grads, vector in zip(point_grads[::2], point_grads[1::2], vectors)
        ]
        grads = tmap(lambda *g: sum(g) / len(g), *point_grads)

        eigvecs = stack(gram_schmidt(H_vectors))
        # [k, k]: the oscillation vectors and H @ them on the new eigvecs
        coefficients, H_coefficients = (
            sum(stack(vector_list)[k].flatten(1) @ eigvecs[k].flatten(1).T for k in eigvecs) for vector_list in (vectors, H_vectors)
        )
        # v <- v + rho * (H v - 2 / lr * v) on the new eigvecs
        sigma = floored((1 - 2 * rho / lr) * coefficients + rho * H_coefficients, self.MIN_EPS)
        params = tmap(lambda p, g: p - rho * (g + self.wd * p), self.params, grads)

        stats = self._stats(self.sigma["sigma"].detach(), coefficients.detach(), H_coefficients.detach())
        return replace(self, params=params, eigvecs=eigvecs, sigma={"sigma": sigma}, stats=stats)

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}

    @property
    def stability_threshold(self) -> float:
        """2 / eta on the scale of the step rho"""
        return 2 / self.SUBSTEPS


@dataclass(kw_only=True)
class MixedFlowState(PointsState):
    """Central flow on N_EIGS tracked eigenvectors without higher derivatives: H u_i and d(u_i^T H u_j)/d(params) by finite
    differences (`1 + 2k + k(k-1)/2` gradients), the full SDCP, then one power iteration (Gram-Schmidt of the H u_i)"""

    N_EIGS: ClassVar[int] = 2
    SUBSTEPS: ClassVar[int] = 1  # not implemented
    EPS: ClassVar[float] = 1e-2  # finite-difference offset along each eigvec

    eigvecs: dict[str, Tensor] = group(random_basis)  # {name: [k, *shape]} orthonormal

    def _pairs(self) -> list[tuple[int, int]]:
        return list(itertools.combinations(range(self.N_EIGS), 2))

    def _points(self) -> list[dict[str, Tensor]]:
        """`p`, then `p +- EPS u_i` for each eigvec, then `p + EPS (u_i + u_j)` for each pair i < j"""
        offsets = [tmap(lambda u: self.EPS * u[i], self.eigvecs) for i in range(self.N_EIGS)]
        axis_points = [tmap(lambda p, o: p + sign * o, self.params, offset) for offset in offsets for sign in (1, -1)]
        pair_points = [tmap(lambda p, o_i, o_j: p + o_i + o_j, self.params, offsets[i], offsets[j]) for i, j in self._pairs()]
        return [self.params, *axis_points, *pair_points]

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The outputs are those at `p`"""
        outputs = list(self._point_outputs(forward_fn, weights, create_graph))
        return self._points_update(t, [grads for grads, _, _ in outputs]), *outputs[0]

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, k = self.lr(t), self.N_EIGS
        grads, plus_grads, minus_grads, pair_grads = (
            point_grads[0], point_grads[1 : 2 * k : 2], point_grads[2 : 2 * k + 1 : 2], point_grads[2 * k + 1 :]
        )
        eigvecs = [{name: u[i] for name, u in self.eigvecs.items()} for i in range(k)]

        H_eigvecs = [tmap(lambda gp, gm: (gp - gm) / (2 * self.EPS), plus, minus) for plus, minus in zip(plus_grads, minus_grads)]
        curvatures = torch.stack([torch.stack([dot(u, H_u) for H_u in H_eigvecs]) for u in eigvecs])  # [k, k] u_i^T H u_j
        curvatures = (curvatures + curvatures.T) / 2
        # d(u_i^T H u_j) / d(params): second differences on the diagonal, one-sided mixed differences off it
        rows = [[None] * k for _ in range(k)]
        for i, (plus, minus) in enumerate(zip(plus_grads, minus_grads)):
            rows[i][i] = tmap(lambda gp, gm, g: (gp + gm - 2 * g) / self.EPS**2, plus, minus, grads)
        for (i, j), both in zip(self._pairs(), pair_grads):
            rows[i][j] = rows[j][i] = tmap(
                lambda g_ij, g_i, g_j, g: (g_ij - g_i - g_j + g) / self.EPS**2, both, plus_grads[i], plus_grads[j], grads
            )
        curvature_grads = stack([stack(row) for row in rows])  # {name: [k, k, *shape]}
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)

        flat_grads = {name: C_grad.flatten(2) for name, C_grad in curvature_grads.items()}  # [k, k, #params]
        drift = sum(C_grad @ reg_grads[name].flatten() for name, C_grad in flat_grads.items())  # [k, k]
        gram = sum(torch.einsum("ijp,klp->ijkl", C_grad, C_grad) for C_grad in flat_grads.values())  # [k, k, k, k]
        edge = torch.eye(k).to(curvatures) * (2 / lr - self.wd)
        covariance = sdcp(edge - (curvatures - lr * drift), lr / 2 * gram)  # of the oscillation on the eigvecs
        params = tmap(
            lambda p, g, C_grad: p - lr * (g + torch.tensordot(covariance, C_grad, 2) / 2),
            self.params, reg_grads, curvature_grads,
        )

        with torch.no_grad():
            H_norms = torch.stack([dot(H_u, H_u).sqrt() for H_u in H_eigvecs])
            per_eig = {
                "sharpness": torch.linalg.eigvalsh(curvatures).flip(0),  # Ritz values on the eigvecs
                "oscillation": torch.linalg.eigvalsh(covariance).flip(0).clamp_min(0).sqrt(),  # std along each oscillation direction
                "eig_percentage": curvatures.diagonal() / H_norms,
                "eig_update": torch.stack([dot(u, params) - dot(u, self.params) for u in eigvecs]),  # the step along each eigvec
            }
            stats = {f"{name}/{i + 1}": value for name, values in per_eig.items() for i, value in enumerate(values.unbind())}
        return replace(self, params=params, eigvecs=stack(gram_schmidt(H_eigvecs)), stats=stats)

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class FastFlowState(EdgeFlowState):
    """Central flow without higher derivatives (`2 * N_EIGS + 1` gradients per step): the oscillation vectors are Edge Flow's
    (rows of `sigma` on `eigvecs`), their variances solve the SDCP on the curvatures along them only"""

    MIN_EPS: ClassVar[float] = 1e-2  # oscillation + finite differences floor

    def _points(self) -> list[dict[str, Tensor]]:
        """`p`, then `p +- v_i` for each oscillation vector"""
        return [self.params] + [tmap(lambda p, v: p + sign * v, self.params, vector) for vector in self._vectors() for sign in (1, -1)]

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The outputs are those at `p`"""
        outputs = list(self._point_outputs(forward_fn, weights, create_graph))
        return self._points_update(t, [grads for grads, _, _ in outputs]), *outputs[0]

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        lr, rho, vectors = self.lr(t), self.lr(t) / self.SUBSTEPS, self._vectors()
        grads, plus_grads, minus_grads = point_grads[0], point_grads[1::2], point_grads[2::2]
        sq_norms = self.sigma["sigma"].pow(2).sum(1)  # [k] |v_i|^2

        H_vectors = [tmap(lambda gp, gm: (gp - gm) / 2, plus, minus) for plus, minus in zip(plus_grads, minus_grads)]
        curvatures = torch.stack([dot(v, H_v) for v, H_v in zip(vectors, H_vectors)]) / sq_norms  # [k] w_i^T H w_i, w_i = v_i / |v_i|
        curvature_grads = [  # d(w_i^T H w_i) / d(params)
            tmap(lambda gp, gm, g: (gp + gm - 2 * g) / sq_norm, plus, minus, grads) for plus, minus, sq_norm in zip(plus_grads, minus_grads, sq_norms)
        ]
        reg_grads = tmap(lambda p, g: g + self.wd * p, self.params, grads)

        drift = torch.stack([dot(C_grad, reg_grads) for C_grad in curvature_grads])  # [k]
        gram = torch.stack([torch.stack([dot(C_grad, other) for other in curvature_grads]) for C_grad in curvature_grads])  # [k, k]
        variances = diagonal_sdcp(2 / lr - self.wd - (curvatures - rho * drift), rho / 2 * gram)  # along each w_i
        params = tmap(
            lambda p, g, *C_grads: p - rho * (g + sum(variance / 2 * C_grad for variance, C_grad in zip(variances, C_grads))),
            self.params, reg_grads, *curvature_grads,
        )

        eigvecs = stack(gram_schmidt(H_vectors))
        # [k, k]: the oscillation vectors and H @ them on the new eigvecs
        coefficients, H_coefficients = (
            sum(stack(vector_list)[k].flatten(1) @ eigvecs[k].flatten(1).T for k in eigvecs) for vector_list in (vectors, H_vectors)
        )
        # directions: Edge Flow's v <- v + rho * (H v - 2 / lr * v); norms: the SDCP's stds (clamp: sqrt differentiable at 0)
        directions = (1 - 2 * rho / lr) * coefficients + rho * (H_coefficients + self.wd * coefficients)
        directions = directions / directions.norm(dim=1, keepdim=True)
        sigma = floored(variances.clamp_min(1e-30).sqrt()[:, None] * directions, self.MIN_EPS)

        with torch.no_grad():
            H_norms = torch.stack([dot(H_v, H_v).sqrt() for H_v in H_vectors])
            per_eig = {"sharpness": curvatures, "oscillation": variances.sqrt(), "eig_percentage": curvatures * sq_norms.sqrt() / H_norms}
            stats = {f"{name}/{i + 1}": value for name, values in per_eig.items() for i, value in enumerate(values.unbind())}
            covariance = sigma.T @ sigma  # of the oscillation on the new eigvecs
            scales = covariance.diagonal().sqrt()
            correlations = covariance / (scales[:, None] * scales[None, :])
            stats |= {f"correlation/{i + 1}-{j + 1}": correlations[i, j] for i in range(self.N_EIGS) for j in range(i + 1, self.N_EIGS)}
        return replace(self, params=params, eigvecs=eigvecs, sigma={"sigma": sigma}, stats=stats)
