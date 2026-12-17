"""The optimizer states whose step uses Hessian-vector products (`SecondOrderState`): sharpness-aware, central flow and Newton steps."""

from dataclasses import dataclass, replace
from functools import partial
from typing import ClassVar, Mapping, Callable, NamedTuple, Self, Sequence

import torch
from torch import Tensor
from torch.func import grad, grad_and_value, jvp
from torch.utils._pytree import tree_map as tmap

from src.sdcp import minres
from src.lobpcg import flatten, hessian_eigs, unflatten
from src.objective import HVP, hvp_from_forward, hvp_from_grads
from src.optimizers import Forward, OptimState, Pullback, StepOutput, aux, dot, random_like_params, zeros_like_params
from src.sdcp import sdcp


class Implicit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adjoint, n_inputs, *tensors):
        ctx.adjoint = adjoint
        return tuple(x.view_as(x) for x in tensors[n_inputs:])

    @staticmethod
    def backward(ctx, *d_outputs):
        return None, None, *ctx.adjoint(*d_outputs), *[None] * len(d_outputs)


def implicit(inputs: Sequence[Tensor], outputs: Sequence[Tensor], adjoint: Callable[..., Sequence[Tensor]]) -> tuple[Tensor, ...]:
    """`outputs` (computed without a graph) as a differentiable function of `inputs`: the backward is `adjoint(*d_outputs) -> d_inputs`"""
    return Implicit.apply(adjoint, len(inputs), *inputs, *outputs)


class Loss(NamedTuple):
    """A step's loss `forward_fn(params, weights)[0]` as a function of detached tensors, for torch.func"""

    forward_fn: Forward
    params: dict[str, Tensor]
    weights: Tensor


def curvature(forward_fn: Forward, params: dict[str, Tensor], weights: Tensor, u: dict[str, Tensor], v: dict[str, Tensor]) -> Tensor:
    """u^T H v of the loss, in forward mode"""
    loss_fn = lambda p: forward_fn(p, weights)[0]
    return jvp(lambda p: jvp(loss_fn, (p,), (v,))[1], (params,), (u,))[1]


def curvature_grad(forward_fn: Forward, params: dict[str, Tensor], weights: Tensor, u: dict[str, Tensor], v: dict[str, Tensor]):
    """(d(u^T H v)/d(params, weights), u^T H v)"""
    return grad_and_value(lambda p, w: curvature(forward_fn, p, w, u, v), argnums=(0, 1))(params, weights)


def curvature_grad_vjp(
    forward_fn: Forward, params: dict[str, Tensor], weights: Tensor, u: dict[str, Tensor], v: dict[str, Tensor],
    d_curvature: Tensor, d_curvature_grad: dict[str, Tensor],
):
    """Adjoint of u^T H v and its gradient to the params at the cotangents `d_curvature`, `d_curvature_grad`: d/d(params, weights, u, v)"""
    def cotangent_product(p, w, u, v):
        value, directional = jvp(lambda q: curvature(forward_fn, q, w, u, v), (p,), (d_curvature_grad,))
        return d_curvature * value + directional

    return grad(cotangent_product, argnums=(0, 1, 2, 3))(params, weights, u, v)


def standard(tensor: Tensor) -> Tensor:
    """A copy that is no view and has the default strides (torch.compile recompiles for other strides, of the view's base too)"""
    return tensor.clone(memory_format=torch.contiguous_format)


def chunked_hvp(hvp_fn: HVP, chunk_size: int = 3) -> HVP:
    """`hvp_fn` on V [m, ...] in calls of `chunk_size` vectors (the last one: the rest)"""
    def chunked(V: dict[str, Tensor], create_graph: bool = False) -> dict[str, Tensor]:
        chunks = [
            hvp_fn({k: standard(v) for k, v in zip(V, chunk)}, create_graph)
            for chunk in zip(*(v.split(chunk_size) for v in V.values()))
        ]
        return {k: torch.cat([chunk[k] for chunk in chunks]) for k in V}

    return chunked


COMPILED = {fn: torch.compile(fn) for fn in (curvature_grad, curvature_grad_vjp)}  # (module-level: one cache for every step)


@dataclass(kw_only=True)
class SecondOrderState(OptimState):
    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The grads always have their graph (for the HVPs); `create_graph` is of the HVPs"""
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=True)
        return self._update(t, grads, create_graph), grads, loss, out

    def _update(self, t: int, grads: dict[str, Tensor], create_graph: bool = False) -> Self:
        raise NotImplementedError

    def vjp(self, t: int, forward_fn: Forward, weights: Tensor, next_state: OptimState | None = None) -> Pullback:
        """Autograd through the step"""
        return self._pullback(self.step(t, forward_fn, weights, create_graph=True)[0], weights)

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class SharpnessState(SecondOrderState):
    """SGD with step size `lr * 2 / sharpness`.
    Sharpness is computed with its graph, allowing backprop through a step"""

    N_ITERS: ClassVar[int] = 1  # update sharpness every N_ITERS
    MAX_SHARPNESS: ClassVar[float] = 1000.0
    eigvec: dict[str, Tensor] = aux(random_like_params)  # top eigenvector (warm start)

    def _update(self, t: int, grads: dict[str, Tensor], create_graph: bool = False) -> Self:
        if t % self.N_ITERS == 0:
            hvp_fn = hvp_from_grads(grads, self.params)
            sharpness, eigvec, eig_iters = hessian_eigs(hvp_fn, self.eigvec, batched=False)
            assert sharpness.item() <= self.MAX_SHARPNESS, "sharpness threshold exceeded"
            if create_graph:
                sharpness = dot(eigvec, hvp_fn(eigvec, create_graph=True))  # S = v^T H v
        else:
            sharpness, eig_iters, eigvec = self.stats["eig/1"], self.stats["eig_iters"], self.eigvec
        step_size = self.lr(t) * 2 / sharpness
        params = tmap(lambda p, g: p - step_size * (g + self.wd * p), self.params, grads)
        stats = {"eig/1": sharpness.detach(), "eig_iters": torch.full_like(sharpness.detach(), eig_iters)}
        return replace(self, params=params, eigvec=eigvec, stats=stats)

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """The step size with the last step's sharpness (lr before the first step)"""
        step_size = self.lr(t) * 2 / self.stats["eig/1"] if "eig/1" in self.stats else self.lr(t)
        return {k: step_size for k in self.params}


@dataclass(kw_only=True)
class CentralFlowState(SecondOrderState):
    """Central flow of GD with learning rate `lr` (Cohen et al. 2024, arXiv:2410.24206)
        params <- params - lr / SUBSTEPS * (grads + 1/2 * d<Sigma, H>/d(params))
    Sigma = U X U^T, the covariance of GD's oscillations: U the critical eigenvectors (LOBPCG every step, warm-started from
    `eigvecs`), X the `sdcp` solution that keeps U^T H U <= 2 / lr after the step. The eigenvectors and the pair curvatures
    are `implicit` functions of the params and weights, so the step is differentiable."""

    N_EIGS: ClassVar[int] = 8  # at most this many critical eigenvalues
    THRESHOLD: ClassVar[float] = 1.95  # an eigenvalue is critical above THRESHOLD / lr
    EIG_RTOL: ClassVar[float] = 1e-3  # of LOBPCG
    VJP_RTOL: ClassVar[float] = 1e-3  # of MINRES
    SUBSTEPS: ClassVar[int] = 4
    STATEFUL: ClassVar[bool] = False  # the step's third derivatives by stateful autograd through the gradients' graph (default: torch.func)

    eigvecs: dict[str, Tensor] = aux(lambda state: random_like_params(state, 1))  # {name: [n, *shape]}, largest eigenvalues first
    curvatures: dict[str, Tensor] = aux()  # {"curvatures": [k, k]} u_i^T H u_j
    curvature_grads: dict[str, Tensor] = aux()  # {name: [k, k, *shape]}
    compile: bool = False  # torch.compile the torch.func derivatives (HVPs, third and fourth)

    @property
    def n_critical(self) -> int:
        """The number of critical eigenvalues of the last step"""
        return len(self.curvatures["curvatures"]) if self.curvatures else 0

    @property
    def critical(self) -> dict[str, Tensor]:
        """The critical eigenvectors of the last step {name: [n, *shape]}"""
        return {k: v[: self.n_critical] for k, v in self.eigvecs.items()}

    def _hvp_fn(self, forward_fn: Forward, weights: Tensor) -> HVP:
        """V [m, ...] -> H V by torch.func (no graph)"""
        return chunked_hvp(hvp_from_forward(lambda p: forward_fn(p, weights), self.params, self.compile))

    def _top_eigs(self, t: int, forward_fn: Forward, weights: Tensor, known: Self | None) -> tuple[Tensor, dict[str, Tensor], int, int]:
        """(eigenvalues, eigenvectors, LOBPCG iterations, number of critical eigenvalues): LOBPCG from the warm start, or the
        critical ones of `known`"""
        if known is not None:
            n = known.n_critical
            eigvals = torch.stack([known.stats[f"eig/{i + 1}"] for i in range(n)]) if n else weights.new_zeros(0)
            return eigvals, known.critical, 0, n
        with torch.no_grad():  # (`forward_fn` may hold tensors that require grad)
            eigvals, eigvecs, eig_iters = hessian_eigs(self._hvp_fn(forward_fn, weights), self.eigvecs, rtol=self.EIG_RTOL)
        n_critical = int((eigvals + self.wd > self.THRESHOLD / self.lr(t)).sum())
        assert n_critical <= self.N_EIGS, f"step {t}: more than N_EIGS = {self.N_EIGS} critical eigenvalues"
        return eigvals, eigvecs, eig_iters, n_critical

    def _warm_start(self, eigvecs: dict[str, Tensor], n_critical: int) -> dict[str, Tensor]:
        """Add an eigenvector (if needed) for the next step"""
        n_old = len(next(iter(eigvecs.values())))
        n_new = min(n_critical + 1, self.N_EIGS + 1) - n_old
        if n_new <= 0:
            return {k: v[: n_old + n_new] for k, v in eigvecs.items()}
        g = torch.Generator().manual_seed(0)
        return {
            k: torch.cat([v, torch.randn(n_new, *v.shape[1:], generator=g).to(v.device, v.dtype)])
            for k, v in eigvecs.items()
        }

    def _eigvecs_vjp(self, hvp_fn: HVP, loss: Loss, U: dict[str, Tensor], eigvals: Tensor, *d_U: Tensor) -> list[Tensor]:
        """Adjoint of the eigenvectors U {name: [k, *shape]} at the cotangents `d_U` by implicit differentiation, off their
        span (the step depends only on it): v^T dU/dx = [(lam - H)^-1 v] dH U, the IVHP by MINRES + projection, then
        `sum_i d(z_i^T H u_i)` to the params and weights"""
        shapes = {name: p.shape for name, p in self.params.items()}
        U_flat = flatten(U)  # [#params, k]
        off_span = lambda V: V - U_flat @ (U_flat.T @ V)
        minus_H = lambda V: -off_span(flatten(hvp_fn(unflatten(off_span(V), shapes))))
        Z = off_span(minres(minus_H, off_span(flatten(dict(zip(U, d_U)))), shift=eigvals, rtol=self.VJP_RTOL)[0])
        Z = unflatten(Z, shapes)
        grad_fn = COMPILED[curvature_grad] if self.compile else curvature_grad
        d_leaves = [x.new_zeros(x.shape) for x in (*loss.params.values(), loss.weights)]
        for i in range(len(eigvals)):
            (d_params, d_weights), _ = grad_fn(*loss, tmap(lambda z: standard(z[i]), Z), tmap(lambda u: standard(u[i]), U))
            for total, d_pair in zip(d_leaves, (*d_params.values(), d_weights)):
                total += d_pair
        return d_leaves

    def _pair_curvature(self, loss: Loss, hvp_fn: HVP, u: dict[str, Tensor], v: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """u^T H v [] and its gradient {name: [*shape]} (no graph): by torch.func, or `STATEFUL` through the gradients' graph `hvp_fn`"""
        if self.STATEFUL:
            H_v = hvp_fn(v, create_graph=True)
            grads = torch.autograd.grad(list(H_v.values()), list(self.params.values()), [u[k] for k in H_v], retain_graph=True)
            return dot(u, H_v).detach(), dict(zip(self.params, grads))
        fn = COMPILED[curvature_grad] if self.compile else curvature_grad
        with torch.no_grad():  # (`forward_fn` may hold tensors that require grad)
            (curvature_grads, _), curvature_value = fn(*loss, u, v)
        return curvature_value, curvature_grads

    @staticmethod
    def _symmetric(pairs: Tensor, k: int) -> Tensor:
        """[#pairs, ...] over the pairs i <= j in row order -> [k, k, ...] with [i, j] = [j, i]"""
        rows, cols = torch.triu_indices(k, k, device=pairs.device)
        symmetric = pairs.new_zeros(k, k, *pairs.shape[1:])
        symmetric[rows, cols] = symmetric[cols, rows] = pairs
        return symmetric

    def _pair_curvatures(self, loss: Loss, hvp_fn: HVP, critical: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """u_i^T H u_j [k, k] and their gradients {name: [k, k, *shape]}, one pair at a time (no graph)"""
        k = len(next(iter(critical.values())))
        pairs = [
            self._pair_curvature(loss, hvp_fn, tmap(lambda u: standard(u[i]), critical), tmap(lambda u: standard(u[j]), critical))
            for i, j in torch.triu_indices(k, k).T.tolist()
        ]
        curvatures = self._symmetric(torch.stack([curvature for curvature, _ in pairs]), k)
        curvature_grads = {name: self._symmetric(torch.stack([grads[name] for _, grads in pairs]), k) for name in critical}
        return curvatures, curvature_grads

    def _pair_curvatures_vjp(self, loss: Loss, critical: dict[str, Tensor], d_curvatures: Tensor, *d_curvature_grads: Tensor) -> list[Tensor]:
        """Adjoint of `_pair_curvatures`: d(params, weights, critical), one pair at a time (fourth order)"""
        k = len(d_curvatures)
        vjp_fn = COMPILED[curvature_grad_vjp] if self.compile else curvature_grad_vjp
        symmetrize = lambda d, i, j: d[i, j] if i == j else d[i, j] + d[j, i]  # curvatures[i, j] == curvatures[j, i]
        d_leaves = [x.new_zeros(x.shape) for x in (*loss.params.values(), loss.weights)]
        d_critical = tmap(torch.zeros_like, critical)
        for i, j in torch.triu_indices(k, k).T.tolist():
            d_params, d_weights, d_u, d_v = vjp_fn(
                *loss,
                tmap(lambda u: standard(u[i]), critical), tmap(lambda u: standard(u[j]), critical),
                standard(symmetrize(d_curvatures, i, j)),
                {name: standard(symmetrize(d, i, j)) for name, d in zip(critical, d_curvature_grads)},
            )
            for total, d_pair in zip(d_leaves, (*d_params.values(), d_weights)):
                total += d_pair
            for name, total in d_critical.items():
                total[i] += d_u[name]
                total[j] += d_v[name]
        return [*d_leaves, *d_critical.values()]

    def _flow_update(
        self, t: int, grads: dict[str, Tensor], curvatures: Tensor, curvature_grads: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], Tensor]:
        """A central flow step `loss_grads + <curvature_grads, X> / 2`, where X solves the SDCP"""
        lr, step_size = self.lr(t), self.lr(t) / self.SUBSTEPS
        k = len(curvatures)
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        flat_grads = {name: C_grad.flatten(2) for name, C_grad in curvature_grads.items()}  # [k, k, #params]
        drift = sum(C_grad @ reg_grads[name].flatten() for name, C_grad in flat_grads.items())  # [k, k]
        gram = sum(torch.einsum("ijp,klp->ijkl", C_grad, C_grad) for C_grad in flat_grads.values())  # [k, k, k, k]
        edge = torch.eye(k).to(curvatures) * (2 / lr - self.wd)
        X = sdcp(edge - (curvatures - step_size * drift), step_size / 2 * gram)
        params = tmap(lambda p, g, C_grad: p - step_size * (g + torch.tensordot(X, C_grad, 2) / 2), self.params, reg_grads, curvature_grads)
        return params, X

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        return self._step(t, forward_fn, weights)

    def vjp(self, t: int, forward_fn: Forward, weights: Tensor, next_state: OptimState | None = None) -> Pullback:
        """The step again with its graph, from the eigenpairs and curvatures of `next_state` = what `step` returned (required)"""
        assert isinstance(next_state, CentralFlowState), "the central flow backward needs the state `step` returned"
        return self._pullback(self._step(t, forward_fn, weights, known=next_state)[0], weights)

    def _step(self, t: int, forward_fn: Forward, weights: Tensor, known: Self | None = None) -> tuple[Self, *StepOutput]:
        """`step`; `known`: the state it returned, whose eigenpairs and curvatures are reused"""
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=True)
        leaves = [*self.params.values(), weights]
        detached = Loss(forward_fn, tmap(Tensor.detach, self.params), weights.detach())
        eigvals, eigvecs, eig_iters, n = self._top_eigs(t, forward_fn, weights, known)
        if n == 0:
            curvatures, curvature_grads, X = eigvals.new_zeros(0, 0), {}, torch.zeros(0, 0)
            rho = self.lr(t) / self.SUBSTEPS
            params = tmap(lambda p, g: p - rho * (g + self.wd * p), self.params, grads)
        else:
            critical = {k: v[:n] for k, v in eigvecs.items()}
            adjoint = partial(self._eigvecs_vjp, self._hvp_fn(forward_fn, weights), detached, critical, eigvals[:n])
            critical = dict(zip(critical, implicit(leaves, list(critical.values()), adjoint)))
            if known is None:
                curvatures, curvature_grads = self._pair_curvatures(detached, hvp_from_grads(grads, self.params), tmap(Tensor.detach, critical))
            else:
                curvatures, curvature_grads = known.curvatures["curvatures"], known.curvature_grads
            adjoint = partial(self._pair_curvatures_vjp, detached, tmap(Tensor.detach, critical))
            curvatures, *grads_list = implicit([*leaves, *critical.values()], [curvatures, *curvature_grads.values()], adjoint)
            params, X = self._flow_update(t, grads, curvatures, dict(zip(critical, grads_list)))
        variances = torch.linalg.eigvalsh(X.detach()).flip(0).to(eigvals)  # along each oscillation direction, largest first
        stats = {f"eig/{i + 1}": eig for i, eig in enumerate(eigvals)} | {
            "eig_iters": eigvals.new_full((), eig_iters), "n_critical": eigvals.new_full((), n),
            "oscillation": variances.sum().sqrt(),  # total std (like the Staggered Flow's sigma): GD's mean loss is ~ loss + oscillation^2 / lr
        } | {f"oscillation/{i + 1}": variance.clamp_min(0).sqrt() for i, variance in enumerate(variances)}
        new_state = replace(
            self, params=params, eigvecs=self._warm_start(eigvecs, n), stats=stats,
            curvatures={"curvatures": curvatures.detach()}, curvature_grads=tmap(Tensor.detach, curvature_grads),
        )
        return new_state, grads, loss, out

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}


@dataclass(kw_only=True)
class NewtonState(SecondOrderState):
    """Damped Newton: `params <- params - lr * (H + shift I)^-1 (grads + wd * params)`,
    `shift = max(-2 min_eig, 0) + damping` so that the IVHP is well-conditioned; differentiable implicitly (one more IVHP)"""

    newton: dict[str, Tensor] = aux(zeros_like_params)  # last IHVP solution (warm start)
    eigvec: dict[str, Tensor] = aux(random_like_params)  # most negative eig (warm start)

    damping: float = 0.1
    rtol: float = 1e-4

    def _solve(
        self, hvp_fn: HVP, shift: Tensor, rhs: dict[str, Tensor], x0: dict[str, Tensor] | None = None
    ) -> tuple[dict[str, Tensor], Tensor, int]:
        """Solve `(H + shift I)^-1 rhs` by MINRES with warm start `x0`"""
        shapes = {k: p.shape for k, p in self.params.items()}
        H = lambda V: flatten(hvp_fn(unflatten(V, shapes)))  # H on flat columns [#params, m]
        X, residual, n_iters = minres(
            H, flatten(rhs, batched=False).detach(), shift=shift.detach(),
            x0=None if x0 is None else flatten(x0, batched=False), rtol=self.rtol
        )
        return unflatten(X, shapes), residual, n_iters

    def _shift(self, min_eig: Tensor) -> Tensor:
        return (-2 * min_eig).clamp_min(0) + self.damping

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=True)
        hvp_fn = hvp_from_grads(grads, self.params)
        min_eig, eigvec, eig_iters = hessian_eigs(hvp_fn, self.eigvec, sign=-1, batched=False)
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        newton, residual, n_iters = self._solve(hvp_fn, self._shift(min_eig), reg_grads, x0=self.newton)
        leaves = [*self.params.values(), weights]

        @torch.enable_grad()
        def adjoint(*d_newton: Tensor) -> tuple[Tensor, ...]:
            """d(params, weights) = d<a, F> with a = (H + shift)^-1 d_newton, F = reg_grads - (H + shift) newton (= 0)"""
            shift = self._shift(dot(eigvec, hvp_fn(eigvec, create_graph=True)))  # with its graph
            a, _, _ = self._solve(hvp_fn, shift, dict(zip(newton, d_newton)))
            F = tmap(lambda r, Hx, x: r - Hx - shift * x, reg_grads, hvp_fn(newton, create_graph=True), newton)
            return torch.autograd.grad(list(F.values()), leaves, list(a.values()), retain_graph=True, materialize_grads=True)

        attached = dict(zip(newton, implicit(leaves, list(newton.values()), adjoint)))
        params = tmap(lambda p, x: p - self.lr(t) * x, self.params, attached)
        stats = {
            "newton_iters": torch.full_like(residual, n_iters), "residual": residual,
            "eig/-1": min_eig, "eig_iters": torch.full_like(min_eig, eig_iters),
        }
        return replace(self, params=params, newton=newton, eigvec=eigvec, stats=stats), grads, loss, out

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """The step size in low curvature directions (where Newton ~ SGD)"""
        shift = self._shift(self.stats["eig/-1"]) if "eig/-1" in self.stats else self.damping
        return {k: self.lr(t) / shift for k in self.params}
