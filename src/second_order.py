"""The optimizer states whose step uses Hessian-vector products (`SecondOrderState`): sharpness-aware, central flow and Newton steps."""

from dataclasses import dataclass, replace
from typing import ClassVar, Mapping, NamedTuple, Self

import torch
from torch import Tensor
from torch.func import grad, grad_and_value, jvp
from torch.utils._pytree import tree_map as tmap

from src.lobpcg import flatten, hessian_eigs, unflatten
from src.objective import HVP, hvp_from_forward, hvp_from_grads
from src.optimizers import Forward, OptimState, StepOutput, aux, random_like_params, zeros_like_params
from src.sdcp import minres, sdcp
from src.vectors import dot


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


def loss_hvp(loss: Loss, compile: bool = False) -> HVP:
    """V [m, ...] -> H V of the loss by torch.func (no graph)"""
    return chunked_hvp(hvp_from_forward(lambda p: loss.forward_fn(p, loss.weights), loss.params, compile))


def shifted_solve(loss: Loss, shift: Tensor, rhs: dict[str, Tensor], rtol: float, start: dict[str, Tensor] | None = None) -> tuple[dict[str, Tensor], Tensor, int]:
    """(H + shift I)^-1 rhs by MINRES from `start`: (solution, residual, iterations)"""
    shapes = {name: p.shape for name, p in loss.params.items()}
    hvp_fn = loss_hvp(loss)
    H = lambda V: flatten(hvp_fn(unflatten(V, shapes)))  # on flat columns [#params, m]
    x0 = None if start is None else flatten(start, batched=False)
    X, residual, n_iters = minres(H, flatten(rhs, batched=False), shift=shift, x0=x0, rtol=rtol)
    return unflatten(X, shapes), residual, n_iters


def symmetric(pairs: Tensor, k: int) -> Tensor:
    """[#pairs, ...] over the pairs i <= j in row order -> [k, k, ...] with [i, j] = [j, i]"""
    rows, cols = torch.triu_indices(k, k, device=pairs.device)
    full = pairs.new_zeros(k, k, *pairs.shape[1:])
    full[rows, cols] = full[cols, rows] = pairs
    return full


class TopEigvecs(torch.autograd.Function):
    """The top eigenpairs of the Hessian of the loss `forward_fn(params, weights)[0]` by LOBPCG from `start` {name: [m, *shape]}:
    (eigenvalues [m], iterations, the m eigenvectors per name, then the critical ones [n, *shape] per name: eigenvalue > `threshold`).
    `known`: (eigenvalues [n], critical eigenvectors) = the critical ones, no LOBPCG. Only the critical eigenvectors are differentiable,
    in (params, weights) and off their span (for functions of it): v^T dU/dx = [(lam - H)^-1 v] dH U, the IHVP by MINRES."""

    @staticmethod
    def forward(ctx, forward_fn: Forward, names: tuple[str, ...], start, known, threshold: float, rtol: float, vjp_rtol: float, compile: bool, weights: Tensor, *params: Tensor):
        ctx.loss = Loss(forward_fn, dict(zip(names, (p.detach() for p in params))), weights.detach())
        ctx.vjp_rtol, ctx.compile = vjp_rtol, compile
        if known is None:
            eigvals, eigvecs, n_iters = hessian_eigs(loss_hvp(ctx.loss, compile), start, rtol=rtol)
            n_critical = int((eigvals > threshold).sum())
        else:
            (eigvals, eigvecs), n_iters = known, 0
            n_critical = len(eigvals)
        eigvals, n_iters = eigvals.detach(), eigvals.new_tensor(float(n_iters))
        eigvecs, critical = [v.detach() for v in eigvecs.values()], [v[:n_critical].clone() for v in eigvecs.values()]
        ctx.save_for_backward(eigvals, *critical)
        ctx.mark_non_differentiable(eigvals, n_iters, *eigvecs)
        return eigvals, n_iters, *eigvecs, *critical

    @staticmethod
    def backward(ctx, *d_outputs: Tensor):
        eigvals, *critical = ctx.saved_tensors
        loss, n_critical = ctx.loss, len(critical[0])
        if n_critical == 0:
            return (None,) * (9 + len(critical))
        U, d_U = dict(zip(loss.params, critical)), dict(zip(loss.params, d_outputs[-len(critical) :]))
        shapes = {name: p.shape for name, p in loss.params.items()}
        hvp_fn, U_flat = loss_hvp(loss, ctx.compile), flatten(U)  # [#params, n]
        off_span = lambda V: V - U_flat @ (U_flat.T @ V)
        minus_H = lambda V: -off_span(flatten(hvp_fn(unflatten(off_span(V), shapes))))
        Z = off_span(minres(minus_H, off_span(flatten(d_U)), shift=eigvals[:n_critical], rtol=ctx.vjp_rtol)[0])
        Z = unflatten(Z, shapes)
        grad_fn = COMPILED[curvature_grad] if ctx.compile else curvature_grad
        d_leaves = [x.new_zeros(x.shape) for x in (loss.weights, *loss.params.values())]
        for i in range(n_critical):  # sum_i d(z_i^T H u_i)
            (d_params, d_weights), _ = grad_fn(*loss, tmap(lambda z: standard(z[i]), Z), tmap(lambda u: standard(u[i]), U))
            for total, d_pair in zip(d_leaves, (d_weights, *d_params.values())):
                total += d_pair
        return (None,) * 8 + tuple(d_leaves)


class PairCurvatures(torch.autograd.Function):
    """u_i^T H u_j [k, k] of the Hessian of the loss `forward_fn(params, weights)[0]` on the vectors U {name: [k, *shape]} and their
    gradients to the params {name: [k, k, *shape]}, one pair at a time; `known`: their values. Differentiable in (params, weights, U)
    (fourth order)."""

    @staticmethod
    def forward(ctx, forward_fn: Forward, names: tuple[str, ...], known, compile: bool, weights: Tensor, *params_and_vectors: Tensor):
        params, vectors = (dict(zip(names, (x.detach() for x in half))) for half in (params_and_vectors[: len(names)], params_and_vectors[len(names) :]))
        ctx.loss, ctx.vectors, ctx.compile = Loss(forward_fn, params, weights.detach()), vectors, compile
        if known is not None:
            return tuple(x.detach() for x in known)
        k = len(params_and_vectors[-1])
        fn = COMPILED[curvature_grad] if compile else curvature_grad
        pairs = [fn(*ctx.loss, tmap(lambda u: standard(u[i]), vectors), tmap(lambda u: standard(u[j]), vectors)) for i, j in torch.triu_indices(k, k).T.tolist()]
        curvatures = symmetric(torch.stack([value for _, value in pairs]), k)
        return curvatures, *(symmetric(torch.stack([grads[name] for (grads, _), _ in pairs]), k) for name in names)

    @staticmethod
    def backward(ctx, d_curvatures: Tensor, *d_curvature_grads: Tensor):
        loss, vectors, k = ctx.loss, ctx.vectors, len(d_curvatures)
        vjp_fn = COMPILED[curvature_grad_vjp] if ctx.compile else curvature_grad_vjp
        add_transpose = lambda d, i, j: d[i, j] if i == j else d[i, j] + d[j, i]  # curvatures[i, j] == curvatures[j, i]
        d_leaves = [x.new_zeros(x.shape) for x in (loss.weights, *loss.params.values())]
        d_vectors = tmap(torch.zeros_like, vectors)
        for i, j in torch.triu_indices(k, k).T.tolist():
            d_params, d_weights, d_u, d_v = vjp_fn(
                *loss,
                tmap(lambda u: standard(u[i]), vectors), tmap(lambda u: standard(u[j]), vectors),
                standard(add_transpose(d_curvatures, i, j)),
                {name: standard(add_transpose(d, i, j)) for name, d in zip(vectors, d_curvature_grads)},
            )
            for total, d_pair in zip(d_leaves, (d_weights, *d_params.values())):
                total += d_pair
            for name, total in d_vectors.items():
                total[i] += d_u[name]
                total[j] += d_v[name]
        return None, None, None, None, *d_leaves, *d_vectors.values()


class ShiftedSolve(torch.autograd.Function):
    """x = (H + shift I)^-1 rhs by MINRES from `start`, H the Hessian of the loss `forward_fn(params, weights)[0]`:
    (x per name, residual, iterations). x is differentiable in (shift, weights, params, rhs), by one more solve."""

    @staticmethod
    def forward(ctx, forward_fn: Forward, names: tuple[str, ...], start, rtol: float, shift: Tensor, weights: Tensor, *params_and_rhs: Tensor):
        params, rhs = (dict(zip(names, (x.detach() for x in half))) for half in (params_and_rhs[: len(names)], params_and_rhs[len(names) :]))
        ctx.loss, ctx.rtol = Loss(forward_fn, params, weights.detach()), rtol
        ctx.save_for_backward(shift)
        x, residual, n_iters = shifted_solve(ctx.loss, shift.detach(), rhs, rtol, start)
        ctx.solution = tmap(Tensor.detach, x)
        n_iters = torch.full_like(residual, n_iters)
        ctx.mark_non_differentiable(residual, n_iters)
        return *x.values(), residual, n_iters

    @staticmethod
    def backward(ctx, *d_outputs: Tensor):
        (shift,), loss, x = ctx.saved_tensors, ctx.loss, ctx.solution
        adjoint, _, _ = shifted_solve(loss, shift.detach(), dict(zip(x, d_outputs)), ctx.rtol)  # dx = (H + shift)^-1 (d_rhs - dH x - d_shift x)
        (d_params, d_weights), _ = curvature_grad(*loss, adjoint, x)
        return None, None, None, None, -dot(adjoint, x), -d_weights, *(-d for d in d_params.values()), *adjoint.values()


@dataclass(kw_only=True)
class SecondOrderState(OptimState):
    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, known: Self | None = None) -> tuple[Self, *StepOutput]:
        """The grads always have their graph (for the HVPs); with `known`, the HVPs too: the step is differentiable"""
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=True)
        return *self._update(t, grads, known is not None), loss, out

    def _update(self, t: int, grads: dict[str, Tensor], differentiable: bool = False) -> tuple[Self, dict[str, Tensor]]:
        raise NotImplementedError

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

    def _update(self, t: int, grads: dict[str, Tensor], differentiable: bool = False) -> tuple[Self, dict[str, Tensor]]:
        if t % self.N_ITERS == 0:
            hvp_fn = hvp_from_grads(grads, self.params)
            sharpness, eigvec, eig_iters = hessian_eigs(hvp_fn, self.eigvec, batched=False)
            assert sharpness.item() <= self.MAX_SHARPNESS, "sharpness threshold exceeded"
            if differentiable:
                sharpness = dot(eigvec, hvp_fn(eigvec, create_graph=True))  # S = v^T H v
        else:
            sharpness, eig_iters, eigvec = self.stats["eig/1"], self.stats["eig_iters"], self.eigvec
        lr = self.lr(t)
        update = tmap(lambda p, g: 2 / sharpness * (g + self.wd * p), self.params, grads)
        params = tmap(lambda p, u: p - lr * u, self.params, update)
        stats = {"eig/1": sharpness.detach(), "eig_iters": torch.full_like(sharpness.detach(), eig_iters)}
        return replace(self, params=params, eigvec=eigvec, stats=stats), update

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """The step size with the last step's sharpness (lr before the first step)"""
        step_size = self.lr(t) * 2 / self.stats["eig/1"] if "eig/1" in self.stats else self.lr(t)
        return {k: step_size for k in self.params}


@dataclass(kw_only=True)
class CentralFlowState(SecondOrderState):
    """Central flow of GD with learning rate `lr` (Cohen et al. 2024, arXiv:2410.24206)
        params <- params - lr / SUBSTEPS * (grads + 1/2 * d<Sigma, H>/d(params))
    Sigma = U X U^T, the covariance of GD's oscillations: U the critical eigenvectors (LOBPCG every step, warm-started from
    `eigvecs`), X the `sdcp` solution that keeps U^T H U <= 2 / lr after the step. The gradients, the eigenvectors, the pair
    curvatures and the SDCP solution are differentiable functions (`LossGrads`, `TopEigvecs`, `PairCurvatures`, `SDCP`): no graph of
    the loss is kept. A step with `known` = the state it returned reuses its eigenpairs and curvatures."""

    N_EIGS: ClassVar[int] = 8  # at most this many critical eigenvalues
    THRESHOLD: ClassVar[float] = 1.95  # an eigenvalue is critical above THRESHOLD / lr
    EIG_RTOL: ClassVar[float] = 1e-3  # of LOBPCG
    VJP_RTOL: ClassVar[float] = 1e-3  # of MINRES
    SUBSTEPS: ClassVar[int] = 4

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

    def _flow_update(
        self, t: int, grads: dict[str, Tensor], curvatures: Tensor, curvature_grads: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], Tensor]:
        """(the central flow update `loss_grads + <curvature_grads, X> / 2`, X): X solves the SDCP"""
        lr, step_size = self.lr(t), self.lr(t) / self.SUBSTEPS
        k = len(curvatures)
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        flat_grads = {name: C_grad.flatten(2) for name, C_grad in curvature_grads.items()}  # [k, k, #params]
        drift = sum(C_grad @ reg_grads[name].flatten() for name, C_grad in flat_grads.items())  # [k, k]
        gram = sum(torch.einsum("ijp,klp->ijkl", C_grad, C_grad) for C_grad in flat_grads.values())  # [k, k, k, k]
        edge = torch.eye(k).to(curvatures) * (2 / lr - self.wd)
        X = sdcp(edge - (curvatures - step_size * drift), step_size / 2 * gram)
        return tmap(lambda g, C_grad: g + torch.tensordot(X, C_grad, 2) / 2, reg_grads, curvature_grads), X

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, known: Self | None = None) -> tuple[Self, *StepOutput]:
        saved = {name: g[0] for name, g in known.saved_grads.items()} if known is not None and known.saved_grads else None
        grads, loss, out = self._grads(forward_fn, self.params, weights, True, saved)
        names, step_size = tuple(self.params), self.lr(t) / self.SUBSTEPS
        known_eigs, known_curvatures = None, None
        if known is not None:
            n = known.n_critical
            known_eigs = torch.stack([known.stats[f"eig/{i + 1}"] for i in range(n)]) if n else weights.new_zeros(0), known.critical
            known_curvatures = (known.curvatures["curvatures"], *known.curvature_grads.values()) if n else None
        eigvals, eig_iters, *vectors = TopEigvecs.apply(
            forward_fn, names, self.eigvecs, known_eigs, self.THRESHOLD / self.lr(t) - self.wd, self.EIG_RTOL, self.VJP_RTOL, self.compile,
            weights, *self.params.values(),
        )
        eigvecs, critical = dict(zip(names, vectors)), vectors[len(names) :]
        n = len(critical[0])
        assert n <= self.N_EIGS, f"step {t}: more than N_EIGS = {self.N_EIGS} critical eigenvalues"
        if n == 0:
            curvatures, curvature_grads, X = eigvals.new_zeros(0, 0), {}, torch.zeros(0, 0)
            update = tmap(lambda p, g: g + self.wd * p, self.params, grads)
        else:
            curvatures, *curvature_grads = PairCurvatures.apply(forward_fn, names, known_curvatures, self.compile, weights, *self.params.values(), *critical)
            curvature_grads = dict(zip(names, curvature_grads))
            update, X = self._flow_update(t, grads, curvatures, curvature_grads)
        params = tmap(lambda p, u: p - step_size * u, self.params, update)
        variances = torch.linalg.eigvalsh(X.detach()).flip(0).to(eigvals)  # along each oscillation direction, largest first
        stats = {f"eig/{i + 1}": eig for i, eig in enumerate(eigvals)} | {
            "eig_iters": eig_iters, "n_critical": eigvals.new_full((), n),
            "oscillation": variances.sum().sqrt(),  # total std (like the Staggered Flow's sigma): GD's mean loss is ~ loss + oscillation^2 / lr
        } | {f"oscillation/{i + 1}": variance.clamp_min(0).sqrt() for i, variance in enumerate(variances)}
        new_state = replace(
            self, params=params, eigvecs=self._warm_start(eigvecs, n), stats=stats, saved_grads=tmap(lambda g: g.detach()[None], grads),
            curvatures={"curvatures": curvatures.detach()}, curvature_grads=tmap(Tensor.detach, curvature_grads),
        )
        return new_state, update, loss, out

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}


@dataclass(kw_only=True)
class NewtonState(SecondOrderState):
    """Damped Newton: `params <- params - lr * (H + shift I)^-1 (grads + wd * params)`,
    `shift = max(-2 min_eig, 0) + damping` so that the IVHP is well-conditioned (`ShiftedSolve`: differentiable by one more IVHP)"""

    newton: dict[str, Tensor] = aux(zeros_like_params)  # last IHVP solution (warm start)
    eigvec: dict[str, Tensor] = aux(random_like_params)  # most negative eig (warm start)

    damping: float = 0.1
    rtol: float = 1e-4

    def _shift(self, min_eig: Tensor) -> Tensor:
        return (-2 * min_eig).clamp_min(0) + self.damping

    def _update(self, t: int, grads: dict[str, Tensor], differentiable: bool = False) -> tuple[Self, dict[str, Tensor]]:
        raise NotImplementedError  # (`step` needs the loss)

    def step(self, t: int, forward_fn: Forward, weights: Tensor | None = None, known: Self | None = None) -> tuple[Self, *StepOutput]:
        loss, out = forward_fn(self.params, weights)
        grads = torch.autograd.grad(loss, self.params, create_graph=True)
        hvp_fn = hvp_from_grads(grads, self.params)
        min_eig, eigvec, eig_iters = hessian_eigs(hvp_fn, self.eigvec, sign=-1, batched=False)
        shift = self._shift(min_eig)
        if known is not None:  # the same value with its graph: the Rayleigh quotient of the detached eigenvector
            shift = self._shift(dot(eigvec, hvp_fn(eigvec, create_graph=True)))
        reg_grads = tmap(lambda g, p: g + self.wd * p, grads, self.params)
        *newton, residual, n_iters = ShiftedSolve.apply(forward_fn, tuple(self.params), self.newton, self.rtol, shift, weights, *self.params.values(), *reg_grads.values())
        newton = dict(zip(self.params, newton))
        params = tmap(lambda p, x: p - self.lr(t) * x, self.params, newton)
        stats = {"newton_iters": n_iters, "residual": residual, "eig/-1": min_eig, "eig_iters": torch.full_like(min_eig, eig_iters)}
        return replace(self, params=params, newton=tmap(Tensor.detach, newton), eigvec=eigvec, stats=stats), newton, loss, out

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        """The step size in low curvature directions (where Newton ~ SGD)"""
        shift = self._shift(self.stats["eig/-1"]) if "eig/-1" in self.stats else self.damping
        return {k: self.lr(t) / shift for k in self.params}
