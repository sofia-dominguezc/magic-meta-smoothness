"""Semidefinite complementarity problems (`sdcp`): the PSD matrix X with A + B[X] PSD and <X, A + B[X]> = 0, which the
central flow solves at every step (Cohen et al. 2024; their solver is CVXPY:
https://github.com/centralflows/centralflows/blob/main/src/sdcp.py). Here by Newton's method on the small dense problem
(from an interior point method's iterates when needed), differentiable in (A, B) without differentiating through its iterations.
Also MINRES (`minres`), translated from GPyTorch's linear_operator (MIT):
https://github.com/cornellius-gp/linear_operator/blob/main/linear_operator/utils/minres.py"""

import math
from typing import Callable, Iterator

import torch
from torch import Tensor


def symmetric_basis(k: int) -> Tensor:
    """Orthonormal basis of the symmetric k x k matrices, as columns [k * k, k (k + 1) / 2]"""
    rows, cols = torch.triu_indices(k, k)
    pairs = torch.arange(len(rows))
    basis = torch.zeros(k, k, len(rows), dtype=torch.float64)
    basis[rows, cols, pairs] = basis[cols, rows, pairs] = 1.0
    basis = basis.reshape(k * k, -1)
    return basis / basis.norm(dim=0)


def psd_projection(coords: Tensor, basis: Tensor) -> tuple[Tensor, Tensor]:
    """Projection onto the PSD cone of the symmetric matrix `basis @ coords`, and its Jacobian, both in `basis` coordinates"""
    k = math.isqrt(basis.shape[0])
    eigvals, eigvecs = torch.linalg.eigh((basis @ coords).reshape(k, k))
    tiny = torch.finfo(coords.dtype).tiny
    # divided differences of max(., 0) between the eigenvalues
    slopes = (1 + (eigvals[:, None] + eigvals[None, :]) / (eigvals.abs()[:, None] + eigvals.abs()[None, :]).clamp_min(tiny)) / 2
    rotation = basis.T @ torch.kron(eigvecs, eigvecs)  # eigenbasis [k * k] -> basis coordinates
    return rotation @ eigvals.clamp_min(0).diag().flatten(), (rotation * slopes.flatten()) @ rotation.T


def central_path(A_coords: Tensor, B_coords: Tensor, basis: Tensor, decay: float = 0.01, n_points: int = 8) -> Iterator[Tensor]:
    """Interior points converging to X: the minimizers of <A, X> + <X, B[X]> / 2 - weight * logdet(X), by damped Newton,
    for weights decaying from the objective's scale (until X is numerically singular)"""
    k = math.isqrt(basis.shape[0])
    to_matrix = lambda coords: (basis @ coords).reshape(k, k)
    identity = basis.T @ torch.eye(k, dtype=torch.float64).flatten()

    def objective(X: Tensor, weight: Tensor) -> Tensor:
        cholesky, not_pd = torch.linalg.cholesky_ex(to_matrix(X))
        return A_coords @ X + X @ B_coords @ X / 2 - 2 * weight * cholesky.diagonal().log().sum() if not_pd == 0 else torch.tensor(math.inf)

    # start: the minimizer among the multiples of the identity, for a weight = their objective without the barrier
    slope, curvature = A_coords @ identity, identity @ B_coords @ identity
    weight = slope.clamp_max(0) ** 2 / (2 * curvature) + A_coords.norm() ** 2 / torch.linalg.matrix_norm(B_coords, 2)
    X = (-slope + (slope**2 + 4 * curvature * weight * k).sqrt()) / (2 * curvature) * identity
    for _ in range(n_points):
        for _ in range(50):
            inverse, singular = torch.linalg.inv_ex(to_matrix(X))
            if singular:
                return
            grad = A_coords + B_coords @ X - weight * (basis.T @ inverse.flatten())
            hessian = B_coords + weight * (basis.T @ torch.kron(inverse, inverse) @ basis)
            newton = -torch.linalg.lstsq(hessian, grad[:, None]).solution[:, 0]
            decrement = -(grad @ newton)  # twice the predicted decrease
            if not decrement > 1e-2 * weight:
                break
            damping, value = 1.0, objective(X, weight)
            while damping > 1e-10 and objective(X + damping * newton, weight) > value - 0.25 * damping * decrement:
                damping /= 2
            X = X + damping * newton
        yield X
        weight = decay * weight


def solve_sdcp(A_coords: Tensor, B_coords: Tensor, basis: Tensor, tol: float = 1e-13, max_iter: int = 20) -> tuple[Tensor, Tensor]:
    """Newton on the natural residual X - proj(X - step * (A + B[X])) from 0, then from the points of `central_path` until it
    converges; all in `basis` coordinates (float64).
    Returns (X, dX / d(A + B[X]) at fixed X: the implicit derivative of the solution)."""
    identity = torch.eye(len(A_coords), dtype=torch.float64)
    step = 1 / torch.linalg.matrix_norm(B_coords, 2)

    def natural_residual(X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        projection, projection_jacobian = psd_projection(X - step * (A_coords + B_coords @ X), basis)
        return X - projection, identity - projection_jacobian @ (identity - step * B_coords), projection_jacobian

    def newton(X: Tensor) -> tuple[Tensor, Tensor]:
        """Newton steps while the residual improves over two steps -> (the best X, its relative residual)"""
        best, best_error, stalled = X, torch.tensor(math.inf), 0
        for _ in range(max_iter):
            residual, jacobian, _ = natural_residual(X)
            error = residual.norm() / (step * A_coords.norm() + X.norm())
            best, best_error, stalled = (X, error, 0) if error < best_error else (best, best_error, stalled + 1)
            if best_error <= tol or stalled == 2:
                break
            X = X + torch.linalg.lstsq(jacobian, -residual[:, None]).solution[:, 0]
        return best, best_error

    X, error = newton(torch.zeros_like(A_coords))
    for interior in central_path(A_coords, B_coords, basis) if error > tol else ():
        candidate, candidate_error = newton(interior)
        if candidate_error < error:
            X, error = candidate, candidate_error
        if error <= tol:
            break
    _, jacobian, projection_jacobian = natural_residual(X)
    return X, -step * torch.linalg.lstsq(jacobian, projection_jacobian).solution


def sdcp(A: Tensor, B: Tensor) -> Tensor:
    """The PSD X [k, k] with A + B[X] PSD and <X, A + B[X]> = 0, i.e. the minimizer of <A, X> + <X, B[X]> / 2 over the PSD cone.
    A [k, k] symmetric; B [k, k, k, k] a PSD operator on symmetric matrices, B[X]_ij = sum_kl B_ijkl X_kl.
    Differentiable in (A, B) by the implicit function theorem (the solver runs detached, in float64 on the CPU)."""
    k = A.shape[0]
    basis = symmetric_basis(k)
    to_coords = basis.to(A).T
    A_coords, B_coords = to_coords @ A.flatten(), to_coords @ B.reshape(k * k, k * k) @ to_coords.T
    X, sensitivity = (t.to(A) for t in solve_sdcp(A_coords.detach().double().cpu(), B_coords.detach().double().cpu(), basis))
    slack = A_coords + B_coords @ X
    X = X + sensitivity @ (slack - slack.detach())  # the same value, with the solution's derivative
    return (to_coords.T @ X).reshape(k, k)


Operator = Callable[[Tensor], Tensor]  # [n, m] -> [n, m], evaluated on each column (like `torch_lobpcg`'s A)


def minres(
    A: Operator, B: Tensor, shift: float | Tensor = 0.0,
    rtol: float = 1e-4, max_iter: int = 500,
    x0: Tensor | None = None, precond: Operator | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Solve (A + shift I) X = B by MINRES (Lanczos + Givens QR of the tridiagonal) for the columns of B [n, m], or a vector [n].
    `precond` = an approximate inverse, SPD. Stops once every column's residual is <= rtol ||b|| (a sync per iteration).
    Returns (X, the residual norms [m] from the recurrence (the M-norm if preconditioned), iterations run).
    """
    eps, tiny = torch.finfo(B.dtype).eps, torch.finfo(B.dtype).tiny
    vector = B.ndim == 1
    if vector:
        B, x0 = B[:, None], None if x0 is None else x0[:, None]
    b_norm = torch.linalg.norm(B, dim=0, keepdim=True)
    b_norm = torch.where(b_norm == 0, 1.0, b_norm)
    B = B / b_norm
    if x0 is None:
        X, R = torch.zeros_like(B), B
    else:
        X = x0 / b_norm
        R = B - (A(X) + shift * X)
    # Lanczos vectors of M^(1/2) (A + shift I) M^(1/2): z plain, q = M z, normalized to z . q = 1 (z = q without M)
    z_prev, z = torch.zeros_like(B), R
    q = z if precond is None else precond(z)
    beta = (z * q).sum(0, keepdim=True).sqrt().clamp_min(eps)  # [1, m]; = ||r|| (the M-norm) of the initial X
    z, q = z / beta, q / beta
    phi = beta  # ||b|| e_1 rotated along with the tridiagonal: the residual norm of the current X
    cos_prev2, sin_prev2 = torch.ones_like(beta), torch.zeros_like(beta)  # Givens rotations from two and one steps back
    cos_prev, sin_prev = torch.ones_like(beta), torch.zeros_like(beta)
    D_prev2, D_prev = torch.zeros_like(B), torch.zeros_like(B)  # search directions = Lanczos vectors times R^-1
    n = 0
    for n in range(1, max_iter + 1):
        Aq = A(q) + shift * q
        alpha = (Aq * q).sum(0, keepdim=True)
        z_next = Aq - alpha * z - beta * z_prev
        q_next = z_next if precond is None else precond(z_next)
        beta_next = (z_next * q_next).sum(0, keepdim=True).sqrt()
        # beta = 0 (up to round-off) is an invariant subspace: the column has converged, its vectors become 0 and stay so
        done = beta_next <= eps * (alpha.abs() + beta)
        beta_next = torch.where(done, 0.0, beta_next)
        safe = torch.where(done, 1.0, beta_next)  # (a division by 0 would make the backward nan, when differentiated through)
        z_next, q_next = torch.where(done, 0.0, z_next / safe), torch.where(done, 0.0, q_next / safe)
        # QR of the tridiagonal: the two previous rotations on its new column (beta, alpha, beta_next), then a new one
        epsilon = sin_prev2 * beta
        delta = cos_prev2 * beta
        gamma = cos_prev * alpha - sin_prev * delta
        delta = sin_prev * alpha + cos_prev * delta
        radius = torch.sqrt(gamma**2 + beta_next**2).clamp_min(tiny)  # 0 only after convergence: then cos = sin = 0
        cos, sin = gamma / radius, beta_next / radius
        D = (q - delta * D_prev - epsilon * D_prev2) / radius
        X = X + (cos * phi) * D
        phi = -sin * phi
        z_prev, z, q, beta = z, z_next, q_next, beta_next
        cos_prev2, sin_prev2, cos_prev, sin_prev = cos_prev, sin_prev, cos, sin
        D_prev2, D_prev = D_prev, D
        if bool((phi.abs() <= rtol).all()):
            break
    X, res = X * b_norm, (phi.abs() * b_norm).squeeze(0)
    return (X[:, 0], res[0], n) if vector else (X, res, n)


def diagonal_sdcp(a: Tensor, B: Tensor) -> Tensor:
    """The SDCP on diagonal matrices: x [k] >= 0 with a + B x >= 0 and <x, a + B x> = 0 (B [k, k] positive definite).
    The support of x is found by Murty's pivoting (detached, float64), then x is the differentiable solve on it."""
    on_support = lambda vector, matrix, support: torch.zeros_like(vector).index_add(
        0, support, torch.linalg.solve(matrix[support][:, support], -vector[support])
    )
    with torch.no_grad():
        a64, B64 = a.double(), B.double()
        in_support = torch.zeros(len(a), dtype=torch.bool, device=a.device)
        while True:
            x = on_support(a64, B64, in_support.nonzero()[:, 0])
            violated = torch.where(in_support, x, a64 + B64 @ x) < 0  # negative x_i on the support, negative slack off it
            if not violated.any():
                break
            lowest = violated.nonzero()[0, 0]
            in_support[lowest] = ~in_support[lowest]
    return on_support(a, B, in_support.nonzero()[:, 0])


class Spectral(torch.autograd.Function):
    """A function of the eigenvalues of a symmetric matrix: "sqrt_clamp" max(eigval, 1)^(1/2), "floor_factor" min(eigval, 1)^(-1/2)"""

    @staticmethod
    def forward(ctx, matrix: Tensor, kind: str) -> Tensor:
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        roots = eigvals.clamp_min(1).sqrt() if kind == "sqrt_clamp" else eigvals.clamp(1e-12, 1).sqrt()
        ctx.save_for_backward(eigvals, eigvecs, roots)
        ctx.kind = kind
        return (eigvecs * (roots if kind == "sqrt_clamp" else 1 / roots)) @ eigvecs.T

    @staticmethod
    def backward(ctx, d_output: Tensor) -> tuple[Tensor, None]:
        """Daleckii-Krein: divided differences of the function, finite at equal eigenvalues"""
        eigvals, eigvecs, roots = ctx.saved_tensors
        free = eigvals > 1 if ctx.kind == "sqrt_clamp" else eigvals < 1  # not clamped
        mixed = free[:, None] != free[None, :]  # one clamped: the eigenvalues differ
        gaps = torch.where(mixed, eigvals[:, None] - eigvals[None, :], 1)
        ratio = torch.where(mixed, (roots[:, None] ** 2 - roots[None, :] ** 2) / gaps, (free[:, None] & free[None, :]).to(gaps))
        differences = ratio / (roots[:, None] + roots[None, :])  # of the roots
        if ctx.kind == "floor_factor":  # of their inverses
            differences = -differences / (roots[:, None] * roots[None, :])
        rotated = eigvecs.T @ ((d_output + d_output.T) / 2) @ eigvecs
        return eigvecs @ (rotated * differences) @ eigvecs.T, None


def sqrt_clamp(matrix: Tensor) -> Tensor:
    """The symmetric square root of the symmetric `matrix` [k, k] with its eigenvalues clamped at 1 from below"""
    return Spectral.apply((matrix + matrix.T) / 2, "sqrt_clamp")


def floor_factor(matrix: Tensor) -> Tensor:
    """The symmetric Q with Q L of singular values max(those of L, 1), for `matrix` = L L^T"""
    return Spectral.apply((matrix + matrix.T) / 2, "floor_factor")
