"""The solvers, on flat vectors and small dense matrices:
- LOBPCG (`torch_lobpcg`, translated into PyTorch from Google's JAX implementation:
  https://github.com/jax-ml/jax/blob/main/jax/experimental/sparse/linalg.py#L37-L105) and the Hessian eigenvalues it computes
  (`hessian_eigs`), with the dict <-> flat translation (`flatten` / `unflatten`).
- MINRES (`minres`, translated from GPyTorch's linear_operator (MIT):
  https://github.com/cornellius-gp/linear_operator/blob/main/linear_operator/utils/minres.py).
- Semidefinite complementarity problems (`sdcp`): the PSD matrix X with A + B[X] PSD and <X, A + B[X]> = 0, which the central flow
  solves at every step (Cohen et al. 2024; their solver is CVXPY: https://github.com/centralflows/centralflows/blob/main/src/sdcp.py).
  Here by Newton's method on the small dense problem (from an interior point method's iterates when needed), differentiable in
  (A, B) without differentiating through its iterations (`SDCP`)."""

import math
from typing import Callable, Iterator, Mapping

import torch
from torch import Tensor


def torch_lobpcg(
    A: Callable[[Tensor], Tensor],
    X: Tensor,
    max_iter=100,  # SGD: ~1-5 for positive eigs, ~10-20 for negative eigs
    rtol=0.03,  # barely any difference from 1e-3 to 1e-1
) -> tuple[Tensor, Tensor, int]:
    """Finds the top k eigenvalues/eigenvectors of the n x n linear operator A.
    A is applied to the residuals only (k columns at the start, then k per iteration): A X and A P follow by linearity.
    An X that has already converged after its Rayleigh-Ritz step is returned with 0 iterations (k columns of A in all).

    Args:
      A (Callable: Array -> Array): function representing an [n x n] linear operator.
        Passing in an [n x r] input should return an [n x r] output where A has
        been evaluated on each column of the input.
      X (Array): an initial guess for the top k eigenvectors, of shape [n x k].  This is
        how the function learns what k is.
      max_iter (int): the maximum number of LOBPCG iterations to run
      rtol (float): column i has converged when its residual ||A x_i - theta_i x_i|| is below
        rtol * (||A x_i|| + theta_i), so each theta_i is within about that of a true eigenvalue

    Returns:
      top eigenvalues [k]
      top eigenvectors [n x k]
      number of iterations run (0: the initial X had converged; max_iter if it didn't converge)
    """
    n, k = X.shape

    if n < 4 * k:
        A_mat = A(torch.eye(n, dtype=X.dtype, device=X.device))
        evals, evecs = _eigh_ascending(A_mat)
        return evals[:k], evecs[:, :k], 0

    X = _orthonormalize(X)
    AX = A(X)
    gram = X.T @ AX
    theta, Q = _eigh_ascending((gram + gram.T) / 2)  # Rayleigh-Ritz on X alone: a good enough X takes 0 iterations
    X, AX = X @ Q, AX @ Q
    R = AX - theta * X
    P = AP = X[:, :0]
    converged = _n_converged(R, AX, theta, rtol)
    n_iter = 0
    while converged < k and n_iter < max_iter:
        n_iter += 1
        R = _project_out(torch.cat((X, P), dim=1), R)
        XPR, A_XPR = torch.cat((X, P, R), dim=1), torch.cat((AX, AP, A(R)), dim=1)
        gram = XPR.T @ A_XPR
        theta, Q = _eigh_ascending((gram + gram.T) / 2)
        theta = theta[:k]
        B = Q[:, :k]
        q, _ = torch.linalg.qr(Q[:k, k:].T)
        C = Q[:, k:] @ q  # P: the rest of the basis' span that moved X
        X, P = XPR @ B, XPR @ C
        normX, normP = (torch.linalg.norm(V, ord=2, dim=0, keepdim=True) for V in (X, P))
        normP = torch.where(normP == 0, 1.0, normP)
        X, P, AX, AP = X / normX, P / normP, A_XPR @ B / normX, A_XPR @ C / normP
        R = AX - theta[None, :] * X
        converged = _n_converged(R, AX, theta, rtol)
    return theta, X, n_iter


def _n_converged(R, AX, theta, rtol):
    """The number of columns whose residual is below rtol * (||A x_i|| + |theta_i|)"""
    return torch.sum(torch.linalg.norm(R, ord=2, dim=0) < rtol * (torch.linalg.norm(AX, ord=2, dim=0) + theta.abs()))


def _project_out(basis, U):
    for _ in range(2):
        U -= basis @ (basis.T @ U)
        U = _orthonormalize(U)
    for _ in range(2):
        U -= basis @ (basis.T @ U)
    normU = torch.linalg.norm(U, ord=2, dim=0, keepdim=True)
    U *= normU >= 0.99

    return U

def _orthonormalize(basis):
    for _ in range(2):
        basis = _svqb(basis)
    return basis


def _eigh_ascending(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(Despite the name, kept from JAX) eigenvalues in descending order."""
    w, V = torch.linalg.eigh(A)
    idx = torch.argsort(-w)
    return w[idx], V[:, idx]


def _svqb(X):
    norms = torch.linalg.norm(X, ord=2, dim=0, keepdim=True)
    X /= torch.where(norms == 0, 1.0, norms)
    inner = X.T @ X
    w, V = _eigh_ascending(inner)
    tau = torch.finfo(X.dtype).eps * w[0]
    padded = torch.maximum(w, tau)
    sqrted = torch.where(tau > 0, padded, 1.0) ** (-0.5)
    scaledV = V * sqrted[None, :]
    orthoX = X @ scaledV
    keep = ((w > tau) * (torch.diag(inner) > 0.0))[None, :]
    orthoX *= keep.type(orthoX.dtype)
    norms = torch.linalg.norm(orthoX, ord=2, dim=0, keepdim=True)
    keep *= (norms > 0.0).type(keep.dtype)
    orthoX /= torch.where(keep, norms, 1.0)
    return orthoX


def flatten(d: dict[str, Tensor], batched: bool = True) -> Tensor:
    """{name: [m, *shape]} -> [#params, m] (the batch as columns); not batched: {name: [*shape]} -> [#params]"""
    return torch.cat([v.flatten(1) for v in d.values()], dim=1).T if batched else torch.cat([v.flatten() for v in d.values()])


def unflatten(V: Tensor, shapes: Mapping[str, torch.Size]) -> dict[str, Tensor]:
    """Inverse of `flatten`: [#params, m] -> {name: [m, *shapes[name]]}, [#params] -> {name: [*shapes[name]]}"""
    return {
        name: v.T.reshape(-1, *shape) if V.ndim == 2 else v.reshape(shape)
        for v, (name, shape) in zip(V.split([shape.numel() for shape in shapes.values()]), shapes.items())
    }


def hessian_eigs(
    hvp_fn: Callable[[dict[str, Tensor]], dict[str, Tensor]], eigvecs: dict[str, Tensor],
    sign: float = 1, batched: bool = True, rtol: float = 0.03, max_iter: int = 200,
) -> tuple[Tensor, dict[str, Tensor], int]:
    """The top (sign -1: most negative) eigenvalues of H (`hvp_fn`: V {name: [m, *shape]} -> H V) by `torch_lobpcg`.
    eigvecs {name: [k, *shape]} -> (eigenvalues [k], eigenvectors like `eigvecs`, LOBPCG iterations)
    Not batched: a single start vector {name: [*shape]} -> (eigenvalue [], eigenvector like it, iterations)
    """
    shapes = {name: v.shape[1:] if batched else v.shape for name, v in eigvecs.items()}
    A = lambda V: sign * flatten(hvp_fn(unflatten(V, shapes)))  # [#params, m] -> [#params, m] (LOBPCG uses m = k)
    X = flatten(eigvecs, batched)
    eigvals, V, n_iter = torch_lobpcg(A, X if batched else X[:, None], max_iter=max_iter, rtol=rtol)
    return sign * (eigvals if batched else eigvals[0]), unflatten(V if batched else V[:, 0], shapes), n_iter


Operator = Callable[[Tensor], Tensor]  # [n, m] -> [n, m], evaluated on each column (like `torch_lobpcg`'s A)


def minres(
    A: Operator, B: Tensor, shift: float | Tensor = 0.0,
    rtol: float = 1e-4, max_iter: int = 500,
    x0: Tensor | None = None, precond: Operator | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Solve (A + shift I) X = B by MINRES (Lanczos + Givens QR of the tridiagonal) for the columns of B [n, m].
    `precond` = an approximate inverse, SPD. Stops once every column's residual is <= rtol ||b|| (a sync per iteration).
    Returns (X, the residual norms [m] from the recurrence (the M-norm if preconditioned), iterations run).
    """
    eps, tiny = torch.finfo(B.dtype).eps, torch.finfo(B.dtype).tiny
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
    return X * b_norm, (phi.abs() * b_norm).squeeze(0), n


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


class SDCP(torch.autograd.Function):
    """The PSD X [k, k] with A + B[X] PSD and <X, A + B[X]> = 0, i.e. the minimizer of <A, X> + <X, B[X]> / 2 over the PSD cone.
    A [k, k] symmetric; B [k, k, k, k] a PSD operator on symmetric matrices, B[X]_ij = sum_kl B_ijkl X_kl.
    Differentiable in (A, B) by the implicit function theorem (the solver runs in float64 on the CPU)."""

    @staticmethod
    def forward(ctx, A: Tensor, B: Tensor) -> Tensor:
        k = A.shape[0]
        basis = symmetric_basis(k)
        to_coords = basis.to(A).T
        A_coords, B_coords = to_coords @ A.flatten(), to_coords @ B.reshape(k * k, k * k) @ to_coords.T
        X, sensitivity = (t.to(A) for t in solve_sdcp(A_coords.double().cpu(), B_coords.double().cpu(), basis))
        ctx.save_for_backward(to_coords, X, sensitivity)
        return (to_coords.T @ X).reshape(k, k)

    @staticmethod
    def backward(ctx, d_X: Tensor) -> tuple[Tensor, Tensor]:
        """dX = sensitivity @ (dA + dB[X]), in the symmetric basis"""
        to_coords, X, sensitivity = ctx.saved_tensors
        k = d_X.shape[0]
        d_slack = sensitivity.T @ (to_coords @ d_X.flatten())
        d_A, d_B = to_coords.T @ d_slack, to_coords.T @ torch.outer(d_slack, X) @ to_coords
        return d_A.reshape(k, k), d_B.reshape(k, k, k, k)


sdcp = SDCP.apply
