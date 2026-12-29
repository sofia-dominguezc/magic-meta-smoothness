import pytest
import torch
from torch.func import functional_call

from src.objective import cross_entropy
from src.solvers import minres, sdcp, symmetric_basis
from test.test_magic import setup


def problem(k: int, seed: int, shift: float = 0.0):
    """A random symmetric A + shift * I [k, k] and PSD operator B [k, k, k, k] (condition number ~100)"""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(k, k, generator=g)
    basis = symmetric_basis(k)
    root = torch.randn(basis.shape[1], basis.shape[1], generator=g) * torch.logspace(0, -1, basis.shape[1])
    return (A + A.T) / 2 + shift * torch.eye(k), (basis @ root @ root.T @ basis.T).reshape(k, k, k, k)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_sdcp_is_complementary(k, float64):
    """X and A + B[X] are PSD and orthogonal, whatever the rank of X (0 when A is PSD); the closed form for k = 1."""
    ranks = set()
    for seed in range(12):
        A, B = problem(k, seed, shift=[-2.0, 0.0, 1.0, 5.0][seed % 4])
        X = sdcp(A, B)
        slack = A + torch.einsum("ijkl,kl->ij", B, X)
        scale = A.norm() * (X.norm() + A.norm() / B.norm())
        assert torch.linalg.eigvalsh(X).min() >= -1e-10 * X.norm() and torch.linalg.eigvalsh(slack).min() >= -1e-10 * A.norm()
        assert (X * slack).sum().abs() <= 1e-10 * scale
        ranks.add(int((torch.linalg.eigvalsh(X) > 1e-8 * X.norm().clamp_min(1e-30)).sum()))
        if seed % 4 == 3:
            assert torch.linalg.eigvalsh(A).min() > 0 and (X == 0).all()
        if k == 1:
            torch.testing.assert_close(X, (-A / B[0, 0]).clamp_min(0))
    assert 0 in ranks and max(ranks) > 0 and (k == 1 or any(0 < rank < k for rank in ranks))  # incl. rank-deficient solutions


@pytest.mark.parametrize("k, seed, shift", [(1, 0, -1.0), (2, 1, 0.0), (3, 2, 0.0), (4, 3, 0.3), (4, 4, -3.0)])
def test_sdcp_derivative_matches_finite_differences(k, seed, shift, float64):
    """d<C, X>/d(A, B) by the implicit function theorem against central finite differences."""
    A, B = problem(k, seed, shift)
    A.requires_grad_(), B.requires_grad_()
    g = torch.Generator().manual_seed(seed)
    C, dA = torch.randn(k, k, generator=g), torch.randn(k, k, generator=g)
    basis = symmetric_basis(k)
    dB = torch.randn(basis.shape[1], basis.shape[1], generator=g)
    dA, dB = dA + dA.T, (basis @ (dB + dB.T) @ basis.T).reshape(k, k, k, k)
    grad_A, grad_B = torch.autograd.grad((C * sdcp(A, B)).sum(), (A, B))
    eps = 1e-6
    finite_diff = (C * (sdcp(A + eps * dA, B + eps * dB) - sdcp(A - eps * dA, B - eps * dB))).sum() / (2 * eps)
    torch.testing.assert_close((grad_A * dA).sum() + (grad_B * dB).sum(), finite_diff, rtol=1e-5, atol=0)


@pytest.mark.parametrize("indefinite", [False, True])
def test_minres_matches_dense(indefinite, float64):
    """MINRES against a dense solve on a positive definite and on an indefinite symmetric system (where CG breaks down; the
    solution flips the sign of the negative-curvature components, unlike |A|^-1): fixed iterations, the residual estimate,
    early stopping, warm start, preconditioner."""
    g = torch.Generator().manual_seed(0)
    n, m, shift = 40, 3, 0.5
    eigs = torch.linspace(0.1, 10, n)
    if indefinite:
        eigs[: n // 3] = -eigs[: n // 3] - 1  # the shift leaves eigenvalues of both signs
    assert (eigs + shift).abs().min() > 0.5
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    A = Q @ torch.diag(eigs) @ Q.T
    B = torch.randn(n, m, generator=g)
    B[:, -1] = 0  # a zero column stays zero
    expected = torch.linalg.solve(A + shift * torch.eye(n), B)

    X, res, n_iter = minres(A.__matmul__, B, shift=shift, rtol=0, max_iter=10)  # partial: the residual estimate is exact
    assert n_iter == 10
    torch.testing.assert_close(res, torch.linalg.norm(B - (A @ X + shift * X), dim=0), rtol=1e-6, atol=1e-12)
    X, res, n_iter = minres(A.__matmul__, B, shift=shift, rtol=0, max_iter=n)  # in exact arithmetic n iterations are exact
    torch.testing.assert_close(X, expected, rtol=1e-8, atol=1e-8)

    X, res, n_iter = minres(A.__matmul__, B, shift=shift, rtol=1e-8, max_iter=n)  # error <= residual / min |eig + shift|
    assert n_iter < n and (res <= 1e-8 * torch.linalg.norm(B, dim=0)).all()
    torch.testing.assert_close(X, expected, rtol=1e-5, atol=1e-6)
    x0 = expected + 1e-4 * torch.randn(n, m, generator=g)
    X, _, n_warm = minres(A.__matmul__, B, shift=shift, rtol=1e-8, max_iter=n, x0=x0)
    assert n_warm < n_iter
    torch.testing.assert_close(X, expected, rtol=1e-5, atol=1e-6)
    M = 1 / (A.diagonal() + shift).abs()  # Jacobi (|.| keeps it positive definite on the indefinite system)
    X, res, n_iter = minres(A.__matmul__, B, shift=shift, rtol=1e-8, max_iter=n, precond=lambda V: M[:, None] * V)
    torch.testing.assert_close(X, expected, rtol=1e-5, atol=1e-6)


def test_minres_damped_hessian(float64):
    """(H + shift I)^-1 G on the tiny MLP with `hvp_fn` as the black box (flat <-> dict translation as in `hessian_eigs`)
    against the dense Hessian; the damping leaves H + shift I indefinite."""
    magic, _, _, state = setup("sgd")
    X, Y, _ = magic.loader.get_batch(0)
    params = {k: p.clone().requires_grad_() for k, p in state.params.items()}
    sizes = [p.numel() for p in params.values()]

    def loss(flat: torch.Tensor) -> torch.Tensor:
        unflat = {k: v.view_as(p) for (k, p), v in zip(params.items(), flat.split(sizes))}
        return cross_entropy(functional_call(magic.objective.model, unflat, (X,)), Y).mean()

    flat = torch.cat([p.detach().flatten() for p in params.values()])
    H = torch.func.hessian(loss)(flat)
    eigs = torch.linalg.eigvalsh(H)  # ascending; many are negative at init
    neg = eigs[eigs < 0]
    i = (neg[1:] - neg[:-1]).argmax()
    shift = -(neg[i] + neg[i + 1]) / 2  # the middle of the largest gap between negative eigenvalues: indefinite, nonsingular
    assert (eigs + shift).abs().min() > 1e-2 * eigs[-1]

    hvp_fn = magic.objective.hvp_fn(params, X, Y)  # V {name: [m, *shape]} -> H V

    def A(V: torch.Tensor) -> torch.Tensor:  # [#params, m] -> [#params, m]
        unflat = {k: v.T.reshape(-1, *p.shape) for (k, p), v in zip(params.items(), V.split(sizes))}
        return torch.cat([v.flatten(1) for v in hvp_fn(unflat).values()], dim=1).T

    G = torch.randn(sum(sizes), 2, generator=torch.Generator().manual_seed(1))
    expected = torch.linalg.solve(H + shift * torch.eye(sum(sizes)), G)
    Xs, res, n_iter = minres(A, G, shift=shift, rtol=1e-8, max_iter=sum(sizes))
    assert n_iter < sum(sizes)
    torch.testing.assert_close(Xs, expected, rtol=1e-5, atol=1e-6)
