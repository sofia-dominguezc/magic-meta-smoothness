"""Math on vectors of the parameter space, kept as a tensor per param (`Vector`), and on a few of them stacked"""

from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils._pytree import tree_map as tmap

Vector = dict[str, Tensor]  # a tensor per param {name: [*shape]}; "stacked": k of them {name: [k, *shape]}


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


def newton_along(direction: Vector, eigvecs: Vector, decays: Tensor) -> Vector:
    """`direction` with its component along each of the stacked orthonormal `eigvecs` scaled by `1 / max(decay, 1)`
    (`decays` [k] = step size * curvature): a step along it is the Newton step there, never longer than Euler's"""
    correction = (1 / decays.clamp_min(1) - 1) * dots(eigvecs, direction)
    return tmap(lambda d, u: d + torch.tensordot(correction, u, 1), direction, eigvecs)


def stack(vectors: Sequence[Vector]) -> Vector:
    """[{name: [*shape]}] -> {name: [k, *shape]}"""
    return tmap(lambda *v: torch.stack(v), *vectors)


def unstack(vectors: Vector) -> list[Vector]:
    """{name: [k, *shape]} -> [{name: [*shape]}]"""
    return [{name: v[i] for name, v in vectors.items()} for i in range(len(next(iter(vectors.values()))))]


def scaled(vectors: Vector, scales: Tensor) -> Vector:
    """scales[i] * vectors[i] of the stacked vectors"""
    return tmap(lambda v: v * scales.view(-1, *[1] * (v.ndim - 1)), vectors)


def gram(a: dict[str, Tensor], b: dict[str, Tensor]) -> Tensor:
    """<a_i, b_j> of the stacked vectors [ka, *shape], [kb, *shape] -> [ka, kb]"""
    return sum(a[name].flatten(1) @ b[name].flatten(1).T for name in a)


def dots(a: dict[str, Tensor], b: dict[str, Tensor]) -> Tensor:
    """<a_i, b_i> of the stacked vectors [k, *shape] (`b` may be one vector) -> [k]"""
    return sum((a[name] * b[name]).flatten(1).sum(1) for name in a)


def mix(matrix: Tensor, vectors: dict[str, Tensor]) -> dict[str, Tensor]:
    """sum_j matrix[i, j] * vectors[j] of the stacked vectors"""
    return tmap(lambda v: torch.tensordot(matrix, v, 1), vectors)


def pair_differences(point_grads: Sequence[Vector]) -> tuple[Vector, Vector]:
    """From the gradients at `p` and at each pair `p + o_i`, `p - o_i`, stacked over the pairs:
    (H o_i = (g+ - g-) / 2, d(o_i^T H o_i)/d(params) = g+ + g- - 2 g)"""
    grads, plus_grads, minus_grads = point_grads[0], stack(point_grads[1::2]), stack(point_grads[2::2])
    H_offsets = tmap(lambda plus, minus: (plus - minus) / 2, plus_grads, minus_grads)
    return H_offsets, tmap(lambda plus, minus, g: plus + minus - 2 * g, plus_grads, minus_grads, grads)


def debiased_ema(decay: float, totals: Vector, weight: Tensor, values: Vector) -> tuple[Vector, Vector, Tensor]:
    """EMA over the steps of each of the stacked `values` (a new row starts at zero):
    (the debiased averages, the next `totals`, the next `weight` [k])"""
    grown = lambda rows, k: torch.cat([rows, rows.new_zeros(k - len(rows), *rows.shape[1:])])
    totals = tmap(lambda total, value: decay * grown(total, len(value)) + (1 - decay) * value, totals, values)
    weight = decay * grown(weight, len(next(iter(values.values())))) + (1 - decay)
    return scaled(totals, 1 / weight), totals, weight


def oscillation_step(reg_grads: Vector, variances: Tensor, curvature_grads: Vector) -> Vector:
    """The central flow direction: g + sum_i variance_i / 2 * d(curvature_i)/d(params)"""
    return tmap(lambda g, C_grad: g + torch.tensordot(variances / 2, C_grad, 1), reg_grads, curvature_grads)


def power_iteration(H_eigvecs: Vector, joins: bool) -> Vector:
    """The next eigvecs: Gram-Schmidt of the stacked H u_i, then of seeded noise if one more `joins`"""
    vectors = unstack(H_eigvecs)
    if joins:
        generator = torch.Generator().manual_seed(len(vectors))
        vectors.append({name: torch.randn(v.shape, generator=generator).to(v) for name, v in vectors[0].items()})
    return stack(gram_schmidt(vectors))


def per_eig_stats(**values: Tensor) -> dict[str, Tensor]:
    """{name: [k]} -> {"name/i": []}, i from 1"""
    return {f"{name}/{i + 1}": value for name, per_eig in values.items() for i, value in enumerate(per_eig.unbind())}


def closest_axes(turned: Tensor) -> list[int]:
    """The column of `turned` [n, n] (orthonormal) matched to each coordinate axis, largest |entries| first"""
    n, order = len(turned), [-1] * len(turned)
    for index in turned.abs().flatten().argsort(descending=True).tolist():
        axis, column = divmod(index, n)
        if order[axis] < 0 and column not in order:
            order[axis] = column
    return order


class InverseSqrt(torch.autograd.Function):
    """matrix^(-1/2) of a symmetric positive definite matrix [k, k]. The backward (divided differences of the function between
    the eigenvalues) has no division by their gaps: finite at equal eigenvalues, unlike that of `eigh` or `svd`"""

    @staticmethod
    def forward(ctx, matrix: Tensor) -> Tensor:
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        roots = eigvals.clamp_min(torch.finfo(matrix.dtype).tiny).rsqrt()
        ctx.save_for_backward(eigvecs, roots)
        return (eigvecs * roots) @ eigvecs.T

    @staticmethod
    def backward(ctx, d_output: Tensor) -> Tensor:
        eigvecs, roots = ctx.saved_tensors
        # (a^(-1/2) - b^(-1/2)) / (a - b), with r = a^(-1/2), s = b^(-1/2): -r^2 s^2 / (r + s)
        differences = -(roots[:, None] * roots[None, :]) ** 2 / (roots[:, None] + roots[None, :])
        rotated = eigvecs.T @ ((d_output + d_output.T) / 2) @ eigvecs
        return eigvecs @ (rotated * differences) @ eigvecs.T


def closest_rotation(matrix: Tensor) -> Tensor:
    """The orthogonal matrix closest to `matrix` [k, k]: its polar factor M (M^T M)^(-1/2)"""
    return matrix @ InverseSqrt.apply(matrix.T @ matrix)


def bordered(matrix: Tensor, corner: Tensor) -> Tensor:
    """[n, n] -> [n + 1, n + 1] block diagonal with `corner` as the last entry"""
    last = torch.zeros(len(matrix) + 1, device=matrix.device, dtype=matrix.dtype)
    last[-1] = 1
    return F.pad(matrix, (0, 1, 0, 1)) + corner * torch.outer(last, last)
