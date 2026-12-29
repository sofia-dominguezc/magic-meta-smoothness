"""The loss as a function of the model parameters on given examples (`Objective`), its derivatives (gradients, Hessian-vector
products), the losses and metrics, and the math on vectors of the parameter space (a tensor per param, `Vector`)."""

import os
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.func import functional_call, grad, jvp, vmap
from torch.utils._pytree import tree_map as tmap


def allow_tf32(enabled: bool):
    """TF32 convolutions and matmuls on A100 / L4 (~1e-3 precision, too noisy for the finite differences), for the whole process"""
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = enabled


allow_tf32(False)  # (cuDNN's is on by default)


# Bit-reproducible GPU kernels (cuDNN's convolutions, cuBLAS, the rest warns if it can't), so `Magic.replay` recomputes the same states
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # (read when cuBLAS starts)
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)


class LossFn(Protocol):
    """out: [B, C], int labels: [B] -> per-example loss: [B]"""
    def __call__(self, out: Tensor, Y: Tensor) -> Tensor: ...


def cross_entropy(out: Tensor, Y: Tensor) -> Tensor:
    return F.cross_entropy(out, Y, reduction="none")


def mse(out: Tensor, Y: Tensor) -> Tensor:
    """Squared error to the one-hot labels (built by comparison, as `F.one_hot` doesn't support vmap)"""
    one_hot = (Y[:, None] == torch.arange(out.shape[1], device=out.device)).to(out.dtype)
    return 0.5 * (out - one_hot).pow(2).sum(-1)


LOSSES: dict[str, LossFn] = {"ce": cross_entropy, "mse": mse}


def metrics(out: Tensor, Y: Tensor) -> dict[str, Tensor]:
    """Per-example classification metrics of the model: accuracy and margin."""
    correct = out.gather(1, Y[:, None])[:, 0]
    best_other = out.scatter(1, Y[:, None], float("-inf")).max(1).values
    return {"acc": (out.argmax(1) == Y).to(out.dtype), "margin": correct - best_other}


class HVP(Protocol):
    """V {name: [m, *shape]} -> H V (batched over the leading dim m), or a single vector {name: [*shape]} -> H v;
    `create_graph=True` for a differentiable H V"""
    def __call__(self, V: dict[str, Tensor], create_graph: bool = False) -> dict[str, Tensor]: ...


def hvp_from_grads(grads: dict[str, Tensor], params: dict[str, Tensor]) -> HVP:
    """V -> H V = d(grads . V) / d params by stateful 2nd-order autograd: `grads` computed with create_graph at the leaves `params`"""
    def hvp_fn(V: dict[str, Tensor], create_graph: bool = False) -> dict[str, Tensor]:
        batched = next(iter(V.values())).ndim > next(iter(params.values())).ndim
        return torch.autograd.grad(
            list(grads.values()), params, [V[k] for k in grads],
            retain_graph=True, create_graph=create_graph, is_grads_batched=batched,
        )

    return hvp_fn


def _forward_hvp(forward_fn: Callable, params: dict[str, Tensor], V: dict[str, Tensor]) -> dict[str, Tensor]:
    """H V for V {name: [m, *shape]}, forward-over-reverse"""
    grad_fn = grad(lambda p: forward_fn(p)[0])
    return vmap(lambda v: jvp(grad_fn, (params,), (v,))[1])(V)


_compiled_forward_hvp = torch.compile(_forward_hvp)  # (module-level: one cache for every step's `forward_fn`)


def hvp_from_forward(forward_fn: Callable, params: dict[str, Tensor], compile: bool = False) -> HVP:
    """V -> H V of the loss `forward_fn(params)[0]` by torch.func, without a graph (`compile`: torch.compiled, once per number of vectors)"""
    params = {k: p.detach() for k, p in params.items()}
    hvp = _compiled_forward_hvp if compile else _forward_hvp

    def hvp_fn(V: dict[str, Tensor], create_graph: bool = False) -> dict[str, Tensor]:
        assert not create_graph
        if next(iter(V.values())).ndim > next(iter(params.values())).ndim:
            return hvp(forward_fn, params, V)
        return {k: Hv[0] for k, Hv in hvp(forward_fn, params, {k: v[None] for k, v in V.items()}).items()}

    return hvp_fn


@dataclass(frozen=True, kw_only=True)
class Objective:
    """The loss `loss_fn` of `model` as a function of its params dict, on the examples it is given.
    - `bf16`: the model forward in bfloat16 (autocast)
    """

    model: nn.Module
    loss_fn: LossFn
    bf16: bool = False

    def example_losses(self, params: dict[str, Tensor], X: Tensor, Y: Tensor) -> tuple[Tensor, Tensor]:
        """The model on a batch: (per-example losses [B], outputs [B, C])"""
        with torch.autocast(X.device.type, torch.bfloat16, enabled=self.bf16):
            out: Tensor = functional_call(self.model, params, (X,))
        out = out.to(X.dtype)
        return self.loss_fn(out, Y), out

    def forward(
        self, params: dict[str, Tensor], X: Tensor, Y: Tensor, weights: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """The model on a batch: (mean loss, with the example `weights` [B] if given; outputs [B, C])"""
        losses, out = self.example_losses(params, X, Y)
        # (a dot product: `(weights * losses).mean()` doesn't torch.compile under nested forward mode; the weights divided, not the
        # loss: under vmap its tangent meets the zero tangent of the Python number, a CPU scalar that breaks inductor's constant folding)
        return losses.mean() if weights is None else torch.dot(weights / len(losses), losses), out

    @torch.no_grad()
    def eval_loss(self, params: dict[str, Tensor], batches: Iterable[tuple[Tensor, Tensor]]) -> tuple[Tensor, dict[str, Tensor]]:
        """Mean loss and metrics of `params` over the examples of `batches` (X, Y)"""
        n_examples = 0
        sums: dict[str, Tensor] = {}
        for X, Y in batches:
            losses, out = self.example_losses(params, X, Y)
            for k, v in {"loss": losses, **metrics(out, Y)}.items():
                sums[k] = sums.get(k, 0) + v.sum()
            n_examples += len(X)
        means = {k: total / n_examples for k, total in sums.items()}
        return means.pop("loss"), means

    def hvp_fn(self, params: dict[str, Tensor], X: Tensor, Y: Tensor) -> HVP:
        """`hvp_from_grads` of the mean loss of the batch (X, Y) at `params`"""
        params = {k: p.detach().requires_grad_() for k, p in params.items()}
        grads = torch.autograd.grad(self.forward(params, X, Y)[0], params, create_graph=True)
        return hvp_from_grads(grads, params)

    def eval_grads(self, params: dict[str, Tensor], eval_sets: Sequence[tuple[Tensor, Tensor]]) -> tuple[Tensor, dict[str, Tensor]]:
        """(f [#fns], df/d(params) {name: [#fns, *shape]}): f_i = mean loss on the examples (X_i, Y_i) of `eval_sets`"""
        params = {k: p.detach().requires_grad_() for k, p in params.items()}
        device = next(iter(params.values())).device
        losses = [self.forward(params, X.to(device), Y.to(device))[0] for X, Y in eval_sets]
        grads = [torch.autograd.grad(loss, params) for loss in losses]
        return torch.stack(losses).detach(), {k: torch.stack([g[k] for g in grads]) for k in params}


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


def power_iteration(H_eigvecs: Vector, joins: bool) -> Vector:
    """The next eigvecs: Gram-Schmidt of the stacked H u_i, then of seeded noise if one more `joins`"""
    vectors = unstack(H_eigvecs)
    if joins:
        generator = torch.Generator().manual_seed(len(vectors))
        vectors.append({name: torch.randn(v.shape, generator=generator).to(v) for name, v in vectors[0].items()})
    return stack(gram_schmidt(vectors))
