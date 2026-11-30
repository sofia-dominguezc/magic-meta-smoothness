"""Optimizer states: the model parameters + the optimizer's tensors, and the step on them (`OptimState.step`, a pure function
of the state and the batch loss, so that MAGIC can differentiate through it), with the learning rate schedule."""

import math
from dataclasses import dataclass, field, replace
from typing import Callable, ClassVar, Iterator, Iterable, Mapping, Self, Sequence

import torch
from torch import Tensor

Forward = Callable[[dict[str, Tensor]], tuple[Tensor, Tensor]]  # params -> (batch loss [(R,)], outputs [(R,) B, C])
StepOutput = tuple[dict[str, Tensor], Tensor, Tensor]  # (grads, loss, outputs)


def dict_zip[T](*dicts: Mapping[str, T]) -> dict[str, tuple[T, ...]]:
    """e.g. {"a": 1, "b": 2}, {"a": 3, "b": 4} -> {"a": (1, 3), "b": (2, 4)}"""
    assert all(set(dicts[0]) == set(d) for d in dicts)
    return {key: tuple(d[key] for d in dicts) for key in dicts[0]}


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
    """All model + optimizer state tensors, organized into dict[str, Tensor] objects:
    - `groups`: the differentiable state (what MAGIC backpropagates through)
    - `aux`: non-differentiable state, carried along detached (`stats`: the scalars a step logs, if any)
    """

    groups: ClassVar[tuple[str, ...]] = ("params",)
    aux: ClassVar[tuple[str, ...]] = ("stats",)

    params: dict[str, Tensor]  # model parameters
    lr: LRSchedule
    wd: float = 0.0  # weight decay
    stats: dict[str, Tensor] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.lr, dict):  # saved by `asdict`
            self.lr = LRSchedule(**self.lr)

    def __iter__(self) -> Iterator[Tensor]:
        """All differentiable state tensors"""
        return (t for group in self.groups for t in getattr(self, group).values())

    def unflatten(self, tensors: Iterable[Tensor]) -> Self:
        """Inverse of iterating: a state like this one holding `tensors` instead"""
        it = iter(tensors)
        new_state = {
            group: {k: next(it) for k in getattr(self, group)} for group in self.groups
        }
        return replace(self, **new_state)

    def apply(self, fn: Callable[[Tensor], Tensor]) -> Self:
        """A copy of the state with each tensor (including aux, kept detached) replaced by `fn(tensor)`"""
        new_state: dict[str, dict[str, Tensor]] = {}
        for group in (*self.groups, *self.aux):
            new_state[group] = {k: fn(t) for k, t in getattr(self, group).items()}
            if group in self.aux:
                new_state[group] = {k: t.detach() for k, t in new_state[group].items()}
        return replace(self, **new_state)

    def cotangent(self, d_params: dict[str, Tensor]) -> Self:
        """A (batched) OptimState with `d_params` in the `params` field and zero elsewhere"""
        n_fns = len(next(iter(d_params.values())))
        zero_state = self.apply(lambda t: t.new_zeros(n_fns, *t.shape))
        return replace(zero_state, params=d_params)

    def step(self, t: int, forward_fn: Forward, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """Step `t` on the loss of `forward_fn` (one loss per model if the state is batched).
        `create_graph`: make the step differentiable"""
        loss, out = forward_fn(self.params)  # () or (#models,)
        grads = torch.autograd.grad(loss.sum(), self.params, create_graph=create_graph)
        return self._update(t, grads), grads, loss, out

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        """The state after step `t` with the gradients `grads`"""
        raise NotImplementedError

    def vjp(
        self, t: int, forward_fn: Forward, inputs: Sequence[Tensor],
        cotangents: "OptimState", next_state: "OptimState | None" = None,
    ) -> Sequence[Tensor]:
        """Backward of `step`: d(next_state)/d(inputs) at `cotangents` (batched)
        `next_state` = what `step` returned (detached), if known"""
        stepped = self.step(t, forward_fn, create_graph=True)[0]
        return torch.autograd.grad(list(stepped), inputs, list(cotangents), is_grads_batched=True)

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
        params = {
            k: p - self.lr(t) * (g + self.wd * p)
            for k, (p, g) in dict_zip(self.params, grads).items()
        }
        return replace(self, params=params)

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class NoisySGDState(SGDState):
    """SGD with the gradient at `params + EPS * N(0, 1)`"""

    EPS: float = 0.01  # noise level
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)  # of one model's params (for the noise)

    def __post_init__(self):
        super().__post_init__()
        if not self.shapes:
            self.shapes = {k: tuple(p.shape) for k, p in self.params.items()}

    def step(self, t: int, forward_fn: Forward, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """Step `t` on the loss of `forward_fn` (one loss per model if the state is batched)"""
        device = next(iter(self.params.values())).device
        gen = torch.Generator(device).manual_seed(t)
        params = {
            k: p + self.EPS * torch.randn(self.shapes[k], generator=gen, device=device, dtype=p.dtype)
            for k, p in self.params.items()
        }
        loss, out = forward_fn(params)  # () or (#models,)
        grads = torch.autograd.grad(loss.sum(), params, create_graph=create_graph)
        return self._update(t, grads), grads, loss, out


@dataclass(kw_only=True)
class SGDMomentumState(SGDState):
    groups = ("params", "buffer")
    momentum: float = 0.9
    buffer: dict[str, Tensor] = field(default_factory=dict)  # None -> zeros

    def __post_init__(self):
        super().__post_init__()
        if not self.buffer:
            self.buffer = {k: torch.zeros_like(p) for k, p in self.params.items()}

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        buffer = {
            k: self.momentum * buf + g + self.wd * p
            for k, (p, buf, g) in dict_zip(self.params, self.buffer, grads).items()
        }
        params = {
            k: p - self.lr(t) * buf for k, (p, buf) in dict_zip(self.params, buffer).items()
        }
        return replace(self, params=params, buffer=buffer)

    @property
    def stability_threshold(self) -> float:
        return 2 * (1 + self.momentum)


@dataclass(kw_only=True)
class AdamState(OptimState):
    """Adam as in torch.optim.Adam (L2 weight decay), with the μP learning rates `lrs`."""

    groups = ("params", "first_moment", "second_moment")
    lr_mults: dict[str, float] = field(default_factory=dict)  # per-tensor lr multipliers (μP: 1/sqrt(numel))
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    first_moment: dict[str, Tensor] = field(default_factory=dict)  # None -> zeros
    second_moment: dict[str, Tensor] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not self.lr_mults:
            self.lr_mults = {k: p.numel() ** -0.5 for k, p in self.params.items()}
        if not self.first_moment:
            self.first_moment = {k: torch.zeros_like(p) for k, p in self.params.items()}
        if not self.second_moment:
            self.second_moment = {k: torch.zeros_like(p) for k, p in self.params.items()}

    def _step_sizes(self, second_moment: dict[str, Tensor], t: int) -> dict[str, Tensor]:
        """Per-element step size of step t The (t + 1)-th, for the bias correction"""
        beta1, beta2, n_steps, lr = *self.betas, t + 1, self.lr(t)
        bias_corrected = {k: v / (1 - beta2**n_steps) for k, v in second_moment.items()}
        return {
            k: lr * self.lr_mults[k] / (1 - beta1**n_steps) / (v.sqrt() + self.eps)
            for k, v in bias_corrected.items()
        }

    def _update(self, t: int, grads: dict[str, Tensor]) -> Self:
        beta1, beta2 = self.betas
        reg_grads = {
            k: g + self.wd * p for k, (g, p) in dict_zip(grads, self.params).items()
        }
        first_moment = {
            k: beta1 * m + (1 - beta1) * g
            for k, (m, g) in dict_zip(self.first_moment, reg_grads).items()
        }
        second_moment = {
            k: beta2 * v + (1 - beta2) * g * g
            for k, (v, g) in dict_zip(self.second_moment, reg_grads).items()
        }
        step_sizes = self._step_sizes(second_moment, t)
        params = {
            k: p - size * m
            for k, (p, m, size) in dict_zip(self.params, first_moment, step_sizes).items()
        }
        return replace(self, params=params, first_moment=first_moment, second_moment=second_moment)

    def precond(self, t: int) -> dict[str, Tensor]:
        return self._step_sizes(self.second_moment, t)

    @property
    def stability_threshold(self) -> float:
        """Cohen et al. 2022, "Adaptive gradient methods at the edge of stability" """
        return 2 * (1 + self.betas[0]) / (1 - self.betas[0])


@dataclass(kw_only=True)
class HeunState(OptimState):
    """2-stage Runge-Kutta on the gradient flow (+ eps * 1-stage loss)"""

    eps: float = 0.0  # weight of the 1-stage loss

    def step(self, t: int, forward_fn: Forward, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The grads, loss and outputs are at `params` (the first stage)"""
        loss, out = forward_fn(self.params)
        grads = torch.autograd.grad(loss.sum(), self.params, create_graph=create_graph)

        trial_params = {k: p - self.lr(t) * (g + self.wd * p) for k, (p, g) in dict_zip(self.params, grads).items()}
        trial_loss = forward_fn(trial_params)[0]
        trial_grads = torch.autograd.grad(trial_loss.sum(), trial_params, create_graph=create_graph)

        params = {
            k: p - self.lr(t) * 0.5 * ((1 + self.eps) * (g + self.wd * p) + (1 - self.eps) * (trial_g + self.wd * trial_p))
            for k, (p, g, trial_p, trial_g) in dict_zip(self.params, grads, trial_params, trial_grads).items()
        }
        return replace(self, params=params), grads, loss, out

    @property
    def stability_threshold(self) -> float:
        return 2.0


@dataclass(kw_only=True)
class EdgeFlowState(OptimState):
    """Edge Flow (Marion 2026, Algorithm 1) with two modifications:
        - Track the top N_EIGS eigenspace, with a full oscillation covariance on it
        - Approximate `Hv = (grad L(p + v) - grad L(p - v)) / 2`
    The cost is `2 * N_EIGS` model calls per step; no higher derivatives.
    """

    N_EIGS: ClassVar[int] = 2
    SUBSTEPS: ClassVar[int] = 1
    MIN_EPS: ClassVar[float] = 1e-3

    groups = ("params", "eigvecs", "sigma")
    # {name: [k, *shape]} orthonormal basis of the eigenspace
    eigvecs: dict[str, Tensor] = field(default_factory=dict)
    # {"sigma": [k, k]} upper triangular: the covariance in the eigenspace is sigma^T sigma
    sigma: dict[str, Tensor] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        first = next(iter(self.params.values()))
        if not self.eigvecs:
            g = torch.Generator().manual_seed(0)
            noise = [
                {
                    name: torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.device, p.dtype)
                    for name, p in self.params.items()
                }
                for _ in range(self.N_EIGS)
            ]
            self.eigvecs = self._stacked(self._gram_schmidt(noise)[0])
        if not self.sigma:
            self.sigma = {"sigma": self.MIN_EPS * torch.eye(self.N_EIGS, dtype=first.dtype, device=first.device)}
        if not self.stats:
            nan = torch.tensor(float("nan"), dtype=first.dtype, device=first.device)
            ids = range(1, self.N_EIGS + 1)
            self.stats = (
                {f"sharpness/{i}": nan for i in ids}
                | {f"eig_residual/{i}": nan for i in ids}
                | {f"sigma/{i}": torch.full_like(nan, self.MIN_EPS) for i in ids}
                | {"sigma_correlation": torch.zeros_like(nan)}
            )

    @staticmethod
    def _gram_schmidt(vectors: Sequence[dict[str, Tensor]]) -> tuple[list[dict[str, Tensor]], Tensor]:
        """-> (orthonormal vectors, [k, k] lower triangular coefficients of `vectors` on them)"""
        orthonormal: list[dict[str, Tensor]] = []
        coefficients: list[Tensor] = []
        for vector in vectors:
            row = []
            for previous in orthonormal:
                overlap = sum((u * v).sum() for u, v in dict_zip(previous, vector).values())
                vector = {name: v - overlap * u for name, (u, v) in dict_zip(previous, vector).items()}
                row.append(overlap)
            norm = sum(v.pow(2).sum() for v in vector.values()).sqrt()
            orthonormal.append({name: v / norm for name, v in vector.items()})
            row += [norm] + [torch.zeros_like(norm)] * (len(vectors) - len(row) - 1)
            coefficients.append(torch.stack(row))
        return orthonormal, torch.stack(coefficients)

    @staticmethod
    def _stacked(vectors: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
        """[{name: [*shape]}] -> {name: [k, *shape]}"""
        return {name: torch.stack([vector[name] for vector in vectors]) for name in vectors[0]}

    def _avg_step(
        self, forward_fn: Forward, vector: dict[str, Tensor], create_graph: bool = False
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], Tensor, Tensor]:
        """The two points along `vector`: (L(p + sqrt(k) * v) + L(p - sqrt(k) * v)) / (2 * k)"""
        n_eigs = self.N_EIGS
        left, right = (
            {name: p + sign * n_eigs**0.5 * v for name, (p, v) in dict_zip(self.params, vector).items()}
            for sign in (1, -1)
        )
        (left_loss, left_out), (right_loss, right_out) = forward_fn(left), forward_fn(right)
        left_grads, right_grads = (
            torch.autograd.grad(point_loss, self.params, create_graph=create_graph)
            for point_loss in (left_loss, right_loss)
        )
        grads = {
            name: (lg + rg) / (2 * n_eigs)
            for name, (lg, rg) in dict_zip(left_grads, right_grads).items()
        }
        H_vector = {
            name: (lg - rg) / (2 * n_eigs**0.5) + self.wd * v
            for name, (lg, rg, v) in dict_zip(left_grads, right_grads, vector).items()
        }
        loss = (left_loss + right_loss) / (2 * n_eigs)
        out = (left_out + right_out) / (2 * n_eigs)
        return grads, H_vector, loss, out

    @torch.no_grad()
    def _stats(self, coefficients: Tensor, H_coefficients: Tensor, covariance: Tensor) -> dict[str, Tensor]:
        """- sharpness/i: |H u_i| of eigvec u_i
        - eig_residual/i: sin of the angle between u_i and H u_i
        - sigma/i: oscillation std along u_i; sigma_correlation: the largest |correlation| between two of them
        `(H_)coefficients`: [k, k] of the vectors and H @ vectors on the new eigvecs; `covariance`: the new one"""
        sigma = self.sigma["sigma"]
        eigvecs = torch.linalg.solve_triangular(sigma, coefficients, upper=True)  # U on the new eigvecs
        H_eigvecs = torch.linalg.solve_triangular(sigma, H_coefficients, upper=True)  # H U
        sharpness = H_eigvecs.norm(dim=1)
        cosine = (eigvecs * H_eigvecs).sum(1) / sharpness
        residual = (1 - cosine.pow(2)).clamp_min(0).sqrt()
        std = covariance.diagonal().sqrt()
        correlation = (covariance / torch.outer(std, std)).fill_diagonal_(0).abs().amax()
        per_eig = {"sharpness": sharpness, "eig_residual": residual, "sigma": std}
        stats = {f"{name}/{i + 1}": s for name, values in per_eig.items() for i, s in enumerate(values.unbind())}
        return stats | {"sigma_correlation": correlation}

    def step(self, t: int, forward_fn: Forward, create_graph: bool = False) -> tuple[Self, *StepOutput]:
        """The loss is averaged over `p + d^T eigvecs` where `E[d] = 0` and `E[dd^T] = sigma^T sigma`"""
        sigma = self.sigma["sigma"]
        lr, rho = self.lr(t), self.lr(t) / self.SUBSTEPS  # Edge-Flow step size
        loss: Tensor | float = 0.0
        out: Tensor | float = 0.0
        grads = {name: torch.zeros_like(p) for name, p in self.params.items()}
        vectors: list[dict[str, Tensor]] = []  # oscillation directions
        H_vectors: list[dict[str, Tensor]] = []  # H @ vectors
        for i in range(self.N_EIGS):
            vector_i = {name: torch.tensordot(sigma[i], u, 1) for name, u in self.eigvecs.items()}
            grads_i, H_vector_i, loss_i, out_i = self._avg_step(forward_fn, vector_i, create_graph)
            grads = {k: g + gi for k, (g, gi) in dict_zip(grads, grads_i).items()}
            loss = loss + loss_i
            out = out + out_i
            vectors.append(vector_i)
            H_vectors.append(H_vector_i)

        params = {name: p - rho * (g + self.wd * p) for name, (p, g) in dict_zip(self.params, grads).items()}
        _eigvecs, H_coefficients = self._gram_schmidt(H_vectors)  # H @ vectors = H_coefficients @ eigvecs
        eigvecs = self._stacked(_eigvecs)
        coefficients = sum(
            v.flatten(1) @ u.flatten(1).T for v, u in dict_zip(self._stacked(vectors), eigvecs).values()
        )
        # v <- v + rho * (H v - 2 / lr * v) projected to the new basis
        sigma = (1 - 2 * rho / lr) * coefficients + rho * H_coefficients
        covariance = sigma.T @ sigma + torch.diag(sigma.new_full((self.N_EIGS,), self.MIN_EPS**2))
        sigma = torch.linalg.cholesky_ex(covariance).L.T

        stats = self._stats(coefficients.detach(), H_coefficients.detach(), covariance.detach())
        new_state = replace(self, params=params, eigvecs=eigvecs, sigma={"sigma": sigma}, stats=stats)
        return new_state, grads, loss, out

    def precond(self, t: int) -> Mapping[str, Tensor | float]:
        return {k: self.lr(t) / self.SUBSTEPS for k in self.params}

    @property
    def stability_threshold(self) -> float:
        """2 / eta on the scale of the step rho"""
        return 2 / self.SUBSTEPS
