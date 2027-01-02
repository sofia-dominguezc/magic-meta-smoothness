import ctypes
import math
import functools
from contextlib import contextmanager
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Any, Callable, Concatenate, Generator, Iterable, Iterator, Self, Sequence

import torch
import torch.autograd.forward_ad as fwAD
from polytensors import PolyTensor
from torch import Tensor

from src.data import Loader
from src.solvers import hessian_eigs
from src.logging import Logger, l2_norm
from src.objective import Objective, hvp_from_forward, metrics
from src.optimizers import OptimState, backward
from src.central_flow import CentralFlowState, chunked_hvp


class traceable[**P, Y, R]:
    """Decorator of a generator method `g`, which then also runs as a plain function:
    - `obj.g(...)`: runs it to the end, returns its return value
    - `obj.g.trace(...)`: the generator, i.e. the yielded values
    The purpose is that extra logging can be attached for free to the given function.
    """

    def __init__(self, g: Callable[Concatenate[Any, P], Generator[Y, None, R]], obj: Any = None):
        self.g, self.obj = g, obj
        functools.update_wrapper(self, g)

    def __get__(self, obj: Any, objtype: type | None = None) -> Self:
        return self if obj is None else type(self)(self.g, obj)

    def trace(self, *args: P.args, **kwargs: P.kwargs) -> Iterator[Y]:
        return self.g(self.obj, *args, **kwargs)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        gen = self.g(self.obj, *args, **kwargs)
        while True:
            try:
                next(gen)
            except StopIteration as e:
                return e.value


class Stepper:
    """Context manager around a training step"""

    @contextmanager
    def attach(self, state: OptimState) -> Generator[OptimState, None, None]:
        yield state

    def detach(self, next_state: OptimState) -> OptimState:
        return next_state.apply(lambda s: s.detach())

    def value(self, x: Tensor) -> Tensor:
        """The plain tensor of an output of the attached step (loss, model outputs)"""
        return x.detach()


class ForwardMode(Stepper):
    """Attach a forward-mode AD vector before a step and detach on exit"""

    def __init__(self, tangent: OptimState):
        self.tangent = tangent

    @contextmanager
    def attach(self, state: OptimState) -> Generator[OptimState, None, None]:
        with fwAD.dual_level():
            yield state.unflatten([fwAD.make_dual(s, tan) for s, tan in zip(state, self.tangent)])

    def detach(self, next_state: OptimState) -> OptimState:
        detached = next_state.apply(lambda s: s.detach())
        self.tangent = detached.unflatten([fwAD.unpack_dual(s).tangent.detach() for s in next_state])
        return detached


class TaylorMode(Stepper):
    """Attach the Taylor coefficients of the state (orders 1, ..., K) in one scalar eps before a step and detach on exit:
    the state and the training weights 1 + eps * direction are truncated power series in eps, stepped like tensors
    (`PolyTensor`s, github.com/samuel-gunn/poly-tensors)"""

    def __init__(self, coeffs: list[OptimState]):
        self.coeffs = coeffs

    @classmethod
    def zeros(cls, state: OptimState, order: int):
        """A state that doesn't depend on eps"""
        return cls([state.unflatten([torch.zeros_like(s) for s in state]) for _ in range(order)])

    @staticmethod
    def weights(direction: Tensor, order: int) -> Tensor:
        """The training weights 1 + eps * `direction` [N] (the `weights` of `Magic.train`)"""
        return PolyTensor((torch.ones_like(direction), direction), degree=order)

    def series(self, state: OptimState) -> OptimState:
        """The state whose tensors are the power series `state` + sum_k eps^k `coeffs[k - 1]`"""
        orders = [list(order) for order in self.coeffs]
        return state.unflatten([PolyTensor((s, *(order[i].to(s.device) for order in orders))) for i, s in enumerate(state)])

    @contextmanager
    def attach(self, state: OptimState) -> Generator[OptimState, None, None]:
        with PolyTensor.retain_wrappers(), PolyTensor.plain_range():
            yield self.series(state)

    def detach(self, next_state: OptimState) -> OptimState:
        self.coeffs = [next_state.unflatten([s.coeffs[k].detach() for s in next_state]) for k in range(1, len(self.coeffs) + 1)]
        return next_state.apply(lambda s: s.value if isinstance(s, PolyTensor) else s)  # (the saved gradients too)

    def value(self, x: Any) -> Tensor:  # (a `PolyTensor`)
        return x.value.detach()

    @torch.no_grad()
    def losses(self, objective: Objective, state: OptimState, batches: Iterable[tuple[Tensor, Tensor]]) -> Tensor:
        """The Taylor coefficients [K + 1, #examples] of the loss of each example of `batches` (X, Y) at `state`"""
        with PolyTensor.plain_range():
            params = self.series(state).params
            return torch.cat([torch.stack(objective.example_losses(params, X, Y)[0].coeffs) for X, Y in batches], 1)


@dataclass(frozen=True, kw_only=True)
class Magic:
    """Training on the batches of `loader` with the loss `objective`,
        forward (`train`, `replay`) and backward (`backprop`: MAGIC).
    `train` is `traceable`: `.trace(...)` for its intermediate values
    """

    objective: Objective
    loader: Loader
    compile: bool = False

    @property
    def device(self) -> torch.device | str | None:
        return self.loader.device

    @traceable
    def train(
        self, init_state: OptimState, *, n_steps: int, start: int = 0, weights: Tensor | None = None,
        stepper: Stepper = Stepper(), pbar: bool = True,
    ) -> Generator[tuple[int, OptimState, dict[str, Tensor] | None, dict[str, Tensor]], None, OptimState]:
        """Train on steps [start, start + n_steps) and return the trained state.
        Yields (t, state_t, update_t = the step's direction, metrics_t = the step's loss, mean metrics and stats)
        """
        state = init_state.apply(lambda t: t.to(self.device, non_blocking=True, copy=True))
        central_flow = isinstance(state, CentralFlowState)
        if weights is None and central_flow:  # to avoid CentralFlow re-compilations
            weights = torch.ones(len(self.loader.dataset), dtype=next(iter(state.params.values())).dtype)
        if weights is not None:
            weights = weights.to(self.device, non_blocking=True)
        forward_fn = self.objective.forward
        if self.compile and not central_flow:
            forward_fn = torch.compile(forward_fn)

        for t in tqdm(range(start, start + n_steps), disable=not pbar, desc="train"):
            X, Y, idx = self.loader.get_batch(t)
            forward_step = lambda params, w: forward_fn(params, X, Y, w)

            with stepper.attach(state) as state:  # compute forward-mode derivatives
                for p in state.params.values():
                    p.requires_grad_()
                next_state, update, loss, out = state.step(
                    t, forward_step, None if weights is None else weights[idx]
                )
                next_state = stepper.detach(next_state)

            train_metrics = {
                "loss": stepper.value(loss),
                **{k: v.mean() for k, v in metrics(stepper.value(out), Y).items()},
                **next_state.stats,
            }
            yield t, state.apply(lambda s: s.detach()), {k: stepper.value(u) for k, u in update.items()}, train_metrics
            state = next_state

        yield start + n_steps, state, None, {}
        return state.apply(lambda t: t.detach().cpu())

    def replay(
        self, init_state: OptimState, *, n_steps: int, start: int = 0, passes: int = 2, pbar: bool = True
    ) -> Iterator[OptimState]:
        """Reconstruct the states [start, start + n_steps] in reverse order
        Cost: `passes` trainings. Memory: `passes * n_steps^(1/passes)` states, on the device.
        """
        if n_steps == 0:
            yield init_state
            return
        chunk_size = math.ceil(n_steps ** ((passes - 1) / passes))
        checkpoints = [
            state
            for t, state, *_ in self.train.trace(init_state, n_steps=n_steps, start=start, pbar=pbar)
            if (t - start) % chunk_size == 0 or t == start + n_steps
        ]
        yield checkpoints.pop()  # final state
        for i, ckpt in reversed(list(enumerate(checkpoints))):
            r_start = start + i * chunk_size
            r_steps = min(chunk_size, start + n_steps - r_start)
            yield from self.replay(ckpt, n_steps=r_steps - 1, start=r_start, passes=passes - 1, pbar=False)

    def backprop(
        self, init_state: OptimState, d_state: OptimState, *, n_steps: int, start: int = 0, passes: int = 2,
        log: Logger | None = None, eval_sets: Sequence[tuple[Tensor, Tensor]] = (),
    ) -> tuple[OptimState, Tensor]:
        """MAGIC: backpropagate `d_state` = df/ds_{start + n_steps} [#fns, ...] (see `OptimState.cotangent`)
        Returns: (df/ds_start, df/dw [#fns, N])
        """
        d_state = d_state.apply(lambda t: t.to(self.device))
        eval_sets = to_device([list(eval_set) for eval_set in eval_sets], self.device)
        replayed_states = self.replay(init_state, n_steps=n_steps, start=start, passes=passes)
        known_next = next(replayed_states).apply(lambda t: t.to(self.device))
        n_fns = len(next(iter(d_state)))
        d_weights = torch.zeros(n_fns, len(self.loader.dataset), device=self.device)  # df/dw

        pbar = tqdm(total=n_steps, desc="magic")
        for t, state in zip(reversed(range(start, start + n_steps)), replayed_states):
            pbar.update()
            X, Y, indices = self.loader.get_batch(t)
            state = state.apply(lambda t: t.detach().to(self.device, non_blocking=True).requires_grad_())

            weights = torch.ones(len(indices), device=self.device, dtype=X.dtype).requires_grad_()
            step_fn = lambda params, w: self.objective.forward(params, X, Y, w)
            next_state = state.step(t, step_fn, weights, known=known_next)[0]

            d_before = [tensor.new_empty(n_fns, *tensor.shape) for tensor in state]  # df/d(state before the step)
            d_batch_weights = weights.new_empty(n_fns, len(indices))
            for i in range(n_fns):
                *d_tensors, d_batch_weights[i] = backward(
                    next_state, d_state.apply(lambda d: d[i]), [*state, weights]
                )
                for rows, d_tensor in zip(d_before, d_tensors):
                    rows[i] = d_tensor

            d_state = d_state.unflatten(d_before)
            known_next = state
            d_weights.index_add_(-1, indices, d_batch_weights)

            if log is not None:
                params = {k: p.detach() for k, p in state.params.items()}
                groups = d_state.groups if len(d_state.groups) > 1 else ()
                for i, (X_i, Y_i) in enumerate(eval_sets):
                    log.log(t, **{
                        f"f/{i}": self.objective.forward(params, X_i, Y_i)[0],
                        f"d_state/{i}": l2_norm(d[i] for d in d_state),
                        **{f"d_state/{i} {group}": l2_norm(d[i] for d in getattr(d_state, group).values()) for group in groups},
                        f"d_weights/{i}": d_batch_weights[i].double().norm(),
                    })
        pbar.close()

        return d_state, d_weights


def to_device(tensors, device):
    """The nested dicts / lists `tensors` with every tensor on `device`"""
    if isinstance(tensors, Tensor):
        return tensors.to(device)
    if isinstance(tensors, dict):
        return {k: to_device(v, device) for k, v in tensors.items()}
    if isinstance(tensors, list):
        return [to_device(v, device) for v in tensors]
    return tensors


@functools.cache
def nvml_handle(index: int) -> tuple[ctypes.CDLL, ctypes.c_void_p]:
    """NVML (the driver's library, no `pynvml`) and its handle of GPU `index`"""
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    nvml.nvmlInit_v2()
    handle = ctypes.c_void_p()
    nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))
    return nvml, handle


def gpu_utilization(index: int) -> int:
    """Percent of NVML's last sample period (under 1 s) in which GPU `index` was computing"""
    nvml, handle = nvml_handle(index)
    rates = (ctypes.c_uint * 2)()  # gpu, memory
    nvml.nvmlDeviceGetUtilizationRates(handle, rates)
    return rates[0]


@dataclass
class TrainLog:
    """`Magic.train` logging the scalars it yields (loss, metrics, stats) and:
    - "lr" if scheduled, "param_norm", "grad_norm" and "grad_displacement" = |u_t - u_{t-1}| / |u_{t-1}| of the step's update u_t
      (its direction: the gradient for SGD), "gpu_gb", "gpu_util"
    - `tangent`: "tangent_norm" of ds_t/ds_start v for a random v (forward-mode AD)
    - every `eval_every` steps: "test_<name>" on `n_test` random test examples (None: all; always at the last step),
      "test_<name>/ema" with the EMA of the params of decay `ema_decay` (0: none)
    - every `eig_every` steps, of the Hessian H of the batch loss: "eig/i" the top (i > 0) and most negative (i < 0) eigenvalues,
      "eig/threshold" = stability threshold / step size, and with `curvature`, "<v>_hess/Hv" = |H v| / |v| and
      "<v>_hess/vHv" = v^T H v / v^T v along v = the update ("grad"), the tangent and params - EMA
    `carry`: what the logs keep between steps (EMA, previous update, LOBPCG's eigenvectors, tangent); a training continued
    at step t starts from the `carry` of the step t that `train.trace` yielded
    """

    magic: Magic
    logger: Logger
    test_loader: Loader
    n_top_eigs: int = 0
    n_neg_eigs: int = 0
    eig_every: int = 10
    curvature: bool = False
    tangent: bool = False
    eval_every: int = 100
    n_test: int | None = None
    ema_decay: float = 0.9
    carry: dict[str, Any] = field(default_factory=dict)

    @traceable
    def train(self, init_state: OptimState, *, n_steps: int, start: int = 0) -> Generator[tuple[int, OptimState], None, OptimState]:
        """Train on steps [start, start + n_steps) and return the trained state
        Yields (t, state_t) before the logs of step t"""
        stepper = Stepper()
        if self.tangent:
            if "tangent" not in self.carry:
                g = torch.Generator().manual_seed(0)
                tangent = [torch.randn(s.shape, generator=g, dtype=torch.float32).to(self.magic.device, s.dtype) for s in init_state]
                self.carry["tangent"] = [v / l2_norm(tangent).to(v.dtype) for v in tangent]
            stepper = ForwardMode(init_state.unflatten(self.carry["tangent"]))
        for t, state, update, scalars in self.magic.train.trace(init_state, n_steps=n_steps, start=start, stepper=stepper):
            yield t, state
            self.log(t, state, update)
            self.logger.log(t, **scalars)
            if isinstance(stepper, ForwardMode):
                self.carry["tangent"] = list(stepper.tangent)
        return state.apply(lambda s: s.cpu())

    def log(self, t: int, state: OptimState, update: dict[str, Tensor] | None):
        """The logs of step `t`: of its state and update (None: the final state)"""
        log, carry, params = self.logger.log, self.carry, state.params
        if state.lr.kind != "constant" or state.lr.warmup:
            log(t, lr=torch.tensor(state.lr(t)))
        if "tangent" in carry:
            log(t, tangent_norm=l2_norm(carry["tangent"]))
        if update is not None:
            log(t, param_norm=l2_norm(params.values()), grad_norm=l2_norm(update.values()))
            if "prev_grads" in carry:
                grad_diff = [u - carry["prev_grads"][k] for k, u in update.items()]
                log(t, grad_displacement=l2_norm(grad_diff) / l2_norm(carry["prev_grads"].values()))
            carry["prev_grads"] = update
            if t % self.eig_every == 0 and (self.n_top_eigs or self.n_neg_eigs or self.curvature):
                self.log_hessian(t, state, update)
        if self.ema_decay:
            carry["ema"] = {k: p + self.ema_decay * (carry["ema"][k] - p) for k, p in params.items()} if "ema" in carry else params
        if self.eval_every and (t % self.eval_every == 0 or update is None):
            test_ds = self.test_loader.dataset
            indices = torch.arange(len(test_ds)) if self.n_test is None or update is None else test_ds.subset(self.n_test, index=t)
            for suffix, test_params in {"": params, "/ema": carry.get("ema")}.items():
                if test_params is not None:
                    loss, test_metrics = self.magic.objective.eval_loss(test_params, self.test_loader.iter_batches(indices))
                    log(t, **{f"test_{k}{suffix}": m for k, m in {"loss": loss, **test_metrics}.items()})
        if update is not None and next(iter(params.values())).is_cuda:
            log(t, gpu_gb=torch.tensor(torch.cuda.max_memory_allocated() / 2**30))
            torch.cuda.reset_peak_memory_stats()
            log(t, gpu_util=torch.tensor(float(gpu_utilization(next(iter(params.values())).get_device()))))

    def log_hessian(self, t: int, state: OptimState, update: dict[str, Tensor]):
        """The eigenvalues, curvatures and stability threshold of the batch Hessian at step `t`"""
        log, carry, params = self.logger.log, self.carry, state.params
        X, Y, _ = self.magic.loader.get_batch(t)
        if self.magic.compile and not isinstance(state, CentralFlowState):
            hvp_fn = hvp_from_forward(functools.partial(self.magic.objective.forward, X=X, Y=Y), params, compile=True)
        else:
            hvp_fn = self.magic.objective.hvp_fn(params, X, Y)
        eigvecs = carry.setdefault("eigvecs", {})  # sign -> {name: [k, *shape]}, LOBPCG's warm start
        for sign, k in ((1, self.n_top_eigs), (-1, self.n_neg_eigs)):
            if k == 0:
                continue
            n_saved = len(next(iter(eigvecs[sign].values()))) if sign in eigvecs else 0
            if n_saved != k:  # (a continued run logging more or fewer eigenvalues: keep the saved ones as warm start)
                g = torch.Generator().manual_seed(t)
                new = {name: torch.randn(max(k - n_saved, 0), *p.shape, generator=g, dtype=torch.float32).to(p.device, p.dtype) for name, p in params.items()}
                eigvecs[sign] = {name: torch.cat([eigvecs[sign][name][:k], v]) if n_saved else v for name, v in new.items()}
            eigvals, eigvecs[sign], n_iters = hessian_eigs(chunked_hvp(hvp_fn, chunk_size=3), eigvecs[sign], sign)
            log(t, **{f"eig/{sign * (i + 1)}": eigval for i, eigval in enumerate(eigvals)}, **{f"lobpcg_iters/{sign}": torch.tensor(n_iters)})
        if self.curvature:
            directions = {"grad": update}
            if "tangent" in carry:
                directions["tangent"] = dict(zip(params, carry["tangent"]))
            if "ema" in carry:
                directions["ema"] = {k: p - carry["ema"][k] for k, p in params.items()}
            for name, v in directions.items():
                Hv = hvp_fn(v)
                vv, vHv, HvHv = (sum((a[k] * b[k]).sum() for k in v) for a, b in ((v, v), (v, Hv), (Hv, Hv)))
                log(t, **{f"{name}_hess/Hv": (HvHv / vv).sqrt(), f"{name}_hess/vHv": vHv / vv})
        step_size = next(iter(state.precond(t).values()))
        if not isinstance(step_size, Tensor) or step_size.ndim == 0:
            log(t, **{"eig/threshold": torch.as_tensor(state.stability_threshold / step_size, dtype=torch.get_default_dtype())})
