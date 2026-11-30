"""Taylor expansion of the training in one scalar eps (training weights 1 + eps * direction), to any order: the state and the
example weights are truncated power series in eps (`PolyTensor`s, github.com/samuel-gunn/poly-tensors), stepped like tensors."""

from contextlib import contextmanager
from typing import Iterable, Iterator

import torch
from polytensors import PolyTensor
from torch import Tensor

from src.magic import Stepper
from src.objective import Objective
from src.optimizers import OptimState


def series(state: OptimState, coeffs: list[OptimState]) -> OptimState:
    """The state whose tensors are the power series `state` + sum_k eps^k `coeffs[k - 1]`"""
    orders = [list(order) for order in coeffs]
    return state.unflatten([PolyTensor((s, *(order[i].to(s.device) for order in orders))) for i, s in enumerate(state)])


class TaylorMode(Stepper):
    """Attach the Taylor coefficients of the state (orders 1, ..., K) before a step and detach on exit"""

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

    @contextmanager
    def attach(self, state: OptimState) -> Iterator[OptimState]:
        with PolyTensor.retain_wrappers(), PolyTensor.plain_range():
            yield series(state, self.coeffs)

    def detach(self, next_state: OptimState) -> OptimState:
        self.coeffs = [next_state.unflatten([s.coeffs[k].detach() for s in next_state]) for k in range(1, len(self.coeffs) + 1)]
        return next_state.unflatten([s.value.detach() for s in next_state])


@torch.no_grad()
def taylor_losses(objective: Objective, state: OptimState, coeffs: list[OptimState], batches: Iterable[tuple[Tensor, Tensor]]) -> Tensor:
    """The Taylor coefficients [K + 1, #examples] of the loss of each example of `batches` (X, Y)"""
    with PolyTensor.plain_range():
        params = series(state, coeffs).params
        return torch.cat([torch.stack(objective.example_losses(params, X, Y)[0].coeffs) for X, Y in batches], 1)
