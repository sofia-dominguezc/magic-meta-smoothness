"""
How fast do the vectors of the Staggered Flow turn? Train DIR's config (optimizer staggeredflow) from its start state and
compare each vector at step s with itself at the earlier steps t = 0, --every, 2 --every, ...: |cosine|, one line per t.
  python -m experiments.lag DIR [--every 60] [--device cpu] [--compile] [--replot] [--no-show]

Outputs in DIR/lag/ (lag.pt and one png per quantity; steps are the config's, the vectors are compared at every substep):
- gradient.png: the gradient at the params; update.png: the step's direction (params - next params) / step size
- exact_gradient.png: the gradient with the exact step along the eigvecs (`exact_along`);
  oscillation_term.png: sum_i variance_i / 2 d(u_i^T H u_i)/d(params) (no line from a step before the edge)
- eigvec.png, sharpness_grad.png: each tracked eigvec u_i and d(u_i^T H u_i)/d(params), one panel per i
- crossing.png: the steps each line takes to go below 0.9 and 0.8, against its t, one panel per quantity (triangles: it never
  does, drawn at the steps left)
- sharpness_grads.png (no lag): the cosines of the sharpness gradients i < j, and their norms
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar, Self, Sequence

import click
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from main import Experiment
from src.logging import fig_title
from src.optimizers import StaggeredFlowState, exact_along

THRESHOLDS = {0.9: "-", 0.8: "--"}  # of `crossing.png`, with their line styles
LAGGED = ("gradient", "exact_gradient", "oscillation_term", "update", "eigvec", "sharpness_grad")


def flat(tensors: dict[str, Tensor], batch_dims: int = 0) -> Tensor:
    """{name: [*batch, *shape]} -> [*batch, #params]"""
    return torch.cat([t.detach().flatten(batch_dims) for t in tensors.values()], -1)


def padded(rows: Sequence[Tensor]) -> Tensor:
    """Tensors of growing sizes [k_t, ...] (square in the other dims) -> [T, K, ...], nan where missing"""
    size = len(rows[-1])
    out = torch.full((len(rows), *[size] * rows[-1].ndim), torch.nan)
    for row, values in zip(out, rows):
        row[tuple(slice(n) for n in values.shape)] = values
    return out


class Lags:
    """|cosine| of each step's vectors with the ones stored every `every` substeps"""

    def __init__(self, every: int):
        self.every = every
        self.stored: dict[int, dict[str, Tensor]] = {}  # start substep -> {quantity: [k, #params] unit rows}
        self.cosines: dict[str, dict[int, list[Tensor]]] = {name: {} for name in LAGGED}  # quantity -> start -> [k] per substep
        self.norms: dict[str, list[Tensor]] = {name: [] for name in LAGGED}
        self.gram: list[Tensor] = []  # [k, k] dot products of the sharpness gradients

    def add(self, substep: int, vectors: dict[str, Tensor]):
        """`vectors`: {quantity: [k, #params]} of this substep"""
        norms = {name: rows.norm(dim=1) for name, rows in vectors.items()}
        units = {name: rows / norms[name][:, None] for name, rows in vectors.items()}
        if substep % self.every == 0:
            self.stored[substep] = units
        for name in LAGGED:
            self.norms[name].append(norms[name].cpu())
            for start, stored in self.stored.items():
                past = stored[name]
                self.cosines[name].setdefault(start, []).append((past * units[name][: len(past)]).sum(1).abs().cpu())
        self.gram.append((vectors["sharpness_grad"] @ vectors["sharpness_grad"].T).cpu())

    def results(self) -> dict:
        """cosines: {quantity: {start substep: [#substeps from start, k at start]}}; norms: {quantity: [T, K]}; gram: [T, K, K]"""
        return {
            "cosines": {name: {start: torch.stack(rows) for start, rows in starts.items()} for name, starts in self.cosines.items()},
            "norms": {name: padded(rows) for name, rows in self.norms.items()},
            "gram": padded(self.gram),
        }


@dataclass(kw_only=True)
class RecordedFlowState(StaggeredFlowState):
    """`StaggeredFlowState` that adds each step's vectors to `lags`"""

    lags: ClassVar[Lags]

    def _points_update(self, t: int, point_grads: Sequence[dict[str, Tensor]]) -> Self:
        stepped = super()._points_update(t, point_grads)
        grads, plus_grads, minus_grads = flat(point_grads[0]), point_grads[1::2], point_grads[2::2]
        step_size, k = self.lr(t) / self.SUBSTEPS, len(plus_grads)
        curvatures, variances = (torch.stack([stepped.stats[f"{name}/{i + 1}"] for i in range(k)]) for name in ("sharpness", "oscillation"))
        variances = variances**2
        sharpness_grads = torch.stack([(flat(plus) + flat(minus) - 2 * grads) / offset**2 for plus, minus, offset in zip(plus_grads, minus_grads, self._offsets())])
        reg_grads = {name: g + self.wd * self.params[name] for name, g in point_grads[0].items()}
        eigvecs = [{name: u[i] for name, u in self.eigvecs.items()} for i in range(k)]
        self.lags.add(t, {
            "gradient": grads[None],
            "exact_gradient": flat(exact_along(reg_grads, eigvecs, torch.diag(step_size * (curvatures + self.wd))))[None],
            "oscillation_term": (variances / 2 @ sharpness_grads)[None],
            "update": (flat(self.params) - flat(stepped.params))[None] / step_size,
            "eigvec": flat(self.eigvecs, 1),
            "sharpness_grad": sharpness_grads,
        })
        return stepped


def lag(exp_dir: Path, device: str = "cpu", compile: bool = False, every: int = 60) -> dict:
    exp = Experiment(exp_dir, device, compile)
    if exp.cfg.optimizer != "staggeredflow":
        raise click.UsageError(f"{exp_dir}: optimizer {exp.cfg.optimizer}, not staggeredflow")
    start, n_steps = exp.steps
    RecordedFlowState.lags = Lags(every * exp.substeps)
    state = RecordedFlowState(**{f.name: getattr(exp.start_state, f.name) for f in fields(exp.start_state)})
    for _ in exp.magic.train.trace(state, n_steps=n_steps, start=start):
        pass
    results = RecordedFlowState.lags.results() | {"substeps": exp.substeps, "name": exp.name}
    (exp_dir / "lag").mkdir(exist_ok=True)
    torch.save(results, exp_dir / "lag" / "lag.pt")
    plot(results, exp_dir / "lag")
    return results


def plot(results: dict, out_dir: Path):
    substeps = results["substeps"]
    steps = lambda first, n: (first + torch.arange(n)) / substeps
    for name, starts in results["cosines"].items():
        n_panels = max(rows.shape[1] for rows in starts.values())
        ncols = min(n_panels, 3)
        nrows = -(-n_panels // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False, layout="constrained")
        colors = plt.cm.viridis(torch.linspace(0, 0.95, len(starts)).numpy())
        for i, ax in enumerate(axes.flat):
            ax.set_visible(i < n_panels)
            for color, (start, rows) in zip(colors, starts.items()):
                if rows.shape[1] > i:
                    ax.plot(steps(start, len(rows)), rows[:, i], color=color, lw=1, label=f"t = {start // substeps}")
            ax.set(ylim=(0, 1), xlabel="step s", ylabel="|cosine|", title=name if n_panels == 1 else f"{name} {i + 1}")
        axes[0, 0].legend(fontsize=6, ncols=2)
        fig_title(fig, f"|cos({name} at s, {name} at t)|; {results['name']}")
        fig.savefig(out_dir / f"{name}.png", dpi=150)

    fig, axes = plt.subplots(2, 3, figsize=(18, 8), layout="constrained")
    for ax, (name, starts) in zip(axes.flat, results["cosines"].items()):
        for i in range(max(rows.shape[1] for rows in starts.values())):
            tracked = {start: rows[:, i] for start, rows in starts.items() if rows.shape[1] > i and not rows[0, i].isnan()}
            for threshold, style in THRESHOLDS.items():
                below = {start: (line < threshold).nonzero() for start, line in tracked.items()}
                crossed = {start / substeps: indices[0].item() / substeps for start, indices in below.items() if len(indices)}
                never = {start / substeps: len(tracked[start]) / substeps for start, indices in below.items() if not len(indices)}
                ax.plot(list(crossed), list(crossed.values()), style, marker=".", color=f"C{i}", lw=1, label=f"{i + 1}: < {threshold}")
                ax.plot(list(never), list(never.values()), "^", color=f"C{i}", fillstyle="none" if threshold == 0.8 else "full", ms=4)
        ax.set(xlabel="step t", ylabel="steps until |cosine| < threshold", title=name, yscale="log")
        ax.legend(fontsize=6, ncols=2)
    fig_title(fig, results["name"])
    fig.savefig(out_dir / "crossing.png", dpi=150)

    gram, norms = results["gram"], results["norms"]["sharpness_grad"]
    n_eigs = gram.shape[1]
    fig, (cosines_ax, norms_ax) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for i in range(n_eigs):
        norms_ax.plot(steps(0, len(norms)), norms[:, i], lw=1, label=f"{i + 1}")
        for j in range(i + 1, n_eigs):
            cosines_ax.plot(steps(0, len(gram)), gram[:, i, j] / (norms[:, i] * norms[:, j]), lw=1, label=f"{i + 1}, {j + 1}")
    cosines_ax.set(xlabel="step", title="cosines of the sharpness gradients i, j", ylim=(-1, 1))
    norms_ax.set(xlabel="step", title="norms of the sharpness gradients", yscale="log")
    for ax in (cosines_ax, norms_ax):
        ax.legend(fontsize=6, ncols=3)
    fig_title(fig, results["name"])
    fig.savefig(out_dir / "sharpness_grads.png", dpi=150)


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--every", type=int, default=60, show_default=True, help="steps between the stored vectors")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--compile/--no-compile", default=False, help="torch.compile the flow's forward")
@click.option("--replot", is_flag=True, help="only redraw the plots of DIR/lag/lag.pt")
@click.option("--show/--no-show", default=True, help="show the plots")
def main(exp_dir, every, device, compile, replot, show):
    if replot:
        plot(torch.load(exp_dir / "lag" / "lag.pt"), exp_dir / "lag")
    else:
        lag(exp_dir, device, compile, every)
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
