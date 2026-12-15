"""

How far apart are the models trained from different initializations? Train DIR's config on all the data from --n-seeds init
seeds (0, ..., n-1; nothing else changes: same data, same batches) and compare their outputs pair by pair:
  python -m experiments.seeds DIR [--n-seeds 5] [--n-test 1] [--n-subsets 100] [--ema-decay 0.9] [--device cpu] [--no-show]

Every output is f = the mean loss on one eval subset (--n-subsets sets of --n-test test examples, the ones of `main.py magic`)
of the EMA of the params (decay --ema-decay, from step `start` on) at the last step.
Outputs, in DIR/seeds:

- seed_<s>/ema.pt: the EMA params of seed s (an existing one is not trained again); seed_<s>/full_model/start.pt: its state
  at step `start`
- seeds.png: one panel per pair of seeds (row b, column a), one point per eval subset: f under seed a (x) and under seed b (y),
  log axes, with the agreement metrics of log10 f and the relative distance of the params |a - b| / mean(|a|, |b|); in the
  corner, f of every seed on each eval subset (sorted by their median), with the spread across the seeds
- results.json: the outputs [seed][eval subset], the metrics and param distance of each pair, the spread per eval subset
"""

import json
from dataclasses import replace
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import NullFormatter
from torch import Tensor

from experiments.evaluate import SERIES_COLORS, SERIES_MARKERS, agreement_metrics
from main import Experiment
from src.logging import fig_title, l2_norm
from src.magic import to_device

INFO_BOX = dict(boxstyle="round", facecolor="white", edgecolor="#d6d5cf", alpha=0.9)


def train_ema(exp: Experiment, decay: float) -> dict[str, Tensor]:
    """The EMA of the params at the last step of the training, averaged from step `start` on"""
    start, n_steps = exp.steps
    ema = None
    for _, state, *_ in exp.magic.train.trace(exp.start_state, n_steps=n_steps, start=start):
        ema = state.params if ema is None else {k: p + decay * (ema[k] - p) for k, p in state.params.items()}
    return {k: p.cpu() for k, p in ema.items()}


def pair_figure(n_seeds: int):
    """A figure with one panel per pair of seeds a < b (row b - 1, column a) and one in the free top right corner"""
    nrows, ncols = n_seeds - 1, max(n_seeds - 1, 2)
    fig = plt.figure(figsize=(4.4 * ncols, 4.4 * nrows), layout="constrained")
    cells = fig.add_gridspec(nrows, ncols)
    pairs = {(a, b): fig.add_subplot(cells[b - 1, a]) for b in range(1, n_seeds) for a in range(b)}
    corner = max(1, nrows // 2)
    return fig, pairs, fig.add_subplot(cells[:corner, ncols - corner:])


def style(ax, xlabel: str, ylabel: str, title: str):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8, colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_pair(ax, losses_a: np.ndarray, losses_b: np.ndarray, limits: tuple[float, float], param_distance: float,
              seed_a: int, seed_b: int) -> dict[str, float]:
    """Scatter of f under seed b against seed a (one point per eval subset, log axes). Returns the agreement metrics of log10 f"""
    pair_metrics = agreement_metrics(np.log10(losses_a), np.log10(losses_b))
    ax.plot(limits, limits, color="#52514e", lw=1, ls="--", zorder=1)
    ax.scatter(losses_a, losses_b, s=22, color=SERIES_COLORS[0], edgecolors="white", linewidths=0.5, alpha=0.85, zorder=2)
    info = "\n".join(f"{k}: {v:.3f}" for k, v in pair_metrics.items()) + f"\nparam distance: {param_distance:.3f}"
    ax.text(0.03, 0.97, info, transform=ax.transAxes, fontsize=8, va="top", color="#0b0b0b", bbox=INFO_BOX)
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits, aspect="equal")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    style(ax, f"loss, seed {seed_a}", f"loss, seed {seed_b}", f"seed {seed_b} vs. seed {seed_a}")
    return pair_metrics


def plot_spread(ax, losses: np.ndarray) -> np.ndarray:
    """losses [n_seeds, n_fns]: f of every seed on each eval subset, sorted by their median. Returns the std of log10 f across the seeds [n_fns]"""
    order = np.argsort(np.median(losses, 0))
    spread = np.log10(losses).std(0)
    ranks = np.arange(losses.shape[1])
    ax.vlines(ranks, losses.min(0)[order], losses.max(0)[order], color="#d6d5cf", lw=1, zorder=1)
    for seed, seed_losses in enumerate(losses):
        ax.scatter(ranks, seed_losses[order], s=16, color=SERIES_COLORS[seed % len(SERIES_COLORS)],
                   marker=SERIES_MARKERS[seed % len(SERIES_MARKERS)], edgecolors="white", linewidths=0.3, label=f"seed {seed}", zorder=2)
    info = f"std of log10 loss across the seeds:\nmedian {np.median(spread):.3f}, max {spread.max():.3f}\nmedian max / min: {np.median(losses.max(0) / losses.min(0)):.2f}"
    ax.text(0.03, 0.97, info, transform=ax.transAxes, fontsize=9, va="top", color="#0b0b0b", bbox=INFO_BOX)
    ax.set_yscale("log")
    ax.legend(fontsize=8, frameon=False, loc="lower right", ncols=2)
    style(ax, "eval subset (sorted by its median loss)", "loss", "loss of every seed on each eval subset")
    return spread


def compare_seeds(
    exp_dir: Path, n_seeds: int = 5, n_test: int = 1, n_subsets: int = 100, ema_decay: float = 0.9,
    device: str = "cpu", compile: bool = False, show: bool = True,
) -> dict:
    base = Experiment(exp_dir, device, compile)
    out_dir = exp_dir / "seeds"
    losses, emas = [], []  # per seed: f [n_fns], the EMA params
    for seed in range(n_seeds):
        exp = Experiment(out_dir / f"seed_{seed}", device, compile, cfg=replace(base.cfg, init_seed=seed))
        path = exp.dir / "ema.pt"
        if not path.exists():
            click.echo(f"training seed {seed}")
            ema = train_ema(exp, ema_decay)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ema, path)
        emas.append(torch.load(path, weights_only=True))
        params = to_device(emas[-1], exp.device)
        eval_sets = [exp.test_ds.subset(n_test, index=i) for i in range(n_subsets)]
        with torch.no_grad():
            losses.append(torch.stack([exp.objective.eval_loss(params, exp.test_loader.iter_batches(idx))[0] for idx in eval_sets]).cpu())

    f = torch.stack(losses).numpy()  # [seed, eval subset]
    norms = [l2_norm(ema.values()).item() for ema in emas]
    limits = (f.min() / 1.5, f.max() * 1.5)
    fig, pair_axes, corner = pair_figure(n_seeds)
    pairs = {}
    for (a, b), ax in pair_axes.items():
        distance = l2_norm([emas[a][k] - emas[b][k] for k in emas[a]]).item() / ((norms[a] + norms[b]) / 2)
        pairs[f"{a}-{b}"] = {**plot_pair(ax, f[a], f[b], limits, distance, a, b), "param_distance": distance}
    spread = plot_spread(corner, f)
    fig_title(fig, f"Seed vs. seed: loss on {n_subsets} eval subsets of {n_test} test examples, EMA {ema_decay:g} of the params\n{base.name}", fontsize=12)
    fig.savefig(out_dir / "seeds.png", dpi=150)

    results = {"n_test": n_test, "ema_decay": ema_decay, "outputs": f.tolist(), "pairs": pairs, "log10_std": spread.tolist()}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    for name in ("ccc", "spearman", "param_distance"):
        values = [pair[name] for pair in pairs.values()]
        click.echo(f"  {name} over the pairs: mean {np.mean(values):.3f}, min {min(values):.3f}, max {max(values):.3f}")
    click.echo(f"  std of log10 loss across the seeds: median {np.median(spread):.3f}, max {spread.max():.3f}")
    click.echo(f"saved {out_dir / 'seeds.png'}")
    if show:
        plt.show()
    plt.close("all")
    return results


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--n-seeds", type=click.IntRange(min=2), default=5, show_default=True, help="init seeds (0, ..., n-1)")
@click.option("--n-test", type=int, default=1, show_default=True, help="test examples in each eval subset: f is their mean loss")
@click.option("--n-subsets", type=int, default=100, show_default=True, help="eval subsets (indices 0, ..., n-1): the points of the plots")
@click.option("--ema-decay", type=float, default=0.9, show_default=True, help="decay of the EMA of the params the outputs are computed with")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--compile/--no-compile", default=False, help="torch.compile the model forward of the training passes")
@click.option("--show/--no-show", default=True, help="show the plots")
def main(**kwargs):
    compare_seeds(**kwargs)


if __name__ == "__main__":
    main()
