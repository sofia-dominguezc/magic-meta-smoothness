"""

Compare the Taylor expansion of one perturbed training (src/taylor.py, poly-tensors) with its actual retraining:
  python -m experiments.taylor DIR [--order 3] [--kind randn] [--alpha 0.05] [--index 0] [--step T] [--checkpoint-every N] [--no-show]

The perturbed model trains with the weights 1 + eps * (w - 1), w = the perturbation (kind, alpha, index) of `main.py retrain`:
eps = 0 is the full model, eps = 1 the retrained one. One training carries the Taylor coefficients in eps of the state up to
--order; a second, plain one retrains at eps = 1. Both save their state at every --checkpoint-every steps, at --step and at
the last step, and a later call at a saved step (of an order up to the saved one) only loads them.

Every data point is (predicted, real) change of f = the mean loss on one eval set (--n-subsets sets of --n-test test examples)
at step --step (default: the last), where predicted = the Taylor expansion of f at eps = 1 truncated at order k (one color per
k = 1, ..., --order) and real = f(retrained model) - f(full model).
Outputs, in DIR/taylor/<kind>_<alpha>_<index>:

- order_<K>/<t>.pt, <t>_coeffs.pt: the full model's state at step t and its Taylor coefficients (K lists of tensors)
- retrained/<t>.pt: the retrained model's state at step t
- step_<t>_<n-test>_examples.png: the scatter plot; .json: its points and the agreement metrics of each order
"""

import json
from dataclasses import asdict
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from experiments.evaluate import agreement_metrics
from main import Experiment, retrained_dirname, single_seed
from src.logging import fig_title
from src.magic import Stepper, to_device
from src.optimizers import EdgeFlowState, OptimState
from src.second_order import SecondOrderState
from src.taylor import TaylorMode, taylor_losses


def train_saving(exp: Experiment, out_dir: Path, weights: Tensor, stepper: Stepper, steps: list[int]):
    """Train from step `start`, saving the state at each of `steps` to out_dir/<t>.pt (a `TaylorMode`: and its coefficients)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    state, t = exp.start_state, exp.steps[0]
    for stop in steps:
        state = exp.magic.train(state, n_steps=stop - t, start=t, weights=weights, stepper=stepper)
        t = stop
        torch.save(asdict(state), out_dir / f"{t}.pt")
        if isinstance(stepper, TaylorMode):
            torch.save([[c.cpu() for c in order] for order in stepper.coeffs], out_dir / f"{t}_coeffs.pt")


def saved_order(run_dir: Path, order: int, step: int) -> int | None:
    """The lowest order >= `order` with a Taylor expansion saved at `step`"""
    orders = [int(d.name.removeprefix("order_")) for d in run_dir.glob("order_*") if (d / f"{step}_coeffs.pt").exists()]
    return min((k for k in orders if k >= order), default=None)


def plot_orders(preds: np.ndarray, real: np.ndarray, out_path: Path, title: str = "") -> list[dict[str, float]]:
    """preds [K, n_fns] (order k = 1, ..., K, one color each) against real [n_fns]. Returns the metrics of each order"""
    metrics = [agreement_metrics(pred, real) for pred in preds]
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    lo, hi = min(preds.min(), real.min(), 0), max(preds.max(), real.max(), 0)
    pad = 0.05 * (hi - lo + 1e-12)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], color="#52514e", lw=1.2, ls="--", zorder=1)
    ax.axhline(0, color="#a3a29b", lw=0.8, zorder=0)
    ax.axvline(0, color="#a3a29b", lw=0.8, zorder=0)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(preds)))
    for k, (pred, m) in enumerate(zip(preds, metrics), 1):
        ax.scatter(pred, real, s=36, color=colors[k - 1], edgecolors="white", linewidths=0.5, alpha=0.85, zorder=2,
                   label=f"order {k}: ccc = {m['ccc']:.3f}, spearman = {m['spearman']:.3f}")
    ax.legend(loc="upper left", fontsize=12, framealpha=0.9, edgecolor="#d6d5cf")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    ax.set_xlabel("predicted change of the loss (Taylor expansion)", fontsize=13)
    ax.set_ylabel("real change (retrained - full model)", fontsize=13)
    ax.tick_params(labelsize=11, colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig_title(fig, title, fontsize=13)
    fig.savefig(out_path, dpi=150)
    return metrics


def taylor(
    exp_dir: Path, order: int = 3, kind: str = "randn", alpha: float = 0.05, index: int = 0, step: int | None = None,
    checkpoint_every: int = 0, n_test: int = 1, n_subsets: int = 100, device: str = "cpu", show: bool = True,
) -> dict:
    single_seed(exp_dir)
    exp = Experiment(exp_dir, device)
    start, n_steps = exp.steps
    last = start + n_steps
    step = last if step is None else step
    if isinstance(exp.init_state, (SecondOrderState, EdgeFlowState)):
        raise click.UsageError(f"no Taylor expansion of {exp.cfg.optimizer}")
    if not start < step <= last:
        raise click.UsageError(f"--step {step} is not in ({start}, {last}]")
    run_dir = exp_dir / "taylor" / retrained_dirname(kind, alpha, index)
    weights = exp.train_ds.weights(kind, alpha, index)
    steps = sorted({*range(start + checkpoint_every, last, checkpoint_every or last), step, last})

    if saved_order(run_dir, order, step) is None:
        click.echo(f"training with the Taylor expansion of order {order}")
        stepper = TaylorMode.zeros(exp.start_state, order)
        train_saving(exp, run_dir / f"order_{order}", TaylorMode.weights(weights - 1, order), stepper, steps)
    if not (run_dir / "retrained" / f"{step}.pt").exists():
        click.echo("retraining")
        train_saving(exp, run_dir / "retrained", weights, Stepper(), steps)

    series_dir = run_dir / f"order_{saved_order(run_dir, order, step)}"
    state: OptimState = to_device(exp.load_state(series_dir / f"{step}.pt"), exp.device)
    saved_coeffs = torch.load(series_dir / f"{step}_coeffs.pt", weights_only=True)[:order]
    retrained = to_device(exp.load_state(run_dir / "retrained" / f"{step}.pt").params, exp.device)

    eval_examples = torch.cat([exp.test_ds.subset(n_test, index=i) for i in range(n_subsets)])
    loss_coeffs = taylor_losses(exp.objective, state, [state.unflatten(c) for c in saved_coeffs], exp.test_loader.iter_batches(eval_examples))
    f_coeffs = loss_coeffs.reshape(order + 1, n_subsets, n_test).mean(-1)  # [order + 1, n_fns]
    with torch.no_grad():
        losses = torch.cat([exp.objective.example_losses(retrained, X, Y)[0] for X, Y in exp.test_loader.iter_batches(eval_examples)])
    real = (losses.reshape(n_subsets, n_test).mean(-1) - f_coeffs[0]).cpu().numpy()
    preds = f_coeffs[1:].cumsum(0).cpu().numpy()  # [order, n_fns]: the expansion at eps = 1 up to each order

    out_path = run_dir / f"step_{step}_{n_test}_examples.png"
    title = f"Taylor expansion vs. retraining at step {step}: {kind} {alpha:g} #{index}, {n_subsets} eval sets of {n_test} examples; {exp.name}"
    metrics = plot_orders(preds, real, out_path, title)
    results = {"step": step, "kind": kind, "alpha": alpha, "index": index, "n_test": n_test, "metrics": metrics,
               "full": f_coeffs[0].tolist(), "preds": preds.tolist(), "real": real.tolist()}
    out_path.with_suffix(".json").write_text(json.dumps(results, indent=1))
    for k, m in enumerate(metrics, 1):
        click.echo(f"  order {k}: " + ", ".join(f"{name} = {value:.3f}" for name, value in m.items()))
    click.echo(f"saved {out_path}")
    if show:
        plt.show()
    plt.close("all")
    return results


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--order", type=int, default=3, show_default=True, help="of the Taylor expansion (the lower orders are plotted too)")
@click.option("--kind", type=click.Choice(["drop", "randn"]), default="randn", show_default=True)
@click.option("--alpha", type=float, default=0.05, show_default=True, help="size of the perturbation")
@click.option("--index", type=int, default=0, show_default=True, help="of the perturbation")
@click.option("--step", type=int, default=None, help="compare the models at this step (default: the last)")
@click.option("--checkpoint-every", type=int, default=0, show_default=True, help="when training, save the states every this many steps (0: only at --step and the last)")
@click.option("--n-test", type=int, default=1, show_default=True, help="test examples in each eval set (a fixed random subset): f is their mean loss")
@click.option("--n-subsets", type=int, default=100, show_default=True, help="eval sets (indices 0, ..., n-1)")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--show/--no-show", default=True, help="show the plot")
def main(**kwargs):
    taylor(**kwargs)


if __name__ == "__main__":
    main()
