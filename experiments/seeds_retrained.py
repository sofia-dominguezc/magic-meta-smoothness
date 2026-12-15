"""

Do the other seeds predict one seed's retrained models? For every init seed s and perturbation group (kind, alpha), compare
the loss of each retrained model of seed s with the aggregate of the same perturbation over the other seeds:
  python -m experiments.seeds_retrained DIR [--n-seeds 5] [--n-test 1] [--n-subsets 2] [--device cpu] [--no-show]

Needs `experiments.seeds DIR` (the unperturbed model of each seed, seeds/seed_<s>/ema.pt) and `main.py retrain` with the same
perturbations on DIR (its config's seed) and on every other DIR/seeds/seed_<s> (with a config.json of that init seed).
All the models are the EMA of the params. f = the mean loss on the whole test set, or on one eval subset (--n-subsets sets of
--n-test test examples). Every data point is one retraining of seed s: y = f of that model, x = the aggregate over the other
seeds of the models with the same perturbation, either
- mean_loss: the mean of their f
- mean_logits: f of the mean of their outputs (their ensemble)
Outputs, in DIR/seeds/retrained:

- outputs.pt: the test outputs of every model [seed, 1 + run, test example, class] (run 0: unperturbed), reused if its runs match
- <eval fn>_<aggregate>.png: one panel per perturbation group (row) and seed (column); star: the unperturbed model, line: the
  same change as the aggregate (slope 1 through the star); the metrics are of the changes (model - unperturbed)
- results.json: the metrics of every panel
"""

import json
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from experiments.evaluate import SERIES_COLORS, agreement_metrics, natural
from experiments.seeds import INFO_BOX, style
from main import Experiment
from src.logging import fig_title
from src.magic import to_device
from src.objective import LOSSES


def test_outputs(exp: Experiment, params: dict[str, Tensor]) -> Tensor:
    """The outputs of the model `params` on the whole test set [n, C] (on CPU)"""
    params = to_device(params, exp.device)
    with torch.no_grad():
        return torch.cat([exp.objective.example_losses(params, X, Y)[1] for X, Y in exp.test_loader.iter_batches(torch.arange(len(exp.test_ds)))]).cpu()


def plot_panel(ax, aggregate: np.ndarray, losses: np.ndarray, title: str, xlabel: str, ylabel: str) -> dict[str, float]:
    """aggregate, losses [1 + n_runs] (the unperturbed model first). Returns the agreement metrics of the changes"""
    panel_metrics = agreement_metrics(aggregate[1:] - aggregate[0], losses[1:] - losses[0])
    half = 0.58 * max(np.ptp(aggregate), np.ptp(losses), 1e-12)
    centers = [(v.min() + v.max()) / 2 for v in (aggregate, losses)]
    xlim, ylim = [(c - half, c + half) for c in centers]
    shifts = np.array([-4 * half, 4 * half])
    ax.plot(aggregate[0] + shifts, losses[0] + shifts, color="#52514e", lw=1, ls="--", zorder=1)
    ax.scatter(aggregate[1:], losses[1:], s=30, color=SERIES_COLORS[0], edgecolors="white", linewidths=0.6, zorder=2)
    ax.scatter(aggregate[0], losses[0], s=140, marker="*", color=SERIES_COLORS[1], edgecolors="white", linewidths=0.6, zorder=3)
    ax.text(0.03, 0.97, "\n".join(f"{k}: {v:.3f}" for k, v in panel_metrics.items()), transform=ax.transAxes, fontsize=8, va="top",
            color="#0b0b0b", bbox=INFO_BOX)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.ticklabel_format(useOffset=False)
    ax.tick_params(axis="x", labelrotation=30)
    style(ax, xlabel, ylabel, title)
    return panel_metrics


def compare(exp_dir: Path, n_seeds: int = 5, n_test: int = 1, n_subsets: int = 2, device: str = "cpu", show: bool = True) -> dict:
    exp = Experiment(exp_dir, device)
    out_dir = exp_dir / "seeds" / "retrained"
    out_dir.mkdir(exist_ok=True)
    seed_dirs = [exp_dir if seed == exp.cfg.init_seed else exp_dir / "seeds" / f"seed_{seed}" for seed in range(n_seeds)]
    trained = [{d.name for d in (seed_dir / "retrained").glob("*") if (d / "final.pt").exists()} for seed_dir in seed_dirs]
    runs = sorted(set.intersection(*trained), key=natural)  # the perturbations retrained with every seed
    if not runs:
        raise click.UsageError(f"no perturbation retrained with all the {n_seeds} seeds")
    perts = [torch.load(seed_dirs[0] / "retrained" / run / "perturbation.pt", weights_only=True) for run in runs]
    groups = sorted({(p["kind"], p["alpha"]) for p in perts})

    saved = torch.load(out_dir / "outputs.pt", weights_only=True) if (out_dir / "outputs.pt").exists() else None
    if saved is None or saved["runs"] != runs or len(saved["outputs"]) != n_seeds:
        click.echo(f"evaluating {n_seeds} seeds x (1 + {len(runs)}) models")
        outputs = []
        for seed, seed_dir in enumerate(seed_dirs):
            models = [torch.load(exp_dir / "seeds" / f"seed_{seed}" / "ema.pt", weights_only=True)]
            models += [torch.load(seed_dir / "retrained" / run / "final.pt", weights_only=True)["log"]["ema"] for run in runs]
            outputs.append(torch.stack([test_outputs(exp, params) for params in models]))
        saved = {"runs": runs, "outputs": torch.stack(outputs)}
        torch.save(saved, out_dir / "outputs.pt")
    outputs = saved["outputs"].double()  # [seed, 1 + run, test example, class]
    labels = torch.cat([Y for _, Y in exp.test_loader.iter_batches(torch.arange(len(exp.test_ds)))]).cpu()

    def example_losses(model_outputs: Tensor) -> Tensor:
        """[..., n, C] -> [..., n]"""
        return LOSSES[exp.cfg.loss](model_outputs.flatten(0, -2), labels.repeat(model_outputs[..., 0].numel() // len(labels))).reshape(model_outputs.shape[:-1])

    losses = example_losses(outputs)  # [seed, 1 + run, n]
    others = [[o for o in range(n_seeds) if o != seed] for seed in range(n_seeds)]
    aggregates = {
        "mean_loss": ("mean loss of the other seeds", torch.stack([losses[o].mean(0) for o in others])),
        "mean_logits": ("loss of the mean output of the other seeds", torch.stack([example_losses(outputs[o].mean(0)) for o in others])),
    }
    eval_fns = {"test_set": torch.arange(len(labels))} | {f"{n_test}_examples_{i}": exp.test_ds.subset(n_test, index=i) for i in range(n_subsets)}
    results: dict = {"runs": runs, "metrics": {}}
    for fn, indices in eval_fns.items():
        f = losses[:, :, indices].mean(-1).numpy()  # [seed, 1 + run]
        for aggregate, (xlabel, example_aggregates) in aggregates.items():
            x = example_aggregates[:, :, indices].mean(-1).numpy()
            fig, axes = plt.subplots(len(groups), n_seeds, figsize=(4.2 * n_seeds, 4.4 * len(groups)), squeeze=False, layout="constrained")
            for row, (kind, alpha) in enumerate(groups):
                sel = [0] + [1 + r for r, p in enumerate(perts) if (p["kind"], p["alpha"]) == (kind, alpha)]
                for seed in range(n_seeds):
                    panel_metrics = plot_panel(axes[row, seed], x[seed, sel], f[seed, sel], f"{kind} {alpha:g}, seed {seed}", xlabel, f"loss, seed {seed}")
                    results["metrics"][f"{fn}/{aggregate}/{kind}_{alpha:g}/seed_{seed}"] = panel_metrics
                ccc = [results["metrics"][f"{fn}/{aggregate}/{kind}_{alpha:g}/seed_{seed}"]["ccc"] for seed in range(n_seeds)]
                click.echo(f"  {fn}, {aggregate}, {kind} {alpha:g}: mean ccc over the seeds = {np.mean(ccc):.3f}")
            fig_title(fig, f"One seed vs. the other {n_seeds - 1}: loss on {fn} of the retrained models (star: unperturbed), EMA params\n{exp.name}", fontsize=12)
            fig.savefig(out_dir / f"{fn}_{aggregate}.png", dpi=150)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    click.echo(f"saved the plots in {out_dir}")
    if show:
        plt.show()
    plt.close("all")
    return results


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--n-seeds", type=click.IntRange(min=2), default=5, show_default=True, help="init seeds (0, ..., n-1)")
@click.option("--n-test", type=int, default=1, show_default=True, help="test examples in each eval subset")
@click.option("--n-subsets", type=int, default=2, show_default=True, help="eval subsets (indices 0, ..., n-1), besides the whole test set")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--show/--no-show", default=True, help="show the plots")
def main(**kwargs):
    compare(**kwargs)


if __name__ == "__main__":
    main()
