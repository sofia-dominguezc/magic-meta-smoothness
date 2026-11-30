"""
Train the full model at several learning rates, one experiment dir DIR/lr<lr> each (DIR/config.json is their template), and plot
them together. Rerunning with more learning rates trains only the new ones: an lr whose DIR/lr<lr>/full_model/metrics.pt exists
(a trained dir, or a symlink to one made with --run) is reused; delete the dir to retrain it. The lrs train from the largest down.
  python -m experiments.lr_sweep DIR --lrs 0.01,0.02,0.05 [--steps n | n1,n2,...] [--run EXP_DIR]... [--point EXP_DIR]... [--checkpoint-every k] [--device cuda] [--no-show]
Every statistic is of the EMA of the params of decay 0.9 ("test_<name>/ema"). Saves:
- DIR/lr_tuning.json: per lr, the min test loss, the max test acc and its step; the best lr (of the highest max test acc)
- DIR/lr_tuning_runs.pt: the metrics of every run
- DIR/lr_tuning.png: min test loss, max test acc and its step vs lr
- DIR/lr_tuning_curves.png: the curves of each lr against the gradient flow time lr * step, log scale (the metrics every run logged)
`--point`: other trained experiment dirs (e.g. the central flow at some lr) drawn as one point per panel of lr_tuning.png at their
lr, labelled by their optimizer (of their model, not an EMA; their steps are config steps).
"""

from dataclasses import asdict, replace
import json
from pathlib import Path

import click
import matplotlib.pyplot as plt
import torch

from experiments.tune_lr import Metrics, plot_runs
from main import Experiment, ExperimentConfig, train
from src.logging import fig_title

EMA_DECAY = 0.9
SUMMARY_PANELS = (("min_test_loss", "min test loss", "linear"), ("max_test_acc", "max test acc", "linear"),
                  ("max_test_acc_step", "step of the max test acc", "log"))


def load_config(exp_dir: Path) -> ExperimentConfig:
    return ExperimentConfig(**json.loads((exp_dir / "config.json").read_text()))


def run_stats(metrics: Metrics, suffix: str = "/ema") -> dict[str, float]:
    """The min test loss, the max test acc and its step (of the EMA)"""
    loss, acc = metrics[f"test_loss{suffix}"], metrics[f"test_acc{suffix}"]
    return {"min_test_loss": loss["value"].min().item(), "max_test_acc": acc["value"].max().item(),
            "max_test_acc_step": int(acc["step"][acc["value"].argmax()])}


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False, exists=True))
@click.option("--lrs", type=str, required=True, help="comma-separated learning rates")
@click.option("--steps", type=str, default=None, help="train this many steps, or a comma-separated count per lr (default: the template's n_steps)")
@click.option("--run", "runs", type=click.Path(path_type=Path, file_okay=False, exists=True), multiple=True,
              help="a trained experiment dir to reuse: symlinked as DIR/lr<its lr> (repeatable)")
@click.option("--point", "points", type=click.Path(path_type=Path, file_okay=False, exists=True), multiple=True,
              help="a trained experiment dir drawn as a single point per panel of lr_tuning.png (repeatable)")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--compile/--no-compile", default=False, help="torch.compile the training passes")
@click.option("--eval-every", type=int, default=100, show_default=True, help="log the test loss every this many steps")
@click.option("--n-test", type=int, default=0, show_default=True, help="test examples of each test eval, a fresh random subset (0: the whole test set, always at the last step)")
@click.option("--checkpoint-every", type=int, default=0, show_default=True, help="of the newly trained runs (see `main.py train`; for experiments.backprop_sweep)")
@click.option("--show/--no-show", default=True, help="show the plots")
def main(exp_dir: Path, lrs: str, steps: str | None, runs: tuple[Path, ...], points: tuple[Path, ...], device: str, compile: bool,
         eval_every: int, n_test: int, checkpoint_every: int, show: bool):
    template = load_config(exp_dir)
    lr_list = [float(lr) for lr in lrs.split(",")]
    steps_per_lr = [template.n_steps] * len(lr_list) if steps is None else [int(n) for n in steps.split(",")]
    steps_per_lr = steps_per_lr * len(lr_list) if len(steps_per_lr) == 1 else steps_per_lr
    assert len(steps_per_lr) == len(lr_list), f"{len(steps_per_lr)} step counts for {len(lr_list)} lrs"
    lr_list, steps_per_lr = (list(values) for values in zip(*sorted(zip(lr_list, steps_per_lr))))
    for run in runs:
        link = exp_dir / f"lr{load_config(run).lr:g}"
        if not link.exists():
            link.symlink_to(Path("..") / run.resolve().relative_to(exp_dir.resolve().parent) if run.resolve().parent == exp_dir.resolve().parent else run.resolve())
            click.echo(f"linked {link} -> {run}")

    run_metrics: dict[float, Metrics] = {}
    run_steps: dict[float, int] = {}  # logged so far (fewer than the config's: still training, or killed)
    for lr, n_steps in reversed(list(zip(lr_list, steps_per_lr))):  # the largest lr first
        run_dir = exp_dir / f"lr{lr:g}"
        if (run_dir / "full_model" / "metrics.pt").exists():
            click.echo(f"lr {lr:g}: reusing {run_dir}")
        else:
            run_dir.mkdir(exist_ok=True)
            (run_dir / "config.json").write_text(json.dumps(asdict(replace(template, lr=lr, n_steps=n_steps)), indent=2))
            click.echo(f"lr {lr:g}: training {run_dir} for {n_steps} steps")
            with click.Context(train) as ctx:
                ctx.invoke(train, exp_dir=run_dir, device=device, compile=compile, eval_every=eval_every, n_test=n_test,
                           ema_decay=EMA_DECAY, checkpoint_every=checkpoint_every, show=False)
        run_metrics[lr] = torch.load(run_dir / "full_model" / "metrics.pt", weights_only=True)
        run_steps[lr] = int(run_metrics[lr]["loss"]["step"].max()) + 1

    stats = {lr: run_stats(run_metrics[lr]) for lr in lr_list}
    best_lr = max(lr_list, key=lambda lr: stats[lr]["max_test_acc"])
    for lr in lr_list:
        click.echo(f"  lr {lr:g}: {run_steps[lr]} steps, " + ", ".join(f"{key.replace('_', ' ')} {value:.4g}" for key, value in stats[lr].items()))
    steps_list = [run_steps[lr] for lr in lr_list]
    summary = {"lrs": lr_list, "steps": steps_list, "ema_decay": EMA_DECAY,
               **{key: [stats[lr][key] for lr in lr_list] for key, _, _ in SUMMARY_PANELS}, "best": best_lr}
    (exp_dir / "lr_tuning.json").write_text(json.dumps(summary, indent=2))
    torch.save({"train": run_metrics, "magic": {}}, exp_dir / "lr_tuning_runs.pt")

    steps_label = f"{steps_list[0]} steps" if len(set(steps_list)) == 1 else f"{min(steps_list)}-{max(steps_list)} steps"
    title = f"{template.model} on {template.dataset}, {template.optimizer}, {steps_label}"
    norm_names = {"param_norm", "grad_norm"}
    names = [n for n in run_metrics[lr_list[0]] if all(n in m for m in run_metrics.values()) and n not in ("lr", "gpu_gb", "gpu_util")]
    names.sort(key=lambda n: (n in norm_names, n.startswith("test_")))
    plot_runs(run_metrics, names, title, exp_dir / "lr_tuning_curves.png", log_names=norm_names, flow_time=True, log_time=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), layout="constrained")
    for ax, (key, name, yscale) in zip(axes, SUMMARY_PANELS):
        ax.plot(lr_list, [stats[lr][key] for lr in lr_list], "o-", label=f"EMA (decay {EMA_DECAY:g})")
        ax.axvline(best_lr, color="gray", ls="--", lw=0.8)
        ax.set(xscale="log", xlabel="lr", ylabel=name, yscale=yscale)
        ax.set_xticks(lr_list, [f"{lr:g}" for lr in lr_list], rotation=45)
        ax.tick_params(which="minor", labelbottom=False)
    for point, marker in zip(points, ("r*", "m*", "c*", "y*", "k*", "b*", "yD", "yP")):
        cfg, point_stats = load_config(point), run_stats(torch.load(point / "full_model" / "metrics.pt", weights_only=True), suffix="")
        point_stats["max_test_acc_step"] //= Experiment(point).substeps
        label = f"{cfg.optimizer} lr {cfg.lr:g}"
        click.echo(f"  {label}: " + ", ".join(f"{key.replace('_', ' ')} {value:.4g}" for key, value in point_stats.items()))
        for ax, value in zip(axes, point_stats.values()):
            ax.plot([cfg.lr], [value], marker, ms=12, label=label)
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
    fig_title(fig, title)
    fig.savefig(exp_dir / "lr_tuning.png", dpi=150)
    click.echo(f"saved {exp_dir / 'lr_tuning_curves.png'} and {exp_dir / 'lr_tuning.png'}")
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
