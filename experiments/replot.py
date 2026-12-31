"""
Redraw <dir>/metrics.png from the saved <dir>/metrics.pt of DIR/full_model and DIR/magic, without retraining (e.g. after a
change of `logging.plot_metrics`, or to switch the scales):
  python -m experiments.replot all DIR [DIR ...] [--yscale log|linear]
  python -m experiments.replot zoom DIR --start S --n-steps N   # only the steps S to S + N (of the config: central flow substeps
      are scaled), into <dir>/metrics_zoom_<S>_<S+N>.png next to the full plots
--yscale: of the log-scale panels (the norms) and the eigenvalues "eig" (default: log for the norms and linear for "eig").
--log-derivative: also <dir>/metrics_dlog.png: the growth per step of y_t = "tangent_norm" (full_model: y_{t+1} / y_t) and
"d_state/i" (magic: y_t / y_{t+1}), with |1 - P eig| for the eigenvalues "eig/i" logged by `train` (P = stability threshold / its
logged "eig/threshold").
"""

import re
from pathlib import Path

import click
import torch

from main import Experiment
from src.logging import grid, plot_metrics


def slice_steps(metrics: dict, steps: tuple[int, int]) -> dict:
    """The metrics {name: {"step", "value"}} restricted to the logged steps in [steps[0], steps[1]] (metrics logged at none dropped)"""
    out = {}
    for k, m in metrics.items():
        keep = (m["step"] >= steps[0]) & (m["step"] <= steps[1])
        if keep.any():
            out[k] = {"step": m["step"][keep], "value": m["value"][keep]}
    return out


def replot(metrics_path: Path, name: str, eigs: dict, eos: float, yscale: str | None = None, log_derivative: bool = False,
           smooth: bool = True, step_scale: int = 1, steps: tuple[int, int] | None = None, eig_limit: float | None = None):
    """`yscale`: forces "log" / "linear" on the log-scale panels and "eig" (None: the defaults).
    `eos`: the stability threshold, drawn in the "eig" panel if no "eig/threshold" is logged. `eigs`: the full model's metrics, whose
    "eig/i" are drawn as |1 - P eig| in the derivative plot, with P = eos / "eig/threshold" (without it, |1 - eig|).
    `steps`: only the logged steps (unscaled) in this range, into <stem>_zoom_<start>_<end>.png (the config's steps)"""
    metrics = torch.load(metrics_path, weights_only=True)
    if steps is not None:
        metrics, eigs = slice_steps(metrics, steps), slice_steps(eigs, steps)
        metrics_path = metrics_path.with_stem(f"{metrics_path.stem}_zoom_{steps[0] // step_scale}_{steps[1] // step_scale}")
        name = f"{name}\nsteps {steps[0] // step_scale}-{steps[1] // step_scale}"
    plot_metrics(metrics, metrics_path, name, smooth=smooth, step_scale=step_scale, yscale=yscale, eig_limit=eig_limit,
                 eos=eos if "eig/threshold" not in metrics else None)  # (`train` logs its threshold as a line)
    derivs = [k for k in metrics if k == "tangent_norm" or k.startswith("d_state/")]  # directions propagated by the training
    if derivs and log_derivative:
        threshold = eigs.get("eig/threshold")
        eigs = {k: v for k, v in eigs.items() if re.fullmatch(r"eig/-?\d+", k)}
        fig, axes = grid(name, len(derivs), ncols=2, size=(10, 6))
        for ax, key in zip(axes, derivs):
            order = metrics[key]["step"].argsort()  # MAGIC logs the steps in reverse
            t, y = metrics[key]["step"][order], metrics[key]["value"][order]
            backward = key.startswith("d_state")  # df/ds_t is propagated backward: its growth per step is y_t / y_(t+1)
            ratio, label = (y[:-1] / y[1:], "y_t / y_(t+1)") if backward else (y[1:] / y[:-1], "y_(t+1) / y_t")
            ax.plot(t[:-1].numpy(), ratio.numpy(), lw=1, color="C0", label=label)
            for i, k in enumerate(sorted(eigs, key=lambda k: int(k.split("/")[1]), reverse=True)):
                e_steps, e = eigs[k]["step"], eigs[k]["value"]
                if threshold is not None:  # P = eos / threshold at the eigenvalue's steps
                    thr = threshold["value"][torch.searchsorted(threshold["step"], e_steps).clamp(max=len(threshold["step"]) - 1)]
                    e, label = eos * e / thr, f"|1 - P {k}|"
                else:
                    label = f"|1 - {k}|"
                ax.plot(e_steps.numpy(), (1 - e).abs().numpy(), "o-", ms=3, lw=1, color=f"C{i + 1}", label=label)
            ax.axhline(1, color="gray", lw=0.5)
            ax.set(title=key, xlabel="step")
            ax.legend(fontsize=7)
        fig.savefig(metrics_path.with_name(f"{metrics_path.stem}_dlog.png"), dpi=150)
    click.echo(f"{metrics_path.with_suffix('.png')}: {len(metrics)} metrics")


def replot_experiment(exp_dir: Path, yscale: str | None, log_derivative: bool, steps: tuple[int, int] | None = None):
    """`replot` DIR/full_model and DIR/magic; `steps` (of the config): only this range (see `replot`)"""
    exp = Experiment(exp_dir, "cpu")
    eigs = torch.load(exp_dir / "full_model" / "metrics.pt", weights_only=True) if (exp_dir / "full_model" / "metrics.pt").exists() else {}
    common = dict(eigs=eigs, eos=exp.init_state.stability_threshold, yscale=yscale, log_derivative=log_derivative, step_scale=exp.substeps, eig_limit=exp.eig_limit,
                  steps=None if steps is None else (steps[0] * exp.substeps, steps[1] * exp.substeps))
    for sub, name, smooth in (("full_model", exp.name, exp.smooth_plots),
                              ("magic", f"MAGIC: df/ds_t and df/dw_t; {exp.name}", False)):
        if (exp_dir / sub / "metrics.pt").exists():
            replot(exp_dir / sub / "metrics.pt", name, smooth=smooth, **common)


yscale_option = click.option("--yscale", type=click.Choice(["log", "linear"]), default=None, help="of the norms and the eigenvalues (default: log norms, linear eigenvalues)")
log_derivative_option = click.option("--log-derivative/--no-log-derivative", default=False, help="also plot the step-to-step ratio of the tangent / df/ds_t norm, with |1 - eig|")
show_option = click.option("--show/--no-show", default=True, help="show the plots")


def show_plots(show: bool):
    if show:
        import matplotlib.pyplot as plt
        plt.show()


@click.group(help=__doc__)
def main():
    pass


@main.command(name="all", help="Redraw the plots of DIR/full_model and DIR/magic of each DIR from their saved metrics.")
@click.argument("exp_dirs", type=click.Path(path_type=Path, file_okay=False), nargs=-1)
@yscale_option
@log_derivative_option
@show_option
def replot_all(exp_dirs, yscale, log_derivative, show):
    for exp_dir in exp_dirs:
        replot_experiment(exp_dir, yscale, log_derivative)
    show_plots(show)


@main.command(help="Plot the steps from --start to --start + --n-steps (of the config) of DIR/full_model and DIR/magic into "
                   "<dir>/metrics_zoom_<start>_<end>.png, next to the full plots.")
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--start", type=int, required=True, help="first step plotted")
@click.option("--n-steps", type=int, required=True, help="steps plotted from --start")
@yscale_option
@log_derivative_option
@show_option
def zoom(exp_dir, start, n_steps, yscale, log_derivative, show):
    replot_experiment(exp_dir, yscale, log_derivative, steps=(start, start + n_steps))
    show_plots(show)


if __name__ == "__main__":
    main()
