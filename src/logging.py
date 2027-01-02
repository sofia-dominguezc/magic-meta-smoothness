"""`Logger`: records per-step scalars ({name: {"step", "value"}}), and their plot (`plot_metrics`, a function of the
recorded dict alone)."""

import math
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Collection, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

EMA_HALF_LIFE = 10  # steps, for the smoothing of the plots (whatever the logging interval)
LOG_PANELS = ("d_state", "d_weights", "param_norm", "grad_norm", "tangent_norm", "oscillation")  # panels in log scale
Y_LIMITS = {"eig_residual": (0, 0.5), "grad_displacement": (0, 3)}  # fixed y range of a panel
EIG_STATS = ("eig_iters", "n_critical", "oscillation")  # a second-order step's stats, eig-related


def l2_norm(tensors: Iterable[Tensor]) -> Tensor:
    """The L2 norm of `tensors` as one vector, in float64"""
    return torch.stack([t.detach().double().pow(2).sum() for t in tensors]).sum().sqrt()


def ema_smooth(steps: np.ndarray, arr: np.ndarray, half_life: float = EMA_HALF_LIFE) -> np.ndarray:
    """EMA of `arr` in step time: the past decays by 2^(-gap / half_life) between consecutive steps"""
    decay = 2.0 ** (-np.diff(steps) / half_life)
    smooth = arr.astype(np.float64)  # (copies; ints would truncate the average)
    for j in range(1, len(smooth)):
        smooth[j] = decay[j - 1] * smooth[j - 1] + (1 - decay[j - 1]) * arr[j]
    return smooth


def fig_title(fig, title: str, fontsize: float = 10):
    """`fig.suptitle`, wrapped to the figure width (the layouts don't wrap it, so a long title on a small figure gets cropped)"""
    width = int(fig.get_figwidth() * 72 / (0.6 * fontsize))  # characters per line, at ~0.6 em per character
    fig.suptitle("\n".join(textwrap.fill(line, width) for line in title.split("\n")), fontsize=fontsize)


def grid(title: str, n_panels: int, ncols: int, size: tuple[float, float]):
    """A figure of `n_panels` axes of `size` each, with its title"""
    ncols = min(ncols, n_panels)
    nrows = -(-n_panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows), squeeze=False, layout="constrained")
    for ax in axes.flat[n_panels:]:
        fig.delaxes(ax)
    fig_title(fig, title)
    return fig, list(axes.flat[:n_panels])


def panel_order(panel: str) -> int:
    """Train metrics, then norms, then test metrics, then the eigenvalues and their stats, then the curvatures"""
    if panel.endswith("_hess"):
        return 4
    if panel.startswith(("eig", "lobpcg_iters")) or panel in EIG_STATS:
        return 3
    if panel.startswith("test_"):
        return 2
    return int(panel in LOG_PANELS or panel == "grad_displacement")


def plot_metrics(
    metrics: dict, path: Path, title: str, *, smooth: bool = True, step_scale: int = 1,
    eos: float | None = None, yscale: str | None = None, log_panels: Collection[str] = (), eig_limit: float | None = None,
):
    """Plot `metrics` to <path>.png: one panel per panel name ("panel" or "panel/line"), one line per line name.
    - the line "ema" (the metric with an EMA of the params) is dotted gray, "eig/threshold" dashed gray; `eos`: a constant threshold
    - `smooth`: EMA-smooth the lines in step time (when there are enough points)
    - `step_scale`: the plots show step / step_scale (central flow: GD steps)
    - `LOG_PANELS` and `log_panels` are in log scale; `yscale`: forces this scale on them and on "eig"
    - `eig_limit`: the "eig" and "sharpness" panels are cut above it
    """
    panels: dict[str, list[str]] = defaultdict(list)
    for name in metrics:
        panels[name.rpartition("/")[0] or name].append(name)
    panels = dict(sorted(panels.items(), key=lambda item: panel_order(item[0])))
    fig, axes = grid(title, len(panels), ncols=4, size=(4.5, 3.4))
    for ax, (panel, names) in zip(axes, panels.items()):
        n_colored = 0
        for name in names:
            steps, arr = metrics[name]["step"].numpy(), metrics[name]["value"].numpy().astype(np.float64)
            order = np.argsort(steps, kind="stable")  # (MAGIC logs the steps in reverse)
            steps, arr = steps[order] / step_scale, arr[order]
            breaks = np.flatnonzero(np.diff(steps[order]) > np.diff(steps[order]).min(initial=np.inf)) + 1  # steps the line skipped: cut there
            smoothed = np.insert(ema_smooth(steps, arr), breaks, np.nan)
            steps, arr = np.insert(steps, breaks, np.nan), np.insert(arr, breaks, np.nan)
            label = name.rpartition("/")[2] if "/" in name else None
            if label == "ema":
                color, ls, label = "0.45", ":", "ema of params"
            elif name == "eig/threshold":
                color, ls, label = "0.45", "--", "stability threshold"
            else:
                label = {"Hv": "||Hv|| / ||v||", "vHv": "v^T H v / v^T v"}.get(label, label) if panel.endswith("_hess") else label
                color, ls, n_colored = f"C{n_colored}", "-", n_colored + 1
            style = ls if len(steps) > 1 and steps[1] - steps[0] <= 1 else f"o{ls}"  # not per-step: show the points
            if smooth and len(steps) >= 20 and panel != "lr" and color != "0.45":
                ax.plot(steps, arr, style, alpha=0.3, lw=0.8, ms=2, color=color)
                ax.plot(steps, smoothed, ls, lw=1.2, color=color, label=label)
            else:
                ax.plot(steps, arr, style, ms=3, lw=1, color=color, label=label)
        if panel == "eig" and eos is not None:
            ax.axhline(eos, color="gray", ls=":", lw=1, label=f"stability threshold {eos:g}")
        if len(names) > 1 or panel == "eig":
            ax.legend(fontsize=7)
        log_scale = panel.split("/")[0] in LOG_PANELS or panel in log_panels
        ax.set(title=panel, xlabel="step", yscale=yscale if yscale and (log_scale or panel == "eig") else "log" if log_scale else "linear")
        ax.set_ylim(Y_LIMITS.get(panel))
        if panel in ("eig", "sharpness") and eig_limit is not None:
            ax.set_ylim(top=min(ax.get_ylim()[1], eig_limit))
        if panel == "sharpness":
            ax.set_ylim(bottom=0)
        ax.title.set_fontsize(9)
    fig.savefig(path.with_suffix(".png"), dpi=150)


class Logger:
    """Accumulates per-step scalars on the device and only moves them to the CPU every `flush_every` values,
    so training never syncs. Metric names are "panel" or "panel/line"; `plot_options`: of `plot_metrics`, for `finish`"""

    def __init__(self, name: str = "logging run", *, flush_every: int = 100, **plot_options):
        self.name = name
        self.flush_every = flush_every
        self.plot_options = plot_options
        self._buf: dict[str, list[tuple[int, Tensor]]] = defaultdict(list)
        self._history: dict[str, list[tuple[list[int], Tensor]]] = defaultdict(list)  # (steps, values) per flush

    def log(self, step: int, **values: Tensor):
        for k, v in values.items():
            assert v.ndim == 0, f"{k} is not a scalar: {tuple(v.shape)}"
            self._buf[k].append((step, v.detach()))
        if sum(map(len, self._buf.values())) >= self.flush_every:
            self.flush()

    def flush(self):
        for k, entries in self._buf.items():
            self._history[k].append(([s for s, _ in entries], torch.stack([v for _, v in entries]).cpu()))
        self._buf.clear()

    def metrics(self) -> dict[str, dict[str, Tensor]]:
        """All the logged metrics so far, as {name: {"step": [n], "value": [n]}}"""
        self.flush()
        return {
            k: {"step": torch.tensor([s for steps, _ in v for s in steps]), "value": torch.cat([vals for _, vals in v])}
            for k, v in self._history.items()
        }

    def restore(self, metrics: dict[str, dict[str, Tensor]]):
        """Start from the saved `metrics()` of a killed run"""
        self._history = defaultdict(list, {k: [(m["step"].tolist(), m["value"])] for k, m in metrics.items()})

    def finish(self, path: Path):
        """Save the logged metrics to `path` (see `metrics`) and plot them next to it (`plot_metrics`)"""
        metrics = self.metrics()
        torch.save(metrics, path)
        plot_metrics(metrics, path, self.name, **self.plot_options)
