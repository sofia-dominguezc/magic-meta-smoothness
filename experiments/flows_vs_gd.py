"""
Do the central flow and the Staggered Flow track the gradient descent they model? Train GD (SGD with the config's
lr) and the flows side by side from DIR's start state on the same batches (the config's optimizer is ignored), and compare
them at every GD step (running statistics from `Magic.train.trace`, no models stored):
  python -m experiments.flows_vs_gd DIR [--no-cf] [--no-sf] [--eig-every 10] [--eval-every 50] [--n-test 1000] [--window 20] [--device cpu] [--no-show]

Outputs in DIR/vs_gd/ (metrics.pt and metrics.png), one line per model (gd, cf, sf), w = GD's params, c = a flow's:
- loss: the batch loss; gd_avg: GD's moving average over --window steps; cf+osc: the central flow's prediction of it,
  loss(c) + oscillation^2 / lr
- test_loss, test_acc: on --n-test test examples every --eval-every steps
- distance: |w - c|; travel: |w - w_0|, |c - w_0| (how far the models move at all)
- eig: the top Hessian eigenvalue of the batch loss at w (LOBPCG, every --eig-every steps), the ones the flows track, and 2 / lr
- oscillation: the flow's predicted std sqrt(E|U^T (w - c)|^2) (cf: sqrt(tr Sigma); sf: |sigma|) and GD's sample of it
  (gd-cf, gd-sf), U = the flow's oscillation directions; n_critical: the central flow's

"""

from dataclasses import replace
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from main import Experiment
from src.lobpcg import hessian_eigs
from src.logging import Logger
from src.optimizers import LRSchedule, SGDState, StaggeredFlowState
from src.second_order import CentralFlowState

MODELS = {"gd": SGDState, "cf": CentralFlowState, "sf": StaggeredFlowState}


def flat(tensors: dict[str, Tensor], batch_dims: int = 0) -> Tensor:
    """{name: [*batch, *shape]} -> [*batch, #params]"""
    return torch.cat([t.detach().flatten(batch_dims) for t in tensors.values()], -1)


def flows_vs_gd(exp_dir: Path, device: str = "cpu", compile: bool = False, cf: bool = True, sf: bool = True,
                eig_every: int = 10, eval_every: int = 50, n_test: int = 1000, window: int = 20) -> dict:
    exp = Experiment(exp_dir, device, compile)
    cfg, objective = exp.cfg, exp.objective
    start, end = cfg.start, cfg.n_steps
    names = ["gd"] + ["cf"] * cf + ["sf"] * sf
    traces = {}  # model -> (optimizer steps per GD step, its training)
    for name in names:
        substeps = getattr(MODELS[name], "SUBSTEPS", 1)
        lr = LRSchedule(cfg.lr, kind=cfg.lr_schedule, warmup=cfg.warmup * substeps, n_steps=end * substeps)
        state = MODELS[name](params=exp.start_state.params, lr=lr, wd=cfg.weight_decay, **({"compile": compile} if name == "cf" else {}))
        magic = replace(exp.magic, loader=replace(exp.loader, repeat=substeps))  # the batch t of GD for its substeps
        traces[name] = substeps, magic.train.trace(state, n_steps=(end - start) * substeps, start=start * substeps, pbar=False)
    loader = replace(exp.loader, repeat=1)
    test_indices = exp.test_ds.subset(min(n_test, len(exp.test_ds)), index=0)
    logger = Logger(f"{' vs '.join(names)}; {exp.name}", smooth=False, log_panels={"oscillation"})
    log = logger.log
    start_params = flat(exp.start_state.params).to(device)
    gd_eigvec = None  # GD's top Hessian eigenvector (warm start)

    for t in tqdm(range(start, end + 1), desc=" vs ".join(names)):
        states = {}
        for name, (substeps, trace) in traces.items():
            for _ in range(substeps if t > start else 1):
                _, states[name], *_ = next(trace)
        X, Y, _ = loader.get_batch(min(t, end - 1))
        gd_params = flat(states["gd"].params)
        lr = states["gd"].lr(t)
        log(t, **{"eig/threshold": torch.tensor(2 / lr)})
        with torch.no_grad():
            for name, state in states.items():
                params = flat(state.params)
                loss = objective.forward(state.params, X, Y)[0]
                log(t, **{f"loss/{name}": loss, f"travel/{name}": (params - start_params).norm()})
                if eval_every and ((t - start) % eval_every == 0 or t == end):
                    test_loss, test_metrics = objective.eval_loss(state.params, exp.test_loader.iter_batches(test_indices))
                    log(t, **{f"test_loss/{name}": test_loss, f"test_acc/{name}": test_metrics["acc"]})
                if name == "gd" or t == start:  # (a flow's stats: of its last step)
                    continue
                log(t, **{f"distance/gd-{name}": (gd_params - params).norm()})
                if name == "cf":
                    directions, oscillation = flat(state.critical, 1), state.stats["oscillation"]
                    log(t, **{f"eig/{name}": state.stats["eig/1"], f"n_critical/{name}": state.stats["n_critical"], f"loss/{name}+osc": loss + oscillation**2 / lr})
                else:
                    directions, oscillation = flat(state.eigvecs, 1), state.sigma["sigma"].norm()
                    log(t, **{"eig/sf": state.stats["sharpness/1"]})
                log(t, **{f"oscillation/{name}": oscillation, f"oscillation/gd-{name}": (directions @ (gd_params - params)).norm()})
        if t < end and (t - start) % eig_every == 0:
            if gd_eigvec is None:
                g = torch.Generator().manual_seed(0)
                gd_eigvec = {k: torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.device, p.dtype) for k, p in states["gd"].params.items()}
            eigval, gd_eigvec, _ = hessian_eigs(objective.hvp_fn(states["gd"].params, X, Y), gd_eigvec, batched=False)
            log(t, **{"eig/gd": eigval})

    gd_loss = logger.metrics()["loss/gd"]["value"].numpy()
    if len(gd_loss) >= window:  # centered moving average
        for i, value in enumerate(np.convolve(gd_loss, np.ones(window) / window, mode="valid")):
            log(start + i + (window - 1) // 2, **{"loss/gd_avg": torch.tensor(value)})
    out_dir = exp_dir / "vs_gd"
    out_dir.mkdir(exist_ok=True)
    logger.finish(out_dir / "metrics.pt")
    click.echo(f"saved {out_dir / 'metrics.png'}")
    return logger.metrics()


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
@click.option("--cf/--no-cf", default=True, help="compare the central flow")
@click.option("--sf/--no-sf", default=True, help="compare the Staggered Flow")
@click.option("--eig-every", type=int, default=10, show_default=True, help="GD's top Hessian eigenvalue every this many steps")
@click.option("--eval-every", type=int, default=50, show_default=True, help="test loss every this many steps (0: never)")
@click.option("--n-test", type=int, default=1000, show_default=True, help="test examples (a fixed random subset)")
@click.option("--window", type=int, default=20, show_default=True, help="steps of the moving average of GD's loss")
@click.option("--device", type=str, default="cpu", show_default=True)
@click.option("--compile/--no-compile", default=False, help="torch.compile the training passes and the flows' derivatives")
@click.option("--show/--no-show", default=True, help="show the plots")
def main(exp_dir, cf, sf, eig_every, eval_every, n_test, window, device, compile, show):
    flows_vs_gd(exp_dir, device, compile, cf, sf, eig_every, eval_every, n_test, window)
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
