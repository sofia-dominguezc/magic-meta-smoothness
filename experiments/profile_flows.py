"""
Seconds per optimizer step of GD, the Fast Flow and the central flow on an experiment's model, lr and full batch,
as a function of the number of eigenvalues k (Fast Flow: k tracked eigvecs; the central flow: k eigenvalues treated as critical whatever
their value, k = 0: a gradient flow step), with the eigensolver's share. Everything compiled, as in training (`Magic.train`);
the time of a step is the fastest of --steps steps after the first one (which compiles). Into DIR/profile/flows_TAG.{json,md,png};
TAG defaults to the GPU name (+ _ITERiter with --eig-iters ITER: LOBPCG capped at that many iterations, as warm-started in a run).
Exits with status 3 if some configuration ran out of memory.
  python -m experiments.profile_flows DIR [--tag TAG] [--ks 0,1,2,3,4,5,6] [--steps 4] [--eig-iters ITER] [--n-train N] [--device cuda] [--no-compile]
"""

import json
import re
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import click
import matplotlib.pyplot as plt
import torch
from torch import Tensor

import src.solvers as solvers
from main import Experiment
from src.data import Loader
from src.solvers import hessian_eigs
from src.magic import Magic
from src.optimizers import LRSchedule, SGDState, FastFlowState
from src.objective import hvp_from_forward
from src.central_flow import CentralFlowState, chunked_hvp

GB = 2**30
OPTIMIZERS = {"gd": SGDState, "fastflow": FastFlowState, "centralflow": CentralFlowState}
COLORS = {"gd": "#9a9a9a", "fastflow": "#1baf7a", "centralflow": "#eb6834"}


class EigTimer:
    """Accumulates the time spent in `CentralFlowState._top_eigs` (the eigensolver of the flows), and makes it report `k` critical
    eigenvalues whatever their values (None: as it is)"""

    def __init__(self, cuda: bool, k: int | None = None):
        self.cuda, self.k, self.seconds = cuda, k, 0.0
        self.original = CentralFlowState._top_eigs

    def __enter__(self):
        def timed(state, t, forward_fn, weights, known):
            start = self.now()
            eigvals, eigvecs, eig_iters, n_critical = self.original(state, t, forward_fn, weights, known)
            self.seconds += self.now() - start
            return eigvals, eigvecs, eig_iters, n_critical if self.k is None else min(self.k, len(eigvals))

        CentralFlowState._top_eigs = timed
        return self

    def __exit__(self, *_):
        CentralFlowState._top_eigs = self.original

    def now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def reset(self) -> float:
        seconds, self.seconds = self.seconds, 0.0
        return seconds


def time_steps(magic: Magic, state, n_steps: int, cuda: bool, k: int | None) -> list[dict]:
    """[{seconds, eig_seconds, peak, n_critical, eig_iters}] of `n_steps` steps of `state` by `magic.train` (`k` critical eigenvalues forced)"""
    rows = []
    with EigTimer(cuda, k) as timer:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        last = timer.now()
        for t, _, grads, metrics in magic.train.trace(state, n_steps=n_steps, pbar=False):
            if grads is None:
                break  # (the final state)
            now = timer.now()
            rows.append({
                "seconds": now - last, "eig_seconds": timer.reset(),
                "peak": torch.cuda.max_memory_allocated() / GB if cuda else 0.0,
                "n_critical": int(metrics["n_critical"]) if "n_critical" in metrics else None,
                "eig_iters": int(metrics["eig_iters"]) if "eig_iters" in metrics else None,
            })
            last = timer.now()
    return rows


def profile_flows(exp_dir: Path, tag: str | None, ks: str, steps: int, eig_iters: int | None, n_train: int | None, device: str, compile: bool) -> int:
    torch._dynamo.config.recompile_limit = 64
    if eig_iters is not None:
        solvers.torch_lobpcg = partial(solvers.torch_lobpcg, max_iter=eig_iters)  # (`hessian_eigs` looks it up at each call)
    cuda = device.startswith("cuda")
    exp = Experiment(exp_dir, device, compile)
    cfg = exp.cfg
    train_ds = exp.dataset(train=True)
    train_ds.take(n_train or cfg.n_train or len(train_ds), seed=cfg.data_seed)
    train_ds.to(device)
    magic = replace(exp.magic, loader=Loader(train_ds, len(train_ds), device=device))
    params = {name: p.detach().clone() for name, p in exp.init_state.params.items()}
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    if tag is None:
        match = re.search(r"(a100|h100|l4|t4|v100)", gpu.lower())
        tag = (match.group(1) if match else re.sub(r"[^a-z0-9]+", "_", gpu.lower()).strip("_")) + ("" if compile else "_eager") + (f"_{eig_iters}iter" if eig_iters else "")
    out_dir = exp_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    k_list = [int(k) for k in ks.split(",")]
    results = {"gpu": gpu, "model": cfg.model, "width": cfg.width, "n_params": sum(p.numel() for p in params.values()),
               "B": len(train_ds), "steps": steps, "compile": compile, "eig_iters": eig_iters, "rows": []}
    click.echo(f"{cfg.model} width {cfg.width}: {results['n_params'] / 1000:.1f}k params, batch of {len(train_ds)} on {gpu}")

    X, Y, _ = magic.loader.get_batch(0)
    n_vectors = max(k_list) + 1  # a converged warm start for the flows, like in training
    eigvals, eigvecs, _ = hessian_eigs(
        chunked_hvp(hvp_from_forward(partial(exp.objective.forward, X=X, Y=Y), params, compile)),
        {name: torch.randn(n_vectors, *p.shape, generator=torch.Generator().manual_seed(1)).to(p) for name, p in params.items()},
        rtol=CentralFlowState.EIG_RTOL,
    )
    eigvecs = {name: v.detach() for name, v in eigvecs.items()}
    click.echo(f"top eigenvalues {[f'{v:.3g}' for v in eigvals.tolist()]}, lr {cfg.lr}")
    lr = LRSchedule(cfg.lr)

    out_of_memory = False
    for name, cls in OPTIMIZERS.items():
        for k in k_list:
            if (name == "gd" and k > 0) or (name == "fastflow" and k == 0):
                continue
            fresh = {n: p.clone() for n, p in params.items()}
            if name == "fastflow":
                factor = 1e-3 * torch.eye(k - 1).to(next(iter(fresh.values())))  # (k - 1 critical probes and the spare)
                state = cls(params=fresh, lr=lr, wd=cfg.weight_decay, eigvecs={n: v[:k].clone() for n, v in eigvecs.items()}, factor={"factor": factor})
            elif name == "gd":
                state = cls(params=fresh, lr=lr, wd=cfg.weight_decay)
            else:
                warm = {n: v[: max(k + 1, 2)].clone() for n, v in eigvecs.items()}
                state = cls(params=fresh, lr=lr, wd=cfg.weight_decay, eigvecs=warm, compile=compile)
            row = {"optimizer": name, "k": k}
            try:
                timed = time_steps(magic, state, steps, cuda, k if name == "centralflow" else None)
                after_first = timed[1:] or timed
                best = min(after_first, key=lambda r: r["seconds"])
                row |= {"seconds": best["seconds"], "eig_seconds": best["eig_seconds"], "first_seconds": timed[0]["seconds"],
                        "peak": max(r["peak"] for r in timed), "n_critical": [r["n_critical"] for r in timed],
                        "eig_iters": [r["eig_iters"] for r in timed], "steps": timed}
                click.echo(f"{name} k={k}: {best['seconds']:.3f} s/step (eig solver {best['eig_seconds']:.3f} s), first {timed[0]['seconds']:.1f} s, "
                           f"peak {row['peak']:.2f} GB, critical {row['n_critical']}, LOBPCG iterations {row['eig_iters']}")
            except torch.OutOfMemoryError as error:
                row["error"] = f"out of memory: {str(error)[:200]}"
                out_of_memory = True
                click.echo(f"{name} k={k}: out of memory")
            results["rows"].append(row)
            del state
            if cuda:
                torch.cuda.empty_cache()
            (out_dir / f"flows_{tag}.json").write_text(json.dumps(results, indent=1))
            write_report(results, out_dir / f"flows_{tag}")
    click.echo(f"saved {out_dir / f'flows_{tag}'}.{{json,md,png}}")
    return 3 if out_of_memory else 0


def write_report(results: dict, base: Path):
    rows = [r for r in results["rows"] if "error" not in r]
    lines = ["| optimizer | k | s/step | eig solver s | first step s | peak GB | critical | LOBPCG iterations |", "|---|---|---|---|---|---|---|---|"]
    for r in results["rows"]:
        if "error" in r:
            lines.append(f"| {r['optimizer']} | {r['k']} | {r['error']} | | | | | |")
        else:
            lines.append(f"| {r['optimizer']} | {r['k']} | {r['seconds']:.3g} | {r['eig_seconds']:.3g} | {r['first_seconds']:.3g} | {r['peak']:.3g} | {r['n_critical']} | {r.get('eig_iters')} |")
    base.with_suffix(".md").write_text(f"{results['gpu']}, {results['model']} width {results['width']}, batch {results['B']}\n\n" + "\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    names = [n for n in OPTIMIZERS if any(r["optimizer"] == n for r in rows)]
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        for r in rows:
            if r["optimizer"] != name:
                continue
            x = r["k"] + (i - (len(names) - 1) / 2) * width
            rest = r["seconds"] - r["eig_seconds"]
            ax.bar(x, r["eig_seconds"], width, color=COLORS[name], alpha=0.45, edgecolor="white", lw=0.5)
            ax.bar(x, rest, width, bottom=r["eig_seconds"], color=COLORS[name], edgecolor="white", lw=0.5, label=name if r["k"] == min(rr["k"] for rr in rows if rr["optimizer"] == name) else None)
            ax.text(x, r["seconds"], f"{r['seconds']:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("k (eigenvalues: tracked by the Fast Flow, treated as critical by the central flow)")
    ax.set_ylabel("seconds per optimizer step")
    ax.set_xticks(sorted({r["k"] for r in rows}))
    ax.set_title(f"{results['gpu']}, {results['model']} width {results['width']}, batch {results['B']}" + ("" if results["compile"] else ", eager")
                 + (f", LOBPCG capped at {results['eig_iters']} iterations" if results.get("eig_iters") else "") + "\n(lighter: the eigensolver's share)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(base.with_suffix(".png"), dpi=150)
    plt.close(fig)


@click.command(help=__doc__)
@click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False, exists=True))
@click.option("--tag", type=str, default=None, help="output name (default: the GPU)")
@click.option("--ks", type=str, default="0,1,2,3,4,5,6", show_default=True, help="numbers of eigenvalues")
@click.option("--steps", type=int, default=4, show_default=True, help="steps per configuration (the first one compiles)")
@click.option("--eig-iters", type=int, default=None, help="cap LOBPCG at this many iterations per step (default: until EIG_RTOL)")
@click.option("--n-train", type=int, default=None, help="examples in the batch (default: the config's)")
@click.option("--device", type=str, default="cuda", show_default=True)
@click.option("--compile/--no-compile", default=True, help="torch.compile the training passes and the flows' derivatives")
def main(exp_dir, tag, ks, steps, eig_iters, n_train, device, compile):
    raise SystemExit(profile_flows(exp_dir, tag, ks, steps, eig_iters, n_train, device, compile))


if __name__ == "__main__":
    main()
