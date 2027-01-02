"""

  python main.py new DIR [settings]   # create an experiment: save its settings (dataset, model, optimizer, start, ...) to DIR/config.json
  python main.py train DIR [...]      # train the full model on all the data, with the logs (see `magic.TrainLog`)
  python main.py retrain DIR [...]    # train models with perturbed training weights (data dropped / noised)
  python main.py magic DIR [...]      # compute df/dw of the trained full model for each eval set
train and retrain are independent (each only needs DIR/config.json); magic needs train; experiments/evaluate.py needs all of them.

Everything saved in DIR is comparable (same config, so same training and same steps `start`-`n_steps` perturbed).
A saved state (*.pt below) is {"step" (of the config, not the optimizer substep), "state": asdict(OptimState)} (`Experiment.save_state` / `load_state`); with a
config `bucket` the states are stored there, at the same path from this repo (gs://BUCKET/results/...), the rest stays in DIR:
  DIR/full_model/   start.pt (if start > 0): the state at step `start`, trained once on all the data, from which everything
                    continues; final.pt: the last saved state of `train`, with "log" (`TrainLog.carry`): `train` continues
                    from it until its step is the last one; checkpoints/<t>.pt (`train --checkpoint-every`, t = the config step): the states `magic`
                    replays from; metrics.pt + metrics.png: the logs up to final.pt
  DIR/retrained/    one dir per retrained model, created when its training starts: perturbation.pt = {weights [N], kind, alpha},
                    final.pt, with "log" = {"ema"}: the EMA of its params (`retrain --ema-decay`)
  DIR/magic/        one dir per eval set: linearization.pt = {indices [n] (test examples), output f, d_weights df/dw [N]};
                    metrics.pt + metrics.png: f(s_t), |df/ds_t| and |df/dw_t| of the last `magic` call; resume.pt: df/ds_t and
                    df/dw at the last checkpoint a killed `magic` reached, which the next `magic` of the same eval sets continues from
The dir names (<kind>_<alpha>_<index>, <n>_examples_<index>) are labels: nothing is parsed from them.

retrain and magic can be run several times (e.g. with other alphas, more eval sets): existing models / eval sets are skipped.
experiments/ compares them (experiments/evaluate.py), tunes the lr (experiments/tune_lr.py; needed if `new` is given no
--lr) and runs whole sweeps (experiments/sweep.py).
"""
from PIL.ImageEnhance import Sharpness

import io
import json
import shutil
import click
from pathlib import Path
import matplotlib.pyplot as plt
from dataclasses import asdict, dataclass, field, fields
from functools import cached_property

import torch
from torch import Tensor

from src.data import DATASETS, Dataset, Images, Loader
from src.magic import Magic, TrainLog, to_device
from src.objective import LOSSES, Objective, allow_tf32
from src.models import MODELS
from src.optimizers import AdamState, FastFlowState, LRSchedule, MomentumState, OptimState, SGDState
from src.central_flow import CentralFlowState
from src.logging import Logger, fig_title


@dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
    dataset: str = "mnist"
    model: str = "cnn"
    width: int | None = None  # of the model (mlp: hidden, cnn: channels of the 1st stage, vit: embedding; None: the model's default)
    depth: int | None = None  # of the model (mlp: hidden layers, cnn: blocks per stage, vit: blocks; None: the model's default)
    loss: str = "ce"
    init_seed: int = 0
    data_seed: int = 0
    n_train: int | None = None  # train on a random subset of this many examples (seeded by data_seed; None: all)
    n_classes: int | None = None  # keep only the first this many classes of the dataset, train and test (None: all)
    augment: bool = False  # random crop + horizontal flip of the training batches (cifar10 only), seeded by data_seed and the step
    batch_size: int = 32
    optimizer: str = "sgd"  # sgd, momentum, adam, centralflow or fastflow
    lr: float | None = None
    lr_schedule: str = "constant"  # or cosine, after `warmup` linear steps (models.LRSchedule)
    warmup: int = 0
    weight_decay: float = 0.0
    n_steps: int = 400  # gradient descent steps (the central flow, fastflow: SUBSTEPS optimizer steps each, see `Experiment.steps`)
    start: int = 0  # train for this many steps before changing weights/logging
    dtype: str = "fp32"  # or bf16: fp32 states with bfloat16 autocast, tf32: fp32 with TF32 convolutions and matmuls (GPU)
    bucket: str | None = None  # Cloud Storage bucket (and folder) the saved states are stored in (None: in the experiment dir)


DTYPES = ["fp32", "bf16", "tf32"]
REPO = Path(__file__).resolve().parent
LR_SCHEDULES = ["constant", "cosine"]


@dataclass
class Experiment:
    """An experiment dir with its saved config (`cfg`, read from DIR/config.json unless given), and everything built
    from it, each built once when first used: the datasets and loaders, the model and its initial state (deterministic),
    `objective`, `magic`, and `start_state` (the state at step cfg.start). `compile` torch.compiles the plain training passes."""

    dir: Path
    device: str = "cpu"
    compile: bool = False
    cfg: ExperimentConfig = field(default=None)  # type: ignore[assignment]

    def __post_init__(self):
        if self.cfg is None:
            self.cfg = ExperimentConfig(**json.loads((self.dir / "config.json").read_text()))
        allow_tf32(self.cfg.dtype == "tf32")

    @property
    def name(self) -> str:
        cfg = self.cfg
        schedule = ("" if cfg.lr_schedule == "constant" else f" {cfg.lr_schedule}") + (f" warmup {cfg.warmup}" if cfg.warmup else "")
        data = cfg.dataset if cfg.n_train is None else f"{cfg.n_train} examples of {cfg.dataset}"
        data += "" if cfg.n_classes is None else f" ({cfg.n_classes} classes)"
        size = [f"{name} {value}" for name, value in (("width", cfg.width), ("depth", cfg.depth)) if value is not None]
        model = cfg.model + (f" ({', '.join(size)})" if size else "")
        return f"{model} on {data}, {cfg.loss}, {cfg.optimizer} lr {cfg.lr:g}{schedule}, steps {cfg.start}-{cfg.n_steps}"

    def dataset(self, train: bool) -> Dataset:
        """The train / test set of the config, limited to its first `n_classes` classes"""
        ds = DATASETS[self.cfg.dataset](train=train)
        if self.cfg.n_classes is not None:
            ds.limit_classes(self.cfg.n_classes)
        return ds

    @cached_property
    def train_ds(self) -> Dataset:
        ds = self.dataset(train=True)
        if self.cfg.n_train is not None:
            ds.take(self.cfg.n_train, seed=self.cfg.data_seed)
        return ds.to(self.device)

    @cached_property
    def test_ds(self) -> Dataset:
        return self.dataset(train=False).to(self.device)

    @property
    def substeps(self) -> int:
        """Optimizer steps per step of the config"""
        return {"centralflow": CentralFlowState.SUBSTEPS, "fastflow": FastFlowState.SUBSTEPS}.get(self.cfg.optimizer, 1)

    @property
    def eig_limit(self) -> float | None:
        """Top of the eigenvalue plots: twice the stability threshold at the largest lr (not for Adam's per-element step sizes)"""
        return None if self.cfg.optimizer == "adam" else 2 * self.init_state.stability_threshold / self.cfg.lr

    @property
    def smooth_plots(self) -> bool:
        """Whether the plots EMA-smooth the lines in step time (not for a full-batch flow, which does not oscillate)"""
        return "flow" not in self.cfg.optimizer or self.cfg.batch_size < len(self.train_ds)

    @property
    def steps(self) -> tuple[int, int]:
        """(start, n_steps) of the training in optimizer steps"""
        return self.cfg.start * self.substeps, (self.cfg.n_steps - self.cfg.start) * self.substeps

    @cached_property
    def loader(self) -> Loader:
        return Loader(self.train_ds, self.cfg.batch_size, seed=self.cfg.data_seed, device=self.device, repeat=self.substeps, augment=self.cfg.augment)

    @cached_property
    def test_loader(self) -> Loader:
        return Loader(self.test_ds, batch_size=256, device=self.device)

    @cached_property
    def model(self) -> torch.nn.Module:
        torch.manual_seed(self.cfg.init_seed)
        size = {"width": self.cfg.width, "blocks" if self.cfg.model == "cnn" else "depth": self.cfg.depth}
        size = {name: value for name, value in size.items() if value is not None}
        return MODELS[self.cfg.model](self.train_ds.in_shape, self.train_ds.out_dim, **size).to(self.device)

    @cached_property
    def init_state(self) -> OptimState:
        """The initial state of `model` with the config's optimizer and lr schedule"""
        cfg = self.cfg
        if cfg.lr is None:
            raise click.UsageError(f"no learning rate in {self.dir / 'config.json'}: run experiments/tune_lr.py first")
        schedule = LRSchedule(cfg.lr, kind=cfg.lr_schedule, warmup=cfg.warmup * self.substeps, n_steps=cfg.n_steps * self.substeps)
        params = {k: p.detach().clone() for k, p in self.model.named_parameters()}
        optimizers = {
            "adam": AdamState, "momentum": MomentumState,
            "centralflow": CentralFlowState, "fastflow": FastFlowState, "sgd": SGDState,
        }
        return optimizers[cfg.optimizer](params=params, lr=schedule, wd=cfg.weight_decay, **self._compile_kwargs(optimizers[cfg.optimizer]))

    def _compile_kwargs(self, state_type: type[OptimState]) -> dict[str, bool]:
        """`compile` for the states that compile their own derivatives"""
        return {"compile": self.compile} if any(f.name == "compile" for f in fields(state_type)) else {}

    @cached_property
    def objective(self) -> Objective:
        return Objective(model=self.model, loss_fn=LOSSES[self.cfg.loss], bf16=self.cfg.dtype == "bf16")

    @cached_property
    def magic(self) -> Magic:
        return Magic(objective=self.objective, loader=self.loader, compile=self.compile)

    @cached_property
    def start_state(self) -> OptimState:
        """The state at step cfg.start: `init_state` trained on all the data (saved in DIR/full_model/start.pt)."""
        if self.cfg.start == 0:
            return self.init_state
        path = self.dir / "full_model" / "start.pt"
        if self.state_exists(path):
            return self.load_state(path)
        click.echo(f"training the base model to step {self.cfg.start}")
        state = self.magic.train(self.init_state, n_steps=self.steps[0])
        self.save_state(path, state, self.steps[0])
        return state

    @cached_property
    def bucket_fs(self):
        import gcsfs
        return gcsfs.GCSFileSystem()

    def bucket_path(self, path: Path) -> str:
        """`path` in the config's bucket: the same path from the repo"""
        return f"{self.cfg.bucket}/{path.resolve().relative_to(REPO)}"

    def state_exists(self, path: Path) -> bool:
        return path.exists() if self.cfg.bucket is None else self.bucket_fs.exists(self.bucket_path(path))

    def save_state(self, path: Path, state: OptimState, step: int, **extra):
        """Save {"step", "state", **extra} to `path` (in the config's bucket, if any); the saved step is the config's"""
        saved = {"step": step // self.substeps, "state": asdict(state.apply(lambda t: t.detach().cpu())), **extra}
        if self.cfg.bucket is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, path)
        else:
            buffer = io.BytesIO()
            torch.save(saved, buffer)
            self.bucket_fs.pipe_file(self.bucket_path(path), buffer.getvalue())

    def load_saved(self, path: Path) -> dict:
        """What `save_state` saved to `path`, with its step as an optimizer step"""
        file = path if self.cfg.bucket is None else io.BytesIO(self.bucket_fs.cat_file(self.bucket_path(path)))
        saved = torch.load(file, weights_only=True)
        return saved | {"step": saved["step"] * self.substeps}

    def build_state(self, saved: dict) -> OptimState:
        """The state saved as `asdict(state)`, with the config's lr schedule (the saved one counts the substeps of its run)"""
        return type(self.init_state)(**saved | {"lr": self.init_state.lr} | self._compile_kwargs(type(self.init_state)))

    def load_state(self, path: Path) -> OptimState:
        return self.build_state(self.load_saved(path)["state"])

    def checkpoints(self) -> dict[int, Path]:
        """The optimizer steps strictly inside the training with a saved state (DIR/full_model/checkpoints, named by config step), in order"""
        start, n_steps = self.steps
        ckpt_dir = self.dir / "full_model" / "checkpoints"
        names = ckpt_dir.glob("*.pt") if self.cfg.bucket is None else self.bucket_fs.glob(f"{self.bucket_path(ckpt_dir)}/*.pt")
        steps = sorted(int(Path(name).stem) for name in names)
        return {step * self.substeps: ckpt_dir / f"{step}.pt" for step in steps if start < step * self.substeps < start + n_steps}


exp_dir = click.argument("exp_dir", type=click.Path(path_type=Path, file_okay=False))
device_option = click.option("--device", type=str, default="cpu", show_default=True)
compile_option = click.option("--compile/--no-compile", default=False, help="torch.compile the model forward of the training passes and the second backward of magic (central flow: its derivatives)")
show_option = click.option("--show/--no-show", default=True, help="show the plots")


@click.group(help=__doc__)
def main():
    pass


@main.command(help="Create the experiment DIR and save its settings to DIR/config.json.")
@exp_dir
@click.option("--dataset", type=click.Choice(list(DATASETS)), default="cifar10", show_default=True)
@click.option("--model", type=click.Choice(list(MODELS)), default="cnn", show_default=True)
@click.option("--loss", type=click.Choice(list(LOSSES)), default="ce", show_default=True)
@click.option("--width", type=int, default=None, help="of the model (mlp: hidden, simple_cnn / cnn: channels of the 1st conv / stage, vit: embedding; default: 256 / 32 / 16 / 64)")
@click.option("--depth", type=int, default=None, help="of the model (mlp: hidden layers, cnn: blocks per stage, vit: blocks; default: 2 / 3 / 3; simple_cnn: none)")
@click.option("--init-seed", type=int, default=0, show_default=True)
@click.option("--data-seed", type=int, default=0, show_default=True, help="seed of the batch order (and of the --n-train subset)")
@click.option("--n-train", type=int, default=None, help="train on a random subset of this many examples (default: all)")
@click.option("--n-classes", type=int, default=None, help="keep only the first this many classes, train and test (default: all)")
@click.option("--augment/--no-augment", default=False, help="random crop (4 pixels of padding) + horizontal flip of the training batches, the same at every replay of a step (cifar10 only)")
@click.option("--batch-size", type=int, default=128, show_default=True)
@click.option("--optimizer", type=click.Choice(["sgd", "momentum", "adam", "centralflow", "fastflow"]), default="sgd", show_default=True, help="centralflow: the central flow of GD with learning rate lr (logs its own top eigenvalues); staggeredflow: the central flow by finite differences of gradients on tracked eigenvectors (one power iteration per step), the first eigenvalue capped at 2 / lr, the second at 1.9 / lr, the third at 1.8 / lr and so on, one more eigenvector tracked each time the last one reaches its cap; fastflow: the same with every eigenvalue capped at 2 / lr and probes at the oscillation's scale, no solve")
@click.option("--lr", type=float, default=None, help="learning rate (default: set by experiments/tune_lr.py)")
@click.option("--lr-schedule", type=click.Choice(LR_SCHEDULES), default="constant", show_default=True, help=f"cosine: from lr to {LRSchedule.FINAL_FRACTION:g} lr at n_steps")
@click.option("--warmup", type=int, default=0, show_default=True, help="linear warmup of the lr over this many steps")
@click.option("--weight-decay", type=float, default=0.0, show_default=True)
@click.option("--n-steps", type=int, default=400, show_default=True)
@click.option("--start", type=int, default=0, show_default=True, help="perturb / differentiate the training weights from this step on (trained on all the data before)")
@click.option("--dtype", type=click.Choice(DTYPES), default="fp32", show_default=True, help="bf16: fp32 states, model forward in bfloat16; tf32: TF32 convolutions and matmuls on the GPU (fp32: exact ones)")
@click.option("--bucket", type=str, default=None, help="Cloud Storage bucket (and folder, e.g. my-bucket/me) to store the saved states in (start.pt, final.pt, checkpoints), at the same path from the repo; metrics and plots stay in DIR (default: everything in DIR)")
def new(exp_dir: Path, **kwargs):
    cfg = ExperimentConfig(**kwargs)
    if cfg.augment and cfg.dataset != "cifar10":
        raise click.UsageError("--augment is only for cifar10")
    path = exp_dir / "config.json"
    if path.exists():
        raise click.UsageError(f"{path} exists")
    exp_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2))
    click.echo(f"saved {path}" + ("" if cfg.lr else " (no lr: run experiments/tune_lr.py)"))


@main.command(help="Train the full model on all the data from step `start`, with the logs (see `magic.TrainLog`), into DIR/full_model: "
              "final.pt, metrics.pt and metrics.png, rewritten at every checkpoint. A killed run continues from its last checkpoint (--checkpoint-every); "
              "a finished one is skipped unless --force.")
@exp_dir
@device_option
@compile_option
@click.option("--force/--no-force", default=False, help="train again from step `start`, overwriting the full model")
@click.option("--num-top-eigs", type=int, default=0, show_default=True, help="log this many top Hessian eigenvalues")
@click.option("--num-neg-eigs", type=int, default=0, show_default=True, help="log this many most negative Hessian eigenvalues")
@click.option("--eig-every", type=int, default=10, show_default=True, help="log the eigenvalues and curvature every this many steps")
@click.option("--curvature/--no-curvature", default=False, help="log ||Hv|| / ||v|| and v^T H v / v^T v of the batch Hessian along the gradient, the tangent (if --tangent) and params - EMA (one HVP each)")
@click.option("--tangent/--no-tangent", default=False, help="log the norm of ds_t/ds_0 v for a random v (forward-mode AD through the training)")
@click.option("--eval-every", type=int, default=100, show_default=True, help="log the test loss and metrics every this many steps of the config (0: never)")
@click.option("--n-test", type=int, default=0, show_default=True, help="test examples (a fresh random subset at each eval, the whole test set at the last step) the test loss is logged on (0: always the whole test set)")
@click.option("--ema-decay", type=float, default=0.9, show_default=True, help="also log the test loss and metrics of the EMA of the params with this decay, the direction params - EMA of --curvature (0: don't; centralflow: only with --curvature)")
@click.option("--checkpoint-every", type=int, default=0, show_default=True, help="save the state every this many steps (0: only the final one): a killed train continues from the last one, and magic replays only between them")
@show_option
def train(exp_dir, device, compile, force, num_top_eigs, num_neg_eigs, eig_every, curvature, tangent, eval_every, n_test, ema_decay, checkpoint_every, show):
    exp = Experiment(exp_dir, device, compile)
    full_dir = exp_dir / "full_model"
    full_dir.mkdir(parents=True, exist_ok=True)
    start, n_steps = exp.steps
    logger = Logger(exp.name, step_scale=exp.substeps, smooth=exp.smooth_plots, eig_limit=exp.eig_limit)
    if force and exp.cfg.bucket is None:  # (in a bucket nothing is deleted: the states are overwritten)
        shutil.rmtree(full_dir / "checkpoints", ignore_errors=True)
        (full_dir / "final.pt").unlink(missing_ok=True)
    if not force and exp.state_exists(full_dir / "final.pt"):
        saved = exp.load_saved(full_dir / "final.pt")
        if saved["step"] == start + n_steps:
            click.echo(f"{full_dir / 'final.pt'} exists (--force to retrain)")
            return
        state, first, carry = exp.build_state(saved["state"]), saved["step"], to_device(saved["log"], exp.device)
        logger.restore(torch.load(full_dir / "metrics.pt", weights_only=True))
        click.echo(f"continuing from step {first} ({full_dir / 'final.pt'})")
    else:
        state, first, carry = exp.start_state, start, {}
    if exp.cfg.optimizer == "centralflow" and not curvature:  # the flow does not oscillate: its EMA only lags behind
        ema_decay = 0
    train_log = TrainLog(
        magic=exp.magic, logger=logger, test_loader=exp.test_loader,
        n_top_eigs=num_top_eigs, n_neg_eigs=num_neg_eigs, eig_every=eig_every, curvature=curvature, tangent=tangent,
        eval_every=eval_every * exp.substeps, n_test=min(n_test, len(exp.test_ds)) or None, ema_decay=ema_decay, carry=carry,
    )
    for t, state in train_log.train.trace(state, n_steps=start + n_steps - first, start=first):
        last = t == start + n_steps
        every = lambda interval: interval and t > first and (t - start) % (interval * exp.substeps) == 0
        if every(checkpoint_every) and not last:
            exp.save_state(full_dir / "checkpoints" / f"{t // exp.substeps}.pt", state, t)
        if last or every(checkpoint_every):
            exp.save_state(full_dir / "final.pt", state, t, log=to_device(train_log.carry, "cpu"))
            logger.finish(full_dir / "metrics.pt")
    logger.finish(full_dir / "metrics.pt")  # (with the logs of the last state)
    click.echo(f"saved {full_dir / 'final.pt'} and {full_dir / 'metrics.png'}")
    if show:
        plt.show()
    plt.close("all")


@main.command(help="Train --n-subsets models with the training weights perturbed from step `start` on, into DIR/retrained: dropping a "
              "random --alpha fraction of the data (--kind drop), or adding N(0, alpha) to every weight (--kind randn; same ||w - 1|| as drop). "
              "A model whose dir exists is skipped (trained, or being trained by another process: several processes can share the work); "
              "delete the dir of a killed one to train it again.")
@exp_dir
@device_option
@compile_option
@click.option("--kind", type=click.Choice(["drop", "randn"]), default="randn", show_default=True)
@click.option("--alpha", "alphas", type=float, multiple=True, default=[0.05], show_default=True, help="size of the perturbation (repeatable)")
@click.option("--n-subsets", type=int, default=10, show_default=True, help="perturbed models per alpha (indices 0, ..., n-1)")
@click.option("--ema-decay", type=float, default=0.9, show_default=True, help="decay of the EMA of the params saved with each model (like `train`)")
def retrain(exp_dir, device, compile, kind, alphas, n_subsets, ema_decay):
    exp = Experiment(exp_dir, device, compile)
    start, n_steps = exp.steps
    for alpha in alphas:
        for index in range(n_subsets):
            run_dir = exp_dir / "retrained" / f"{kind}_{alpha:g}_{index}"
            try:
                run_dir.mkdir(parents=True)  # (atomic: claims the model)
            except FileExistsError:
                if not exp.state_exists(run_dir / "final.pt"):
                    click.echo(f"skipping {run_dir}: no final.pt (being trained, or killed: delete it to train it again)")
                continue
            weights = exp.train_ds.weights(kind, alpha, index=index)
            torch.save({"weights": weights, "kind": kind, "alpha": alpha}, run_dir / "perturbation.pt")
            click.echo(f"training {run_dir}")
            ema = None
            for _, final, *_ in exp.magic.train.trace(exp.start_state, n_steps=n_steps, start=start, weights=weights):
                ema = final.params if ema is None else {k: p + ema_decay * (ema[k] - p) for k, p in final.params.items()}
            exp.save_state(run_dir / "final.pt", final, start + n_steps, log={"ema": to_device(ema, "cpu")})


def plot_examples(exp: Experiment, subset_dir: Path, k: int = 5):
    """Plot the eval set of `subset_dir` (test images) and the `k` training images with the lowest and highest df/dw
    (upweighting / dropping them lowers f the most), to subset_dir/examples.png; only for image datasets."""
    train_ds, test_ds = exp.train_ds, exp.test_ds
    if not isinstance(train_ds, Images):
        return
    lin = torch.load(subset_dir / "linearization.pt", weights_only=True)
    output, d_weights = lin["output"], lin["d_weights"]
    order = d_weights.argsort()
    rows = [("eval set (test examples)", test_ds, lin["indices"]),
            (f"most helpful training examples (lowest df/dw: upweighting lowers f)", train_ds, order[:k]),
            (f"most harmful training examples (highest df/dw: dropping lowers f)", train_ds, order[-k:].flip(0))]
    ncols = max(len(idx) for _, _, idx in rows)
    fig = plt.figure(figsize=(1.6 * ncols, 2.3 * len(rows)), layout="constrained")
    for (title, ds, idx), sub in zip(rows, fig.subfigures(len(rows), 1)):
        sub.suptitle(title, x=0.01, ha="left", fontsize=9)
        axes = sub.subplots(1, ncols, squeeze=False)[0]
        for ax in axes:
            ax.axis("off")
        for ax, i in zip(axes, idx.tolist()):
            img = ds.X[ds.ids[i]].permute(1, 2, 0).numpy()
            ax.imshow(img.squeeze(-1) if img.shape[-1] == 1 else img, cmap="gray" if img.shape[-1] == 1 else None)
            label = f"{ds.classes[ds.labels[i]]} #{ds.ids[i].item()}"
            ax.set_title(label if ds is test_ds else f"{label}\n{d_weights[i].item():.3g}", fontsize=7)
    fig_title(fig, f"MAGIC df/dw, f = {output.item():.4f}; {exp.name}")
    fig.savefig(subset_dir / "examples.png", dpi=150)


@main.command(help="Compute df/dw (MAGIC) for the loss f of the trained full model (`train` first) on each eval set, "
              "for the training weights of the steps from `start` on. "
              "Saves to DIR/magic (linearization.pt per eval set; metrics.pt and "
              "plots of f(s_t), |df/ds_t| and |df/dw_t|; per eval set, examples.png: its images and the training images with the "
              "lowest / highest df/dw); existing eval sets are skipped. The backward goes from each checkpoint of `train` to the "
              "next, and a killed run continues from the last one it reached.")
@exp_dir
@device_option
@compile_option
@click.option("--n-test", type=int, default=1, show_default=True, help="test examples in each eval set (a fixed random subset): f is their mean loss")
@click.option("--n-subsets", type=int, default=1, show_default=True, help="eval sets (indices 0, ..., n-1)")
@click.option("--passes", type=int, default=2, show_default=True, help="re-trainings to reconstruct the states between two checkpoints in reverse (memory: passes * steps^(1/passes) states)")
@show_option
def magic(exp_dir, device, compile, n_test, n_subsets, passes, show):
    exp = Experiment(exp_dir, device, compile)
    start, n_steps = exp.steps
    final_path = exp_dir / "full_model" / "final.pt"
    saved = exp.load_saved(final_path) if exp.state_exists(final_path) else None
    if saved is None or saved["step"] < start + n_steps:
        raise click.UsageError(f"no trained model {final_path}: run `python main.py train` first")
    magic_dir = exp_dir / "magic"
    dirs = {i: magic_dir / f"{n_test}_examples_{i}" for i in range(n_subsets)}  # index -> dir
    todo = {i: d for i, d in dirs.items() if not (d / "linearization.pt").exists()}
    if todo:
        indices = [exp.test_ds.subset(n_test, index=i) for i in todo]  # the test examples of each eval set
        click.echo(f"backpropagating {len(todo)} eval sets")
        logger = Logger(f"MAGIC: df/ds_t and df/dw_t; {exp.name}", smooth=False, step_scale=exp.substeps)
        eval_sets = [exp.test_ds.examples(idx) for idx in indices]
        final = exp.build_state(saved["state"])
        outputs, f_grads = exp.objective.eval_grads(to_device(final.params, exp.device), eval_sets)  # f(s_T) [#fns]
        d_state = final.cotangent(f_grads)  # df/ds_T
        d_weights = torch.zeros(len(todo), len(exp.train_ds))  # df/dw [#fns, N]
        checkpoints = exp.checkpoints()
        bounds = [start, *checkpoints, start + n_steps]
        resume_path, names = magic_dir / "resume.pt", [d.name for d in todo.values()]
        if resume_path.exists() and (resume := torch.load(resume_path, weights_only=True))["eval_sets"] == names:
            click.echo(f"continuing from step {resume['step']} ({resume_path})")
            d_state, d_weights = d_state.unflatten(resume["d_state"]), resume["d_weights"]
            bounds = [t for t in bounds if t <= resume["step"]]
            logger.restore(torch.load(magic_dir / "metrics.pt", weights_only=True))
        for seg_start, seg_stop in reversed(list(zip(bounds, bounds[1:]))):
            init_state = exp.load_state(checkpoints[seg_start]) if seg_start in checkpoints else exp.start_state
            d_state, seg_d_weights = exp.magic.backprop(
                init_state, d_state, n_steps=seg_stop - seg_start, start=seg_start, passes=passes, log=logger, eval_sets=eval_sets
            )
            d_weights += seg_d_weights.cpu()
            magic_dir.mkdir(parents=True, exist_ok=True)
            logger.finish(magic_dir / "metrics.pt")
            torch.save({"step": seg_start, "eval_sets": names, "d_state": [d.cpu() for d in d_state], "d_weights": d_weights}, resume_path)
        for (i, d), idx, output, fn_d_weights in zip(todo.items(), indices, outputs.cpu(), d_weights):
            d.mkdir(parents=True, exist_ok=True)
            torch.save({"indices": idx, "output": output, "d_weights": fn_d_weights}, d / "linearization.pt")
            click.echo(f"  {n_test} examples #{i}: f = {output:.4f}")
        resume_path.unlink()
    for d in dirs.values():
        plot_examples(exp, d)
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
