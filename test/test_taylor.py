import json
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from matplotlib.figure import Figure

pytest.importorskip("polytensors")

from experiments.taylor import taylor
from main import Experiment, ExperimentConfig, main
from src.magic import Magic
from src.taylor import TaylorMode, taylor_losses


def flat(tensors) -> torch.Tensor:
    return torch.cat([t.flatten() for t in tensors])


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "heun"])
def test_taylor_matches_finite_differences(optimizer):
    """The Taylor coefficients in eps of the state trained with the weights 1 + eps * direction, and of the example losses,
    are the finite differences of its retrainings"""
    cfg = ExperimentConfig(dataset="majority", model="mlp", width=16, optimizer=optimizer, lr=0.1, n_steps=5, batch_size=16, dtype="fp64")
    exp = Experiment(Path("unused"), cfg=cfg)
    direction = exp.train_ds.weights("randn", 1.0) - 1
    stepper = TaylorMode.zeros(exp.init_state, order=3)
    final = exp.magic.train(exp.init_state, n_steps=5, weights=TaylorMode.weights(direction, 3), stepper=stepper, pbar=False)

    h = 1e-2
    runs = {i: exp.magic.train(exp.init_state, n_steps=5, weights=1 + i * h * direction, pbar=False) for i in range(-2, 3)}
    s = {i: flat(run) for i, run in runs.items()}
    assert torch.allclose(flat(final), s[0], atol=1e-12)
    expected = [(s[1] - s[-1]) / (2 * h), (s[1] - 2 * s[0] + s[-1]) / (2 * h**2), (s[2] - 2 * s[1] + 2 * s[-1] - s[-2]) / (12 * h**3)]
    for coeffs, fd in zip(stepper.coeffs, expected):
        assert (flat(coeffs) - fd).norm() < 1e-4 * fd.norm()

    batch = [exp.test_ds.examples(torch.arange(20))]
    loss_coeffs = taylor_losses(exp.objective, final, stepper.coeffs, batch)  # [4, 20]
    losses = {i: exp.objective.example_losses(run.params, *batch[0])[0] for i, run in runs.items()}
    assert torch.allclose(loss_coeffs[0], losses[0], atol=1e-12)
    assert ((losses[1] - losses[-1]) / (2 * h) - loss_coeffs[1]).norm() < 1e-4 * loss_coeffs[1].norm()
    assert ((losses[1] - 2 * losses[0] + losses[-1]) / (2 * h**2) - loss_coeffs[2]).norm() < 1e-4 * loss_coeffs[2].norm()


def test_taylor_experiment(tmp_path, monkeypatch):
    """experiments/taylor.py: trains both models once, then plots a saved step and a lower order without training; for a small
    perturbation the expansion matches the retraining, better at order 2 than 1"""
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kwargs: Path(path).touch())
    args = ["new", str(tmp_path), "--dataset", "majority", "--model", "mlp", "--width", "16", "--n-steps", "12", "--batch-size", "32",
            "--optimizer", "momentum", "--lr", "0.05", "--start", "2", "--dtype", "fp64"]
    assert CliRunner().invoke(main, args, catch_exceptions=False).exit_code == 0
    kwargs = dict(alpha=0.01, n_test=5, n_subsets=20, show=False)
    results = taylor(tmp_path, order=3, checkpoint_every=4, **kwargs)
    run_dir = tmp_path / "taylor" / "randn_0.01_0"
    assert sorted(int(p.stem) for p in (run_dir / "retrained").glob("*.pt")) == [6, 10, 12]
    assert (run_dir / "step_12_5_examples.png").exists() and len(results["metrics"]) == 3
    errors = [max(abs(p - r) for p, r in zip(pred, results["real"])) for pred in results["preds"]]
    assert errors[1] < 0.1 * errors[0] and errors[0] < 0.1 * max(abs(r) for r in results["real"])

    monkeypatch.setattr(Magic, "train", None)  # (no more training)
    at_checkpoint = taylor(tmp_path, order=2, step=6, **kwargs)
    assert len(at_checkpoint["metrics"]) == 2 and at_checkpoint["real"] != results["real"]
    assert json.loads((run_dir / "step_6_5_examples.json").read_text())["step"] == 6
    assert taylor(tmp_path, order=2, **kwargs)["preds"] == results["preds"][:2]
