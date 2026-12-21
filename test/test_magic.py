from dataclasses import asdict, replace

import pytest
import torch
from torch.func import functional_call

from src.data import Dataset, Loader, Majority
from src.objective import cross_entropy, Objective
from src.lobpcg import hessian_eigs
from src.magic import Magic, TrainLog
from src.models import MLP, Linear, ResNet, SimpleCNN, ViT
from src.optimizers import AdamState, EdgeFlowState, LRSchedule, MomentumFlowState, ProbeFlowState, SGDMomentumState, SGDState, StaggeredFlowState
from src.second_order import CentralFlowState, NewtonState, SharpnessState
from src.logging import Logger, l2_norm


def setup(optimizer: str, **kwargs):
    """Tiny majority task (float64 if the `float64` fixture is used) and an initial state."""
    train_ds, test_ds = Majority(True, size=64, dim=8), Majority(False, size=64, dim=8)
    torch.manual_seed(0)
    model = MLP((8,), 2, width=16, depth=1).to(torch.get_default_dtype())
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    if optimizer == "sgd":
        state = SGDState(params=params, lr=LRSchedule(0.1), wd=0.01)
    elif optimizer == "momentum":
        state = SGDMomentumState(params=params, lr=LRSchedule(0.1), wd=0.01)
    elif optimizer == "sharpness":
        state = SharpnessState(params=params, lr=LRSchedule(1.0), wd=0.01)
    elif optimizer == "staggeredflow":
        state = StaggeredFlowState(params=params, lr=LRSchedule(1.0), wd=0.01)
    elif optimizer == "edgeflow":
        state = EdgeFlowState(params=params, lr=LRSchedule(1.0), wd=0.01)
    elif optimizer == "momentumflow":
        state = MomentumFlowState(params=params, lr=LRSchedule(1.0), wd=0.01)
    elif optimizer == "probeflow":
        state = ProbeFlowState(params=params, lr=LRSchedule(1.0), wd=0.01)
    elif optimizer == "centralflow":  # 4 warm-start vectors: several critical eigenvalues found at the first step (not one per step)
        eigvecs = {k: torch.randn(4, *p.shape, generator=torch.Generator().manual_seed(0), dtype=p.dtype) for k, p in params.items()}
        state = CentralFlowState(params=params, lr=LRSchedule(1.0), wd=0.01, eigvecs=eigvecs)
    elif optimizer == "newton":  # rtol: the implicit backward is compared with the unrolled one (equal up to it)
        state = NewtonState(params=params, lr=LRSchedule(1.0), wd=0.01, damping=1.0, rtol=1e-10)
    else:
        state = AdamState(params=params, lr=LRSchedule(0.01), wd=0.01)
    magic = Magic(objective=Objective(model=model, loss_fn=cross_entropy), loader=Loader(train_ds, batch_size=8, seed=3), **kwargs)
    return magic, train_ds, Loader(test_ds, batch_size=7), state  # eval sets of several batches


def backprop(magic, state, n_steps, eval_sets, **kwargs):
    """(f(s_T), df/dw) of the training of `n_steps` steps from `state`"""
    final = magic.train(state, n_steps=n_steps, pbar=False)
    outputs, f_grads = magic.objective.eval_grads(final.params, eval_sets)
    return outputs, magic.backprop(state, final.cotangent(f_grads), n_steps=n_steps, **kwargs)[1]


def weighted_loss(magic, X, Y):
    """The `forward_fn` of a batch: (params, example weights) -> (loss, logits)"""
    def forward_fn(params, w):
        logits = functional_call(magic.objective.model, params, (X,))
        return (w * cross_entropy(logits, Y)).mean(), logits

    return forward_fn


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize("n_steps", [1, 4, 11, 27])  # n_steps^(1/passes) exact, and not (uneven last chunk)
def test_replay_reconstructs_training(n_steps, passes):
    magic, _, _, state = setup("momentum")
    forward = [s.apply(lambda t: t.clone()) for _, s, *_ in magic.train.trace(state, n_steps=n_steps)]  # (with the final state)
    replayed = list(magic.replay(state, n_steps=n_steps, passes=passes))
    assert len(replayed) == n_steps + 1
    for a, b in zip(reversed(forward), replayed):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


@pytest.mark.parametrize("optimizer", ["staggeredflow", "edgeflow", "probeflow"])
def test_vmapped_points_match_one_at_a_time(optimizer, float64, monkeypatch):
    """`VMAPPED` changes neither the trained state nor MAGIC's df/dw"""
    magic, _, test_loader, state = setup(optimizer)
    eval_sets = [test_loader.dataset.examples(torch.arange(10))]
    results = []
    for vmapped in (False, True):
        monkeypatch.setattr(type(state), "VMAPPED", vmapped)
        results.append((magic.train(state, n_steps=5, pbar=False), backprop(magic, state, 5, eval_sets)[1]))
    finals, d_weights = zip(*results)
    for one_at_a_time, vmapped in zip(*finals):
        torch.testing.assert_close(one_at_a_time, vmapped)
    torch.testing.assert_close(*d_weights)


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "adam", "sharpness", "staggeredflow", "edgeflow", "probeflow", "momentumflow"])
def test_magic_matches_autograd_through_training(optimizer, float64, monkeypatch):
    """MAGIC's df/dw must equal autograd through the whole unrolled training (for the sharpness step: through the
    Rayleigh quotient of the detached eigenvector, the same expression)."""
    magic, train_ds, test_loader, state = setup(optimizer)
    n_steps, eval_sets = 11, [torch.arange(10), torch.arange(20, 50)]
    monkeypatch.setattr(EdgeFlowState, "EIG_ENTRY", 0.4)  # (the eigvecs join early)
    if optimizer in ("staggeredflow", "edgeflow", "probeflow", "momentumflow"):  # above the edge: the oscillation is on for some steps
        X, Y, _ = magic.loader.get_batch(0)
        sharpness = hessian_eigs(magic.objective.hvp_fn(state.params, X, Y), {k: u[0] for k, u in state.eigvecs.items()}, batched=False, rtol=1e-8)[0]
        state = replace(state, lr=LRSchedule(2.5 / sharpness.item()))
        states = [s for _, s, *_ in magic.train.trace(state, n_steps=n_steps, pbar=False)]
        oscillation = [s.stats["oscillation/1"].item() for s in states[1:]]
        assert max(oscillation) > 1e-2 and (optimizer == "edgeflow" or min(oscillation) == 0), oscillation
        assert optimizer != "edgeflow" or states[-1].n_eigs > states[n_steps // 2].n_eigs > 1  # eigvecs in the covariance
    outputs, d_weights = backprop(magic, state, n_steps, [test_loader.dataset.examples(idx) for idx in eval_sets])

    w = torch.ones(len(train_ds), requires_grad=True)
    s = state.apply(lambda t: t.clone().requires_grad_())
    for t in range(n_steps):
        X, Y, idx = magic.loader.get_batch(t)
        s = s.step(t, weighted_loss(magic, X, Y), w[idx], create_graph=True)[0]
    for k, idx in enumerate(eval_sets):
        X, Y = test_loader.dataset.examples(idx)
        f = cross_entropy(functional_call(magic.objective.model, s.params, (X,)), Y).mean()
        (expected,) = torch.autograd.grad(f, w, retain_graph=True)
        torch.testing.assert_close(outputs[k], f.detach())
        torch.testing.assert_close(d_weights[k], expected)


def test_centralflow_magic_matches_finite_differences(float64, monkeypatch):
    """MAGIC through central flow steps on the edge of stability (the SDCP solution and the critical eigenvectors
    differentiated implicitly) against a central finite difference of the training in the example weights (rtol 1e-4: the
    eigensolver's 1e-8 error, amplified by 1 / 2 eps)."""
    monkeypatch.setattr(CentralFlowState, "EIG_RTOL", 1e-8)
    monkeypatch.setattr(CentralFlowState, "VJP_RTOL", 1e-8)
    magic, train_ds, test_loader, state = setup("centralflow")
    X, Y, _ = magic.loader.get_batch(0)
    sharpness = hessian_eigs(magic.objective.hvp_fn(state.params, X, Y), state.eigvecs, rtol=1e-8)[0][0]
    state = replace(state, lr=LRSchedule(6 / sharpness.item()))  # starts well above the edge 2 / lr: several critical eigenvalues
    n_steps, eval_sets = 6, [test_loader.dataset.examples(idx) for idx in (torch.arange(10), torch.arange(20, 50))]
    states = [s for _, s, *_ in magic.train.trace(state, n_steps=n_steps, pbar=False)]
    n_critical = [int(s.stats["n_critical"]) for s in states[1:]]
    assert min(n_critical) == 0 and max(n_critical) >= 3, n_critical  # below the edge too
    d_state = states[-1].cotangent(magic.objective.eval_grads(states[-1].params, eval_sets)[1])
    _, d_weights = magic.backprop(state, d_state, n_steps=n_steps, passes=1)

    direction, eps = torch.randn(len(train_ds), generator=torch.Generator().manual_seed(0)), 1e-4
    finals = [magic.train(state, n_steps=n_steps, weights=1 + sign * eps * direction, pbar=False) for sign in (1, -1)]
    finite_diff = torch.stack([magic.objective.forward(finals[0].params, *e)[0] - magic.objective.forward(finals[1].params, *e)[0] for e in eval_sets]) / (2 * eps)
    torch.testing.assert_close(d_weights @ direction, finite_diff, rtol=1e-4, atol=0)


def test_centralflow_stateful_step_matches_func(float64, monkeypatch):
    """A central flow step with the third derivatives by stateful autograd gives the state of the torch.func one."""
    magic, _, _, state = setup("centralflow")
    X, Y, _ = magic.loader.get_batch(0)
    sharpness = hessian_eigs(magic.objective.hvp_fn(state.params, X, Y), state.eigvecs, rtol=1e-8)[0][0]
    state = replace(state, lr=LRSchedule(6 / sharpness.item())).apply(lambda p: p.detach().requires_grad_())
    forward_fn, weights = lambda p, w: magic.objective.forward(p, X, Y, w), torch.ones(len(X))
    func = state.step(0, forward_fn, weights)[0]
    monkeypatch.setattr(CentralFlowState, "STATEFUL", True)
    stateful = state.step(0, forward_fn, weights)[0]
    assert int(func.stats["n_critical"]) >= 3
    for name in ("params", "curvatures", "curvature_grads"):
        torch.testing.assert_close(getattr(func, name), getattr(stateful, name), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("optimizer", ["momentum", "adam"])
def test_lr_schedule(optimizer, float64):
    """A warmup + cosine lr schedule (in the state, so saved with it) is followed by train (so replay) and backprop
    alike: MAGIC matches autograd through the scheduled training."""
    magic, train_ds, test_loader, state = setup(optimizer)
    n_steps, lr = 5, state.lr.lr
    state = replace(state, lr=LRSchedule(lr, kind="cosine", warmup=2, n_steps=n_steps))
    lrs = [state.lr(t) for t in range(n_steps + 1)]
    assert lrs[0] == lr / 2 and lrs[1] == lrs[2] == lr and lr > lrs[3] > lrs[4] > lrs[5] == pytest.approx(LRSchedule.FINAL_FRACTION * lr)
    assert type(state)(**asdict(state)).lr == state.lr  # survives a save
    final = magic.train(state, n_steps=n_steps)
    outputs, d_weights = backprop(magic, state, n_steps, [test_loader.dataset.examples(torch.arange(10))])

    w = torch.ones(len(train_ds), requires_grad=True)
    s = state.apply(lambda t: t.clone().requires_grad_())
    for t in range(n_steps):
        X, Y, idx = magic.loader.get_batch(t)
        s = s.step(t, weighted_loss(magic, X, Y), w[idx], create_graph=True)[0]
    for a, b in zip(final, s):
        torch.testing.assert_close(a, b.detach())
    X, Y = test_loader.dataset.examples(torch.arange(10))
    f = cross_entropy(functional_call(magic.objective.model, s.params, (X,)), Y).mean()
    torch.testing.assert_close(d_weights[0], torch.autograd.grad(f, w)[0])


def test_train_yields_grads(float64):
    """`train.trace` yields (t, s_t, g_t, scalars_t) with g_t the gradient of batch t at s_t (None at the end), all detached."""
    magic, _, _, state = setup("sgd")
    for t, s, grads, scalars in magic.train.trace(state, n_steps=2):
        assert not any(p.requires_grad for p in s.params.values())
        if grads is None:
            assert t == 2 and not scalars
            continue
        X, Y, _ = magic.loader.get_batch(t)
        params = {k: p.clone().requires_grad_() for k, p in s.params.items()}
        expected = torch.autograd.grad(cross_entropy(functional_call(magic.objective.model, params, (X,)), Y).mean(), params)
        torch.testing.assert_close(grads, expected)


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "adam"])  # (not the second-order steps: duals through LOBPCG / MINRES are slow)
def test_tangent_matches_finite_differences(float64, optimizer):
    """The tangent logged by `TrainLog` (forward-mode AD through the loss gradient and the step, for any optimizer) has the norm of
    (s_t(s_0 + eps v) - s_t(s_0 - eps v)) / 2 eps, over all the state groups; with the eigenvalues and curvatures logged too."""
    magic, _, test_loader, state = setup(optimizer)
    if optimizer == "adam":  # a positive second moment: the finite differences perturb it in both directions (sqrt)
        state = replace(state, second_moment={k: torch.full_like(p, 1e-2) for k, p in state.params.items()})
    n_steps, eps = 6, 1e-6  # eigenvalues at steps 0, 2 and 4
    logger = Logger(name="test")
    train_log = TrainLog(magic=magic, logger=logger, test_loader=test_loader, tangent=True, n_top_eigs=2, eig_every=2, curvature=True, eval_every=0)
    train_log.train(state, n_steps=n_steps)
    g = torch.Generator().manual_seed(0)  # the same v as `TrainLog`
    v = [torch.randn(s.shape, generator=g, dtype=torch.float32).to(s.dtype) for s in state]
    v = [x / l2_norm(v) for x in v]

    def trajectory(sign):
        return [s for _, s, *_ in magic.train.trace(state.unflatten([s + sign * eps * x for s, x in zip(state, v)]), n_steps=n_steps, pbar=False)]

    expected = torch.stack([l2_norm((x - y) / (2 * eps) for x, y in zip(a, b)) for a, b in zip(trajectory(1), trajectory(-1))])
    logged = logger.metrics()
    torch.testing.assert_close(logged["tangent_norm"]["value"], expected, rtol=1e-5, atol=1e-8)
    for k in ("eig/1", "eig/2", "grad_hess/Hv", "grad_hess/vHv", "tangent_hess/Hv", "tangent_hess/vHv"):
        assert torch.isfinite(logged[k]["value"]).all(), k


def test_magic_does_not_modify_init_state():
    """On CPU `.to()` doesn't copy, so the replayed s_0 shares tensors with `init_state`."""
    magic, _, test_loader, state = setup("momentum")
    backprop(magic, state, 4, [test_loader.dataset.examples(torch.arange(10))])
    backprop(magic, state, 1, [test_loader.dataset.examples(torch.arange(10))])  # (replays `init_state` itself)
    assert not any(t.requires_grad for t in state)


@pytest.mark.parametrize("passes", [1, 2])
def test_backprop_in_segments(passes, float64):
    """Backpropagating from checkpoint to checkpoint (each segment from the d_state the next one returns) = in one go."""
    magic, _, test_loader, state = setup("momentum")
    eval_sets = [test_loader.dataset.examples(idx) for idx in (torch.arange(10), torch.arange(20, 50))]
    bounds = [0, 3, 4, 9]
    states = {0: state}
    for a, b in zip(bounds, bounds[1:]):
        states[b] = magic.train(states[a], n_steps=b - a, start=a, pbar=False)
    outputs, f_grads = magic.objective.eval_grads(states[9].params, eval_sets)
    d_state = states[9].cotangent(f_grads)
    whole_d_state, whole = magic.backprop(state, d_state, n_steps=9)
    d_weights = torch.zeros_like(whole)
    for a, b in reversed(list(zip(bounds, bounds[1:]))):
        d_state, segment_d_weights = magic.backprop(states[a], d_state, n_steps=b - a, start=a, passes=passes)
        d_weights += segment_d_weights
    torch.testing.assert_close(d_weights, whole)
    for a, b in zip(d_state, whole_d_state):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(outputs, backprop(magic, state, 9, eval_sets)[0])


@pytest.mark.parametrize("negative", [False, True])
def test_top_hessian_eigs_match_dense(negative, float64):
    """LOBPCG's top / most negative eigenvalues (HVPs = `hvp_fn`, double backward) against the dense Hessian."""
    magic, _, _, state = setup("sgd")
    X, Y, _ = magic.loader.get_batch(0)
    params = {k: p.clone().requires_grad_() for k, p in state.params.items()}
    sizes = [p.numel() for p in params.values()]
    g = torch.Generator().manual_seed(1)

    def loss(flat: torch.Tensor) -> torch.Tensor:
        unflat = {k: v.view_as(p) for (k, p), v in zip(params.items(), flat.split(sizes))}
        return cross_entropy(functional_call(magic.objective.model, unflat, (X,)), Y).mean()

    flat = torch.cat([p.detach().flatten() for p in params.values()])
    H = torch.func.hessian(loss)(flat)
    all_eigs = torch.linalg.eigvalsh(H)  # ascending
    expected = all_eigs[:3] if negative else all_eigs.flip(0)[:3]
    assert (expected < 0).all() if negative else (expected > 0).all()  # the Hessian is indefinite: both signs tested

    hvp_fn = magic.objective.hvp_fn(params, X, Y)  # V -> H V on batched params dicts
    start = {k: torch.randn(3, *p.shape, generator=g, dtype=p.dtype) for k, p in params.items()}
    eigvals, eigvecs, n_iter = hessian_eigs(hvp_fn, start, sign=-1 if negative else 1)
    eigvals, _, _ = hessian_eigs(hvp_fn, eigvecs, sign=-1 if negative else 1)  # warm-started, like the logging
    assert 0 < n_iter and sum(sizes) >= 12  # LOBPCG ran (no dense fallback)
    torch.testing.assert_close(eigvals, expected, rtol=5e-2, atol=0)


def test_datasets_independent_of_default_dtype():
    """Batches are in the default dtype at call time and the same (up to rounding) whatever the dtype at construction."""
    torch.set_default_dtype(torch.float64)
    ds = Majority(True, size=16, dim=8)
    X64, Y64 = ds.examples(torch.arange(16))
    torch.set_default_dtype(torch.float32)
    X32, Y32 = ds.examples(torch.arange(16))
    assert X64.dtype == torch.float64 and X32.dtype == torch.float32
    torch.testing.assert_close(X32.double(), X64, rtol=1e-6, atol=0)
    assert torch.equal(Y32, Y64) and torch.equal(Majority(True, size=16, dim=8).labels, ds.labels)


def test_loader_epochs():
    """Within an epoch the batches partition a permutation (no example twice), epochs differ, and a batch depends only
    on its step (not on the order of the calls or the Loader instance)."""
    ds = Majority(True, size=70, dim=4)
    loader, other = Loader(ds, batch_size=16, seed=5), Loader(ds, batch_size=16, seed=5)
    n_batches = 70 // 16
    idx = {t: loader.get_batch(t)[2] for t in [7, 3, 0, 1, 2, 4, 5, 6, 8]}  # 2+ epochs, out of order
    epoch0 = torch.cat([idx[t] for t in range(n_batches)])
    assert len(epoch0) == n_batches * 16 and len(set(epoch0.tolist())) == len(epoch0)
    assert not torch.equal(epoch0, torch.cat([idx[t] for t in range(n_batches, 2 * n_batches)]))
    assert all(torch.equal(idx[t], other.get_batch(t)[2]) for t in idx)
    assert not torch.equal(idx[0], Loader(ds, batch_size=16, seed=6).get_batch(0)[2])


def test_dataset_take():
    """`take` keeps a random subset as examples 0..n-1 that match the originals through `ids`."""
    full, ds = Majority(True, size=64, dim=8), Majority(True, size=64, dim=8)
    ds.take(16, seed=1)
    assert len(ds) == 16 and len(set(ds.ids.tolist())) == 16 and torch.equal(ds.ids, ds.ids.sort().values)
    X, Y = ds.examples(torch.arange(16))
    X_full, Y_full = full.examples(ds.ids)
    assert torch.equal(X, X_full) and torch.equal(Y, Y_full) and torch.equal(Y, ds.labels)


def test_momentum_matches_torch_optim():
    params = {"a": torch.randn(5), "b": torch.randn(3, 2)}
    state = SGDMomentumState(params=params, lr=LRSchedule(0.1), wd=0.01)
    torch_params = [p.clone().requires_grad_() for p in params.values()]
    opt = torch.optim.SGD(torch_params, lr=0.1, weight_decay=0.01, momentum=0.9)
    for t in range(3):
        grads = {k: torch.randn_like(p) for k, p in params.items()}
        state = state._update(t, grads)
        for p, g in zip(torch_params, grads.values()):
            p.grad = g
        opt.step()
    for ours, theirs in zip(state.params.values(), torch_params):
        torch.testing.assert_close(ours, theirs.detach())


def test_adam_matches_torch_optim(monkeypatch):
    monkeypatch.setattr(AdamState, "BETAS", (0.8, 0.99))
    params = {"a": torch.randn(5), "b": torch.randn(3, 2)}
    state = AdamState(params=params, lr=LRSchedule(0.1), wd=0.01)
    torch_params = [p.clone().requires_grad_() for p in params.values()]
    groups = [{"params": [p], "lr": 0.1 * p.numel() ** -0.5} for p in torch_params]  # the muP lrs
    opt = torch.optim.Adam(groups, weight_decay=0.01, betas=(0.8, 0.99))
    for t in range(3):
        grads = {k: torch.randn_like(p) for k, p in params.items()}
        state = state._update(t, grads)
        for p, g in zip(torch_params, grads.values()):
            p.grad = g
        opt.step()
    for ours, theirs in zip(state.params.values(), torch_params):
        torch.testing.assert_close(ours, theirs.detach())
    assert all(p.shape == v.shape for p, v in zip(state.params.values(), state.precond(2).values()))


class Noise(Dataset):
    """Random images with random labels, for testing the models."""

    def __init__(self, shape: tuple[int, ...], n: int = 16, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.X, self.labels = torch.randn(n, *shape, generator=g), torch.randint(3, (n,), generator=g)
        self.in_shape, self.out_dim = shape, 3

    def examples(self, idx):
        return self.X[idx], self.labels[idx]


@pytest.mark.parametrize("model_cls, kwargs", [(SimpleCNN, dict(width=4)), (ResNet, dict(width=4)), (ViT, dict(width=8, head_dim=4, depth=1))])
def test_models_support_logging_and_magic(model_cls, kwargs, tmp_path):
    """Double backward (through the loss and the step) and LOBPCG (needed for the logged metrics and MAGIC) work through the models."""
    train_ds, test_ds = Noise((3, 8, 8)), Noise((3, 8, 8), seed=1)
    torch.manual_seed(0)
    model = model_cls(train_ds.in_shape, train_ds.out_dim, **kwargs)
    state = SGDState(params={k: p.detach().clone() for k, p in model.named_parameters()}, lr=LRSchedule(0.1))
    logger = Logger(name="test")
    magic, test_loader = Magic(objective=Objective(model=model, loss_fn=cross_entropy), loader=Loader(train_ds, batch_size=4)), Loader(test_ds)
    TrainLog(magic=magic, logger=logger, test_loader=test_loader, eval_every=2, n_top_eigs=2, eig_every=2, tangent=True).train(state, n_steps=5)  # eigs at step 4
    eval_sets = [test_loader.dataset.examples(torch.arange(8))]
    final = magic.train(state, n_steps=3)
    d_state = final.cotangent(magic.objective.eval_grads(final.params, eval_sets)[1])
    _, d_weights = magic.backprop(state, d_state, n_steps=3, log=logger, eval_sets=eval_sets)
    logger.finish(tmp_path / "metrics.pt")
    metrics = torch.load(tmp_path / "metrics.pt", weights_only=True)
    assert all(torch.isfinite(m["value"]).all() for m in metrics.values())
    assert {"loss", "acc", "eig/1", "eig/2", "test_loss", "test_acc", "param_norm", "grad_norm", "tangent_norm",
            "f/0", "d_state/0", "d_weights/0"} <= set(metrics)
    assert d_weights.shape == (1, len(train_ds)) and torch.isfinite(d_weights).all() and (d_weights != 0).any()
    assert (tmp_path / "metrics.png").exists()


def test_mu_linear_init():
    """The effective weight sqrt(fan_out / fan_in) * w has the LeCun variance 1/fan_in, the raw w an O(1) spectral norm."""
    torch.manual_seed(0)
    for fan_in, fan_out in [(784, 64), (256, 256), (64, 1024)]:
        layer = Linear(fan_in, fan_out)
        torch.testing.assert_close((layer.mult * layer.weight).var().item(), 1 / fan_in, rtol=0.1, atol=0)
        spectral = torch.linalg.matrix_norm(layer.weight, 2)
        assert 0.5 < spectral < 5
    readout = Linear(256, 10, readout=True)
    torch.testing.assert_close((readout.mult * readout.weight).var().item(), 1 / 256**2, rtol=0.2, atol=0)




def test_edgeflow_exact_hvp(float64, monkeypatch):
    """With HVP the curvature is U^T H U of the autograd Hessian, and eigvecs still join the covariance."""
    monkeypatch.setattr(EdgeFlowState, "EIG_ENTRY", 0.4)
    monkeypatch.setattr(EdgeFlowState, "HVP", True)
    magic, _, _, state = setup("edgeflow")
    X, Y, _ = magic.loader.get_batch(0)
    hvp_fn = magic.objective.hvp_fn(state.params, X, Y)
    sharpness = hessian_eigs(hvp_fn, {k: u[0] for k, u in state.eigvecs.items()}, batched=False, rtol=1e-8)[0]
    state = replace(state, lr=LRSchedule(2.5 / sharpness.item()))
    states = [s for _, s, *_ in magic.train.trace(state, n_steps=8, pbar=False)]
    H_eigvec = hvp_fn({k: u[0] for k, u in state.eigvecs.items()})
    curvature = sum((u[0] * H_eigvec[name]).sum() for name, u in state.eigvecs.items())
    torch.testing.assert_close(states[1].stats["ritz_eigs/1"], curvature)
    assert states[-1].n_eigs > 2 and all(torch.isfinite(p).all() for p in states[-1].params.values())


def test_edgeflow_simplex(float64, monkeypatch):
    """With SIMPLEX the step takes k + 3 gradients and eigvecs still join the covariance."""
    for name, value in {"EIG_ENTRY": 0.4, "SIMPLEX": True, "UNIT_PROBES": True}.items():
        monkeypatch.setattr(EdgeFlowState, name, value)
    magic, _, _, state = setup("edgeflow")
    X, Y, _ = magic.loader.get_batch(0)
    sharpness = hessian_eigs(magic.objective.hvp_fn(state.params, X, Y), {k: u[0] for k, u in state.eigvecs.items()}, batched=False, rtol=1e-8)[0]
    state = replace(state, lr=LRSchedule(2.5 / sharpness.item()))
    states = [s for _, s, *_ in magic.train.trace(state, n_steps=8, pbar=False)]
    assert states[-1].n_eigs > 2 and all(torch.isfinite(p).all() for p in states[-1].params.values())
    assert len(states[-1]._points(8)) == states[-1].n_eigs + 2
    vertices, _ = states[-1]._simplex(8)
    torch.testing.assert_close(vertices.T @ vertices, torch.eye(states[-1].n_eigs - 1))
    torch.testing.assert_close(vertices.sum(0), torch.zeros(states[-1].n_eigs - 1), rtol=0, atol=1e-12)


@pytest.mark.parametrize("switches", [
    {"SIMPLEX": True, "SIMPLEX_PAIRED": True, "UNIT_PROBES": True}, {"SIMPLEX": True, "SIMPLEX_PAIRED": True, "SIMPLEX_HOLD": True, "UNIT_PROBES": True},
    {"HALF_PROBES": True},
])
def test_edgeflow_probe_variants(switches, float64, monkeypatch):
    """Opposite simplexes on consecutive steps and half-length probes: eigvecs still join the covariance."""
    for name, value in ({"EIG_ENTRY": 0.4} | switches).items():
        monkeypatch.setattr(EdgeFlowState, name, value)
    magic, _, _, state = setup("edgeflow")
    X, Y, _ = magic.loader.get_batch(0)
    sharpness = hessian_eigs(magic.objective.hvp_fn(state.params, X, Y), {k: u[0] for k, u in state.eigvecs.items()}, batched=False, rtol=1e-8)[0]
    state = replace(state, lr=LRSchedule(2.5 / sharpness.item()))
    states = [s for _, s, *_ in magic.train.trace(state, n_steps=12, pbar=False)]
    last = states[-1]
    assert last.n_eigs > 1 and all(torch.isfinite(p).all() for p in last.params.values())
    if "SIMPLEX" in switches:
        torch.testing.assert_close(last._simplex(13)[0], -last._simplex(12)[0])
        assert all(torch.allclose(u, v) for u, v in zip(states[3].eigvecs.values(), states[2].eigvecs.values()))  # held on the even step
        if "SIMPLEX_HOLD" in switches:
            torch.testing.assert_close(states[5].stats["ritz_eigs/1"], torch.linalg.eigvalsh(states[4].curvature["curvature"])[-1])  # step 4 acts on step 3's
            torch.testing.assert_close(states[5].stats["force_norm/step"], sum(f.square().sum() for f in states[4].held_force.values()).sqrt())
    else:
        assert len(last._points(12)) == 3 * last.n_eigs
