"""FastPredictor against upstream nnUNetPredictor, on CPU with tiny random networks.

The planned engine normally runs only on CUDA; ``Planned`` opens it up on the CPU
with a fixed memory budget so the chunking, fold and mirroring logic is checked
in CI without a GPU.
"""
# pyright: basic

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

from medmcp_nnunet.tools._nn import predictor as fp


class Planned(fp.FastPredictor):
    """FastPredictor that plans on the CPU against ``budget`` bytes."""

    budget = 10**12

    def _planned(self) -> bool:
        return True

    def _budget(self, reserve: int) -> int:
        return self.budget

    def _forward_reserve(self, n_in: int) -> int:
        return 0


def setup(pred: Any, net: torch.nn.Module, patch: tuple[int, ...], heads: int, mirror) -> Any:
    """Give a predictor just what the sliding window needs."""
    pred.network = net
    pred.configuration_manager = SimpleNamespace(patch_size=list(patch))
    pred.label_manager = SimpleNamespace(num_segmentation_heads=heads)
    pred.allowed_mirroring_axes = mirror
    pred.list_of_parameters = [net.state_dict()]
    return pred


def make(cls: type, net: torch.nn.Module, patch, heads: int, mirror=None, step=0.5) -> Any:
    """A CPU predictor of class ``cls`` around ``net``."""
    pred = cls(
        tile_step_size=step,
        use_gaussian=True,
        use_mirroring=mirror is not None,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        verbose=False,
        allow_tqdm=False,
    )
    return setup(pred, net, patch, heads, mirror)


@pytest.fixture(autouse=True)
def _reset_safety():
    fp._SAFETY.clear()
    yield
    fp._SAFETY.clear()


def net3d(heads: int = 3, seed: int = 0) -> torch.nn.Module:
    """A conv net whose output depends on context, so tile seams matter."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv3d(1, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv3d(4, heads, 3, padding=1),
    ).eval()


def net2d(heads: int = 3, seed: int = 0) -> torch.nn.Module:
    """2D counterpart of :func:`net3d`."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(4, heads, 3, padding=1),
    ).eval()


def image(*shape: int, seed: int = 1) -> torch.Tensor:
    """A random single-channel image."""
    torch.manual_seed(seed)
    return torch.randn(1, *shape)


def close(a: torch.Tensor, b: torch.Tensor) -> None:
    """fp16 accumulators: equal up to summation order."""
    assert a.shape == b.shape
    torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("mirror", [None, (0, 1, 2)])
def test_3d_full_and_chunked_match_upstream(mirror) -> None:
    """One chunk, many chunks, and upstream give the same logits."""
    net, img = net3d(), image(21, 26, 17)
    ref = make(nnUNetPredictor, net, (8, 8, 8), 3, mirror).predict_sliding_window_return_logits(img)
    full = make(Planned, net, (8, 8, 8), 3, mirror)
    close(full.predict_sliding_window_return_logits(img), ref)
    assert full.last_plan == "gpu"
    chunked = make(Planned, net, (8, 8, 8), 3, mirror)
    chunked.budget = 3000 * fp.region_bytes(3, 1)
    close(chunked.predict_sliding_window_return_logits(img), ref)
    assert chunked.last_plan.startswith("chunked:")
    assert int(chunked.last_plan.split(":")[1]) > 4


def test_2d_batched_mirroring_and_chunks_match_upstream() -> None:
    """2D: all flips in one forward, and chunking along slices and in-plane."""
    net, img = net2d(), image(5, 30, 23)
    ref = make(nnUNetPredictor, net, (8, 8), 3, (0, 1)).predict_sliding_window_return_logits(img)
    full = make(Planned, net, (8, 8), 3, (0, 1))
    close(full.predict_sliding_window_return_logits(img), ref)
    chunked = make(Planned, net, (8, 8), 3, (0, 1))
    chunked.budget = 300 * fp.region_bytes(3, 1)
    close(chunked.predict_sliding_window_return_logits(img), ref)
    assert chunked.last_plan.startswith("chunked:")


def test_batched_mirroring_equals_sequential() -> None:
    """The batched 2D mirror path is the upstream average of all flips."""
    net = net2d()
    x = torch.randn(2, 1, 8, 8)
    ours = make(Planned, net, (8, 8), 3, (0, 1))._internal_maybe_mirror_and_predict(x)
    theirs = make(nnUNetPredictor, net, (8, 8), 3, (0, 1))._internal_maybe_mirror_and_predict(x)
    torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-5)


def test_fold_ensemble_matches_upstream_mean() -> None:
    """One weighted accumulator over folds equals upstream's per-fold mean."""
    folds = [net3d(seed=s).state_dict() for s in (0, 1, 2)]
    img = image(20, 18, 15)
    ref = make(nnUNetPredictor, net3d(), (8, 8, 8), 3)
    ref.list_of_parameters = folds
    expected = ref.predict_logits_from_preprocessed_data(img)
    for budget in (10**12, 800 * fp.region_bytes(3, 1)):
        ours = make(Planned, net3d(), (8, 8, 8), 3)
        ours.list_of_parameters = folds
        ours.budget = budget
        close(ours.predict_logits_from_preprocessed_data(img), expected)


def test_oom_shrinks_safety_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OOM re-plans the same image with a smaller safety factor."""
    net, img = net3d(), image(16, 16, 16)
    ref = make(nnUNetPredictor, net, (8, 8, 8), 3).predict_sliding_window_return_logits(img)
    pred = make(Planned, net, (8, 8, 8), 3)
    real = fp.FastPredictor._accumulate
    calls = {"n": 0}

    def flaky(self: Any, *a: Any, **k: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
        return real(self, *a, **k)

    monkeypatch.setattr(fp.FastPredictor, "_accumulate", flaky)
    close(pred.predict_sliding_window_return_logits(img), ref)
    assert fp._SAFETY["cpu"] == pytest.approx(fp.DEFAULT_SAFETY * 0.75)


def test_other_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream retries any RuntimeError on the CPU; real bugs must surface instead."""

    def broken(self: Any, *a: Any, **k: Any) -> Any:
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(fp.FastPredictor, "_accumulate", broken)
    pred = make(Planned, net3d(), (8, 8, 8), 3)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        pred.predict_sliding_window_return_logits(image(10, 10, 10))


def test_falls_back_to_upstream_cpu_arrays_when_no_tile_fits() -> None:
    """Below one tile's budget the engine hands over to upstream's CPU path."""
    net, img = net3d(), image(12, 12, 12)
    ref = make(nnUNetPredictor, net, (8, 8, 8), 3).predict_sliding_window_return_logits(img)
    pred = make(Planned, net, (8, 8, 8), 3)
    pred.budget = 1
    close(pred.predict_sliding_window_return_logits(img), ref)
    assert pred.last_plan == "cpu"


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def make_cuda(cls: type, net: torch.nn.Module, patch, heads: int, mirror=None) -> Any:
    """A CUDA predictor of class ``cls`` (perform_everything_on_device)."""
    pred = cls(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=mirror is not None,
        perform_everything_on_device=True,
        device=torch.device("cuda"),
        verbose=False,
        allow_tqdm=False,
    )
    return setup(pred, net, patch, heads, mirror)


class SmallBudget(fp.FastPredictor):
    """The real planner on the GPU, but with only a few regions' worth of budget."""

    def _budget(self, reserve: int) -> int:
        return 5000 * fp.region_bytes(3, 1)  # one 16^3 tile per chunk


@cuda
@pytest.mark.parametrize("cls", [fp.FastPredictor, SmallBudget])
def test_cuda_matches_upstream(cls: type) -> None:
    """On the GPU (real memory queries and peak measurement), full and chunked."""
    net, img = net3d(), image(40, 37, 29)
    ref = make_cuda(nnUNetPredictor, net, (16, 16, 16), 3, (0, 1, 2))
    expected = ref.predict_sliding_window_return_logits(img).cpu()
    pred = make_cuda(cls, net, (16, 16, 16), 3, (0, 1, 2))
    out = pred.predict_sliding_window_return_logits(img)
    assert (
        pred.last_plan == "gpu"
        if cls is fp.FastPredictor
        else pred.last_plan.startswith("chunked:")
    )
    close(out.cpu(), expected)
