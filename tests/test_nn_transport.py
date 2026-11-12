"""The pipe transport for tensors: round trips, nnU-Net's augmenter, a spawn pool.

torch's shared-memory path is made to raise (``_share_fd_cpu_`` and
``_share_filename_cpu_``), so a test passes only if no tensor went through
``/dev/shm``.
"""
# pyright: basic

import multiprocessing
import pickle
from collections.abc import Iterator
from multiprocessing.reduction import ForkingPickler

import numpy as np
import pytest
import torch

from medmcp_nnunet.tools._nn import transport


@pytest.fixture
def no_shm(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Install the transport with torch's shared-memory reducers disabled."""

    def refuse(*_a, **_k):
        raise AssertionError("tensor sent through /dev/shm")

    monkeypatch.setattr(torch.UntypedStorage, "_share_fd_cpu_", refuse)
    monkeypatch.setattr(torch.UntypedStorage, "_share_filename_cpu_", refuse)
    reducers = ForkingPickler._extra_reducers  # type: ignore[attr-defined]  # private registry
    saved = dict(reducers)
    transport.install()
    yield
    reducers.clear()
    reducers.update(saved)


def roundtrip(t: torch.Tensor) -> torch.Tensor:
    """What a multiprocessing queue does to ``t``."""
    return pickle.loads(ForkingPickler.dumps(t))


@pytest.mark.parametrize(
    "t",
    [
        torch.randn(2, 3, 4),
        torch.randn(5).half(),
        torch.randn(4, 4).bfloat16(),
        torch.arange(10, dtype=torch.int16),
        torch.rand(3, 3) > 0.5,
        torch.randn(6, 8)[:, ::2],  # non-contiguous view
    ],
)
def test_roundtrip_by_value(no_shm: None, t: torch.Tensor) -> None:
    """Dtype, shape and values survive; nothing touches shared memory."""
    out = roundtrip(t)
    assert out.dtype == t.dtype and out.shape == t.shape
    assert torch.equal(out, t)


def test_requires_grad_survives(no_shm: None) -> None:
    """A leaf that requires grad arrives as one."""
    t = torch.randn(3, requires_grad=True)
    out = roundtrip(t)
    assert out.requires_grad and torch.equal(out.detach(), t.detach())


class Loader:
    """Minimal batchgenerators data loader yielding nnU-Net-like batch dicts."""

    def __init__(self) -> None:
        """Start at batch 0."""
        self.thread_id = 0

    def set_thread_id(self, i: int) -> None:
        """Called once per worker."""
        self.thread_id = i

    def __iter__(self) -> "Loader":
        """Iterate forever."""
        return self

    def __next__(self) -> dict:
        """A batch whose content identifies the worker."""
        return {
            "data": torch.full((2, 1, 16, 16, 16), float(self.thread_id)),
            "target": [torch.zeros((2, 1, 16, 16, 16), dtype=torch.int16)],
            "keys": np.array(["a", "b"]),
        }


def test_nnunet_augmenter_without_shm(no_shm: None) -> None:
    """nnU-Net's NonDetMultiThreadedAugmenter delivers batches with shm disabled."""
    from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
        NonDetMultiThreadedAugmenter,
    )

    if multiprocessing.get_start_method() != "fork":
        pytest.skip("the transport reaches augmentation workers only when they are forked")
    gen = NonDetMultiThreadedAugmenter(Loader(), None, num_processes=2, num_cached=2)
    try:
        seen = set()
        for _ in range(8):
            batch = next(gen)
            assert batch["data"].shape == (2, 1, 16, 16, 16)
            assert batch["target"][0].dtype == torch.int16
            seen.add(float(batch["data"][0, 0, 0, 0, 0]))
        assert seen <= {0.0, 1.0}
    finally:
        gen._finish()


def _total(t: torch.Tensor) -> float:
    return float(t.double().sum())


def test_spawn_pool_receives_tensor(no_shm: None) -> None:
    """The validation export pool (spawn) gets its tensor argument by value."""
    t = torch.ones(64, 64, 64, dtype=torch.half)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply_async(_total, (t,)).get(timeout=120) == 64**3
