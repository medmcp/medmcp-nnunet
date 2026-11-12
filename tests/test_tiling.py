"""Tests for the chunk planner (pure Python, no torch)."""

import random
from itertools import product
from math import prod

import pytest

from medmcp_nnunet.tools._tiling import (
    axis_starts,
    gpu_budget,
    plan_chunks,
    region_bytes,
)


def steps(size: int, patch: int, step: float = 0.5) -> list[int]:
    """nnU-Net's compute_steps_for_sliding_window for one axis."""
    target = patch * step
    n = int(-(-(size - patch) // target)) + 1 if size > patch else 1
    if n == 1:
        return [0]
    actual = (size - patch) / (n - 1)
    return [round(actual * i) for i in range(n)]


def tiles_3d(shape: tuple[int, ...], patch: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Tile starts as nnU-Net's slicers produce them for a 3D model."""
    return list(product(*(steps(s, p) for s, p in zip(shape, patch, strict=True))))


def tiles_2d(shape: tuple[int, int, int], patch: tuple[int, int]) -> list[tuple[int, ...]]:
    """Tile starts of a 2D model: every slice index, then the in-plane steps."""
    return list(product(range(shape[0]), steps(shape[1], patch[0]), steps(shape[2], patch[1])))


def check_plan(
    tiles: list[tuple[int, ...]], extents: tuple[int, ...], shape: tuple[int, ...], budget: int
) -> int:
    """Assert the plan's invariants; return its number of chunks (0 if impossible)."""
    plan = plan_chunks(axis_starts(tiles), extents, 1, budget)
    if plan is None:
        assert prod(extents) > budget
        return 0
    assert plan.largest_box_voxels() <= budget
    boxes = plan.boxes()
    owners = plan.assign(tiles)
    assert len(owners) == len(tiles)
    for t, o in zip(tiles, owners, strict=True):
        for (lo, hi), s, e, size in zip(boxes[o], t, extents, shape, strict=True):
            assert lo <= s and s + e <= hi <= size
    return plan.n_chunks


@pytest.mark.parametrize("seed", range(40))
def test_random_3d_plans(seed: int) -> None:
    """Every tile lands in a chunk that contains it, and chunks fit the budget."""
    rng = random.Random(seed)
    patch = tuple(rng.choice([4, 8, 16]) for _ in range(3))
    shape = tuple(p + rng.randint(0, 60) for p in patch)
    tiles = tiles_3d(shape, patch)
    full = prod(shape)
    n_prev = 1
    for frac in (1.0, 0.6, 0.3, 0.1, 0.02):
        n = check_plan(tiles, patch, shape, max(1, int(full * frac)))
        if n:
            # less budget never means fewer chunks
            assert n >= n_prev
            n_prev = n


@pytest.mark.parametrize("seed", range(10))
def test_random_2d_plans(seed: int) -> None:
    """2D models: the slice axis has integer starts and extent 1."""
    rng = random.Random(seed)
    patch = (rng.choice([8, 16]), rng.choice([8, 16]))
    shape = (rng.randint(1, 12), patch[0] + rng.randint(0, 40), patch[1] + rng.randint(0, 40))
    tiles = tiles_2d(shape, patch)
    for frac in (1.0, 0.3, 0.05):
        check_plan(tiles, (1, *patch), shape, max(1, int(prod(shape) * frac)))


def test_whole_image_is_one_chunk() -> None:
    """When everything fits, the plan is a single chunk covering the padded image."""
    tiles = tiles_3d((40, 30, 20), (16, 16, 16))
    plan = plan_chunks(axis_starts(tiles), (16, 16, 16), 1, 40 * 30 * 20)
    assert plan is not None and plan.n_chunks == 1
    assert plan.boxes() == [((0, 40), (0, 30), (0, 20))]


def test_image_smaller_than_patch() -> None:
    """A padded image of exactly one tile: one chunk, or None if the tile is too big."""
    tiles = [(0, 0, 0)]
    assert plan_chunks(axis_starts(tiles), (8, 8, 8), 1, 512) is not None
    assert plan_chunks(axis_starts(tiles), (8, 8, 8), 1, 511) is None


def test_splits_the_longest_axis_first() -> None:
    """A tall image is split along its long axis before the short ones."""
    tiles = tiles_3d((400, 32, 32), (32, 32, 32))
    plan = plan_chunks(axis_starts(tiles), (32, 32, 32), 1, 400 * 32 * 32 // 3)
    assert plan is not None
    assert [len(g) for g in plan.groups] == [4, 1, 1]


def test_region_bytes_and_budget() -> None:
    """Per-voxel cost and the budget arithmetic."""
    assert region_bytes(n_heads=3, n_input_channels=2) == 2 * 3 + 2 + 8 + 1
    gib = 2**30
    # driver-free plus torch's cached-but-unused memory, times the safety factor
    b = gpu_budget(
        free=10 * gib,
        total=40 * gib,
        reserved=6 * gib,
        allocated=2 * gib,
        fraction=1.0,
        safety=0.5,
        reserve=gib,
    )
    assert b == int(14 * gib * 0.5) - gib
    # the per-process cap wins when it is tighter
    b = gpu_budget(
        free=10 * gib,
        total=40 * gib,
        reserved=6 * gib,
        allocated=2 * gib,
        fraction=0.25,
        safety=1.0,
        reserve=0,
    )
    assert b == 8 * gib
