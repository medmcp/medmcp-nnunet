"""Chunk planning for sliding-window inference on volumes too large for the GPU.

nnU-Net accumulates the logits of every tile into full-volume arrays on the GPU and,
when those do not fit, redoes the whole image with the arrays on the CPU (per-tile
copies and fp16 adds there). This module plans the middle ground, after TPTBox's
predictor: split the image into chunks whose result arrays fit, accumulate each chunk
on the GPU, and add it into the full-volume arrays on the CPU once.

The tiles themselves are never re-planned. They come from nnU-Net's own slicers on
the full padded image, so a chunked prediction runs exactly the tiles of an unchunked
one and differs only in fp16 summation order. A chunk is the product of one group of
consecutive tile starts per axis; its region is the bounding box of its tiles, so
neighbouring chunks overlap where their tiles do.

Pure standard library: imported by the inference child and by the tests.
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise, product
from math import prod

Box = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ChunkPlan:
    """Groups of tile starts per axis; chunk ``i`` is the ``i``-th product of groups."""

    groups: tuple[tuple[tuple[int, ...], ...], ...]
    extents: tuple[int, ...]

    @property
    def n_chunks(self) -> int:
        """Number of chunks (some may receive no tile on irregular grids)."""
        return prod(len(g) for g in self.groups)

    def boxes(self) -> list[Box]:
        """Region of every chunk, ``((start, stop), ...)`` per axis, in chunk order."""
        per_axis = [
            [(g[0], g[-1] + e) for g in axis_groups]
            for axis_groups, e in zip(self.groups, self.extents, strict=True)
        ]
        return [tuple(b) for b in product(*per_axis)]

    def largest_box_voxels(self) -> int:
        """Voxel count of the largest chunk region."""
        return prod(
            max(g[-1] + e - g[0] for g in axis_groups)
            for axis_groups, e in zip(self.groups, self.extents, strict=True)
        )

    def assign(self, tile_starts: Sequence[Sequence[int]]) -> list[int]:
        """Chunk index of every tile (each tile lands in exactly one chunk)."""
        firsts = [[g[0] for g in axis_groups] for axis_groups in self.groups]
        sizes = [len(axis_groups) for axis_groups in self.groups]
        out: list[int] = []
        for starts in tile_starts:
            idx = 0
            for s, f, n in zip(starts, firsts, sizes, strict=True):
                idx = idx * n + (bisect_right(f, s) - 1)
            out.append(idx)
        return out


def _split(values: tuple[int, ...], k: int) -> tuple[tuple[int, ...], ...]:
    """Split sorted ``values`` into ``k`` contiguous groups of near-equal size."""
    n = len(values)
    cuts = [round(i * n / k) for i in range(k + 1)]
    return tuple(values[a:b] for a, b in pairwise(cuts))


def axis_starts(tile_starts: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Sorted unique start coordinates per axis of a set of tiles."""
    n_axes = len(tile_starts[0])
    return [tuple(sorted({t[a] for t in tile_starts})) for a in range(n_axes)]


def plan_chunks(
    starts: Sequence[tuple[int, ...]],
    extents: Sequence[int],
    bytes_per_voxel: int,
    budget: int,
) -> ChunkPlan | None:
    """Fewest chunks (greedy) whose largest region fits in ``budget`` bytes.

    Splits, one more group at a time, the axis with the most tile starts per group,
    which keeps chunks close to cubic in tiles. Returns a one-chunk plan when the
    whole image fits and ``None`` when even a single tile does not.

    Args:
        starts: Sorted unique tile starts per axis (see :func:`axis_starts`).
        extents: Tile size per axis (1 for the slice axis of a 2D model).
        bytes_per_voxel: Device bytes one region voxel costs (see :func:`region_bytes`).
        budget: Device bytes available for one chunk's arrays.
    """
    k = [1] * len(starts)
    while True:
        plan = ChunkPlan(
            tuple(_split(s, ki) for s, ki in zip(starts, k, strict=True)), tuple(extents)
        )
        if plan.largest_box_voxels() * bytes_per_voxel <= budget:
            return plan
        splittable = [a for a in range(len(starts)) if k[a] < len(starts[a])]
        if not splittable:
            return None
        axis = max(splittable, key=lambda a: len(starts[a]) / k[a])
        k[axis] += 1


def region_bytes(n_heads: int, n_input_channels: int) -> int:
    """Device bytes per voxel of one accumulation region.

    fp16 logits (2 per head) and fp16 tile counts (2), the fp32 input region (4 per
    channel), and one byte for the per-channel inf check.
    """
    return 2 * n_heads + 2 + 4 * n_input_channels + 1


def gpu_budget(
    *,
    free: int,
    total: int,
    reserved: int,
    allocated: int,
    fraction: float,
    safety: float,
    reserve: int,
) -> int:
    """Device bytes one accumulation may allocate.

    ``free`` and ``total`` come from the driver; torch's cached but unallocated blocks
    (``reserved - allocated``) are reusable too. ``fraction`` is the per-process cap
    (``torch.cuda.set_per_process_memory_fraction``), ``reserve`` what the forward
    passes need on top (measured network peak plus tiles in flight).
    """
    available = min(free + reserved - allocated, int(fraction * total) - allocated)
    return int(available * safety) - reserve
