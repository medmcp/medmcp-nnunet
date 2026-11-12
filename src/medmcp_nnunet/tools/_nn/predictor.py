"""nnU-Net's predictor with GPU memory planning instead of a per-image CPU fallback.

Upstream ``nnUNetPredictor.predict_sliding_window_return_logits`` (nnunetv2 2.8.1)
allocates the full-volume result arrays on the GPU, and on *any* ``RuntimeError``
redoes the image with the arrays on the CPU: one D2H copy and fp16 add per tile, a
CPU ``isinf`` over the whole volume, nothing remembered for the next image. This
subclass, after TPTBox's predictor, plans first:

- From the free VRAM and the measured peak of one forward pass, it decides whether
  the whole padded image fits. If it does, everything stays on the GPU and the
  logits are *returned on the GPU*, so export can resample and argmax there too
  (:mod:`medmcp_nnunet.tools._nn.export`).
- Otherwise it splits the image into chunks (:mod:`medmcp_nnunet.tools._tiling`) and
  accumulates each chunk on the GPU, adding it into CPU arrays once per chunk.
- An out-of-memory error shrinks a per-device safety factor (down to a floor) and
  re-plans the same image; the factor persists for the process (the persistent
  predict worker), so later images start with the smaller budget. Only after three
  failures does it use upstream's CPU result arrays. Other errors are raised, not
  retried on the CPU.
- Folds share one accumulator: the tile counts are added once per fold, so the
  division at the end is the ensemble mean and needs no CPU fp16 sums. (Weighting
  each fold by 1/F instead would push the fp16 gaussian at tile borders into
  subnormals.) A single-fold model is not reloaded per image.
- 2D models run all test-time mirrors of a tile in one batched forward.

The tiles, gaussian (``value_scaling_factor=10``) and fp16 accumulation are
upstream's; results differ from upstream only in fp16 summation order.

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import itertools
from concurrent.futures import Future, ThreadPoolExecutor
from math import prod

import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.configuration import default_num_processes
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.utilities.helpers import dummy_context, empty_cache
from torch._dynamo import OptimizedModule

from medmcp_nnunet.tools._tiling import axis_starts, gpu_budget, plan_chunks, region_bytes

DEFAULT_SAFETY = 0.9
# An OOM shrinks the factor by this much, down to the floor, so one unlucky image
# cannot leave every later image with too small a budget for even one tile.
_SHRINK, _MIN_SAFETY = 0.75, 0.5
# Per device, for the lifetime of the process (shared by every predictor in it).
_SAFETY: dict[str, float] = {}
_MAX_OOM_RETRIES = 3
_OOM_MARKERS = ("out of memory", "CUDNN_STATUS_ALLOC_FAILED", "CUBLAS_STATUS_ALLOC_FAILED")


def is_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a CUDA allocation failure (torch reports several kinds)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and any(m in str(exc) for m in _OOM_MARKERS)


def _tile_starts(slicer) -> tuple[int, ...]:
    # (slice(None), [d,] slice, slice[, slice]) -> start per spatial axis
    return tuple(e if isinstance(e, int) else e.start for e in slicer[1:])


class FastPredictor(nnUNetPredictor):
    """Drop-in ``nnUNetPredictor`` (same constructor) with planned GPU memory use."""

    def __init__(self, *args, **kwargs):
        """Same arguments as ``nnUNetPredictor``."""
        super().__init__(*args, **kwargs)
        self._net_peak: dict[tuple, int] = {}
        self._loaded_id: int | None = None
        # How the last image was accumulated: "gpu", "chunked:<n>" or "cpu".
        self.last_plan = ""

    def initialize_from_trained_model_folder(self, *args, **kwargs):
        """Upstream initialization; records that fold 0's weights are loaded."""
        super().initialize_from_trained_model_folder(*args, **kwargs)
        self._loaded_id = id(self.list_of_parameters[0])

    def _planned(self) -> bool:
        return self.device.type == "cuda" and self.perform_everything_on_device

    def _load(self, params) -> None:
        net = self.network._orig_mod if isinstance(self.network, OptimizedModule) else self.network
        net.load_state_dict(params)
        self._loaded_id = id(params)

    @torch.inference_mode()
    def predict_logits_from_preprocessed_data(self, data: torch.Tensor) -> torch.Tensor:
        """Fold-ensembled logits; on the GPU when they fit there, else on the CPU."""
        if not self._planned():
            return super().predict_logits_from_preprocessed_data(data)
        n_threads = torch.get_num_threads()
        torch.set_num_threads(min(default_num_processes, n_threads))
        params = self.list_of_parameters
        if len(params) == 1:
            if self._loaded_id != id(params[0]):
                self._load(params[0])
            return self._predict(data, [None])
        return self._predict(data, list(params))

    @torch.inference_mode()
    def predict_sliding_window_return_logits(self, input_image: torch.Tensor) -> torch.Tensor:
        """Logits of the network as it is loaded (used by the trainer's validation)."""
        if not self._planned():
            return super().predict_sliding_window_return_logits(input_image)
        return self._predict(input_image, [None])

    def _internal_maybe_mirror_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        axes = self.allowed_mirroring_axes if self.use_mirroring else None
        if axes is None or x.ndim != 4:
            return super()._internal_maybe_mirror_and_predict(x)
        # 2D: the tile and all its flips in one forward. Same sum order as upstream.
        assert max(axes) <= x.ndim - 3, "mirror_axes does not match the dimension of the input!"
        dims = [a + 2 for a in axes]
        combos = [c for i in range(len(dims)) for c in itertools.combinations(dims, i + 1)]
        b = x.shape[0]
        out = self.network(torch.cat([x, *(torch.flip(x, c) for c in combos)]))
        pred = out[:b]
        for j, c in enumerate(combos, start=1):
            pred += torch.flip(out[j * b : (j + 1) * b], c)
        pred /= len(combos) + 1
        return pred

    # -- planning -----------------------------------------------------------------

    def _forward_reserve(self, n_in: int) -> int:
        """Device bytes the forward passes need: measured peak plus tiles in flight."""
        patch = tuple(self.configuration_manager.patch_size)
        mirror = self.allowed_mirroring_axes if self.use_mirroring else None
        key = (id(self.network), patch, n_in, mirror)
        dev = self.device
        if key not in self._net_peak:
            x = torch.zeros((1, n_in, *patch), device=dev)
            torch.cuda.synchronize(dev)
            base = torch.cuda.memory_allocated(dev)
            peak = 0
            for _ in range(2):  # the first call also runs cuDNN's autotuning
                torch.cuda.reset_peak_memory_stats(dev)
                self._internal_maybe_mirror_and_predict(x)
                torch.cuda.synchronize(dev)
                peak = torch.cuda.max_memory_allocated(dev) - base
            del x
            self._net_peak[key] = peak
        return self._net_peak[key] + 3 * n_in * prod(patch) * 4

    def _budget(self, reserve: int) -> int:
        # get_per_process_memory_fraction wants an index, not a bare torch.device("cuda")
        idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(idx)
        return gpu_budget(
            free=free,
            total=total,
            reserved=torch.cuda.memory_reserved(idx),
            allocated=torch.cuda.memory_allocated(idx),
            fraction=torch.cuda.get_per_process_memory_fraction(idx),
            safety=_SAFETY.get(str(self.device), DEFAULT_SAFETY),
            reserve=reserve,
        )

    def _predict(self, input_image: torch.Tensor, params: list) -> torch.Tensor:
        assert input_image.ndim == 4, "input_image must be a 4D tensor (c, x, y, z)"
        self.network = self.network.to(self.device)
        self.network.eval()
        # Autocast only on CUDA, as upstream (CPU autocast would switch to bfloat16).
        cast = (
            torch.autocast("cuda", enabled=True) if self.device.type == "cuda" else dummy_context()
        )
        with cast:
            data, revert = pad_nd_image(
                input_image, self.configuration_manager.patch_size, "constant", {"value": 0}, True
            )
            slicers = self._internal_get_sliding_window_slicers(data.shape[1:])
            logits = self._run(data, slicers, params)
        return logits[(slice(None), *revert[1:])]

    def _run(self, data: torch.Tensor, slicers: list, params: list) -> torch.Tensor:
        patch = tuple(self.configuration_manager.patch_size)
        is_2d = len(patch) < data.ndim - 1
        extents = (1, *patch) if is_2d else patch
        tiles = [_tile_starts(s) for s in slicers]
        starts = axis_starts(tiles)
        per_voxel = region_bytes(self.label_manager.num_segmentation_heads, data.shape[0])
        reserve = self._forward_reserve(data.shape[0])
        key = str(self.device)
        for _ in range(_MAX_OOM_RETRIES + 1):
            plan = plan_chunks(starts, extents, per_voxel, self._budget(reserve))
            if plan is None:
                break
            try:
                if plan.n_chunks == 1:
                    self.last_plan = "gpu"
                    acc, cnt = self._accumulate(data, None, tiles, extents, is_2d, params)
                    torch.div(acc, cnt, out=acc)
                    _check_finite(acc)
                    return acc
                self.last_plan = f"chunked:{plan.n_chunks}"
                return self._run_chunked(data, plan, tiles, extents, is_2d, params)
            except Exception as exc:
                if not is_oom(exc):
                    raise
            # Out here, not in the except block: the traceback's frames hold the failed
            # attempt's tensors until the block ends, so empty_cache could not free them.
            empty_cache(self.device)
            _SAFETY[key] = max(_MIN_SAFETY, _SAFETY.get(key, DEFAULT_SAFETY) * _SHRINK)
        # Not even one tile's region fits, or three OOMs: upstream's CPU result arrays.
        self.last_plan = "cpu"
        empty_cache(self.device)
        total = None
        for p in params:
            if p is not None:
                self._load(p)
            r = super()._internal_predict_sliding_window_return_logits(data, slicers, False)
            total = r if total is None else total.add_(r)
        if len(params) > 1:
            total /= len(params)
        return total

    def _run_chunked(self, data, plan, tiles, extents, is_2d, params) -> torch.Tensor:
        n_heads = self.label_manager.num_segmentation_heads
        spatial = tuple(data.shape[1:])
        logits = torch.zeros((n_heads, *spatial), dtype=torch.half)
        counts = torch.zeros(spatial, dtype=torch.half)
        members: list[list[tuple[int, ...]]] = [[] for _ in range(plan.n_chunks)]
        for t, owner in zip(tiles, plan.assign(tiles), strict=True):
            members[owner].append(t)
        pending: Future | None = None
        # One thread adds chunk i into the CPU arrays while chunk i+1 runs on the GPU.
        with ThreadPoolExecutor(1) as pool:
            for chunk_tiles in members:
                if not chunk_tiles:
                    continue
                box = _tight_box(chunk_tiles, extents)
                acc, cnt = self._accumulate(data, box, chunk_tiles, extents, is_2d, params)
                acc_h, cnt_h = acc.cpu(), cnt.cpu()
                del acc, cnt
                if pending is not None:
                    pending.result()
                pending = pool.submit(_add_region, logits, counts, box, acc_h, cnt_h)
            if pending is not None:
                pending.result()
        torch.div(logits, counts, out=logits)
        _check_finite(logits)
        return logits

    def _accumulate(self, data, box, tiles, extents, is_2d, params):
        """Gaussian-weighted sum of tile predictions over ``box`` (None: whole image)."""
        dev = self.device
        n_heads = self.label_manager.num_segmentation_heads
        if box is None:
            box = tuple((0, s) for s in data.shape[1:])
        region = data[(slice(None), *(slice(a, b) for a, b in box))].to(dev)
        shape = tuple(b - a for a, b in box)
        acc = torch.zeros((n_heads, *shape), dtype=torch.half, device=dev)
        cnt = torch.zeros(shape, dtype=torch.half, device=dev)
        patch = tuple(self.configuration_manager.patch_size)
        if self.use_gaussian:
            gaussian = compute_gaussian(
                patch, sigma_scale=1.0 / 8, value_scaling_factor=10, device=dev
            )
        else:
            gaussian = torch.ones(patch, dtype=torch.half, device=dev)
        origin = [a for a, _ in box]
        for p in params:
            if p is not None:
                self._load(p)
            for t in tiles:
                idx = tuple(
                    s - o if is_2d and ax == 0 else slice(s - o, s - o + e)
                    for ax, (s, o, e) in enumerate(zip(t, origin, extents, strict=True))
                )
                x = region[(slice(None), *idx)][None].contiguous()
                pred = self._internal_maybe_mirror_and_predict(x)[0]
                pred *= gaussian
                acc[(slice(None), *idx)] += pred
                cnt[idx] += gaussian
        return acc, cnt


def _tight_box(tiles: list[tuple[int, ...]], extents) -> tuple[tuple[int, int], ...]:
    return tuple(
        (min(t[a] for t in tiles), max(t[a] for t in tiles) + e) for a, e in enumerate(extents)
    )


@torch.inference_mode()
def _add_region(logits, counts, box, acc, cnt) -> None:
    sl = tuple(slice(a, b) for a, b in box)
    logits[(slice(None), *sl)] += acc
    counts[sl] += cnt


def _check_finite(logits: torch.Tensor) -> None:
    # Per channel: upstream's torch.isinf over the whole volume allocates C*N bytes.
    for c in range(logits.shape[0]):
        if torch.isinf(logits[c]).any():
            raise RuntimeError(
                "Encountered inf in predicted array. Aborting... If this problem persists, "
                "reduce value_scaling_factor in compute_gaussian or increase the dtype of "
                "predicted_logits to fp32"
            )
