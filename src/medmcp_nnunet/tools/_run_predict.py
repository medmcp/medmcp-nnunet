"""nnU-Net inference in a child process (child side of the predict tool).

Runs as the persistent predict worker (``--serve``, see
:mod:`medmcp_nnunet.tools._worker`), which keeps the last model loaded between
calls, or one-shot like every other runner.

Per case, in this process and without worker pools: nnU-Net's preprocessor, then
:class:`~medmcp_nnunet.tools._nn.predictor.FastPredictor` (logits stay on the GPU
when they fit, large images are chunked instead of falling back to the CPU), then
:func:`~medmcp_nnunet.tools._nn.export.export_case` (resampling and argmax on the
GPU where the model's resampling allows it). nnU-Net's multiprocessing variant is
avoided because it ships every preprocessed volume through ``/dev/shm``, which is
64 MB under docker by default.

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any

from medmcp_nnunet.tools._proc import SMAUGLAB_TRAINER, runner_main, serve_main

JsonDict = dict[str, Any]

# The loaded predictor, kept between requests in the persistent worker.
_CACHE: dict[str, Any] = {"key": None, "predictor": None}


def _device(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    return name


def _checkpoint_files(req: JsonDict) -> list[Path]:
    mdir = Path(req["model_dir"])
    folds = req["folds"]
    if folds is None:
        return sorted(mdir.glob(f"fold_*/{req['checkpoint']}"))
    return [mdir / f"fold_{f}" / req["checkpoint"] for f in folds]


# Trainer classes that were not found and replaced by nnU-Net's base trainer.
_FALLBACKS: list[str] = []


def _find_unknown_trainers() -> None:
    """Let models trained with a trainer class that is not installed here predict.

    nnU-Net builds the network through the trainer class named in the checkpoint,
    and fails when it cannot find it: SmaugLab's trainer where SmaugLab is not
    installed, TotalSegmentator's ``nnUNetTrainer_4000epochs_NoMirroring``, any
    third-party trainer of a model downloaded from elsewhere. Almost all of them
    change the training only (epochs, loss, augmentation), not
    ``build_network_architecture``; the architecture itself is in plans.json. So an
    unknown trainer falls back to nnU-Net's base trainer. If the custom trainer did
    change the network, ``load_state_dict`` (strict) fails on the first missing or
    unexpected weight instead of predicting with a wrong network. The trainer's own
    source is never imported: it would be code from the model's author.
    """
    import nnunetv2.inference.predict_from_raw_data as upstream
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    find = upstream.recursive_find_trainer_class_by_name
    if getattr(find, "_medmcp", False):
        return

    def lookup(name: str):
        try:
            found = find(name)
        except RuntimeError:
            found = None
        if found is None:
            if name != SMAUGLAB_TRAINER:
                _FALLBACKS.append(name)
            return nnUNetTrainer
        return found

    lookup._medmcp = True
    upstream.recursive_find_trainer_class_by_name = lookup


def _predictor(req: JsonDict, device: str):
    """The cached predictor for this model, or a freshly loaded one."""
    import gc

    import torch

    from medmcp_nnunet.tools._nn.predictor import FastPredictor

    stats = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in _checkpoint_files(req))
    key = (req["model_dir"], tuple(req["folds"] or ()), req["checkpoint"], device, stats)
    pred = _CACHE["predictor"]
    reused = _CACHE["key"] == key
    if not reused:
        _CACHE.update(key=None, predictor=None)
        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pred = FastPredictor(
            tile_step_size=float(req["tile_step_size"]),
            use_gaussian=True,
            use_mirroring=bool(req["use_mirroring"]),
            perform_everything_on_device=device == "cuda",
            device=torch.device(device),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        folds = req["folds"]
        _find_unknown_trainers()
        del _FALLBACKS[:]
        try:
            pred.initialize_from_trained_model_folder(
                req["model_dir"],
                use_folds=None
                if folds is None
                else tuple(f if f == "all" else int(f) for f in folds),
                checkpoint_name=req["checkpoint"],
            )
        except RuntimeError as exc:
            if _FALLBACKS and "state_dict" in str(exc):
                raise RuntimeError(
                    f"This model was trained with the custom trainer class {_FALLBACKS[0]!r}, "
                    "which is not installed and builds a different network than nnU-Net's "
                    "standard trainer, so its weights cannot be loaded here. It needs the "
                    "software it was published with."
                ) from exc
            raise
        pred.medmcp_trainer_fallback = _FALLBACKS[0] if _FALLBACKS else None
        _CACHE.update(key=key, predictor=pred)
    pred.tile_step_size = float(req["tile_step_size"])
    pred.use_mirroring = bool(req["use_mirroring"])
    return pred, reused


def _intensity(path: str) -> dict[str, float]:
    """Lowest value and 1st percentile of an image (for the modality plausibility check)."""
    import numpy as np
    import SimpleITK as sitk  # noqa: N813

    arr = sitk.GetArrayFromImage(sitk.ReadImage(path))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {}
    sample = finite.ravel()[:: max(1, finite.size // 1_000_000)]
    return {"min": float(finite.min()), "p01": float(np.percentile(sample, 1))}


def _predict(req: JsonDict) -> JsonDict:
    # Chunk regions change shape from image to image; expandable segments keep the
    # caching allocator from fragmenting over them. Read at CUDA initialization.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from medmcp_nnunet.tools._nn.export import export_case

    device = _device(req["device"])
    t0 = time.monotonic()
    pred, reused = _predictor(req, device)
    loaded = time.monotonic()
    ending = pred.dataset_json["file_ending"]
    pre = pred.configuration_manager.preprocessor_class(verbose=False)
    import numpy as np

    written, plans, exports, intensity = [], [], [], []
    try:
        for files, final in zip(req["cases"], req["outputs"], strict=True):
            data, _, props = pre.run_case(
                files, None, pred.plans_manager, pred.configuration_manager, pred.dataset_json
            )
            if not np.isfinite(data).all():
                # nnU-Net would z-score the whole image to NaN and write an empty mask.
                raise ValueError(
                    f"{Path(files[0]).name} (or another channel of this case) contains NaN or "
                    "infinite values, which nnU-Net cannot normalise: the result would be an "
                    "empty or meaningless mask. Replace them (e.g. with 0 or the background "
                    "value) and predict again."
                )
            intensity.append([_intensity(f) for f in files])
            logits = pred.predict_logits_from_preprocessed_data(torch.from_numpy(data))
            del data
            # Write under a hidden name and rename, so an interrupted call never
            # leaves a truncated segmentation under the final name.
            final_p = Path(final)
            partial = str(final_p.with_name(".partial_" + final_p.name))
            info = export_case(
                pred, logits, props, partial, save_probabilities=bool(req["save_probabilities"])
            )
            del logits
            for ext in (ending, ".npz", ".pkl"):
                if Path(partial + ext).is_file():
                    os.replace(partial + ext, final + ext)
            written.append(final + ending)
            plans.append(pred.last_plan)
            exports.append(info["export_device"])
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()
    return {
        "outputs": written,
        "file_ending": ending,
        "device": device,
        "num_folds": len(pred.list_of_parameters),
        "model_reused": reused,
        "trainer_fallback": getattr(pred, "medmcp_trainer_fallback", None),
        # Per case: "gpu", "chunked:<n>" or "cpu" (where the logits were accumulated),
        # and where resampling + argmax ran.
        "accumulation": plans,
        # Per case and channel: lowest value and 1st percentile of the input.
        "intensity": intensity,
        "export_device": exports,
        "load_sec": round(loaded - t0, 2),
        "predict_sec": round(time.monotonic() - loaded, 2),
    }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve_main(_predict)
    else:
        runner_main(_predict)
