"""nnU-Net inference in a child process (child side of the predict tool).

Uses ``nnUNetPredictor.predict_from_files_sequential``, the variant without
worker processes: the multiprocessing variant ships every preprocessed volume to
the GPU process as a torch tensor in shared memory, and a single 3D volume can
exceed docker's default 64 MB ``/dev/shm``. Sequential inference costs a little
throughput on large batches and never depends on the shm size.

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from medmcp_nnunet.tools._proc import runner_main

JsonDict = dict[str, Any]


def _predict(req: JsonDict) -> JsonDict:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = req["device"]
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if device == "cpu":
        import os

        torch.set_num_threads(max(1, os.cpu_count() or 1))

    t0 = time.monotonic()
    predictor = nnUNetPredictor(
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
    predictor.initialize_from_trained_model_folder(
        req["model_dir"],
        use_folds=None if folds is None else tuple(f if f == "all" else int(f) for f in folds),
        checkpoint_name=req["checkpoint"],
    )
    loaded = time.monotonic()
    # nnU-Net also drops dataset.json, plans.json and its call arguments into the
    # output folder. Predict into a staging folder and move only the results out, so
    # the user's folder receives just the segmentations.
    ending = predictor.dataset_json["file_ending"]
    finals = [Path(o) for o in req["outputs"]]  # truncated: no file ending
    staging = Path(tempfile.mkdtemp(prefix=".nnunet_predict_", dir=finals[0].parent))
    try:
        staged = [str(staging / f"case{i:05d}") for i in range(len(finals))]
        predictor.predict_from_files_sequential(
            req["cases"],
            staged,
            save_probabilities=bool(req["save_probabilities"]),
            overwrite=True,
            folder_with_segs_from_prev_stage=req.get("prev_stage_dir"),
        )
        written = []
        for src, dst in zip(staged, finals, strict=True):
            for ext in (ending, ".npz", ".pkl"):
                if Path(src + ext).is_file():
                    shutil.move(src + ext, str(dst) + ext)
                    if ext == ending:
                        written.append(str(dst) + ext)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {
        "outputs": written,
        "file_ending": ending,
        "device": device,
        "num_folds": len(predictor.list_of_parameters),
        "load_sec": round(loaded - t0, 2),
        "predict_sec": round(time.monotonic() - loaded, 2),
    }


if __name__ == "__main__":
    runner_main(_predict)
