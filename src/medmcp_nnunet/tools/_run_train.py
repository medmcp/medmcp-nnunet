"""The nnU-Net side of a training job (imported only by :mod:`medmcp_nnunet.job`).

Mirrors ``nnunetv2.run.run_training.run_training`` for the single-GPU case, with
two additions nnU-Net's CLI does not offer:

- ``save_every`` is set from the request. nnU-Net writes ``checkpoint_latest.pth``
  only every 50 epochs (and ``checkpoint_best.pth`` whenever the EMA pseudo-Dice
  improves), so a job interrupted at epoch 49 would resume from epoch 0 or from an
  older "best". Resuming is the normal case here -- the stack container dies with
  the chat session -- so checkpoints are written more often.
- The number of data-augmentation workers is chosen against the size of
  ``/dev/shm``: the workers hand batches to the trainer as torch tensors through a
  multiprocessing queue, which torch backs with shared memory, and docker's
  default ``/dev/shm`` is 64 MB.

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

JsonDict = dict[str, Any]


def shm_bytes() -> int | None:
    """Total size of /dev/shm in bytes, or None if it cannot be read."""
    try:
        st = os.statvfs("/dev/shm")
    except OSError:
        return None
    return st.f_blocks * st.f_frsize


def choose_num_workers(batch_bytes: int, default_workers: int, shm: int | None) -> tuple[int, str]:
    """Pick the number of DA worker processes that fits in /dev/shm.

    nnU-Net's NonDetMultiThreadedAugmenter queues up to ``max(6, n // 2)``
    training batches and the validation augmenter ``max(3, n // 4)``; each queued
    batch is a torch tensor in shared memory, plus about two in transit. Calibrated
    on MSD Hippocampus 3d_fullres (batch 9 x 40x56x40, 12 workers): this model
    predicts 53 MiB, measured peak /dev/shm use was 52.2 MiB. Returns the largest
    ``n <= default_workers`` whose estimate fits in 90 % of /dev/shm, or 0
    (single-threaded augmentation, no shared memory) if even one worker does not.
    """
    if shm is None:
        return default_workers, "could not read /dev/shm size; using nnU-Net's default"

    def need(n: int) -> int:
        if n == 0:
            return 0
        items = max(6, n // 2) + max(3, n // 4) + 2
        return items * batch_bytes

    budget = int(shm * 0.9)
    for n in range(default_workers, 0, -1):
        if need(n) <= budget:
            note = (
                f"{n} augmentation workers (estimated {need(n) / 2**20:.0f} MiB of "
                f"/dev/shm, which is {shm / 2**20:.0f} MiB)"
            )
            return n, note
    return 0, (
        f"single-threaded augmentation: /dev/shm is only {shm / 2**20:.0f} MiB and one "
        f"worker would need ~{need(1) / 2**20:.0f} MiB. Training is slower this way; "
        "the stack needs a larger --shm-size to use worker processes."
    )


def run(request: JsonDict, update_state: Callable[[JsonDict], None]) -> JsonDict:
    """Run (or continue) one nnU-Net training + final validation.

    ``request`` keys: dataset_name, configuration, fold, trainer, plans, device,
    continue_training, checkpoint_every, num_workers (None = auto),
    pretrained_weights (None or path), npz.
    ``update_state`` merges keys into the job's state.json.
    """
    import numpy as np
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
    from torch.backends import cudnn

    device_name = request["device"]
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    if device_name == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = torch.device(device_name)

    fold = request["fold"]
    fold = fold if fold == "all" else int(fold)
    cont = bool(request["continue_training"])

    trainer = get_trainer_from_args(
        request["dataset_name"],
        request["configuration"],
        fold,
        request["trainer"],
        request["plans"],
        cont,
        device=device,
    )
    every = request.get("checkpoint_every")
    if every:
        trainer.save_every = int(every)

    # Data-augmentation workers, sized against /dev/shm unless the caller chose.
    cm = trainer.configuration_manager
    n_channels = len(
        trainer.dataset_json.get("channel_names", trainer.dataset_json.get("modality", {}))
    )
    voxels = int(np.prod(cm.patch_size))
    # float32 data (C channels) plus the segmentation and its deep-supervision
    # targets (~2 bytes per voxel in total); see choose_num_workers for calibration.
    batch_bytes = int(cm.batch_size * voxels * (4 * n_channels + 2))
    if request.get("num_workers") is None:
        os.environ.pop("nnUNet_n_proc_DA", None)
        default_workers = get_allowed_n_proc_DA()
        n_workers, note = choose_num_workers(batch_bytes, default_workers, shm_bytes())
    else:
        n_workers = int(request["num_workers"])
        note = f"{n_workers} augmentation workers (set explicitly)"
    os.environ["nnUNet_n_proc_DA"] = str(n_workers)
    print(f"[medmcp-nnunet] {note}", flush=True)

    maybe_load_checkpoint(trainer, cont, False, request.get("pretrained_weights"))
    if torch.cuda.is_available():
        cudnn.deterministic = False
        cudnn.benchmark = True

    update_state(
        {
            "status": "running",
            "device": device_name,
            "output_folder": trainer.output_folder,
            "num_epochs": int(trainer.num_epochs),
            "start_epoch": int(trainer.current_epoch),
            "checkpoint_every": int(trainer.save_every),
            "num_workers": n_workers,
            "workers_note": note,
            "batch_size": int(cm.batch_size),
            "patch_size": [int(x) for x in cm.patch_size],
            "shm_bytes": shm_bytes(),
        }
    )
    if trainer.current_epoch < trainer.num_epochs:
        trainer.run_training()
    update_state({"status": "validating"})
    trainer.perform_actual_validation(bool(request.get("npz", False)))

    summary_path = Path(trainer.output_folder) / "validation" / "summary.json"
    dice = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        dice = summary.get("foreground_mean", {}).get("Dice")
    sys.stdout.flush()
    return {"validation_dice": dice, "validation_summary": str(summary_path)}
