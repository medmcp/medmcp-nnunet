"""The nnU-Net side of a training job (imported only by :mod:`medmcp_nnunet.job`).

Mirrors ``nnunetv2.run.run_training.run_training`` for the single-GPU case, with
two additions nnU-Net's CLI does not offer:

- ``save_every`` is set from the request. nnU-Net writes ``checkpoint_latest.pth``
  only every 50 epochs (and ``checkpoint_best.pth`` whenever the EMA pseudo-Dice
  improves), so a job interrupted at epoch 49 would resume from epoch 0 or from an
  older "best". Resuming is the normal case here -- the stack container dies with
  the chat session -- so checkpoints are written more often.
- Batches from the data-augmentation workers travel through ``/dev/shm`` (torch
  backs multiprocessing queues with shared memory), and docker's default is 64 MB.
  When the queues of nnU-Net's default worker count do not fit, the batches go
  through pipes instead (:mod:`medmcp_nnunet.tools._nn.transport`) rather than
  training with fewer or no workers. The default worker count is capped by the
  container's CPU quota, which nnU-Net does not see.
- The final validation predicts with
  :class:`~medmcp_nnunet.tools._nn.predictor.FastPredictor` (large cases are chunked
  on the GPU instead of accumulated on the CPU) and hands the logits to nnU-Net's
  export pool through pipes, not ``/dev/shm``, which full-size logits overflow.
- ``num_epochs`` overrides the trainer's epoch count (SmaugLab's trainer, for one,
  has no ``_100epochs``-style variants).

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import importlib
import json
import multiprocessing
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from medmcp_nnunet.tools._sysinfo import available_cpus, shm_bytes

JsonDict = dict[str, Any]


def _shm_need(n: int, batch_bytes: int) -> int:
    """/dev/shm bytes the batch queues of ``n`` workers hold (see choose_num_workers)."""
    if n == 0:
        return 0
    return (max(6, n // 2) + max(3, n // 4) + 2) * batch_bytes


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
        return _shm_need(n, batch_bytes)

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


def choose_batch_transport(
    batch_bytes: int, workers: int, shm: int | None, start_method: str
) -> tuple[int, str, str]:
    """Workers and transport for the augmentation batches: ``(n, transport, note)``.

    ``"shm"`` (torch's shared memory) when the batch queues of ``workers`` fit in
    90 % of /dev/shm; otherwise ``"pipe"`` with all ``workers``, which needs the
    workers forked from this process (they inherit the pipe reducer). Only without
    fork does it fall back to fewer workers (:func:`choose_num_workers`).
    """
    if workers == 0:
        return 0, "none", "single-threaded augmentation"
    if shm is None or _shm_need(workers, batch_bytes) <= int(shm * 0.9):
        n, note = choose_num_workers(batch_bytes, workers, shm)
        return n, "shm", note
    if start_method == "fork":
        note = (
            f"{workers} augmentation workers; batches go through pipes because /dev/shm "
            f"({shm / 2**20:.0f} MiB) cannot hold their queues (~"
            f"{_shm_need(workers, batch_bytes) / 2**20:.0f} MiB)"
        )
        return workers, "pipe", note
    n, note = choose_num_workers(batch_bytes, workers, shm)
    return n, "shm", note


def run(request: JsonDict, update_state: Callable[[JsonDict], None]) -> JsonDict:
    """Run (or continue) one nnU-Net training + final validation.

    ``request`` keys: dataset_name, configuration, fold, trainer, plans, device,
    continue_training, checkpoint_every, num_workers (None = auto),
    pretrained_weights (None or path), npz, num_epochs (None = the trainer's).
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
    # Before initialize() (via maybe_load_checkpoint or run_training): the LR
    # schedule is built from num_epochs there.
    if request.get("num_epochs"):
        trainer.num_epochs = int(request["num_epochs"])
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
        workers = min(get_allowed_n_proc_DA(), max(1, available_cpus() - 1))
        explicit = ""
    else:
        workers = int(request["num_workers"])
        explicit = " (set explicitly)"
    n_workers, batch_transport, note = choose_batch_transport(
        batch_bytes, workers, shm_bytes(), multiprocessing.get_start_method()
    )
    note += explicit
    if batch_transport == "pipe":
        from medmcp_nnunet.tools._nn import transport

        transport.install()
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
            "batch_transport": batch_transport,
            "batch_size": int(cm.batch_size),
            "patch_size": [int(x) for x in cm.patch_size],
            "shm_bytes": shm_bytes(),
        }
    )
    if trainer.current_epoch < trainer.num_epochs:
        trainer.run_training()
    update_state({"status": "validating"})
    from medmcp_nnunet.tools._nn import transport
    from medmcp_nnunet.tools._nn.predictor import FastPredictor

    # perform_actual_validation looks the predictor class up in its module at call
    # time; the export pool it feeds pickles each case's logits in this process.
    trainer_module = importlib.import_module("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
    trainer_module.nnUNetPredictor = FastPredictor
    transport.install()
    trainer.perform_actual_validation(bool(request.get("npz", False)))

    summary_path = Path(trainer.output_folder) / "validation" / "summary.json"
    dice = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        dice = summary.get("foreground_mean", {}).get("Dice")
    sys.stdout.flush()
    return {"validation_dice": dice, "validation_summary": str(summary_path)}
