"""Run one of nnU-Net's own command-line entry points in a child process.

Request: ``{"entry": "plan_and_preprocess", "argv": [...]}`` or
``{"entry": "export", ...export_pretrained_model kwargs...}``. nnU-Net's output
goes to the log file the parent chose (see :func:`_proc.run_runner`).

Excluded from pyright: nnU-Net ships no type stubs.
"""

import sys
from typing import Any

from medmcp_nnunet.tools._proc import runner_main

JsonDict = dict[str, Any]


def _run(req: JsonDict) -> JsonDict:
    entry = req["entry"]
    if entry == "plan_and_preprocess":
        from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import (
            plan_and_preprocess_entry,
        )

        sys.argv = ["nnUNetv2_plan_and_preprocess", *req["argv"]]
        plan_and_preprocess_entry()
        return {}
    if entry == "export":
        from nnunetv2.model_sharing.model_export import export_pretrained_model

        export_pretrained_model(
            dataset_name_or_id=req["dataset"],
            output_file=req["output_file"],
            configurations=tuple(req["configurations"]),
            trainer=req["trainer"],
            plans_identifier=req["plans"],
            folds=tuple(f if f == "all" else int(f) for f in req["folds"]),
            strict=True,
            save_checkpoints=tuple(req["checkpoints"]),
            export_crossval_predictions=False,
        )
        return {}
    raise ValueError(f"unknown entry {entry!r}")


if __name__ == "__main__":
    runner_main(_run)
