"""MedMCP's file convention as this stack applies it (see ``_outputs`` and NAMING.md).

- A predicted segmentation is an image derivative: it goes beside the case's first
  channel file as ``<stem>_desc-<method>_dseg<ending>``, with a ``_dseg.tsv`` that
  names its labels and a ``.json`` sidecar. ``<method>`` is ``nnunet`` + the
  dataset id (``nnunet004``), plus the configuration when it is not ``3d_fullres``
  and the plans / trainer when they are not nnU-Net's defaults, so two models never
  write the same name. Softmax probabilities (``save_probabilities``) are
  ``<stem>_desc-<method>_probseg.npz`` (+ nnU-Net's ``.pkl``).
- A packaged model or training package is a result: ``results/medmcp/nnunet/``.
- nnU-Net's own folders are workspace state (see :mod:`._paths`).
"""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from medmcp_nnunet import _outputs
from medmcp_nnunet.tools._paths import DATASET_RE

#: ``<stack>`` in ``results/medmcp/<stack>/`` and in the sidecars' ``GeneratedBy``.
STACK = "nnunet"

#: nnU-Net's defaults, left out of the ``desc-`` value.
_DEFAULT_CONFIGURATION = "3d_fullres"
_DEFAULT_TRAINER = "nnUNetTrainer"
_DEFAULT_PLANS = "nnUNetPlans"
_CONFIG_TAGS = {"3d_fullres": "", "3d_lowres": "lowres", "2d": "2d"}

#: A segmentation some MedMCP tool derived (``X_desc-nnunet004_dseg.nii.gz``): never a
#: case to segment, even when it lies in the folder the cases are read from.
_DERIVED_SEG = re.compile(r"_desc-[A-Za-z0-9]+_(dseg|mask|probseg)$")


def workspace() -> Path | None:
    """The workspace, or None (never an error: then the tools work without one)."""
    try:
        return _outputs.workspace_root()
    except OSError:
        return None


def method_desc(dataset: str, configuration: str, trainer: str, plans: str) -> str:
    """The ``desc-`` value of a model: ``nnunet004``, ``nnunet004lowres``, ``nnunet0042d``...

    ``nnunet`` + the dataset's three-digit id (its name when it has none), then the
    configuration unless it is ``3d_fullres``, the plans unless ``nnUNetPlans``
    (``nnUNetResEncUNetMPlans`` -> ``resencunetm``) and the trainer unless
    ``nnUNetTrainer`` (``nnUNetTrainer_250epochs`` -> ``250epochs``).
    """
    m = DATASET_RE.match(dataset)
    parts = ["nnunet", m[1] if m else dataset]
    if configuration != _DEFAULT_CONFIGURATION:
        parts.append(_CONFIG_TAGS.get(configuration, configuration))
    if plans not in {_DEFAULT_PLANS, "?"}:
        parts.append(plans.removeprefix("nnUNet").removesuffix("Plans") or plans)
    if trainer not in {_DEFAULT_TRAINER, "?"}:
        parts.append(trainer.removeprefix(_DEFAULT_TRAINER) or trainer)
    return _outputs.method_value("".join(parts))


def label_names(dataset_json: Mapping[str, Any]) -> dict[int, str]:
    """Label value -> name of the label maps a model writes, from its ``dataset.json``.

    Plain labels (``{"background": 0, "liver": 1}``, or MSD's ``{"1": "liver"}``) map
    directly; a region-based model (label values are lists) writes region *i* as
    ``regions_class_order[i]``.
    """
    raw: object = dataset_json.get("labels")
    if not isinstance(raw, dict):
        return {}
    labels = cast("dict[str, object]", raw)
    out: dict[int, str] = {}
    order: object = dataset_json.get("regions_class_order")
    if any(isinstance(v, list) for v in labels.values()) and isinstance(order, list):
        values = cast("list[object]", order)
        regions = [name for name, v in labels.items() if v != 0 and v != [0]]
        for name, value in zip(regions, values, strict=False):
            if isinstance(value, int):
                out[value] = name
        return out
    for key, value in labels.items():
        if isinstance(value, int) and not isinstance(value, bool):
            out[value] = key
        elif str(key).isdigit() and isinstance(value, str):
            out[int(key)] = value
    out.pop(0, None)
    return out


def model_labels(model_dir: Path) -> dict[int, str]:
    """:func:`label_names` of a model folder's ``dataset.json`` (empty when unreadable)."""
    try:
        data: object = json.loads((model_dir / "dataset.json").read_text())
    except (OSError, ValueError):
        return {}
    return label_names(cast("dict[str, Any]", data)) if isinstance(data, dict) else {}


def derived_folder(source: str | Path, output_dir: str | Path | None) -> Path:
    """Where a derivative of *source* goes: *output_dir*, else beside it (see ``_outputs``)."""
    return _outputs.derived_folder(source, output_dir, workspace())


def is_derived_segmentation(path: str | Path) -> bool:
    """Whether a file is a MedMCP segmentation (``_desc-X_dseg`` / ``_mask`` / ``_probseg``)."""
    return bool(_DERIVED_SEG.search(_outputs.split_extension(Path(path).name)[0]))


def result_file(what: str, ext: str, output_path: Path | None, fallback_dir: Path) -> Path:
    """A result's path: *output_path* as given, else ``results/medmcp/nnunet/<what><ext>``.

    Without a workspace (nnU-Net's folders named directly, nothing mounted) it goes
    to *fallback_dir* instead of the current folder.
    """
    if output_path is not None:
        out = Path(output_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    ws = workspace()
    if ws is None:
        return _outputs.result_path(STACK, what, ext, output_dir=fallback_dir)
    return _outputs.result_path(STACK, what, ext, workspace=ws)


def record_prediction(
    seg: str | Path,
    *,
    sources: Sequence[str],
    tool: str,
    parameters: Mapping[str, object],
    labels: Mapping[int, str],
    probabilities: str | Path | None = None,
) -> dict[str, str | None]:
    """Write what belongs beside a predicted label map: its sidecar and label table.

    Also the sidecar of its ``_probseg.npz`` when that was written.

    Returns:
        ``sidecar``, ``label_table`` (None without labels) and ``probabilities``
        (the ``.npz``, None when there is none).
    """
    sidecar = _outputs.write_sidecar(
        seg, stack=STACK, tool=tool, sources=list(sources), parameters=parameters
    )
    table = _outputs.write_label_table(seg, labels) if labels else None
    npz: Path | None = None
    if probabilities is not None and Path(str(probabilities) + ".npz").is_file():
        npz = Path(str(probabilities) + ".npz")
        _outputs.write_sidecar(
            npz,
            stack=STACK,
            tool=tool,
            sources=list(sources),
            parameters=parameters,
            extra={
                "Description": "softmax probabilities per class (nnU-Net .npz, with its .pkl)",
                "Labels": {str(k): v for k, v in sorted(labels.items())},
            },
        )
    return {
        "sidecar": str(sidecar),
        "label_table": str(table) if table else None,
        "probabilities": str(npz) if npz else None,
    }
