"""Validate and assemble an nnU-Net raw dataset (child side of create_dataset).

Runs out of process because it reads every image with SimpleITK, whose ITK layer
can print warnings outside Python's control; see :mod:`medmcp_nnunet.tools._proc`.

Excluded from pyright: SimpleITK ships no type stubs.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from medmcp_nnunet.tools._proc import runner_main

JsonDict = dict[str, Any]

# Geometry tolerances, as in nnU-Net's verify_dataset_integrity.
_ATOL = 1e-3


def _info(path: str) -> JsonDict:
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return {
        "size": list(reader.GetSize()),
        "spacing": list(reader.GetSpacing()),
        "origin": list(reader.GetOrigin()),
        "direction": list(reader.GetDirection()),
        "components": reader.GetNumberOfComponents(),
        "dim": reader.GetDimension(),
    }


def _close(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and bool(np.allclose(a, b, atol=_ATOL, rtol=1e-3))


def _place(src: str, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(src, dst)
    else:
        shutil.copyfile(src, dst)


def _build(req: JsonDict) -> JsonDict:
    cases: list[JsonDict] = req["cases"]  # [{"case_id", "images": [...], "label"}]
    channel_names: list[str] = req["channel_names"]
    label_names: list[str] = req["label_names"]
    ending: str = req["file_ending"]
    target = Path(req["dataset_dir"])
    n_labels = len(label_names)

    errors: list[str] = []
    warnings: list[str] = []
    label_counts = np.zeros(n_labels, dtype=np.int64)
    sizes: list[list[int]] = []
    spacings: list[list[float]] = []

    for case in cases:
        cid = case["case_id"]
        try:
            infos = [_info(p) for p in case["images"]]
            linfo = _info(case["label"])
        except Exception as exc:
            errors.append(f"{cid}: cannot read: {exc}")
            continue
        for ch, info in zip(channel_names, infos, strict=True):
            if info["components"] != 1:
                errors.append(
                    f"{cid}/{ch}: has {info['components']} components; "
                    "one scalar channel per file expected"
                )
            if info["size"] != linfo["size"]:
                errors.append(f"{cid}/{ch}: shape {info['size']} != label shape {linfo['size']}")
            elif not (
                _close(info["spacing"], linfo["spacing"])
                and _close(info["origin"], linfo["origin"])
                and _close(info["direction"], linfo["direction"])
            ):
                warnings.append(
                    f"{cid}/{ch}: geometry (spacing/origin/direction) differs from the label"
                )
        if infos and any(i["dim"] != infos[0]["dim"] for i in infos):
            errors.append(f"{cid}: channels have different dimensionality")
        try:
            arr = sitk.GetArrayFromImage(sitk.ReadImage(case["label"]))
            values = np.unique(arr)
        except Exception as exc:
            errors.append(f"{cid}: cannot read label: {exc}")
            continue
        if not np.all(np.equal(np.mod(values, 1), 0)):
            errors.append(f"{cid}: label map has non-integer values")
            continue
        bad = [int(v) for v in values if v < 0 or v >= n_labels]
        if bad:
            errors.append(
                f"{cid}: label values {bad[:10]} not in 0..{n_labels - 1} "
                f"(label_names has {n_labels} entries)"
            )
            continue
        counts = np.bincount(arr.astype(np.int64).ravel(), minlength=n_labels)
        label_counts += counts[:n_labels]
        sizes.append([int(s) for s in linfo["size"]])
        spacings.append([float(s) for s in linfo["spacing"]])
        if len(errors) > 50:
            break

    missing = [label_names[i] for i in range(1, n_labels) if label_counts[i] == 0]
    if missing and not errors:
        warnings.append(f"labels never present in any case: {missing}")
    if errors:
        return {"created": False, "errors": errors[:50], "warnings": warnings[:50]}

    images_tr = target / "imagesTr"
    labels_tr = target / "labelsTr"
    if target.exists():
        shutil.rmtree(target)
    images_tr.mkdir(parents=True)
    labels_tr.mkdir(parents=True)
    mode = req.get("copy_mode", "copy")
    for case in cases:
        cid = case["case_id"]
        for i, src in enumerate(case["images"]):
            _place(src, images_tr / f"{cid}_{i:04d}{ending}", mode)
        _place(case["label"], labels_tr / f"{cid}{ending}", mode)

    dataset_json = {
        "channel_names": {str(i): n for i, n in enumerate(channel_names)},
        "labels": {n: i for i, n in enumerate(label_names)},
        "numTraining": len(cases),
        "file_ending": ending,
        "name": req["dataset_name"],
        "description": req.get("description") or "",
        "converted_by": "medmcp-nnunet create_dataset",
        "medmcp_sources": {
            c["case_id"]: {"images": c["images"], "label": c["label"]} for c in cases
        },
    }
    (target / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    sz = np.array(sizes)
    sp = np.array(spacings)
    return {
        "created": True,
        "errors": [],
        "warnings": warnings[:50],
        "num_cases": len(cases),
        "median_shape": [int(x) for x in np.median(sz, axis=0)],
        "median_spacing": [round(float(x), 4) for x in np.median(sp, axis=0)],
        "label_voxel_counts": {label_names[i]: int(label_counts[i]) for i in range(n_labels)},
    }


if __name__ == "__main__":
    runner_main(_build)
