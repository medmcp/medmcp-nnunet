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


def _spacing_equal(a: list[float], b: list[float]) -> bool:
    """nnU-Net's own test (np.allclose, default tolerances): it refuses anything else."""
    return len(a) == len(b) and bool(np.allclose(a, b))


def _fmt(values: list[float]) -> str:
    return "[" + ", ".join(f"{v:g}" for v in values) + "]"


def _first3(info: JsonDict) -> JsonDict:
    """Geometry of the first three axes (the per-volume geometry of a 4D file)."""
    d = info["dim"]
    direction = info["direction"]
    if d == 4:  # 4x4 matrix, keep the spatial 3x3 block
        direction = [direction[r * 4 + c] for r in range(3) for c in range(3)]
    return {
        **info,
        "size": info["size"][:3],
        "spacing": info["spacing"][:3],
        "origin": info["origin"][:3],
        "direction": direction,
    }


def _split_4d(src: str, dsts: list[Path]) -> None:
    img = sitk.ReadImage(src)
    size = list(img.GetSize())
    for i, dst in enumerate(dsts):
        vol = sitk.Extract(img, [*size[:3], 0], [0, 0, 0, i])
        sitk.WriteImage(vol, str(dst), True)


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

    n_channels = len(channel_names)
    found_values: set[int] = set()
    for case in cases:
        cid = case["case_id"]
        try:
            infos = [_info(p) for p in case["images"]]
            linfo = _info(case["label"])
        except Exception as exc:
            errors.append(f"{cid}: cannot read: {exc}")
            continue
        if len(infos) == 1 and n_channels > 1:
            # One 4D file holding every channel (MSD layout): split when writing.
            info = infos[0]
            n_vol = info["size"][3] if info["dim"] == 4 else 1
            if n_vol != n_channels:
                errors.append(
                    f"{cid}: one file for {n_channels} channels {channel_names}, but "
                    f"{Path(case['images'][0]).name} is {info['dim']}D"
                    + (f" with {n_vol} volumes" if info["dim"] == 4 else "")
                    + f". Pass one file per channel, or a 4D file with {n_channels} volumes."
                )
                continue
            case["split_4d"] = True
            infos = [_first3(info)] * n_channels
        for ch, path, info in zip(channel_names, case["images"] * n_channels, infos, strict=False):
            if info["dim"] == 4 and not case.get("split_4d"):
                n_vol = info["size"][3]
                errors.append(
                    f"{cid}/{ch}: {Path(path).name} is 4D with {n_vol} volumes; nnU-Net needs "
                    "one 3D file per channel. If the volumes are channels (e.g. T2 and ADC), "
                    f"pass {n_vol} channel_names and the file is split automatically; "
                    "otherwise extract the volume you want first."
                )
                continue
            if info["components"] != 1:
                errors.append(
                    f"{cid}/{ch}: has {info['components']} components (RGB or vector image); "
                    "one scalar channel per file expected"
                )
            if info["size"] != linfo["size"]:
                errors.append(
                    f"{cid}/{ch}: shape {info['size']} != label shape {linfo['size']}. Every "
                    "channel must lie on the label's voxel grid: register/resample this "
                    "channel onto the label (or the label onto it) first."
                )
            elif not _spacing_equal(info["spacing"], linfo["spacing"]):
                errors.append(
                    f"{cid}/{ch}: spacing {_fmt(info['spacing'])} differs from the label's "
                    f"{_fmt(linfo['spacing'])} although the shapes match; nnU-Net refuses "
                    "this. Fix the header of the wrong file, or resample the label onto the "
                    "image (nearest neighbour)."
                )
            else:
                which = [
                    name
                    for name, key in (("origin", "origin"), ("direction", "direction"))
                    if not _close(info[key], linfo[key])
                ]
                if which:
                    warnings.append(
                        f"{cid}/{ch}: {' and '.join(which)} differ from the label's. nnU-Net "
                        "trains on the voxel arrays and only warns; check in the viewer that "
                        "the label lies on the image (a flipped axis would teach a wrong "
                        "segmentation)."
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
        found_values.update(int(v) for v in values)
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

    if any(v < 0 or v >= n_labels for v in found_values):
        vals = sorted(found_values)
        shown = ", ".join(map(str, vals[:40])) + (" ..." if len(vals) > 40 else "")
        errors.insert(
            0,
            f"The label maps contain the values {{{shown}}} ({len(vals)} distinct), but "
            f"label_names has {n_labels} entries (values 0..{n_labels - 1}). nnU-Net needs "
            "consecutive values 0..N-1, one name per value: relabel the maps to consecutive "
            "values (or merge the classes you do not need), or name every value in "
            "label_names if they are already consecutive.",
        )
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
        if case.get("split_4d"):  # written as new files, also in symlink mode
            _split_4d(
                case["images"][0],
                [images_tr / f"{cid}_{i:04d}{ending}" for i in range(n_channels)],
            )
        else:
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
