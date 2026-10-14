"""Find, export and install trained nnU-Net models.

A trained model is nnU-Net's results folder
``<results>/DatasetXXX_Name/<trainer>__<plans>__<configuration>/`` holding
``plans.json``, ``dataset.json`` and one ``fold_N/`` per trained fold with its
checkpoints. There is no model zoo to download from (the stack runs offline);
models come from training here or from a zip made by ``nnUNetv2_export_model_to_zip``
/ :func:`export_model`, installed with :func:`install_model`.
"""

import json
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

from medmcp_nnunet.tools import _jobs
from medmcp_nnunet.tools._paths import (
    DATASET_RE,
    NnunetDirs,
    find_dataset_name,
    model_folder_name,
    resolve_dirs,
)
from medmcp_nnunet.tools._proc import run_runner

JsonDict = dict[str, Any]


class ExportResult(TypedDict):
    """Result of export_model."""

    zip_path: str
    size_mb: float
    model_dir: str
    folds: list[str]
    _render: str


class InstallResult(TypedDict):
    """Result of install_model."""

    installed: list[dict[str, Any]]
    results_dir: str
    _render: str


def _read_json(path: Path) -> JsonDict:
    try:
        data: JsonDict = json.loads(path.read_text())
        return data
    except (OSError, json.JSONDecodeError):
        return {}


def describe_model(model_dir: Path) -> JsonDict:
    """Summarise one trained-model folder (dataset, trainer, folds, checkpoints...)."""
    parts = model_dir.name.split("__")
    trainer, plans, config = parts if len(parts) == 3 else ("?", "?", "?")
    ds: JsonDict = _read_json(model_dir / "dataset.json")
    labels: JsonDict = dict(ds.get("labels", {}))
    channels: JsonDict = dict(ds.get("channel_names", ds.get("modality", {})))
    folds: list[JsonDict] = []
    for fdir in sorted(model_dir.glob("fold_*")):
        if not fdir.is_dir():
            continue
        summary = _read_json(fdir / "validation" / "summary.json")
        dice = dict(summary.get("foreground_mean", {})).get("Dice") if summary else None
        folds.append(
            {
                "fold": fdir.name[len("fold_") :],
                "checkpoints": _jobs.checkpoints(fdir),
                "validation_dice": round(float(dice), 4)
                if isinstance(dice, (int, float))
                else None,
                "complete": (fdir / "checkpoint_final.pth").is_file(),
            }
        )
    return {
        "dataset": model_dir.parent.name,
        "trainer": trainer,
        "plans": plans,
        "configuration": config,
        "model_dir": str(model_dir),
        "channel_names": [str(channels[k]) for k in sorted(channels, key=lambda x: int(x))]
        if all(str(k).isdigit() for k in channels)
        else list(channels.values()),
        "labels": {str(k): v for k, v in labels.items()},
        "file_ending": ds.get("file_ending"),
        "folds": folds,
    }


def find_models(dirs: NnunetDirs, dataset: str | None = None) -> list[JsonDict]:
    """All trained-model folders under ``dirs.results`` (optionally one dataset)."""
    models: list[JsonDict] = []
    if not dirs.results.is_dir():
        return models
    for ddir in sorted(dirs.results.iterdir()):
        if not ddir.is_dir() or not DATASET_RE.match(ddir.name):
            continue
        if dataset is not None and ddir.name != dataset:
            continue
        for mdir in sorted(ddir.iterdir()):
            if mdir.is_dir() and mdir.name.count("__") == 2 and (mdir / "plans.json").is_file():
                models.append(describe_model(mdir))
    return models


def resolve_model_dir(
    dirs: NnunetDirs | None,
    model_dir: Path | None,
    dataset: str | None,
    configuration: str,
    trainer: str,
    plans: str,
) -> Path:
    """Locate a trained-model folder from an explicit path or dataset + identifiers.

    Raises:
        ValueError: neither ``model_dir`` nor ``dataset`` given.
        FileNotFoundError: the folder does not exist or lacks plans/dataset json.
    """
    if model_dir is not None:
        path = Path(model_dir).resolve()
        if path.name.startswith("fold_"):
            path = path.parent
    elif dataset is not None:
        if dirs is None:
            raise ValueError("Pass nnunet_dir (or model_dir): nnU-Net's folders are unknown.")
        name = find_dataset_name(dirs, dataset)
        path = dirs.results / name / model_folder_name(trainer, plans, configuration)
        if not path.is_dir():
            available = [m["model_dir"] for m in find_models(dirs, name)]
            raise FileNotFoundError(
                f"No trained model at {path}. Models for {name}: {available or 'none'}"
            )
    else:
        raise ValueError("Pass model_dir, or dataset (with configuration/trainer/plans).")
    for f in ("plans.json", "dataset.json"):
        if not (path / f).is_file():
            raise FileNotFoundError(f"{path} is not an nnU-Net model folder ({f} missing)")
    return path


def list_models(dataset: str | None = None, nnunet_dir: Path | None = None) -> dict[str, Any]:
    """List trained nnU-Net models and datasets in the workspace's nnU-Net folders.

    Scans ``<nnunet_dir>/results`` for trained models -- dataset, trainer, plans,
    configuration, input channels, labels, and per fold the checkpoints present and
    the validation Dice -- and ``<nnunet_dir>/raw`` / ``preprocessed`` for datasets
    and which configurations are preprocessed. Reads files only.

    Args:
        dataset: Restrict to one dataset (id or full name).
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``models`` (list of model summaries), ``datasets`` (raw/preprocessed state),
        and the resolved folders.
    """
    dirs = resolve_dirs(nnunet_dir)
    name = find_dataset_name(dirs, dataset) if dataset is not None else None
    datasets: list[JsonDict] = []
    names: set[str] = set()
    for base in (dirs.raw, dirs.preprocessed):
        if base.is_dir():
            names.update(p.name for p in base.iterdir() if p.is_dir() and DATASET_RE.match(p.name))
    for ds_name in sorted(names):
        if name is not None and ds_name != name:
            continue
        raw_json = _read_json(dirs.raw / ds_name / "dataset.json")
        pre = dirs.preprocessed / ds_name
        plans: dict[str, list[str]] = {}
        if pre.is_dir():
            for pf in sorted(pre.glob("*.json")):
                if pf.name in {"dataset.json", "dataset_fingerprint.json", "splits_final.json"}:
                    continue
                cfgs: JsonDict = dict(_read_json(pf).get("configurations", {}))
                plans[pf.stem] = [
                    c
                    for c, v in cfgs.items()
                    if (pre / str(dict(v).get("data_identifier", "\0"))).is_dir()
                ]
        datasets.append(
            {
                "dataset": ds_name,
                "num_training_cases": raw_json.get("numTraining"),
                "channel_names": list(dict(raw_json.get("channel_names", {})).values()),
                "labels": list(dict(raw_json.get("labels", {})).keys()),
                "preprocessed": plans,
            }
        )
    models = find_models(dirs, name)
    return {
        "nnunet_dir": dirs.describe(),
        "models": models,
        "datasets": datasets,
        "_render": (
            "DISPLAY RULES:\nShow models as a table: dataset, configuration, trainer, plans, "
            "folds (with validation Dice; mark folds without checkpoint_final as incomplete). "
            "Then list datasets with their preprocessed configurations. If nothing is found, "
            "say so and mention install_model (zip) or create_dataset + training.\n"
            "NEXT ACTION: ask what the user wants to do (predict, train, export)."
        ),
    }


def export_model(
    model_dir: Path | None = None,
    dataset: str | None = None,
    configuration: str = "3d_fullres",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    folds: list[str] | None = None,
    output_path: Path | None = None,
    include_best_checkpoint: bool = False,
    nnunet_dir: Path | None = None,
) -> ExportResult:
    """Export a trained model as a zip that nnU-Net (or install_model) can install.

    Uses nnU-Net's own exporter (``nnUNetv2_export_model_to_zip``), so the zip
    installs anywhere with ``nnUNetv2_install_pretrained_model_from_zip``. Only
    finished folds can be exported (each needs checkpoint_final.pth, progress.png
    and validation/summary.json).

    Args:
        model_dir: Trained-model folder (``.../DatasetXXX_Name/<trainer>__<plans>__<cfg>``).
        dataset: Alternatively a dataset id/name, combined with the next three.
        configuration: Configuration (default ``"3d_fullres"``).
        trainer: Trainer class name (default ``"nnUNetTrainer"``).
        plans: Plans identifier (default ``"nnUNetPlans"``).
        folds: Folds to include (default: every finished fold).
        output_path: Zip file to write (default ``<nnunet_dir>/exports/<model>.zip``).
        include_best_checkpoint: Also include checkpoint_best.pth.
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``ExportResult`` with the zip path and size.
    """
    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    path = resolve_model_dir(dirs, model_dir, dataset, configuration, trainer, plans)
    if path.parent.parent != dirs.results:
        raise ValueError(
            f"{path} is not inside {dirs.results}; nnU-Net's exporter only exports models "
            "from its results folder (pass the matching nnunet_dir)."
        )
    info = describe_model(path)
    finished = [f["fold"] for f in info["folds"] if f["complete"]]
    chosen = [str(f) for f in folds] if folds else finished
    if not chosen:
        raise FileNotFoundError(f"{path} has no finished fold (checkpoint_final.pth) to export.")
    for f in chosen:
        fdir = path / f"fold_{f}"
        for need in ("checkpoint_final.pth", "progress.png", "validation/summary.json"):
            if not (fdir / need).is_file():
                raise FileNotFoundError(f"{fdir / need} missing; fold {f} is not finished.")
    out = (
        Path(output_path)
        if output_path is not None
        else dirs.exports / f"{info['dataset']}__{path.name}.zip"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = ["checkpoint_final.pth"] + (
        ["checkpoint_best.pth"] if include_best_checkpoint else []
    )
    run_runner(
        "medmcp_nnunet.tools._run_cli",
        {
            "entry": "export",
            "dataset": info["dataset"],
            "output_file": str(out),
            "configurations": [info["configuration"]],
            "trainer": info["trainer"],
            "plans": info["plans"],
            "folds": chosen,
            "checkpoints": checkpoints,
        },
        env=dirs.env(),
    )
    return {
        "zip_path": str(out),
        "size_mb": round(out.stat().st_size / 2**20, 1),
        "model_dir": str(path),
        "folds": chosen,
        "_render": (
            "DISPLAY RULES:\nReport zip_path, size_mb and folds.\nRemind the user that "
            "trained weights inherit the license/consent terms of the training data before "
            "sharing.\nNEXT ACTION: stop."
        ),
    }


def _member_ok(name: str) -> bool:
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in name


def install_model(
    zip_path: Path, overwrite: bool = False, nnunet_dir: Path | None = None
) -> InstallResult:
    """Install a trained nnU-Net model from a zip into the workspace's results folder.

    Accepts zips made by ``nnUNetv2_export_model_to_zip`` / export_model (paths
    relative to nnU-Net's results folder: ``DatasetXXX_Name/<trainer>__<plans>__<cfg>/
    ...``). Equivalent to ``nnUNetv2_install_pretrained_model_from_zip``, with the
    archive checked first: every entry must stay inside the results folder, and an
    existing model is not replaced unless ``overwrite``. Using weights is subject to
    the license of the data they were trained on.

    Args:
        zip_path: The model zip (inside the workspace).
        overwrite: Replace model folders that already exist.
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``InstallResult`` listing the installed models (as list_models describes them).
    """
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Input not found: {zp}")
    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    with zipfile.ZipFile(zp) as zf:
        names = [i.filename for i in zf.infolist()]
        bad = [n for n in names if not _member_ok(n)]
        if bad:
            raise ValueError(f"Refusing zip with unsafe paths: {bad[:5]}")
        model_roots: set[tuple[str, str]] = set()
        for n in names:
            parts = PurePosixPath(n).parts
            if not parts or not DATASET_RE.match(parts[0]):
                raise ValueError(
                    f"Not an nnU-Net model zip: entry {n!r} is not under a DatasetXXX_Name folder"
                )
            if len(parts) >= 2 and parts[1].count("__") == 2:
                model_roots.add((parts[0], parts[1]))
        if not model_roots or not any(n.endswith(".pth") for n in names):
            raise ValueError(
                "Not an nnU-Net model zip: no <trainer>__<plans>__<cfg> folder with checkpoints"
            )
        total = sum(i.file_size for i in zf.infolist())
        free = shutil.disk_usage(dirs.results).free
        if total > free:
            raise OSError(
                f"Zip expands to {total / 2**30:.1f} GiB but only {free / 2**30:.1f} GiB is free"
            )
        existing = [dirs.results / d / m for d, m in model_roots if (dirs.results / d / m).exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"Already installed: {[str(e) for e in existing]}; pass overwrite=True to replace."
            )
        for e in existing:
            shutil.rmtree(e)
        t0 = time.monotonic()
        zf.extractall(dirs.results)
    installed = [describe_model(dirs.results / d / m) for d, m in sorted(model_roots)]
    return {
        "installed": installed,
        "results_dir": str(dirs.results),
        "_render": (
            "DISPLAY RULES:\nList each installed model: dataset, configuration, trainer, "
            "folds, channel_names (the inputs predict expects, in order) and labels. "
            f"Installed in {time.monotonic() - t0:.0f}s.\n"
            "NEXT ACTION: offer to run predict with it."
        ),
    }
