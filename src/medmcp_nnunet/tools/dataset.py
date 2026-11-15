"""Create nnU-Net datasets and run nnU-Net's planning and preprocessing."""

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from medmcp_nnunet.tools._paths import (
    DATASET_RE,
    check_input_file,
    find_dataset_name,
    image_ending,
    image_stem,
    resolve_dirs,
)
from medmcp_nnunet.tools._proc import read_tail, run_runner
from medmcp_nnunet.tools._sysinfo import available_cpus

# nnUNetv2_plan_and_preprocess's per-configuration -np defaults (2.8.1); -npfp is 8.
_NNUNET_DEFAULT_NP = {"2d": 8, "3d_fullres": 4, "3d_lowres": 8}

JsonDict = dict[str, Any]

Planner = Literal[
    "ExperimentPlanner", "nnUNetPlannerResEncM", "nnUNetPlannerResEncL", "nnUNetPlannerResEncXL"
]
# The plans identifier each planner writes (nnunetv2 2.8: experiment_planners/).
PLANS_FOR_PLANNER: dict[str, str] = {
    "ExperimentPlanner": "nnUNetPlans",
    "nnUNetPlannerResEncM": "nnUNetResEncUNetMPlans",
    "nnUNetPlannerResEncL": "nnUNetResEncUNetLPlans",
    "nnUNetPlannerResEncXL": "nnUNetResEncUNetXLPlans",
}
_SUPPORTED_ENDINGS = (".nii.gz", ".nii", ".nrrd", ".mha", ".gipl")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
_CASE_RE = re.compile(r"[^A-Za-z0-9_\-]+")
# Trailing label-file suffixes stripped from derived case ids (see _case_ids).
_LABEL_SUFFIX = re.compile(r"(?:[_\-](?:seg|dseg|segmentation|label|labels|mask|msk|gt))+$", re.I)
#: nnU-Net's default split is a 5-fold cross-validation (sklearn KFold), which fails
#: with fewer cases than folds.
MIN_CASES_FOR_CV = 5


class CreateDatasetResult(TypedDict):
    """Result of create_dataset."""

    created: bool
    dataset: str
    dataset_dir: str
    num_cases: int
    channel_names: list[str]
    label_names: list[str]
    file_ending: str
    median_shape_xyz: list[int]
    median_spacing_xyz: list[float]
    label_voxel_counts: dict[str, int]
    errors: list[str]
    warnings: list[str]
    _render: str


class PlanResult(TypedDict):
    """Result of plan_and_preprocess."""

    dataset: str
    plans: str
    configurations: dict[str, dict[str, Any]]
    preprocessed_configurations: list[str]
    elapsed_sec: float
    log: str
    warnings: list[str]
    _render: str


def _clean_id(text: str) -> str:
    return _CASE_RE.sub("_", text).strip("_")


def _case_ids(images: list[list[str]], labels: list[str], given: list[str] | None) -> list[str]:
    """Case identifiers for nnU-Net's file names.

    nnU-Net's preprocessed dataset tells images from segmentations by the
    ``_seg`` suffix (``<case>.b2nd`` vs ``<case>_seg.b2nd``), so a case id ending in
    ``_seg`` silently disappears from training ("n_samples=0"). Label-like suffixes
    are therefore stripped from derived ids, and refused in explicit ones.
    """
    if given is not None:
        if len(given) != len(labels):
            raise ValueError(f"case_ids has {len(given)} entries but there are {len(labels)} cases")
        ids = [_clean_id(c) for c in given]
        bad = [i for i in ids if i.lower().endswith("_seg")]
        if bad:
            raise ValueError(f"case ids must not end in '_seg' (nnU-Net reserves it): {bad[:5]}")
    else:
        ids = [_LABEL_SUFFIX.sub("", _clean_id(image_stem(Path(lab)))) for lab in labels]
        if len(set(ids)) != len(ids) or not all(ids):
            ids = [_clean_id(image_stem(Path(c[0]))) for c in images]
            if ids and all(i.endswith("_0000") for i in ids):
                ids = [i[:-5] for i in ids]
            ids = [_LABEL_SUFFIX.sub("", i) for i in ids]
        if len(set(ids)) != len(ids) or not all(ids):
            # One folder per case with the same file names (case_00001/imaging.nii.gz
            # and segmentation.nii.gz, as in KiTS): the folder is the case.
            ids = [_clean_id(Path(lab).parent.name) for lab in labels]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError(
            "Could not derive unique case ids from the file names; pass case_ids explicitly."
        )
    return ids


_CHANNEL_SUFFIX = re.compile(r"^(?P<case>.+)_(?P<ch>\d{4})$")


def _images_in(folder: Path) -> list[Path]:
    """Image files in *folder*, without hidden files (macOS ``._`` forks)."""
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and image_ending(p) in _SUPPORTED_ENDINGS
    )


def _names_from_json(meta: JsonDict) -> tuple[list[str] | None, list[str] | None]:
    """Channel and label names from an MSD or nnU-Net v2 ``dataset.json``.

    Raises:
        ValueError: the legend's values are not consecutive (nnU-Net needs 0..N-1).
    """
    channels: list[str] | None = None
    channels_raw: object = meta.get("channel_names") or meta.get("modality")
    if isinstance(channels_raw, dict) and channels_raw:
        items = [(str(k), str(v)) for k, v in cast("dict[object, object]", channels_raw).items()]
        if all(k.isdigit() for k, _ in items):
            channels = [v for _, v in sorted(items, key=lambda kv: int(kv[0]))]
    labels: list[str] | None = None
    labels_raw: object = meta.get("labels")
    if isinstance(labels_raw, dict) and labels_raw:
        pairs: list[tuple[int, str]] = []
        for k, v in cast("dict[object, object]", labels_raw).items():
            if str(k).isdigit():  # MSD: {"0": "background", "1": "Anterior"}
                pairs.append((int(str(k)), str(v)))
            elif isinstance(v, int):  # nnU-Net v2: {"background": 0, "anterior": 1}
                pairs.append((v, str(k)))
        pairs.sort()
        values = [v for v, _ in pairs]
        if pairs and values == list(range(len(pairs))):
            labels = [name for _, name in pairs]
            labels[0] = "background"
        elif pairs:
            raise ValueError(
                f"dataset.json's labels have the values {values}, which are not consecutive; "
                f"nnU-Net needs 0..{len(values) - 1}. Relabel the label maps so the values are "
                "consecutive (e.g. "
                + ", ".join(f"{v}->{i}" for i, v in enumerate(values) if v != i)
                + ") and pass label_names in that order."
            )
    return channels, labels


def _cases_from_folder(
    source_dir: Path,
) -> tuple[list[list[str] | str], list[str], list[str] | None, list[str] | None]:
    """Pair images and labels in a folder laid out as MSD or nnU-Net raw data.

    ``<source_dir>/imagesTr`` and ``<source_dir>/labelsTr``: either one image per
    case with the label's file name (MSD), or ``<case>_0000``, ``<case>_0001`` …
    per channel (nnU-Net v2). Channel and label names come from
    ``dataset.json`` when it is there.
    """
    images_dir, labels_dir = source_dir / "imagesTr", source_dir / "labelsTr"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"{source_dir} has no imagesTr/ and labelsTr/ folders; pass images and labels "
            "as lists instead."
        )
    label_files = _images_in(labels_dir)
    if not label_files:
        raise ValueError(f"no label files in {labels_dir}")
    by_case: dict[str, dict[int, Path]] = {}
    plain: dict[str, Path] = {}
    for img in _images_in(images_dir):
        stem = image_stem(img)
        match = _CHANNEL_SUFFIX.match(stem)
        if match:
            by_case.setdefault(match["case"], {})[int(match["ch"])] = img
        plain[stem] = img
    channels: list[str] | None = None
    names: list[str] | None = None
    meta_path = source_dir / "dataset.json"
    if meta_path.is_file():
        try:
            meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        if isinstance(meta, dict):
            channels, names = _names_from_json(cast("JsonDict", meta))
    images: list[list[str] | str] = []
    labels: list[str] = []
    missing: list[str] = []
    bad_channels: list[str] = []
    for lab in label_files:
        case = image_stem(lab)
        if case in by_case:
            chans = by_case[case]
            if (channels is not None and len(channels) > 1) or len(chans) > 1:
                want = set(range(len(channels))) if channels else set(range(max(chans) + 1))
                lost = sorted(want - set(chans))
                extra = sorted(set(chans) - want)
                if lost or extra:
                    bad_channels.append(
                        f"{case}: "
                        + (f"missing {', '.join(f'{case}_{i:04d}' for i in lost)}" if lost else "")
                        + ("; " if lost and extra else "")
                        + (f"extra {', '.join(f'{case}_{i:04d}' for i in extra)}" if extra else "")
                    )
                    continue
            images.append([str(chans[i]) for i in sorted(chans)])
        elif case in plain:
            images.append([str(plain[case])])
        else:
            missing.append(lab.name)
            continue
        labels.append(str(lab))
    if missing:
        raise ValueError(
            f"{len(missing)} label file(s) have no image in {images_dir}: {missing[:5]}"
        )
    if bad_channels:
        n = len(channels) if channels else "the same number of"
        raise ValueError(
            f"Every case needs {n} channel files (<case>_0000, <case>_0001, ...); "
            f"{len(bad_channels)} case(s) differ: {'; '.join(bad_channels[:10])}. Add the "
            "missing files or remove the extra ones (or leave those cases out)."
        )
    return images, labels, channels, names


def create_dataset(
    dataset_id: int,
    dataset_name: str,
    images: list[list[str] | str] | None = None,
    labels: list[str] | None = None,
    channel_names: list[str] | None = None,
    label_names: list[str] | None = None,
    source_dir: Path | None = None,
    case_ids: list[str] | None = None,
    copy_mode: Literal["copy", "symlink"] = "copy",
    description: str | None = None,
    overwrite: bool = False,
    nnunet_dir: Path | None = None,
) -> CreateDatasetResult:
    """Assemble an nnU-Net training dataset (``DatasetXXX_Name``) from image/label files.

    Validates every case first -- all files readable, each channel the same shape
    as its label (geometry differences are reported as warnings), label values
    within ``label_names`` -- and only then writes
    ``<nnunet_dir>/raw/DatasetXXX_Name/{imagesTr,labelsTr,dataset.json}`` with
    nnU-Net's ``<case>_<channel:04d>`` file naming. Nothing is written if any case
    fails validation; the errors are returned.

    For a folder that already has ``imagesTr/`` and ``labelsTr/`` (Medical
    Segmentation Decathlon, nnU-Net raw data, most public datasets) pass
    ``source_dir`` instead of ``images`` and ``labels``: the cases are paired by
    file name, and ``channel_names``/``label_names`` are read from its
    ``dataset.json`` unless given. Never build the file lists with a script.

    Args:
        dataset_id: Integer id 1-999 (becomes the three-digit XXX). Must not clash
            with an existing, differently named dataset.
        dataset_name: Short name, letters/digits/underscore/hyphen (e.g.
            ``"Hippocampus"``).
        source_dir: A folder with ``imagesTr/`` and ``labelsTr/`` (and usually
            ``dataset.json``); replaces ``images`` and ``labels``.
        images: One entry per case: the list of that case's channel files, in the
            order of ``channel_names`` (a single-channel dataset still uses
            ``[["a.nii.gz"], ["b.nii.gz"], ...]``). Every case needs every channel.
        labels: One label map per case, same order as ``images``. Integer values
            0..len(label_names)-1, same shape as the images.
        channel_names: Name of each input channel, e.g. ``["T1", "FLAIR"]``. A
            channel named ``"CT"`` gets nnU-Net's CT intensity normalisation; any
            other name gets per-image z-scoring.
        label_names: Name of each label value, index = value; index 0 must be
            ``"background"``, e.g. ``["background", "anterior", "posterior"]``.
        case_ids: Optional case identifiers (default: derived from label file names).
        copy_mode: ``"copy"`` (default) or ``"symlink"`` to the original files
            (saves space; the originals must then stay in place).
        description: Free text stored in dataset.json.
        overwrite: Replace an existing dataset folder with the same name.
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``CreateDatasetResult``: ``created``, the dataset folder, case count, median
        shape/spacing, voxel count per label, and any ``errors`` / ``warnings``.

    Raises:
        ValueError: inconsistent arguments (counts, names, id clash).
        FileNotFoundError: an input file does not exist.
        FileExistsError: the dataset exists and ``overwrite`` is False.
    """
    if not 1 <= int(dataset_id) <= 999:
        raise ValueError("dataset_id must be between 1 and 999")
    if not _NAME_RE.match(dataset_name):
        raise ValueError("dataset_name may contain only letters, digits, '_' and '-'")
    full_name = f"Dataset{int(dataset_id):03d}_{dataset_name}"
    if not DATASET_RE.match(full_name):
        raise ValueError(f"invalid dataset name {full_name}")
    if source_dir is not None:
        if images or labels:
            raise ValueError("pass either source_dir or images and labels, not both")
        images, labels, json_channels, json_labels = _cases_from_folder(Path(source_dir))
        if (
            channel_names
            and json_channels
            and list(channel_names) != json_channels
            and sorted(channel_names) == sorted(json_channels)
        ):
            raise ValueError(
                f"channel_names {list(channel_names)} reorders the channels of "
                f"{source_dir}/dataset.json {json_channels}: there, file _0000 is "
                f"{json_channels[0]!r}. Files are taken in dataset.json's order, so this "
                "would train on mislabelled channels. Leave channel_names out, or pass them "
                f"in dataset.json's order {json_channels}."
            )
        channel_names = channel_names or json_channels
        label_names = label_names or json_labels
        if not channel_names or not label_names:
            raise ValueError(
                f"{source_dir} has no dataset.json naming the channels and labels; pass "
                'channel_names (e.g. ["T1"]) and label_names (e.g. ["background", "lesion"]).'
            )
    if images is None or labels is None:
        raise ValueError("pass source_dir, or images and labels")
    if channel_names is None or label_names is None:
        raise ValueError("pass channel_names and label_names")
    if len(images) != len(labels):
        raise ValueError(f"{len(images)} image cases but {len(labels)} labels")
    if not images:
        raise ValueError("no cases given")
    if not channel_names:
        raise ValueError("channel_names must name at least one channel")
    if len(label_names) < 2 or label_names[0].strip().lower() != "background":
        raise ValueError('label_names must start with "background" and name at least one label')
    if len(set(label_names)) != len(label_names):
        raise ValueError("label_names must be unique")
    cases_in: list[list[str]] = []
    for i, case in enumerate(images):
        chans = [case] if isinstance(case, str) else list(case)
        # One 4D file for several channels (MSD's layout) is split by the runner,
        # which checks that it holds one volume per channel.
        if len(chans) != len(channel_names) and len(chans) != 1:
            raise ValueError(
                f"case {i} ({labels[i] if i < len(labels) else '?'}) has {len(chans)} channel "
                f"file(s) but channel_names has {len(channel_names)}: {list(channel_names)}"
            )
        cases_in.append([str(Path(c).resolve()) for c in chans])
    label_paths = [str(Path(lab).resolve()) for lab in labels]
    for p in [p for c in cases_in for p in c] + label_paths:
        check_input_file(p)
    all_files = [p for c in cases_in for p in c] + label_paths
    ending_count = Counter(image_ending(Path(p)) for p in all_files)
    unsupported = sorted(e for e in ending_count if e not in _SUPPORTED_ENDINGS)
    if unsupported:
        raise ValueError(
            f"nnU-Net cannot read {', '.join(unsupported)} files (supported: "
            f"{', '.join(_SUPPORTED_ENDINGS)}). Convert them to .nii.gz first (for .mhd/.raw, "
            ".mha keeps the same MetaImage data in one file)."
        )
    if len(ending_count) != 1:
        # The most common format wins; on a tie the compressed NIfTI.
        (main, _), *rest = sorted(
            ending_count.items(), key=lambda kv: (kv[1], kv[0] == ".nii.gz"), reverse=True
        )
        raise ValueError(
            f"All images and labels must share one file format (nnU-Net reads one ending per "
            f"dataset); found {dict(ending_count)}. Convert the {', '.join(e for e, _ in rest)} "
            f"files to {main} first."
        )
    ending = next(iter(ending_count))
    ids = _case_ids(cases_in, label_paths, case_ids)

    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    prefix = f"Dataset{int(dataset_id):03d}_"
    for base in (dirs.raw, dirs.preprocessed, dirs.results):
        for p in base.iterdir():
            if p.name.startswith(prefix) and p.name != full_name:
                raise ValueError(
                    f"Dataset id {int(dataset_id)} is already used by {p.name} ({base}); "
                    "choose another id."
                )
    target = dirs.raw / full_name
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it.")

    result = run_runner(
        "medmcp_nnunet.tools._run_dataset",
        {
            "cases": [
                {"case_id": cid, "images": imgs, "label": lab}
                for cid, imgs, lab in zip(ids, cases_in, label_paths, strict=True)
            ],
            "channel_names": channel_names,
            "label_names": label_names,
            "file_ending": ending,
            "dataset_dir": str(target),
            "dataset_name": full_name,
            "description": description,
            "copy_mode": copy_mode,
        },
    )
    created = bool(result.get("created"))
    warnings = list(result.get("warnings", []))
    if created and len(ids) < MIN_CASES_FOR_CV:
        warnings.insert(
            0,
            f"Only {len(ids)} case(s): nnU-Net's 5-fold cross-validation needs at least "
            f"{MIN_CASES_FOR_CV}, so train with fold='all' (every case, no validation split) "
            "or add cases.",
        )
    render = "DISPLAY RULES:\n" + (
        "Report: dataset, dataset_dir, num_cases, channel_names, label_names, "
        "median_shape_xyz, median_spacing_xyz and label_voxel_counts. List warnings.\n"
        "NEXT ACTION: offer plan_and_preprocess for this dataset."
        if created
        else "Nothing was written. Show the errors (up to 10) and ask the user how to "
        "fix the inputs. Do not retry with altered inputs on your own."
    )
    return {
        "created": created,
        "dataset": full_name,
        "dataset_dir": str(target),
        "num_cases": int(result.get("num_cases", 0)),
        "channel_names": channel_names,
        "label_names": label_names,
        "file_ending": ending,
        "median_shape_xyz": list(result.get("median_shape", [])),
        "median_spacing_xyz": list(result.get("median_spacing", [])),
        "label_voxel_counts": dict(result.get("label_voxel_counts", {})),
        "errors": list(result.get("errors", [])),
        "warnings": warnings,
        "_render": render,
    }


def integrity_errors(log_path: Path, limit: int = 5) -> list[str]:
    """nnU-Net's ``Error: ...`` blocks from a verify_dataset_integrity log, one per entry."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[str] = []
    for i, line in enumerate(lines):
        if line.startswith("Error:"):
            block = [line.strip()]
            for nxt in lines[i + 1 : i + 6]:
                if not nxt.strip() or nxt.startswith(("Error:", "Traceback", "Warning")):
                    break
                block.append(nxt.strip())
            out.append(" ".join(block))
            if len(out) >= limit:
                break
    return out


def _summarise_plans(plans_file: Path) -> dict[str, dict[str, Any]]:
    plans: JsonDict = json.loads(plans_file.read_text())
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in dict(plans.get("configurations", {})).items():
        c: JsonDict = dict(cfg)
        if "inherits_from" in c and "patch_size" not in c:
            out[name] = {"inherits_from": c["inherits_from"]}
            continue
        arch: JsonDict = dict(c.get("architecture", {}))
        out[name] = {
            "patch_size": c.get("patch_size"),
            "batch_size": c.get("batch_size"),
            "spacing": [round(float(s), 4) for s in c.get("spacing", [])],
            "median_image_size": c.get("median_image_size_in_voxels"),
            "network": str(arch.get("network_class_name", "")).rsplit(".", 1)[-1] or None,
        }
    return out


def plan_and_preprocess(
    dataset: str | int,
    configurations: list[str] | None = None,
    planner: Planner = "ExperimentPlanner",
    verify_dataset_integrity: bool = True,
    num_processes: int | None = None,
    gpu_memory_target_gb: float | None = None,
    clean: bool = False,
    nnunet_dir: Path | None = None,
) -> PlanResult:
    """Run nnU-Net's fingerprinting, experiment planning and preprocessing.

    Equivalent to ``nnUNetv2_plan_and_preprocess -d <id> -c <configurations>
    [--verify_dataset_integrity]``. Must run once per dataset before training.
    Runs synchronously; small datasets take a minute or two, large 3D CT/MR
    datasets can take an hour or more.

    Args:
        dataset: Dataset id (``"4"``) or full name (``"Dataset004_Hippocampus"``).
        configurations: Configurations to preprocess. Default ``["2d",
            "3d_fullres"]``. ``3d_lowres`` only exists for large images (needed for
            the cascade). Configurations the plans do not define are skipped.
        planner: ``"ExperimentPlanner"`` (default; plans ``nnUNetPlans``) or a
            residual-encoder preset ``"nnUNetPlannerResEncM"`` / ``"...L"`` /
            ``"...XL"`` (VRAM targets 8 / 24 / 40 GB; the default targets 8 GB).
        verify_dataset_integrity: Run nnU-Net's dataset checks first (recommended).
        num_processes: Worker processes for preprocessing (default: nnU-Net's, 8 for
            2d and 4 for 3d, capped by the container's CPUs). Lower it if the
            machine runs out of RAM.
        gpu_memory_target_gb: Override the planner's VRAM target. Changes patch and
            batch size; only for experts, after a default baseline.
        clean: Recompute the dataset fingerprint (needed after changing the data).
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``PlanResult``: the plans identifier, a summary of every planned
        configuration (patch size, batch size, spacing, network), which ones were
        preprocessed, elapsed time and the log path.

    Raises:
        RuntimeError: nnU-Net failed (e.g. dataset integrity errors); the message
            carries the end of its log.
    """
    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    name = find_dataset_name(dirs, dataset)
    if not (dirs.raw / name / "dataset.json").is_file():
        raise FileNotFoundError(
            f"{dirs.raw / name / 'dataset.json'} not found; create_dataset first."
        )
    configs = configurations or ["2d", "3d_fullres"]
    did = int(name[len("Dataset") : len("Dataset") + 3])
    args = ["-d", str(did), "-c", *configs, "-pl", planner, "--no_pbar"]
    if verify_dataset_integrity:
        args.append("--verify_dataset_integrity")
    if num_processes is not None:
        args += ["-np", str(int(num_processes)), "-npfp", str(int(num_processes))]
    else:
        # nnU-Net's defaults, capped by the CPUs the container may use (nnU-Net
        # does not see a docker --cpus quota and would oversubscribe it).
        cpus = available_cpus()
        defaults = [_NNUNET_DEFAULT_NP.get(c, 4) for c in configs]
        if cpus < max([8, *defaults]):
            args += ["-np", *(str(min(d, cpus)) for d in defaults), "-npfp", str(min(8, cpus))]
    if gpu_memory_target_gb is not None:
        args += ["-gpu_memory_target", str(float(gpu_memory_target_gb))]
    if clean:
        args.append("--clean")

    log_path = (
        dirs.preprocessed / name / f"plan_and_preprocess_{time.strftime('%Y%m%d_%H%M%S')}.log"
    )
    t0 = time.monotonic()
    try:
        run_runner(
            "medmcp_nnunet.tools._run_cli",
            {"entry": "plan_and_preprocess", "argv": args},
            env=dirs.env(),
            log_path=log_path,
        )
    except RuntimeError as exc:
        found = integrity_errors(log_path)
        if not found:
            raise
        raise RuntimeError(
            f"nnU-Net's dataset check failed for {name} ({len(found)} problem(s) shown):\n- "
            + "\n- ".join(found)
            + "\nFix these files (or rebuild the dataset with create_dataset, which checks "
            f"them first) and run plan_and_preprocess again. Full log: {log_path}"
        ) from exc
    elapsed = round(time.monotonic() - t0, 1)
    plans_id = PLANS_FOR_PLANNER[planner]
    plans_file = dirs.preprocessed / name / f"{plans_id}.json"
    if not plans_file.is_file():
        raise RuntimeError(
            f"nnU-Net finished but {plans_file} is missing.\n{read_tail(log_path, 1500)}"
        )
    summary = _summarise_plans(plans_file)
    plans: JsonDict = json.loads(plans_file.read_text())
    done: list[str] = []
    warnings: list[str] = []
    planned: dict[str, Any] = dict(plans.get("configurations", {}))
    for c in configs:
        cfg: JsonDict = dict(planned.get(c, {}))
        data_id = cfg.get("data_identifier")
        if data_id and (dirs.preprocessed / name / str(data_id)).is_dir():
            done.append(c)
        elif c not in planned:
            why = (
                " nnU-Net plans 3d_lowres (and the cascade) only for images much larger than "
                "the 3d_fullres patch; for this dataset 3d_fullres is the one to train."
                if c == "3d_lowres"
                else ""
            )
            warnings.append(
                f"{c} was not planned for {name}, so nothing was preprocessed for it "
                f"(planned: {', '.join(sorted(planned))}).{why}"
            )
    return {
        "dataset": name,
        "plans": plans_id,
        "configurations": summary,
        "preprocessed_configurations": done,
        "elapsed_sec": elapsed,
        "log": str(log_path),
        "warnings": warnings,
        "_render": (
            "DISPLAY RULES:\nReport the plans identifier, elapsed time, and a table of the "
            "configurations (patch_size, batch_size, spacing, network). Mark which were "
            "preprocessed and show every entry of warnings.\nNEXT ACTION: ask which "
            "configuration and fold to train (start_training), mentioning the time "
            "expectations from the training skill."
        ),
    }
