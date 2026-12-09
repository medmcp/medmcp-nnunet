"""Create nnU-Net datasets and run nnU-Net's planning and preprocessing."""

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from medmcp_nnunet.tools._paths import (
    DATASET_RE,
    check_input_file,
    find_dataset_name,
    image_ending,
    image_stem,
    resolve_dirs,
)
from medmcp_nnunet.tools._proc import read_tail, run_runner
from medmcp_nnunet.tools._sysinfo import available_cpus, available_memory_bytes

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
    """What a finished plan_and_preprocess job reports (job_status ``result``)."""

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
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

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


class PlanJobResult(TypedDict):
    """Result of plan_and_preprocess (the job it started)."""

    job_id: str
    status: str
    dataset: str
    plans: str
    configurations: list[str]
    num_processes: int
    num_processes_fingerprint: int
    num_processes_note: str
    log: str
    error: str | None
    note: str
    _render: str
    medmcp_job: NotRequired[dict[str, Any]]


#: Peak memory of one nnU-Net preprocessing worker per voxel of the resampled case,
#: per channel and fixed (segmentation, float64 resampling buffers, foreground
#: locations): the data is held as loaded and as resampled (float32), skimage
#: resamples through float64, and the seg is resampled per label.
_BYTES_PER_VOXEL_CHANNEL = 12
_BYTES_PER_VOXEL_FIXED = 28
#: The fingerprint step only loads image + seg and collects foreground intensities.
_FINGERPRINT_BYTES_PER_VOXEL = 12
#: Share of the available memory the workers may take together.
_MEMORY_SHARE = 0.7


def _raw_headers(raw_dir: Path) -> list[tuple[list[int], list[float]]]:
    """Size and spacing of each training case's first channel, from the headers."""
    import SimpleITK as sitk  # noqa: N813

    out: list[tuple[list[int], list[float]]] = []
    images = raw_dir / "imagesTr"
    if not images.is_dir():
        return out
    for p in sorted(images.iterdir()):
        if p.name.startswith(".") or not image_stem(p).endswith("_0000"):
            continue
        reader: Any = sitk.ImageFileReader()
        reader.SetFileName(str(p))
        try:
            reader.ReadImageInformation()
        except RuntimeError:
            continue
        out.append(([int(n) for n in reader.GetSize()], [float(v) for v in reader.GetSpacing()]))
    return out


def default_configurations(headers: list[tuple[list[int], list[float]]]) -> list[str]:
    """``["3d_fullres"]`` for 3D data, ``["2d"]`` for 2D images (one slice or 2 axes)."""
    if headers and all(len(size) == 2 or 1 in size[:3] for size, _ in headers):
        return ["2d"]
    return ["3d_fullres"]


def choose_num_processes(
    headers: list[tuple[list[int], list[float]]],
    num_channels: int,
    cpus: int,
    memory: int | None,
) -> tuple[int, int, str]:
    """Worker processes for preprocessing and for the fingerprint: ``(np, npfp, note)``.

    Every CPU, capped so the workers' peak memory fits in 70 % of the available
    memory. A worker's peak is estimated from the largest case after resampling to
    the median spacing (what 3d_fullres targets): ``(12 * channels + 28)`` bytes per
    voxel. nnU-Net's own default for 3d_fullres is 4 workers whatever the machine.
    """
    if not headers:
        n = max(1, cpus)
        return n, n, f"{n} processes (one per CPU; image sizes unknown)"
    dims = min(len(sp) for _, sp in headers)
    median = [sorted(sp[d] for _, sp in headers)[len(headers) // 2] for d in range(dims)]
    largest = 0.0
    for size, sp in headers:
        vox = 1.0
        for d in range(dims):
            vox *= size[d] * sp[d] / median[d] if median[d] > 0 else size[d]
        largest = max(largest, vox)
    per_proc = largest * (_BYTES_PER_VOXEL_CHANNEL * num_channels + _BYTES_PER_VOXEL_FIXED)
    per_fp = largest * (_FINGERPRINT_BYTES_PER_VOXEL * num_channels + 4)
    if memory is None or per_proc <= 0:
        n = max(1, cpus)
        return n, n, f"{n} processes (one per CPU; available memory unknown)"
    budget = memory * _MEMORY_SHARE
    n = max(1, min(cpus, int(budget // per_proc)))
    nfp = max(1, min(cpus, int(budget // max(per_fp, 1.0))))
    note = (
        f"{n} preprocessing processes ({cpus} CPUs; largest case ~{largest / 1e6:.1f} M voxels "
        f"after resampling, ~{per_proc / 2**30:.2f} GiB per process of "
        f"{memory / 2**30:.0f} GiB available)"
    )
    return n, nfp, note


def prepare_plan(
    dataset: str | int,
    configurations: list[str] | None = None,
    planner: Planner = "ExperimentPlanner",
    verify_dataset_integrity: bool = True,
    num_processes: int | None = None,
    gpu_memory_target_gb: float | None = None,
    clean: bool = False,
    nnunet_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a ``plan_and_preprocess`` call; return the job to run.

    Shared by the tool and by ``medmcp-nnunet-job call plan_and_preprocess``.

    Raises:
        As ``plan_and_preprocess``.
    """
    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    name = find_dataset_name(dirs, dataset)
    ds_json = dirs.raw / name / "dataset.json"
    if not ds_json.is_file():
        raise FileNotFoundError(f"{ds_json} not found; create_dataset first.")
    meta: JsonDict = json.loads(ds_json.read_text())
    num_channels = max(1, len(dict(meta.get("channel_names", meta.get("modality", {"0": ""})))))
    headers = _raw_headers(dirs.raw / name)
    configs = list(configurations) if configurations else default_configurations(headers)
    if num_processes is not None:
        n = nfp = max(1, int(num_processes))
        np_note = f"{n} processes (as requested)"
    else:
        n, nfp, np_note = choose_num_processes(
            headers, num_channels, available_cpus(), available_memory_bytes()
        )
    did = int(name[len("Dataset") : len("Dataset") + 3])
    args = ["-d", str(did), "-c", *configs, "-pl", planner, "--no_pbar"]
    if verify_dataset_integrity:
        args.append("--verify_dataset_integrity")
    args += ["-np", *([str(n)] * len(configs)), "-npfp", str(nfp)]
    if gpu_memory_target_gb is not None:
        args += ["-gpu_memory_target", str(float(gpu_memory_target_gb))]
    if clean:
        args.append("--clean")
    plans_id = PLANS_FOR_PLANNER[planner]
    return {
        "kind": "preprocess",
        "job_id": f"preprocess__{name}__{plans_id}",
        "dirs": dirs,
        "request": {
            "dataset_name": name,
            "configurations": configs,
            "plans": plans_id,
            "argv": args,
            "num_processes": n,
            "num_processes_fingerprint": nfp,
            "num_processes_note": np_note,
            "num_cases": len(headers),
        },
        "state": {},
    }


def preprocess_progress(state: JsonDict) -> JsonDict:
    """Cases preprocessed so far (files nnU-Net has written), from a job's state."""
    req: JsonDict = dict(state.get("request") or {})
    total = req.get("num_cases")
    root = state.get("nnunet_dir")
    name = req.get("dataset_name")
    if not root or not name:
        return {"text": "starting"}
    pre = Path(str(root)) / "preprocessed" / str(name)
    plans_file = pre / f"{req.get('plans', 'nnUNetPlans')}.json"
    if not plans_file.is_file():
        return {"text": "fingerprint and planning"}
    try:
        planned: JsonDict = dict(json.loads(plans_file.read_text()).get("configurations", {}))
    except (OSError, json.JSONDecodeError):
        return {"text": "planning"}
    parts: list[str] = []
    fractions: list[float] = []
    for c in req.get("configurations", []):
        data_id = dict(planned.get(c, {})).get("data_identifier")
        folder = pre / str(data_id) if data_id else None
        n = 0
        if folder is not None and folder.is_dir():
            n = len(list(folder.glob("*.pkl")))
        if isinstance(total, int) and total > 0:
            parts.append(f"{c}: {n}/{total} cases")
            fractions.append(min(1.0, n / total))
        else:
            parts.append(f"{c}: {n} cases")
    out: JsonDict = {"text": "preprocessing " + ", ".join(parts)}
    if fractions:
        out["fraction"] = round(sum(fractions) / len(fractions), 4)
    return out


def run_plan(dirs: Any, request: JsonDict, update_state: Any = None) -> PlanResult:
    """Run nnU-Net's plan_and_preprocess for a prepared request (in the job).

    Raises:
        RuntimeError: nnU-Net failed; the message leads with its integrity errors.
    """
    name = str(request["dataset_name"])
    configs: list[str] = list(request["configurations"])
    log_path = (
        dirs.preprocessed / name / f"plan_and_preprocess_{time.strftime('%Y%m%d_%H%M%S')}.log"
    )
    if update_state is not None:
        update_state({"status": "running", "plan_log": str(log_path)})
    print(f"[medmcp-nnunet] nnUNetv2_plan_and_preprocess {' '.join(request['argv'])}", flush=True)
    print(f"[medmcp-nnunet] {request.get('num_processes_note')}; log {log_path}", flush=True)
    t0 = time.monotonic()
    try:
        run_runner(
            "medmcp_nnunet.tools._run_cli",
            {"entry": "plan_and_preprocess", "argv": list(request["argv"])},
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
    plans_id = str(request["plans"])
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
    not_done = sorted(c for c in planned if c not in done and "inherits_from" not in planned[c])
    if not_done:
        warnings.append(
            f"Planned but not preprocessed: {', '.join(not_done)}. To train one of them, run "
            f"plan_and_preprocess with configurations={[*done, not_done[0]]!r}."
        )
    return {
        "dataset": name,
        "plans": plans_id,
        "configurations": summary,
        "preprocessed_configurations": done,
        "elapsed_sec": elapsed,
        "log": str(log_path),
        "warnings": warnings,
        "_render": "",
    }


def plan_and_preprocess(
    dataset: str | int,
    configurations: list[str] | None = None,
    planner: Planner = "ExperimentPlanner",
    verify_dataset_integrity: bool = True,
    num_processes: int | None = None,
    gpu_memory_target_gb: float | None = None,
    clean: bool = False,
    nnunet_dir: Path | None = None,
) -> PlanJobResult:
    """Start nnU-Net's fingerprinting, planning and preprocessing as a background job.

    Equivalent to ``nnUNetv2_plan_and_preprocess -d <id> -c <configurations>
    [--verify_dataset_integrity]``. Must run once per dataset before training.
    Returns at once with a ``job_id``; job_status(job_id) shows the progress and,
    when done, the plans (patch and batch size, spacing, network per
    configuration). Small datasets take a minute or two, large 3D CT/MR datasets an
    hour or more.

    Args:
        dataset: Dataset id (``"4"``) or full name (``"Dataset004_Hippocampus"``).
        configurations: Configurations to preprocess. Default: only what will be
            trained -- ``["3d_fullres"]`` for 3D images, ``["2d"]`` for 2D images.
            Add ``"2d"`` (``["2d", "3d_fullres"]``) only to also train a 2D model
            (faster, for very anisotropic data). ``3d_lowres`` only exists for large
            images (needed for the cascade). All configurations are planned either
            way; preprocessing a skipped one later needs another call.
        planner: ``"ExperimentPlanner"`` (default; plans ``nnUNetPlans``) or a
            residual-encoder preset ``"nnUNetPlannerResEncM"`` / ``"...L"`` /
            ``"...XL"`` (VRAM targets 8 / 24 / 40 GB; the default targets 8 GB).
        verify_dataset_integrity: Run nnU-Net's dataset checks first (recommended).
        num_processes: Worker processes. Default: one per CPU, capped so their
            memory (estimated from the largest image) fits in the available RAM.
            Lower it if the job runs out of memory.
        gpu_memory_target_gb: Override the planner's VRAM target. Changes patch and
            batch size; only for experts, after a default baseline.
        clean: Recompute the dataset fingerprint (needed after changing the data).
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``PlanJobResult``: job_id, status, the configurations and worker processes
        it uses, the log and how long the job keeps running (``note``).

    Raises:
        FileNotFoundError: the dataset has no dataset.json.
        RuntimeError: the same preprocessing job is already running.
    """
    from medmcp_nnunet.tools import background

    arguments: dict[str, Any] = {
        "dataset": dataset,
        "configurations": configurations,
        "planner": planner,
        "verify_dataset_integrity": verify_dataset_integrity,
        "num_processes": num_processes,
        "gpu_memory_target_gb": gpu_memory_target_gb,
        "clean": clean,
        "nnunet_dir": nnunet_dir,
    }
    job = prepare_plan(**arguments)
    req: JsonDict = job["request"]
    job_id = str(job["job_id"])
    started = background.start(job["dirs"], job_id, "plan_and_preprocess", arguments, gpu=False)
    render = background.started_render(
        started,
        what="preprocessing",
        report="job_id, dataset, configurations and num_processes_note",
        resume="call plan_and_preprocess again with the same arguments",
    )
    out: PlanJobResult = {
        "job_id": job_id,
        "status": str(started["status"]),
        "dataset": str(req["dataset_name"]),
        "plans": str(req["plans"]),
        "configurations": list(req["configurations"]),
        "num_processes": int(req["num_processes"]),
        "num_processes_fingerprint": int(req["num_processes_fingerprint"]),
        "num_processes_note": str(req["num_processes_note"]),
        "log": str(started["log"]),
        "error": started.get("error"),
        "note": str(started["note"]),
        "_render": render,
    }
    if started.get("medmcp_job"):
        out["medmcp_job"] = started["medmcp_job"]
    return out
