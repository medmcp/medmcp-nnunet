"""Segment images with a trained nnU-Net model."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from medmcp_nnunet import _outputs
from medmcp_nnunet.tools import _batch, _jobs, _naming, _worker, background
from medmcp_nnunet.tools._paths import NnunetDirs, check_input_file, image_stem, resolve_dirs
from medmcp_nnunet.tools.models import describe_model, require_trusted, resolve_model_dir

Device = Literal["auto", "cuda", "mps", "cpu"]
Checkpoint = Literal["checkpoint_final.pth", "checkpoint_best.pth", "checkpoint_latest.pth"]


class BatchCounts(TypedDict):
    """What happened to the cases of a prediction batch."""

    found: int
    skipped: int
    to_predict: int
    written: int
    failed: int
    source: str
    output_dir: str
    skipped_cases: list[dict[str, str]]
    failed_cases: list[dict[str, str]]


class PredictResult(TypedDict):
    """Result of predict."""

    outputs: list[str]
    sidecars: list[str]
    label_tables: list[str]
    probabilities: list[str]
    inputs: list[list[str]]
    batch: BatchCounts
    model_dir: str
    dataset: str
    configuration: str
    folds: list[str]
    checkpoint: str
    channel_names: list[str]
    labels: dict[str, Any]
    device: str
    predict_sec: float
    load_sec: float
    model_reused: bool
    accumulation: list[str]
    export_device: list[str]
    channel_assignment: list[dict[str, str]]
    channel_order: list[str]
    expected_input: dict[str, Any]
    model_spacing_xyz_mm: list[float] | None
    low_resolution: bool
    warnings: list[str]
    caveats: list[str]
    _render: str


#: An input extent below this share of the training images' median extent (smallest
#: against smallest, and so on, since the axis order of the two may differ) makes the
#: input unlike what the model learned from: a small-FOV prostate slab (86 mm) for a
#: body model trained on images around 280-360 mm, say.
SMALL_FOV_RATIO = 0.5


def _header(path: str) -> dict[str, Any] | None:
    """Size, spacing and components of an image from its header, or None if unreadable."""
    import SimpleITK as sitk  # noqa: N813

    reader: Any = sitk.ImageFileReader()  # SimpleITK's stubs leave these untyped
    reader.SetFileName(path)
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return None
    return {
        "size": [int(n) for n in reader.GetSize()],
        "spacing": [float(v) for v in reader.GetSpacing()],
        "origin": [float(v) for v in reader.GetOrigin()],
        "direction": [float(v) for v in reader.GetDirection()],
        "components": int(reader.GetNumberOfComponents()),
    }


#: Channels of one case must agree to within these (float32 header rounding only).
_SPACING_TOL_MM = 1e-3
_ORIGIN_TOL_MM = 1e-2
_DIRECTION_TOL = 1e-4


def _grid_mismatch(head: dict[str, Any], first: dict[str, Any]) -> str | None:
    """How a channel's grid differs from channel 0's, or None when it matches."""

    def fmt(values: list[float]) -> str:
        return "[" + ", ".join(f"{v + 0.0:.4g}" for v in values) + "]"

    def differ(a: list[float], b: list[float], tol: float) -> bool:
        return len(a) != len(b) or any(abs(x - y) > tol for x, y in zip(a, b, strict=True))

    def delta(a: list[float], b: list[float]) -> str:
        # The largest difference, so a rounding-level offset never reads as "identical".
        return f"{max(abs(x - y) for x, y in zip(a, b, strict=True)):.3g}"

    if head["size"] != first["size"]:
        return f"shape {head['size']} vs {first['size']}"
    if differ(head["spacing"], first["spacing"], _SPACING_TOL_MM):
        return (
            f"voxel spacing {fmt(head['spacing'])} mm vs {fmt(first['spacing'])} mm "
            f"(differs by up to {delta(head['spacing'], first['spacing'])} mm; "
            f"allowed {_SPACING_TOL_MM} mm)"
        )
    if differ(head["origin"], first["origin"], _ORIGIN_TOL_MM):
        return (
            f"origin {fmt(head['origin'])} mm vs {fmt(first['origin'])} mm "
            f"(differs by up to {delta(head['origin'], first['origin'])} mm; "
            f"allowed {_ORIGIN_TOL_MM} mm)"
        )
    if differ(head["direction"], first["direction"], _DIRECTION_TOL):
        return (
            f"orientation (direction cosines) {fmt(head['direction'])} "
            f"vs {fmt(first['direction'])} "
            f"(differs by up to {delta(head['direction'], first['direction'])}; "
            f"allowed {_DIRECTION_TOL})"
        )
    return None


def _input_fov_mm(path: str) -> list[float] | None:
    """Field of view of an image in mm (size times spacing), from its header only."""
    head = _header(path)
    if head is None:
        return None
    return [round(n * sp, 1) for n, sp in zip(head["size"], head["spacing"], strict=True)]


def case_problem(case: list[str], channels: list[str], model_dims: int | None) -> str | None:
    """Why nnU-Net would crash on or silently mis-segment one case, or None.

    From the headers only: a 4D file where the model wants one 3D file per channel, a
    2D image for a 3D model, an RGB/vector image, and channels of one case on
    different voxel grids. Unreadable headers are left to nnU-Net.
    """
    heads = [_header(p) for p in case]
    for ch, (path, head) in enumerate(zip(case, heads, strict=True)):
        if head is None:
            continue
        name = Path(path).name
        dims = len(head["size"])
        if dims == 4:
            return (
                f"{name} is 4D with {head['size'][3]} volumes, but the model expects "
                f"{len(channels)} 3D file(s), one per channel {channels}. Split the volumes "
                "into separate files and pass the ones the model needs, in that order."
            )
        if dims == 2 and model_dims == 3:
            return (
                f"{name} is a 2D image, but this is a 3D model. Give it the 3D volume, or "
                "use a model trained on 2D images."
            )
        if head["components"] != 1:
            return (
                f"{name} has {head['components']} components per voxel (RGB or vector "
                "image); the model expects one grey value per voxel."
            )
        first = heads[0]
        mismatch = _grid_mismatch(head, first) if ch and first is not None else None
        if mismatch:
            return (
                f"channel {ch} ({channels[ch]!r}, {name}) is not on the voxel grid of "
                f"channel 0 ({channels[0]!r}, {Path(case[0]).name}): {mismatch}. All "
                "channels of a case must share one voxel grid (same shape, spacing, origin "
                "and orientation); nnU-Net would stack the arrays voxel by voxel and not "
                "resample them. Register/resample them onto the first channel first."
            )
    return None


def check_inputs(cases: list[list[str]], channels: list[str], model_dims: int | None) -> None:
    """Refuse inputs nnU-Net would crash on or silently mis-segment (see case_problem).

    Raises:
        ValueError: the first problem found.
    """
    for i, case in enumerate(cases):
        problem = case_problem(case, channels, model_dims)
        if problem:
            raise ValueError(f"case {i}: {problem}")


#: A CT in Hounsfield units has air at about -1000; MR and most other images have no
#: values this low.
_HU_AIR_BELOW = -500.0
#: No voxel below this: not a CT in Hounsfield units (air and padding are far lower).
_CT_MIN_ABOVE = -50.0


def modality_warnings(
    channels: list[dict[str, Any]], intensity: list[list[dict[str, float]]]
) -> list[str]:
    """Warn when an input's intensities do not fit the model channel's modality.

    nnU-Net normalises a channel the way the model was trained (``CTNormalization``
    expects Hounsfield units; everything else is z-scored per image), so a CT fed to
    an MR model or an MR fed to a CT model runs without error and gives a meaningless
    segmentation. Only the clear cases are flagged: a CT channel without any value
    below -50 (no air), and a non-CT channel whose image goes down to CT's air values.
    """
    out: list[str] = []
    for i, case in enumerate(intensity):
        for ch, stats in enumerate(case):
            if ch >= len(channels) or not stats:
                continue
            spec = channels[ch]
            name = str(spec.get("name", ch))
            is_ct = spec.get("normalization") == "CTNormalization"
            lo = float(stats.get("min", 0.0))
            if is_ct and lo > _CT_MIN_ABOVE:
                out.append(
                    f"case {i}: channel {name!r} of this model is a CT (Hounsfield units), but "
                    f"the image's lowest value is {lo:g}; a CT has air at about -1000. It does "
                    "not look like a CT, so the segmentation is probably meaningless: check "
                    "the input or use a model for this modality."
                )
            elif not is_ct and float(stats.get("p01", 0.0)) < _HU_AIR_BELOW:
                out.append(
                    f"case {i}: the image looks like a CT (values down to {lo:g}, as air in "
                    f"Hounsfield units), but the model's channel {name!r} is not a CT channel. "
                    "The segmentation is probably meaningless: check the input or use a CT "
                    "model."
                )
    return out


def fov_caveats(cases: list[list[str]], training_fov: list[float] | None) -> list[str]:
    """Caveats for cases whose field of view is much smaller than the model's training data.

    Compares each case's first channel, extent by extent sorted by size, with the
    median training image size nnU-Net recorded in plans.json. Silent when either is
    unknown.
    """
    if not training_fov or len(training_fov) != 3:
        return []
    out: list[str] = []
    for i, case in enumerate(cases):
        fov = _input_fov_mm(case[0])
        if fov is None or len(fov) != 3:
            continue
        pairs = zip(sorted(fov), sorted(training_fov), strict=True)
        if any(f < SMALL_FOV_RATIO * t for f, t in pairs):
            out.append(
                f"case {i}: the image covers {' x '.join(f'{v:g}' for v in fov)} mm, much less "
                "than the images this model was trained on (median "
                f"{' x '.join(f'{v:g}' for v in training_fov)} mm). A model sees little "
                "context in such a small field of view (a prostate slab for a body model, "
                "say), so the segmentation and volumes may be less reliable: say so."
            )
    return out


def resolution_caveat(dataset: str, spacing: list[float] | None) -> str:
    """The caveat for a low-resolution model variant."""
    at = f" ({' x '.join(f'{v:g}' for v in spacing)} mm voxels)" if spacing else ""
    return (
        f"{dataset} is a low-resolution model{at}: small and thin structures lose detail "
        "and volumes are approximate. Name the resolution when reporting; a full-resolution "
        "variant of the model would be more accurate if one is available."
    )


def _name_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def channel_warnings(channels: list[str], cases: list[list[str]]) -> list[str]:
    """Warn when file names suggest the channels were passed in the wrong order.

    nnU-Net cannot tell a T1 from a FLAIR: it takes the files in the order given.
    The only evidence available here is the file name, so this flags a file whose
    name carries *another* channel's name but not its own (e.g. ``s1_FLAIR.nii.gz``
    passed as channel ``T1`` of a T1 + FLAIR model). Silent when names say nothing.
    """
    out: list[str] = []
    tokens = [_name_tokens(c) for c in channels]
    for i, case in enumerate(cases):
        for ch, path in enumerate(case):
            name = _name_tokens(Path(path).name)
            if not tokens[ch] or tokens[ch] <= name:
                continue
            other = [
                channels[o]
                for o in range(len(channels))
                if o != ch and tokens[o] and tokens[o] <= name and not tokens[o] <= tokens[ch]
            ]
            if other:
                out.append(
                    f"case {i}: {Path(path).name} was given as channel {ch} "
                    f"({channels[ch]!r}) but its name suggests {other[0]!r}; check the order."
                )
    return out


#: More cases than this (after skipping existing outputs) do not run inside one tool
#: call: at tens of seconds per 3D case they could reach the stack's tool timeout.
#: start_prediction runs them as a background job.
SYNC_MAX_CASES = 20


@dataclass
class _Batch:
    """A resolved prediction request: the model, the cases, and what happens to each."""

    dirs: NnunetDirs | None
    mdir: Path
    info: dict[str, Any]
    channels: list[str]
    folds: list[str]
    named_dir: Path | None  # the output_dir the user named
    location: str  # where the segmentations go, for the result
    ending: str
    source: str
    found: int
    todo: list[_batch.Case]
    outputs: list[str]  # per todo case, without the file ending
    prob_outputs: list[str]  # per todo case: the probabilities' name, without ending
    labels: dict[int, str]
    skipped: list[dict[str, str]]
    failed: list[dict[str, str]]
    spec: dict[str, Any]


def _model(
    model_dir: Path | None,
    dataset: str | int | None,
    configuration: str,
    trainer: str,
    plans: str,
    folds: list[str | int] | None,
    checkpoint: str,
    nnunet_dir: Path | None,
) -> tuple[NnunetDirs | None, Path, dict[str, Any], list[str]]:
    """The model folder, its description and the folds to use (refusing what cannot run)."""
    try:
        dirs = resolve_dirs(nnunet_dir)
    except RuntimeError:
        if model_dir is None:
            raise
        dirs = None  # an explicit model folder needs no nnU-Net root
    mdir = resolve_model_dir(dirs, model_dir, dataset, configuration, trainer, plans)
    # Before anything reads a checkpoint: loading one runs the code it may contain.
    require_trusted(mdir)
    info = describe_model(mdir)
    if info["configuration"] == "3d_cascade_fullres":
        raise ValueError(
            "Cascade models (3d_cascade_fullres) need the 3d_lowres predictions as an extra "
            "input, which this tool does not chain yet; predict with 3d_fullres or 3d_lowres."
        )
    ckpt_folds = [f["fold"] for f in info["folds"] if checkpoint in f["checkpoints"]]
    use_folds = [str(f) for f in folds] if folds else ckpt_folds
    if not use_folds:
        others = sorted({c for f in info["folds"] for c in f["checkpoints"]})
        hint = (
            f" It has {', '.join(others)}: pass checkpoint={others[0]!r} to predict with "
            "that (say that it is not a final checkpoint)."
            if others
            else " It has no checkpoints at all."
        )
        raise FileNotFoundError(f"No fold in {mdir} has {checkpoint}.{hint}")
    missing = [f for f in use_folds if f not in ckpt_folds]
    if missing:
        raise FileNotFoundError(f"Fold(s) {missing} have no {checkpoint} in {mdir}")
    return dirs, mdir, info, use_folds


def _resolve_batch(
    *,
    images: list[list[str] | str] | None,
    input_dir: Path | None,
    pattern: str | list[str] | None,
    cases_table: Path | None,
    path_column: str | list[str] | None,
    case_column: str | None,
    path_template: str | list[str] | None,
    filter: str | dict[str, str] | None,
    model_dir: Path | None,
    dataset: str | int | None,
    configuration: str,
    trainer: str,
    plans: str,
    folds: list[str | int] | None,
    checkpoint: str,
    output_dir: Path | None,
    skip_existing: bool,
    nnunet_dir: Path | None,
) -> _Batch:
    """Find the model and the cases; sort the cases into to-do, skipped and failed.

    A single case that cannot run raises; in a batch it is reported and the rest run.
    """
    modes = [m for m, v in (("images", images), ("input_dir", input_dir)) if v]
    if cases_table is not None:
        modes.append("cases_table")
    if len(modes) != 1:
        raise ValueError(
            "Name the cases one way: images (a list of files per case), input_dir (with an "
            "optional pattern), or cases_table (with path_column, or case_column and "
            f"path_template){'; got ' + ', '.join(modes) if modes else ''}."
        )
    if input_dir is None and pattern is not None:
        raise ValueError("pattern goes with input_dir.")
    if cases_table is None and (path_column or case_column or path_template or filter):
        raise ValueError("path_column, case_column, path_template and filter go with cases_table.")
    dirs, mdir, info, use_folds = _model(
        model_dir, dataset, configuration, trainer, plans, folds, checkpoint, nnunet_dir
    )
    channels: list[str] = list(info["channel_names"])
    dataset_name = str(info["dataset"])
    ending = str(info.get("file_ending") or ".nii.gz")
    patch: object = info["expected_input"].get("patch_size")
    model_dims = len(cast("list[object]", patch)) if isinstance(patch, list) else None

    named_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    desc = _naming.method_desc(
        dataset_name, str(info["configuration"]), str(info["trainer"]), str(info["plans"])
    )

    found = _batch.Found()
    if images:
        found.source = f"{len(images)} case(s) given as images"
        for i, case in enumerate(images):
            chans = [case] if isinstance(case, str) else list(case)
            resolved = [str(Path(c).expanduser().resolve()) for c in chans]
            cid = image_stem(Path(resolved[0])) if resolved else f"case{i}"
            if len(chans) != len(channels):
                found.problems.append(
                    {
                        "case": cid,
                        "reason": f"case {i} has {len(chans)} file(s) but the model expects "
                        f"{len(channels)} channel(s): {channels}",
                    }
                )
                continue
            found.cases.append(_batch.Case(cid, resolved))
    elif input_dir is not None:
        found = _batch.from_folder(input_dir, pattern, channels, exclude=named_dir)
    else:
        assert cases_table is not None
        found = _batch.from_table(
            cases_table, channels, path_column, case_column, path_template, filter
        )
    total = len(found.cases) + len(found.problems)
    if total == 0:
        raise ValueError("no images given")
    single = total == 1

    def refuse_or_record(case_id: str, reason: str, exc: type[Exception] = ValueError) -> None:
        if single:
            raise exc(reason)
        failed.append({"case": case_id, "reason": reason})

    failed: list[dict[str, str]] = []
    for problem in found.problems:
        refuse_or_record(problem["case"], problem["reason"])
    valid: list[_batch.Case] = []
    for case in found.cases:
        try:
            for f in case.files:
                check_input_file(f)
        except (FileNotFoundError, ValueError) as exc:
            refuse_or_record(case.case_id, str(exc), type(exc))
            continue
        problem = case_problem(case.files, channels, model_dims)
        if problem:
            refuse_or_record(case.case_id, problem)
            continue
        valid.append(case)
    bases = output_bases(valid, named_dir, desc)
    todo: list[_batch.Case] = []
    outputs: list[str] = []
    prob_outputs: list[str] = []
    skipped: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    for case, (out, prob) in zip(valid, bases, strict=True):
        if out in seen:
            raise ValueError(
                f"Cases {seen[out]!r} and {case.files[0]!r} would both be written to "
                f"{Path(out).name}{ending}; give them distinct file names."
            )
        seen[out] = case.files[0]
        if skip_existing and Path(out + ending).is_file():
            skipped.append({"case": case.case_id, "output": out + ending})
            continue
        todo.append(case)
        outputs.append(out)
        prob_outputs.append(prob)
    spec: dict[str, Any] = {
        "model_dir": str(mdir),
        "folds": use_folds,
        "checkpoint": checkpoint,
        "output_dir": str(named_dir) if named_dir is not None else None,
        "images": [[c] if isinstance(c, str) else list(c) for c in images] if images else None,
        "input_dir": str(Path(input_dir).expanduser().resolve()) if input_dir else None,
        "pattern": pattern,
        "cases_table": str(Path(cases_table).expanduser().resolve()) if cases_table else None,
        "path_column": path_column,
        "case_column": case_column,
        "path_template": path_template,
        "filter": filter,
    }
    return _Batch(
        dirs=dirs,
        mdir=mdir,
        info=info,
        channels=channels,
        folds=use_folds,
        named_dir=named_dir,
        location=output_location(named_dir, [b for b, _ in bases]),
        ending=ending,
        source=found.source,
        found=total,
        todo=todo,
        outputs=outputs,
        prob_outputs=prob_outputs,
        labels=_naming.model_labels(mdir),
        skipped=skipped,
        failed=failed,
        spec=spec,
    )


def output_bases(
    cases: list[_batch.Case], named_dir: Path | None, desc: str
) -> list[tuple[str, str]]:
    """Per case, its segmentation's and probabilities' paths without the file ending.

    ``<stem>_desc-<desc>_dseg`` / ``_probseg``, stem = the first channel file's, in
    *named_dir* or beside that file. Where two cases would get one name in one
    folder (``*/image.nii.gz`` into a named ``output_dir``), the case id is the stem.
    """

    def base(source: str | Path, folder: Path, suffix: str) -> str:
        return str(folder / _outputs.derived_name(source, desc=desc, suffix=suffix, ext=""))

    folders = [_naming.derived_folder(c.files[0], named_dir) for c in cases]
    segs = [base(c.files[0], f, "dseg") for c, f in zip(cases, folders, strict=True)]
    clashes = Counter(segs)
    out: list[tuple[str, str]] = []
    for case, folder, seg in zip(cases, folders, segs, strict=True):
        source: str | Path = (
            case.files[0] if clashes[seg] == 1 else folder / f"{case.case_id}.nii.gz"
        )
        out.append((base(source, folder, "dseg"), base(source, folder, "probseg")))
    return out


def output_location(named_dir: Path | None, outputs: list[str]) -> str:
    """Where a batch's segmentations go, in one string: a folder, or 'beside each input'."""
    if named_dir is not None:
        return str(named_dir)
    folders = {str(Path(o).parent) for o in outputs}
    if len(folders) == 1:
        return folders.pop()
    return "beside each input image" + (f" ({len(folders)} folders)" if folders else "")


def provenance_parameters(
    batch: _Batch, checkpoint: str, use_mirroring: bool, tile_step_size: float
) -> dict[str, Any]:
    """The settings that shaped a prediction, for its sidecar."""
    info = batch.info
    return {
        "model_dir": str(batch.mdir),
        "dataset": str(info["dataset"]),
        "configuration": str(info["configuration"]),
        "trainer": str(info["trainer"]),
        "plans": str(info["plans"]),
        "folds": batch.folds,
        "checkpoint": checkpoint,
        "channel_order": batch.channels,
        "use_mirroring": use_mirroring,
        "tile_step_size": tile_step_size,
    }


def _counts(batch: _Batch, written: int, failed: list[dict[str, str]]) -> BatchCounts:
    return {
        "found": batch.found,
        "skipped": len(batch.skipped),
        "to_predict": len(batch.todo),
        "written": written,
        "failed": len(failed),
        "source": batch.source,
        "output_dir": batch.location,
        "skipped_cases": batch.skipped[:_LIST_MAX],
        "failed_cases": failed[:_LIST_MAX],
    }


#: Lists of skipped/failed cases in a result are cut to this length (the counts are not).
_LIST_MAX = 50


def predict(
    images: list[list[str] | str] | None = None,
    model_dir: Path | None = None,
    dataset: str | int | None = None,
    configuration: str = "3d_fullres",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    folds: list[str | int] | None = None,
    checkpoint: Checkpoint = "checkpoint_final.pth",
    output_dir: Path | None = None,
    device: Device = "auto",
    use_mirroring: bool = True,
    tile_step_size: float = 0.5,
    save_probabilities: bool = False,
    input_dir: Path | None = None,
    pattern: str | list[str] | None = None,
    cases_table: Path | None = None,
    path_column: str | list[str] | None = None,
    case_column: str | None = None,
    path_template: str | list[str] | None = None,
    filter: str | dict[str, str] | None = None,
    skip_existing: bool = True,
    nnunet_dir: Path | None = None,
) -> PredictResult:
    """Segment one or more cases with a trained nnU-Net model, within this call.

    Use this to run an existing model -- trained here, or loaded with install_model
    -- on new images. Name the cases one of three ways (never write a script to
    build a file list):

    - ``images``: one entry per case, the list of its channel files;
    - ``input_dir`` (+ optional ``pattern``, a glob relative to it, one per channel
      for multi-channel models): ``"*.nii.gz"``, ``"*/image.nii.gz"`` (one folder
      per case), ``"*_0000.nii.gz"``. What the wildcards match is the case id.
      Without a pattern every image file in the folder is a case, and nnU-Net's
      ``<case>_0000``/``_0001`` naming is grouped by case;
    - ``cases_table`` (CSV/TSV) with ``path_column`` (one column per channel), or
      ``case_column`` + ``path_template`` (``"/data/{case}/image.nii.gz"``; any
      ``{column}`` works), and an optional ``filter`` (``"split=test"``).

    Channels go in the order the model was trained with (its ``channel_names`` from
    dataset.json; list_models shows them): the first file is channel ``_0000``, the
    second ``_0001``, and so on. The model cannot tell image types apart, so a wrong
    order gives a wrong segmentation without any error. The result repeats the order
    (``channel_order``) and which file was used as which channel
    (``channel_assignment``), and warns when file names contradict it. All channel
    files of a case must be on one voxel grid (same shape, spacing, origin and
    orientation, e.g. all registered to the first channel); otherwise the case is
    refused, nothing is resampled. The segmentation (a label map in the input's
    geometry) is written beside the case's first channel file as
    ``<stem>_desc-nnunet<id>_dseg<ending>`` (``FLAIR_desc-nnunet004_dseg.nii.gz``;
    the configuration, plans or trainer follow the id when they are not nnU-Net's
    defaults: ``nnunet004lowres``), with ``<...>_dseg.tsv`` naming its labels and a
    ``.json`` sidecar (model, folds, checkpoint, input files). With several folds the
    softmax outputs are averaged (ensemble).

    Cases whose output already exists are skipped (``skip_existing``). A case that
    cannot run (missing file, wrong channel count, channels on different voxel grids,
    NaN values) is listed with its
    reason and the others still run; a single such case raises instead. More than
    20 cases to predict are refused here: run them with start_prediction (same
    arguments), which works through them in a background job.

    The model stays loaded in a background worker for 10 minutes after a call, so
    further calls with the same model skip loading it (``model_reused``). Images too
    large for the GPU are split into chunks there instead of being predicted on the
    CPU (``accumulation``).

    Args:
        images: One entry per case: the list of its channel files, e.g.
            ``[["/ws/s1_T1.nii.gz", "/ws/s1_FLAIR.nii.gz"]]``. A plain path is
            accepted for single-channel models.
        model_dir: Trained-model folder (``.../DatasetXXX_Name/<trainer>__<plans>__<cfg>``).
        dataset: Alternatively a dataset id/name, combined with configuration,
            trainer and plans to find the model in ``<nnunet_dir>/results``.
        configuration: Model configuration (default ``"3d_fullres"``).
        trainer: Trainer class name (default ``"nnUNetTrainer"``).
        plans: Plans identifier (default ``"nnUNetPlans"``).
        folds: Folds to ensemble (default: every fold that has ``checkpoint``).
        checkpoint: Which checkpoint to load (default the final one;
            ``checkpoint_best.pth`` / ``checkpoint_latest.pth`` work for unfinished
            trainings).
        output_dir: A folder the user asked for, used as is (the files keep their
            names; cases that would share a name there are named by case id).
            Leave empty to write each segmentation beside its input image.
        device: ``"auto"`` (cuda > mps > cpu), or force ``"cuda"`` / ``"mps"`` / ``"cpu"``.
        use_mirroring: Test-time mirroring (nnU-Net default; ~2-8x slower, slightly
            better). Turn off for speed.
        tile_step_size: Sliding-window overlap step (0.5 default; larger is faster).
        save_probabilities: Also write softmax probabilities beside the segmentation
            (``<stem>_desc-nnunet<id>_probseg.npz`` + ``.pkl``, with a sidecar).
        input_dir: A folder of cases (instead of ``images``).
        pattern: Glob(s) relative to ``input_dir``, one per channel in the model's order.
        cases_table: A CSV/TSV listing the cases (instead of ``images``). Relative
            paths in it are relative to the table's folder.
        path_column: Column(s) with each case's image path, one per channel.
        case_column: Column with the case id (names the output; ``{case}`` in
            ``path_template``).
        path_template: Path(s) built from a row, one per channel, e.g.
            ``"/data/{case}/image.nii.gz"``.
        filter: Keep only matching rows: ``"split=test"``, ``"split=test,site!=B"``
            or ``{"split": "test"}``.
        skip_existing: Skip cases whose segmentation already exists (default).
            False predicts them again and overwrites.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``PredictResult`` with the output paths (``outputs``, ``sidecars``,
        ``label_tables``, ``probabilities``), ``batch`` (found, skipped,
        to_predict, written, failed with a reason per case), the model used and
        timings, the model's working resolution (``model_spacing_xyz_mm``,
        ``low_resolution``) and ``caveats``.

    Raises:
        FileNotFoundError: an input or the model is missing.
        ValueError: wrong number of channels for the model, or more than 20 cases to
            predict (use start_prediction).
    """
    batch = _resolve_batch(
        images=images,
        input_dir=input_dir,
        pattern=pattern,
        cases_table=cases_table,
        path_column=path_column,
        case_column=case_column,
        path_template=path_template,
        filter=filter,
        model_dir=model_dir,
        dataset=dataset,
        configuration=configuration,
        trainer=trainer,
        plans=plans,
        folds=folds,
        checkpoint=checkpoint,
        output_dir=output_dir,
        skip_existing=skip_existing,
        nnunet_dir=nnunet_dir,
    )
    if len(batch.todo) > SYNC_MAX_CASES:
        raise ValueError(
            f"{len(batch.todo)} cases to predict ({batch.found} found in {batch.source}, "
            f"{len(batch.skipped)} already done, {len(batch.failed)} cannot run): more than "
            f"{SYNC_MAX_CASES} do not fit in one tool call. Call start_prediction with the "
            "same arguments: it predicts them in a background job, writing "
            f"{batch.location}, and job_status(job_id) reports progress."
        )
    info = batch.info
    channels = batch.channels
    cases = [c.files for c in batch.todo]
    dirs = batch.dirs
    result: dict[str, Any] = {}
    failed = list(batch.failed)
    written: list[str] = []
    ran: list[list[str]] = []
    recorded: list[dict[str, str | None]] = []
    if cases:
        for out in batch.outputs:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
        # While a training or prediction job runs, let the worker exit after this call
        # so it does not keep GPU memory the job needs.
        gpu_job = dirs is not None and bool(_jobs.active_jobs(dirs, kinds=_jobs.GPU_KINDS))
        try:
            result = _worker.predict_worker.call(
                {
                    "model_dir": str(batch.mdir),
                    "folds": batch.folds,
                    "checkpoint": checkpoint,
                    "cases": cases,
                    "outputs": batch.outputs,
                    "prob_outputs": batch.prob_outputs,
                    "device": device,
                    "use_mirroring": use_mirroring,
                    "tile_step_size": tile_step_size,
                    "save_probabilities": save_probabilities,
                    "continue_on_error": len(cases) > 1 or batch.found > 1,
                },
                env=dirs.env() if dirs is not None else None,
                one_shot=gpu_job,
            )
        except _worker.WorkerError as exc:
            # The runner's own refusals (ValueError) reach the user without the traceback.
            first = str(exc).split("\n--- output tail ---", 1)[0]
            if first.startswith("ValueError: "):
                raise ValueError(first[len("ValueError: ") :]) from None
            raise
        written = list(result.get("outputs", []))
        bad = {int(f["index"]): str(f["error"]) for f in result.get("failed", [])}
        ok: list[int] = []
        for i, case in enumerate(batch.todo):
            if i in bad:
                failed.append({"case": case.case_id, "reason": bad[i]})
            else:
                ran.append(case.files)
                ok.append(i)
        if len(written) != len(cases) - len(bad):
            raise RuntimeError(
                f"nnU-Net wrote {len(written)} of {len(cases) - len(bad)} segmentations"
            )
        params = {
            **provenance_parameters(batch, checkpoint, use_mirroring, tile_step_size),
            "device": str(result.get("device", device)),
        }
        for i, seg in zip(ok, written, strict=True):
            recorded.append(
                _naming.record_prediction(
                    seg,
                    sources=batch.todo[i].files,
                    tool="predict",
                    parameters=params,
                    labels=batch.labels,
                    probabilities=batch.prob_outputs[i] if save_probabilities else None,
                )
            )
    resolved_device = str(result.get("device", device)) if cases else "not run"
    accumulation = [str(a) for a in result.get("accumulation", [])]
    cpu_note = (
        "\nInference ran on CPU, which is much slower than on a GPU; say so."
        if resolved_device == "cpu"
        else ""
    )
    if any(a == "cpu" for a in accumulation):
        cpu_note += (
            "\nSome images did not fit on the GPU even in chunks and were accumulated on "
            "the CPU (slow); say so."
        )
    warnings = channel_warnings(channels, ran)
    warnings += modality_warnings(
        list(info["expected_input"].get("channels", [])), list(result.get("intensity", []))
    )
    fallback = result.get("trainer_fallback")
    if fallback:
        warnings.append(
            f"The model's trainer class {fallback!r} is not installed; the network was "
            "built with nnU-Net's standard trainer and the weights loaded without mismatch."
        )
    expected: dict[str, Any] = dict(info["expected_input"])
    spacing = expected.get("spacing_xyz_mm")
    low_res = bool(expected.get("low_resolution"))
    caveats = fov_caveats(ran, expected.get("training_median_fov_xyz_mm"))
    if low_res:
        caveats.insert(0, resolution_caveat(str(info["dataset"]), spacing))
    caveat_rule = (
        "\nRelay every entry of caveats with the result; they change how far it can be trusted."
        if caveats
        else ""
    )
    assignment = [{name: path for name, path in zip(channels, case, strict=True)} for case in ran]
    warn_rule = (
        "\nShow every entry of warnings and ask the user to confirm the inputs before "
        "relying on the result."
        if warnings
        else ""
    )
    counts = _counts(batch, len(written), failed)
    batch_rule = (
        "\nReport batch: found, skipped (output already there; skip_existing=False redoes "
        "them), to_predict, written and failed, with the reason of every failed case."
        if batch.found > 1 or batch.skipped or failed
        else ""
    )
    return {
        "outputs": written,
        "sidecars": [str(r["sidecar"]) for r in recorded],
        "label_tables": [str(r["label_table"]) for r in recorded if r["label_table"]],
        "probabilities": [str(r["probabilities"]) for r in recorded if r["probabilities"]],
        "inputs": ran,
        "batch": counts,
        "model_dir": str(batch.mdir),
        "dataset": str(info["dataset"]),
        "configuration": str(info["configuration"]),
        "folds": batch.folds,
        "checkpoint": checkpoint,
        "channel_names": channels,
        "labels": dict(info["labels"]),
        "device": resolved_device,
        "predict_sec": float(result.get("predict_sec", 0.0)),
        "load_sec": float(result.get("load_sec", 0.0)),
        "model_reused": bool(result.get("model_reused", False)),
        "accumulation": accumulation,
        "export_device": [str(e) for e in result.get("export_device", [])],
        "channel_assignment": assignment,
        "channel_order": [f"_{i:04d}: {name}" for i, name in enumerate(channels)],
        "expected_input": expected,
        "model_spacing_xyz_mm": spacing,
        "low_resolution": low_res,
        "warnings": warnings,
        "caveats": caveats,
        "_render": (
            "DISPLAY RULES:\nReport each output path (for more than 5, batch.output_dir and "
            "the count); each has a .json sidecar and a _dseg.tsv label table beside it. "
            "Report the model (dataset, configuration, folds, checkpoint) "
            "with its working resolution (model_spacing_xyz_mm; say 'low-resolution' if "
            "low_resolution), the device and predict_sec. Show the label legend (labels: "
            f"name -> value).{batch_rule}{cpu_note}{caveat_rule}\n"
            "State the model's channel order from its dataset.json (channel_order) and which "
            "image was used as which input channel (channel_assignment; for many cases, the "
            f"first one and the rule), so the user can see a mix-up.{warn_rule}\n"
            "NEXT ACTION: offer to open a segmentation over its input in the viewer. The "
            "tool already verified the files exist; do not recheck."
        ),
    }


# ── background prediction ────────────────────────────────────────────────────────


class StartPredictionResult(TypedDict):
    """Result of start_prediction."""

    job_id: str | None
    status: str
    dataset: str
    model_dir: str
    output_dir: str
    output_files: list[str]
    batch: BatchCounts
    log: str | None
    error: str | None
    note: str
    _render: str
    medmcp_job: NotRequired[dict[str, Any]]


def _job_id(dataset: str, spec: dict[str, Any]) -> str:
    """Deterministic: the same call (tool or job container) gives the same job."""
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()
    return _jobs.safe_id(f"predict__{dataset}__{digest[:10]}")


def prepare_start_prediction(
    images: list[list[str] | str] | None = None,
    model_dir: Path | None = None,
    dataset: str | int | None = None,
    configuration: str = "3d_fullres",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    folds: list[str | int] | None = None,
    checkpoint: Checkpoint = "checkpoint_final.pth",
    output_dir: Path | None = None,
    device: Device = "auto",
    use_mirroring: bool = True,
    tile_step_size: float = 0.5,
    save_probabilities: bool = False,
    input_dir: Path | None = None,
    pattern: str | list[str] | None = None,
    cases_table: Path | None = None,
    path_column: str | list[str] | None = None,
    case_column: str | None = None,
    path_template: str | list[str] | None = None,
    filter: str | dict[str, str] | None = None,
    skip_existing: bool = True,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a ``start_prediction`` call; return the job to run.

    Shared by the tool and by ``medmcp-nnunet-job call start_prediction``, which
    runs the approved call in the core's job container: same checks, same job id.
    ``allow_concurrent`` is one of the call's arguments and not used here.

    Returns:
        ``kind``, ``job_id``, ``dirs``, ``request`` (for the job's runner),
        ``state`` (extra keys for state.json) and ``batch`` (the counts).

    Raises:
        As ``start_prediction``.
    """
    del allow_concurrent
    batch = _resolve_batch(
        images=images,
        input_dir=input_dir,
        pattern=pattern,
        cases_table=cases_table,
        path_column=path_column,
        case_column=case_column,
        path_template=path_template,
        filter=filter,
        model_dir=model_dir,
        dataset=dataset,
        configuration=configuration,
        trainer=trainer,
        plans=plans,
        folds=folds,
        checkpoint=checkpoint,
        output_dir=output_dir,
        skip_existing=skip_existing,
        nnunet_dir=nnunet_dir,
    )
    if batch.dirs is None:
        raise RuntimeError(
            "A background prediction keeps its state under the nnU-Net folder: pass "
            "nnunet_dir, or set the workspace."
        )
    dataset_name = str(batch.info["dataset"])
    request: dict[str, Any] = {
        "model_dir": str(batch.mdir),
        "folds": batch.folds,
        "checkpoint": checkpoint,
        "device": device,
        "use_mirroring": use_mirroring,
        "tile_step_size": tile_step_size,
        "save_probabilities": save_probabilities,
        "skip_existing": skip_existing,
        "file_ending": batch.ending,
        "cases": [
            {"case_id": c.case_id, "files": c.files, "output": o, "prob_output": p}
            for c, o, p in zip(batch.todo, batch.outputs, batch.prob_outputs, strict=True)
        ],
        # What run_batch writes beside each segmentation (sidecar, label table).
        "provenance": {
            "tool": "start_prediction",
            "parameters": provenance_parameters(batch, checkpoint, use_mirroring, tile_step_size),
            "labels": {str(k): v for k, v in batch.labels.items()},
        },
    }
    counts = _counts(batch, 0, batch.failed)
    return {
        "kind": "predict",
        "job_id": _job_id(dataset_name, batch.spec),
        "dirs": batch.dirs,
        "request": request,
        "batch": counts,
        "dataset": dataset_name,
        # The first segmentations the job will write (each with sidecar and label table).
        "output_files": [o + batch.ending for o in batch.outputs][:_LIST_MAX],
        "state": {
            "dataset": dataset_name,
            "model_dir": str(batch.mdir),
            "output_dir": batch.location,
            "source": batch.source,
            "found": batch.found,
            "skipped_before_start": len(batch.skipped),
            # Cases refused before nnU-Net ran (missing file or channel, bad header).
            "precheck_failed": batch.failed,
        },
    }


def start_prediction(
    images: list[list[str] | str] | None = None,
    model_dir: Path | None = None,
    dataset: str | int | None = None,
    configuration: str = "3d_fullres",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    folds: list[str | int] | None = None,
    checkpoint: Checkpoint = "checkpoint_final.pth",
    output_dir: Path | None = None,
    device: Device = "auto",
    use_mirroring: bool = True,
    tile_step_size: float = 0.5,
    save_probabilities: bool = False,
    input_dir: Path | None = None,
    pattern: str | list[str] | None = None,
    cases_table: Path | None = None,
    path_column: str | list[str] | None = None,
    case_column: str | None = None,
    path_template: str | list[str] | None = None,
    filter: str | dict[str, str] | None = None,
    skip_existing: bool = True,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> StartPredictionResult:
    """Segment a large batch of cases in a background job and return at once.

    Takes the same arguments as predict (``images``, or ``input_dir`` + ``pattern``,
    or ``cases_table`` + ``path_column`` / ``case_column`` + ``path_template`` +
    ``filter``); use it for more than 20 cases, or whenever the batch could take
    longer than a few minutes. The cases are checked and counted now (found,
    skipped because the output exists, cannot run, to predict); the job loads the
    model once and works through them one by one. A case that fails is recorded
    with its reason and the rest go on. Each segmentation goes beside its case's
    first channel file as ``<stem>_desc-nnunet<id>_dseg<ending>`` with its label
    table and sidecar, as in predict (or into ``output_dir`` when given).

    Follow it with job_status(job_id), stop it with stop_job(job_id). Calling
    start_prediction again with the same arguments after a stop or interruption
    continues: finished cases are skipped.

    Args:
        images: As predict.
        model_dir: As predict.
        dataset: As predict.
        configuration: As predict.
        trainer: As predict.
        plans: As predict.
        folds: As predict.
        checkpoint: As predict.
        output_dir: As predict (default: beside each input image).
        device: As predict.
        use_mirroring: As predict.
        tile_step_size: As predict.
        save_probabilities: As predict.
        input_dir: As predict.
        pattern: As predict.
        cases_table: As predict.
        path_column: As predict.
        case_column: As predict.
        path_template: As predict.
        filter: As predict.
        skip_existing: As predict.
        allow_concurrent: Start even while a training or another prediction job
            runs (they share the GPU and slow each other down).
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``StartPredictionResult``: ``job_id``, status, ``batch`` counts, where the
        segmentations go (``output_dir``: a folder, or "beside each input image"),
        the first planned output files (``output_files``) and how long the job keeps
        running (``note``).

    Raises:
        FileNotFoundError: the model, the folder or the table is missing.
        ValueError: the cases cannot be named this way (the message says why).
        RuntimeError: another GPU job runs, or this one already does.
    """
    arguments: dict[str, Any] = {
        "images": images,
        "model_dir": model_dir,
        "dataset": dataset,
        "configuration": configuration,
        "trainer": trainer,
        "plans": plans,
        "folds": folds,
        "checkpoint": checkpoint,
        "output_dir": output_dir,
        "device": device,
        "use_mirroring": use_mirroring,
        "tile_step_size": tile_step_size,
        "save_probabilities": save_probabilities,
        "input_dir": input_dir,
        "pattern": pattern,
        "cases_table": cases_table,
        "path_column": path_column,
        "case_column": case_column,
        "path_template": path_template,
        "filter": filter,
        "skip_existing": skip_existing,
        "allow_concurrent": allow_concurrent,
        "nnunet_dir": nnunet_dir,
    }
    job = prepare_start_prediction(**arguments)
    counts: BatchCounts = job["batch"]
    dirs: NnunetDirs = job["dirs"]
    job_id = str(job["job_id"])
    dataset_name = str(job["dataset"])
    model = str(job["state"]["model_dir"])
    if counts["to_predict"] == 0:
        return {
            "dataset": dataset_name,
            "model_dir": model,
            "output_dir": counts["output_dir"],
            "output_files": [],
            "batch": counts,
            "job_id": None,
            "status": "nothing to do",
            "log": None,
            "error": None,
            "note": "No job was started: every case is already done or cannot run.",
            "_render": (
                "DISPLAY RULES:\nSay no job was started and why: batch.skipped cases already "
                "have their output in output_dir (skip_existing=False redoes them) and "
                "batch.failed cases cannot run (give each reason)."
            ),
        }
    started = background.start(
        dirs, job_id, "start_prediction", arguments, gpu=True, allow_concurrent=allow_concurrent
    )
    render = background.started_render(
        started,
        what="prediction",
        report="job_id, the model, batch (found, skipped, to_predict, failed with reasons) "
        "and output_dir (where the segmentations are written: each beside its input as "
        "<stem>_desc-nnunet<id>_dseg, unless a folder was named)",
        resume="call start_prediction again with the same arguments: finished cases are skipped",
    )
    out: StartPredictionResult = {
        "dataset": dataset_name,
        "model_dir": model,
        "output_dir": counts["output_dir"],
        "output_files": list(job["output_files"]),
        "batch": counts,
        "job_id": job_id,
        "status": str(started["status"]),
        "log": str(started["log"]),
        "error": started.get("error"),
        "note": str(started["note"]),
        "_render": render,
    }
    if started.get("medmcp_job"):
        out["medmcp_job"] = started["medmcp_job"]
    return out
