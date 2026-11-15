"""Segment images with a trained nnU-Net model."""

import re
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from medmcp_nnunet.tools import _jobs, _worker
from medmcp_nnunet.tools._paths import check_input_file, image_stem, resolve_dirs
from medmcp_nnunet.tools.models import describe_model, require_trusted, resolve_model_dir

Device = Literal["auto", "cuda", "mps", "cpu"]
Checkpoint = Literal["checkpoint_final.pth", "checkpoint_best.pth", "checkpoint_latest.pth"]


class PredictResult(TypedDict):
    """Result of predict."""

    outputs: list[str]
    inputs: list[list[str]]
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
        "components": int(reader.GetNumberOfComponents()),
    }


def _input_fov_mm(path: str) -> list[float] | None:
    """Field of view of an image in mm (size times spacing), from its header only."""
    head = _header(path)
    if head is None:
        return None
    return [round(n * sp, 1) for n, sp in zip(head["size"], head["spacing"], strict=True)]


def check_inputs(cases: list[list[str]], channels: list[str], model_dims: int | None) -> None:
    """Refuse inputs nnU-Net would crash on or silently mis-segment, saying what to change.

    From the headers only: a 4D file where the model wants one 3D file per channel, a
    2D image for a 3D model, an RGB/vector image, and channels of one case on
    different voxel grids. Unreadable headers are left to nnU-Net.

    Raises:
        ValueError: the first problem found.
    """
    for i, case in enumerate(cases):
        heads = [_header(p) for p in case]
        for ch, (path, head) in enumerate(zip(case, heads, strict=True)):
            if head is None:
                continue
            name = Path(path).name
            dims = len(head["size"])
            if dims == 4:
                raise ValueError(
                    f"case {i}: {name} is 4D with {head['size'][3]} volumes, but the model "
                    f"expects {len(channels)} 3D file(s), one per channel {channels}. Split "
                    "the volumes into separate files and pass the ones the model needs, in "
                    "that order."
                )
            if dims == 2 and model_dims == 3:
                raise ValueError(
                    f"case {i}: {name} is a 2D image, but this is a 3D model. Give it the 3D "
                    "volume, or use a model trained on 2D images."
                )
            if head["components"] != 1:
                raise ValueError(
                    f"case {i}: {name} has {head['components']} components per voxel (RGB or "
                    "vector image); the model expects one grey value per voxel."
                )
            first = heads[0]
            if ch and first is not None and head["size"] != first["size"]:
                raise ValueError(
                    f"case {i}: channel {ch} ({channels[ch]!r}, {name}) has shape "
                    f"{head['size']} but channel 0 ({channels[0]!r}) has {first['size']}. All "
                    "channels of a case must share one voxel grid: register/resample them "
                    "onto the first channel first."
                )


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


def predict(
    images: list[list[str] | str],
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
    nnunet_dir: Path | None = None,
) -> PredictResult:
    """Segment one or more cases with a trained nnU-Net model.

    Use this to run an existing model -- trained here, or loaded with install_model
    -- on new images. Each case is the list of its input channel files in the order
    the model was trained with (its ``channel_names``; list_models shows them): the
    model cannot tell image types apart, so a wrong order or a wrong sequence gives
    a wrong segmentation without any error. Only the number of files per case is
    checked; the result repeats which file was used as which channel
    (``channel_assignment``) and warns when file names contradict it. No renaming to
    nnU-Net's ``_0000`` convention is needed. The segmentation is written as
    ``<output_dir>/<first-channel stem>_<Dataset>_seg<ending>`` with the model's file
    format, in the input's geometry. With several folds the softmax outputs are
    averaged (ensemble).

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
        output_dir: Where to write the segmentations. Default: next to the first
            case's first image.
        device: ``"auto"`` (cuda > mps > cpu), or force ``"cuda"`` / ``"mps"`` / ``"cpu"``.
        use_mirroring: Test-time mirroring (nnU-Net default; ~2-8x slower, slightly
            better). Turn off for speed.
        tile_step_size: Sliding-window overlap step (0.5 default; larger is faster).
        save_probabilities: Also write softmax probabilities (``.npz``).
        nnunet_dir: Root holding nnU-Net's folders (default ``<workspace>/nnunet``).

    Returns:
        ``PredictResult`` with the output paths, the model used and timings, the
        model's working resolution (``model_spacing_xyz_mm``, ``low_resolution``) and
        ``caveats``: a low-resolution model, or an input whose field of view is much
        smaller than the model's training images.

    Raises:
        FileNotFoundError: an input or the model is missing.
        ValueError: wrong number of channels for the model.
    """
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
    channels: list[str] = list(info["channel_names"])
    cases: list[list[str]] = []
    for i, case in enumerate(images):
        chans = [case] if isinstance(case, str) else list(case)
        if len(chans) != len(channels):
            raise ValueError(
                f"case {i} has {len(chans)} file(s) but the model expects {len(channels)} "
                f"channel(s): {channels}"
            )
        resolved = [str(Path(c).resolve()) for c in chans]
        for p in resolved:
            check_input_file(p)
        cases.append(resolved)
    if not cases:
        raise ValueError("no images given")
    patch: object = info["expected_input"].get("patch_size")
    model_dims = len(cast("list[object]", patch)) if isinstance(patch, list) else None
    check_inputs(cases, channels, model_dims)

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

    out_dir = Path(output_dir) if output_dir is not None else Path(cases[0][0]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [str(out_dir / f"{image_stem(Path(c[0]))}_{info['dataset']}_seg") for c in cases]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Two cases share a first-channel file name; give them distinct names.")

    # While a training job runs, let the worker exit after this call so it does not
    # keep GPU memory the training needs.
    training_active = dirs is not None and bool(_jobs.active_jobs(dirs))
    try:
        result = _worker.predict_worker.call(
            {
                "model_dir": str(mdir),
                "folds": use_folds,
                "checkpoint": checkpoint,
                "cases": cases,
                "outputs": outputs,
                "device": device,
                "use_mirroring": use_mirroring,
                "tile_step_size": tile_step_size,
                "save_probabilities": save_probabilities,
            },
            env=dirs.env() if dirs is not None else None,
            one_shot=training_active,
        )
    except _worker.WorkerError as exc:
        # The runner's own refusals (ValueError) reach the user without the traceback.
        first = str(exc).split("\n--- output tail ---", 1)[0]
        if first.startswith("ValueError: "):
            raise ValueError(first[len("ValueError: ") :]) from None
        raise
    written: list[str] = list(result.get("outputs", []))
    if len(written) != len(cases):
        raise RuntimeError(f"nnU-Net wrote {len(written)} of {len(cases)} segmentations")
    resolved_device = str(result.get("device", device))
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
    warnings = channel_warnings(channels, cases)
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
    caveats = fov_caveats(cases, expected.get("training_median_fov_xyz_mm"))
    if low_res:
        caveats.insert(0, resolution_caveat(str(info["dataset"]), spacing))
    caveat_rule = (
        "\nRelay every entry of caveats with the result; they change how far it can be trusted."
        if caveats
        else ""
    )
    assignment = [{name: path for name, path in zip(channels, case, strict=True)} for case in cases]
    warn_rule = (
        "\nShow every entry of warnings and ask the user to confirm the inputs before "
        "relying on the result."
        if warnings
        else ""
    )
    return {
        "outputs": written,
        "inputs": cases,
        "model_dir": str(mdir),
        "dataset": str(info["dataset"]),
        "configuration": str(info["configuration"]),
        "folds": use_folds,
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
        "expected_input": expected,
        "model_spacing_xyz_mm": spacing,
        "low_resolution": low_res,
        "warnings": warnings,
        "caveats": caveats,
        "_render": (
            "DISPLAY RULES:\nReport each output path, the model (dataset, configuration, "
            "folds, checkpoint) with its working resolution (model_spacing_xyz_mm; say "
            "'low-resolution' if low_resolution), the device and predict_sec. Show the label "
            f"legend (labels: name -> value).{cpu_note}{caveat_rule}\n"
            "State which image was used as which input channel (channel_assignment), so "
            f"the user can see a mix-up.{warn_rule}\n"
            "NEXT ACTION: offer to open the segmentation over the input in the viewer. The "
            "tool already verified the files exist; do not recheck."
        ),
    }
