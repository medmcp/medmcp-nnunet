"""Segment images with a trained nnU-Net model."""

import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from medmcp_nnunet.tools import _jobs, _worker
from medmcp_nnunet.tools._paths import image_stem, resolve_dirs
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


def _input_fov_mm(path: str) -> list[float] | None:
    """Field of view of an image in mm (size times spacing), from its header only."""
    import SimpleITK as sitk  # noqa: N813

    reader: Any = sitk.ImageFileReader()  # SimpleITK's stubs leave these untyped
    reader.SetFileName(path)
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return None
    size: tuple[int, ...] = tuple(reader.GetSize())
    spacing: tuple[float, ...] = tuple(reader.GetSpacing())
    return [round(n * sp, 1) for n, sp in zip(size, spacing, strict=True)]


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
            if not Path(p).is_file():
                raise FileNotFoundError(f"Input not found: {p}")
        cases.append(resolved)
    if not cases:
        raise ValueError("no images given")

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
