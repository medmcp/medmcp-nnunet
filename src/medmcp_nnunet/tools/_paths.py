"""Where nnU-Net's three folders live, and naming helpers shared by every tool.

nnU-Net is configured through three environment variables -- ``nnUNet_raw``,
``nnUNet_preprocessed`` and ``nnUNet_results`` -- read when it is imported. A stack
container is ephemeral (``docker run --rm``), so all three must live in the
workspace, which is the only thing that survives it. They are kept together under
one root, ``<root>/{raw,preprocessed,results}``, plus ``<root>/jobs`` for this
stack's background-job records. That root is workspace state (training data,
trained weights, job records), so by MedMCP's file convention it is
``<workspace>/.medmcp-workspace/nnunet``.

The root resolves, first match wins:

1. the ``nnunet_dir`` argument of the tool call (``<workspace>/nnunet``, the old
   default, counts as "the default" and is moved like 4.);
2. ``nnUNet_raw`` + ``nnUNet_preprocessed`` + ``nnUNet_results`` all set in the
   environment (a host-native install that already has nnU-Net configured) -- used
   as they are, and jobs go beside ``nnUNet_results``;
3. ``MEDMCP_NNUNET_DIR``;
4. ``$MEDMCP_WORKSPACE/.medmcp-workspace/nnunet`` (host-native installs inherit
   ``MEDMCP_WORKSPACE`` from the core);
5. ``<workspace>/.medmcp-workspace/nnunet``, where the workspace is the bind mount
   the core gives the container. The core passes no environment into a stack
   container, only the ``-v <ws>:<ws>`` mount, so the mount is found in
   ``/proc/self/mountinfo``.

In 4. and 5. a ``<workspace>/nnunet`` from before the convention is moved there on
first use (one rename; :func:`workspace_root_dir`). It is left where it is, and
used from there, while a job in it is running, or when moving it would copy it
(it is a mount point or on another filesystem). Its ``predictions/`` folder (the old
default for segmentations) goes to ``results/medmcp/nnunet/predictions``.
"""

import contextlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from medmcp_nnunet import _outputs
from medmcp_nnunet._outputs import detect_workspace_mount

__all__ = ["detect_workspace_mount"]

log = logging.getLogger(__name__)

DATASET_RE: re.Pattern[str] = re.compile(r"^Dataset(\d{3})_([A-Za-z0-9][A-Za-z0-9_\-]*)$")

#: Where the root was before MedMCP's file convention, relative to the workspace.
LEGACY_ROOT = "nnunet"
#: Its place now: ``<workspace>/.medmcp-workspace/nnunet``.
STATE_PARTS = ("nnunet",)


@dataclass(frozen=True)
class NnunetDirs:
    """Resolved nnU-Net folders for one tool call."""

    root: Path
    raw: Path
    preprocessed: Path
    results: Path
    jobs: Path
    #: Where a model zip or training package goes when there is no workspace
    #: (with one, they go to ``results/medmcp/nnunet``).
    exports: Path
    source: str
    #: Why an old ``<workspace>/nnunet`` was not moved yet (empty when it was, or none).
    note: str = ""

    def env(self) -> dict[str, str]:
        """Environment variables that point nnU-Net at these folders."""
        return {
            "nnUNet_raw": str(self.raw),
            "nnUNet_preprocessed": str(self.preprocessed),
            "nnUNet_results": str(self.results),
        }

    def ensure(self) -> None:
        """Create the folders if they do not exist yet."""
        for d in (self.raw, self.preprocessed, self.results, self.jobs):
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, str]:
        """JSON-friendly summary for tool results."""
        out = {
            "root": str(self.root),
            "raw": str(self.raw),
            "preprocessed": str(self.preprocessed),
            "results": str(self.results),
            "resolved_from": self.source,
        }
        if self.note:
            out["note"] = self.note
        return out


def _from_root(root: Path, source: str, note: str = "") -> NnunetDirs:
    root = root.expanduser().resolve()
    return NnunetDirs(
        root=root,
        raw=root / "raw",
        preprocessed=root / "preprocessed",
        results=root / "results",
        jobs=root / "jobs",
        exports=root / "exports",
        source=source,
        note=note,
    )


def _holds_files(folder: Path) -> bool:
    return folder.is_dir() and any(folder.iterdir())


def _device(path: Path) -> int | None:
    """The filesystem of *path* itself (a symlink: the one it lies on), or of its nearest parent."""
    probe = path
    while True:
        with contextlib.suppress(OSError):
            return os.lstat(probe).st_dev
        if probe.parent == probe:
            return None
        probe = probe.parent


def _migration_blocker(legacy: Path, target: Path) -> str:
    """Why *legacy* must not be moved to *target* now ("" when it may be)."""
    if os.path.ismount(legacy):
        return f"{legacy} is a mount point; moving it would copy all of its data"
    if _device(legacy) != _device(target.parent):
        return f"{legacy} is on another filesystem than {target.parent}; moving it would copy it"
    from medmcp_nnunet.tools import _jobs  # _jobs imports this module

    running = _jobs.active_jobs(_from_root(legacy, "legacy"))
    if running:
        names = ", ".join(str(s.get("job_id")) for s in running)
        return f"job(s) {names} are running in {legacy}; it is moved once they have ended"
    return ""


def _rebase(value: object, moves: list[tuple[str, str]]) -> object:
    """*value* with every path string under an old prefix moved to its new one."""
    if isinstance(value, str):
        for old, new in moves:
            if value == old or value.startswith(old + os.sep):
                return new + value[len(old) :]
        return value
    if isinstance(value, list):
        return [_rebase(v, moves) for v in cast("list[object]", value)]
    if isinstance(value, dict):
        return {k: _rebase(v, moves) for k, v in cast("dict[str, object]", value).items()}
    return value


def _rebase_job_records(jobs: Path, moves: list[tuple[str, str]]) -> None:
    """Point the job records' paths (log, fold folder, outputs) at the moved folders."""
    if not jobs.is_dir():
        return
    for state_file in jobs.glob("*/state.json"):
        try:
            state: object = json.loads(state_file.read_text())
        except (OSError, ValueError):
            continue
        rebased = _rebase(state, moves)
        if rebased != state:
            tmp = state_file.with_name(f".state.json.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(rebased, indent=2, default=str))
            tmp.replace(state_file)


def workspace_root_dir(workspace: Path) -> tuple[Path, str]:
    """nnU-Net's root in *workspace*, moving ``<workspace>/nnunet`` there first.

    Returns the root and, when the old folder had to stay where it is (a running
    job, a mount point, another filesystem), why; the old folder is then the root.
    """
    ws = workspace.expanduser().resolve()
    legacy = ws / LEGACY_ROOT
    target = ws.joinpath(_outputs.STATE_DIR, *STATE_PARTS)
    if not legacy.exists() or legacy.resolve() == target.resolve():
        return target, ""
    if _holds_files(target):
        # Both exist: the state_dir rule keeps the new one and leaves the old alone.
        return _outputs.state_dir(*STATE_PARTS, legacy=[LEGACY_ROOT], workspace=ws), ""
    blocker = _migration_blocker(legacy, target)
    if blocker:
        log.warning("not moving %s to %s: %s", legacy, target, blocker)
        return legacy, f"{legacy} was not moved to {target}: {blocker}."
    moves: list[tuple[str, str]] = []
    predictions = legacy / "predictions"
    if predictions.is_dir():
        to = _outputs.results_root(ws) / "nnunet" / "predictions"
        if _outputs.migrate(predictions, to):
            moves.append((str(predictions), str(to)))
    root = _outputs.state_dir(*STATE_PARTS, legacy=[LEGACY_ROOT], workspace=ws, create=False)
    if not legacy.exists():
        moves.append((str(legacy), str(root)))
    _rebase_job_records(root / "jobs", moves)
    return root, ""


def _workspace_mount() -> Path | None:
    try:
        return detect_workspace_mount()
    except OSError:  # an unreadable mount point (another user's) is not the workspace
        return None


def resolve_dirs(nnunet_dir: Path | None = None) -> NnunetDirs:
    """Resolve the nnU-Net folders for a tool call (see the module docstring).

    Raises:
        RuntimeError: when no location can be determined; the message tells the
            caller to pass ``nnunet_dir``.
    """
    workspace = os.environ.get("MEDMCP_WORKSPACE", "").strip()
    if nnunet_dir is not None:
        given = Path(nnunet_dir).expanduser().resolve()
        ws = Path(workspace).expanduser().resolve() if workspace else _workspace_mount()
        if ws is not None and given == ws.resolve() / LEGACY_ROOT:
            root, note = workspace_root_dir(ws)
            return _from_root(root, "nnunet_dir argument (the workspace default)", note)
        return _from_root(given, "nnunet_dir argument")

    env_raw = os.environ.get("nnUNet_raw")
    env_pre = os.environ.get("nnUNet_preprocessed")
    env_res = os.environ.get("nnUNet_results")
    if env_raw and env_pre and env_res:
        results = Path(env_res).resolve()
        return NnunetDirs(
            root=results.parent,
            raw=Path(env_raw).resolve(),
            preprocessed=Path(env_pre).resolve(),
            results=results,
            jobs=results.parent / "medmcp_jobs",
            exports=results.parent / "medmcp_exports",
            source="nnUNet_raw/nnUNet_preprocessed/nnUNet_results environment",
        )

    explicit = os.environ.get("MEDMCP_NNUNET_DIR")
    if explicit:
        return _from_root(Path(explicit), "MEDMCP_NNUNET_DIR")

    if workspace:
        root, note = workspace_root_dir(Path(workspace))
        return _from_root(root, "MEDMCP_WORKSPACE", note)

    mount = _workspace_mount()
    if mount is not None:
        root, note = workspace_root_dir(mount)
        return _from_root(root, f"workspace mount {mount}", note)

    raise RuntimeError(
        "Could not determine where nnU-Net's folders should live: no workspace mount "
        "was found and neither MEDMCP_NNUNET_DIR nor MEDMCP_WORKSPACE is set. Pass "
        "nnunet_dir (an absolute folder inside the workspace, e.g. "
        "<workspace>/.medmcp-workspace/nnunet)."
    )


def find_dataset_name(dirs: NnunetDirs, dataset: str | int) -> str:
    """Resolve a dataset id (``4``, ``"004"``) or full name to ``DatasetXXX_Name``.

    Searches raw, preprocessed and results.

    Raises:
        FileNotFoundError: no dataset with that id/name exists.
        ValueError: the id matches more than one differently named dataset.
    """
    text = str(dataset).strip()
    if DATASET_RE.match(text):
        for base in (dirs.raw, dirs.preprocessed, dirs.results):
            if (base / text).is_dir():
                return text
        raise FileNotFoundError(f"No dataset named {text} in {dirs.root}")
    if not text.isdigit():
        raise ValueError(f"dataset must be an integer id or a DatasetXXX_Name, got {dataset!r}")
    prefix = f"Dataset{int(text):03d}_"
    names: set[str] = set()
    for base in (dirs.raw, dirs.preprocessed, dirs.results):
        if base.is_dir():
            names.update(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if not names:
        raise FileNotFoundError(f"No dataset with id {int(text)} in {dirs.root}")
    if len(names) > 1:
        raise ValueError(
            f"Dataset id {int(text)} is ambiguous ({', '.join(sorted(names))}); pass the full name."
        )
    return names.pop()


def model_folder_name(trainer: str, plans: str, configuration: str) -> str:
    """nnU-Net's trained-model folder name: ``<trainer>__<plans>__<configuration>``."""
    return f"{trainer}__{plans}__{configuration}"


def image_stem(path: Path) -> str:
    """Filename without its image extension (handles ``.nii.gz``)."""
    name = path.name
    for ext in (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".gipl", ".tif", ".tiff", ".png"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


def image_ending(path: Path) -> str:
    """The image extension of ``path`` (``.nii.gz`` counts as one extension)."""
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def check_input_file(path: str | Path) -> None:
    """Refuse an input that is not an image file, saying what to do instead.

    Raises:
        ValueError: ``path`` is a folder (typically a DICOM series).
        FileNotFoundError: ``path`` does not exist.
    """
    p = Path(path)
    if p.is_dir():
        raise ValueError(
            f"{p} is a folder (a DICOM series?), not an image file. nnU-Net reads image "
            "files (NIfTI .nii.gz, .nrrd, .mha): convert the series to NIfTI first, then "
            "pass the .nii.gz file."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Input not found: {p}")
