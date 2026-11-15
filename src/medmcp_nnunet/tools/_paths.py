"""Where nnU-Net's three folders live, and naming helpers shared by every tool.

nnU-Net is configured through three environment variables -- ``nnUNet_raw``,
``nnUNet_preprocessed`` and ``nnUNet_results`` -- read when it is imported. A stack
container is ephemeral (``docker run --rm``), so all three must live in the
workspace, which is the only thing that survives it. They are kept together under
one root, ``<root>/{raw,preprocessed,results}``, plus ``<root>/jobs`` for this
stack's background-job records and ``<root>/exports`` for model zips.

The root resolves, first match wins:

1. the ``nnunet_dir`` argument of the tool call;
2. ``nnUNet_raw`` + ``nnUNet_preprocessed`` + ``nnUNet_results`` all set in the
   environment (a host-native install that already has nnU-Net configured) -- used
   as they are, and jobs/exports go beside ``nnUNet_results``;
3. ``MEDMCP_NNUNET_DIR``;
4. ``$MEDMCP_WORKSPACE/nnunet`` (host-native installs inherit this from the core);
5. ``<workspace>/nnunet``, where the workspace is the bind mount the core gives the
   container. The core passes no environment into a stack container, only the
   ``-v <ws>:<ws>`` mount, so the mount is found in ``/proc/self/mountinfo``.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

# Mount points that are never the workspace: the container's own filesystem, the
# kernel's pseudo-filesystems, and the files and libraries the runtime injects
# (docker's /etc/hosts and friends, the NVIDIA CDI driver libraries under /usr).
_SYSTEM_MOUNT_PREFIXES: tuple[str, ...] = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/run",
    "/var/run",
    "/app",
)
_PSEUDO_FS: frozenset[str] = frozenset(
    {"proc", "sysfs", "devpts", "mqueue", "cgroup", "cgroup2", "overlay", "devtmpfs", "nsfs"}
)

DATASET_RE: re.Pattern[str] = re.compile(r"^Dataset(\d{3})_([A-Za-z0-9][A-Za-z0-9_\-]*)$")


@dataclass(frozen=True)
class NnunetDirs:
    """Resolved nnU-Net folders for one tool call."""

    root: Path
    raw: Path
    preprocessed: Path
    results: Path
    jobs: Path
    exports: Path
    source: str

    def env(self) -> dict[str, str]:
        """Environment variables that point nnU-Net at these folders."""
        return {
            "nnUNet_raw": str(self.raw),
            "nnUNet_preprocessed": str(self.preprocessed),
            "nnUNet_results": str(self.results),
        }

    def ensure(self) -> None:
        """Create the folders if they do not exist yet."""
        for d in (self.raw, self.preprocessed, self.results, self.jobs, self.exports):
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, str]:
        """JSON-friendly summary for tool results."""
        return {
            "root": str(self.root),
            "raw": str(self.raw),
            "preprocessed": str(self.preprocessed),
            "results": str(self.results),
            "resolved_from": self.source,
        }


def _from_root(root: Path, source: str) -> NnunetDirs:
    root = root.expanduser().resolve()
    return NnunetDirs(
        root=root,
        raw=root / "raw",
        preprocessed=root / "preprocessed",
        results=root / "results",
        jobs=root / "jobs",
        exports=root / "exports",
        source=source,
    )


def _unescape_mount(path: str) -> str:
    r"""Undo mountinfo's octal escaping (``\040`` for a space, etc.)."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), path)


def detect_workspace_mount(mountinfo: Path = Path("/proc/self/mountinfo")) -> Path | None:
    """Find the workspace bind mount inside a stack container.

    Returns the single top-level non-system directory mount (nested mounts such as
    the core's ``external_drives`` live inside the workspace and are ignored), or
    ``None`` when there is no such mount or more than one candidate.
    """
    try:
        lines = mountinfo.read_text().splitlines()
    except OSError:
        return None
    candidates: list[str] = []
    for line in lines:
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields = left.split()
        fstype = right.split()[0] if right.split() else ""
        if len(fields) < 5 or fstype in _PSEUDO_FS:
            continue
        mount_point = _unescape_mount(fields[4])
        if mount_point == "/" or any(
            mount_point == p or mount_point.startswith(p + "/") for p in _SYSTEM_MOUNT_PREFIXES
        ):
            continue
        if not Path(mount_point).is_dir():
            continue
        candidates.append(mount_point.rstrip("/"))
    top = sorted(
        {c for c in candidates if not any(c != o and c.startswith(o + "/") for o in candidates)}
    )
    return Path(top[0]) if len(top) == 1 else None


def resolve_dirs(nnunet_dir: Path | None = None) -> NnunetDirs:
    """Resolve the nnU-Net folders for a tool call (see the module docstring).

    Raises:
        RuntimeError: when no location can be determined; the message tells the
            caller to pass ``nnunet_dir``.
    """
    if nnunet_dir is not None:
        return _from_root(Path(nnunet_dir), "nnunet_dir argument")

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

    workspace = os.environ.get("MEDMCP_WORKSPACE")
    if workspace:
        return _from_root(Path(workspace) / "nnunet", "MEDMCP_WORKSPACE")

    mount = detect_workspace_mount()
    if mount is not None:
        return _from_root(mount / "nnunet", f"workspace mount {mount}")

    raise RuntimeError(
        "Could not determine where nnU-Net's folders should live: no workspace mount "
        "was found and neither MEDMCP_NNUNET_DIR nor MEDMCP_WORKSPACE is set. Pass "
        "nnunet_dir (an absolute folder inside the workspace, e.g. <workspace>/nnunet)."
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
