"""Find the cases of a prediction batch: explicit files, a folder, or a table.

Three ways to name a batch, all ending in the same list of :class:`Case` (a case
id and its channel files in the model's order):

- ``images``: one entry per case, as before.
- ``input_dir`` + ``pattern``: a glob per channel, relative to the folder
  (``"*/imaging.nii.gz"``, ``"*_0000.nii.gz"``). What the wildcards matched is
  the case id, so the channels of one case pair up by it. Without a pattern the
  folder's image files are the cases, or nnU-Net's ``<case>_0000`` layout is
  grouped by case.
- ``cases_table`` (CSV/TSV) with a path column per channel, or a case column and
  a path template per channel (``"/data/{case}/imaging.nii.gz"``), and an
  optional row filter (``"split=test"``).

A case that cannot be run (a missing file or channel) is reported in
``problems`` with the reason, and the other cases still run.

Segmentations written beside their images (``X_desc-nnunet004_dseg.nii.gz``, any
MedMCP ``_desc-<method>_dseg`` / ``_mask`` / ``_probseg``) are never cases, so a
folder can be predicted again after its segmentations landed in it. A pattern that
itself names ``_desc-`` still matches them.
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from medmcp_nnunet.tools._naming import is_derived_segmentation
from medmcp_nnunet.tools._paths import image_stem

#: Image endings nnU-Net reads (SimpleITK / NiBabel readers).
IMAGE_ENDINGS = (".nii.gz", ".nii", ".nrrd", ".mha", ".gipl")
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.\-]+")
_NNUNET_CHANNEL = re.compile(r"^(?P<case>.+)_(?P<ch>\d{4})$")


@dataclass
class Case:
    """One case: its id and its channel files in the model's order."""

    case_id: str
    files: list[str]


@dataclass
class Found:
    """The cases of a batch and the ones that cannot run, with why."""

    cases: list[Case] = field(default_factory=list[Case])
    problems: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    source: str = ""


def clean_id(text: str) -> str:
    """A case id usable in a file name."""
    return _SAFE_ID.sub("_", text).strip("_.") or "case"


def _as_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def _is_image(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.name.lower().endswith(IMAGE_ENDINGS)
    )


# ── folder + glob ────────────────────────────────────────────────────────────────


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A regex for a glob pattern whose groups capture what each wildcard matched."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:(.*)/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append("(.*)")
            i += 2
            continue
        if c == "*":
            out.append("([^/]*)")
        elif c == "?":
            out.append("([^/])")
        elif c == "[":
            end = pattern.find("]", i + 1)
            if end == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1 : end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"([{body}])")
                i = end
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out) + r"\Z")


def _case_name(pattern: str, path: Path, key: str) -> str:
    """The case id for a file matched by ``pattern``.

    Its name without the pattern's fixed tail (``case1`` for ``*_0000.nii.gz``), or,
    when only folders are wildcards (``*/image.nii.gz``), what they matched.
    """
    last = pattern.rsplit("/", 1)[-1]
    cut = max(last.rfind("*"), last.rfind("?"), last.rfind("]"))
    if cut == -1:
        return key
    tail = last[cut + 1 :]
    name = path.name
    if tail and name.endswith(tail):
        name = name[: -len(tail)]
    return image_stem(Path(name)) or key


def _glob(root: Path, pattern: str, exclude: Path | None) -> dict[str, Path]:
    """Files under ``root`` matching ``pattern``, keyed by what the wildcards matched."""
    if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise ValueError(f"pattern {pattern!r} must be relative to input_dir, without '..'")
    rx = _glob_regex(pattern)
    found: dict[str, Path] = {}
    keep_derived = "_desc-" in pattern
    for path in sorted(root.glob(pattern)):
        if not _is_image(path) or (exclude is not None and path.is_relative_to(exclude)):
            continue
        if not keep_derived and is_derived_segmentation(path):
            continue
        rel = path.relative_to(root).as_posix()
        m = rx.match(rel)
        groups = [g for g in (m.groups() if m else ()) if g]
        key = "_".join(groups) if groups else image_stem(path)
        if key in found:
            raise ValueError(
                f"pattern {pattern!r} matches both {found[key].relative_to(root)} and {rel} "
                f"for case {key!r}; make it specific enough to match one file per case."
            )
        found[key] = path
    return found


def from_folder(
    input_dir: Path,
    pattern: str | list[str] | None,
    channels: list[str],
    exclude: Path | None = None,
) -> Found:
    """Cases in a folder, by one glob pattern per channel (see the module docstring).

    Raises:
        FileNotFoundError: the folder does not exist.
        ValueError: a pattern count that does not match the channels, or no images.
    """
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"input_dir not found: {root}")
    patterns = _as_list(pattern)
    out = Found(source=f"{root} ({', '.join(patterns) if patterns else 'all images'})")
    if patterns:
        if len(patterns) != len(channels):
            raise ValueError(
                f"{len(patterns)} pattern(s) for a model with {len(channels)} channel(s) "
                f"{channels}: give one pattern per channel, in that order (e.g. "
                + ", ".join(f'"*_{i:04d}.nii.gz"' for i in range(len(channels)))
                + ")."
            )
        per_channel = [_glob(root, p, exclude) for p in patterns]
        if not any(per_channel):
            raise ValueError(f"No image file in {root} matches {patterns}.")
        keys = sorted({k for m in per_channel for k in m})
        names = {k: clean_id(_case_name(patterns[0], m[k], k)) for m in per_channel[:1] for k in m}
        if len(set(names.values())) != len(names):
            names = {k: clean_id(k) for k in names}
        for key in keys:
            missing = [
                f"{channels[i]!r} ({patterns[i]})"
                for i, m in enumerate(per_channel)
                if key not in m
            ]
            if missing:
                out.problems.append(
                    {"case": key, "reason": f"no file for channel {', '.join(missing)}"}
                )
                continue
            out.cases.append(Case(names[key], [str(m[key]) for m in per_channel]))
        return out
    images = [
        p
        for p in sorted(root.iterdir())
        if _is_image(p)
        and not is_derived_segmentation(p)
        and not (exclude is not None and p.is_relative_to(exclude))
    ]
    if not images:
        raise ValueError(
            f"No image files ({', '.join(IMAGE_ENDINGS)}) directly in {root}. For one folder "
            "per case pass a pattern such as '*/image.nii.gz'."
        )
    split = [_NNUNET_CHANNEL.match(image_stem(p)) for p in images]
    if all(split):
        # nnU-Net's own layout: <case>_0000.nii.gz, <case>_0001.nii.gz, ...
        grouped: dict[str, dict[int, Path]] = {}
        for p, m in zip(images, split, strict=True):
            assert m is not None
            grouped.setdefault(m["case"], {})[int(m["ch"])] = p
        for key, chans in grouped.items():
            want = set(range(len(channels)))
            if set(chans) != want:
                have = ", ".join(f"_{c:04d}" for c in sorted(chans))
                out.problems.append(
                    {
                        "case": key,
                        "reason": f"has channel file(s) {have}, the model needs "
                        + ", ".join(f"_{c:04d}" for c in sorted(want))
                        + f" ({channels})",
                    }
                )
                continue
            out.cases.append(Case(clean_id(key), [str(chans[c]) for c in sorted(want)]))
        return out
    if len(channels) != 1:
        raise ValueError(
            f"The model has {len(channels)} channels {channels}; name each channel's files "
            "with one pattern per channel, in that order, e.g. pattern=["
            + ", ".join(f'"*_{c}.nii.gz"' for c in channels)
            + "]."
        )
    for p in images:
        out.cases.append(Case(clean_id(image_stem(p)), [str(p)]))
    return out


# ── table ────────────────────────────────────────────────────────────────────────


def _parse_filter(spec: str | dict[str, str] | None) -> list[tuple[str, bool, str]]:
    """``"split=test,site!=B"`` or ``{"split": "test"}`` -> [(column, equal, value)]."""
    if spec is None:
        return []
    if isinstance(spec, dict):
        return [(str(k).strip(), True, str(v).strip()) for k, v in spec.items()]
    out: list[tuple[str, bool, str]] = []
    for part in spec.split(","):
        if not part.strip():
            continue
        m = re.fullmatch(r"\s*([^=!]+?)\s*(!?=)\s*(.*?)\s*", part)
        if m is None:
            raise ValueError(f"filter {part!r}: write it as column=value (or column!=value)")
        out.append((m[1], m[2] == "=", m[3]))
    return out


def _read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() in {".tsv", ".tab"}:
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    header = [h.strip() for h in (reader.fieldnames or [])]
    rows = [
        {str(k).strip(): (v or "").strip() for k, v in row.items() if k is not None}
        for row in reader
    ]
    return header, rows


class _Row(dict[str, str]):
    def __missing__(self, key: str) -> str:
        raise KeyError(key)


def from_table(
    table: Path,
    channels: list[str],
    path_column: str | list[str] | None = None,
    case_column: str | None = None,
    path_template: str | list[str] | None = None,
    row_filter: str | dict[str, str] | None = None,
) -> Found:
    """Cases from a CSV/TSV table (see the module docstring).

    Relative paths and templates are taken relative to the table's folder.

    Raises:
        FileNotFoundError: the table does not exist.
        ValueError: unknown columns, wrong number of path columns/templates, or no
            row left after the filter.
    """
    path = Path(table).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"cases_table not found: {path}")
    header, rows = _read_table(path)
    columns = _as_list(path_column)
    templates = _as_list(path_template)
    if bool(columns) == bool(templates):
        raise ValueError(
            "With cases_table give either path_column (the column(s) holding the image "
            "paths) or path_template with case_column (e.g. '/data/{case}/image.nii.gz')."
        )
    given = columns or templates
    if len(given) != len(channels):
        what = "path_column" if columns else "path_template"
        raise ValueError(
            f"{len(given)} {what} entr(y/ies) for a model with {len(channels)} channel(s) "
            f"{channels}: give one per channel, in that order."
        )
    filters = _parse_filter(row_filter)
    wanted = [*columns, *([case_column] if case_column else []), *(f[0] for f in filters)]
    unknown = [c for c in wanted if c not in header]
    if unknown:
        raise ValueError(f"{path.name} has no column {unknown}; its columns are {header}.")
    if templates and not case_column and any("{case}" in t for t in templates):
        raise ValueError("path_template uses {case}: name the column with case ids (case_column).")
    kept = [r for r in rows if all((r.get(c, "") == v) is eq for c, eq, v in filters)]
    if not kept:
        hints = "; ".join(
            f"{c} has values {sorted({r.get(c, '') for r in rows})[:10]}" for c, _, _ in filters
        )
        raise ValueError(
            f"No row of {path.name} ({len(rows)} rows) passes the filter {row_filter!r}. {hints}"
        )
    out = Found(
        source=f"{path} ({len(kept)} of {len(rows)} rows"
        + (f", filter {row_filter!r}" if filters else "")
        + ")"
    )
    base = path.parent
    files_per_row: list[tuple[str | None, list[str], str | None]] = []
    for row in kept:
        case = row.get(case_column, "") if case_column else None
        files: list[str] = []
        problem: str | None = None
        for i in range(len(channels)):
            if columns:
                value = row.get(columns[i], "")
                if not value:
                    problem = f"no path in column {columns[i]!r}"
                    break
            else:
                try:
                    value = templates[i].format_map(_Row({**row, "case": case or ""}))
                except KeyError as exc:
                    raise ValueError(
                        f"path_template {templates[i]!r} uses {{{exc.args[0]}}}, which is not a "
                        f"column of {path.name} (columns: {header}; {{case}} is case_column)."
                    ) from None
            p = Path(value).expanduser()
            files.append(str(p if p.is_absolute() else (base / p).resolve()))
        if problem is None and case == "":
            problem = f"no case id in column {case_column!r}"
        files_per_row.append((case, files, problem))
    ids = _row_ids(files_per_row)
    seen: set[str] = set()
    for cid, (_, files, problem) in zip(ids, files_per_row, strict=True):
        if problem:
            out.problems.append({"case": cid, "reason": problem})
            continue
        if cid in seen:
            raise ValueError(
                f"Case {cid!r} appears twice in {path.name}"
                + (f" (column {case_column!r})" if case_column else "")
                + "; each case must have one row (filter the table, e.g. by split)."
            )
        seen.add(cid)
        out.cases.append(Case(cid, files))
    return out


def _row_ids(rows: list[tuple[str | None, list[str], str | None]]) -> list[str]:
    """Case ids: the case column, else the first channel's file name, else its folder."""
    if rows and rows[0][0] is not None:
        return [clean_id(r[0] or f"row{i + 1}") for i, r in enumerate(rows)]
    return derive_ids([r[1][0] if r[1] else f"row{i + 1}" for i, r in enumerate(rows)])


def derive_ids(first_files: list[str]) -> list[str]:
    """Case ids from the first channel's paths: file stems, else their folder names."""
    stems: list[str] = []
    for f in first_files:
        stem = image_stem(Path(f))
        m = _NNUNET_CHANNEL.match(stem)
        stems.append(clean_id(m["case"] if m else stem))
    if len(set(stems)) == len(stems):
        return stems
    folders = [clean_id(Path(f).parent.name) for f in first_files]
    if len(set(folders)) == len(folders):
        return folders
    return [f"{folder}_{stem}" for folder, stem in zip(folders, stems, strict=True)]
