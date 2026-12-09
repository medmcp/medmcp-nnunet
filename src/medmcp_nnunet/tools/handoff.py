"""Hand a planned dataset to another computer (a cluster, a bigger GPU) for training.

A real nnU-Net training is 5 folds x 1000 epochs: days on one GPU, and this
machine's GPU is shared with the local LLM. ``export_training_package`` writes
everything another computer needs to train exactly the model MedMCP would have
trained -- the raw dataset, MedMCP's plans and cross-validation split, and the
commands -- into one ``.tar``. The trained model comes back as nnU-Net's own
export zip, which ``install_model`` loads.

The plans and ``splits_final.json`` travel with the data on purpose: the other
computer then preprocesses with the same plans instead of re-planning for its own
GPU, and each fold validates on the same cases, so its validation Dice compares
with a fold trained here.
"""

import io
import json
import shlex
import tarfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any, TypedDict

from medmcp_nnunet import _outputs
from medmcp_nnunet.tools import _naming
from medmcp_nnunet.tools._paths import find_dataset_name, resolve_dirs

JsonDict = dict[str, Any]

# The files of nnU-Net's preprocessed folder that define *how* to train; the
# preprocessed arrays themselves are optional (include_preprocessed).
_PLAN_FILES = ("dataset.json", "dataset_fingerprint.json", "splits_final.json")


class TrainingPackageResult(TypedDict):
    """Result of export_training_package."""

    package_path: str
    sidecar_path: str
    size_mb: float
    dataset: str
    num_cases: int
    configuration: str
    plans: str
    trainer: str
    folds: list[str]
    includes_preprocessed: bool
    nnunetv2_version: str
    commands: list[str]
    _render: str


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


def _readme(m: JsonDict) -> str:
    ds, did, cfg = m["dataset"], m["dataset_id"], m["configuration"]
    tr, pl = m["trainer"], m["plans"]
    folds = " ".join(m["folds"])
    pre = (
        "The preprocessed data is included; skip step 3."
        if m["includes_preprocessed"]
        else f"`nnUNetv2_preprocess -d {did} -plans_name {pl} -c {cfg} -np 8`"
        " (uses the shipped plans; do NOT run nnUNetv2_plan_and_preprocess, which would"
        " re-plan for this computer's GPU and change the model)."
    )
    return f"""# {ds}: nnU-Net training package

Made by MedMCP on {m["created"]}. {m["num_cases"]} training cases, channels
{", ".join(m["channel_names"])}, labels {", ".join(m["label_names"])}.

**This package contains the training images and labels.** Only copy it to a
computer that is approved for this data.

## Train

1. Python 3.10-3.12 with a CUDA PyTorch, then the same nnU-Net version:
   `pip install "nnunetv2=={m["nnunetv2_version"]}"`
2. In this folder: `source env.sh` (points nnU-Net's three folders here).
3. Preprocess: {pre}
4. Train each fold (they are independent; run them in parallel on several GPUs):
   `nnUNetv2_train {did} {cfg} FOLD -tr {tr} -p {pl}` for FOLD in {folds}.
   `train.sh` runs them one after another; `train_slurm.sh` is a SLURM array job
   (edit the partition/time lines for your cluster). An interrupted fold continues
   with `--c` added to the same command.

A shorter run: replace `{tr}` with a shipped variant such as
`nnUNetTrainer_250epochs` (also `_100epochs`, `_50epochs`) in both scripts; the
model folder name then changes accordingly.

## Bring the model back

    source env.sh
    nnUNetv2_export_model_to_zip -d {did} -c {cfg} -f {folds} -tr {tr} -p {pl} \\
        -o {ds}_model.zip

Copy `{ds}_model.zip` into the MedMCP workspace and ask MedMCP to install it
("install the model in <path>"). It asks you to confirm where the file comes from,
as for any model made outside MedMCP, then lists it for `predict`. Each fold's
validation Dice is in `nnUNet_results/{ds}/{tr}__{pl}__{cfg}/fold_*/validation/summary.json`.

## If something fails

- `TritonMissing` / `Cannot find a working triton installation`: PyTorch cannot
  compile the network on this machine; `export nnUNet_compile=f` and run again
  (slightly slower, same model).
- Out of GPU memory: the plans target about 8 GB of VRAM; another job on the
  same GPU is the usual cause.
"""


def _scripts(m: JsonDict) -> dict[str, str]:
    did, cfg, tr, pl = m["dataset_id"], m["configuration"], m["trainer"], m["plans"]
    folds = " ".join(shlex.quote(f) for f in m["folds"])
    env = (
        "# Source this file: points nnU-Net at this package's folders.\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"\n'
        'export nnUNet_raw="$HERE/nnUNet_raw"\n'
        'export nnUNet_preprocessed="$HERE/nnUNet_preprocessed"\n'
        'export nnUNet_results="$HERE/nnUNet_results"\n'
    )
    prep = (
        ""
        if m["includes_preprocessed"]
        else f'[ -d "$nnUNet_preprocessed/{m["dataset"]}/{pl}_{cfg}" ] || '
        f"nnUNetv2_preprocess -d {did} -plans_name {pl} -c {cfg} -np 8\n"
    )
    local = (
        "#!/usr/bin/env bash\n# Train every fold on this machine, one after another.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\nsource env.sh\n' + prep + f"for f in {folds}; do\n"
        f'  nnUNetv2_train {did} {cfg} "$f" -tr {tr} -p {pl}\ndone\n'
    )
    n = len(m["folds"])
    slurm = (
        "#!/usr/bin/env bash\n"
        "# SLURM array job: one fold per task. Edit partition/time for your cluster.\n"
        f"#SBATCH --job-name={m['dataset']}\n#SBATCH --array=0-{n - 1}\n"
        "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=12\n#SBATCH --mem=64G\n"
        "#SBATCH --time=48:00:00\n##SBATCH --partition=gpu\n"
        "#SBATCH --output=slurm-%A_%a.out\n"
        "set -euo pipefail\n"
        'cd "$SLURM_SUBMIT_DIR"\nsource env.sh\n'
        f"FOLDS=({folds})\nFOLD=${{FOLDS[$SLURM_ARRAY_TASK_ID]}}\n"
        "# Preprocess once before submitting (see README step 3).\n"
        f'nnUNetv2_train {did} {cfg} "$FOLD" -tr {tr} -p {pl}\n'
    )
    return {"env.sh": env, "train.sh": local, "train_slurm.sh": slurm}


def _add_text(tar: tarfile.TarFile, name: str, text: str, mode: int = 0o644) -> None:
    data = text.encode()
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(data), mode, int(time.time())
    tar.addfile(info, io.BytesIO(data))


def export_training_package(
    dataset: str | int,
    configuration: str = "3d_fullres",
    folds: list[str | int] | None = None,
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    include_preprocessed: bool = False,
    output_path: Path | None = None,
    nnunet_dir: Path | None = None,
) -> TrainingPackageResult:
    """Pack a planned dataset so another computer (a GPU cluster) can train it.

    Use this when the user wants the training to run elsewhere: a real model is 5
    folds x 1000 epochs, days on one GPU. Writes one ``.tar`` with the raw dataset,
    MedMCP's plans and cross-validation split, ``README.md`` with the exact
    commands, ``train.sh`` (one fold after another) and ``train_slurm.sh`` (a SLURM
    array job, one fold per GPU). The other computer preprocesses with the same
    plans and trains each fold on the same split, so the result matches a training
    here. The README ends with the command that exports the trained model as a zip;
    ``install_model`` loads that zip back.

    The package holds the training images and labels: copying it off this computer
    moves that data.

    Args:
        dataset: Dataset id (``"42"``) or full name. ``plan_and_preprocess`` must
            have run for it (the plans and split come from there).
        configuration: Configuration to train (default ``"3d_fullres"``); must be
            in the plans.
        folds: Folds to train (default ``[0, 1, 2, 3, 4]``, nnU-Net's 5-fold
            cross-validation; ``["all"]`` trains on every case without validation).
        trainer: Trainer class (default ``"nnUNetTrainer"``, 1000 epochs; e.g.
            ``"nnUNetTrainer_250epochs"`` for a shorter run).
        plans: Plans identifier (default ``"nnUNetPlans"``).
        include_preprocessed: Also pack the preprocessed arrays (larger; saves the
            preprocessing step there). Default: raw data only.
        output_path: A ``.tar`` the user named, used as is. Default
            ``results/medmcp/nnunet/<Dataset>__training.tar`` (``<nnunet_dir>/exports/``
            when there is no workspace).
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).
            When the user points at a folder with ``raw/``, ``preprocessed/`` and
            ``results/`` (an earlier training), pass that folder here.

    Returns:
        ``TrainingPackageResult`` with the package path, its ``.json`` sidecar,
        size, what it trains and the commands to run.

    Raises:
        FileNotFoundError: the dataset or its plans are missing.
        ValueError: the configuration is not in the plans, or a fold is invalid.
    """
    dirs = resolve_dirs(nnunet_dir)
    name = find_dataset_name(dirs, dataset)
    raw = dirs.raw / name
    pre = dirs.preprocessed / name
    plans_file = pre / f"{plans}.json"
    if not (raw / "dataset.json").is_file():
        raise FileNotFoundError(f"{raw / 'dataset.json'} missing; run create_dataset first.")
    if not plans_file.is_file():
        raise FileNotFoundError(
            f"{plans_file} missing; run plan_and_preprocess for {name} first "
            "(the package carries its plans and split)."
        )
    plan = json.loads(plans_file.read_text())
    if configuration not in plan.get("configurations", {}):
        raise ValueError(
            f"configuration {configuration!r} is not in {plans_file.name} "
            f"(has: {', '.join(sorted(plan.get('configurations', {})))})."
        )
    chosen = [str(f) for f in folds] if folds else ["0", "1", "2", "3", "4"]
    for f in chosen:
        if f != "all" and not f.isdigit():
            raise ValueError(f"fold must be an integer or 'all', got {f!r}")
    if include_preprocessed and not (pre / f"{plans}_{configuration}").is_dir():
        raise FileNotFoundError(
            f"{pre / f'{plans}_{configuration}'} missing; preprocess {configuration} first "
            "or leave include_preprocessed off."
        )
    meta = json.loads((raw / "dataset.json").read_text())
    images = sorted((raw / "imagesTr").glob("*"))
    labels = sorted((raw / "labelsTr").glob("*"))
    manifest: JsonDict = {
        "dataset": name,
        "dataset_id": str(int(name[7:10])),
        "num_cases": len(labels),
        "channel_names": [str(v) for v in meta.get("channel_names", {}).values()],
        "label_names": [str(k) for k in meta.get("labels", {})],
        "configuration": configuration,
        "plans": plans,
        "trainer": trainer,
        "folds": chosen,
        "includes_preprocessed": include_preprocessed,
        "nnunetv2_version": _version("nnunetv2"),
        "medmcp_nnunet_version": _version("medmcp-nnunet"),
        "created": time.strftime("%Y-%m-%d %H:%M %Z"),
    }
    out = _naming.result_file(f"{name}__training", ".tar", output_path, dirs.exports)
    top = f"{name}_training"
    tmp = out.with_name(out.name + ".partial")
    # Uncompressed tar: NIfTI and nnU-Net's arrays are compressed already.
    with tarfile.open(tmp, "w") as tar:
        tar.add(raw / "dataset.json", f"{top}/nnUNet_raw/{name}/dataset.json")
        for p in [*images, *labels]:
            tar.add(p, f"{top}/nnUNet_raw/{name}/{p.parent.name}/{p.name}")
        for fname in (*_PLAN_FILES, plans_file.name):
            if (pre / fname).is_file():
                tar.add(pre / fname, f"{top}/nnUNet_preprocessed/{name}/{fname}")
        if include_preprocessed:
            for sub in (f"{plans}_{configuration}", "gt_segmentations"):
                if (pre / sub).is_dir():
                    tar.add(pre / sub, f"{top}/nnUNet_preprocessed/{name}/{sub}")
        _add_text(tar, f"{top}/nnUNet_results/.keep", "")
        _add_text(tar, f"{top}/manifest.json", json.dumps(manifest, indent=2) + "\n")
        _add_text(tar, f"{top}/README.md", _readme(manifest))
        for fname, text in _scripts(manifest).items():
            _add_text(tar, f"{top}/{fname}", text, 0o755)
    tmp.replace(out)
    sidecar = _outputs.write_sidecar(
        out,
        stack=_naming.STACK,
        tool="export_training_package",
        sources=[raw, plans_file],
        parameters={
            k: manifest[k]
            for k in ("dataset", "num_cases", "configuration", "plans", "trainer", "folds")
        }
        | {"include_preprocessed": include_preprocessed},
    )
    did = manifest["dataset_id"]
    commands = [
        f"tar xf {out.name} && cd {top} && source env.sh",
        f'pip install "nnunetv2=={manifest["nnunetv2_version"]}"',
        *(
            []
            if include_preprocessed
            else [f"nnUNetv2_preprocess -d {did} -plans_name {plans} -c {configuration}"]
        ),
        f"nnUNetv2_train {did} {configuration} FOLD -tr {trainer} -p {plans}"
        f"   (FOLD = {', '.join(chosen)}; or sbatch train_slurm.sh)",
        f"nnUNetv2_export_model_to_zip -d {did} -c {configuration} -f {' '.join(chosen)} "
        f"-tr {trainer} -p {plans} -o {name}_model.zip",
    ]
    if not (pre / "splits_final.json").is_file():
        split_note = (
            "No splits_final.json yet (it is written at the first training here): the "
            "other computer makes nnU-Net's default 5-fold split, which is the same for "
            "the same case list."
        )
    else:
        split_note = "The cross-validation split is the one MedMCP uses."
    return {
        "package_path": str(out),
        "sidecar_path": str(sidecar),
        "size_mb": round(out.stat().st_size / 2**20, 1),
        "dataset": name,
        "num_cases": manifest["num_cases"],
        "configuration": configuration,
        "plans": plans,
        "trainer": trainer,
        "folds": chosen,
        "includes_preprocessed": include_preprocessed,
        "nnunetv2_version": manifest["nnunetv2_version"],
        "commands": commands,
        "_render": (
            "DISPLAY RULES:\nReport package_path and size_mb, what it trains (dataset, "
            "num_cases, configuration, folds, trainer) and the commands as a short "
            "numbered list; the README in the package has the details.\n"
            f"Say: {split_note}\n"
            "Say plainly: the package contains the training images and labels -- only copy "
            "it to a computer approved for this data.\n"
            "Say how the model comes back: the last command writes a zip; copy it into the "
            "workspace and install it with install_model (which asks to confirm its "
            "source).\nNEXT ACTION: stop."
        ),
    }
