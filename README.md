# medmcp-nnunet

[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) for the [medmcp](https://github.com/medmcp) ecosystem: an **MCP (Model Context Protocol) server** over stdio that lets an LLM agent segment images with existing nnU-Net models and train new ones on the user's own labelled data.

<p align="center">
  <a href="https://medmcp.ai"><b>medmcp.ai</b></a> ·
  <a href="https://github.com/medmcp/medmcp">Main repository</a>
</p>

> [!NOTE]
> **This repository is for developers** who build, extend, or run the nnU-Net stack from source. **If you just want to use MedMCP, you don't need this repo** — install the MedMCP app and add this stack through the workspace UI. See [medmcp.ai](https://medmcp.ai) or the [main repository](https://github.com/medmcp/medmcp) to get started.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are
> **not licensed for clinical use**.

---

## Tool inventory

Every tool takes an optional `nnunet_dir`; see [Where nnU-Net's data lives](#where-nnu-nets-data-lives).

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `list_models` | Trained models and datasets in the workspace | `dataset?` | Per model: dataset, trainer, plans, configuration, input channels, labels, folds with checkpoints and validation Dice; per dataset: preprocessed configurations |
| `predict` | Segment cases with a trained model (fold ensemble) | `images: list[list[path]]` (channels per case, in the model's order), `model_dir?` or `dataset` + `configuration` / `trainer` / `plans`, `folds?`, `checkpoint`, `output_dir?`, `device`, `use_mirroring`, `tile_step_size`, `save_probabilities` | `<stem>_<Dataset>_seg<ending>` per case, label legend, device, timing |
| `install_model` | Install an exported model zip into the workspace's results folder | `zip_path`, `overwrite` | Installed models (as `list_models`) |
| `export_model` | Export finished folds as nnU-Net's standard model zip | `model_dir?` or `dataset` + ids, `folds?`, `output_path?`, `include_best_checkpoint` | Zip path and size |
| `create_dataset` | Validate image/label files and assemble `DatasetXXX_Name` (imagesTr / labelsTr / dataset.json) | `dataset_id`, `dataset_name`, `images: list[list[path]]`, `labels`, `channel_names`, `label_names`, `case_ids?`, `copy_mode`, `overwrite` | Dataset folder, case count, median shape/spacing, voxels per label, errors / warnings |
| `plan_and_preprocess` | nnU-Net fingerprinting, planning and preprocessing (`nnUNetv2_plan_and_preprocess`) | `dataset`, `configurations` (default `2d`, `3d_fullres`), `planner` (default or ResEnc M/L/XL), `verify_dataset_integrity`, `num_processes?`, `gpu_memory_target_gb?`, `clean` | Plans identifier, per configuration patch/batch size, spacing, network; elapsed time; log |
| `start_training` | Start training one fold **in the background**; returns at once | `dataset`, `configuration`, `fold`, `trainer`, `plans`, `device`, `checkpoint_every` (5), `num_workers?`, `pretrained_weights?`, `overwrite`, `allow_concurrent` | `job_id`, status, output folder, log |
| `training_status` | Progress of one job, or all jobs | `job_id?` | Status, epoch / num_epochs, losses, pseudo-Dice per class, best EMA pseudo-Dice, mean epoch time, ETA, checkpoints, final validation Dice, `progress.png` |
| `stop_training` | Stop a job (checkpoints kept) | `job_id` | Status, checkpoints |
| `resume_training` | Continue an interrupted or stopped job from its latest checkpoint | `job_id`, `device?`, `num_workers?`, `checkpoint_every?` | As `start_training` |

### Background training, and its limit

Training takes hours to days, while a tool call has a timeout (2 h for this stack,
15 min by default) and the stack container is ephemeral. So training never runs in
a tool call:

- `start_training` launches the standalone job entrypoint
  (`medmcp-nnunet-job train ...`) as a detached process (own session, stdin closed,
  output to the job log — never to the MCP stdout) and returns its `job_id`.
- The job writes everything to the workspace: `<nnunet_dir>/jobs/<job_id>/state.json`
  (status, pid, host, timestamps, exit code, error, a heartbeat every 10 s, and the
  request), `job.log`, and nnU-Net's own results and checkpoints.
- `training_status` / `list_models` read only those files, so they work from any
  container. A job whose process is gone (same container: pid check; another
  container: heartbeat older than 45 s) is reported **interrupted**.
- `resume_training` restarts the job with nnU-Net's continue-training, which loads
  `checkpoint_final` → `checkpoint_latest` → `checkpoint_best`. nnU-Net writes
  `checkpoint_latest` only every 50 epochs; the job sets it to every
  `checkpoint_every` (default 5) epochs, so an interruption costs at most a few epochs.
- `stop_training` drops a stop request into the job folder (the job polls it, so this
  works across containers) and signals the job's process group if it runs here.

**Limit:** the job runs inside the stack container, and the core runs one container
per chat session (`docker run --rm -i`). **Training stops when the chat session ends,
the agent restarts, or MedMCP is updated** — and it can be resumed. Lifting this needs
the core to run the job in its own container (`docker run -d` of this same image with
the same hardening, GPU and workspace mount, running `medmcp-nnunet-job`); the job
entrypoint and the file-based state are built for that. The backend pool
(`MEDMCP_STACK_POOL`) would not help: it evicts a backend after its idle TTL (120 s
by default) whenever no tool call is in flight, and a background job is not one.

### Where nnU-Net's data lives

nnU-Net's `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` must survive the
container, so they live in the workspace, by default under
`<workspace>/nnunet/{raw,preprocessed,results}` (plus `jobs/` and `exports/`). The
workspace is found from the container's bind mount (the core passes no environment
into a stack container). Override per call with `nnunet_dir`, or set
`MEDMCP_NNUNET_DIR`; on a host-native install an existing `nnUNet_raw` /
`nnUNet_preprocessed` / `nnUNet_results` environment is used as is.

There is no model download: the stack runs with `--network none`. Existing models
are nnU-Net results folders in the workspace or zips exported with
`nnUNetv2_export_model_to_zip` / `export_model`, installed with `install_model`.

### Shared memory (`/dev/shm`)

nnU-Net's augmentation workers hand batches to the trainer as torch tensors through
multiprocessing queues, which torch backs with `/dev/shm`. Docker's default is 64 MB
and the core sets no `--shm-size`. Measured on MSD Hippocampus 3d_fullres (batch 9,
patch 40×56×40, 12 workers) the peak was 52 MiB, so 64 MB fits only the smallest
datasets; typical 3D batches need several hundred MB. The job therefore estimates the
need from the plans and uses fewer workers or, if needed, single-threaded augmentation
(slower, never fails), reporting the choice as `workers_note`; `num_workers` overrides
it. Inference uses nnU-Net's sequential predictor, which needs no shared memory. A
larger `--shm-size` (a stack-label option the core does not have yet) would restore
nnU-Net's default parallelism.

## Skill inventory

Skills are SKILL.md files the agent loads on demand. They are bundled under
`src/medmcp_nnunet/skills/` and discovered via `server_config()`.

| Skill name | Description |
|---|---|
| `nnunet-inference` | Find a model, match input channels to the model's `channel_names`, run `predict`, share models via export/install; domain-match caveats. |
| `nnunet-training` | Expectations first (time per fold, 5 folds vs one, GPU memory, the session limit), then create_dataset → plan_and_preprocess → start_training → training_status, stop/resume. |

---

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| nnU-Net v2 (`nnunetv2` 2.8.1) | every tool | [upstream](https://github.com/MIC-DKFZ/nnUNet), package dependency (in the image) | [Apache-2.0](https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE) |
| PyTorch 2.7.1 (cu128) | training, inference | [upstream](https://github.com/pytorch/pytorch), package dependency | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE) |

No model weights are bundled. Weights a user trains or installs are subject to the
licence and consent terms of the data they were trained on.

### Citation

Results produced with this stack should cite nnU-Net, not this package:

- **nnU-Net** — Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a
  self-configuring method for deep learning-based biomedical image segmentation.
  *Nature Methods* 18(2):203-211 (2021).
  [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
- When using the residual-encoder presets (`nnUNetPlannerResEnc*`), upstream also
  points to: Isensee F, et al. nnU-Net Revisited: A Call for Rigorous Validation in 3D
  Medical Image Segmentation. [arXiv:2404.09556](https://arxiv.org/abs/2404.09556)

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

- Training: a CUDA GPU. The planners' VRAM targets are 8 GB (default and ResEnc M),
  24 GB (ResEnc L) and 40 GB (ResEnc XL). A standard run is 1000 epochs per fold; five folds for the full
  protocol. On a DGX Spark (GB10), shared with other GPU work at the time, MSD
  Hippocampus 3d_fullres (batch 9) ran at ~160-170 s per epoch, i.e. roughly two days
  for 1000 epochs of one fold; 2d ran at seconds per epoch. CPU training is not practical.
- Inference: GPU recommended; CPU works but 3D models are slow.
- RAM: preprocessing uses 4-8 worker processes; lower `num_processes` if RAM runs out.
- Disk: the image is ~9 GB (CUDA/PyTorch). Preprocessed data is typically several
  times the raw dataset size; each fold's checkpoints are tens to hundreds of MB.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server (the image's default command). The same image runs the
standalone training job, which is what a future core-managed job container would do:

```bash
docker run --rm --network none --cap-drop ALL --cap-add DAC_OVERRIDE \
  --security-opt no-new-privileges --pids-limit 5120 --device nvidia.com/gpu=all \
  -v "$WS:$WS" ghcr.io/medmcp/nnunet:main \
  medmcp-nnunet-job train --dataset 4 --configuration 3d_fullres --fold 0 [--continue]
```

The medmcp **core** launches the server on demand via a
`stacks.d/medmcp-nnunet.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). Third-party tools, model weights, and templates bundled by
this stack retain their own licenses and are attributed in [`NOTICE`](NOTICE).
