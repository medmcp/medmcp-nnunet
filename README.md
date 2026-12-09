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
| `predict` | Segment up to 20 cases within the call (fold ensemble); more are refused with a pointer to `start_prediction` | `images: list[list[path]]` (channels per case, in the model's order), or `input_dir` + `pattern?` (glob per channel), or `cases_table` + `path_column` / `case_column` + `path_template` + `filter?`; `skip_existing` (default true); `model_dir?` or `dataset` + `configuration` / `trainer` / `plans`, `folds?`, `checkpoint`, `output_dir?`, `device`, `use_mirroring`, `tile_step_size`, `save_probabilities` | `<stem>_desc-nnunet<id>_dseg<ending>` per case beside its first channel file (or in `output_dir`), with `_dseg.tsv` label table and `.json` sidecar (`outputs`, `label_tables`, `sidecars`; `_probseg.npz` with `save_probabilities`), `batch` (found, skipped, to_predict, written, failed with reasons), label legend, channel order from dataset.json (`channel_order`, `_0000: name`) and which file went to which channel (`channel_assignment`), device, timing (`load_sec`, `predict_sec`, `model_reused`), per case where logits and export ran (`accumulation`, `export_device`) |
| `start_prediction` | The same as `predict` for any number of cases, **as a background job**; returns at once | As `predict`, plus `allow_concurrent` | `job_id`, `batch` counts, output folder, `note` |
| `job_status` | Progress of any background job (prediction, preprocessing, training), or all jobs | `job_id?` | Prediction: done / to_predict, written, skipped, failed with reasons, ETA, output folder; preprocessing: progress and, when done, the plans; training: as `training_status` |
| `stop_job` | Stop any background job | `job_id` | Status |
| `install_model` | Load an existing nnU-Net v2 model from elsewhere: export zip, zipped/tarred or plain results folder, single model folder, or a download folder with one model zip next to plans/notes/trainer `.py` (reported as code, never run). Inspects first; installs only with `i_trust_this_source=true` after the user confirmed the source | `model_path`, `i_trust_this_source`, `overwrite`, `dataset_name?` | Installed models (as `list_models`): input channels in order, spacing, labels, licence, notes |
| `export_model` | Export finished folds as nnU-Net's standard model zip | `model_dir?` or `dataset` + ids, `folds?`, `output_path?`, `include_best_checkpoint` | Zip path (default `results/medmcp/nnunet/<Dataset>__<trainer>__<plans>__<cfg>.zip`), its `.json` sidecar, size |
| `create_dataset` | Validate image/label files and assemble `DatasetXXX_Name` (imagesTr / labelsTr / dataset.json) | `dataset_id`, `dataset_name`, `images: list[list[path]]`, `labels`, `channel_names`, `label_names`, `case_ids?`, `copy_mode`, `overwrite` | Dataset folder, case count, median shape/spacing, voxels per label, errors / warnings |
| `plan_and_preprocess` | nnU-Net fingerprinting, planning and preprocessing (`nnUNetv2_plan_and_preprocess`) **as a background job** | `dataset`, `configurations` (default `3d_fullres` for 3D, `2d` for 2D images), `planner` (default or ResEnc M/L/XL), `verify_dataset_integrity`, `num_processes?` (default: CPUs, capped by memory), `gpu_memory_target_gb?`, `clean` | `job_id`, configurations, processes; `job_status` gives the plans (patch/batch size, spacing, network) when done |
| `start_training` | Start training one fold **in the background**; returns at once | `dataset`, `configuration`, `fold`, `trainer`, `plans`, `device`, `checkpoint_every` (5), `num_workers?`, `num_epochs?`, `smauglab_config?`, `pretrained_weights?`, `overwrite`, `allow_concurrent` | `job_id`, status, output folder, log |
| `training_status` | Progress of one job, or all jobs | `job_id?` | Status, epoch / num_epochs, losses, pseudo-Dice per class, best EMA pseudo-Dice, mean epoch time, ETA, checkpoints, final validation Dice, `progress.png`, augmentation workers and `batch_transport` |
| `stop_training` | Stop a job (checkpoints kept) | `job_id` | Status, checkpoints |
| `resume_training` | Continue an interrupted or stopped job from its latest checkpoint | `job_id`, `device?`, `num_workers?`, `checkpoint_every?`, `num_epochs?` | As `start_training` |
| `export_training_package` | Pack a planned dataset (raw data, plans, CV split, README, `train.sh`, SLURM script) to train on another computer | `dataset`, `configuration?`, `folds?`, `trainer?`, `include_preprocessed`, `output_path?` | `.tar` path (default `results/medmcp/nnunet/<Dataset>__training.tar`), its `.json` sidecar, size, commands |

### Background training, and its limit

Training takes hours to days, while a tool call has a timeout (2 h for this stack,
15 min by default) and the stack container is ephemeral. So training never runs in
a tool call:

- `start_training` hands the training to the standalone job entrypoint
  (`medmcp-nnunet-job`) and returns its `job_id`. Where that job runs depends on
  the core (next two sections): as a **background job in its own container** with
  a core that runs stack jobs, else as a detached process inside the stack
  container (own session, stdin closed, output to the job log — never to the MCP
  stdout).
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

### With a core that runs stack jobs

The image's `org.medmcp.stack` label declares a job runner:

```json
"job": {"command": ["medmcp-nnunet-job", "call"],
        "tools": ["start_training", "resume_training", "start_prediction",
                  "plan_and_preprocess"],
        "shm_size": "16g", "watch_sec": 15}
```

A core that supports it sets `MEDMCP_JOBS=1` in the stack container. Then
`start_training` / `resume_training` validate the call as always (dataset
preprocessed, no checkpoints overwritten, no other training running) but start
nothing themselves: their result carries `medmcp_job`, and the core starts

```
medmcp-nnunet-job call start_training '{"dataset": 4, "fold": 0, ...}'
```

in a container of its own — the same image, isolation and workspace mount, no
network, with exactly the arguments the user approved in the dialog. `call` runs
the same validation again and then trains. That container is not part of the core's
backend pool, so **the training keeps running when the chat is idle or closed, when
other GPU tools are used, and when the core restarts or is updated.** It ends when
the training is done, on `stop_training` (the stop file; the job stops within one
heartbeat, 10 s), on Stop in the core's Tool stacks window or `/api/jobs`, or when
the server is shut down (then `resume_training` continues from the last
checkpoint). The core runs one job at a time by default and refuses a second one.
The result's `note` says this, and `medmcp_job.started` says whether the core
really started it; `training_status` reports `runs_in: "background job"`.

Checked on a DGX Spark with the core branch `feat/stack-jobs`: a 40-epoch training
of 40 hippocampus cases, started from a chat, kept running for more than ten
minutes without any tool call, through a restart of the core and a call to another
GPU stack, and was followed and stopped from other chats.

`start_prediction` and `plan_and_preprocess` use the same machinery: their job
records (`kind: "predict"` / `"preprocess"`) live next to the trainings', and
`job_status` / `stop_job` follow and stop them. A prediction job loads the model
once and works through the cases, recording each written, skipped and failed case
(with its reason) in `state.json`; its job id is derived from the call's arguments,
so calling `start_prediction` again after a stop continues where it left off
(finished cases are skipped). `plan_and_preprocess` sizes its worker processes from
the CPUs and the available memory (estimated per worker from the largest training
image after resampling), not nnU-Net's fixed 4 for `3d_fullres`.

### Without one: the two-minute limit

With a core that does not run jobs (0.7.4 and before), or when jobs are switched
off (`MEDMCP_STACK_JOBS=0`), the job runs inside the stack container, and the core runs stack
containers through its backend pool, which is always on when the agent is isolated
(both compose files set that). The pool removes a stack container when no tool call
is in flight and it has been idle for its TTL (120 s by default), at once when
another GPU stack needs the single warm GPU slot, and when the core restarts or is
updated. A background job is not a tool call. Measured with the core's `BackendPool`
and its defaults: the container, and the training in it, were gone 126 s after the
last tool call. **A training started with `start_training` therefore only runs while
the stack keeps being called** (e.g. `training_status` about once a minute) — enough
for a test run of a few epochs, not for a real training. It can always be resumed.

### Long trainings

With a core that runs stack jobs there is nothing to do: `start_training` from the
chat is a long training. Without one, a training of hours or days is started on
the server as its own container, with the core's hardening flags and the workspace
mounted at its own path:

```bash
WS=/path/to/workspace     # MEDMCP_WORKSPACE of the instance
docker run -d --name nnunet-train-d4-f0 \
  --network none --cap-drop ALL --cap-add DAC_OVERRIDE \
  --security-opt no-new-privileges --pids-limit 5120 --shm-size 8g \
  --device nvidia.com/gpu=all -v "$WS:$WS" ghcr.io/medmcp/nnunet:main \
  medmcp-nnunet-job train --dataset 4 --configuration 3d_fullres --fold 0 [--num-epochs N] [--continue]
```

Dataset creation and `plan_and_preprocess` are done from the chat first. The job
writes the same state files as one started by `start_training`, so
`training_status`, `stop_training`, `list_models`, `predict` and `export_model` work
on it from any chat (checked: status, the one-training-at-a-time guard, and a stop
from another container within 10 s). The output goes to the job log
(`<nnunet_dir>/jobs/<job_id>/job.log`), not to `docker logs`. After a
reboot or `docker stop`, run the command again with `--continue` (or
`resume_training` for a short remainder). Remove the finished container with
`docker rm`.

### Training on another computer

`export_training_package` writes one `.tar` with the raw training cases, the plans
and `splits_final.json` made here, a README, `train.sh` and `train_slurm.sh` (a SLURM
array job, one fold per GPU). The other computer preprocesses with the shipped plans
(`nnUNetv2_preprocess`, not re-planning) and trains on the same split, so its folds
compare with folds trained here. The README ends with
`nnUNetv2_export_model_to_zip`; that zip goes back into the workspace and
`install_model` loads it (with the usual trust question). Checked on the MSD
hippocampus dataset (260 cases): pack, preprocess and train 1 epoch in a separate
container, export, install, predict. The package holds the training images and
labels, so it may only go to a computer approved for that data.

### Where nnU-Net's data lives

nnU-Net's `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` must survive the
container, so they live in the workspace. They are workspace state (training data,
trained weights, job records), so by MedMCP's file convention they are under
`<workspace>/.medmcp-workspace/nnunet/{raw,preprocessed,results}` (plus `jobs/`). The
workspace is found from the container's bind mount (the core passes no environment
into a stack container). Override per call with `nnunet_dir`, or set
`MEDMCP_NNUNET_DIR`; on a host-native install an existing `nnUNet_raw` /
`nnUNet_preprocessed` / `nnUNet_results` environment is used as is.

A `<workspace>/nnunet` from an earlier version is moved there on first use, in one
rename, and the job records' paths are updated; its `predictions/` folder goes to
`results/medmcp/nnunet/predictions/`. The move waits while a job in it runs (the old
folder is used meanwhile, and list_models' `nnunet_dir.note` says why), and does not happen when
`<workspace>/nnunet` is a mount point or on another filesystem (moving would copy it).
A call with `nnunet_dir=<workspace>/nnunet` means the default.

### Where results go

MedMCP's file convention: a segmentation goes beside its input image as
`<stem>_desc-nnunet<id>_dseg.nii.gz` (`id` = the dataset id; the configuration, plans
or trainer follow when they are not nnU-Net's defaults: `nnunet004lowres`,
`nnunet219resencunetm`), with `<...>_dseg.tsv` (`index`, `name`) naming its labels and
a `.json` sidecar (sources, model, folds, checkpoint, settings). Probabilities are
`<...>_probseg.npz` (+ nnU-Net's `.pkl`). Model zips and training packages go to
`<workspace>/results/medmcp/nnunet/`, each with a sidecar. An `output_dir` or
`output_path` the user names is used as given.

### Models from elsewhere

There is no model download: the stack runs with `--network none`. A trained model
from elsewhere (Zenodo, a colleague, another machine) is put into the workspace as a
file and loaded with `install_model`:

| What the user has | Loads? |
|---|---|
| nnU-Net v2 export zip (`nnUNetv2_export_model_to_zip`, `export_model`) | yes |
| `DatasetXXX_Name/<trainer>__<plans>__<cfg>/…` as zip, `.tar(.gz)` or folder, also wrapped in further folders (`nnUNet_results/…`) | yes |
| a single `<trainer>__<plans>__<cfg>/` model folder | yes; dataset name from `plans.json`, the archive name, or `dataset_name` |
| one fold only / only `checkpoint_best.pth` | yes; `predict` then needs `checkpoint="checkpoint_best.pth"` and says so |
| ResEnc or other plans | yes, the architecture is read from `plans.json` |
| trainer class that nnU-Net does not ship | yes when it changes only the training: the network is built with the base trainer and the weights are loaded strictly, so a trainer that changes the network fails with a clear message instead of predicting wrongly. The trainer's own Python file is never executed |
| nnU-Net v1 (`TaskXXX_…`, `*.model`, `plans.pkl`) | no; the error says so and why |
| a lone `.pth`, a truncated download, an archive with links or `..` paths | no; each with its own message |

`install_model` returns what the user has to know before predicting: the input
channels in order with their normalisation, the spacing the model works at, the
label legend, the licence and description if `dataset.json` states them, and notes
(custom trainer, no final checkpoint). `predict` checks the number of files per
case, repeats which file was used as which channel, and warns when file names
contradict the order; it cannot recognise a wrong sequence from the image itself.

#### A model file can run code: inspect first, install on the user's yes

nnU-Net checkpoints are Python pickles and nnU-Net loads them with
`torch.load(..., weights_only=False)`: **loading a model runs whatever code its
checkpoint contains**, inside the stack container (no network, no capabilities, but
the workspace is mounted read-write). `weights_only=True` is not a way out: nnU-Net
checkpoints hold more than tensors (the trainer's init arguments, plans, numpy
objects), so nnU-Net cannot load its own checkpoints that way, and this stack does
not pretend to make a foreign checkpoint safe. What it does instead is make sure the
user decides, knowing the risk:

1. `install_model(model_path)` **only inspects**. For an archive it unpacks the JSON
   files and nothing else — no checkpoint byte leaves the archive, nothing is
   unpickled — and returns what the file holds (`inspected`: dataset, channels,
   labels, folds, licence), where it came from as far as known (`source_info`: the
   path, a `SOURCE.json` next to or inside it with URL/DOI/licence if there is
   one, and the path of a `SOURCE.md` note next to it) and the warning: *"This model file can contain program code that runs on
   this computer when the model is loaded. Only use models from a source you trust
   (the authors' official Zenodo record, your own lab)."* Nothing is installed.
2. After the user said yes, `install_model(model_path, i_trust_this_source=true)`
   installs the model and writes `medmcp_model_source.json` into its folder
   (`trusted_by_user: true`, when, from which file, and the `SOURCE.json` fields).
   A file of that name inside the archive is overwritten, never believed.
3. `predict` refuses, before anything is loaded, a model that was neither trained in
   this workspace (a training job's record under `<nnunet_dir>/jobs`) nor installed
   with that confirmation — also one copied into `results/` by hand or installed by
   an earlier version. Confirming it is the same call with the model folder as
   `model_path`. `list_models` shows each model's `source`.

The assistant is instructed to show the warning and ask, and never to pass
`i_trust_this_source=true` on its own. That instruction is addressed to a language
model; the control that does not depend on it is the approval dialog, which shows
the call and its arguments before it runs. Limits: the confirmation is a record in
the model folder, so someone who copies a folder with a forged record into
`results/` by hand bypasses the question; and none of this inspects what a
checkpoint would do.

### Shared memory (`/dev/shm`)

torch sends tensors between processes through `/dev/shm`: nnU-Net's augmentation
workers queue whole batches, and the end-of-training validation hands each case's
logits to an export pool. Docker's default is 64 MB and the core sets no
`--shm-size`. MSD Hippocampus 3d_fullres (batch 9, patch 40×56×40, 12 workers)
peaked at 52 MiB; typical 3D batches need several hundred MB, and one case's logits
can need more than 64 MB on their own (torch then dies with SIGBUS, not an error).

The job estimates the queues' need from the plans. When it fits, nothing changes;
otherwise the batches go through pipes instead (pickled by value,
`tools/_nn/transport.py`) with nnU-Net's default worker count, reported as
`batch_transport: "pipe"` and `workers_note`. The validation export always uses
the pipes. The default worker count (nnU-Net's 12) is capped by the container's CPU
quota, which nnU-Net does not see. `num_workers` overrides it (0 = single-threaded).
Inference uses no worker processes and needs no shared memory.

Measured in this image under the core's flags with the default 64 MB `/dev/shm`
(3d_fullres, batch 2, patch 64×224×160, one L40S, second epoch): 126.8 s per epoch
single-threaded (what 64 MB forced before), 43.3 s with the pipes and 12 workers,
42.9 s with `--shm-size 16g`, and 42.7 s with no data loading at all (the GPU
limit). Before, the end-of-training validation also died with SIGBUS under 64 MB as
soon as one case's logits exceeded it.

### Inference speed

- **The model stays loaded.** `predict` runs in a persistent worker process that
  keeps the last model (and its CUDA context and cuDNN plans) for
  `MEDMCP_WORKER_IDLE_SEC` (default 600 s) after a call. Starting or resuming a
  training stops it, and while a training runs it exits after each call, so it never
  holds GPU memory a training needs.
- **Large images stay on the GPU.** nnU-Net 2.8.1 accumulates the sliding window
  into full-volume GPU arrays and, if they do not fit, redoes the whole image with
  per-tile CPU arrays, again for every large image. The stack's predictor
  (`tools/_nn/predictor.py`, after TPTBox's) measures the network's memory once,
  plans the image against the free VRAM, and splits it into chunks that are
  accumulated on the GPU (`accumulation: "chunked:<n>"`). An out-of-memory error
  shrinks the budget for the rest of the worker's life; upstream's CPU path is the
  last resort.
- **Export on the GPU.** For models with nnU-Net's default linear resampling of the
  logits, resampling to the original grid and the argmax run on the GPU, one
  class at a time (`export_device: "cuda"`). Same coordinate mapping as nnU-Net,
  in fp32 instead of float64. `MEDMCP_NNUNET_EXPORT=cpu` restores nnU-Net's own
  export (`gpu` fails instead of falling back).

Measured per case (mean of 8, one fold, one L40S on a shared host;
`scripts/bench/`, 2026-11-12), against nnU-Net 2.8.1's predictor and export:

| Model, input | VRAM cap | nnU-Net 2.8.1 | this stack |
|---|---|---|---|
| ResEnc-L, 26 labels, CT at the model's 0.8 mm (~15 Mvox) | none | 5.4 s | 1.8 s |
| same, CT at 0.5×0.5×1 mm (export resamples 26 channels) | none | 54.1 s | 11.6 s (10.3 s of it preprocessing, unchanged) |
| same, 0.8 mm | 2.5 GB | 10.0 s (3 of 8 on CPU arrays) | 3.1 s (3 of 8 in 2 chunks) |
| same, 0.8 mm | 2 GB | out of memory after 3 cases (12.1 s each) | 4.7 s (4-32 chunks) |
| small 3D U-Net, 4 labels, mirroring, CT at 0.6×0.6×3 mm | none | 7.0 s | 1.8 s |

With deterministic cuDNN kernels the labels are identical to nnU-Net's when nothing
is resampled or chunked; GPU export changes at most 3e-8 of the voxels, chunking
4e-6. nnU-Net differs from itself by 1e-6 between two runs with cuDNN autotuning
(its default).

The worker saves the start-up on every further call: one case of a small 3D model
took 9.7-10.9 s in a fresh process (2.1 s of it loading the model, about 5 s
starting Python, torch and CUDA); with the model already loaded the worker took
4.2 s for three cases, and 0.4 s for one case of a model without mirroring.

### Domain-generalization augmentation (SmaugLab)

`start_training(..., smauglab_config="paper")` trains with
[SmaugLab](https://github.com/neuropoly/SmaugLab)'s augmentations, the setup of "One
Sequence to Segment Them All" (Molinier, Möller et al., MICCAI 2026), for models
that hold up across MRI contrasts and CT. `"default"` is SmaugLab's packaged
default; any config shipped with SmaugLab or a path to one's own JSON works too.
It trains with SmaugLab's trainer `nnUNetTrainerDAExtGPU` (GPU augmentations, 3D
configurations only), which disables test-time mirroring; combine with
`num_epochs`, since the trainer has no shorter variants. The job keeps a copy of
the config, so a resume trains with the same one.

SmaugLab is GPL-3.0. It is the optional extra `medmcp-nnunet[smauglab]`;
the published image installs it. The stack code reaches it only through nnU-Net's
trainer lookup (`nnUNet_extTrainer` → `src/medmcp_nnunet/_ext_trainers/`, a GPL
re-export shim). Without it, `smauglab_config` says how to get it, and models
trained with it still predict (the trainer only changes augmentation, so nnU-Net's
base trainer builds the identical network).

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
| SmaugLab 2.0 (`smauglab`) | `start_training(smauglab_config=...)` | [upstream](https://github.com/neuropoly/SmaugLab), optional extra `[smauglab]` (in the image) | [GPL-3.0](https://github.com/neuropoly/SmaugLab/blob/main/LICENSE) |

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
- **SmaugLab** (when trained with `smauglab_config`) — Molinier N, Möller H,
  Dagonneau T, Curto-Vilalta A, Graf R, Atad M, Rueckert D, Kirschke JS, Cohen-Adad J.
  One Sequence to Segment Them All: Efficient Data Augmentation for CT and MRI
  Cross-Domain 3D Spine Segmentation. *MICCAI 2026*, LNCS 16881.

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
