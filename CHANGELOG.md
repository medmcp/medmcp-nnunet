# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-09

### Changed

- Outputs follow MedMCP's file convention (`_outputs.py` from medmcp-template). Only
  names and places change; every tool writes what it wrote before.

  | What | Before | Now |
  |---|---|---|
  | `predict` / `start_prediction` segmentation | `<output_dir>/<case>_<Dataset>_seg.nii.gz`; default next to the first image (`images`) or `<nnunet_dir>/predictions/<Dataset>/` (folder, table) | `<stem>_desc-nnunet<id>_dseg.nii.gz` beside each case's first channel file (`FLAIR_desc-nnunet004_dseg.nii.gz`), or in a named `output_dir` |
  | its label legend | only in the tool result | `<...>_dseg.tsv` (`index`, `name`) beside it |
  | its provenance | none | `<...>_dseg.json` sidecar (sources, model, folds, checkpoint, settings) |
  | probabilities (`save_probabilities`) | `<case>_<Dataset>_seg.npz` + `.pkl` | `<stem>_desc-nnunet<id>_probseg.npz` + `.pkl`, with a sidecar |
  | `export_model` zip | `<nnunet_dir>/exports/<Dataset>__<model>.zip` | `results/medmcp/nnunet/<Dataset>__<model>.zip` + `.json` sidecar |
  | `export_training_package` tar | `<nnunet_dir>/exports/<Dataset>__training.tar` | `results/medmcp/nnunet/<Dataset>__training.tar` + `.json` sidecar |
  | nnU-Net's folders and job records | `<workspace>/nnunet/` | `<workspace>/.medmcp-workspace/nnunet/` |

  `<id>` is the dataset id; a configuration other than `3d_fullres`, plans other than
  `nnUNetPlans` and a trainer other than `nnUNetTrainer` follow it
  (`nnunet004lowres`, `nnunet219resencunetm250epochs`), so two models never write the
  same file. In a named `output_dir`, cases whose files share a name
  (`*/image.nii.gz`) are named by case id. `predict` returns `sidecars`,
  `label_tables` and `probabilities`; `start_prediction` returns `output_files`, and
  `job_status` the written `outputs`; `export_model` and `export_training_package`
  return `sidecar_path`.
- An existing `<workspace>/nnunet` is moved to `<workspace>/.medmcp-workspace/nnunet`
  on first use (one rename), with the job records' paths updated, and its
  `predictions/` to `results/medmcp/nnunet/predictions/`. Not while a job in it is
  running (it is used where it is until the job has ended), and not when it is a
  mount point or on another filesystem (that would copy it). `MEDMCP_NNUNET_DIR`, the
  `nnUNet_*` environment and `nnunet_dir` keep precedence; `nnunet_dir=<workspace>/nnunet`
  means the default.
- A folder given to `predict` (`input_dir`) never yields MedMCP segmentations
  (`_desc-<method>_dseg` / `_mask` / `_probseg`) as cases, so it can be predicted again
  after its segmentations were written into it.

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.
- A prediction or preprocessing job started without a core (detached process) kept its record in `<nnunet_dir>/medmcp_jobs/`, because it inherited nnU-Net's folder variables and took them for a host's own nnU-Net setup; `job_status` looks in `<nnunet_dir>/jobs/` and did not find it. The job now resolves the same root as the tool that started it.
- `predict` refuses a case whose channel files differ from the first channel in voxel spacing, origin or orientation (not only shape), naming the channel, the largest offset and the allowed limit, and lists the model's channel order (`channel_order`, `_0000: QSM`, ...). Before, a spacing mismatch failed inside nnU-Net with an empty error and a shifted or flipped channel was silently stacked voxel by voxel.


## [0.2.0] - 2026-12-01

### Added

- `predict` takes a folder (`input_dir` + `pattern`, one glob per channel) or a CSV/TSV (`cases_table` + `path_column`, or `case_column` + `path_template`, and `filter`), skips cases whose output exists (`skip_existing`) and reports `batch` counts with a reason per failed case; one bad case no longer stops the rest. Before, it took only an explicit file list per case and stopped at the first bad case.
- `start_prediction`: the same batch as a background job (core job or detached process), for more than 20 cases; `job_status` / `stop_job` follow and stop it, and a repeated call continues after the last written case. Before, a large batch ran inside one tool call and could hit the 2 h timeout.
- `job_status` and `stop_job` for any background job (prediction, preprocessing, training).

- Releases: pushing `vX.Y.Z` checks the tag against `pyproject.toml` and CHANGELOG, publishes `:X.Y.Z`, `:X.Y` and `:latest` (signed, with a GitHub Release); the image and the MCP handshake report the stack's version. Before, a tag published only `:X.Y.Z` and `:X.Y`, unchecked and unsigned, and the server reported the mcp library's version.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- `predict` names the model's working resolution (`model_spacing_xyz_mm`,
  `low_resolution`) and returns `caveats`: a low-resolution model (spacing of 3 mm or
  more in every axis, or `3d_lowres`), and an input whose field of view is below half of
  the model's median training image size in any extent (e.g. an 86 mm prostate slab for
  TotalSegmentator-MRI's body model).
- `list_models` reports each model's `training_median_fov_xyz_mm` and `low_resolution` in
  `expected_input`, and its display rules prefer a full-resolution variant.
- `create_dataset` splits 4D multi-channel images (the Decathlon layout, e.g. Prostate
  T2 + ADC in one file) into one file per channel, and derives case ids from the folder
  names when every case has the same file names (KiTS' `case_x/imaging.nii.gz`).
- `predict` warns when an input's intensities contradict the model's modality (a CT for
  an MR model, or an image without air values for a CT model).
- `plan_and_preprocess` returns `warnings`, e.g. for a requested configuration nnU-Net
  did not plan (`3d_lowres` on small images).
- `install_model` accepts a download folder holding one model zip/tar next to other files
  (a plans json, `splits_final.json`, a note, a custom trainer `.py`): it inspects and
  installs the archive and returns `archive_used` and `companion_files`, saying what each
  other file is. A `.py` is reported as code (with the classes it defines, read without
  running it) and is never run or installed; a plans json is compared with the archive's.
  Several archives in the folder give a question naming them; an archive with weights but
  no `plans.json`/`dataset.json` gives the missing files and the loose ones; a folder with
  no weights at all lists what is missing.

### Changed

- `plan_and_preprocess` runs as a background job and returns a `job_id`; the plans come with `job_status`. Before, it ran inside the tool call and timed out on large datasets.
- `plan_and_preprocess` defaults to `["3d_fullres"]` for 3D data (`["2d"]` for 2D) and to one worker process per CPU, capped by the memory the largest image needs. Before, it preprocessed `2d` and `3d_fullres` with nnU-Net's 4 workers for 3D.
- `predict` refuses more than 20 cases to predict and points to `start_prediction`.

- `create_dataset` refuses, with what to change: a spacing mismatch between image and
  label (nnU-Net's integrity check fails on it later; origin/direction differences stay
  warnings, now naming which one), `channel_names` that reorder `dataset.json`'s
  channels, a non-consecutive label legend or label values outside `label_names` (listing
  every value found), a case with a missing or extra channel file (naming the files),
  a 4D file passed as one channel, a folder (DICOM series) as input, unsupported formats
  (`.mhd`) and mixed endings. It warns when a dataset has fewer than 5 cases.
- `start_training` refuses folds 0-4 for a dataset with fewer than 5 cases and no custom
  split (nnU-Net's 5-fold split failed in the background job); `fold="all"` works.
- `plan_and_preprocess` failures lead with nnU-Net's own `Error:` lines from the
  integrity check instead of a traceback.
- `predict` refuses a 4D input, a 2D image for a 3D model, channels of different shape,
  RGB images, a DICOM folder and images with NaN values (which gave an empty mask), each
  with what to change, instead of crashing in nnU-Net or writing a wrong result.

## [0.1.0] - 2026-11-14

### Added

- `export_training_package`: one `.tar` with a planned dataset (raw cases, plans, CV split),
  README, `train.sh` and a SLURM array script, to train on a cluster; the model comes back as
  nnU-Net's export zip through `install_model`.
- A training run as a core job reports its progress to the core (epoch, best EMA pseudo-Dice,
  time left) through `MEDMCP_JOB_PROGRESS`; MedMCP shows it in the header.
- `create_dataset(source_dir=…)`: a folder with `imagesTr/` and `labelsTr/` (Decathlon or
  nnU-Net raw layout) is paired by file name, with channel and label names from its
  `dataset.json`. No file lists to build.
- Initial nnU-Net v2 stack (nnunetv2 2.8.1, torch 2.7.1+cu128).
  Inference on existing models: `list_models`, `predict`, `install_model`,
  `export_model`. Training: `create_dataset`, `plan_and_preprocess`,
  `start_training`, `training_status`, `stop_training`, `resume_training`.
- Background training through the standalone `medmcp-nnunet-job` entrypoint. Job
  state, heartbeat and log live in the workspace (`<nnunet_dir>/jobs/<job_id>/`), so
  status works from any container and a job whose container ended is reported as
  interrupted and resumable. A training started from the chat stops when the core
  removes the idle stack container (120 s after the last tool call with the core's
  backend pool); `resume_training` continues from the latest checkpoint, written
  every 5 epochs instead of nnU-Net's 50. Long trainings run as a detached
  `medmcp-nnunet-job` container (README, "Long trainings").
- Background jobs with a core that runs them: the image label declares
  `medmcp-nnunet-job call` as job runner for `start_training` / `resume_training`.
  When the core offers it (`MEDMCP_JOBS=1`), those tools validate the call and hand
  it to the core, which runs it in a container of its own; the training then
  outlives the chat, other GPU tools and a core restart. Without the offer the
  in-container process and its two-minute warning stay as they were.
  `training_status` reports `runs_in`.
- Models from elsewhere need the user's confirmation, because loading an nnU-Net
  checkpoint runs the code it may contain. `install_model` only inspects by default
  (JSON files only, no checkpoint is read) and returns a warning and where the file
  came from; it installs with `i_trust_this_source=true`, which the assistant may
  pass only after the user said yes, and records the confirmation in the model
  folder (`medmcp_model_source.json`). `predict` refuses a model that was neither
  trained in this workspace nor confirmed. Model descriptions carry `source`.
- `install_model` loads models from elsewhere in the layouts they are shared in:
  export zips, zipped / tarred / plain results folders (also wrapped in further
  folders), single model folders, one fold or only `checkpoint_best.pth`. nnU-Net
  v1 models, lone checkpoints and broken downloads are refused with a specific
  message. Its argument is `model_path` (was `zip_path`).
- Model descriptions (`list_models`, `install_model`) carry `expected_input`
  (channels in order with normalisation, spacing in x/y/z, patch size), the
  licence / description / reference from `dataset.json`, and `notes`.
- `predict` loads models whose trainer class is not installed (the network is built
  with nnU-Net's base trainer, weights loaded strictly), reports which file was
  used as which channel (`channel_assignment`), warns when file names contradict
  the channel order, and names the checkpoint that exists when
  `checkpoint_final.pth` does not.
- Dataset ids and folds are accepted as integers as well as strings.
- nnU-Net's folders default to `<workspace>/nnunet/{raw,preprocessed,results}`,
  found from the container's workspace mount; `nnunet_dir` overrides per call.
- Skills `nnunet-inference` and `nnunet-training`.
- `predict` runs in a persistent worker process that keeps the last model loaded
  for 10 minutes (`MEDMCP_WORKER_IDLE_SEC`); training jobs stop it first. The result
  reports `load_sec`, `model_reused`, and per case `accumulation` and
  `export_device`.
- Images too large for the GPU are split into chunks accumulated on the GPU,
  instead of nnU-Net redoing each such image with CPU result arrays; an
  out-of-memory error shrinks the memory budget for the worker's lifetime.
- Export resamples the logits and takes the argmax on the GPU for models with
  nnU-Net's default linear resampling (`MEDMCP_NNUNET_EXPORT=cpu` restores
  nnU-Net's own export).
- `start_training(num_epochs=...)` and `resume_training(num_epochs=...)`.
- `start_training(smauglab_config=...)`: SmaugLab's domain-generalization
  augmentations (optional extra `[smauglab]`, GPL-3.0, installed in the image).

### Changed

- When `/dev/shm` cannot hold the augmentation queues, batches go through pipes
  with nnU-Net's default worker count instead of training with fewer or no workers
  (`batch_transport` in `training_status`). The end-of-training validation always
  sends logits to its export pool through pipes; through docker's default 64 MB
  `/dev/shm` a case's logits could kill the job with SIGBUS.
- The default number of augmentation workers is capped by the container's CPU quota.
- The final validation predicts with the stack's chunking predictor.
- Augmentation workers default to nnU-Net's count even under docker's default
  64 MB `/dev/shm`: 43 s instead of 127 s per epoch on a 3d_fullres benchmark
  (README).
- batchgeneratorsv2 0.3.6 -> 0.3.5 in the lock, for every install: SmaugLab caps
  it below 0.3.6 and uv resolves one lock (nnunetv2 2.8.1 accepts >=0.3.2 and was
  released before 0.3.6).
