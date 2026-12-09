---
name: nnunet-training
description: >
  Train a new segmentation model (nnU-Net v2) on the user's own labelled images --
  "train a model on my data", "I have images with masks/annotations", "make my own
  segmentation model", "fine-tune". Build the dataset, plan and preprocess, train
  in the background, follow progress, stop/resume, and use the result; or pack
  the dataset to train on a cluster / another computer and load the model back.
  Sets expectations on time, GPU memory, folds and how long a training can run.
license: Apache-2.0
compatibility: Requires the medmcp-nnunet MCP server (console script medmcp-nnunet).
---

# nnU-Net training

## Before starting -- set expectations

Tell the user, briefly, before the first tool call:

- **Time.** A standard nnU-Net run is 1000 epochs per fold. Depending on GPU and
  data that is roughly half a day to several days *per fold*. `num_epochs` on
  `start_training` shortens a run (e.g. 100 or 250 for a quicker model); 1-5
  epochs only check that the pipeline works, not for a usable model.
- **Folds.** nnU-Net's protocol is 5-fold cross-validation (folds 0-4), ensembled
  at inference: 5x the training time, the most robust model, and an honest
  validation Dice. A single fold (fold 0) is a reasonable first model. `fold="all"`
  trains on every case but gives no validation score. With fewer than 5 cases the
  5-fold split is impossible: `create_dataset` warns and `start_training` refuses
  folds 0-4, so offer `fold="all"` or more cases.
- **GPU memory.** The default planner and ResEnc M target 8 GB of VRAM; ResEnc L
  24 GB, ResEnc XL 40 GB. Other GPU work (the local LLM,
  other stacks) competes for it. One training at a time.
- **How long a training can run -- say this plainly, and take it from the tool,
  not from memory.** The result of `start_training` says which of two cases
  applies; repeat its `note`:
  - **Background job** (the result has `medmcp_job` with `started: true`): MedMCP
    runs the training in a container of its own. It keeps running when the chat is
    idle or closed, while other tools are used and when MedMCP restarts, until it
    is done or stopped. One background job at a time. The approval dialog marks
    the call "Starts a job that keeps running after this chat".
  - **Inside the tool container** (no `medmcp_job`; an older MedMCP): MedMCP
    removes that container when it is idle, **about two minutes after the last
    nnU-Net tool call, as soon as another GPU tool is used, or when MedMCP
    restarts.** Then only short test runs complete from the chat, and only while
    you keep checking `training_status`; a real training has to be started by the
    administrator as a detached job on the server (the stack's README, "Long
    trainings").
  - If `medmcp_job` is there but does not say `started: true`, or the call failed
    with "did not start the background job", **the training is not running**: say
    so and give the reason (usually another job is running; it must finish or be
    stopped first).
  Nothing is lost when a run is interrupted or stopped: checkpoints are saved
  every few epochs and `resume_training(job_id)` continues from the latest one.

## Workflow

1. **Check the data.** Every case needs the same set of input channels (e.g. T1 +
   FLAIR for every subject) and a label map of the same shape, with integer values
   0..N where 0 is background. Different contrasts are separate channels, never
   alternative inputs. At least ~20 labelled cases; more is better.
2. **`create_dataset`**. If the data folder has `imagesTr/` and `labelsTr/`
   (Medical Segmentation Decathlon, nnU-Net raw data, most public datasets), pass
   only `source_dir=<that folder>`: the cases are paired by file name and the
   channel and label names come from its `dataset.json`. Otherwise pass `images`
   (per case, the list of channel files in a fixed order) and `labels`. Never
   write a script to build these lists; if the files cannot be paired, ask the
   user. Name a CT channel exactly `"CT"` so it gets CT normalisation;
   `label_names` start with `"background"` (index = label value). Choose a
   `dataset_id` not used yet (list_models shows the used ones). If it returns
   errors, show them and ask -- nothing was written.
3. **`plan_and_preprocess`** (keeps `verify_dataset_integrity=True`). It runs as
   a background job and returns a `job_id` at once; `job_status(job_id)` shows the
   cases preprocessed and, when done, the plans (patch/batch size, spacing per
   configuration) -- report those and ask what to train. Default configurations:
   only `3d_fullres` for 3D data (`2d` for 2D images). Pass
   `configurations=["2d", "3d_fullres"]` only if a 2D model will also be trained
   (faster; suits very anisotropic data). `num_processes` defaults to every CPU,
   capped by the memory the largest image needs (`num_processes_note` says how
   it was chosen); lower it only after an out-of-memory failure. Takes minutes
   to an hour or more for large datasets.
4. **`start_training`** with dataset, configuration, fold (and `num_epochs` if the
   user wants a short run). It returns a `job_id` at once. Repeat the note from
   the result about how long it keeps running. Only when the note says the
   training runs inside the tool container: check `training_status` about once a
   minute until a short test run is done, or the idle container is removed and
   the run is interrupted. A background job needs no such watching.
5. **Progress**: `training_status(job_id)` when the user asks -- epoch, losses,
   pseudo-Dice per class, ETA, and `progress.png` (open it in the viewer).
   Pseudo-Dice is computed on random validation patches during training: a trend,
   not the final score. The final validation Dice appears when the job is `done`.
   `runs_in` says whether it is a background job. Don't poll a background job in a
   loop on your own; the user can ask again later, also in a new chat.
6. **Interrupted / stopped jobs**: `training_status` shows `interrupted` when the
   container that ran it is gone. Offer `resume_training(job_id)`. To stop on
   purpose: `stop_training(job_id)` (checkpoints are kept).
7. **Done**: use the model with `predict` (see the `nnunet-inference` skill), and
   offer the remaining folds if only fold 0 was trained.

## Training on another computer (cluster, bigger GPU)

Offer this when the user wants all 5 folds, a full 1000-epoch model, or has a
cluster: here the GPU is shared with the local LLM and one fold takes hours to days.

1. **A folder the user names that holds `raw/`, `preprocessed/` and `results/`
   is an nnU-Net root**: pass it as `nnunet_dir` to every call (list_models,
   export_training_package) and use the dataset already in it. Do not create
   or plan it again. Only a dataset that does not exist yet needs
   `create_dataset` and `plan_and_preprocess` first (steps 2-3 above).
2. `export_training_package(dataset)` writes one `.tar` with the training cases,
   the plans and cross-validation split made here, a README, `train.sh` and
   `train_slurm.sh`. Defaults: 5 folds, 1000 epochs, raw data only (the other
   computer preprocesses with the shipped plans). It goes to
   `results/medmcp/nnunet/<Dataset>__training.tar` (with a `.json` sidecar) unless
   the user named a file (`output_path`). Report the path, size and the numbered
   commands from the result.
3. Say plainly: **the package contains the training images and labels**; only copy
   it to a computer approved for this data.
4. Back: the README's last command writes `<Dataset>_model.zip`. When the user puts
   it into the workspace, load it with `install_model` (the trust question applies,
   as for any file made outside MedMCP), then `predict`.

## Gotchas

- **Re-training a fold** that already has checkpoints is refused unless
  `overwrite=True` (which discards them); usually `resume_training` is what the
  user wants.
- **Jobs**: `job_status()` lists every background job (training, prediction,
  preprocessing); `stop_job(job_id)` stops any of them.
- **Changed the data?** Re-run `create_dataset` (with `overwrite=True`) and then
  `plan_and_preprocess` with `clean=True`, then train again from scratch.
- **Augmentation workers and /dev/shm**: when the container's shared memory is
  too small for the augmentation queues, batches go through pipes instead
  (`batch_transport: "pipe"` in `training_status`); that is normal and fast. A
  `workers_note` about single-threaded augmentation means even that was not
  possible; it still trains, just slower, and is a deployment setting, not
  something to fix from the chat.
- **Data from other scanners, contrasts or sites** (domain generalization): offer
  `smauglab_config="paper"`, SmaugLab's augmentations for training a model that
  holds up across MRI contrasts and CT (Molinier, Möller et al., MICCAI 2026). It
  uses its own trainer (leave `trainer` at its default), works for 3D
  configurations, and predicts without test-time mirroring. It needs the
  `[smauglab]` extra, which the published image has; the error says so if not.
- **Fine-tuning** from another nnU-Net checkpoint: `pretrained_weights` on
  `start_training` (the plans must be compatible -- same network topology).
- **No PHI in responses**; **not for clinical use**; on errors report and stop.
