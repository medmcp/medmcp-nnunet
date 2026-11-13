---
name: nnunet-training
description: >
  Train a new segmentation model (nnU-Net v2) on the user's own labelled images --
  "train a model on my data", "I have images with masks/annotations", "make my own
  segmentation model", "fine-tune". Build the dataset, plan and preprocess, train
  in the background, follow progress, stop/resume, and use the result. Sets
  expectations on time, GPU memory, folds and how long a training can run.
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
  trains on every case but gives no validation score.
- **GPU memory.** The default planner and ResEnc M target 8 GB of VRAM; ResEnc L
  24 GB, ResEnc XL 40 GB. Other GPU work (the local LLM,
  other stacks) competes for it. One training at a time.
- **How long a training can run -- say this plainly.** A training started from
  the chat runs inside the nnU-Net tool container, and MedMCP removes that
  container when it is idle: **about two minutes after the last nnU-Net tool call,
  as soon as another GPU tool is used, or when MedMCP restarts.** So from the chat
  only short test runs (`num_epochs` of a few) complete, and only while you keep
  checking `training_status`. **A real training (hours to days) must be started by
  the administrator as a detached job on the server** (the stack's README, "Long
  trainings"); you can then follow it with `training_status` and stop it with
  `stop_training` from any chat. Nothing is lost when a run is interrupted:
  checkpoints are saved every few epochs and `resume_training(job_id)` continues
  from the latest one.

## Workflow

1. **Check the data.** Every case needs the same set of input channels (e.g. T1 +
   FLAIR for every subject) and a label map of the same shape, with integer values
   0..N where 0 is background. Different contrasts are separate channels, never
   alternative inputs. At least ~20 labelled cases; more is better.
2. **`create_dataset`** with `images` (per case, the list of channel files in a
   fixed order), `labels`, `channel_names` (name a CT channel exactly `"CT"` so it
   gets CT normalisation) and `label_names` (index = label value, starting with
   `"background"`). Choose a `dataset_id` not used yet (list_models shows the used
   ones). If it returns errors, show them and ask -- nothing was written.
3. **`plan_and_preprocess`** (keeps `verify_dataset_integrity=True`). Default
   configurations `["2d", "3d_fullres"]`. For 3D data `3d_fullres` is the usual
   choice; `2d` is faster and suits 2D or very anisotropic data. Takes minutes to
   an hour or more for large datasets.
4. **`start_training`** with dataset, configuration, fold (and `num_epochs` if the
   user wants a short run). It returns a `job_id` at once. Repeat the note from
   the result about how long it keeps running. For a short test run, check
   `training_status` about once a minute until it is done; otherwise the idle
   container is removed and the run is interrupted.
5. **Progress**: `training_status(job_id)` when the user asks -- epoch, losses,
   pseudo-Dice per class, ETA, and `progress.png` (open it in the viewer).
   Pseudo-Dice is computed on random validation patches during training: a trend,
   not the final score. The final validation Dice appears when the job is `done`.
   For a long training running as a detached job, don't poll in a loop on your own.
6. **Interrupted / stopped jobs**: `training_status` shows `interrupted` when the
   container that ran it was removed. Offer `resume_training(job_id)` (for a long
   training, say that it has to run as a detached job to get through). To stop on purpose:
   `stop_training(job_id)` (checkpoints are kept).
7. **Done**: use the model with `predict` (see the `nnunet-inference` skill), and
   offer the remaining folds if only fold 0 was trained.

## Gotchas

- **Re-training a fold** that already has checkpoints is refused unless
  `overwrite=True` (which discards them); usually `resume_training` is what the
  user wants.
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
