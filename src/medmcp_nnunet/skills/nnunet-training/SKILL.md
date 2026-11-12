---
name: nnunet-training
description: >
  Train a new nnU-Net v2 segmentation model from the user's labelled images: build
  the dataset, plan and preprocess, train in the background, follow progress,
  stop/resume, and use the result. Sets expectations on time, GPU memory and folds.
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
- **Session limit -- say this plainly.** Training runs in the background inside
  this chat session's stack container. **It stops when the chat session ends, the
  agent restarts, or MedMCP is updated.** Nothing is lost: checkpoints are saved
  every few epochs and `resume_training(job_id)` continues from the latest one,
  in this or a later session.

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
   user wants a short run). It returns a `job_id` at once. Repeat the
   session-limit note from the result.
5. **Progress**: `training_status(job_id)` when the user asks -- epoch, losses,
   pseudo-Dice per class, ETA, and `progress.png` (open it in the viewer).
   Pseudo-Dice is computed on random validation patches during training: a trend,
   not the final score. The final validation Dice appears when the job is `done`.
   Don't poll in a loop on your own.
6. **Interrupted / stopped jobs**: `training_status` shows `interrupted` when the
   session that ran it ended. Offer `resume_training(job_id)`. To stop on purpose:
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
