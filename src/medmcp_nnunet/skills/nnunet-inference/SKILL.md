---
name: nnunet-inference
description: >
  Segment images with an existing nnU-Net v2 model -- one trained in this workspace or
  installed from an exported model zip. Covers finding the model, matching input
  channels, running predict, and sharing models (export_model / install_model).
license: Apache-2.0
compatibility: Requires the medmcp-nnunet MCP server (console script medmcp-nnunet).
---

# nnU-Net inference

## Workflow

1. **Find the model.** Call `list_models`. Each model is a dataset +
   configuration + trainer + plans, with per-fold checkpoints and validation Dice.
   If nothing is listed, the user either has to train one (see the
   `nnunet-training` skill) or install a zip they already have: `install_model`
   with the zip's path inside the workspace. There is **no model download** -- the
   stack runs offline, so pretrained models must arrive as a zip file.
2. **Match the inputs to the model's channels.** `list_models` shows each
   model's `channel_names` in order (e.g. `["T1", "FLAIR"]`). Every case passed to
   `predict` must provide exactly those images, in that order, as a list per case:
   `images=[["/ws/sub1_T1.nii.gz", "/ws/sub1_FLAIR.nii.gz"], ...]`. If the user has
   only some of the modalities, stop and say so: nnU-Net cannot run with a missing
   channel and silently substituting another contrast gives garbage. Files do not
   need nnU-Net's `_0000` naming; the tool handles it.
3. **Run `predict`.** Pass `model_dir` (from list_models) or `dataset` +
   `configuration` + `trainer` + `plans`. Default: all folds with
   `checkpoint_final.pth`, ensembled. For a model that is still training (or was
   stopped), pass `checkpoint="checkpoint_best.pth"` and say the result comes from
   an unfinished model. Outputs go next to the input unless `output_dir` is given.
4. **Report** per the tool's `_render` and offer to open the segmentation over
   the image in the viewer.

## Gotchas

- **Domain match matters more than anything else.** A model only works on data
  like its training data: same modality/contrast set, similar anatomy and field of
  view, similar resolution. Do not run a brain-MRI model on CT, or a T1 model on a
  FLAIR. If unsure, check the model's `dataset.json` (channel names and labels) and
  ask the user.
- **Several cases at once** go in one `predict` call. The model also stays loaded
  for 10 minutes after a call (`model_reused` in the result), so a follow-up call
  with the same model starts at once. Very large batches can hit the tool timeout
  (2 h); split them.
- **Speed**: `use_mirroring=False` is several times faster with a small quality
  cost; CPU inference is very slow for 3D models -- the result reports the device.
  Images too large for the GPU are split into chunks on the GPU
  (`accumulation: "chunked:<n>"`), which is normal; `"cpu"` there means even that
  did not fit and the case was slow -- mention it.
- **Cascade models** (`3d_cascade_fullres`) are not supported by `predict` yet;
  use the `3d_fullres` or `3d_lowres` model.
- **Sharing a model**: `export_model` writes nnU-Net's standard zip (installable
  with `nnUNetv2_install_pretrained_model_from_zip` anywhere). Weights trained on
  patient data inherit that data's consent and licence terms -- say so before the
  user shares a zip.
- **No PHI in responses**: describe images by modality, shape and spacing, not by
  patient identifiers.
- **Not for clinical use**: research software. Flag it if the user describes a
  clinical decision.
- **Errors**: report and stop; do not retry with modified inputs without asking.
