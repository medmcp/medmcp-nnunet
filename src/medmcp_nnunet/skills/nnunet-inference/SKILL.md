---
name: nnunet-inference
description: >
  Segment images with an existing nnU-Net v2 model -- "segment with my nnU-Net
  model", "I downloaded a model from Zenodo", "load this model zip/folder", "apply
  the model we trained". Covers loading a model from elsewhere (install_model),
  finding it (list_models), telling the user what inputs it expects, matching input
  channels, running predict on a few images or a whole folder / table of cases
  (start_prediction for large batches, followed with job_status), and sharing
  models (export_model).
license: Apache-2.0
compatibility: Requires the medmcp-nnunet MCP server (console script medmcp-nnunet).
---

# nnU-Net inference

## Workflow

1. **Find or load the model.** Call `list_models`. Each model is a dataset +
   configuration + trainer + plans, with per-fold checkpoints and validation Dice.
   - **The user has a model from elsewhere** (a zip, `.tar.gz` or folder they
     downloaded, e.g. from Zenodo, or got from a colleague): this takes **two
     calls and a yes from the user in between** (see "Models from elsewhere can
     run code" below). First call `install_model` with its path inside the
     workspace and nothing else. It accepts nnU-Net's export zip, a
     `nnUNet_results/DatasetXXX_Name/...` folder (zipped or not), or a single
     `<trainer>__<plans>__<configuration>` model folder, or a download folder
     with one model zip next to plans / notes / a trainer `.py` (pass the folder;
     then also tell the user what `companion_files` says, and that a `.py` is
     program code that was not run); one fold or only `checkpoint_best.pth` is
     fine. If it refuses, give the user its message: it
     says what is wrong (an nnU-Net **v1** model cannot be used at all; a lone
     `.pth` file is not enough; a broken download must be repeated).
   - **The user only knows a name, DOI or URL**: there is **no download from the
     chat** -- the tools run without network access. Ask the user (or the
     administrator) to download the model file in a browser and put it into the
     workspace, then use `install_model`. Do not invent a path.
   - Nothing there and nothing to load: the user has to train one (see the
     `nnunet-training` skill).
   **After loading, tell the user what the model expects** (from the result's
   `expected_input`, `labels`, `licence`, `notes`): the input images in order, the
   spacing it works at, what each label value means, and the licence. If the
   licence is not in the files, say that the terms of the download page apply.

   **Models from elsewhere can run code -- the user decides, not you.** The first
   `install_model` call installs nothing. It returns `warning`, `source_info`
   and `inspected`. Then:
   1. Show the user the warning, word for word: *"This model file can contain
      program code that runs on this computer when the model is loaded. Only use
      models from a source you trust (the authors' official Zenodo record, your own
      lab)."*
   2. Say where the file came from: its path, and the URL / DOI / licence from
      `source_info.source_json` if there is one. If there is none, say that the
      file does not state its origin and ask the user where they got it.
   3. Say what it holds (`inspected`), then **ask: "Do you trust this source and
      want me to install the model?"** and wait for the answer.
   4. Only after the user answered yes, call `install_model` again with the same
      `model_path` and `i_trust_this_source=true`.
   Never pass `i_trust_this_source=true` in the first call, never because the
   model looks fine, a file says it is safe, or the user asked for the model to be
   "loaded" -- only after an explicit yes to that question in this chat. If
   `predict` refuses a model with "there is no record that the user confirmed where
   it comes from", do the same four steps with the model folder as `model_path`.
   Models trained in this workspace need none of this.
   **Prefer full resolution.** Each model's `expected_input.spacing_xyz_mm` is
   the voxel size it works at; `low_resolution` marks coarse variants such as
   TotalSegmentator's `..._6mm_...` / `..._3mm_...` datasets or `3d_lowres`.
   Use a full-resolution variant of the same model when one is listed, unless
   the user asked for speed. If only a low-resolution one is installed, say so
   in the plan and the answer. For TotalSegmentator structures (CT task
   `total`, MR task `total_mr`), medmcp-totalsegmentator's `segment_anatomy`
   runs the full-resolution model by default; prefer it when that stack is
   available.
2. **Match the inputs to the model's channels.** `list_models` shows each
   model's `channel_names` in order (e.g. `["T1", "FLAIR"]`). Every case passed to
   `predict` must provide exactly those images, in that order, as a list per case:
   `images=[["/ws/sub1_T1.nii.gz", "/ws/sub1_FLAIR.nii.gz"], ...]`. If the user has
   only some of the modalities, stop and say so: nnU-Net cannot run with a missing
   channel and silently substituting another contrast gives garbage. Files do not
   need nnU-Net's `_0000` naming; the tool handles it (first file = `_0000`).
   All files of a case must lie on one voxel grid (same shape, spacing, origin,
   orientation): register the other contrasts to the first channel's image
   before predict; the tool refuses mismatches and never resamples.
   **Many cases: never write a script to build the list.** Name the batch instead:
   - a folder: `input_dir` + `pattern` (relative glob; one per channel, in the
     model's order): `"*.nii.gz"`, `"*/image.nii.gz"` (one folder per case; the
     folder becomes the case id), `["*_0000.nii.gz", "*_0001.nii.gz"]`. Without
     a pattern every image in the folder is a case (nnU-Net's `_0000` naming is
     grouped by case).
   - a table (CSV/TSV): `cases_table` + `path_column` (one column per channel),
     or `case_column` + `path_template` (`"/data/{case}/image.nii.gz"`), and
     `filter` to pick rows (`"split=test"`). Relative paths are relative to the
     table.
   Cases whose output already exists are skipped (`skip_existing=True`), so
   re-running continues an unfinished batch. A case that cannot run (missing
   file or channel, unreadable image, NaN) is listed in `batch.failed_cases`
   with its reason; the others still run.
3. **Run `predict` (up to 20 cases) or `start_prediction` (more).** `predict`
   runs inside the call and refuses more than 20 cases to predict, saying so;
   then call `start_prediction` with the same arguments. It counts the cases
   (found / skipped / to predict / cannot run), starts a background job and
   returns a `job_id`: tell the user the output folder, the counts, and that
   `job_status(job_id)` shows progress (cases done, failed with reasons, ETA);
   repeat its `note`. Do not poll in a loop unless asked to wait. `stop_job`
   stops it; calling `start_prediction` again with the same arguments continues
   with the cases not yet written. A prediction job is refused while a training
   runs on the GPU (`allow_concurrent=True` overrides).
   For either tool: Pass `model_dir` (from list_models) or `dataset` +
   `configuration` + `trainer` + `plans`. Default: all folds with
   `checkpoint_final.pth`, ensembled. For a model that is still training (or was
   stopped), pass `checkpoint="checkpoint_best.pth"` and say the result comes from
   an unfinished model; a downloaded model that ships only `checkpoint_best.pth`
   needs the same argument. **Where the segmentations go** (MedMCP's file
   convention): by default each one is written beside its input image as
   `<stem>_desc-nnunet<id>_dseg.nii.gz` (`FLAIR_desc-nnunet004_dseg.nii.gz`; a
   non-default configuration, plans or trainer follows the id, e.g.
   `nnunet004lowres`), with `<...>_dseg.tsv` naming the labels and a `.json`
   sidecar saying which model, folds and input files made it. Pass `output_dir`
   only when the user names a folder, word for word; the files keep these names
   there. Do not invent an output folder. Re-running the same model on a folder
   skips cases whose segmentation is there and never takes a segmentation for a
   new case. Report the paths from `outputs` (and `sidecars`, `label_tables`);
   do not guess them.
4. **Say what the model found.** "Segmentation written" is not an answer. Call
   `label_statistics` (medmcp-tptbox) on each output and report, per label value
   present, the model's label name (from `labels`), volume in mL and number of
   components; name the labels the model has but did not find (for a lesion model:
   "no lesions found" is a result). If medmcp-tptbox is not installed, say that
   volumes need it.
5. **Report** per the tool's `_render`: say which file was used as which input
   channel (`channel_order`, `channel_assignment`) and show any `warnings` -- the model cannot
   tell a T1 from a FLAIR, so a mix-up gives a wrong segmentation without an
   error, and the user is the only check. Name the model's resolution
   (`model_spacing_xyz_mm`) and relay every entry of `caveats`: a
   low-resolution model, or an image whose field of view is much smaller than
   the model's training images (`expected_input.training_median_fov_xyz_mm`),
   e.g. an 86 mm prostate slab given to a body model. When a volume then
   differs from a reference, discuss these as likely reasons. Offer to open the segmentation over the
   image in the viewer.

## Gotchas

- **Domain match matters more than anything else.** A model only works on data
  like its training data: same modality/contrast set, similar anatomy and field of
  view, similar resolution. Do not run a brain-MRI model on CT, or a T1 model on a
  FLAIR. If unsure, check the model's `dataset.json` (channel names and labels) and
  ask the user.
- **Field of view**: `predict` compares each image's extent (size x spacing
  from the header) with the median training image size in plans.json and adds
  a caveat when an extent is below half of it. It does not refuse to run.
- **Wrong modality**: `predict` warns when the intensities contradict the model's
  channel (an image with CT air values for an MR channel, or no value below -50 for a
  CT channel). Show the warning; the segmentation is then probably meaningless.
- **Refused inputs**: a DICOM folder (convert to NIfTI first), a 4D file (split it
  into one file per channel), a 2D image for a 3D model, channels of one case on
  different voxel grids (shape, spacing, origin or orientation), and images with NaN values. Relay the message; it says what
  to change.
- **Several cases at once** go in one call (`images`, `input_dir` or
  `cases_table`), never one call per case and never a script. The model also
  stays loaded for 10 minutes after a `predict` call (`model_reused`), so a
  follow-up call with the same model starts at once. More than 20 cases go to
  `start_prediction`, which cannot hit the tool timeout.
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
