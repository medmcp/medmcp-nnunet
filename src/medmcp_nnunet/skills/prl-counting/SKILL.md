---
name: prl-counting
description: >
  Count paramagnetic rim lesions (PRL) in MS with a provided nnU-Net PRL model --
  "count rim lesions", "run the PRL model", "PRL yes/no per patient", "QSM rim
  lesions". Covers selecting multi-echo GRE / QSM / SWI / T1w / FLAIR series,
  skull stripping, rigid registration into QSM space, the model's channel order,
  predict, lesion counts per patient, QC overlays and the human review of every
  candidate. Does not reconstruct QSM: QSM maps must come reconstructed.
license: Apache-2.0
compatibility: >
  Requires medmcp-nnunet; uses medmcp-dicom (classify_series, convert_dcm_to_nifti),
  medmcp-seqcheck (check_series_images, NIfTI), medmcp-neuro-core (skull_strip,
  coregister), medmcp-tptbox (label_statistics, qc_segmentation) and medmcp-neuro-ms
  (segment_ms_lesions) when those stacks are installed.
---

# PRL counting with a provided nnU-Net model

Research use only. The model gives PRL **candidates**; a trained rater decides.

## Inputs per patient (one session)

- Multi-echo 3D GRE (for QSM): its **first-echo magnitude** is the registration reference.
- The **QSM map**, reconstructed outside MedMCP from that GRE. No tool here reconstructs
  QSM; if the user has only the GRE, say so and stop.
- SWI, 3D T1w (MPRAGE), 3D FLAIR.

## Workflow

Give a short plan first (steps, number of patients, rough time) and wait for Go.

1. **Select the series.** DICOM: `classify_series`. NIfTI: `check_series_images`
   (labels from the JSON sidecars). Expected labels:
   - GRE: `other` / `multi-echo GRE, magnitude` (phase: `multi-echo GRE, phase`).
     `echo_times_ms` lists the echoes; the first echo has the shortest TE. After
     `convert_dcm_to_nifti`, dcm2niix writes echo 1 as `..._e1.nii.gz`.
   - QSM: `other` / `QSM map` (derived). A QSM map named only by its description or
     file name is flagged; ask the user to confirm it.
   - SWI: `SWI` (`phase`, `minIP` are not the SWI image the model wants unless its notes
     say so). T1w and FLAIR as usual.
   Show the selection per patient as a table and get it confirmed before rolling out.
2. **Install the model** with `install_model` (two calls, the user confirms trust in
   between). Read `channel_names` from the result. Never assume the order
   QSM, SWI, T1w, FLAIR: take it from the model. Read the model's notes for its
   preprocessing (skull stripping, masking of the QSM map, intensity handling); the
   notes win over this skill.
3. **Skull strip** first-echo magnitude, SWI, T1w and FLAIR with `skull_strip` (HD-BET),
   unless the model's notes say otherwise.
4. **Register into QSM space.** `coregister(fixed_path=<first-echo magnitude brain>,
   moving_paths=[T1w brain, FLAIR brain, SWI brain], transform_type="rigid",
   output_space="QSM")`. All outputs land on the magnitude grid. Then check with
   `inspect_nifti` / `describe_image` that the QSM map has the same shape, voxel size
   and affine as the magnitude. If not, stop and ask: do not resample the QSM map
   silently. A QSM map published in another image's space (e.g. `space-T1w`) is on
   that image's grid: use that image as `fixed_path` instead and say so. (Published pipelines used greedy rigid; ANTs rigid with mutual information
   is the equivalent step here: say so in the methods.)
5. **Predict.** `predict(images=[[...one list per patient, in channel_order...]],
   model_dir=... or dataset=...)`. Use the registered files and the QSM map. More than
   20 patients: `start_prediction`, then `job_status`. In the answer, repeat
   `channel_order` and `channel_assignment` (which file went to which channel). A case
   refused for another voxel grid means a registration problem: fix it, never resample.
6. **Count.** `label_statistics_cohort(output_path=..., segmentation_paths=[...],
   labels=[<PRL label from the model's labels>], all_row=False)`: one row per patient;
   `components` is the PRL candidate count (26-connected), `present` is PRL >= 1. A
   minimum lesion size is applied only when the user's protocol defines one
   (`process_nifti` `filter_components`, before counting); say which was used.
7. **T2 lesion volume.** `segment_ms_lesions(t1_path, flair_path)` (LST-AI) per patient,
   then `label_statistics_cohort` on its masks.
8. **QC.** `qc_segmentation(background_path=<QSM map>, segmentation_path=<PRL output>,
   output_dir=...)`
   and the same on the registered FLAIR; look at a few patients with the user, and at
   every patient whose count is 0 or unusually high. Also check the registration:
   `render_snapshot` of the registered FLAIR/T1w with the QSM map.

## Human review (required)

- PRL status needs a rater: a paramagnetic rim on QSM (and SWI phase where available)
  around a **chronic** lesion. Chronicity (not a new or enhancing lesion; rim seen
  again at follow-up where the study requires it) cannot be judged from one model
  output.
- Make a review list per patient with `label_statistics(segmentation_path,
  list_components=True)`: candidate number, volume, centre in scanner mm. Hand it to
  the rater with the QC pictures; record each decision (confirmed / rejected / unsure).
- Report counts as "model candidates" until reviewed; the final PRL >= 1 flag per
  patient comes from the confirmed candidates.

## Gotchas

- **Phase and minIP series** are not SWI magnitude; **echo 1** is not the QSM map.
- **Channel order** comes from the model, not from this skill or the file names.
- **No QSM reconstruction** here; a QSM map from another tool must share the GRE grid.
- **Statistics** (group comparisons of PRL >= 1, counts vs. EDSS) go to medmcp-stats;
  never compute them in a script.
