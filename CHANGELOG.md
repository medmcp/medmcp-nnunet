# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial nnU-Net v2 stack (nnunetv2 2.8.1, torch 2.7.1+cu128).
  Inference on existing models: `list_models`, `predict`, `install_model`,
  `export_model`. Training: `create_dataset`, `plan_and_preprocess`,
  `start_training`, `training_status`, `stop_training`, `resume_training`.
- Background training through the standalone `medmcp-nnunet-job` entrypoint. Job
  state, heartbeat and log live in the workspace (`<nnunet_dir>/jobs/<job_id>/`), so
  status works from any container and a job whose container ended is reported as
  interrupted and resumable. Training currently stops when the chat session ends
  (the stack container goes with it); `resume_training` continues from the latest
  checkpoint, written every 5 epochs instead of nnU-Net's 50.
- nnU-Net's folders default to `<workspace>/nnunet/{raw,preprocessed,results}`,
  found from the container's workspace mount; `nnunet_dir` overrides per call.
- Skills `nnunet-inference` and `nnunet-training`.
