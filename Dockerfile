# syntax=docker/dockerfile:1
#
# medmcp-nnunet — nnU-Net v2 training and inference as a fixed-environment MCP stdio
# server. GPU (torch, cu128). Launched by the core via
# `docker run -i --device nvidia.com/gpu=all`.
#
# The image bakes NO model weights: nnU-Net has no model zoo the runtime could reach
# anyway (stacks run with --network none). "Existing models" are trained nnU-Net
# result folders in the workspace, or exported model zips installed with install_model.
ARG BASE_IMAGE=medmcp-base:dev
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`, never
# by executing the image). gpu: the core adds --device nvidia.com/gpu=… at launch.
# tool_timeout_sec bounds the synchronous tools (predict on many cases,
# plan_and_preprocess on a large dataset). Training never runs inside a tool call:
# start_training returns at once and the job runs in the background (see README).
#
# job: a core that runs stack jobs starts `medmcp-nnunet-job call <tool> <arguments>`
# in its own container for an approved call of one of these tools, so a training
# outlives the chat (see README, "Long trainings"). watch_sec: how long the core
# watches a new job for an immediate failure; shm_size: /dev/shm for the
# augmentation workers' batches.
LABEL org.medmcp.stack='{"name": "medmcp-nnunet", "gpu": true, "tool_timeout_sec": 7200, "skills_path": "/app/src/medmcp_nnunet/skills", "job": {"command": ["medmcp-nnunet-job", "call"], "tools": ["start_training", "resume_training", "start_prediction", "plan_and_preprocess"], "shm_size": "16g", "watch_sec": 15}}'

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-nnunet"

# libgomp1 is needed by the torch / scikit-image OpenMP paths.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Trust extra CA certs at build time behind a TLS-intercepting (MITM) proxy so
# uv/pip fetch through it. Drop the proxy root CA as a *.crt into ./certs/
# (gitignored; empty = no-op). UV_NATIVE_TLS makes uv use the system trust store.
# Runtime is offline, so no production impact.
COPY certs/ /usr/local/share/ca-certificates/medmcp-extra/
RUN update-ca-certificates
ENV UV_NATIVE_TLS=1

WORKDIR /app

# Frozen install from the committed lock (build-time network; runtime offline).
# Dependencies only, before the source is copied, so this multi-gigabyte layer's
# cache key is pyproject.toml + uv.lock and a code change does not reinstall torch.
COPY pyproject.toml uv.lock README.md LICENSE ./
# --extra smauglab: SmaugLab (GPL-3.0) augmentations for training; the
# package itself keeps it optional. Both syncs need the flag, or the second one
# uninstalls it again.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra smauglab \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.a' -delete

# Import the nnU-Net modules the runners use, so a dependency that breaks on one
# architecture fails the build rather than the first tool call. Importing
# matplotlib (nnU-Net's progress plot) also builds its font cache now instead of on
# the first offline run.
RUN /app/.venv/bin/python -c \
    "import nnunetv2.run.run_training, nnunetv2.inference.predict_from_raw_data, \
nnunetv2.experiment_planning.plan_and_preprocess_entrypoints, \
nnunetv2.model_sharing.model_export, matplotlib.pyplot, SimpleITK, \
smauglab.trainers.nnUNetTrainerDAExt"

# The source, and the project itself, last: everything above depends only on the lock.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra smauglab \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} +

ENV PATH=/app/.venv/bin:$PATH \
    UV_NO_SYNC=1 \
    MPLBACKEND=Agg

# tini reaps processes and forwards signals; stdio passes through.
#
# The MCP server is the default COMMAND rather than part of the ENTRYPOINT so the
# same image can run the standalone training job too:
#   docker run ... <image>                                 -> stdio MCP server (what the core runs)
#   docker run ... <image> medmcp-nnunet-job train --dataset 4 --configuration 2d --fold 0
#   docker run ... <image> medmcp-nnunet-job call start_training '{"dataset": 4}'   (what a core with jobs runs)
# Everything in a container ends when its main process exits; the core runs the
# server with `docker run --rm -i` and removes the container when it is idle, so a
# training started inside the MCP server's container lives only while the stack is
# being called. A core that runs stack jobs starts the training in a container of
# its own instead (the "job" entry of the label above).
ENTRYPOINT ["tini", "--"]
CMD ["medmcp-nnunet"]
