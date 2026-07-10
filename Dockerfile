# syntax=docker/dockerfile:1.7
#
# Container image for the model-regression-detection eval pipeline.
#
# This image is a one-shot job runner, not a server. The default
# command runs `python -m eval.run_eval` against the v1 baseline.
# Override the command to run other entry points (drift, alert, etc.)
# or to use --skip-eval to reuse a committed run record.
#
# Why a multi-stage build? The full Python SDK + numpy + pyyaml is
# ~250MB. By installing into a builder stage and copying only the
# site-packages into a slim runtime stage, the final image lands
# around 180MB. That's small enough for CI but not so small that we
# have to use alpine (alpine's musl libc breaks numpy wheels).
#
# Why python:3.12-slim and not -alpine? Same reason: numpy, pandas
# (if added later), and the google-genai SDK all ship manylinux
# wheels; they don't ship musllinux wheels. Alpine would force a
# source build of numpy, which adds 5+ minutes to the build.

# ---- builder stage -------------------------------------------------------
FROM python:3.12-slim AS builder

# Install build deps for any wheels that need compiling. We can drop
# this layer in the runtime stage because the site-packages are
# already built.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

# Create a venv inside the builder. Copying a venv is the standard
# pattern for slim Python images - it avoids polluting /usr/local and
# makes the copy step explicit.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Cache the dependency install as a separate layer. We copy
# requirements files first, install, then copy the rest. This means
# a code change doesn't re-run pip install unless requirements
# changed.
WORKDIR /build
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-dev.txt

COPY classifier.py ./
COPY eval/ ./eval/
COPY data/ ./data/
COPY prompts/ ./prompts/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY README.md ./

# ---- runtime stage -------------------------------------------------------
FROM python:3.12-slim AS runtime

# OCI labels. Useful when this image is in a registry.
LABEL org.opencontainers.image.title="model-regression-detection"
LABEL org.opencontainers.image.description="Eval pipeline + regression detector for the email classifier feature."
LABEL org.opencontainers.image.source="https://github.com/Sujay1709/Model-Regression-Detection-System"

# Run as a non-root user. The eval pipeline writes to /app/runs/, so
# we need to chown that directory. Using a fixed UID (10001) makes
# this work on clusters that map UIDs.
RUN groupadd --system --gid 10001 evaluser \
 && useradd  --system --uid 10001 --gid evaluser --create-home --shell /bin/bash evaluser

# Copy the built venv from the builder.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy the project tree. .dockerignore keeps the secrets, the venv,
# and prior run records out of the image.
COPY --chown=evaluser:evaluser classifier.py ./
COPY --chown=evaluser:evaluser eval/ ./eval/
COPY --chown=evaluser:evaluser data/ ./data/
COPY --chown=evaluser:evaluser prompts/ ./prompts/
COPY --chown=evaluser:evaluser scripts/ ./scripts/
COPY --chown=evaluser:evaluser tests/ ./tests/
COPY --chown=evaluser:evaluser README.md ./

# Pre-create the runs/ directory and chown it. The orchestrator writes
# new run records here on every invocation.
RUN mkdir -p /app/runs && chown evaluser:evaluser /app/runs

USER evaluser

# Default command: run the eval. Override with `docker run ... <args>`
# or a custom command in docker-compose. The orchestrator reads the
# env vars below.
ENTRYPOINT ["python", "-m", "eval.run_eval"]
CMD [
  "--prompt", "v3",
  "--model", "gemini-2.5-flash",
  "--dataset", "data/golden_dataset_v0.2.0.json",
  "--baseline", "runs/BASELINE_v1_2026-07-07.json",
  "--no-alert"
]

# Environment variable contract:
#
#   GEMINI_API_KEY       required  Google Gemini API key
#   SLACK_WEBHOOK_URL    optional  Slack incoming webhook for alerts
#   DRIFT_LOG_PATH       optional  override eval/drift_log.json path
#   THRESHOLDS_PATH      optional  override eval/thresholds.yaml path
#   BASELINE_RUN         optional  override the default baseline run
#                                  record filename
#
# The defaults assume the repo is mounted at /app and the baseline
# is committed at runs/BASELINE_v1_2026-07-07.json. For CI, pass
# GEMINI_API_KEY and (optionally) SLACK_WEBHOOK_URL via `--env-file`
# or `docker run -e KEY=...`.
