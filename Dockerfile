# syntax=docker/dockerfile:1.7
#
# Container image for the model-regression-detection system.
#
# Two targets, one Dockerfile:
#
#   docker build -t mrd:eval .                        (default)
#       One-shot job runner. Default command runs
#       `python -m eval.run_eval` against the v1 baseline.
#       Override with `docker run ... <args>` for any other
#       entry point (drift, alert, report).
#
#   docker build --build-arg TARGET=webui -t mrd:webui .
#       Long-running Flask app served by gunicorn. The web UI is
#       the demo surface for the project: it lets a non-engineer
#       classify emails and browse the eval system in a browser.
#
# Why a multi-stage build? The full Python SDK + numpy + pyyaml is
# ~250MB. By installing into a builder stage and copying only the
# site-packages into a slim runtime stage, the eval image lands
# around 180MB; the webui image is ~220MB with flask + gunicorn.
# Both are small enough for free-tier PaaS deploys.
#
# Why python:3.12-slim and not -alpine? Same reason: numpy, pandas,
# and the google-genai SDK all ship manylinux wheels; they don't
# ship musllinux wheels. Alpine would force a source build of
# numpy, which adds 5+ minutes to the build.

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
COPY requirements.txt requirements-dev.txt requirements-webui.txt requirements-dashboard.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-dev.txt \
 && pip install --no-cache-dir -r requirements-webui.txt \
 && pip install --no-cache-dir -r requirements-dashboard.txt

COPY classifier.py ./
COPY eval/ ./eval/
COPY data/ ./data/
COPY prompts/ ./prompts/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY README.md ./
COPY webui/ ./webui/
COPY chatbot/ ./chatbot/
COPY dashboard/ ./dashboard/

# ---- runtime stage -------------------------------------------------------
FROM python:3.12-slim AS runtime

# OCI labels. Useful when this image is in a registry.
LABEL org.opencontainers.image.title="model-regression-detection"
LABEL org.opencontainers.image.description="Eval pipeline + regression detector + web UI for the email classifier feature."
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
# Web UI + chatbot + dashboard. All three are tiny and used by the
# webui target. The eval image carries them too, with no measurable
# cost, in case a debug session wants to spin up a UI against a
# committed run record.
COPY --chown=evaluser:evaluser webui/ ./webui/
COPY --chown=evaluser:evaluser chatbot/ ./chatbot/
COPY --chown=evaluser:evaluser dashboard/ ./dashboard/
COPY --chown=evaluser:evaluser requirements*.txt ./

# Pre-create the runs/ directory and chown it. The orchestrator writes
# new run records here on every invocation.
RUN mkdir -p /app/runs && chown evaluser:evaluser /app/runs

# Target-specific entrypoint script. We select the command at
# container-run time via the TARGET env var, which the build-arg
# bakes in. This keeps the Dockerfile to a single file while still
# supporting both targets cleanly.
ARG TARGET=eval
ENV TARGET=${TARGET}

# The entrypoint script is heredoc-copied so it doesn't need to
# live in the repo. The script picks the right command at run time.
COPY <<'EOF' /usr/local/bin/entrypoint.sh
#!/bin/sh
set -e
case "${TARGET:-eval}" in
  webui)
    exec gunicorn --bind "0.0.0.0:${PORT:-10000}" --workers 1 --timeout 60 "webui.app:create_app()"
    ;;
  eval|*)
    exec python -m eval.run_eval \
        --prompt v3 \
        --model gemini-2.5-flash \
        --dataset data/golden_dataset_v0.2.0.json \
        --baseline runs/BASELINE_v1_2026-07-07.json \
        --no-alert
    ;;
esac
EOF
RUN chmod +x /usr/local/bin/entrypoint.sh

USER evaluser

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# Environment variable contract:
#
#   GEMINI_API_KEY       required  Google Gemini API key
#   SLACK_WEBHOOK_URL    optional  Slack incoming webhook for alerts
#   DRIFT_LOG_PATH       optional  override eval/drift_log.json path
#   THRESHOLDS_PATH      optional  override eval/thresholds.yaml path
#   BASELINE_RUN         optional  override the default baseline run
#                                  record filename
#   PORT                 optional  web UI bind port (default 10000)
#   TARGET               set at build time: 'eval' (default) or 'webui'
#
# The defaults assume the repo is mounted at /app and the baseline
# is committed at runs/BASELINE_v1_2026-07-07.json. For CI, pass
# GEMINI_API_KEY and (optionally) SLACK_WEBHOOK_URL via `--env-file`
# or `docker run -e KEY=...`.
