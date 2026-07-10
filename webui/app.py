"""Flask app factory and routes for the model-regression-detection
web UI.

This is the demo surface for the project. The same code paths are
exercised by the CLI (eval/runner.py) and the orchestrator
(eval/run_eval.py); the web UI is a thin read+call layer on top
of `classifier.classify_email`, `data.dataset.load_dataset`, and
the eval/regression/drift modules.

The app does not own a database. Run records live in runs/, the
golden dataset lives in data/, and the drift log lives in
eval/drift_log.json. The web UI is a window onto those files; it
never writes to them. The only outbound side effect is
`classify_email`, which calls the Gemini API.
"""

from __future__ import annotations

import html
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Try to import Flask. If it's not installed, fail with a clean
# error message. The web UI is optional; the eval pipeline and CI
# do not require it.
try:
    from flask import Flask, abort, jsonify, render_template, request  # type: ignore
except ImportError as exc:  # pragma: no cover
    sys.stderr.write(
        "flask is not installed. Run: pip install -r requirements-webui.txt\n"
        f"Original error: {exc}\n"
    )
    raise SystemExit(1)

from classifier import classify_email, load_prompt  # noqa: E402
from data.dataset import load_dataset  # noqa: E402


DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset_v0.2.0.json"
DEFAULT_MODEL = os.environ.get("EVAL_MODEL", "gemini-2.5-flash")
PASS_THRESHOLD = 0.75


# ----------------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------------

def create_app(*, dataset_path: Path | None = None) -> Flask:
    """Build the Flask app. The dataset path is parameterized for
    tests; in production it's the committed v0.2.0 file.
    """
    app = Flask(__name__)
    app.config["DATASET_PATH"] = str(dataset_path or DEFAULT_DATASET_PATH)
    app.config["MODEL"] = DEFAULT_MODEL
    # Load the dataset once at startup. It's small (~40KB), the load
    # validates it, and we don't want a slow first request.
    try:
        app.config["DATASET"] = load_dataset(app.config["DATASET_PATH"])
    except Exception:
        app.config["DATASET"] = None

    _register_routes(app)
    return app


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------

def _register_routes(app: Flask) -> None:
    @app.route("/")
    def index() -> Any:
        return render_template("index.html", model=app.config["MODEL"])

    @app.route("/classify", methods=["POST"])
    def classify() -> Any:
        email = (request.form.get("email") or "").strip()
        prompt_version = request.form.get("prompt_version", "v3")
        if not email:
            return render_template(
                "index.html", error="Paste an email first.",
                model=app.config["MODEL"],
            ), 400
        try:
            prompt = load_prompt(prompt_version)
        except FileNotFoundError as exc:
            return render_template(
                "index.html", error=str(exc),
                model=app.config["MODEL"],
            ), 400
        try:
            result = classify_email(
                email, prompt, model=app.config["MODEL"],
            )
        except Exception as exc:
            return render_template(
                "index.html",
                error=f"Classifier failed: {exc}",
                email=email, prompt_version=prompt_version,
                model=app.config["MODEL"],
            ), 500
        return render_template(
            "classify.html",
            email=email, prompt_version=prompt_version,
            category=result.category, summary=result.summary,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            model=app.config["MODEL"],
        )

    @app.route("/cases")
    def cases() -> Any:
        ds = app.config["DATASET"]
        if ds is None:
            abort(500, description="Dataset failed to load at startup.")
        cats = Counter(c.expected_category for c in ds.cases)
        diffs = Counter(c.expected_difficulty for c in ds.cases)
        return render_template(
            "cases.html", cases=ds.cases,
            n_cases=len(ds.cases), version=ds.version,
            category_breakdown=dict(cats),
            difficulty_breakdown=dict(diffs),
        )

    @app.route("/cases/<case_id>")
    def case_detail(case_id: str) -> Any:
        ds = app.config["DATASET"]
        if ds is None:
            abort(500)
        c = next((x for x in ds.cases if x.id == case_id), None)
        if c is None:
            abort(404, description=f"Case {case_id!r} not found.")
        return render_template("case_detail.html", case=c)

    @app.route("/runs")
    def runs() -> Any:
        from dashboard import data_loader  # reuse the dashboard's loader
        records = data_loader.list_runs()
        return render_template("runs.html", records=records)

    @app.route("/diff")
    def diff_view() -> Any:
        from dashboard import data_loader
        from eval.regression import compare_runs, Thresholds
        records = data_loader.list_runs()
        if len(records) < 2:
            return render_template(
                "diff.html", error="Need at least two run records to diff.",
                records=records,
            ), 200
        # Default: v1 baseline vs the most recent run.
        baseline_default = next(
            (i for i, r in enumerate(records)
             if r.prompt_version == "v1" and r.path.name.startswith("BASELINE")),
            0,
        )
        candidate_default = len(records) - 1
        baseline = records[baseline_default]
        candidate = records[candidate_default]
        report = compare_runs(
            data_loader.get_run(baseline.path),
            data_loader.get_run(candidate.path),
            baseline_path=str(baseline.path),
            candidate_path=str(candidate.path),
            thresholds=Thresholds.load(),
        )
        return render_template(
            "diff.html",
            baseline=baseline, candidate=candidate,
            report=report.to_dict(),
            records=records,
        )

    @app.route("/drift")
    def drift_view() -> Any:
        from eval.drift import detect_drift, list_drift_log, Thresholds
        log = list_drift_log()
        d = detect_drift(thresholds=Thresholds.load())
        return render_template(
            "drift.html", log=log, drift=d.to_dict(),
        )

    @app.route("/report")
    def report_view() -> Any:
        # Inline the most recent HTML report. We embed it as a
        # string rather than <iframe src> so the report renders
        # even on a static demo deployment.
        from dashboard import data_loader
        records = data_loader.list_runs()
        if not records:
            return render_template("report.html", error="No run records.")
        reports = sorted((PROJECT_ROOT / "runs").glob("REPORT_*.html"))
        if not reports:
            return render_template(
                "report.html",
                error="Run `make eval` to generate the first HTML report.",
            )
        latest = reports[-1]
        return render_template(
            "report.html", report_path=str(latest.relative_to(PROJECT_ROOT)),
        )

    @app.route("/chat")
    def chat_page() -> Any:
        # The chat UI shell. The actual Q&A goes through POST /chat.
        return render_template("chat.html")

    @app.route("/chat", methods=["POST"])
    def chat_query() -> Any:
        # The chatbot entry point. We accept a JSON body with
        # {question: str}; the chatbot module returns a string
        # answer.
        from chatbot import answer
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or request.form.get("question") or "").strip()
        if not question:
            return jsonify({"error": "empty question"}), 400
        try:
            result = answer(question)
        except Exception as exc:
            return jsonify({"error": f"chatbot failed: {exc}"}), 500
        return jsonify(result)

    @app.route("/healthz")
    def healthz() -> Any:
        # Used by the deploy platform to know the app is up.
        return jsonify({"status": "ok", "model": app.config["MODEL"]})
