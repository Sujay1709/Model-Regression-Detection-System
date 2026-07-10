# Convenience targets for the eval pipeline.
#
# These are thin wrappers around the actual commands. The intent is
# that a new teammate can run `make test`, `make eval`, `make
# report`, and `make drift` without knowing which module does what.
# For anything more advanced (custom thresholds, custom dataset, CI
# integration) the README has the long-form instructions.
#
# Phony targets because every target is a recipe, not a file.
.PHONY: help install test eval report report-dry-run dashboard webui webui-prod chat clean

PYTHON := .venv/bin/python
PROMPT ?= v3
MODEL  ?= gemini-2.5-flash
DATASET ?= data/golden_dataset_v0.2.0.json
BASELINE ?= runs/BASELINE_v1_2026-07-07.json

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	    awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Create venv and install deps
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -r requirements-dev.txt
	@echo "venv ready. activate with: source .venv/bin/activate"

test:  ## Run the offline test suite
	$(PYTHON) -m pytest tests/ -v

eval:  ## Run the full eval pipeline (eval + diff + report + alert + drift)
	$(PYTHON) -m eval.run_eval \
	    --prompt $(PROMPT) --model $(MODEL) \
	    --dataset $(DATASET) --baseline $(BASELINE)

report:  ## Render an HTML report from a baseline + candidate pair
	@if [ -z "$(CANDIDATE)" ]; then \
	    echo "usage: make report BASELINE=runs/X.json CANDIDATE=runs/Y.json"; exit 1; \
	fi
	$(PYTHON) -c "import sys; sys.path.insert(0, '.'); from eval.run_eval import main; sys.exit(main(['--skip-eval', '--prompt', '$(PROMPT)', '--baseline', '$(BASELINE)', '--no-alert']))"

report-dry-run:  ## Preview the Slack alert as JSON without sending
	$(PYTHON) -m eval.alert \
	    --baseline $(BASELINE) --candidate $(CANDIDATE) \
	    --report runs/REPORT_v1_vs_v3.html --dry-run

drift:  ## Check the rolling-N-run drift signal
	$(PYTHON) -m eval.drift

dashboard:  ## Launch the Streamlit dashboard on localhost:8501
	$(PYTHON) -m streamlit run dashboard/app.py --server.port 8501

webui:  ## Launch the Flask web UI on http://localhost:5000 (dev server)
	@echo "Serving model-regression-detection web UI on http://localhost:5000"
	@echo "(set PORT to override; e.g. PORT=8000 make webui)"
	$(PYTHON) -m webui

webui-prod:  ## Launch the web UI with gunicorn (production-like)
	@echo "Serving model-regression-detection web UI with gunicorn"
	@echo "(set PORT to override; default is 10000 to match Render)"
	$(PYTHON) -m gunicorn --bind 0.0.0.0:$${PORT:-10000} --workers 1 --timeout 60 webui.app:create_app\(\)

chat:  ## Ask the eval system a question (CLI chatbot, e.g. 'make chat ARGS="compare v1 and v3"')
	$(PYTHON) -m chatbot $(ARGS)

clean:  ## Remove Python caches and prior run records
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov
	rm -f runs/REPORT_*.html
	@echo "cleaned. committed run records in runs/ are preserved."
