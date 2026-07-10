"""Flask web UI for the model-regression-detection system.

A single-process Flask app that exposes the classifier feature as a
demo surface. The point is to give a non-engineer (a recruiter, a
PM, an interviewer) a way to interact with the system in a browser
without cloning the repo or reading the code.

Routes:
  GET  /                    landing page with the classifier form
  POST /classify            classify a pasted email
  GET  /cases               browse the 75-case golden dataset
  GET  /cases/<id>          inspect a single case
  GET  /runs                list run records on disk
  GET  /runs/<timestamp>    show a run record (raw JSON or summary)
  GET  /diff                diff two runs, default latest
  GET  /report              show the latest HTML report inline
  GET  /drift               show the rolling drift signal

The app is read-only except for `/classify` (which calls Gemini
and logs to stdout). It does not write run records, post to
Slack, or modify any files in runs/ or data/.

Why Flask, not FastAPI: the app is small (~5 routes), single-page,
and the HTML is server-rendered Jinja. The async advantage of
FastAPI doesn't apply; the OpenAPI docs are a non-goal because
the demo surface is a browser, not an API consumer.
"""
