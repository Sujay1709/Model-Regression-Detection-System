"""Smoke tests for the Flask web UI.

These tests don't require Flask to be installed at test time - we
mark the webui module's import as expected to fail when Flask is
missing. The test runner skips the webui tests gracefully.
"""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Try to import the webui app factory. If Flask is missing, skip
# the whole module - the web UI is optional, like the dashboard.
WEBUI_AVAILABLE = False
WEBUI_ERROR = None
try:
    from webui.app import create_app  # noqa: E402
    WEBUI_AVAILABLE = True
except (ImportError, SystemExit) as exc:
    # webui/app.py raises SystemExit when flask is missing; the
    # import of create_app therefore propagates SystemExit, not
    # ImportError. Catch both.
    WEBUI_ERROR = exc


@unittest.skipUnless(WEBUI_AVAILABLE, f"webui unavailable: {WEBUI_ERROR if not WEBUI_AVAILABLE else ''}")
class WebUIRoutes(unittest.TestCase):
    """Smoke-test the Flask routes using the test client."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_index_returns_200(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        # The classifier form is on the landing page.
        self.assertIn(b"Classify", r.data)

    def test_healthz(self) -> None:
        r = self.client.get("/healthz")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["status"], "ok")

    def test_cases_lists_all_75(self) -> None:
        r = self.client.get("/cases")
        self.assertEqual(r.status_code, 200)
        # The page should mention 75 cases somewhere.
        self.assertIn(b"75", r.data)

    def test_case_detail_found(self) -> None:
        r = self.client.get("/cases/CASE-0001")
        self.assertEqual(r.status_code, 200)

    def test_case_detail_not_found(self) -> None:
        r = self.client.get("/cases/CASE-9999")
        self.assertEqual(r.status_code, 404)

    def test_runs_page(self) -> None:
        r = self.client.get("/runs")
        self.assertEqual(r.status_code, 200)

    def test_drift_page(self) -> None:
        r = self.client.get("/drift")
        self.assertEqual(r.status_code, 200)

    def test_diff_page(self) -> None:
        r = self.client.get("/diff")
        self.assertEqual(r.status_code, 200)

    def test_chat_page(self) -> None:
        r = self.client.get("/chat")
        self.assertEqual(r.status_code, 200)

    def test_chat_endpoint_empty_question(self) -> None:
        r = self.client.post("/chat", json={"question": ""})
        self.assertEqual(r.status_code, 400)

    def test_chat_endpoint_with_question(self) -> None:
        r = self.client.post("/chat", json={"question": "latest run"})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("answer", data)
        self.assertEqual(data["tool"], "get_latest_run")

    def test_chat_endpoint_unknown_question(self) -> None:
        r = self.client.post("/chat", json={"question": "what is the meaning of life?"})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        # The router should return a helpful "couldn't match" answer.
        self.assertIsNone(data["tool"])
        self.assertIn("couldn't match", data["answer"])


@unittest.skipUnless(WEBUI_AVAILABLE, "webui unavailable")
class WebUIRendering(unittest.TestCase):
    """Test the template rendering with realistic data."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_classify_form_submission_renders(self) -> None:
        # Note: this calls the real classify endpoint which would
        # call Gemini. We don't want to spend API calls in tests,
        # so we only test that the form action exists on the
        # landing page, not that it works.
        r = self.client.get("/")
        self.assertIn(b'action="/classify"', r.data)

    def test_static_css_served(self) -> None:
        r = self.client.get("/static/style.css")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"body", r.data)
