"""Slack alerting for the regression detector.

Posts a structured message to a Slack incoming webhook. The message is
designed for an on-call reader: severity badge, verdict, headline
numbers, the cases that flipped, and a link to the HTML report.

Three modes:
  * post_slack_alert(...) - the main entry point; takes a report and
    posts the message. No-op if the env var is missing (so the
    detector is safe to run locally without a webhook configured).
  * format_slack_message(...) - render the message blocks as a dict,
    testable without network access.
  * The CLI: python -m eval.alert --report <html report path> --webhook ...

Why use Slack Block Kit? It renders structured fields in a way that
plain text can't - severity badges, headline deltas, and a link to
the report all live in their own visual slot. Plain text would lose
the severity tier, which is the most important piece of information
for the on-call.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.regression import RegressionReport  # noqa: E402


SEVERITY_EMOJI = {
    "ok": ":white_check_mark:",
    "warning": ":warning:",
    "critical": ":rotating_light:",
}
SEVERITY_COLOR = {
    "ok": "#2e7d32",
    "warning": "#ef6c00",
    "critical": "#c62828",
}


@dataclass
class SlackPostResult:
    ok: bool
    http_status: int
    response_body: str
    error: str | None = None


def _format_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _format_delta(x: float, label: str = "") -> str:
    return f"{label}{x:+.3f}" if abs(x) < 1.0 else f"{label}{x:+.0f}"


def format_slack_message(
    report: RegressionReport,
    *,
    report_url: str | None = None,
) -> dict[str, Any]:
    """Build the Slack Block Kit payload for a RegressionReport.

    The payload has a header, a context line with run metadata, two
    section blocks (one for headline numbers, one for flips), and a
    footer with a link to the HTML report. The blocks layout is the
    minimum that surfaces the severity tier and the headline deltas
    without scrolling.
    """
    sev = report.overall_severity
    emoji = SEVERITY_EMOJI.get(sev, ":grey_question:")
    color = SEVERITY_COLOR.get(sev, "#757575")
    title = (
        f"{emoji} Regression detector: {sev.upper()} — "
        f"{report.candidate_label} vs {report.baseline_label}"
    )

    # Headline numbers as Slack fields. Slack expects a 2x2 grid; we
    # build a list of {title, value, short} dicts.
    a = report.aggregate.deltas
    fields: list[dict[str, Any]] = [
        {
            "title": "category accuracy",
            "value": f"{_format_pct(report.aggregate.candidate['category_accuracy'])} "
                     f"({_format_delta(a['category_accuracy'])})",
            "short": True,
        },
        {
            "title": "macro F1",
            "value": f"{_format_pct(report.aggregate.candidate['macro_f1'])} "
                     f"({_format_delta(a['macro_f1'])})",
            "short": True,
        },
        {
            "title": "summary similarity",
            "value": f"{_format_pct(report.aggregate.candidate['mean_summary_similarity'])} "
                     f"({_format_delta(a['mean_summary_similarity'])})",
            "short": True,
        },
        {
            "title": "case flips",
            "value": f"pass->fail: {report.flips.n_pass_to_fail}  "
                     f"fail->pass: {report.flips.n_fail_to_pass}",
            "short": True,
        },
    ]
    if report.latency is not None:
        fields.append({
            "title": "p95 latency",
            "value": f"{report.latency.candidate_p95_ms:.0f}ms "
                     f"(x{report.latency.p95_ratio:.2f})",
            "short": True,
        })
        fields.append({
            "title": "total tokens",
            "value": f"{report.latency.candidate_total_tokens} "
                     f"(x{report.latency.token_ratio:.2f})",
            "short": True,
        })

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": title[:150]},
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"*baseline:* `{report.baseline_path}`  "
                        f"*candidate:* `{report.candidate_path}`  "
                        f"*n_cases:* {report.n_cases}"
                    ),
                },
            ],
        },
        {"type": "section", "fields": fields},
    ]

    # Regressed-cases block: list up to 10 flip ids.
    if report.flips.pass_to_fail:
        flip_lines = []
        for cid in report.flips.pass_to_fail[:10]:
            flip_lines.append(f"• `{cid}`")
        if len(report.flips.pass_to_fail) > 10:
            flip_lines.append(
                f"_...and {len(report.flips.pass_to_fail) - 10} more_"
            )
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "*Regressed cases (pass → fail):*\n" + "\n".join(flip_lines),
            },
        })

    # Reasons block
    reasons = (
        report.aggregate.reasons
        + report.slices.reasons
        + report.flips.reasons
        + (report.latency.reasons if report.latency else [])
    )
    if reasons:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "*Why:*\n" + "\n".join(f"• {r}" for r in reasons[:8]),
            },
        })

    # Link to the full report
    if report_url:
        blocks.append({
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "View full report"},
                    "url": report_url,
                },
            ],
        })

    return {
        # The color bar on the left of the Slack message.
        "attachments": [{"color": color, "blocks": blocks}],
    }


def post_slack_alert(
    report: RegressionReport,
    *,
    webhook_url: str | None = None,
    report_url: str | None = None,
    timeout: float = 10.0,
) -> SlackPostResult:
    """Post a structured message to a Slack incoming webhook.

    The webhook URL can be passed explicitly or read from the
    SLACK_WEBHOOK_URL environment variable. If neither is set, this
    is a no-op that returns ok=False with a clear error message -
    the detector is safe to run locally without a webhook configured.
    """
    url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        return SlackPostResult(
            ok=False, http_status=0, response_body="",
            error="SLACK_WEBHOOK_URL not set; skipping alert.",
        )
    payload = format_slack_message(report, report_url=report_url)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec - URL is operator-provided
            return SlackPostResult(
                ok=True,
                http_status=resp.status,
                response_body=resp.read().decode("utf-8", errors="replace"),
            )
    except urllib.error.HTTPError as exc:
        return SlackPostResult(
            ok=False, http_status=exc.code,
            response_body=exc.read().decode("utf-8", errors="replace"),
            error=f"HTTP {exc.code}: {exc.reason}",
        )
    except urllib.error.URLError as exc:
        return SlackPostResult(
            ok=False, http_status=0, response_body="",
            error=f"URL error: {exc.reason}",
        )


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Post a regression report to a Slack incoming webhook."
    )
    ap.add_argument("--report", required=True,
                    help="path to the HTML report (for the link in the message)")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--webhook", default=None,
                    help="Slack webhook URL (overrides SLACK_WEBHOOK_URL env)")
    ap.add_argument("--report-url", default=None,
                    help="public URL to the HTML report (defaults to the file path)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the message payload as JSON instead of posting")
    args = ap.parse_args(argv)

    from eval.regression import compare_runs, Thresholds
    with open(args.baseline, "r", encoding="utf-8") as f:
        b = json.load(f)
    with open(args.candidate, "r", encoding="utf-8") as f:
        c = json.load(f)
    report = compare_runs(
        b, c,
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        thresholds=Thresholds.load(),
    )

    if args.dry_run:
        print(json.dumps(format_slack_message(
            report, report_url=args.report_url or args.report
        ), indent=2))
        return 0

    result = post_slack_alert(
        report,
        webhook_url=args.webhook,
        report_url=args.report_url or args.report,
    )
    if result.ok:
        print(f"posted: HTTP {result.http_status}")
        return 0
    print(f"failed: {result.error}", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
