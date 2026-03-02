"""Slack webhook notifications for the IT helpdesk copilot.

Two channels:
  #it-helpdesk-queue  – posted for every executed issue (all priorities).
  #it-helpdesk-urgent – posted for High/Critical issues only, and includes
                        IT Admin next steps derived from restricted runbooks.

Webhooks are read from env vars SLACK_WEBHOOK_QUEUE and SLACK_WEBHOOK_URGENT.
Both functions silently no-op when the corresponding URL is empty.
"""
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List

_PRIO_EMOJI: Dict[str, str] = {
    "critical": "🔴",
    "high": "🔴",
    "medium": "🟡",
    "low": "🟢",
}


def _post(webhook_url: str, text: str) -> None:
    data = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Slack webhook HTTP {exc.code}: {body}") from exc


def _labels_str(labels: List[str], priority: str) -> str:
    emoji = _PRIO_EMOJI.get(priority.lower(), "⚪")
    parts = []
    for lb in labels:
        if lb.startswith("prio:"):
            parts.append(f"prio: {emoji} {priority}")
        else:
            parts.append(lb)
    return "[" + " | ".join(parts) + "]" if parts else ""


def format_queue_message(
    *,
    title: str,
    labels: List[str],
    priority: str,
    requester_login: str,
    requester_role: str,
    request_summary: str,
    issue_url: str,
) -> str:
    """Plain queue notification (all executed issues)."""
    labels_line = _labels_str(labels, priority)
    requester = f"@{requester_login}" if requester_login and requester_login != "Unknown" else "Unknown"
    lines = [
        f"*{title}*",
        labels_line,
        f"*Requester:* {requester} _({requester_role})_",
        f"*Request:* {request_summary}",
        f"*Portal:* {issue_url}",
    ]
    return "\n".join(lines)


def format_urgent_message(
    *,
    title: str,
    labels: List[str],
    priority: str,
    requester_login: str,
    requester_role: str,
    request_summary: str,
    issue_url: str,
    summary_steps: List[Dict[str, Any]],
    source_map: Dict[str, Dict[str, str]],
) -> str:
    """Urgent notification with IT Admin next steps and sources."""
    labels_line = _labels_str(labels, priority)
    requester = f"@{requester_login}" if requester_login and requester_login != "Unknown" else "Unknown"
    lines = [
        f"*{title}*",
        labels_line,
        f"*Requester:* {requester} _({requester_role})_",
        f"*Request:* {request_summary}",
    ]

    valid_steps = [s for s in summary_steps[:5] if isinstance(s, dict) and (s.get("step") or "").strip()]
    if valid_steps:
        lines.append("")
        lines.append("*Next steps (IT Admin):*")
        for i, step in enumerate(valid_steps, 1):
            text = step["step"].strip()
            # Truncate at sentence boundary to avoid partial bullet lists in Slack
            if len(text) > 120:
                text = text[:117].rsplit(" ", 1)[0] + "..."
            source_ids = step.get("source_ids") or []
            cite = f" ({', '.join(sorted(source_ids))})" if source_ids else ""
            lines.append(f"{i}. {text}{cite}")

    if source_map:
        lines.append("")
        lines.append("*Sources:*")
        for sid, info in sorted(source_map.items()):
            tier = info.get("tier") or ""
            doc = info.get("doc_name") or ""
            heading = info.get("heading") or ""
            prefix = f"{tier}:" if tier else ""
            heading_part = f" ({heading})" if heading else ""
            lines.append(f"{sid} → {prefix}{doc}{heading_part}")

    lines.append("")
    lines.append(f"*Portal:* {issue_url}")
    return "\n".join(lines)


def notify_queue(webhook_url: str, **kwargs: Any) -> None:
    """Post a queue notification. No-ops if webhook_url is empty."""
    if not webhook_url:
        return
    _post(webhook_url, format_queue_message(**kwargs))


def notify_urgent(webhook_url: str, **kwargs: Any) -> None:
    """Post an urgent notification. No-ops if webhook_url is empty."""
    if not webhook_url:
        return
    _post(webhook_url, format_urgent_message(**kwargs))
