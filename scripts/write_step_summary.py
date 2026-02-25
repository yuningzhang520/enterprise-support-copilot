#!/usr/bin/env python3
"""
Write a per-run GitHub Actions Step Summary from pipeline JSON output.

Reads /tmp/pipeline_out.json (captured via `tee` in the workflow step).
Writes a formatted markdown table to $GITHUB_STEP_SUMMARY.

Works for both propose and execute stage outputs.
"""

import json
import os
import sys
from pathlib import Path


def _row(label: str, value: object) -> str:
    return f"| {label} | `{value}` |"


def _tiers_display(tiers: list) -> str:
    if not tiers:
        return "public"
    has_restricted = "restricted" in tiers
    display = ", ".join(sorted(set(tiers)))
    return f"{display} ⚠️ restricted" if has_restricted else display


def _result_icon(result: str) -> str:
    icons = {
        "propose_only": "⏳ pending approval",
        "propose_and_execute": "✅ auto-executed (L1)",
        "success": "✅ approved & executed",
        "rejected_employee_approval": "🚫 rejected — employee cannot approve",
        "rejected_l2_requires_it_admin": "🚫 rejected — requires IT Admin",
        "rejected_l1_requires_engineer_or_admin": "🚫 rejected — insufficient role",
        "approver_not_in_directory": "🚫 approver not in directory",
        "already_executed_noop": "ℹ️ already executed (no-op)",
        "author_unresolved": "❓ author unresolved",
        "l1_noop": "ℹ️ L1 — no further action",
        "error": "💥 error",
    }
    return icons.get(result, result)


def summarize_propose(data: dict) -> list[str]:
    triage = data.get("triage") or {}
    debug = data.get("debug") or {}
    struct = data.get("proposed_actions_struct") or {}
    tiers = list(debug.get("allowed_tiers") or [])
    result = struct.get("execution_result") or (
        "propose_only" if struct.get("needs_approval") else "propose_and_execute"
    )

    lines = [
        "## Helpdesk Bot — Propose Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        _row("Requester role", debug.get("role") or "Unknown"),
        _row("Triage category", triage.get("category") or "—"),
        _row("Priority", triage.get("priority") or "—"),
        _row("ACL tiers accessed", _tiers_display(tiers)),
        _row("Retriever", debug.get("effective_retriever") or debug.get("retriever_type") or "keyword"),
        _row("LLM intermediate", "✓" if debug.get("llm_intermediate_used") else "✗ (deterministic)"),
        _row("Retrieval confidence", f"{data.get('retrieval_confidence', 0):.3f}"),
        _row("Execution result", _result_icon(result)),
        "",
    ]

    citations = data.get("citations") or []
    if citations:
        lines += [
            "**Top citations:**",
            "",
            "| # | Document | Tier |",
            "|---|---|---|",
        ]
        for i, c in enumerate(citations[:5], 1):
            doc = (c.get("doc") or c.get("doc_path") or "").split("/")[-1]
            tier = c.get("tier") or "public"
            lines.append(f"| {i} | `{doc}` | {tier} |")
        lines.append("")

    return lines


def summarize_execute(data: dict) -> list[str]:
    ex = data.get("execution") or {}
    result = ex.get("execution_result") or "unknown"
    actions = ex.get("executed_actions") or []

    lines = [
        "## Helpdesk Bot — Execute Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        _row("Approval status", ex.get("approval_status") or "—"),
        _row("Approved by", ex.get("approval_actor_login") or "—"),
        _row("Approver role", ex.get("approval_actor_role") or "—"),
        _row("Actions executed", ", ".join(actions) if actions else "none"),
        _row("Execution result", _result_icon(result)),
        "",
    ]
    return lines


def main() -> int:
    input_path = Path(os.environ.get("PIPELINE_OUT", "/tmp/pipeline_out.json"))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")

    if not input_path.exists():
        print(f"[write_step_summary] input not found: {input_path}", file=sys.stderr)
        return 0  # non-fatal

    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[write_step_summary] failed to parse JSON: {e}", file=sys.stderr)
        return 0

    if "execution" in data:
        lines = summarize_execute(data)
    elif "triage" in data or "debug" in data:
        lines = summarize_propose(data)
    else:
        lines = ["## Helpdesk Bot — Run Summary", "", "No structured output captured."]

    md = "\n".join(lines) + "\n"

    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(md)
    else:
        # Local fallback: print to stdout
        print(md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
