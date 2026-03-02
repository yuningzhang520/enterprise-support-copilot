"""
GitHub comment formatting and plan parsing.

Renders the propose-stage GitHub comment (header, decision, next steps, details block)
and parses previously posted plan comments during the execute stage.

Import hierarchy: triage <- corpus <- intermediate <- rendering <- run
"""
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .corpus import build_source_catalog
from .intermediate import CONF_ESCALATE_THRESHOLD
from .triage import TRIAGE_POLICY


def _parse_proposed_plan_struct_from_comment(body: str) -> Optional[Dict]:
    """
    Extract proposed_actions_struct from the fenced code block under
    '### Proposed actions (struct)' in a Proposed Plan comment.
    Accepts ```json, ```JSON, or plain ```; heading may have optional colon.
    Returns None if not found, parse fails, or required keys missing.
    """
    if not body:
        return None
    # Locate heading (optional colon, flexible whitespace)
    heading_re = re.compile(
        r"###\s*Proposed\s+actions\s+\(struct\)\s*:?\s*",
        re.IGNORECASE,
    )
    match = heading_re.search(body)
    if not match:
        return None
    after_heading = body[match.end():]
    # Find next fenced code block (```json, ```JSON, or ```)
    fence_re = re.compile(r"```\s*(?:json|JSON)?\s*\n([\s\S]*?)```", re.IGNORECASE)
    block = fence_re.search(after_heading)
    if not block:
        return None
    raw = block.group(1).strip()
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    required = ("risk_level", "needs_approval", "approval_role_required", "labels_to_add")
    if any(k not in parsed for k in required):
        return None
    # Normalize: approval_role_required must be string "IT Admin" (L2) or "N/A" (L1)
    role_req = parsed.get("approval_role_required")
    if not isinstance(role_req, str) or role_req not in ("IT Admin", "N/A"):
        return None
    # labels_to_add must be non-empty list of strings
    labels = parsed.get("labels_to_add")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        return None
    return parsed


def _plan_title(needs_approval: bool) -> str:
    return "Proposed Plan (PENDING APPROVAL)" if needs_approval else "Proposed Plan (TRIAGED)"


def _extract_request_summary(issue_text_normalized: str, fallback: str) -> Dict[str, str]:
    """
    Best-effort parse of issue body (e.g. GitHub form with ### Access request details).
    Returns dict with: request (short one-liner <=160 chars), and optionally reason, duration.
    When "### Access request details" exists, parses key-value lines (Resource path/name, Access level needed,
    Business justification, Duration) to build Request and Reason. Otherwise falls back to heuristic scan.
    Requester and Duration behavior unchanged; header matched case-insensitively.
    """
    out: Dict[str, str] = {}
    text = (issue_text_normalized or "").strip()
    if not text:
        out["request"] = fallback[:160] + ("..." if len(fallback) > 160 else "")
        return out

    scan = text
    access_header = re.compile(
        r"^###\s*Access\s+request\s+details\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = access_header.search(text)
    if match:
        after = text[match.end():]
        lines = after.splitlines()[:25]
        scan_section = "\n".join(lines)

        # Parse only recognized Key: Value lines in this section (do not use Resource type or others)
        recognized_keys = ("resource path/name", "access level needed", "business justification", "duration")
        kv: Dict[str, str] = {}
        for line in scan_section.splitlines():
            line_stripped = line.strip()
            if ":" in line_stripped:
                key, _, value = line_stripped.partition(":")
                key_clean = key.strip().lower()
                value_clean = value.strip()
                if key_clean in recognized_keys and value_clean:
                    kv[key_clean] = value_clean

        resource_path = kv.get("resource path/name", "")
        access_level_raw = kv.get("access level needed", "").strip()
        access_level = access_level_raw.capitalize() if access_level_raw else ""
        business_justification = (kv.get("business justification") or "").strip()

        # Extract drive and folder from Resource path/name; prefer quoted values
        drive, folder = "", ""
        if resource_path:
            # Shared Drive "X" and folder "Y" (or similar)
            drive_m = re.search(r"shared\s+drive\s*[\"']([^\"']+)[\"']", resource_path, re.I)
            if drive_m:
                drive = drive_m.group(1).strip()
            folder_m = re.search(r"folder\s*[\"']([^\"']+)[\"']", resource_path, re.I)
            if folder_m:
                folder = folder_m.group(1).strip()
            if not drive and not folder:
                # Fallback: first two quoted strings as drive, folder
                quoted = re.findall(r"[\"']([^\"']+)[\"']", resource_path)
                if quoted:
                    drive = quoted[0].strip()
                if len(quoted) > 1:
                    folder = quoted[1].strip()

        # Build Request from drive, folder, access (exact formats; no other line becomes Request)
        if drive or folder:
            if access_level and drive and folder:
                request_one = f"{access_level} access to `{folder}` in shared drive `{drive}`"
            elif access_level and drive:
                request_one = f"{access_level} access to shared drive `{drive}`"
            elif drive and folder:
                request_one = f"Access to `{folder}` in shared drive `{drive}`"
            elif drive:
                request_one = f"Access to shared drive `{drive}`"
            else:
                request_one = f"Access to `{folder}`" if folder else fallback[:160]
        else:
            request_one = fallback[:160]

        out["request"] = request_one[:160] + ("..." if len(request_one) > 160 else "")

        # Reason: Business justification only (truncate 120); append (urgent) if Urgency is High/Critical
        if business_justification:
            reason = business_justification[:120].rstrip()
            urgency_m = re.search(r"###\s*Urgency\s*:?\s*\n", text, re.IGNORECASE)
            if urgency_m:
                urgency_block = text[urgency_m.end(): urgency_m.end() + 300]
                if re.search(r"\b(high|critical)\b", urgency_block, re.I):
                    reason = reason + " (urgent)" if len(reason) + 9 <= 120 else reason[:111].rstrip() + " (urgent)"
            out["reason"] = reason

        # Duration: unchanged behavior (regex from section text)
        dur_match = re.search(r"\b(\d+)\s*(day|days|week|weeks|month|months)\b", scan_section, re.I)
        if dur_match:
            out["duration"] = f"{dur_match.group(1)} {dur_match.group(2).lower()}"

        return out
    else:
        scan = text

    # Fallback: no Access request details section — original request/reason/duration heuristics
    dur_match = re.search(r"\b(\d+)\s*(day|days|week|weeks|month|months)\b", scan, re.I)
    if dur_match:
        out["duration"] = f"{dur_match.group(1)} {dur_match.group(2).lower()}"

    reason_keywords = ("reason", "because", "business justification", "client", "presentation", "deadline")
    for line in scan.splitlines():
        line_stripped = line.strip()
        line_lower = line_stripped.lower()
        if len(line_stripped) < 200 and any(kw in line_lower for kw in reason_keywords):
            out["reason"] = line_stripped[:200]
            break

    request_terms = ("shared drive", "drive", "folder", "sharepoint", "onedrive", "google drive", "access to", "permission")
    request_line = ""
    for line in scan.splitlines():
        line_lower = line.lower()
        if any(term in line_lower for term in request_terms):
            request_line = line.strip()
            break
    if not request_line:
        request_line = scan.splitlines()[0].strip() if scan.splitlines() else ""
    if not request_line or len(request_line) < 3:
        out["request"] = fallback[:160] + ("..." if len(fallback) > 160 else "")
        return out

    out["request"] = request_line[:160] + ("..." if len(request_line) > 160 else "")
    return out


def _render_github_plan_comment(
    plan_title: str,
    requester_login: str,
    requester_role: str,
    issue_text_normalized: str,
    proposed_actions_struct: Dict[str, Any],
    answer_data: Dict[str, Any],
    retrieved: List[Dict],
    proposal: Optional[Dict],
    proposal_meta: Dict[str, Any],
    llm_propose: bool,
) -> str:
    """
    Build the full GitHub propose-stage comment body: header, decision, recommended steps, details.
    Uses build_source_catalog(retrieved) for S1..Sn source map; steps get (S1, S2) style citations.
    """
    _, source_map_plan = build_source_catalog(retrieved)
    valid_sids = set(source_map_plan.keys())
    intermediate: Optional[Dict] = answer_data.get("intermediate") or {}

    # Pre-compute cited source IDs (used both in Decision citation and Sources map filtering).
    cited_source_ids: Set[str] = set()
    if intermediate:
        for step in (intermediate.get("summary_steps") or []):
            if isinstance(step, dict):
                cited_source_ids.update(step.get("source_ids") or [])
        for bullet in (intermediate.get("evidence_bullets") or []):
            if isinstance(bullet, dict):
                sid_b = bullet.get("source_id")
                if sid_b:
                    cited_source_ids.add(sid_b)
    filtered_source_map = {sid: m for sid, m in source_map_plan.items() if sid in cited_source_ids} if cited_source_ids else source_map_plan

    # Prefer the LLM-produced comment_summary for the request line; fall back to parsed summary.
    request_display = (proposed_actions_struct.get("comment_summary") or "").strip()
    if not request_display:
        summary = _extract_request_summary(
            issue_text_normalized,
            fallback=(answer_data.get("answer") or "")[:160].strip() or "Request summary",
        )
        parts = [summary.get("request", "Request summary")]
        if summary.get("reason"):
            parts.append(summary["reason"])
        if summary.get("duration"):
            parts.append(summary["duration"])
        request_display = " — ".join(p for p in parts if p)
    if len(request_display) > 400:
        request_display = request_display[:400] + "..."

    # Header
    requester_display = f"@{requester_login}" if (requester_login and requester_login != "Unknown") else "Unknown"
    lines = [
        f"## {plan_title}",
        "",
        f"**Requester:** {requester_display} *({requester_role or 'Unknown'})*",
        f"**Request:** {request_display}",
        "",
    ]

    needs_approval = proposed_actions_struct.get("needs_approval", True)
    risk_level = proposed_actions_struct.get("risk_level", "L2")
    approval_role = proposed_actions_struct.get("approval_role_required") or proposed_actions_struct.get("approval_role") or "IT Admin"

    # Decision section
    lines.append("### Decision")
    lines.append("")
    categories = proposed_actions_struct.get("_categories") or []
    primary_category = categories[0] if categories else (proposed_actions_struct.get("_category") or "")
    if needs_approval:
        lines.append(f"**Status:** 🟡 Pending {approval_role} approval ({risk_level})")
        lines.append("")
        why = TRIAGE_POLICY.get(primary_category, TRIAGE_POLICY["Access"])["why"]
        lines.append(f"**Why:** {why}")
        lines.append("")
        lines.append("#### How to approve")
        lines.append(f"- Only a user with the **{approval_role}** role may comment `APPROVE` on this issue.")
        lines.append("- On approval, the bot will update issue metadata:")
        lines.append("  - Labels: `pending-approval` → `status:executed` (and any other labels from the plan)")
        if proposed_actions_struct.get("assignees"):
            lines.append("  - Assignees may be added as specified in the plan.")
        lines.append("- Note: `status:executed` means this ticket is marked as processed — the real-world action (e.g., access provisioning) is carried out separately by IT Admin.")
    else:
        lines.append(f"**Status:** 🟢 Triaged ({risk_level})")
        lines.append("")
        why = TRIAGE_POLICY.get(primary_category, TRIAGE_POLICY["Other"])["why"]
        lines.append(f"**Why:** {why}")
        lines.append("")
        lines.append("#### Auto-execution")
        lines.append("- No approval required. The bot will apply issue metadata immediately (e.g. label `status:triaged` → `status:executed`).")
        lines.append("- Note: `status:executed` means this ticket is marked as processed — the real-world action (e.g., access provisioning) is carried out separately by IT Admin.")
    lines.append("")

    # Next steps (show all, up to 5)
    lines.append("### Next steps")
    lines.append("")
    retrieval_conf = answer_data.get("confidence", 1.0)
    if retrieval_conf < CONF_ESCALATE_THRESHOLD:
        lines.append(
            f"> ⚠️ **Low retrieval confidence ({round(retrieval_conf * 100)}%)** — "
            "no closely matching runbook was found for this issue type. "
            "Steps below are best-effort from partially related documents and may not be accurate. "
            "Consider asking the requester for more details, or escalate to IT helpdesk for manual triage."
        )
        lines.append("")
    steps_rendered: List[str] = []
    intermediate = answer_data.get("intermediate") or {}
    summary_steps = intermediate.get("summary_steps") or []
    if summary_steps:
        for i, s in enumerate(summary_steps[:5]):
            if not isinstance(s, dict):
                continue
            step_text = (s.get("step") or "").strip()
            if not step_text:
                continue
            rationale = (s.get("rationale") or "").strip()[:120]
            source_ids = [x for x in (s.get("source_ids") or []) if x in valid_sids]
            cite = f" ({', '.join(sorted(source_ids))})" if source_ids else ""
            step_display = step_text[:200] + ("…" if len(step_text) > 200 else "")
            # Filter out generic/uninformative rationale text
            if rationale and rationale not in ("From cited evidence.", "From cited evidence"):
                steps_rendered.append(f"{len(steps_rendered) + 1}. {step_display} — {rationale}{cite}")
            else:
                steps_rendered.append(f"{len(steps_rendered) + 1}. {step_display}{cite}")
    else:
        answer_text = (answer_data.get("answer") or "")
        bullet_re = re.compile(r"^\s*[-*]\s+(.+)", re.MULTILINE)
        bullets = bullet_re.findall(answer_text)
        first_sid = next((sid for sid in sorted(valid_sids) if sid), None)
        for i, bline in enumerate(bullets[:4]):
            step_text = bline.strip()
            if not step_text or len(step_text) > 300:
                continue
            cite = f" ({first_sid})" if first_sid else ""
            steps_rendered.append(f"{len(steps_rendered) + 1}. {step_text}{cite}")
    for line in steps_rendered:
        lines.append(line)
    if not steps_rendered:
        if retrieval_conf < CONF_ESCALATE_THRESHOLD:
            lines.append("1. Escalate to IT helpdesk for manual triage — provide the exact error message, system/app name, and steps already tried.")
        else:
            lines.append("(No steps extracted.)")
    lines.append("")

    # Details (collapsed)
    def _sources_map_line(sid: str, m: Dict) -> str:
        tier = m.get("tier") or ""
        doc_name = m.get("doc_name") or ""
        prefix = f"{tier}:" if tier else ""
        return f"{sid} -> {prefix}{doc_name} ({m.get('heading', '')})"

    sources_map_lines = [_sources_map_line(sid, m) for sid, m in sorted(filtered_source_map.items())]
    sources_map_block = "### Sources map\n\n" + "\n".join(sources_map_lines) + "\n\n" if sources_map_lines else ""
    # Build a display copy of intermediate with confidence_reason replaced by a readable label.
    intermediate_display = dict(intermediate) if intermediate else {}
    conf_level = intermediate_display.get("confidence_level", "")
    raw_conf_reason = intermediate_display.get("confidence_reason", "")
    # Extract numeric conf= from the reason string for the label, fall back to level alone.
    _conf_match = re.search(r"conf=([0-9.]+)", raw_conf_reason or "")
    if _conf_match:
        conf_pct = round(float(_conf_match.group(1)) * 100)
        intermediate_display["confidence_reason"] = f"{conf_level} ({conf_pct}%)"
    elif conf_level:
        intermediate_display["confidence_reason"] = conf_level

    details_content = (
        sources_map_block
        + "### Intermediate (evidence summary)\n\n```json\n"
        + json.dumps(intermediate_display, indent=2)
        + "\n```\n\n### Intermediate meta\n\n```json\n"
        + json.dumps(answer_data.get("intermediate_meta", {}), indent=2)
        + "\n```\n\n### Proposed actions (struct)\n\n```json\n"
        + json.dumps(proposed_actions_struct, indent=2)
        + "\n```\n\n### Proposal meta\n\n```json\n"
        + json.dumps(proposal_meta, indent=2)
        + "\n```\n"
    )
    lines.append("<details><summary>Details (evidence + struct)</summary>")
    lines.append("")
    lines.append(details_content)
    lines.append("</details>")
    return "\n".join(lines)


def _find_latest_proposed_plan_and_approve(
    comments: List[Dict],
) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict]]:
    """
    Find the most recent comment containing a plan title (Proposed Plan (PENDING APPROVAL) or Proposed Plan (TRIAGED)),
    then the latest APPROVE comment posted *after* it.
    Relies on github_bot.list_comments() returning comments in ascending order by creation time.
    Returns (plan_comment, parsed_struct, approve_comment_after_plan).
    """
    plan_comment = None
    plan_index = -1
    for i in range(len(comments) - 1, -1, -1):
        body = comments[i].get("body") or ""
        if "Proposed Plan (PENDING APPROVAL)" in body or "Proposed Plan (TRIAGED)" in body:
            plan_comment = comments[i]
            plan_index = i
            break
    if plan_comment is None:
        return None, None, None
    struct = _parse_proposed_plan_struct_from_comment(plan_comment.get("body") or "")
    approve_comment = None
    for i in range(len(comments) - 1, plan_index, -1):
        body = (comments[i].get("body") or "")
        if re.match(r"^\s*APPROVE\s*$", body, flags=re.I):
            approve_comment = comments[i]
            break
    return plan_comment, struct, approve_comment
