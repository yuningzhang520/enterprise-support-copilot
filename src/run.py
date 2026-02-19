#!/usr/bin/env python3
"""
MVP Retrieval + Citations + ACL Pipeline

Demo commands demonstrating ACL enforcement:

Example A (Employee - should NOT see restricted docs):
  python -m src.run --mode cli --user_id u001 --issue "How do I grant access to a shared drive?"

Example B (IT Admin - CAN see restricted docs):
  python -m src.run --mode cli --user_id u005 --issue "How do I grant access to a shared drive?"

Enable LLM intermediate compression (optional):
  python -m src.run --mode cli --llm_intermediate --user_id u001 --issue "How do I grant access to a shared drive?"

GitHub propose:
  python -m src.run --mode github --user_id u005 --repo owner/name --issue_number 12 --issue "How do I grant access to a shared drive?"

GitHub execute:
  python -m src.run --mode github --github_stage execute --user_id u005 --repo owner/name --issue_number 12 --issue "How do I grant access to a shared drive?"
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Retrieval confidence: legacy max-score mapping (kept for reference); Scheme A uses top1+margin.
CONF_K = 0.3
# Scheme A (continuous): top1 + margin
CONF_M0 = 0.15  # margin normalization (margin >= M0 is "very clear")
CONF_W = 0.25   # margin contribution weight (max bonus)
# Below this threshold, no closely-matching runbook was found; show escalation notice instead of raw steps.
# 0.40 is intentionally below the "Medium" floor (0.45) to only fire for truly poor retrieval.
CONF_ESCALATE_THRESHOLD = 0.40

# Role → allowed permission tiers mapping
ROLE_TIER_MAP = {
    "Employee": ["public", "internal"],
    "Engineer": ["public", "internal"],
    "IT Admin": ["public", "internal", "restricted"],
}

# Triage category keywords (multi-label: multiple categories can match)
CATEGORY_KEYWORDS = {
    "VPN": ["vpn"],
    "MFA": ["mfa", "2fa", "multi-factor"],
    "Onboarding": ["onboarding", "new hire"],
    # Access: require explicit access-request phrasing to avoid matching generic usage
    # e.g. "I need to access internal tools" should NOT match; "request access to shared drive" should.
    "Access": [
        "request access", "need access to", "grant access", "grant me access",
        "permission to", "access request", "access denied", "access revoked",
        "iam", "role", "group membership", "shared drive", "sharepoint", "onedrive", "google drive",
    ],
}
# Priority order for primary category: VPN/MFA are specific issues that should not be overridden by broad Access match.
# Access ranks below VPN and MFA so a VPN auth failure is not misclassified as an access request.
CATEGORY_PRIORITY = ["MFA", "VPN", "Access", "Onboarding", "Other"]

# Single source of truth for triage policy per category.
# To add a new category: (1) add keywords to CATEGORY_KEYWORDS, (2) add it to CATEGORY_PRIORITY, (3) add its policy here.
# risk_level: "L1" = auto-execute (no approval), "L2" = requires approval.
TRIAGE_POLICY: Dict[str, Dict[str, Any]] = {
    "Access": {
        "risk_level": "L2",
        "needs_approval": True,
        "approval_role": "IT Admin",
        "why": "Access changes require IT Admin approval before the bot applies issue metadata updates.",
    },
    "MFA": {
        "risk_level": "L1",
        "needs_approval": False,
        "approval_role": "N/A",
        "why": "MFA and password reset requests are handled directly by the helpdesk without approval.",
    },
    "VPN": {
        "risk_level": "L1",
        "needs_approval": False,
        "approval_role": "N/A",
        "why": "VPN connectivity issues are handled directly by the helpdesk without approval.",
    },
    "Onboarding": {
        "risk_level": "L1",
        "needs_approval": False,
        "approval_role": "N/A",
        "why": "Onboarding requests follow the standard helpdesk checklist and do not require separate approval.",
    },
    "Other": {
        "risk_level": "L1",
        "needs_approval": False,
        "approval_role": "N/A",
        "why": "This request type is handled directly by the helpdesk without approval.",
    },
}

# Priority keywords
PRIORITY_KEYWORDS = {
    "Critical": ["outage", "down", "many users", "widespread"],
    "High": [
        "urgent", "blocked", "critical", "asap", "immediately",
        "cannot sign in", "can't sign in", "unable to sign in",
        "cannot login", "can't login", "unable to login",
        "lost my phone", "lost phone", "mfa reset",
        "looping", "stuck", "locked out",
        "security incident", "incident response", "security investigation",
    ],
    "Medium": [
        "soon", "deadline soon",
        "can't access", "cannot access", "unable to access",
        "no access",
        "doesn't work",
        "no invite", "missing invite",
        "cannot reach", "can't reach",
        "cannot connect", "can't connect", "unable to connect",
        "authentication failed", "auth failed",
        "disconnects", "keeps disconnecting", "reconnecting", "reconnect",
        "time-limited", "temporary", "contractor", "one week"
    ],
}

def load_directory(csv_path: str) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """
    Load user directory. Returns (by_user_id, by_github_username).
    by_github_username[login] = {role, user_id} for approval validation.
    """
    directory = {}
    by_github = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_id = row["user_id"]
            role = row["role"]
            github_username = (row.get("github_username") or "").strip()
            restricted_grant = row.get("restricted_grant", "false").lower() == "true"
            allowed_tiers = ROLE_TIER_MAP.get(role, []).copy()
            if restricted_grant and "restricted" not in allowed_tiers:
                allowed_tiers.append("restricted")
            directory[user_id] = {
                "role": role,
                "display_name": row.get("display_name", ""),
                "allowed_tiers": allowed_tiers,
                "github_username": github_username,
            }
            if github_username:
                by_github[github_username.lower()] = {"role": role, "user_id": user_id}
    return directory, by_github


def resolve_user(user_id: str, directory: Dict, role_override: Optional[str] = None) -> Optional[Dict]:
    """Resolve user_id to role and allowed tiers."""
    if user_id in directory:
        return directory[user_id]
    
    if role_override:
        allowed_tiers = ROLE_TIER_MAP.get(role_override, [])
        return {
            "role": role_override,
            "display_name": "",
            "allowed_tiers": allowed_tiers,
        }
    
    return None


def parse_markdown_sections(file_path: Path, tier: str) -> List[Dict]:
    """Parse markdown file into sections by headings."""
    sections = []
    
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception:
        return sections  # Skip files that can't be read
    
    lines = content.split("\n")
    current_heading = None
    current_content = []
    
    for line in lines:
        # Match markdown headings (#, ##, ###)
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        
        if heading_match:
            # Save previous section if exists
            if current_heading is not None and current_content:
                section_text = "\n".join(current_content).strip()
                if section_text:
                    sections.append({
                        "doc_path": str(file_path),
                        "tier": tier,
                        "heading": current_heading.strip(),
                        "content": section_text,
                        "anchor": f"#{slugify_heading(current_heading)}",
                    })
            
            # Start new section
            current_heading = heading_match.group(2).strip()
            current_content = []
        else:
            # Accumulate content for current section
            if current_heading is not None:
                current_content.append(line)
    
    # Save last section
    if current_heading is not None and current_content:
        section_text = "\n".join(current_content).strip()
        if section_text:
            sections.append({
                "doc_path": str(file_path),
                "tier": tier,
                "heading": current_heading.strip(),
                "content": section_text,
                "anchor": f"#{slugify_heading(current_heading)}",
            })

    # Safety Notes co-injection (Option 1 parent-policy enrichment):
    # Find the Safety Notes section for this document and prepend it to every
    # numbered Step section. This ensures the LLM always has the policy context
    # (approval chains, escalation triggers, compliance rules) alongside the
    # procedural steps, without changing any retrieval or runtime logic.
    safety_content = next(
        (s["content"] for s in sections
         if re.search(r"safety\s+notes?", s["heading"], re.IGNORECASE)),
        None,
    )
    if safety_content:
        for section in sections:
            if re.search(r"\bstep\s+\d+\b", section["heading"], re.IGNORECASE):
                # Prepend Safety Notes as a clearly labelled policy block.
                # The "# ..." heading line is silently dropped by extract_key_lines_for_llm
                # (heading lines starting with "#" are excluded from key_lines), so only
                # the substantive checkbox lines (≥50 chars) surface in LLM evidence.
                section["content"] = (
                    "# Safety policy (applies to all steps in this runbook)\n"
                    + safety_content.strip()
                    + "\n\n"
                    + section["content"]
                )

    return sections


def load_allowed_documents(allowed_tiers: List[str], docs_root: Path) -> List[Dict]:
    """Load and parse all markdown files from allowed tiers."""
    all_sections = []
    
    for tier in allowed_tiers:
        tier_dir = docs_root / tier
        if not tier_dir.exists():
            continue
        
        for md_file in tier_dir.glob("*.md"):
            # Skip README files
            if md_file.name.lower() == "readme.md":
                continue
            
            sections = parse_markdown_sections(md_file, tier)
            all_sections.extend(sections)
    
    return all_sections


def slugify_heading(text: str) -> str:
    """Create a stable markdown-style anchor slug from a heading."""
    s = text.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)          # remove punctuation
    s = re.sub(r"\s+", "-", s)             # spaces to hyphens
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s

def confidence_from_max_score(max_score: float, k: float = CONF_K) -> float:
    """
    Map retrieval score to [0,1) with a simple saturating function:
    conf = max_score / (max_score + k)
    - If max_score is 0 -> 0
    - As max_score grows -> approaches 1
    """
    if max_score <= 0:
        return 0.0
    return float(max_score / (max_score + k))


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def confidence_from_top1_margin(
    top1: float,
    top2: float,
    margin: float,
    n_results: int,
    m0: float = CONF_M0,
    w: float = CONF_W,
) -> Tuple[float, str]:
    """
    Scheme A: continuous confidence from top1 and margin (explainable, 0..1).
    base = clamp(top1); bonus = clamp(margin/m0)*w; confidence = clamp(base*0.75 + bonus).
    Returns (confidence, confidence_reason) with audit-friendly reason string.
    """
    if n_results == 0:
        return 0.0, "n=0 conf=0.000 (no_results)"
    base = _clamp(top1)
    bonus = 0.0 if n_results < 2 else _clamp(margin / m0) * w
    confidence = _clamp(base * 0.75 + bonus)
    reason = (
        f"n={n_results} top1={top1:.3f} top2={top2:.3f} margin={margin:.3f} "
        f"base={base:.3f} bonus={bonus:.3f} conf={confidence:.3f}"
    )
    return confidence, reason


def _retrieval_confidence_signals(results: List[Dict]) -> Tuple[float, float, float, int]:
    """
    Extract top1, top2, margin, n_results from sorted retrieval results.
    Uses final_score or score (the same key used for ranking). Defensive to missing keys.
    """
    n_results = len(results)
    if n_results == 0:
        return 0.0, 0.0, 0.0, 0
    def _score(s: Dict) -> float:
        return float(s.get("final_score", s.get("score", 0)))
    top1 = _score(results[0])
    top2 = _score(results[1]) if n_results >= 2 else 0.0
    margin = max(0.0, top1 - top2) if n_results >= 2 else top1
    return top1, top2, margin, n_results


_REQUEST_TYPE_TO_CATEGORY: Dict[str, str] = {
    "vpn": "VPN",
    "mfa": "MFA",
    "2fa": "MFA",
    "multi-factor": "MFA",
    "access": "Access",
    "access request": "Access",
    "onboarding": "Onboarding",
    "new hire": "Onboarding",
    "password": "MFA",
    "password reset": "MFA",
    "sso": "MFA",
}


def extract_issue_form_fields(issue_text_raw: str) -> Dict[str, str]:
    """
    Parse structured fields from a GitHub Issue Form before normalization.
    Returns dict with 'request_type' and/or 'urgency' when found.
    These are read from the raw text so they are available even after normalization drops those headers.
    """
    out: Dict[str, str] = {}
    lines = (issue_text_raw or "").splitlines()
    current_field: Optional[str] = None
    for line in lines:
        stripped = line.strip()
        m = re.match(r"^###\s*(.+)$", stripped)
        if m:
            current_field = m.group(1).strip().lower().rstrip(":")
        elif current_field and stripped and stripped not in ("_No response_", "No response"):
            if current_field == "request type":
                out["request_type"] = stripped.strip("- []").strip()
                current_field = None
            elif current_field == "urgency":
                out["urgency"] = stripped.strip("- []").strip()
                current_field = None
    return out


def triage_issue(issue_text: str, source: str = "cli_arg", form_fields: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Deterministic triage. For GitHub Issue Form sources, explicit 'Request Type' and 'Urgency'
    fields (from form_fields) take priority over keyword scanning so the user's explicit selection
    is never overridden by incidental body-text matches.
    Keyword scanning is used as a fallback when form fields are absent (e.g. free-text CLI issues).
    """
    issue_lower = issue_text.lower()
    form_fields = form_fields or {}

    # --- Category: explicit Request Type wins over keyword scan ---
    explicit_request_type = (form_fields.get("request_type") or "").strip().lower()
    explicit_category = _REQUEST_TYPE_TO_CATEGORY.get(explicit_request_type)

    if explicit_category:
        # Start with the explicit category; supplement with keyword scan for secondary labels
        categories: List[str] = [explicit_category]
        for cat in CATEGORY_PRIORITY:
            if cat == "Other" or cat == explicit_category:
                continue
            keywords = CATEGORY_KEYWORDS.get(cat, [])
            if any(kw in issue_lower for kw in keywords):
                categories.append(cat)
    else:
        # No explicit type — fall back to keyword scan
        categories = []
        for cat in CATEGORY_PRIORITY:
            if cat == "Other":
                continue
            keywords = CATEGORY_KEYWORDS.get(cat, [])
            if any(kw in issue_lower for kw in keywords):
                categories.append(cat)
        if not categories:
            categories = ["Other"]

    category = categories[0]  # primary

    # --- Priority: explicit Urgency field wins, then keyword scan ---
    priority = "Low"
    explicit_urgency = (form_fields.get("urgency") or "").strip().lower()
    if explicit_urgency in ("critical", "high", "medium", "low"):
        priority = explicit_urgency.capitalize()
    elif source == "github_issue":
        urgency_heading = re.search(r"###\s*urgency\s*:?\s*\n", issue_text, re.IGNORECASE)
        if urgency_heading:
            after = issue_text[urgency_heading.end():].split("\n")
            for line in after[:5]:
                val = line.strip().strip("- []").strip().lower()
                if val in ("critical", "high", "medium", "low"):
                    priority = val.capitalize()
                    break
    if priority == "Low":
        for prio, keywords in PRIORITY_KEYWORDS.items():
            if any(kw in issue_lower for kw in keywords):
                priority = prio
                break

    return {"category": category, "categories": categories, "priority": priority}

def normalize_issue_text(issue_text: str, source: str) -> str:
    """
    For github_issue only: keep title + sections under GitHub Issue Form markdown headings.
    Keeps retrieval-useful sections and Urgency (for triage alignment). Drops Request Type.
    Non-github sources: return issue_text.strip() unchanged.
    """
    if source != "github_issue":
        return issue_text.strip()

    t = issue_text.strip()
    lines = t.splitlines()

    # Exact Issue Form labels (case-insensitive); only these headings are recognized.
    KEEP_HEADERS = {
        "description",
        "system / app",
        "impact scope",
        "exact error message",
        "steps already tried",
        "access request details",
        "environment",
        "urgency",
    }
    DROP_HEADERS = {
        "request type",
        "incident/request timestamp",
        "needed by / target resolution date",
        "labels",
    }

    def normalized_heading(s: str) -> str:
        return s.strip().lower().rstrip(":").strip()

    keep_lines = []
    keep = False

    for line in lines:
        stripped = line.strip()
        if stripped and not keep_lines:
            keep_lines.append(stripped)
            continue

        m = re.match(r"^###\s*(.+)$", stripped)
        if m:
            h = normalized_heading(m.group(1))
            if h in KEEP_HEADERS:
                keep = True
                keep_lines.append(stripped)
            elif h in DROP_HEADERS:
                keep = False
            else:
                keep = False
            continue

        if keep and stripped and stripped != "- [ ]" and stripped.lower() != "_no response_":
            keep_lines.append(stripped)

    out = "\n".join(keep_lines).strip()
    return out if out else issue_text.strip()

def build_proposed_actions_struct(
    triage: Dict[str, Any],
    proposed_actions: List[str],
) -> Dict:
    category = triage.get("category", "Other")
    categories = triage.get("categories") or [category]
    # Ensure non-empty, no empty strings (no cat: with empty value)
    categories = [c for c in categories if (c or "").strip()]
    if not categories:
        categories = ["Other"]
        category = "Other"
    priority = triage.get("priority", "Low")

    # Derive L1/L2 from TRIAGE_POLICY (single source of truth).
    policy = TRIAGE_POLICY.get(category, TRIAGE_POLICY["Other"])
    risk_level = policy["risk_level"]
    needs_approval = policy["needs_approval"]
    approval_role_required = policy["approval_role"]
    auto_execute = not needs_approval

    status = "status:pending-approval" if needs_approval else "status:triaged"
    cat_labels = [f"cat:{c}" for c in categories]
    labels_to_add = cat_labels + [f"prio:{priority}", status]

    assignees = []
    comment_summary = ("Proposed: " + "; ".join(proposed_actions or []))[:300] if (proposed_actions or []) else "No actions"

    return {
        "risk_level": risk_level,
        "needs_approval": needs_approval,
        "approval_role_required": approval_role_required,
        "auto_execute": auto_execute,
        "labels_to_add": labels_to_add,
        "assignees": assignees,
        "comment_summary": comment_summary,
        "_category": category,
        "_categories": categories,
    }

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
    after_heading = body[match.end() :]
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
    """Title for the propose-stage GitHub comment: PENDING APPROVAL (L2) or TRIAGED (L1)."""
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
        after = text[match.end() :]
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
                urgency_block = text[urgency_m.end() : urgency_m.end() + 300]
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
    import re as _re
    _conf_match = _re.search(r"conf=([0-9.]+)", raw_conf_reason or "")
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

# ---------------------------
# Intermediate Builder (unified)
# ---------------------------

def build_source_catalog(context_sections: List[Dict]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, str]]]:
    """
    sources: list for LLM prompt
    source_map: source_id -> {doc_name, anchor, heading, tier}
    """
    sources: List[Dict[str, Any]] = []
    source_map: Dict[str, Dict[str, str]] = {}

    for i, s in enumerate(context_sections, start=1):
        source_id = f"S{i}"
        doc_name = Path(s["doc_path"]).name
        anchor = s.get("anchor", "")
        heading = s.get("heading", "")
        tier = s.get("tier", "")
        sources.append({
            "source_id": source_id,
            "doc_name": doc_name,
            "anchor": anchor,
            "heading": heading,
            "content": (s.get("content") or "").strip(),
        })
        source_map[source_id] = {"doc_name": doc_name, "anchor": anchor, "heading": heading, "tier": tier}

    return sources, source_map


def extract_key_lines_for_llm(section_text: str, max_lines: int = 12) -> List[str]:
    """
    Extract actionable key lines from a section for LLM intermediate (verbatim evidence).
    Prefers numbered steps, Resolution/Expected result/Verification/If unresolved/Stop and escalate.
    Drops scaffold noise (checkboxes, Use this runbook when, Purpose/Summary/Scope-only headings).
    """
    lines = [ln.strip() for ln in (section_text or "").splitlines() if ln.strip()]
    if not lines:
        return []

    # Concatenate colon-ended headers with ALL following sub-bullet lines so the LLM
    # sees the full item. E.g. "2. Check admin console:\n - account enabled\n - VPN entitlement\n - reason codes"
    # becomes one rich key_line instead of just "2. Check admin console: - account enabled".
    def _colon_only_then_merge(ordered_lines: List[str]) -> List[str]:
        merged: List[str] = []
        i = 0
        while i < len(ordered_lines):
            ln = ordered_lines[i]
            s = ln.rstrip()
            no_content_after_colon = (s.endswith(":") or s.endswith("："))
            if no_content_after_colon and i + 1 < len(ordered_lines):
                # Collect all immediately following sub-bullet lines (start with - or *)
                sub_parts: List[str] = []
                j = i + 1
                while j < len(ordered_lines):
                    nxt = (ordered_lines[j] or "").strip()
                    if nxt and (nxt.startswith("-") or nxt.startswith("*") or nxt.startswith("•")):
                        sub_parts.append(nxt)
                        j += 1
                    else:
                        break
                if sub_parts:
                    merged.append(s + " " + "; ".join(sub_parts))
                    i = j
                    continue
                # No sub-bullets: merge just the next non-empty line
                next_ln = (ordered_lines[i + 1] or "").strip()
                if next_ln:
                    merged.append(s + " " + next_ln)
                    i += 2
                    continue
            merged.append(ln)
            i += 1
        return merged

    lines = _colon_only_then_merge(lines)

    def _strip_md_emphasis(s: str) -> str:
        """Strip markdown bold (**text**) and italic (*text*) so we can compare plain labels."""
        t = re.sub(r"\*\*([^*]*)\*\*", r"\1", (s or "").strip())
        t = re.sub(r"\*([^*]*)\*", r"\1", t).strip()
        return t

    # Label/section prefixes to treat as noise (template scaffolding, not actionable content).
    # "verification" removed: keep "Verification: <content>" when content is substantive (see below).
    _NOISE_STARTS = (
        "objective:", "risk level:", "action type:", "expected result:",
        "preconditions", "scope", "owner & review", "related knowledge", "policies / docs",
        "tools & dashboards", "kb articles",
        "readable by", "restricted:", "classification:", "acl tier",
        "data classification", "who may cite",
    )
    # Standalone section headers (no actionable content); match after stripping markdown
    _NOISE_STANDALONE = (
        "summary (tl;dr)", "purpose", "scope", "steps", "troubleshooting", "escalation",
    )

    def is_scaffold_noise(ln: str) -> bool:
        # Bold-only section headers (e.g. "**Stop and escalate if:**", "**Approval required for:**")
        # These are section labels with no actionable content; the real content is in the lines below them.
        bold_header_m = re.match(r"^\*\*([^*]+)\*\*\s*$", ln.strip())
        if bold_header_m:
            inner = bold_header_m.group(1).strip().rstrip(":").strip()
            # Drop if it's a short label (≤ 5 words) — pure section header, not an action
            if len(inner.split()) <= 5:
                return True

        # Checkbox template lines — drop short/empty ones, but keep substantive policy/requirement lines
        # (e.g. "- [ ] Write/admin access (any tier): manager + resource owner + Security" is a real rule)
        checkbox_m = re.match(r"^\-\s*\[\s*[xX ]\s*\]\s*(.*)", ln)
        if checkbox_m:
            content = checkbox_m.group(1).strip()
            if len(content) >= 50:
                return False  # substantive policy line — keep it
            return True  # short checklist item — drop it
        # Use this runbook when / Do NOT use
        lower = ln.lower()
        if lower.startswith(("use this runbook when", "do not use", "do not use this runbook")):
            return True
        # Bare markdown headings (# only or very short)
        if re.match(r"^#+\s*$", ln) or (ln.startswith("#") and len(ln.strip("#").strip()) < 3):
            return True
        # Strip **bold** so we can detect label-only lines like "**Objective:**"
        plain = _strip_md_emphasis(ln)
        plain_lower = plain.lower()
        # "Verification:" with empty or very short content is noise; keep "Verification: user can access ..."
        if plain_lower.startswith("verification:"):
            rest = plain[len("verification:"):].strip()
            if len(rest) < 5:
                return True
            return False
        # Lines that start with template labels (case-insensitive)
        if any(plain_lower.startswith(p) for p in _NOISE_STARTS):
            return True
        # Standalone header lines with no actionable content
        if plain_lower.strip() in _NOISE_STANDALONE:
            return True
        return False

    action_phrases = (
        "resolution:", "if unresolved",
        "stop and escalate", "expected outcome",
    )
    preferred: List[str] = []
    rest: List[str] = []
    for ln in lines:
        if is_scaffold_noise(ln):
            continue
        if re.match(r"^\d+\.\s+", ln):
            preferred.append(ln)
            continue
        lower = ln.lower()
        if any(p in lower for p in action_phrases):
            preferred.append(ln)
            continue
        if not ln.startswith("#"):
            rest.append(ln)
    seen: Set[str] = set()
    out: List[str] = []
    for ln in preferred + rest:
        if ln in seen:
            continue
        seen.add(ln)
        out.append(ln)
        if len(out) >= max_lines:
            break
    return out[:max_lines]


_POLICY_HEADER = "# Safety policy (applies to all steps in this runbook)"

def _extract_policy_lines_from_section(content: str) -> List[str]:
    """
    Extract substantive Safety Notes policy lines from a section whose content was
    enriched by parse_markdown_sections (Safety Notes prepended with _POLICY_HEADER).

    Returns clean text lines (checkbox prefix stripped) — e.g.:
      "Write/admin access (any tier): manager + resource owner + Security (or equivalent)"

    Returns [] if the section has no injected policy block.
    Each line is scoped to THIS runbook only; the caller associates it with the source.
    """
    if _POLICY_HEADER not in content:
        return []
    start = content.index(_POLICY_HEADER) + len(_POLICY_HEADER)
    rest = content[start:]
    # The safety notes block ends at the first "---" separator (standard runbook section divider)
    end_idx = len(rest)
    for marker in ("\n---\n", "\n---"):
        idx = rest.find(marker)
        if idx != -1 and idx < end_idx:
            end_idx = idx
    policy_block = rest[:end_idx]
    lines: List[str] = []
    for raw in policy_block.split("\n"):
        stripped = raw.strip()
        m = re.match(r"^\-\s*\[\s*\]\s*(.*)", stripped)
        if m:
            text = m.group(1).strip()
            if len(text) >= 50:  # same threshold as is_scaffold_noise — substantive lines only
                lines.append(text)
    return lines


def _pick_relevant_policy_lines(policy_context: List[str], issue_text: str) -> List[str]:
    """
    Select the single most relevant policy line from a source's Safety Notes to inject
    at index 0 of key_lines so the LLM's 'pick index 0' rule surfaces it as evidence.

    Only injects when the access type can be clearly identified from the issue text,
    and only selects lines that contain '+' (unconditional multi-party requirements).
    Returns at most 1 line to minimise index displacement of procedural steps.
    """
    if not policy_context:
        return []
    issue_lower = issue_text.lower()
    is_write_or_admin = any(
        w in issue_lower for w in ["write access", " write ", "write permission", "admin access"]
    )
    is_read_only = any(w in issue_lower for w in ["read access", "read only", "read-only"]) and not is_write_or_admin

    for line in policy_context:
        if " + " not in line:
            continue
        line_lower = line.lower()
        if is_write_or_admin and "write" in line_lower:
            return [line]
        if is_read_only and "read" in line_lower:
            return [line]
    return []


def _pick_best_line(text: str) -> str:
    """
    Pick a short, actionable line from a section.
    Filters out template checklist noise and strips list prefixes.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""

    def is_noise(ln: str) -> bool:
        # template checkboxes / boilerplate
        if re.match(r"^\-\s*\[\s*[xX ]\s*\]\s*", ln):
            return True
        if ln.lower().startswith(("use this runbook when", "purpose:", "objective:", "risk level:", "action type:")):
            return True
        return False

    def clean_prefix(ln: str) -> str:
        # remove "- ", "* ", "1. " etc.
        ln = re.sub(r"^(\-|\*|\+)\s+", "", ln)
        ln = re.sub(r"^\d+\.\s+", "", ln)
        return ln.strip()

    # 1) prefer explicit steps / bullets, but skip noise
    for ln in lines:
        if is_noise(ln):
            continue
        if re.match(r"^(\d+\.|\- |\* |\+ )", ln):
            return clean_prefix(ln)

    # 2) heuristic imperative-ish lines
    for ln in lines:
        if is_noise(ln):
            continue
        if re.match(r"^(confirm|ensure|check|retry|restart|open|disconnect|reconnect|verify|sign in|sign-in)\b", ln, flags=re.I):
            return clean_prefix(ln)

    # 3) first non-heading non-noise line
    for ln in lines:
        if is_noise(ln):
            continue
        if not ln.startswith("#"):
            return clean_prefix(ln)

    # final fallback: first non-noise line
    for ln in lines:
        if not is_noise(ln):
            return clean_prefix(ln)

    return ""


def _pick_second_line(text: str, exclude: str) -> str:
    """
    Pick a second usable line from a section, different from exclude (e.g. the first best line).
    Used to build a second evidence bullet from the same source when only one source exists.
    """
    if not (text or "").strip():
        return ""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""

    def is_noise(ln: str) -> bool:
        if re.match(r"^\-\s*\[\s*[xX ]\s*\]\s*", ln):
            return True
        if ln.lower().startswith(("use this runbook when", "purpose:", "objective:", "risk level:", "action type:")):
            return True
        return False

    def clean_prefix(ln: str) -> str:
        ln = re.sub(r"^(\-|\*|\+)\s+", "", ln)
        ln = re.sub(r"^\d+\.\s+", "", ln)
        return ln.strip()

    exclude_clean = (exclude or "").strip()
    for ln in lines:
        if is_noise(ln):
            continue
        cand = clean_prefix(ln)
        if cand and cand != exclude_clean and len(cand) > 10:
            return cand
    return ""


def _extract_rationale(text: str) -> str:
    """Derive a short rationale from evidence text without introducing new facts. Max 120 chars. Returns \"\" when no marker found."""
    t = (text or "").strip()
    if not t:
        return ""
    lower = t.lower()
    markers = ("because", "so that", "indicating", "likely", " may ", " can ", "helps")
    for m in markers:
        idx = lower.find(m)
        if idx >= 0:
            tail = t[idx:].strip()
            if tail.lower().startswith(("to the ", "to a ", "to be ")):
                break
            if len(tail) > 120:
                tail = tail[:117].rstrip() + "..."
            return tail if tail else ""
    return ""


def _strip_leading_filler(text: str) -> str:
    """Remove common filler prefixes (case-insensitive), then trim."""
    t = (text or "").strip()
    fillers = (
        "resolution includes",
        "likely causes include",
        "user may experience",
        "steps include",
        "this may be due to",
    )
    for f in fillers:
        if t.lower().startswith(f):
            t = t[len(f):].strip()
            break
    return t.strip()


def _normalize_action_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse spaces for grouping."""
    t = (text or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# Allowed step-start verbs (validator and deterministic normalization)
_DETERMINISTIC_STEP_VERBS = (
    "confirm", "ensure", "check", "retry", "restart", "open", "disconnect", "reconnect", "verify",
    "sign in", "sign-in", "ask", "add", "remove", "close", "escalate", "have",
)


def _normalize_deterministic_step(step: str) -> str:
    """
    Ensure step starts with an allowed concrete verb (for deterministic intermediate when sources exist).
    Strip common prefixes; map leading verb to Title-case if in allowed list; otherwise prefix 'Check '.
    Does not introduce new facts; only reframes the same sentence. Cap at 160 chars.
    """
    t = (step or "").strip()
    for prefix in ("resolution:", "if unresolved:", "expected outcome:"):
        if t.lower().startswith(prefix):
            t = t[len(prefix):].strip()
    if not t:
        return "Check the cited runbook steps."[:160]
    t_lower = t.lower()
    for v in _DETERMINISTIC_STEP_VERBS:
        if t_lower.startswith(v):
            rest = t[len(v):].lstrip()
            head = "Sign in" if v in ("sign in", "sign-in") else v.title()
            result = head + (" " + rest if rest else "")
            return result[:160].rstrip()
    # Leading word not in list (e.g. "grant"); prefix with Check without changing content
    return ("Check " + t)[:160].rstrip()


def _leading_verb_key(text: str) -> str:
    """Return leading verb for grouping (or 'other'). Uses filler stripping; verb may be in first ~8 words."""
    t = _strip_leading_filler(text)
    t = _normalize_action_text(t)
    for prefix in ("the ", "a ", "an "):
        if t.startswith(prefix):
            t = t[len(prefix):].strip()
            break
    verbs = ("confirm", "ensure", "check", "retry", "restart", "open", "disconnect", "reconnect", "verify", "sign in", "sign-in")
    for v in verbs:
        if t.startswith(v):
            return v
    words = t.split()[:8]
    for v in verbs:
        if v in ("sign in", "sign-in"):
            if "sign" in words and "in" in words:
                i = words.index("sign")
                if i + 1 < len(words) and words[i + 1] == "in":
                    return "sign in"
        elif v in words:
            return v
    return "other"


# give a schema/structure for the intermediate output (v2: summary_steps + evidence_bullets)
def _deterministic_intermediate(context_sections: List[Dict], issue_text: str) -> Dict[str, Any]:
    if not context_sections:
        return {
            "summary_steps": [
                {"step": "Escalate through official IT support.", "rationale": "No runbook sections were retrieved.", "source_ids": []},
                {"step": "Provide more details or error message.", "rationale": "Helps narrow down the right runbook.", "source_ids": []},
            ],
            "evidence_bullets": [
                {"text": "No accessible runbook sections were retrieved for this request.", "source_id": "N/A"},
                {"text": "Escalate through the official IT support process or provide more details.", "source_id": "N/A"},
            ],
            "confidence_level": "Low",
            "confidence_reason": "No retrieved evidence available in accessible tiers.",
            "_retrieval_confidence_num": 0.25,
        }

    top1, top2, margin, n_results = _retrieval_confidence_signals(context_sections)
    conf_num, conf_reason = confidence_from_top1_margin(top1, top2, margin, n_results)

    if conf_num >= 0.70:
        conf_level = "High"
    elif conf_num >= 0.45:
        conf_level = "Medium"
    else:
        conf_level = "Low"

    sources, _ = build_source_catalog(context_sections)

    # evidence_bullets: from actionable key_lines per source (same as LLM input); fallback to full content pick
    evidence_bullets: List[Dict[str, str]] = []
    for src in sources[:8]:
        key_lines = extract_key_lines_for_llm(src.get("content", ""), max_lines=12)
        content_for_pick = "\n".join(key_lines) if key_lines else src.get("content", "")
        best = _pick_best_line(content_for_pick)
        if not best:
            best = f'{src["doc_name"]} — {src["heading"]}'
        if len(best) > 160:
            best = best[:160].rstrip() + "..."
        evidence_bullets.append({"text": best, "source_id": src["source_id"]})

    # When only one source exists, ensure at least 2 bullets with same source_id (no N/A).
    if len(sources) >= 1 and len(evidence_bullets) < 2:
        valid_sid = sources[0]["source_id"]
        first_text = evidence_bullets[0]["text"] if evidence_bullets else ""
        key_lines_0 = extract_key_lines_for_llm(sources[0].get("content", ""), max_lines=12)
        content_second = "\n".join(key_lines_0) if key_lines_0 else sources[0].get("content", "")
        second_text = _pick_second_line(content_second, first_text)
        if not second_text:
            second_text = first_text
        if len(second_text) > 160:
            second_text = second_text[:160].rstrip() + "..."
        evidence_bullets.append({"text": second_text, "source_id": valid_sid})

    while len(evidence_bullets) < 2:
        if sources:
            # Never use "N/A" when sources exist; pad with first source (S1).
            valid_sid = sources[0]["source_id"]
            first_text = evidence_bullets[0]["text"] if evidence_bullets else ""
            key_lines_0 = extract_key_lines_for_llm(sources[0].get("content", ""), max_lines=12)
            content_second = "\n".join(key_lines_0) if key_lines_0 else sources[0].get("content", "")
            second_text = _pick_second_line(content_second, first_text) if content_second else ""
            if not second_text:
                second_text = first_text or "Review the retrieved runbook sections and follow the documented steps."
            if len(second_text) > 160:
                second_text = second_text[:160].rstrip() + "..."
            evidence_bullets.append({"text": second_text, "source_id": valid_sid})
        else:
            evidence_bullets.append({"text": "Review the retrieved runbook sections and follow the documented steps.", "source_id": "N/A"})

    # summary_steps: group by leading verb, dedupe; step + rationale (<=120) from evidence; source_ids from contributors
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for b in evidence_bullets[:8]:
        text = (b.get("text") or "").strip()
        sid = (b.get("source_id") or "").strip()
        if not text or sid == "N/A":
            continue
        key = _leading_verb_key(text)
        if key not in groups:
            groups[key] = []
        groups[key].append({"text": text, "source_id": sid})

    summary_steps: List[Dict[str, Any]] = []
    has_sources = bool(sources)
    for key in ("verify", "check", "confirm", "ensure", "retry", "restart", "reconnect", "disconnect", "open", "sign in", "sign-in", "other"):
        if key not in groups or not groups[key]:
            continue
        items = groups[key]
        raw_text = items[0]["text"]
        step = raw_text[:160].rstrip()
        if len(raw_text) > 160:
            step = step + "..."
        if has_sources:
            step_lower = step.lower()
            if not any(step_lower.startswith(v) for v in _DETERMINISTIC_STEP_VERBS):
                step = _normalize_deterministic_step(step)
        rationale = _extract_rationale(raw_text)
        source_ids = list(dict.fromkeys([x["source_id"] for x in items]))
        summary_steps.append({"step": step, "rationale": rationale, "source_ids": source_ids})
        if len(summary_steps) >= 5:
            break

    fallback_sids = [b["source_id"] for b in evidence_bullets if (b.get("source_id") or "").strip() != "N/A"][:3]
    while len(summary_steps) < 2:
        fallback_step = "Check the cited runbook steps." if has_sources else "Follow the cited runbook steps."
        summary_steps.append({
            "step": fallback_step,
            "rationale": "Evidence from retrieved sections.",
            "source_ids": fallback_sids if fallback_sids else [sources[0]["source_id"]] if sources else [],
        })

    return {
        "summary_steps": summary_steps[:5],
        "evidence_bullets": evidence_bullets[:8],
        "confidence_level": conf_level,
        "confidence_reason": conf_reason,
        "_retrieval_confidence_num": conf_num,
    }

# V2 intermediate schema: summary_steps + evidence_bullets (citations from evidence_bullets only).
# Validator checks evidence count/shape and valid source_ids; does NOT enforce distinct source_id coverage (1-2 sources OK).
def _validate_intermediate_v2(
    obj: Any,
    source_map: Dict[str, Dict[str, str]],
    key_lines_by_source_id: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "not_a_dict"

    def _normalize_quote(s: str) -> str:
        """Strip list prefixes (- , * , + , or N. numbering) for verbatim comparison; no other paraphrase."""
        t = (s or "").strip()
        t = re.sub(r"^[\-\*\+]\s+", "", t)
        t = re.sub(r"^\d+\.\s+", "", t)
        return t.strip()

    def _normalize_for_substring(s: str) -> str:
        """Strip list prefixes, collapse whitespace, lowercase for substring/grounding comparison."""
        t = (s or "").strip()
        t = re.sub(r"^[\-\*\+]\s+", "", t)
        t = re.sub(r"^\d+\.\s+", "", t)
        t = re.sub(r"\s+", " ", t).strip().lower()
        return t

    def _step_grounded_by_evidence(step: str, cited_evidence: List[str]) -> bool:
        """
        Step is grounded if either:
        1) Substring rule: normalized step is a substring of at least one cited evidence text, OR
        2) Stitch rule: step splits into 2-3 key phrases (>=6 chars), each phrase is substring of
           some cited evidence, and at most 2 distinct evidence texts are used.
        """
        if not cited_evidence:
            return False
        norm_ev = [_normalize_for_substring(ev) for ev in cited_evidence]
        norm_step = _normalize_for_substring(step)
        if not norm_step:
            return False
        # Substring rule
        if any(norm_step in ne for ne in norm_ev):
            return True
        # Stitch rule: split by ";", ",", " and " into phrases (>=6 chars)
        raw_phrases = re.split(r"[;,]+|\s+and\s+", step)
        phrases = []
        for p in raw_phrases:
            np = _normalize_for_substring(p.strip())
            if len(np) >= 6:
                phrases.append(np)
        phrases = phrases[:3]  # at most 3 phrases for stitch rule
        if not phrases:
            phrases = [norm_step]
        # Each phrase must appear in at least one evidence text
        phrase_sources: List[Set[int]] = []
        for ph in phrases:
            containing = {i for i, ne in enumerate(norm_ev) if ph in ne}
            if not containing:
                return False
            phrase_sources.append(containing)
        # At most 2 distinct evidence texts may cover all phrases
        n_ev = len(norm_ev)
        for i in range(n_ev):
            if all(i in phrase_sources[j] for j in range(len(phrases))):
                return True
        for i in range(n_ev):
            for j in range(i + 1, n_ev):
                if all((i in phrase_sources[k] or j in phrase_sources[k]) for k in range(len(phrases))):
                    return True
        return False

    for k in ["summary_steps", "evidence_bullets", "confidence_level", "confidence_reason"]:
        if k not in obj:
            return False, f"missing_field:{k}"

    # evidence_bullets: 2-8 items; each non-empty text and valid source_id (or N/A only if no sources)
    eb = obj.get("evidence_bullets")
    if not isinstance(eb, list) or not (2 <= len(eb) <= 8):
        return False, "evidence_bullets_count_out_of_range"
    has_sources = len(source_map) > 0
    for b in eb:
        if not isinstance(b, dict):
            return False, "evidence_bullet_not_object"
        if "key_line_index" in b:
            return False, "evidence_bullet_should_not_include_key_line_index_after_fill"
        text = (b.get("text") or "").strip()
        sid = (b.get("source_id") or "").strip()
        if not isinstance(b.get("text"), str) or not text:
            return False, "evidence_bullet_text_invalid"
        if not sid:
            return False, "evidence_bullet_source_id_invalid"
        if sid == "N/A":
            if has_sources:
                return False, "evidence_bullet_n/a_when_sources"
        elif sid not in source_map:
            return False, "evidence_bullet_source_id_not_in_sources"
        if key_lines_by_source_id is not None and sid != "N/A":
            allowed = key_lines_by_source_id.get(sid) or set()
            if allowed and text not in allowed:
                return False, "evidence_bullet_not_verbatim_key_line"

    # Build source_id -> evidence texts for grounding check
    evidence_texts_by_sid: Dict[str, List[str]] = {}
    for b in eb:
        sid = (b.get("source_id") or "").strip()
        if sid and sid != "N/A":
            t = (b.get("text") or "").strip()
            if t:
                evidence_texts_by_sid.setdefault(sid, []).append(t)

    # summary_steps: 2-5 items; each non-empty step, rationale; source_ids may be empty but must be subset of valid ids if present
    ss = obj.get("summary_steps")
    if not isinstance(ss, list) or not (2 <= len(ss) <= 5):
        return False, "summary_steps_count_out_of_range"
    valid_ids = set(source_map.keys())
    for s in ss:
        if not isinstance(s, dict):
            return False, "summary_step_not_object"
        step = (s.get("step") or "").strip()
        rationale = s.get("rationale")
        if rationale is not None and not isinstance(rationale, str):
            return False, "summary_step_rationale_not_string"
        if len((rationale or "")) > 120:
            return False, "summary_step_rationale_too_long"
        sids = s.get("source_ids")
        if not step:
            return False, "summary_step_step_empty"
        if not isinstance(sids, list):
            return False, "summary_step_source_ids_not_list"
        if not all(isinstance(x, str) for x in sids):
            return False, "summary_step_source_ids_not_strings"
        for x in sids:
            if x not in valid_ids:
                return False, "summary_step_source_id_not_in_sources"
        # Grounding: non-blocking warning only; step with valid source_ids is accepted even if not literally grounded
        if has_sources and sids:
            cited = [ev for sid in sids for ev in evidence_texts_by_sid.get(sid, [])]
            if not cited:
                logging.warning(
                    "summary_step_not_grounded_in_evidence: step has source_ids but no cited evidence text",
                    extra={"step_preview": step[:80] if step else ""},
                )
            elif not _step_grounded_by_evidence(step, cited):
                logging.warning(
                    "summary_step_not_grounded_in_evidence: step not substring/stitch of cited evidence (warning only)",
                    extra={"step_preview": step[:80] if step else ""},
                )

    cl = obj.get("confidence_level")
    if cl not in ("High", "Medium", "Low"):
        return False, "invalid_confidence_level"

    cr = obj.get("confidence_reason")
    if not isinstance(cr, str) or not cr.strip():
        return False, "confidence_reason_invalid"

    return True, ""

# Provide only extracted key_lines per source (no full content); LLM must output verbatim quotes from key_lines.
def _call_openai_intermediate(
    api_key: str, model: str, issue_text: str, context_sections: List[Dict],
    user_role: str = "Employee",
) -> Tuple[Dict[str, Any], Dict[str, Set[str]]]:
    """
    Call OpenAI to build intermediate (v2). Returns (intermediate_obj, key_lines_by_source_id).
    key_lines_by_source_id is used by _validate_intermediate_v2 to enforce verbatim evidence.
    """
    sources, _ = build_source_catalog(context_sections)
    # Pre-filter: drop sections whose heading describes actions that are already done
    # (the request has already been submitted by the time the bot runs).
    _STALE_HEADING_PREFIXES = (
        "submit", "identify the resource", "identify resource",
    )
    sources = [
        s for s in sources
        if not any(s.get("heading", "").lower().startswith(p) for p in _STALE_HEADING_PREFIXES)
    ]
    key_lines_by_source_id: Dict[str, Set[str]] = {}
    compact_sources: List[Dict[str, Any]] = []
    # Track which doc_paths have already had a [POLICY] line injected so that when
    # multiple sections from the same runbook are retrieved (e.g. Step 2 and Step 3
    # of rb-001) the identical Safety Notes policy line only appears once — on the
    # highest-ranked source.  build_source_catalog returns sources in rank order.
    seen_policy_docs: Set[str] = set()
    for s in sources:
        content = s.get("content", "")
        key_lines = extract_key_lines_for_llm(content, max_lines=12)
        # Inject the single most relevant Safety Notes policy line at index 0,
        # but only for the first (highest-ranked) source from each document.
        doc_path = s.get("doc_path", "")
        if doc_path not in seen_policy_docs:
            policy_ctx = _extract_policy_lines_from_section(content)
            relevant_policy = _pick_relevant_policy_lines(policy_ctx, issue_text)
            if relevant_policy:
                key_lines = [f"[POLICY] {relevant_policy[0]}"] + key_lines
                seen_policy_docs.add(doc_path)
        key_lines_by_source_id[s["source_id"]] = set(ln.strip() for ln in key_lines if ln.strip())
        compact_sources.append({
            "source_id": s["source_id"],
            "doc_name": s["doc_name"],
            "anchor": s["anchor"],
            "heading": s["heading"],
            "key_lines": key_lines,
        })

    system_msg = (
        "You are an internal IT helpdesk pipeline component. Extract-then-compose: steps MUST be derived from evidence key_lines only.\n"
        "Return STRICT JSON only (no markdown, no extra text).\n\n"
        "HARD RULES:\n"
        "- evidence_bullets: array of 3-8 objects, each { \"source_id\": string, \"key_line_index\": integer } ONLY. Do NOT include \"text\".\n"
        "  * key_line_index is 0-based into that source's key_lines array.\n"
        "  * For ANY source whose key_lines contains 2+ numbered items (\"1. ...\", \"2. ...\"), pick at least 2 indices from that source: "
        "index 0 (the prerequisite/gate) AND index 1 (the main action). Do NOT pick only index 0 and ignore the rest.\n"
        "  * EXCEPTION — [POLICY] source: if key_lines[0] starts with '[POLICY]', pick at least 3 indices from that source: "
        "0 ([POLICY] constraint), 1 (first procedural step), and 2 (second procedural step, if it exists).\n"
        "  * This applies regardless of domain: access runbooks (confirm approval → add user), VPN runbooks (confirm SSO → check admin console), MFA runbooks, etc.\n"
        "- Evidence must cite at least 2 distinct source_ids when multiple sources are provided.\n"
        "- After selecting evidence_bullets, you may ONLY use those selected lines to write summary_steps.\n"
        "- summary_steps: each step MUST be derived ONLY from the key_lines referenced by evidence_bullets (extract-then-compose).\n"
        "  * DEDUPLICATION: If 2+ evidence bullets describe the SAME action concept "
        "(e.g. 'restart VPN', 'close and reopen VPN', 'reconnect VPN' are all the same concept), "
        "merge them into ONE step that cites ALL their source_ids. Do NOT produce separate steps for the same concept.\n"
        "  * PHASE SEPARATION (CRITICAL): Do NOT merge steps that belong to different workflow phases. "
        "For example, 'verify approval' is a different phase from 'provision access / add user to group' — keep them as separate steps. "
        "Always produce at least 2 steps when the evidence covers multiple phases (e.g. approval → provisioning → verification).\n"
        "  * PREFERRED: step is a substring or light compression of ONE cited evidence line (keep verb + object + condition).\n"
        "  * ALLOWED: step stitched from key phrases from 2+ cited lines when they describe the same concept or sequential sub-steps.\n"
        "  * Each step MUST start with a concrete verb: Confirm, Verify, Check, Ask, Add, Remove, Retry, Restart, Reconnect, Disconnect, "
        "Open, Close, Escalate, Ensure, Sign in, Have, Update, Set, Grant, Apply, Configure.\n"
        "  * DETAIL PRESERVATION: When evidence contains substeps or conditions (\"for X, do Y\"), preserve them using semicolons.\n"
        "  * PARAMETERIZATION: Incorporate concrete values from the user request (resource name, access level, duration) into steps.\n"
        "  * No new actions: steps cannot mention operations not present in the cited evidence.\n"
        "- Each step's source_ids MUST include ALL evidence_bullets that were merged into that step.\n"
        "- rationale is optional (may be empty string). Only add rationale when evidence contains a clear reason/explanation.\n"
        "- Prefer sources whose heading contains Step, Troubleshooting, Common Issues.\n"
        "POLICY LINE RULE: Some sources have a key_line at index 0 tagged '[POLICY] ...'. "
        "This is a hard Safety Notes requirement from that specific runbook (e.g. '[POLICY] Write/admin access (any tier): manager + resource owner + Security'). "
        "When a [POLICY] line is present: (1) always include it as an evidence_bullet, "
        "(2) incorporate EVERY party/requirement it lists into the step — if [POLICY] says 'A + B + C', your step MUST mention A, B, AND C. "
        "Self-check: count the '+'-separated parties in the [POLICY] line and verify your step names each one. "
        "(3) treat it as the prerequisite gate; the next numbered item is the main action. "
        "(4) If the [POLICY] line contains '(any tier)', the requirement is UNCONDITIONAL for every resource tier — "
        "do NOT add 'if required', 'if applicable', 'if restricted', 'for restricted resources', or any conditional qualifier. "
        "Even if other evidence bullets contain conditional phrasing (e.g. 'Security approval (for restricted resources)'), "
        "the [POLICY] '(any tier)' mandate overrides it — write the step as if the requirement always applies. "
        "Example: [POLICY] 'Write/admin access (any tier): manager + resource owner + Security (or equivalent)' → "
        "step must say 'Confirm manager, resource owner, AND Security approval' — not just 2 of the 3.\n"
        "STALE-ACTION RULE: The request has already been submitted (this IS the issue form). "
        "Do NOT generate steps about 'submit the request', 'fill out the form', 'complete the intake', "
        "or 'include resource / access level / justification / approver / duration in the request' — "
        "all of that information is already captured in the submitted form. "
        "If an evidence bullet is from a section titled 'Submit...' or 'Identify...', skip it entirely. "
        "Focus only on what happens NEXT: approval, provisioning, verification.\n"
        "RELEVANCE RULE: If an evidence bullet's content is clearly about a different domain than the user's request "
        "(e.g. 'Confirm start date, location, employment type' for an access-grant request; or VPN steps for an MFA request), "
        "do NOT generate a step from it — skip that evidence bullet entirely.\n"
        "GROUNDING RULE: Only name specific approvers, systems, or parties if they appear "
        "explicitly in your cited key_lines. Do not infer or add information not present in the evidence.\n\n"
        "GOOD example (access — multi-item source): S2 key_lines[0]=\"1. Confirm approval present.\", key_lines[1]=\"2. Add user to group; set expiration.\"\n"
        "  -> evidence: [{S2,0},{S2,1}]  -> step: \"Confirm approval in ticket; add user to correct group; set 7-day expiration\" citing [S2]\n"
        "GOOD example (VPN — multi-item source): S1 key_lines[0]=\"1. Confirm SSO sign-in.\", key_lines[1]=\"2. Check admin console: account enabled, entitlement, reason codes.\"\n"
        "  -> evidence: [{S1,0},{S1,1}]  -> step: \"Confirm SSO sign-in; check admin console for account status, entitlement, and auth failure reason codes\" citing [S1]\n"
        "GOOD example (deduplication): S2=\"Restart VPN client service\", S3=\"Close VPN client, reopen it\", S5=\"Retry after restarting VPN app\"\n"
        "  -> all describe 'restart/reconnect VPN' -> ONE step: \"Restart VPN client; sign out and sign back in; close and reopen if needed\" citing [S2,S3,S5]\n"
        "BAD example: 3 separate steps for 'restart', 'close/reopen', 'retry' — they are the same concept.\n\n"
        "Output schema (v2):\n"
        "evidence_bullets: array of 3-8 objects, each { \"source_id\": string, \"key_line_index\": integer }.\n"
        "summary_steps: array of 2-5 objects, each { \"step\": string, \"rationale\": string (optional, <=120 chars), \"source_ids\": string[] }.\n"
        "confidence_level: High | Medium | Low. confidence_reason: short string.\n"
    )

    _role_framing = (
        "ROLE-AWARE FRAMING: The viewer is an IT Admin processing this ticket. "
        "Write summary_steps as a concrete action checklist — each step is something the IT Admin should DO "
        "based on the runbook evidence (e.g. verify, confirm, execute, provision, check). "
        "Use technical detail from the evidence; do not soften into passive language."
        if user_role == "IT Admin" else
        "ROLE-AWARE FRAMING: The viewer is the requester. "
        "Write summary_steps from their perspective — what they should EXPECT to happen and how to track progress. "
        "Focus on: what approvals are pending, what the outcome will be, how to follow up on the ticket."
    )

    user_msg = (
        f"User role: {user_role}\n"
        f"{_role_framing}\n\n"
        f"User request:\n{issue_text}\n\n"
        f"Sources (each has key_lines; index 0 may be a [POLICY] line — see POLICY LINE RULE):\n"
        f"{json.dumps(compact_sources, ensure_ascii=False)}\n\n"
        "Return JSON with keys: summary_steps, evidence_bullets (each { source_id, key_line_index } only), confidence_level, confidence_reason."
    )

    raw = call_openai_chat(
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=650,
        temperature=0.2,
    )

    key_lines_list_by_source_id: Dict[str, List[str]] = {s["source_id"]: s["key_lines"] for s in compact_sources}

    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            obj = json.loads(m.group(0))
        else:
            raise

    if isinstance(obj, dict):
        eb = obj.get("evidence_bullets")
        if eb is None or not isinstance(eb, list):
            raise ValueError("evidence_bullets missing or not list")
        if len(eb) < 2 or len(eb) > 8:  # accept 2 as fallback minimum; prefer 3+
            raise ValueError("evidence_bullets must contain 2-8 items")

    # Fill evidence_bullets from key_line_index; LLM returns only source_id + key_line_index
    eb = obj.get("evidence_bullets") if isinstance(obj, dict) else None
    if isinstance(eb, list) and len(eb) >= 2:
        filled_evidence: List[Dict[str, Any]] = []
        for i, bullet in enumerate(eb):
            if not isinstance(bullet, dict):
                raise ValueError(f"evidence_bullet[{i}] not an object")
            if "key_line_index" not in bullet:
                raise ValueError(f"evidence_bullet[{i}] missing key_line_index (output must be index-only)")
            sid = (bullet.get("source_id") or "").strip()
            if sid not in key_lines_list_by_source_id:
                raise ValueError(f"evidence_bullet[{i}] source_id '{sid}' not in compact_sources")
            key_lines = key_lines_list_by_source_id[sid]
            n = len(key_lines)
            idx_raw = bullet.get("key_line_index")
            if not isinstance(idx_raw, int):
                raise ValueError(f"evidence_bullet[{i}] key_line_index must be int, got {type(idx_raw).__name__}")
            if 0 <= idx_raw < n:
                resolved_idx = idx_raw
            elif 1 <= idx_raw <= n:
                resolved_idx = idx_raw - 1
            else:
                raise ValueError(f"evidence_bullet[{i}] key_line_index {idx_raw} out of range for source {sid} (0..{n - 1} or 1..{n})")
            text = key_lines[resolved_idx]
            filled_evidence.append({"text": text, "source_id": sid})
        obj["evidence_bullets"] = filled_evidence

    return obj, key_lines_by_source_id

# 1. det for default, 2. if use_llm=false or openai fail, fall back to det 3. if use_llm, call LLM then _validate_intermediate_v2; if old format (bullets) or invalid, fall back to det
def build_intermediate(
    context_sections: List[Dict],
    issue_text: str,
    use_llm: bool,
    user_role: str = "Employee",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Unified intermediate builder (v2 schema: summary_steps + evidence_bullets).
    Returns: (intermediate, meta). meta includes used_llm(bool), fallback_reason(str).
    """
    det = _deterministic_intermediate(context_sections, issue_text)

    if not use_llm:
        det.pop("_retrieval_confidence_num", None)
        return det, {"used_llm": False, "fallback_reason": ""}

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        det.pop("_retrieval_confidence_num", None)
        return det, {"used_llm": False, "fallback_reason": "no_openai_api_key"}

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    _, source_map = build_source_catalog(context_sections)

    try:
        obj, key_lines_by_source_id = _call_openai_intermediate(api_key, model, issue_text, context_sections, user_role=user_role)
        # Reject old format (bullets) so we always use v2
        if isinstance(obj, dict) and "bullets" in obj and "evidence_bullets" not in obj:
            det.pop("_retrieval_confidence_num", None)
            return det, {"used_llm": False, "fallback_reason": "invalid_intermediate:old_format_bullets"}
        ok, reason = _validate_intermediate_v2(obj, source_map, key_lines_by_source_id=key_lines_by_source_id)
        if not ok:
            print(json.dumps({"llm_obj": obj, "invalid_reason": reason}, indent=2))
            eb = obj.get("evidence_bullets") or []
            sid_to_texts: Dict[str, List[str]] = {}
            for b in eb:
                sid = (b.get("source_id") or "").strip()
                if sid and sid != "N/A":
                    t = (b.get("text") or "").strip()
                    if t:
                        sid_to_texts.setdefault(sid, []).append(t)
            for i, s in enumerate(obj.get("summary_steps") or []):
                step_text = (s.get("step") or "").strip()
                cited = s.get("source_ids") or []
                cited_evidence = [t for sid in cited for t in sid_to_texts.get(sid, [])]
                print(f"[build_intermediate] step[{i}] step={step_text!r} source_ids={cited} cited_evidence={cited_evidence}")
            det.pop("_retrieval_confidence_num", None)
            return det, {"used_llm": False, "fallback_reason": f"invalid_intermediate:{reason}"}
        obj.pop("clarifying_question", None)
        return obj, {"used_llm": True, "fallback_reason": ""}
    except Exception as e:
        det.pop("_retrieval_confidence_num", None)
        return det, {"used_llm": False, "fallback_reason": f"llm_error:{str(e)}"}

# ---------------------------
# Proposal Builder (LLM propose, guarded)
# ---------------------------

def validate_comment_summary(comment_summary: str, issue_text_normalized: str) -> Tuple[bool, str]:
    """
    Validate that LLM-proposed comment_summary does not introduce new facts.
    Returns (ok, reason). reason is empty when ok is True.
    """
    if not isinstance(comment_summary, str) or not comment_summary.strip():
        return True, ""
    cs = comment_summary.strip()
    if len(cs) > 400:
        return False, "comment_summary_too_long"
    issue_lower = (issue_text_normalized or "").lower()

    # (b) No user-ID-like tokens unless present in issue
    for m in re.finditer(r"\bu\d{3,}\b", cs, re.IGNORECASE):
        token = m.group(0).lower()
        if token not in issue_lower:
            return False, "new_facts:user_id"

    # (c) No quoted folder/resource names (double, single, or inline backticks) unless in issue
    for m in re.finditer(r'["\']([^"\']+)["\']', cs):
        quoted = m.group(1).strip()
        if len(quoted) > 2 and quoted.lower() not in issue_lower:
            return False, "new_facts:quoted_entity"
    # Inline backticks only (exclude code fences ```): `([^`]+)`
    for m in re.finditer(r"(?<!`)`([^`]+)`(?!`)", cs):
        quoted = m.group(1).strip()
        if len(quoted) > 2 and quoted.lower() not in issue_lower:
            return False, "new_facts:quoted_entity"

    # (d) No duration/time windows unless in issue (e.g. "30 days", "2 weeks")
    duration_pat = re.compile(r"\b(\d+\s*(?:days?|weeks?|months?|hours?))\b", re.IGNORECASE)
    for m in duration_pat.finditer(cs):
        if m.group(0).lower() not in issue_lower:
            return False, "new_facts:duration"

    # (e) No new capitalized multi-word entities (simple: words Cap Cap) unless substring in issue
    cap_phrase = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
    for m in cap_phrase.finditer(cs):
        phrase = m.group(1)
        if len(phrase) > 3 and phrase.lower() not in issue_lower:
            return False, "new_facts:capitalized_entity"

    return True, ""


def _deterministic_comment_summary(intermediate: Optional[Dict] = None, proposed_actions: Optional[List[str]] = None) -> str:
    """Build a safe comment_summary from intermediate summary_steps or proposed_actions (no LLM)."""
    if intermediate:
        steps = intermediate.get("summary_steps") or []
        parts = []
        for s in steps[:5]:
            if isinstance(s, dict):
                step = (s.get("step") or "").strip()
                if step:
                    parts.append(step)
        if parts:
            return ("Proposed: " + "; ".join(parts))[:300]
    if proposed_actions:
        return ("Proposed: " + "; ".join(proposed_actions))[:300]
    return "Proposed: Follow the cited runbook steps."


def _validate_proposal(obj: Any) -> Tuple[bool, str]:
    """
    Proposal is intentionally narrow and safe.
    Allowed keys: comment_summary(str), assignees(list[str]).
    Everything else will be ignored by guard anyway.
    """
    if not isinstance(obj, dict):
        return False, "not_a_dict"

    # comment_summary is optional but if present must be short
    if "comment_summary" in obj:
        cs = obj.get("comment_summary")
        if not isinstance(cs, str):
            return False, "comment_summary_not_string"
        if len(cs) > 400:
            return False, "comment_summary_too_long"

    # assignees optional
    if "assignees" in obj:
        a = obj.get("assignees")
        if not isinstance(a, list):
            return False, "assignees_not_list"
        if not all(isinstance(x, str) for x in a):
            return False, "assignees_not_strings"
        if len(a) > 10:
            return False, "assignees_too_many"

    return True, ""

def _call_openai_proposal(api_key: str, model: str, issue_text: str, triage: Dict[str, str], intermediate: Dict[str, Any]) -> Dict[str, Any]:
    """
    LLM propose a human-readable comment_summary + optional assignees.
    IMPORTANT:
    - LLM does NOT decide risk/approval/labels.
    - Output JSON only.
    """
    # v2: use summary_steps for plan summary
    summary_steps = intermediate.get("summary_steps") or []
    bullets_text = "\n".join([
        f"- {(s.get('step') or '')} — {(s.get('rationale') or '')}" if isinstance(s, dict) else str(s)
        for s in summary_steps[:5]
    ])
    if not bullets_text and intermediate.get("evidence_bullets"):
        bullets_text = "\n".join([
            f"- {(b.get('text','') if isinstance(b, dict) else str(b))}"
            for b in (intermediate.get("evidence_bullets") or [])[:5]
        ])

    system_msg = (
        "You are an IT helpdesk assistant that writes a one-sentence request summary for a GitHub comment.\n"
        "Return STRICT JSON only. No markdown.\n"
        "Allowed keys:\n"
        "- comment_summary: a complete one-sentence summary of what the user is requesting (target 1-2 sentences, max 400 chars)\n"
        "- assignees: optional list of GitHub usernames (strings), usually empty\n"
        "Rules:\n"
        "- Always include: what they need, what resource/system (exact name if given), and the reason.\n"
        "- If a duration is mentioned (e.g. '7 days', '2 weeks'), always include it.\n"
        "- Do not invent facts. Only use information present in the issue.\n"
        "- Do not include labels/risk/approval in the output.\n"
    )

    user_msg = (
        f"User issue:\n{issue_text}\n\n"
        f"Triage:\ncategory={triage.get('category')} priority={triage.get('priority')}\n\n"
        f"Evidence bullets:\n{bullets_text}\n\n"
        "Return JSON."
    )

    raw = call_openai_chat(
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=120,
        temperature=0.2,
    )

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            return json.loads(m.group(0))
        raise

def build_proposal(
    issue_text: str,
    triage: Dict[str, str],
    intermediate: Dict[str, Any],
    use_llm: bool,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns: (proposal, meta)
    proposal is optional dict with keys comment_summary/assignees.
    meta includes used_llm and fallback_reason.
    """
    if not use_llm:
        return None, {"used_llm": False, "fallback_reason": ""}

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, {"used_llm": False, "fallback_reason": "no_openai_api_key"}

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    try:
        obj = _call_openai_proposal(api_key, model, issue_text, triage, intermediate)
        ok, reason = _validate_proposal(obj)
        if not ok:
            return None, {"used_llm": False, "fallback_reason": f"invalid_proposal:{reason}"}
        return obj, {"used_llm": True, "fallback_reason": ""}
    except Exception as e:
        return None, {"used_llm": False, "fallback_reason": f"llm_error:{str(e)}"}

def merge_and_guard_proposed_struct(
    base_struct: Dict[str, Any],
    triage: Dict[str, Any],
    mode: str,
    proposal: Optional[Dict[str, Any]] = None,
    issue_text_normalized: str = "",
    proposal_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Guard rail:
    - NEVER trust LLM for risk_level / needs_approval / approval_role_required / labels_to_add.
    - Only allow LLM comment_summary if it passes validate_comment_summary (no new facts).
    - On validation failure, use deterministic comment_summary and set proposal_meta.fallback_reason.
    """
    out = dict(base_struct or {})

    # Deterministic labels override (enterprise safe) — always compute; multi-label cat: from triage["categories"]
    categories = triage.get("categories") or [triage.get("category", "Other")]
    categories = [c for c in categories if (c or "").strip()]
    if not categories:
        categories = ["Other"]
    prio = triage.get("priority", "Low")
    status = "status:pending-approval" if out.get("needs_approval") else "status:triaged"
    cat_labels = [f"cat:{c}" for c in categories]
    out["labels_to_add"] = cat_labels + [f"prio:{prio}", status]

    # LLM-proposed comment summary: only use if validation passes (no invented entities/facts)
    if proposal and isinstance(proposal, dict):
        cs = proposal.get("comment_summary")
        if isinstance(cs, str) and cs.strip():
            ok, reason = validate_comment_summary(cs, issue_text_normalized)
            if ok:
                out["comment_summary"] = cs.strip()[:300]
            else:
                # Keep out["comment_summary"] from base_struct (deterministic); record rejection reason
                if isinstance(proposal_meta, dict):
                    proposal_meta["fallback_reason"] = proposal_meta.get("fallback_reason") or f"invalid_proposal:{reason}"

        # assignees: keep empty unless you explicitly allowlist later
        # If you want allowlist:
        # allowed_assignees = set(["oncall-engineer", "it-admin-1"])
        # a = proposal.get("assignees")
        # if isinstance(a, list):
        #     out["assignees"] = [x for x in a if isinstance(x, str) and x in allowed_assignees][:10]

    return out

def call_openai_chat(api_key: str, model: str, messages: List[Dict], max_tokens: int = 500, temperature: float = 0.3) -> str:
    """
    Minimal OpenAI Chat Completions call using stdlib urllib (no external deps).
    Returns assistant text.
    """
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            parsed = json.loads(body)
            return parsed["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenAI HTTPError {e.code}: {err}") from e
    except Exception as e:
        raise RuntimeError(f"OpenAI request failed: {str(e)}") from e

def answer_from_intermediate(intermediate: Dict[str, Any], source_map: Optional[Dict[str, Dict[str, str]]] = None) -> Tuple[str, List[str]]:
    summary_steps = intermediate.get("summary_steps") or []
    answer_lines = ["Here’s what the runbooks suggest (ACL-filtered):"]
    for s in summary_steps:
        if isinstance(s, dict):
            step = (s.get("step") or "").strip()
            rationale = (s.get("rationale") or "").strip()
            source_ids = s.get("source_ids") or []
            citation_suffix = ""
            if source_map and source_ids:
                cite_parts = []
                for sid in source_ids:
                    if sid in source_map:
                        meta = source_map[sid]
                        tier = meta.get("tier") or ""
                        doc_anchor = (meta.get("doc_name") or "") + (meta.get("anchor") or "")
                        cite_parts.append(f"{tier}:{doc_anchor}" if tier else doc_anchor)
                if cite_parts:
                    citation_suffix = " (" + ", ".join(cite_parts) + ")"
            if step:
                if rationale:
                    answer_lines.append(f"- {step} — {rationale}{citation_suffix}")
                else:
                    answer_lines.append(f"- {step}{citation_suffix}")

    # Demo: do not show clarifying question in answer or in proposed_actions/comment_summary

    # proposed_actions from summary_steps.step (up to 5), non-empty, de-duplicated
    raw_steps = []
    for s in (summary_steps or [])[:5]:
        if isinstance(s, dict):
            step = (s.get("step") or "").strip()
            if step:
                raw_steps.append(step)
    seen: Set[str] = set()
    proposed_actions = []
    for step in raw_steps:
        if step not in seen:
            seen.add(step)
            proposed_actions.append(step)

    if not proposed_actions:
        proposed_actions = ["Follow the cited runbook steps"]

    return "\n".join(answer_lines), proposed_actions


# ---------------------------
# main() helpers
# ---------------------------

def _exit_with_error(
    message: str, debug_error: str, code: int = 1, proposed_actions: Optional[List[str]] = None, **debug_extra: Any
) -> None:
    """Print JSON error payload and exit. Used for CLI/validation failures."""
    payload = {
        "answer": message,
        "citations": [],
        "triage": {"category": "Other", "priority": "Low"},
        "retrieval_confidence": 0.0,
        "proposed_actions": proposed_actions if proposed_actions is not None else [],
        "debug": {"error": debug_error, **debug_extra},
    }
    print(json.dumps(payload, indent=2))
    sys.exit(code)


def _finalize_audit(
    audit_record: Dict,
    audit_path: Path,
    repo_root: Path,
    start_time_perf: float,
) -> None:
    """Set latency_ms and append audit record once."""
    import time as _time
    from . import audit
    latency_ms = round((_time.perf_counter() - start_time_perf) * 1000)
    audit_record["latency_ms"] = latency_ms
    audit.append_jsonl(audit_record, path=audit_path, repo_root=repo_root)


def _maybe_post_rejection_comment(
    github_bot: Any, repo: str, issue_number: int, execution_result: str
) -> None:
    """Post a rejection comment only for these execution_result values."""
    if execution_result in (
        "rejected_employee_approval",
        "rejected_l2_requires_it_admin",
        "rejected_l1_requires_engineer_or_admin",
        "approver_not_in_directory",
        "invalid_plan_format",
        "no_proposed_plan",
    ):
        github_bot.post_comment(repo, issue_number, _rejection_comment_message(execution_result))


def _require_github_args_or_exit(args: Any) -> None:
    if args.mode == "github" and (not args.repo or args.issue_number is None):
        _exit_with_error(
            "Error: --repo and --issue_number are required when --mode github",
            "github_requires_repo_and_issue",
        )


def _get_issue_text_or_exit(args: Any) -> Tuple[str, str, Optional[str]]:
    """Returns (issue_text, issue_text_source, issue_author_login or None). Author login is set when mode=github and issue was fetched from API."""
    issue_text = (args.issue or "").strip()
    issue_text_source = "cli_arg" if issue_text else ""
    issue_author_login: Optional[str] = None
    if args.mode == "github" and not issue_text:
        from . import github_bot
        try:
            gh_issue = github_bot.get_issue(args.repo, args.issue_number)
            title = (gh_issue.get("title") or "").strip()
            body = (gh_issue.get("body") or "").strip()
            issue_text = (title + "\n\n" + body).strip() if body else title
            issue_text_source = "github_issue"
            issue_author_login = (gh_issue.get("user") or {}).get("login") or ""
        except Exception as e:
            _exit_with_error(
                f"Error: --issue is missing and failed to read GitHub issue text: {str(e)}",
                "github_issue_fetch_failed",
            )
    if not issue_text:
        _exit_with_error(
            "Error: --issue is required in --mode cli (or provide --mode github with a valid issue_number).",
            "missing_issue_text",
        )
    return issue_text, issue_text_source, issue_author_login


def _load_directory_or_exit(repo_root: Path) -> Tuple[Dict, Dict]:
    directory_path = repo_root / "workflows" / "directory.csv"
    if not directory_path.exists():
        _exit_with_error(
            f"Error: Directory file not found at {directory_path}",
            "directory_not_found",
            proposed_actions=["Check directory.csv path"],
        )
    return load_directory(str(directory_path))


def _resolve_user_or_exit(
    args: Any, directory: Dict, by_github_username: Dict, issue_author_login: Optional[str] = None
) -> Tuple[str, List[str]]:
    """Resolve role and allowed_tiers. In GitHub mode, if --user_id is missing, resolve from issue author via directory."""
    if args.mode == "github" and not (args.user_id or "").strip():
        if issue_author_login and (issue_author_login.strip().lower() in by_github_username):
            u = by_github_username[issue_author_login.strip().lower()]
            args.user_id = u["user_id"]
            ent = directory.get(args.user_id)
            if ent:
                return ent["role"], ent["allowed_tiers"]
        args.user_id = ""
        setattr(args, "_github_author_unresolved", True)
        return ("Unknown", ["public"])
    if not (args.user_id or "").strip():
        _exit_with_error(
            "Error: --user_id is required in --mode cli.",
            "user_id_required_cli",
            proposed_actions=["Provide --user_id or run in --mode github with issue author in directory"],
        )
    user_info = resolve_user(args.user_id, directory, args.role_override)
    if not user_info:
        _exit_with_error(
            f"Error: User ID '{args.user_id}' not found in directory",
            "user_not_found",
            proposed_actions=["Provide valid user_id or use --role_override"],
            user_id=args.user_id,
        )
    return user_info["role"], user_info["allowed_tiers"]


def _load_sections(repo_root: Path, allowed_tiers: List[str]) -> List[Dict]:
    return load_allowed_documents(allowed_tiers, repo_root / "docs")


def _run_retrieval(
    args: Any, issue_text: str, all_sections: List[Dict], repo_root: Path
) -> Tuple[List[Dict], Dict[str, Any]]:
    from . import retrieval as retrieval_mod
    requested_retriever = getattr(args, "retriever", "keyword")
    effective_retriever = requested_retriever
    index_bundle = None
    fallback_reason = ""
    if requested_retriever in ("vector", "hybrid"):
        try:
            index_bundle = retrieval_mod.build_or_load_vector_index(
                all_sections, repo_root / "workflows", rebuild=args.rebuild_index
            )
        except Exception as e:
            effective_retriever = "keyword"
            fallback_reason = f"vector_index_unavailable:{e!s}" if str(e).strip() else "vector_index_unavailable"
            if os.environ.get("RETRIEVAL_STRICT_HYBRID") and requested_retriever == "hybrid":
                raise RuntimeError(f"Hybrid requested but vector index unavailable: {fallback_reason}") from e
    if index_bundle is None and requested_retriever in ("vector", "hybrid"):
        effective_retriever = "keyword"
        if not fallback_reason:
            fallback_reason = "vector_index_unavailable"
    retrieved, retriever_debug = retrieval_mod.retrieve(
        issue_text,
        all_sections,
        top_k=args.top_k,
        retriever_type=effective_retriever,
        candidate_k=args.candidate_k,
        index_bundle=index_bundle,
        hybrid_alpha=args.hybrid_alpha,
        troubleshoot_bias=not args.no_troubleshoot_bias,
    )
    retriever_debug["requested_retriever"] = requested_retriever
    retriever_debug["effective_retriever"] = effective_retriever
    retriever_debug["fallback_reason"] = fallback_reason if effective_retriever != requested_retriever else ""
    return retrieved, retriever_debug


def _citations_from_intermediate(intermediate: Dict[str, Any], retrieved: List[Dict]) -> List[Dict]:
    """Build citations list from evidence_bullets' source_ids only (order preserved, de-duplicated)."""
    source_id_to_section = {f"S{i}": s for i, s in enumerate(retrieved, start=1)}
    seen: Set[str] = set()
    ordered_ids: List[str] = []
    for b in intermediate.get("evidence_bullets") or []:
        if not isinstance(b, dict):
            continue
        sid = (b.get("source_id") or "").strip()
        if sid and sid != "N/A" and sid not in seen and sid in source_id_to_section:
            seen.add(sid)
            ordered_ids.append(sid)
    citations = []
    for sid in ordered_ids:
        s = source_id_to_section[sid]
        citations.append({
            "doc": s["doc_path"],
            "section": s.get("heading", ""),
            "anchor": s.get("anchor", ""),
            "tier": s.get("tier", ""),
        })
    return citations


def _citations_from_retrieved(retrieved: List[Dict]) -> List[Dict]:
    """Return citations-style list for all retrieved sections (doc, section, anchor, tier), in order."""
    return [
        {"doc": s["doc_path"], "section": s.get("heading", ""), "anchor": s.get("anchor", ""), "tier": s.get("tier", "")}
        for s in retrieved
    ]


def _build_answer_and_actions(
    args: Any, issue_text: str, retrieved: List[Dict], issue_text_source: str = "cli_arg",
    issue_text_raw: str = "", user_role: str = "Employee",
) -> Tuple[Dict, Dict, Dict, Optional[Dict], Dict]:
    _, source_map = build_source_catalog(retrieved)
    use_llm = bool(args.llm_intermediate)
    intermediate, intermediate_meta = build_intermediate(retrieved, issue_text, use_llm=use_llm, user_role=user_role)
    answer_text, proposed_actions = answer_from_intermediate(intermediate, source_map=source_map)

    top1, top2, margin, n_results = _retrieval_confidence_signals(retrieved)
    retrieval_conf, confidence_reason = confidence_from_top1_margin(top1, top2, margin, n_results)

    # Align intermediate confidence with retrieval_confidence (single source of truth)
    intermediate["confidence_level"] = (
        "High" if retrieval_conf >= 0.70 else
        "Medium" if retrieval_conf >= 0.45 else
        "Low"
    )
    intermediate["confidence_reason"] = confidence_reason

    answer_data = {
        "answer": answer_text,
        "citations": _citations_from_intermediate(intermediate, retrieved),
        "confidence": retrieval_conf,
        "confidence_reason": confidence_reason,
        "proposed_actions": proposed_actions,
        "intermediate": intermediate,
        "intermediate_meta": intermediate_meta,
    }
    form_fields = extract_issue_form_fields(issue_text_raw) if issue_text_source == "github_issue" else {}
    triage_data = triage_issue(issue_text, source=issue_text_source or "cli_arg", form_fields=form_fields)
    proposed_actions_struct = build_proposed_actions_struct(triage_data, answer_data["proposed_actions"])
    proposal, proposal_meta = build_proposal(
        issue_text=issue_text, triage=triage_data, intermediate=intermediate, use_llm=bool(args.llm_propose)
    )
    proposed_actions_struct = merge_and_guard_proposed_struct(
        base_struct=proposed_actions_struct,
        triage=triage_data,
        mode=args.mode,
        proposal=proposal,
        issue_text_normalized=issue_text,
        proposal_meta=proposal_meta,
    )
    return answer_data, triage_data, proposed_actions_struct, proposal, proposal_meta


def _build_output_json(
    args: Any,
    answer_data: Dict,
    triage_data: Dict,
    proposed_actions_struct: Dict,
    proposal: Optional[Dict],
    proposal_meta: Dict,
    role: str,
    allowed_tiers: List[str],
    issue_text_source: str,
    issue_text_raw: str,
    issue_text_normalized: str,
    retrieved: List[Dict],
    retriever_debug: Dict,
) -> Dict:
    debug_retrieved = []
    for s in retrieved:
        entry = {"doc": s["doc_path"], "section": s["heading"], "tier": s["tier"], "score": s.get("score", 0)}
        if "final_score" in s:
            entry["final_score"] = s["final_score"]
        if "keyword_score" in s:
            entry["keyword_score"] = s["keyword_score"]
        if "keyword_norm" in s:
            entry["keyword_norm"] = s["keyword_norm"]
        if "vector_score" in s:
            entry["vector_score"] = s["vector_score"]
        if "heading_bias" in s:
            entry["heading_bias"] = s["heading_bias"]
        if "section_penalty" in s:
            entry["section_penalty"] = s["section_penalty"]
        debug_retrieved.append(entry)
    return {
        "answer": answer_data["answer"],
        "citations": answer_data["citations"],
        "retrieved_citations_topk": _citations_from_retrieved(retrieved),
        **({"intermediate": answer_data.get("intermediate", {})} if args.llm_intermediate else {}),
        **({"intermediate_meta": answer_data.get("intermediate_meta", {})} if args.llm_intermediate else {}),
        **({"proposal": proposal} if args.llm_propose else {}),
        **({"proposal_meta": proposal_meta} if args.llm_propose else {}),
        "triage": triage_data,
        "triage_method": "keyword",
        "retrieval_confidence": answer_data["confidence"],
        "proposed_actions": answer_data["proposed_actions"],
        "proposed_actions_struct": proposed_actions_struct,
        "debug": {
            "user_id": args.user_id,
            "role": role,
            "allowed_tiers": allowed_tiers,
            "issue_text_source": issue_text_source,
            "issue_text_preview": issue_text_normalized[:200],
            "issue_text_preview_raw": issue_text_raw[:200],
            "issue_text_normalized": issue_text_normalized,
            "issue_text_raw": issue_text_raw,
            "retrieved": debug_retrieved,
            "llm_propose": bool(args.llm_propose),
             # --- LLM intermediate telemetry (truthy even when LLM falls back) ---
            "llm_intermediate_requested": bool(args.llm_intermediate),
            "llm_intermediate_used": bool((answer_data.get("intermediate_meta") or {}).get("used_llm", False)),
            "llm_intermediate_fallback_reason": (answer_data.get("intermediate_meta") or {}).get("fallback_reason", ""),
            # --- Retrieval trace (requested vs effective, hybrid proof) ---
            "requested_retriever": retriever_debug.get("requested_retriever", retriever_debug.get("retriever_type", "keyword")),
            "effective_retriever": retriever_debug.get("effective_retriever", retriever_debug.get("retriever_type", "keyword")),
            "retriever_type": retriever_debug.get("retriever_type", "keyword"),
            "vector_index_loaded": retriever_debug.get("vector_index_loaded", False),
            "vector_index_info": retriever_debug.get("vector_index_info"),
            "embedding_calls": retriever_debug.get("embedding_calls", 0),
            "dense_topk_size": retriever_debug.get("dense_topk_size"),
            "keyword_topk_size": retriever_debug.get("keyword_topk_size"),
            "merge_method": retriever_debug.get("merge_method"),
            "hybrid_alpha": retriever_debug.get("hybrid_alpha"),
            "alpha": retriever_debug.get("alpha"),
            "candidate_k": retriever_debug.get("candidate_k"),
            "fallback_reason": retriever_debug.get("fallback_reason", ""),
            "doc_counts_pre_filter": retriever_debug.get("doc_counts_pre_filter"),
            "doc_counts_post_filter": retriever_debug.get("doc_counts_post_filter"),
            "troubleshoot_bias": retriever_debug.get("troubleshoot_bias"),
            "troubleshoot_intent_detected": retriever_debug.get("troubleshoot_intent_detected"),
            **({"heading_bias_enabled": retriever_debug["heading_bias_enabled"]} if "heading_bias_enabled" in retriever_debug else {}),
        },
    }


def _rejection_comment_message(execution_result: str) -> str:
    """Human-readable rejection message for execute stage."""
    messages = {
        "rejected_employee_approval": "**Approval rejected.** Employees cannot approve execution. Only an Engineer or IT Admin may comment APPROVE to execute. No actions were performed.",
        "rejected_l2_requires_it_admin": "**Approval rejected.** This plan requires IT Admin approval. Only a user with the IT Admin role in our directory may approve. No actions were performed.",
        "rejected_l1_requires_engineer_or_admin": "**Approval rejected.** This plan requires an Engineer or IT Admin to approve. Your role does not have approval permission. No actions were performed.",
        "approver_not_in_directory": "**Approval rejected.** Your GitHub username is not in our directory, so we could not verify your role. No actions were performed. Please ask an IT Admin or Engineer listed in the directory to comment APPROVE.",
        "invalid_plan_format": "**Invalid plan format.** We could not parse the proposed actions from the latest plan comment. No actions were performed.",
        "no_proposed_plan": "**No proposed plan found.** There is no Proposed Plan comment on this issue. Open the issue so the bot can post a plan, then comment APPROVE to execute (if your role is allowed). No actions were performed.",
    }
    return messages.get(execution_result, "**Approval could not be processed.** No actions were performed.")


def _apply_approved_actions(
    repo: str, issue_number: int, struct_for_execute: Dict, github_bot_module: Any
) -> List[str]:
    """Apply status label and assignees from approved struct; post Executed comment.
    On execution: removes existing status:* and adds ONLY status:executed (no cat/prio re-apply).
    Returns executed_actions list. Idempotent: skips if status:executed already set.
    """
    current_labels = github_bot_module.get_issue_labels(repo, issue_number) or []
    if "status:executed" in current_labels:
        return []

    labels = ["status:executed"]
    assignees = list(struct_for_execute.get("assignees") or [])

    executed: List[str] = []
    labels_added: List[str] = []
    assignees_added: List[str] = []

    github_bot_module.add_labels(repo, issue_number, labels, remove_prefixes=["status:"])
    executed.append("add_labels")
    labels_added = list(labels)

    if assignees:
        github_bot_module.add_assignees(repo, issue_number, assignees)
        executed.append("add_assignees")
        assignees_added = list(assignees)

    executed_display = ", ".join(f"`{x}`" for x in executed) if executed else "(none)"
    labels_display = ", ".join(f"`{lb}`" for lb in labels_added) if labels_added else "(none)"
    assignees_display = ", ".join(f"`{a}`" for a in assignees_added) if assignees_added else "(none)"

    payload = {
        "executed": executed,
        "labels_added": labels_added,
        "assignees_added": assignees_added,
    }

    body = (
        "## Executed\n\n"
        "✅ Applied approved actions:\n"
        f"- Executed: {executed_display}\n"
        f"- Labels added: {labels_display}\n"
        f"- Assignees added: {assignees_display}\n\n"
        "<details><summary>Details</summary>\n\n"
        "```json\n"
        + json.dumps(payload, indent=2)
        + "\n```\n"
        "</details>\n"
    )

    github_bot_module.post_comment(repo, issue_number, body)
    return executed


def _get_comment_login(comment: Dict) -> str:
    """
    Extract GitHub username from a comment dict. Tries common API shapes:
    comment["user"]["login"], comment["login"], comment["author"]["login"],
    comment["sender"]["login"], comment["actor"]["login"].
    Returns empty string if not found (caller should treat as approver_not_in_directory when used for approval).
    """
    if not comment or not isinstance(comment, dict):
        return ""
    login = (
        (comment.get("user") or {}).get("login")
        or comment.get("login")
        or (comment.get("author") or {}).get("login")
        or (comment.get("sender") or {}).get("login")
        or (comment.get("actor") or {}).get("login")
    )
    return (login or "").strip() if isinstance(login, str) else ""


def _run_execute_stage(
    args: Any,
    repo_root: Path,
    audit_path: Path,
    start_time_perf: float,
    by_github_username: Dict,
) -> Dict[str, Any]:
    """
    Lightweight execute-only path: find latest Proposed Plan + APPROVE comment,
    validate approver role, apply allowlisted actions or post rejection. No retrieval, no docs.
    Writes audit once via _finalize_audit. Returns small output JSON for stdout.
    """
    import time as _time
    from . import github_bot

    audit_record = {
        "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "repo": str(args.repo) if (args.mode == "github" and args.repo) else "",
        "issue_number": int(args.issue_number) if (args.mode == "github" and args.issue_number is not None) else 0,
        "requester_user_id": "",
        "requester_role": "",
        "allowed_tiers": ["public"],
        "approval_status": "n/a",
        "approval_actor_login": "",
        "approval_actor_role": "",
        "executed_actions": [],
        "execution_result": "n/a",
        "latency_ms": 0,
        "estimated_cost": 0,
        "retrieval_confidence": 0.0,
        "confidence_reason": "",
    }

    def _out(approval_status: str, approval_actor_login: str, approval_actor_role: str, executed_actions: List[str], execution_result: str) -> Dict[str, Any]:
        return {
            "execution": {
                "approval_status": approval_status,
                "approval_actor_login": approval_actor_login,
                "approval_actor_role": approval_actor_role,
                "executed_actions": executed_actions,
                "execution_result": execution_result,
            }
        }

    try:
        current_labels = github_bot.get_issue_labels(args.repo, args.issue_number) or []
        if "status:executed" in current_labels:
            audit_record["execution_result"] = "already_executed_noop"
            _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
            return _out("n/a", "", "", [], "already_executed_noop")

        comments = github_bot.list_comments(args.repo, args.issue_number)
        plan_comment, parsed_struct, approve_comment = _find_latest_proposed_plan_and_approve(comments)

        if plan_comment is None:
            audit_record["execution_result"] = "no_proposed_plan"
            _maybe_post_rejection_comment(github_bot, args.repo, args.issue_number, "no_proposed_plan")
            _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
            return _out("n/a", "", "", [], "no_proposed_plan")

        if parsed_struct is None:
            audit_record["approval_status"] = "rejected"
            audit_record["execution_result"] = "invalid_plan_format"
            _maybe_post_rejection_comment(github_bot, args.repo, args.issue_number, "invalid_plan_format")
            _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
            return _out("rejected", "", "", [], "invalid_plan_format")

        struct_for_execute = parsed_struct
        if struct_for_execute.get("needs_approval") is False:
            audit_record["approval_status"] = "n/a"
            audit_record["execution_result"] = "l1_noop"
            audit_record["executed_actions"] = []
            _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
            return _out("n/a", "", "", [], "l1_noop")

        approval_status = "pending"
        approval_actor_login = ""
        approval_actor_role = ""
        executed_actions: List[str] = []
        execution_result = "no_approval_found"

        if approve_comment:
            approval_actor_login = _get_comment_login(approve_comment) or ""
            login_lower = approval_actor_login.lower()
            approver_info = by_github_username.get(login_lower)
            if approver_info:
                approval_actor_role = approver_info.get("role") or ""
                if approval_actor_role == "Employee":
                    approval_status = "rejected"
                    execution_result = "rejected_employee_approval"
                elif struct_for_execute.get("needs_approval"):
                    if struct_for_execute.get("risk_level") == "L2":
                        if approval_actor_role != "IT Admin":
                            approval_status = "rejected"
                            execution_result = "rejected_l2_requires_it_admin"
                        else:
                            approval_status = "approved"
                            executed_actions = _apply_approved_actions(args.repo, args.issue_number, struct_for_execute, github_bot)
                            execution_result = "already_approved_skip" if not executed_actions else "success"
                    else:
                        if approval_actor_role not in ("Engineer", "IT Admin"):
                            approval_status = "rejected"
                            execution_result = "rejected_l1_requires_engineer_or_admin"
                        else:
                            approval_status = "approved"
                            executed_actions = _apply_approved_actions(args.repo, args.issue_number, struct_for_execute, github_bot)
                            execution_result = "already_approved_skip" if not executed_actions else "success"
            else:
                approval_status = "rejected"
                execution_result = "approver_not_in_directory"

        _maybe_post_rejection_comment(github_bot, args.repo, args.issue_number, execution_result)
        audit_record["approval_status"] = approval_status
        audit_record["approval_actor_login"] = approval_actor_login or ""
        audit_record["approval_actor_role"] = approval_actor_role
        audit_record["executed_actions"] = executed_actions
        audit_record["execution_result"] = execution_result
        _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
        return _out(approval_status, approval_actor_login or "", approval_actor_role, executed_actions, execution_result)

    except Exception as e:
        audit_record["execution_result"] = "error"
        audit_record["error"] = str(e)
        audit_record["executed_actions"] = []
        _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)
        return _out("rejected", "", "", [], "error")


def _write_audit_and_maybe_github(
    args: Any,
    output: Dict,
    answer_data: Dict,
    triage_data: Dict,
    proposed_actions_struct: Dict,
    proposal: Optional[Dict],
    proposal_meta: Dict,
    retrieved: List[Dict],
    retriever_debug: Dict,
    by_github_username: Dict,
    repo_root: Path,
    audit_path: Path,
    start_time_perf: float,
    issue_text_source: str,
    issue_text_raw: str,
    issue_text_normalized: str,
    requester_login: Optional[str] = None,
) -> None:
    import time as _time
    debug_retrieved = output["debug"]["retrieved"]
    audit_record = {
        "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "repo": str(args.repo) if (args.mode == "github" and args.repo) else "",
        "issue_number": int(args.issue_number) if (args.mode == "github" and args.issue_number is not None) else 0,
        "requester_user_id": str(args.user_id),
        "requester_role": output["debug"]["role"],
        "allowed_tiers": list(output["debug"]["allowed_tiers"]),
        "triage": {**triage_data, "method": "keyword"},
        "retrieval_confidence": float(output["retrieval_confidence"]),
        "confidence_reason": answer_data.get("confidence_reason", ""),
        "retrieved": debug_retrieved,
        "citations": output["citations"],
        "proposed_actions_struct": proposed_actions_struct,
        "approval_status": "n/a",
        "approval_actor_login": "",
        "approval_actor_role": "",
        "executed_actions": [],
        "execution_result": "n/a",
        "latency_ms": 0,
        "estimated_cost": 0,
        "issue_text_source": issue_text_source,
        "issue_text_len": len(issue_text_normalized),
        "llm_propose": bool(args.llm_propose),
        "proposal_meta": proposal_meta if args.llm_propose else {},
        "issue_text_len_raw": len(issue_text_raw),
        "retriever_type": retriever_debug.get("retriever_type", "keyword"),
        "candidate_k": retriever_debug.get("candidate_k"),
        "vector_model_name": (retriever_debug.get("vector_index_info") or {}).get("model_name") or "",
    }
    if args.mode == "github":
        if getattr(args, "github_stage", "propose") == "execute":
            raise RuntimeError(
                "Execute stage is handled by _run_execute_stage; _write_audit_and_maybe_github should not be used for execute."
            )
        from . import github_bot
        try:
            if getattr(args, "github_stage", "propose") == "propose":
                plan_title = _plan_title(proposed_actions_struct.get("needs_approval", False))
                requester = requester_login or getattr(args, "user_id", None) or "Unknown"
                requester_role = output["debug"].get("role", "Unknown")
                plan_body = _render_github_plan_comment(
                    plan_title=plan_title,
                    requester_login=requester,
                    requester_role=requester_role,
                    issue_text_normalized=issue_text_normalized,
                    proposed_actions_struct=proposed_actions_struct,
                    answer_data=answer_data,
                    retrieved=retrieved,
                    proposal=proposal,
                    proposal_meta=proposal_meta,
                    llm_propose=bool(args.llm_propose),
                )
                github_bot.post_comment(args.repo, args.issue_number, plan_body)
                labels = list(proposed_actions_struct.get("labels_to_add") or [])
                if labels:
                    github_bot.add_labels(args.repo, args.issue_number, labels, remove_prefixes=["status:"])
                if not proposed_actions_struct.get("needs_approval"):
                    executed_actions = _apply_approved_actions(args.repo, args.issue_number, proposed_actions_struct, github_bot)
                    audit_record["executed_actions"] = executed_actions
                    audit_record["execution_result"] = "propose_and_execute"
                else:
                    audit_record["execution_result"] = "propose_only"
        except Exception as e:
            audit_record["execution_result"] = "error"
            audit_record["error"] = str(e)
            audit_record["executed_actions"] = []
            output["debug"]["github_error"] = str(e)
    _finalize_audit(audit_record, audit_path, repo_root, start_time_perf)


def main():
    import time as _time
    parser = argparse.ArgumentParser(description="MVP Retrieval + Citations + ACL Pipeline")
    parser.add_argument("--user_id", default=None, help="User ID from directory.csv (required in CLI mode; optional in GitHub mode: resolved from issue author via directory)")
    parser.add_argument("--issue", help="Issue/question text (optional in --mode github; will read from GitHub issue if omitted)")
    # top_k=5 improves chance to retrieve actionable Step/Troubleshooting sections after applying heading bias
    parser.add_argument("--top_k", type=int, default=5, help="Number of sections to retrieve (default: 5)")
    parser.add_argument("--mode", choices=["cli", "github"], default="cli", help="Output channel: cli prints JSON to stdout; github posts to GitHub (default: cli)")
    parser.add_argument("--llm_intermediate", action="store_true", help="Use OpenAI to build intermediate JSON (bullets + optional clarifying question). Default off.")
    parser.add_argument("--llm_propose", action="store_true", help="Use OpenAI to propose a plan/summary for GitHub comment (proposal only). Default off.")
    parser.add_argument("--role_override", help="Override role if user_id not found (Employee/Engineer/IT Admin)")
    parser.add_argument("--repo", help="GitHub repo owner/name (required for --mode github)")
    parser.add_argument("--issue_number", type=int, help="GitHub issue number (required for --mode github)")
    parser.add_argument("--github_stage", choices=["propose", "execute"], default="propose", help="GitHub mode: propose = post plan only; execute = check approval and run allowlisted actions (default: propose)")
    parser.add_argument("--retriever", choices=["keyword", "vector", "hybrid"], default="hybrid", help="Retrieval method: hybrid (default), keyword, or vector")
    parser.add_argument("--candidate_k", type=int, default=30, help="Candidate pool size for vector/hybrid (default: 30)")
    parser.add_argument("--rebuild_index", action="store_true", help="Force rebuild of vector index (workflows/vector_*.npz and .json)")
    parser.add_argument("--hybrid_alpha", type=float, default=0.4, help="Hybrid retriever: final_score = alpha*kw_norm + (1-alpha)*vector_score; kw_norm in [0,1] (default: 0.4)")
    parser.add_argument("--no_troubleshoot_bias", action="store_true", help="Disable troubleshooting intent bias in retrieval (bias ON by default: boosts verify/troubleshoot sections when query suggests trouble)")
    args = parser.parse_args()
    _start_audit = _time.perf_counter()

    _require_github_args_or_exit(args)

    repo_root = Path(__file__).parent.parent
    audit_path = repo_root / "workflows" / "audit_log.jsonl"
    directory, by_github_username = _load_directory_or_exit(repo_root)

    if args.mode == "github" and getattr(args, "github_stage", "propose") == "execute":
        output = _run_execute_stage(args, repo_root, audit_path, _start_audit, by_github_username)
        print(json.dumps(output, indent=2))
        return

    issue_text_raw, issue_text_source, issue_author_login = _get_issue_text_or_exit(args)
    issue_text = normalize_issue_text(issue_text_raw, issue_text_source)
    role, allowed_tiers = _resolve_user_or_exit(args, directory, by_github_username, issue_author_login)

    if getattr(args, "_github_author_unresolved", False):
        from . import github_bot
        github_bot.post_comment(
            args.repo,
            args.issue_number,
            "We could not match the issue author to a user in our directory. Please escalate to IT or an administrator to get access.",
        )
        audit_record = {
            "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
            "repo": str(args.repo),
            "issue_number": int(args.issue_number),
            "requester_user_id": "",
            "requester_role": "Unknown",
            "allowed_tiers": ["public"],
            "triage": {},
            "execution_result": "author_unresolved",
            "retrieval_confidence": 0.0,
            "confidence_reason": "n=0 conf=0.000 (no_results)",
        }
        # Audit: written exactly once per run. This path finalizes here; normal path finalizes in _write_audit_and_maybe_github() via _finalize_audit(). Do not add a second finalize.
        _finalize_audit(audit_record, audit_path, repo_root, _start_audit)
        output = {
            "answer": "Author unresolved; escalation comment posted.",
            "citations": [],
            "debug": {"execution_result": "author_unresolved"},
        }
    else:
        all_sections = _load_sections(repo_root, allowed_tiers)
        retrieved, retriever_debug = _run_retrieval(args, issue_text, all_sections, repo_root)

        answer_data, triage_data, proposed_actions_struct, proposal, proposal_meta = _build_answer_and_actions(
            args, issue_text, retrieved, issue_text_source, issue_text_raw=issue_text_raw, user_role=role,
        )

        output = _build_output_json(
            args, answer_data, triage_data, proposed_actions_struct, proposal, proposal_meta,
            role, allowed_tiers, issue_text_source, issue_text_raw, issue_text, retrieved, retriever_debug,
        )

        _write_audit_and_maybe_github(
            args, output, answer_data, triage_data, proposed_actions_struct, proposal, proposal_meta,
            retrieved, retriever_debug, by_github_username, repo_root, audit_path, _start_audit,
            issue_text_source, issue_text_raw, issue_text,
            requester_login=issue_author_login,
        )

    print(json.dumps(output, indent=2))
    if getattr(args, "_github_author_unresolved", False):
        sys.exit(0)


if __name__ == "__main__":
    main()
