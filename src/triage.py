"""
Triage policy: issue classification, priority assignment, and action struct building.

Defines all policy constants (TRIAGE_POLICY, CATEGORY_KEYWORDS, etc.) and the
deterministic triage functions that map an IT helpdesk issue to category + risk level.

Import hierarchy: triage <- corpus <- intermediate <- rendering <- run
"""
import re
from typing import Any, Dict, List, Optional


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


def triage_issue(
    issue_text: str,
    source: str = "cli_arg",
    form_fields: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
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
        # Explicit Request Type from form — use it directly, no secondary scan needed.
        # The form field is required, so this is the authoritative signal.
        categories: List[str] = [explicit_category]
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
        "access request details",
        "environment",
        "urgency",
    }
    DROP_HEADERS = {
        "request type",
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
