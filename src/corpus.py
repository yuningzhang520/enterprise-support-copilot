"""
Document loading, markdown parsing, and key-line extraction.

Handles loading ACL-filtered runbook sections from disk, injecting Safety Notes
policy context at parse time, and extracting the most actionable lines per section
for use as LLM evidence.

Import hierarchy: triage <- corpus <- intermediate <- rendering <- run
"""
import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .triage import ROLE_TIER_MAP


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


def resolve_user(
    user_id: str,
    directory: Dict,
    role_override: Optional[str] = None,
) -> Optional[Dict]:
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
    s = re.sub(r"\s+", "-", s)              # spaces to hyphens
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def build_source_catalog(
    context_sections: List[Dict],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, str]]]:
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
    Returns lines that look like real policy requirements (checkbox lines with enough content).
    """
    if not content or _POLICY_HEADER not in content:
        return []
    # Extract only the policy block (between header and the first blank line after it,
    # or up to the original section content separator — two newlines).
    start = content.index(_POLICY_HEADER) + len(_POLICY_HEADER)
    end = content.find("\n\n", start)
    policy_block = content[start:end].strip() if end != -1 else content[start:].strip()
    out = []
    for ln in policy_block.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # Keep substantive checkbox lines (same threshold as is_scaffold_noise — ≥50 chars)
        checkbox_m = re.match(r"^\-\s*\[\s*[xX ]\s*\]\s*(.*)", ln)
        if checkbox_m:
            text = checkbox_m.group(1).strip()
            if len(text) >= 50:
                out.append(text)
    return out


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


def _is_line_noise(ln: str) -> bool:
    """Return True for template checkbox / boilerplate lines that carry no actionable content."""
    if re.match(r"^\-\s*\[\s*[xX ]\s*\]\s*", ln):
        return True
    return ln.lower().startswith(
        ("use this runbook when", "purpose:", "objective:", "risk level:", "action type:")
    )


def _strip_line_prefix(ln: str) -> str:
    """Remove list-item prefixes (-, *, +, N.) from a line."""
    ln = re.sub(r"^(\-|\*|\+)\s+", "", ln)
    ln = re.sub(r"^\d+\.\s+", "", ln)
    return ln.strip()


def _pick_best_line(text: str) -> str:
    """Pick the first short, actionable line from a section (skips noise, strips list prefixes)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in lines:
        if not _is_line_noise(ln) and re.match(r"^(\d+\.|\- |\* |\+ )", ln):
            return _strip_line_prefix(ln)
    for ln in lines:
        if not _is_line_noise(ln) and re.match(
            r"^(confirm|ensure|check|retry|restart|open|disconnect|reconnect|verify|sign in|sign-in)\b",
            ln, flags=re.I,
        ):
            return _strip_line_prefix(ln)
    for ln in lines:
        if not _is_line_noise(ln) and not ln.startswith("#"):
            return _strip_line_prefix(ln)
    for ln in lines:
        if not _is_line_noise(ln):
            return _strip_line_prefix(ln)
    return ""


def _pick_second_line(text: str, exclude: str) -> str:
    """Pick a second usable line from a section, different from exclude."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    exclude_clean = (exclude or "").strip()
    for ln in lines:
        if _is_line_noise(ln):
            continue
        cand = _strip_line_prefix(ln)
        if cand and cand != exclude_clean and len(cand) > 10:
            return cand
    return ""
