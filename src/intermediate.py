"""
Confidence scoring, intermediate building (deterministic + LLM), validation, and proposal logic.

Responsibilities:
- Confidence scoring from retrieval signals
- Deterministic intermediate (summary_steps + evidence_bullets) from key-line extraction
- LLM-based intermediate via OpenAI Chat Completions
- Intermediate validation (schema + verbatim grounding)
- LLM-based proposal (comment_summary) with guard-rail validation
- Answer text formatting from intermediate

Import hierarchy: triage <- corpus <- intermediate <- rendering <- run
"""
import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

from .corpus import (
    _extract_policy_lines_from_section,
    _is_line_noise,
    _pick_best_line,
    _pick_relevant_policy_lines,
    _pick_second_line,
    _strip_line_prefix,
    build_source_catalog,
    extract_key_lines_for_llm,
)


# Scheme A (continuous): top1 + margin
CONF_M0 = 0.15  # margin normalization (margin >= M0 is "very clear")
CONF_W = 0.25   # margin contribution weight (max bonus)
# Below this threshold, no closely-matching runbook was found; show escalation notice instead of raw steps.
# 0.40 is intentionally below the "Medium" floor (0.45) to only fire for truly poor retrieval.
CONF_ESCALATE_THRESHOLD = 0.40

# Allowed step-start verbs (validator and deterministic normalization)
_DETERMINISTIC_STEP_VERBS = (
    "confirm", "ensure", "check", "retry", "restart", "open", "disconnect", "reconnect", "verify",
    "sign in", "sign-in", "ask", "add", "remove", "close", "escalate", "have",
)


# ---------------------------
# Confidence helpers
# ---------------------------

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


# ---------------------------
# Deterministic intermediate helpers
# ---------------------------

def _extract_rationale(text: str) -> str:
    """Derive a short rationale from evidence text without introducing new facts. Max 120 chars. Returns "" when no marker found."""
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
    for v in _DETERMINISTIC_STEP_VERBS:
        if t.startswith(v):
            return v
    words = t.split()[:8]
    for v in _DETERMINISTIC_STEP_VERBS:
        if v in ("sign in", "sign-in"):
            if "sign" in words and "in" in words:
                i = words.index("sign")
                if i + 1 < len(words) and words[i + 1] == "in":
                    return "sign in"
        elif v in words:
            return v
    return "other"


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


# ---------------------------
# OpenAI helpers
# ---------------------------

def call_openai_chat(
    api_key: str,
    model: str,
    messages: List[Dict],
    max_tokens: int = 500,
    temperature: float = 0.3,
) -> str:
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


def _deterministic_comment_summary(
    intermediate: Optional[Dict] = None,
    proposed_actions: Optional[List[str]] = None,
) -> str:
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


def _call_openai_proposal(
    api_key: str,
    model: str,
    issue_text: str,
    triage: Dict[str, str],
    intermediate: Dict[str, Any],
) -> Dict[str, Any]:
    """
    LLM propose a human-readable comment_summary + optional assignees.
    IMPORTANT:
    - LLM does NOT decide risk/approval/labels.
    - Output JSON only.
    """
    summary_steps = intermediate.get("summary_steps") or []
    bullets_text = "\n".join([
        f"- {(s.get('step') or '')} — {(s.get('rationale') or '')}" if isinstance(s, dict) else str(s)
        for s in summary_steps[:5]
    ])
    if not bullets_text and intermediate.get("evidence_bullets"):
        bullets_text = "\n".join([
            f"- {(b.get('text', '') if isinstance(b, dict) else str(b))}"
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

    return out


def answer_from_intermediate(
    intermediate: Dict[str, Any],
    source_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[str, List[str]]:
    summary_steps = intermediate.get("summary_steps") or []
    answer_lines = ["Here's what the runbooks suggest (ACL-filtered):"]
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
