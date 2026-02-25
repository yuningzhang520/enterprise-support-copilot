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
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .corpus import build_source_catalog, extract_key_lines_for_llm, load_allowed_documents, load_directory, resolve_user
from .intermediate import (
    _citations_from_intermediate,
    _deterministic_intermediate,
    _retrieval_confidence_signals,
    _validate_intermediate_v2,
    answer_from_intermediate,
    build_intermediate,
    build_proposal,
    call_openai_chat,
    confidence_from_top1_margin,
    merge_and_guard_proposed_struct,
    validate_comment_summary,
)
from .rendering import (
    _extract_request_summary,
    _find_latest_proposed_plan_and_approve,
    _parse_proposed_plan_struct_from_comment,
    _plan_title,
    _render_github_plan_comment,
)
from .triage import (
    build_proposed_actions_struct,
    extract_issue_form_fields,
    normalize_issue_text,
    triage_issue,
)


# ---------------------------
# Pipeline helpers
# ---------------------------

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
    retrieval_conf_num = intermediate.pop("_retrieval_confidence_num", retrieval_conf)
    retrieval_conf = retrieval_conf_num if retrieval_conf_num is not None else retrieval_conf

    form_fields = extract_issue_form_fields(issue_text_raw)
    triage_data = triage_issue(issue_text, source=issue_text_source, form_fields=form_fields)
    proposed_actions_struct = build_proposed_actions_struct(triage_data, proposed_actions)

    use_llm_propose = bool(args.llm_propose)
    proposal, proposal_meta = build_proposal(issue_text, triage_data, intermediate, use_llm=use_llm_propose)

    proposed_actions_struct = merge_and_guard_proposed_struct(
        proposed_actions_struct,
        triage_data,
        mode=args.mode,
        proposal=proposal,
        issue_text_normalized=issue_text,
        proposal_meta=proposal_meta,
    )

    citations = _citations_from_intermediate(intermediate, retrieved)

    answer_data = {
        "answer": answer_text,
        "citations": citations,
        "confidence": retrieval_conf,
        "confidence_reason": confidence_reason,
        "proposed_actions": proposed_actions,
        "intermediate": intermediate,
        "intermediate_meta": intermediate_meta,
    }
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
    audit.append_record(audit_record, path=audit_path, repo_root=repo_root)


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


def _rejection_comment_message(execution_result: str) -> str:
    """Human-readable rejection message for execute stage."""
    messages = {
        "rejected_employee_approval": "**Approval rejected.** Employees cannot approve execution. Only an Engineer or IT Admin may comment APPROVE to execute. No actions were performed.",
        "rejected_l2_requires_it_admin": "**Approval rejected.** This plan requires IT Admin approval. Only a user with the IT Admin role in our directory may approve. No actions were performed.",
        "rejected_l1_requires_engineer_or_admin": "**Approval rejected.** This plan requires an Engineer or IT Admin to approve. Your role does not have approval permission. No actions were performed.",
        "approver_not_in_directory": "**Approval rejected.** Your GitHub username is not in our directory, so we could not verify your role. No actions were performed. Please ask an IT Admin or Engineer listed in the directory to comment APPROVE.",
        "invalid_plan_format": "**Invalid plan format.** We could not parse the proposed actions from the latest plan comment. No actions were performed.",
        "no_proposed_plan": "**No proposed plan found.** Please run the propose stage first (trigger the workflow on the issue), then comment APPROVE.",
    }
    return messages.get(execution_result, f"**Action not taken.** Execution result: `{execution_result}`.")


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


def _parse_it_admin_steps_from_comment(body: str) -> Tuple[List[Dict], Dict]:
    """Parse IT Admin steps embedded as a hidden HTML comment in a plan comment body.

    Looks for <!-- IT_ADMIN_STEPS:{json} --> appended by the propose stage.
    Returns (summary_steps, source_map) — both empty if marker is absent or malformed.
    """
    m = re.search(r"<!--\s*IT_ADMIN_STEPS:(.*?)-->", body, re.DOTALL)
    if not m:
        return [], {}
    try:
        data = json.loads(m.group(1).strip())
        return data.get("summary_steps") or [], data.get("source_map") or {}
    except (json.JSONDecodeError, AttributeError):
        return [], {}


def _find_it_admin_user_id(directory: Dict) -> Optional[str]:
    """Return the first IT Admin user_id from the directory, or None."""
    for uid, info in directory.items():
        if (info.get("role") or "") == "IT Admin":
            return uid
    return None


def _build_it_admin_pipeline_result(
    issue_text: str,
    repo_root: Path,
    directory: Dict,
    retriever: str = "keyword",
    hybrid_alpha: float = 0.4,
    top_k: int = 4,
    llm_intermediate: bool = False,
) -> Tuple[List[Dict], Dict]:
    """Run retrieval + intermediate as the first IT Admin in the directory.

    Three call sites:
      L2 propose-stage embed: retriever=hybrid, llm_intermediate=True → same quality as GitHub comment.
        Results are written into a hidden HTML comment for the execute stage to consume.
      L1 propose-stage Slack: retriever=hybrid, llm_intermediate=True (via pipeline_args) → direct Slack.
      Execute-stage fallback (old issues / embed failed): keyword, llm_intermediate=False.

    Returns (summary_steps, source_map) — both empty on any failure.
    """
    import types

    it_admin_id = _find_it_admin_user_id(directory)
    if not it_admin_id:
        return [], {}
    it_admin_info = resolve_user(it_admin_id, directory)
    if not it_admin_info:
        return [], {}

    all_sections = _load_sections(repo_root, it_admin_info["allowed_tiers"])
    fake_args = types.SimpleNamespace(
        retriever=retriever,
        top_k=top_k,
        candidate_k=top_k * 5,
        rebuild_index=False,
        hybrid_alpha=hybrid_alpha,
        no_troubleshoot_bias=False,
        llm_intermediate=llm_intermediate,
        llm_propose=False,
        mode="cli",
    )
    retrieved, _ = _run_retrieval(fake_args, issue_text, all_sections, repo_root)
    _, source_map = build_source_catalog(retrieved)
    intermediate, _ = build_intermediate(retrieved, issue_text, use_llm=llm_intermediate, user_role="IT Admin")

    summary_steps = intermediate.get("summary_steps") or []
    cited_sids = {
        sid
        for step in summary_steps
        if isinstance(step, dict)
        for sid in (step.get("source_ids") or [])
    }
    filtered_source_map = {sid: info for sid, info in source_map.items() if sid in cited_sids}
    return summary_steps, filtered_source_map


def _slack_notify_after_execute(
    *,
    repo: str,
    issue_number: int,
    issue_title: str,
    proposed_actions_struct: Dict,
    requester_login: str,
    requester_role: str,
    issue_text: str,
    repo_root: Path,
    directory: Dict,
    # Pre-computed IT Admin steps parsed from the hidden plan comment marker.
    # When provided, the IT Admin pipeline re-run is skipped entirely.
    it_admin_steps: Optional[List[Dict]] = None,
    it_admin_source_map: Optional[Dict] = None,
    # Fallback pipeline settings used only when it_admin_steps is None (L1 path).
    pipeline_args: Optional[Any] = None,
) -> None:
    """Fire Slack notifications after an issue is executed.

    Reads webhook URLs from SLACK_WEBHOOK_QUEUE and SLACK_WEBHOOK_URGENT env vars.
    Silently no-ops when both are unset (local CLI runs, missing secrets, etc.).
    Errors are printed to stderr but never raise — notifications are best-effort.
    """
    from . import slack_bot

    webhook_queue = os.environ.get("SLACK_WEBHOOK_QUEUE", "")
    webhook_urgent = os.environ.get("SLACK_WEBHOOK_URGENT", "")
    if not webhook_queue and not webhook_urgent:
        return

    # Use executed-state labels: swap any propose-time status:* for status:executed
    raw_labels = list(proposed_actions_struct.get("labels_to_add") or [])
    labels = [
        "status:executed" if lb.startswith("status:") else lb
        for lb in raw_labels
    ]
    priority = next((lb[5:].capitalize() for lb in labels if lb.startswith("prio:")), "Low")
    request_summary = (proposed_actions_struct.get("comment_summary") or "")[:300]
    issue_url = f"https://github.com/{repo}/issues/{issue_number}" if repo and issue_number else ""

    base_kwargs: Dict = dict(
        title=issue_title,
        labels=labels,
        priority=priority,
        requester_login=requester_login,
        requester_role=requester_role,
        request_summary=request_summary,
        issue_url=issue_url,
    )

    queue_ok = False
    urgent_ok = False

    try:
        slack_bot.notify_queue(webhook_queue, **base_kwargs)
        queue_ok = bool(webhook_queue)
    except Exception as exc:
        print(f"[slack] queue notification failed: {exc}", file=sys.stderr)

    if priority in ("High", "Critical") and webhook_urgent:
        summary_steps: List[Dict] = []
        source_map: Dict = {}
        if it_admin_steps is not None:
            # L2 path: use pre-computed hybrid+LLM steps from hidden plan comment marker.
            summary_steps = it_admin_steps
            source_map = it_admin_source_map or {}
        elif issue_text:
            # L1 path (or old issues without hidden marker): re-run as IT Admin.
            # pipeline_args carries hybrid settings from the propose stage.
            try:
                summary_steps, source_map = _build_it_admin_pipeline_result(
                    issue_text,
                    repo_root,
                    directory,
                    retriever=getattr(pipeline_args, "retriever", "keyword"),
                    hybrid_alpha=getattr(pipeline_args, "hybrid_alpha", 0.4),
                    top_k=getattr(pipeline_args, "top_k", 4),
                    llm_intermediate=getattr(pipeline_args, "llm_intermediate", False),
                )
            except Exception as exc:
                print(f"[slack] IT Admin pipeline re-run failed: {exc}", file=sys.stderr)
        try:
            slack_bot.notify_urgent(
                webhook_urgent,
                **base_kwargs,
                summary_steps=summary_steps,
                source_map=source_map,
            )
            urgent_ok = True
        except Exception as exc:
            print(f"[slack] urgent notification failed: {exc}", file=sys.stderr)

    return {"queue": queue_ok, "urgent": urgent_ok}


def _run_execute_stage(
    args: Any,
    repo_root: Path,
    audit_path: Path,
    start_time_perf: float,
    by_github_username: Dict,
    directory: Dict,
) -> Dict[str, Any]:
    import time as _time
    from . import github_bot
    audit_record = {
        "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "repo": str(args.repo),
        "issue_number": int(args.issue_number),
        "requester_user_id": str(args.user_id or ""),
        "requester_role": "Unknown",
        "allowed_tiers": ["public"],
        "triage": {},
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

        if execution_result == "success":
            try:
                gh_issue = github_bot.get_issue(args.repo, args.issue_number)
                issue_title = (gh_issue.get("title") or f"Issue #{args.issue_number}").strip()
                issue_body = (gh_issue.get("body") or "").strip()
                issue_text_for_slack = (issue_title + "\n\n" + issue_body).strip() if issue_body else issue_title
            except Exception:
                issue_title = f"Issue #{args.issue_number}"
                issue_text_for_slack = ""
            # Parse requester from the plan comment body: "**Requester:** @login *(Role)*"
            requester_login_slack = "Unknown"
            requester_role_slack = "Unknown"
            plan_body_text = (plan_comment or {}).get("body", "")
            if plan_body_text:
                m = re.search(
                    r"\*\*Requester:\*\*\s+@?(\S+)\s+\*\(([^)]+)\)\*",
                    plan_body_text,
                )
                if m:
                    requester_login_slack = m.group(1)
                    requester_role_slack = m.group(2)
            # Use IT Admin steps pre-computed by propose stage (hybrid+LLM quality).
            # Falls back to keyword re-run inside _slack_notify_after_execute if absent.
            it_admin_steps, it_admin_source_map = _parse_it_admin_steps_from_comment(plan_body_text)
            slack_result = _slack_notify_after_execute(
                repo=args.repo,
                issue_number=args.issue_number,
                issue_title=issue_title,
                proposed_actions_struct=struct_for_execute,
                requester_login=requester_login_slack,
                requester_role=requester_role_slack,
                issue_text=issue_text_for_slack,
                repo_root=repo_root,
                directory=directory,
                it_admin_steps=it_admin_steps if it_admin_steps else None,
                it_admin_source_map=it_admin_source_map if it_admin_steps else None,
            )
            audit_record["slack_notified"] = slack_result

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
    directory: Optional[Dict] = None,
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
                comment_response = github_bot.post_comment(args.repo, args.issue_number, plan_body)
                comment_id = (comment_response or {}).get("id")
                labels = list(proposed_actions_struct.get("labels_to_add") or [])
                if labels:
                    github_bot.add_labels(args.repo, args.issue_number, labels, remove_prefixes=["status:"])
                if not proposed_actions_struct.get("needs_approval"):
                    executed_actions = _apply_approved_actions(args.repo, args.issue_number, proposed_actions_struct, github_bot)
                    audit_record["executed_actions"] = executed_actions
                    audit_record["execution_result"] = "propose_and_execute"
                else:
                    audit_record["execution_result"] = "propose_only"
                    # L2: compute IT Admin steps (hybrid+LLM, same quality as main run) and embed
                    # as a hidden HTML comment so the execute stage can use them for Slack without
                    # re-running retrieval. This runs after the user-visible comment is already posted.
                    if comment_id and directory:
                        try:
                            admin_steps, admin_source_map = _build_it_admin_pipeline_result(
                                issue_text_normalized,
                                repo_root,
                                directory,
                                retriever=getattr(args, "retriever", "hybrid"),
                                hybrid_alpha=getattr(args, "hybrid_alpha", 0.4),
                                top_k=getattr(args, "top_k", 6),
                                llm_intermediate=getattr(args, "llm_intermediate", False),
                            )
                            if admin_steps:
                                hidden = json.dumps(
                                    {"summary_steps": admin_steps, "source_map": admin_source_map},
                                    separators=(",", ":"),
                                )
                                github_bot.edit_comment(
                                    args.repo, comment_id,
                                    plan_body + f"\n\n<!-- IT_ADMIN_STEPS:{hidden} -->",
                                )
                                audit_record["it_admin_embed"] = "success"
                                # Record IT Admin's ACL tiers and citations so the rollup
                                # can show that restricted runbooks reached IT Admin via Slack,
                                # even though the requester only saw public-tier content.
                                it_admin_id = _find_it_admin_user_id(directory)
                                if it_admin_id:
                                    it_admin_info = resolve_user(it_admin_id, directory)
                                    if it_admin_info:
                                        audit_record["it_admin_allowed_tiers"] = list(
                                            it_admin_info["allowed_tiers"]
                                        )
                                audit_record["it_admin_citations"] = [
                                    {"doc": info.get("doc_name", ""), "tier": info.get("tier", "")}
                                    for info in admin_source_map.values()
                                ]
                            else:
                                audit_record["it_admin_embed"] = "empty_steps"
                        except Exception as embed_err:
                            print(f"[it_admin_embed] failed: {embed_err}", file=sys.stderr)
                            audit_record["it_admin_embed"] = f"error:{embed_err}"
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
        output = _run_execute_stage(args, repo_root, audit_path, _start_audit, by_github_username, directory)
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
            directory=directory,
        )

        # L1 auto-execute: fire Slack notification (propose stage handles L1 immediately)
        if args.mode == "github" and not proposed_actions_struct.get("needs_approval"):
            issue_title = (issue_text_raw.split("\n")[0].strip() if issue_text_raw else issue_text[:80].strip())
            slack_result = _slack_notify_after_execute(
                repo=args.repo,
                issue_number=args.issue_number,
                issue_title=issue_title,
                proposed_actions_struct=proposed_actions_struct,
                requester_login=issue_author_login or getattr(args, "user_id", None) or "Unknown",
                requester_role=role,
                issue_text=issue_text,
                repo_root=repo_root,
                directory=directory,
                pipeline_args=args,  # hybrid retrieval available in propose stage
            )
            output.setdefault("debug", {})["slack_notified"] = slack_result

    print(json.dumps(output, indent=2))
    if getattr(args, "_github_author_unresolved", False):
        sys.exit(0)


if __name__ == "__main__":
    main()
