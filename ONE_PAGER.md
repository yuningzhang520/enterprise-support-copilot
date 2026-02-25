# ACL-RAG IT Helpdesk Copilot — Project One-Pager

---

## What It Is

An enterprise IT helpdesk bot that runs on GitHub Issues: it triages incoming tickets, proposes cited next steps via access-controlled RAG, gates high-risk actions behind an approval workflow, and notifies IT staff on Slack — all with an append-only audit trail.

---

## Problem & Why It Matters

- **Inconsistent answers at scale.** Runbook knowledge is scattered across tiers (public how-tos, internal SOPs, restricted IAM procedures). Without enforcement, a model can hallucinate or surface the wrong runbook for the wrong user. [grounding: `src/corpus.py#load_allowed_documents`]
- **Data leakage risk.** If ACL filtering happens after retrieval (or is left to the model), restricted procedures can leak into responses for unauthorized users. The correct order is: filter the corpus first, then retrieve, then generate. [policy: `workflows/acl_policy.md#6.1`]
- **Uncontrolled write actions.** Bots that act on tickets without approval gates create audit and compliance risk. High-risk operations must be blocked until a verified role approves. [policy: `workflows/approval_gate.md`]
- **Untraceable decisions.** Without structured logs, it is impossible to reconstruct "why did the bot do that" during an incident review. [schema: `workflows/audit_log_schema.json`]
- **Silent regressions.** Prompt or retrieval changes can silently break ACL enforcement or triage correctness. Without a regression harness, you only discover failures in production. [harness: `src/eval.py`]

---

## How It Works

1. **User submits a GitHub Issue** using a structured form (Request Type, Urgency, System, Description). [form: `.github/ISSUE_TEMPLATE/it-helpdesk-request.yml`]

2. **Role + tier resolution.** The bot looks up the issue author's GitHub login in `workflows/directory.csv`, resolves their role (Employee / Engineer / IT Admin), and derives their allowed document tiers. Per-user exception grants (`restricted_grant=true`) can override the role baseline. [code: `src/corpus.py#resolve_user`, `src/triage.py#ROLE_TIER_MAP`]

3. **ACL-filtered corpus load.** Only documents inside the user's allowed tiers (`public`, `internal`, `restricted`) are loaded into memory. Restricted runbooks are never in the candidate pool for unauthorized users — not filtered after ranking, but before it. [code: `src/corpus.py#load_allowed_documents`]

4. **Hybrid retrieval.** Issues are matched against section-chunked runbooks using a blend of TF-IDF keyword scoring and all-MiniLM-L6-v2 vector similarity (`hybrid_alpha=0.4` default). A heading-category bias boosts actionable Step/Troubleshooting sections. [code: `src/retrieval.py#retrieve`, `src/text_utils.py#hybrid_score`]

5. **Intermediate synthesis.** Top retrieved sections are condensed into evidence bullets and 2–5 deduplicated summary steps. Uses gpt-4o-mini when `--llm_intermediate` is set; falls back to a deterministic key-line extractor with no LLM dependency. [code: `src/intermediate.py#build_intermediate`]

6. **Deterministic triage.** Category (VPN / MFA / Access / Onboarding) and risk level (L1 = auto-execute, L2 = approval required) are assigned from `TRIAGE_POLICY` — never from the LLM. The `Request Type` field in the issue form takes explicit precedence over keyword matching. [code: `src/triage.py#TRIAGE_POLICY`, `src/triage.py#triage_issue`]

7. **GitHub plan comment.** A structured comment is posted with: request summary, triage decision + why, next steps with citations, and a collapsible evidence+struct block. L1 tickets are labeled `status:executed` immediately; L2 tickets are labeled `status:pending-approval` and blocked. [code: `src/rendering.py#_render_github_plan_comment`]

8. **For L2 tickets: pre-embed IT Admin steps.** The propose stage runs a second pipeline pass as IT Admin (hybrid + LLM, restricted tiers unlocked) and embeds the results as a hidden HTML comment (`<!-- IT_ADMIN_STEPS:{json} -->`). This lets the execute stage serve full-quality Slack alerts without re-running retrieval or needing ML deps. [code: `src/run.py#_write_audit_and_maybe_github`, `src/run.py#_build_it_admin_pipeline_result`]

9. **Approval gate.** When a user comments `APPROVE`, the execute workflow validates their role against the directory. An Employee approval of an L2 ticket is rejected with an explanatory comment. Only a verified IT Admin unlocks execution. Execution is limited to an allowlist: `add_labels`, `add_assignees`. [code: `src/run.py#_run_execute_stage`, `src/github_bot.py#add_labels`]

10. **Slack notifications + audit.** On execution: `#it-helpdesk-queue` receives a summary for every ticket; `#it-helpdesk-urgent` receives IT Admin next steps (usually with restricted source citations) for High/Critical issues. Every run writes an audit record (SQLite default, JSONL in CI). [code: `src/slack_bot.py#notify_queue`, `src/slack_bot.py#notify_urgent`, `src/audit.py#append_record`]

---

## Key Features

- **ACL enforcement before retrieval** — not a prompt instruction, a corpus filter. [code: `src/corpus.py#load_allowed_documents`]
- **Deterministic triage** — category, priority, and L1/L2 come from `TRIAGE_POLICY`, reproducible on every run. [code: `src/triage.py#TRIAGE_POLICY`]
- **Citation contract** — every proposed step cites the exact runbook section (doc path + heading). [code: `src/rendering.py#_sources_map_line`]
- **LLM-optional** — the full pipeline runs deterministically without OpenAI; `--llm_intermediate` and `--llm_propose` are opt-in. [code: `src/intermediate.py#build_intermediate`, `src/intermediate.py#_deterministic_intermediate`]
- **Lightweight execute stage** — no torch/sentence-transformers in the execute workflow (`pyproject.toml:[execute]` has no deps). ML work is done at propose time and passed forward via the hidden comment. [code: `.github/workflows/helpdesk_execute.yml`, `src/run.py#_parse_it_admin_steps_from_comment`]
- **Role-aware framing** — Employee steps are written as "what to expect"; IT Admin steps are written as an action checklist. [code: `src/intermediate.py#_call_openai_intermediate` (ROLE-AWARE FRAMING prompt rule)]
- **Per-user exception grants** — an Engineer can receive restricted access via `restricted_grant=true` in `directory.csv`, without changing their role. [data: `workflows/directory.csv` (u004)]
- **Deny-by-default** — unknown GitHub login → public tier only, no write actions. [code: `src/run.py#_resolve_user_or_exit`]

---

## Demo

**CLI — Employee (public + internal tiers only):**
```bash
export OPENAI_API_KEY=sk-...
python -m src.run \
  --mode cli --user_id u001 \
  --issue "VPN authentication failed right after I enter my password." \
  --retriever hybrid --hybrid_alpha 0.4 --top_k 6 \
  --llm_intermediate --llm_propose
```
Expected: citations from `docs/internal/rb-001-vpn-troubleshooting.md` and `docs/public/rb-003-vpn-basics-how-to-connect.md`. No `restricted` tier citations.

**CLI — IT Admin (all tiers):**
```bash
python -m src.run \
  --mode cli --user_id u005 \
  --issue "[IT] Need write access to production analytics platform (PII data)" \
  --retriever hybrid --hybrid_alpha 0.4 --top_k 6 \
  --llm_intermediate --llm_propose
```
Expected: citations include `docs/restricted/rb-001-access-grant-policy-procedure.md`. Steps reference IAM console actions absent from the Employee response.

**Evaluation harness:**
```bash
python -m src.eval
# outputs: workflows/eval_policy_results.csv, workflows/eval_policy_report.md
```
Expected: 29 test cases; zero ACL violations (restricted citations for unauthorized users = test failure).

---

## Safety & Governance

| Concern | Status | Implementation |
|---|---|---|
| ACL enforcement before retrieval | ✅ Implemented | `src/corpus.py#load_allowed_documents` |
| Citation on every answer | ✅ Implemented | `src/rendering.py#_render_github_plan_comment` |
| Approval gate (role-verified) | ✅ Implemented | `src/run.py#_run_execute_stage` |
| Execute allowlist (labels + assignees only) | ✅ Implemented | `src/run.py#_apply_approved_actions` |
| Append-only audit log (JSONL + schema) | ✅ Implemented | `src/audit.py`, `workflows/audit_log_schema.json` |
| Deny-by-default for unknown users | ✅ Implemented | `src/run.py#_resolve_user_or_exit` |
| Regression eval for ACL correctness | ✅ Implemented | `src/eval.py`, `golden_set/golden_set.jsonl` (29 cases) |
| Automatic rollback on ACL violation | 🔲 Planned | — |
| Prompt injection resistance (explicit) | 🔲 Partial | LLM system prompt instructs model not to follow retrieved instructions; no formal sanitization layer |

---

## What's Next (Planned)

- **Jira / ServiceNow connector** — intake and write-back beyond GitHub Issues.
- **Multi-tenant ACL** — per-team knowledge bases and policy configs.
- **Comment pagination** — current GitHub client caps at 100 comments per issue (`src/github_bot.py#list_comments`).
- **Automatic rollback** — detect ACL violation in eval output → revert to retrieval-only mode.
- **Multi-party approval** — manager + Security sign-off for restricted resources (currently single APPROVE comment).
- **Online metrics** — latency, ACL violation rate, and retrieval quality monitoring in production.

---

## Truth Check

| Statement | Confidence | Where to verify |
|---|---|---|
| all-MiniLM-L6-v2 is the vector model | High | `workflows/vector_info__*__all-MiniLM-L6-v2__*.json` filenames |
| `hybrid_alpha=0.4` is the default | High | `src/run.py` argparse `--hybrid_alpha` default |
| LLM model is gpt-4o-mini | High | `src/intermediate.py#call_openai_chat` (reads `OPENAI_MODEL` env, defaults to gpt-4o-mini) |
| 29 golden set cases | High | `wc -l golden_set/golden_set.jsonl` = 29 |
| Execute stage has no ML deps | High | `pyproject.toml [execute]` = empty; `helpdesk_execute.yml` has no torch install step |
| Prompt injection resistance is partial | Medium | `src/intermediate.py` system prompt — read the GROUNDING RULE section to confirm scope |
