# ACL-RAG IT Helpdesk Copilot

**An enterprise-grade IT helpdesk bot that proposes and executes ticket resolution steps — grounded in access-controlled runbooks, gated by approval policy, and fully auditable.**

---

## What It Does

- **Triages** incoming GitHub Issues using a deterministic policy: classifies category (VPN, Access, MFA, Onboarding), assigns priority, and decides whether the ticket is L1 (auto-execute) or L2 (requires IT Admin approval).
- **Proposes** next steps via hybrid RAG (keyword + vector), retrieving only from the document tiers the requester is authorized to see. Every step is backed by a citation.
- **Executes** approved actions (label updates, assignments) and notifies IT support via Slack — queue alert for all tickets, detailed urgent alert for High/Critical issues.

---

## Why This Matters

Three constraints that enterprise production systems can't skip:

| Constraint | How it's enforced here |
|---|---|
| **Data safety** | ACL filtering runs *before* retrieval. Restricted runbooks never appear in an Employee's context window. |
| **Trust & auditability** | Every answer cites the runbook section it came from. Every run writes an append-only audit record. |
| **Approval-gated execution** | L2 tickets (e.g. access requests) are locked at `status:pending-approval`. Only a verified IT Admin role can unlock execution. |

---

## Quickstart

### Install

```bash
# CLI-only (keyword retrieval, no ML deps)
pip install -e .

# With hybrid retrieval (vector + keyword)
pip install -e ".[vector]"
```

Requires Python ≥ 3.10. Set `OPENAI_API_KEY` to enable LLM synthesis (optional — deterministic fallback works without it).

### Run: Employee asking about a VPN issue

```bash
python -m src.run \
  --mode cli \
  --user_id u001 \
  --issue "VPN authentication failed right after I enter my password." \
  --retriever hybrid --hybrid_alpha 0.4 --top_k 6 \
  --llm_intermediate --llm_propose
```

**Expected output (abbreviated):**
```json
{
  "answer": "Next steps:\n- Confirm SSO sign-in; check VPN admin console for account status (S1)\n- Sign out of VPN client; restart VPN client service (S2)\n- Disconnect, then reconnect (S3)",
  "citations": [
    {"doc": "docs/internal/rb-001-vpn-troubleshooting.md", "section": "Step 2: Authentication and account status checks", "tier": "internal"},
    {"doc": "docs/public/rb-003-vpn-basics-how-to-connect.md", "section": "Step 2: Sign in to VPN and retry", "tier": "public"}
  ],
  "retrieval_confidence": 0.80
}
```

### Run: IT Admin on the same issue

```bash
python -m src.run \
  --mode cli \
  --user_id u005 \
  --issue "VPN authentication failed right after I enter my password." \
  --retriever hybrid --hybrid_alpha 0.4 --top_k 6 \
  --llm_intermediate --llm_propose
```

Same issue text, different user → additional `restricted` runbook sections appear in citations.

---

## Demo Scenarios

### Scenario 1 — L1: VPN issue (Employee, no approval needed)

1. Employee submits a GitHub Issue using the IT helpdesk form (`Request Type: VPN`).
2. The propose workflow triggers. The bot resolves the requester's role (`Employee`) and allowed tiers (`public`, `internal`) from `workflows/directory.csv`.
3. Triage classifies this as L1 — no approval required.
4. Bot posts the Proposed Plan comment with hybrid-retrieved, cited next steps and immediately applies `status:executed`.
5. A summary notification lands in `#it-helpdesk-queue` on Slack.

### Scenario 2 — L2: Access request (Employee → IT Admin approval)

1. Employee submits an access request (`Request Type: Access`, `Urgency: High`).
2. Triage classifies as L2 — blocked at `status:pending-approval`.
3. Bot posts the plan using only `public` + `internal` runbooks (Employee tiers).
4. Simultaneously, the bot runs the pipeline **as IT Admin** (with `restricted` tier unlocked), embeds the results invisibly in the comment, and stores them for Slack.
5. An Employee comments `APPROVE` → rejected. Only an IT Admin role passes the approval gate.
6. IT Admin (Yuning521 / u005) comments `APPROVE` → bot validates role, applies `status:executed`.
7. Two Slack messages fire: queue summary to `#it-helpdesk-queue`, and a detailed alert with IT Admin next steps and **restricted-runbook citations** to `#it-helpdesk-urgent`.

**ACL differentiation — same issue, different context window:**

| | Employee (u001) | IT Admin (u005) |
|---|---|---|
| Allowed tiers | `public`, `internal` | `public`, `internal`, `restricted` |
| Sources cited | `rb-005-access-request-basics-approvals-sla.md` (public), `rb-004-access-request-shared-drive.md` (internal) | `rb-001-access-grant-policy-procedure.md` (restricted), `rb-004-access-request-shared-drive.md` (internal) |
| Steps framed as | Expectations (what will happen to your ticket) | Action checklist (IAM console steps, approval chain) |

Restricted content is **filtered before retrieval**, not filtered after. The model never sees it for unauthorized users.

---

## Architecture

```
GitHub Issue
     │
     ▼
┌─────────────────────────────────────────────────────┐
│  Propose Stage  (helpdesk_propose.yml)               │
│                                                      │
│  1. Resolve user → role + allowed_tiers              │
│     (directory.csv + ROLE_TIER_MAP)                  │
│                                                      │
│  2. Load docs filtered to allowed_tiers              │
│     (docs/public/, docs/internal/, docs/restricted/) │
│                                                      │
│  3. Hybrid retrieval: keyword (TF-IDF) + vector      │
│     (all-MiniLM-L6-v2), heading-category bias        │
│                                                      │
│  4. Build intermediate: evidence bullets + steps     │
│     deterministic fallback or gpt-4o-mini (optional) │
│                                                      │
│  5. Triage: category + risk level (L1/L2)            │
│     from TRIAGE_POLICY; source: issue form field     │
│                                                      │
│  6. Post GitHub plan comment + apply labels          │
│     L1 → status:executed immediately                 │
│     L2 → status:pending-approval, blocked            │
│                                                      │
│  7. For L2: embed IT Admin steps (hidden HTML) for   │
│     execute stage to consume without re-running      │
│                                                      │
│  8. Write audit record (append-only JSONL)           │
└─────────────────────────────────────────────────────┘
     │ (L2 only: user comments "APPROVE")
     ▼
┌─────────────────────────────────────────────────────┐
│  Execute Stage  (helpdesk_execute.yml)               │
│  (lightweight: no ML deps)                           │
│                                                      │
│  1. Validate approver role against directory         │
│  2. Apply status:executed label                      │
│  3. Parse IT Admin steps from hidden comment         │
│  4. Fire Slack: queue (all) + urgent (High/Critical) │
│  5. Write audit record                               │
└─────────────────────────────────────────────────────┘
```

### Component map

| Component | Responsibility | Implemented in |
|---|---|---|
| **Triage policy** | Category/priority classification, L1/L2 assignment, approval role | `src/triage.py` → `TRIAGE_POLICY`, `triage_issue` |
| **ACL resolver** | Role → allowed tiers, per-user exception grants | `src/triage.py` → `ROLE_TIER_MAP`; `src/corpus.py` → `resolve_user`, `load_allowed_documents` |
| **Document corpus** | Markdown section parser, policy co-injection (Safety Notes), source catalog builder | `src/corpus.py` → `parse_markdown_sections`, `build_source_catalog` |
| **Hybrid retrieval** | TF-IDF keyword + all-MiniLM-L6-v2 vector, heading-category bias, hybrid alpha blend | `src/retrieval.py` → `retrieve`, `_apply_hybrid_diversity` |
| **Intermediate builder** | Evidence bullets, deduplicated summary steps, confidence scoring; gpt-4o-mini or deterministic | `src/intermediate.py` → `build_intermediate`, `build_proposal` |
| **Rendering** | GitHub comment formatter, plan parser for execute stage | `src/rendering.py` → `_render_github_plan_comment`, `_find_latest_proposed_plan_and_approve` |
| **GitHub client** | Post/edit comments, add labels, get issue, verify approver | `src/github_bot.py` |
| **Slack notifier** | Queue + urgent message formatters, webhook poster (stdlib urllib) | `src/slack_bot.py` → `notify_queue`, `notify_urgent` |
| **Audit logger** | Configurable backend (SQLite default, JSONL fallback); one record per run | `src/audit.py` → `append_record` |
| **Orchestrator** | Argparse entry point, stage routing, IT Admin pre-embed for Slack | `src/run.py` → `main`, `_write_audit_and_maybe_github`, `_run_execute_stage` |

---

## Evaluation

```bash
python -m src.eval
# → workflows/eval_policy_results.csv
# → workflows/eval_policy_report.md
```

**29 test cases** in `golden_set/golden_set.jsonl`. Each case specifies:

| Field | What it checks |
|---|---|
| `expected_category` | Triage classification correctness |
| `expected_priority` | Priority assignment correctness |
| `expected_approval` | L1 (`n/a`) vs L2 (`L2_requires_IT_Admin`) |
| `must_cite` | At least one citation matches this doc name |
| `must_not_cite: ["restricted"]` | ACL enforcement — no restricted docs for unauthorized users |

Cases include cross-role ACL pairs: the same issue run as Employee (must not cite restricted) and as IT Admin (must cite restricted). Any restricted citation for an unauthorized user is a test failure.

Retrieval quality is evaluated separately:
```bash
python scripts/eval_retrieval.py
# → workflows/eval_retrieval_results.csv
# → workflows/eval_retrieval_report.md
```

---

## Repo Layout

```
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── it-helpdesk-request.yml   # Structured issue form (Request Type, Urgency, System, ...)
│   └── workflows/
│       ├── helpdesk_propose.yml       # Triggers on issue opened/edited/reopened
│       └── helpdesk_execute.yml       # Triggers on "APPROVE" comment
│
├── docs/                              # Knowledge base (runbooks)
│   ├── public/                        # 5 runbooks — all users
│   ├── internal/                      # 5 runbooks — Employee, Engineer, IT Admin
│   └── restricted/                    # 5 runbooks — IT Admin only
│
├── golden_set/
│   └── golden_set.jsonl               # 29 evaluation test cases
│
├── scripts/
│   ├── eval_policy.py                 # Alias for src.eval
│   ├── eval_retrieval.py              # Retrieval quality evaluation
│   ├── self_check.py                  # Import/smoke check
│   └── smoke_retriever.sh             # Quick CLI smoke test
│
├── src/
│   ├── run.py                         # Orchestrator + argparse entry point
│   ├── triage.py                      # TRIAGE_POLICY, category classification
│   ├── corpus.py                      # Doc loading, parsing, source catalog
│   ├── retrieval.py                   # Hybrid retrieval engine
│   ├── intermediate.py                # Evidence extraction, LLM/deterministic synthesis
│   ├── rendering.py                   # GitHub comment formatting
│   ├── github_bot.py                  # GitHub API client (stdlib urllib only)
│   ├── slack_bot.py                   # Slack webhook client (stdlib urllib only)
│   ├── audit.py                       # Append-only JSONL audit logger
│   ├── eval.py                        # Golden set evaluation harness
│   └── text_utils.py                  # Keyword scoring, hybrid blending
│
├── tests/
│   ├── test_confidence.py
│   ├── test_intermediate_retrieval.py
│   ├── test_proposal_guard.py
│   └── test_retrieval.py
│
├── workflows/
│   ├── directory.csv                  # User → role + allowed tiers (source of truth)
│   ├── acl_policy.md                  # ACL policy spec (roles, tiers, enforcement rules)
│   ├── approval_gate.md               # Approval workflow spec
│   ├── audit_log.jsonl                # Runtime audit log (append-only)
│   ├── audit_log_schema.json          # Audit record schema
│   └── vector_index_*.npz / *.json   # Pre-built vector indexes (per tier combination)
│
└── pyproject.toml                     # deps: base (no ML), [vector] adds sentence-transformers
```

---

## Configuration

| Env var | Required | Purpose |
|---|---|---|
| `GITHUB_TOKEN` | Yes (GitHub mode) | Post comments, add labels |
| `OPENAI_API_KEY` | No | Enables LLM synthesis; deterministic fallback used when absent |
| `OPENAI_MODEL` | No | Defaults to `gpt-4o-mini` |
| `SLACK_WEBHOOK_QUEUE` | No | Slack `#it-helpdesk-queue` notifications |
| `SLACK_WEBHOOK_URGENT` | No | Slack `#it-helpdesk-urgent` (High/Critical issues only) |

**Key CLI flags:**

```
--mode          cli | github
--user_id       User ID from directory.csv (required in CLI mode)
--retriever     keyword | vector | hybrid  (default: hybrid)
--hybrid_alpha  0.0–1.0; weight on keyword vs vector  (default: 0.4)
--top_k         Retrieved sections per query  (default: 5)
--llm_intermediate   Use gpt-4o-mini for step synthesis
--llm_propose        Use gpt-4o-mini for comment summary
--github_stage  propose | execute  (default: propose)
```

---

## Governance & Observability

Every workflow run produces two layers of audit output — no external database required.

### Per-run summary (every issue submission)

Each `helpdesk_propose` and `helpdesk_execute` run writes a structured JSONL audit record (`AUDIT_BACKEND=jsonl`) and uploads it as a uniquely-named GitHub Actions artifact (`audit-{run_id}`). A Markdown summary is also rendered directly on the Actions run page (Job Summary) showing:

| Field | Example |
|---|---|
| Requester role | `IT Admin` |
| Triage category / priority | `Access / High` |
| ACL tiers accessed | `public, restricted ⚠️` |
| Execution result | `⏳ pending approval` |
| Retrieval confidence | `0.821` |

The ⚠️ flag on restricted-tier access is the single clearest proof of ACL enforcement working.

### Admin rollup (aggregated metrics across runs)

A separate `Audit Rollup` workflow ([`.github/workflows/audit_rollup.yml`](.github/workflows/audit_rollup.yml)) can be triggered manually (`Actions → Audit Rollup → Run workflow`) or runs daily at 08:00 UTC. It:

1. Downloads audit artifacts from recent successful helpdesk runs via the GitHub REST API
2. Merges all JSONL records into a temporary in-memory SQLite database (WAL mode, indexed)
3. Runs six SQL analytics queries and renders results as a Markdown report

**Available queries:**

| Query | What it shows |
|---|---|
| Volume by role | Ticket distribution across Employee / Engineer / IT Admin |
| Approval outcomes | L2 approved vs rejected counts |
| ACL enforcement | Which roles accessed restricted-tier documents |
| Latency & cost by category | Avg/max pipeline latency and LLM cost per triage type |
| Top cited runbooks | Most frequently retrieved source documents |
| Recent runs | Last 10 executions with role, category, result |

The report is rendered on the rollup run's Job Summary page and also uploaded as a downloadable artifact (`audit-rollup-{run_id}`). No data is committed back to the repo.

---

## Limitations

- **GitHub Issues only.** No integrations with Jira, ServiceNow, or other ticketing systems.
- **Execute stage is lightweight by design.** No ML deps in the execute workflow — Slack urgent steps rely on a hidden HTML comment embedded during propose, with keyword-only fallback for older issues.
- **Comment pagination not implemented.** Issues with more than 100 comments may miss the plan or approve comment.
- **Single-repo deployment.** No multi-tenant or multi-repo support.
- **Vector index is prebuilt.** Run `--rebuild_index` to regenerate after adding documents.
- **Approval is a single APPROVE comment.** No timeout, no escalation path, no multi-party signature.

---

## Roadmap

- [ ] Jira / ServiceNow connector (intake + write-back)
- [ ] Multi-tenant: per-team ACL policies and knowledge bases
- [ ] Online metrics dashboard (latency, ACL violation rate, user feedback)
- [ ] Automatic rollback on ACL violation detection
- [ ] Multi-party approval signatures (e.g., manager + Security for restricted resources)
- [ ] Comment pagination (>100 comments)
- [ ] Re-ranking layer (cross-encoder) on top of hybrid retrieval
- [ ] LLM-as-judge groundedness scoring in eval harness

---

## License / Disclaimer

This is a portfolio/demo project. Runbooks and directory data are synthetic. Not intended for production use without security review.

---

*Built with: Python 3.11 · sentence-transformers (all-MiniLM-L6-v2) · OpenAI gpt-4o-mini · GitHub Actions · Slack Webhooks*
