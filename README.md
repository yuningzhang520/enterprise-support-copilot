# Enterprise Support Copilot

**Turns IT tickets into resolution guidance grounded in an internal knowledge base, using multi-step workflow orchestration to reduce back-and-forth. Designed for enterprise safety and governance.**

▶️ **Demo video (5:44):** https://youtu.be/s48JH07sqMo

[![Demo video](assets/demo_thumb.png)](https://youtu.be/s48JH07sqMo)

<img src="assets/system_workflow.png" alt="System's Workflow" width="850">

---

## What It Does

- **Triages** incoming GitHub Issues based on policy: classifies category, assigns priority, and decides whether the ticket is low-risk L1 (auto-execute) or high-risk L2 (requires IT Admin approval).
- **Proposes** next steps via hybrid RAG (keyword + vector), retrieving only from the document tiers the requester is authorized to see. Every step is backed by a citation.
- **Executes** approved actions (label updates, assignments) and notifies IT support via Slack: queue alert for all tickets, detailed urgent alert for High/Critical issues.

---

## Why This Matters

Three constraints that enterprise production systems can't skip:

| Constraint | How it's enforced here |
|---|---|
| **Data safety** | Access control before retrieval (ACL-aware RAG). |
| **Trust & auditability** | Section-level citations + per-run audit log. |
| **Governance** | Approval-gated execution (propose → approve → execute) for L2/high-risk tickets. |

---

## Quickstart

> The CLI uses the same **structured language** as the GitHub Issue intake form (e.g., `Request Type`, `Urgency`, `Error`, `Duration`). This mirrors how tickets are submitted in production support workflows.

### Install

```bash
python3 -m pip install -e ".[vector]"   # hybrid retrieval (vector + keyword)
export OPENAI_API_KEY=...              # optional (enables LLM synthesis)
```

Python ≥ 3.10 required. To run without an LLM, omit --llm_intermediate --llm_propose.

### Run: Employee asking about access request issue.

```bash
python3 -m src.run --mode cli --user_id u001 \
  --issue "Access request: Please grant 7-day READ access to Google Drive Shared Drive 'Tech-Industry-Client-Enablement' folder 'Q1_Client_Deck' for a client presentation. Urgency: High. Current error: Access denied." \
  --llm_intermediate --llm_propose
```

Expected: allowed_tiers = public, internal and citations contain **no** restricted.

### Run: IT Admin on the same issue

```bash
python3 -m src.run --mode cli --user_id u005 \
  --issue "Access request: Please grant 7-day READ access to Google Drive Shared Drive 'Tech-Industry-Client-Enablement' folder 'Q1_Client_Deck' for a client presentation. Urgency: High. Current error: Access denied." \
  --llm_intermediate --llm_propose
```

Expected: allowed_tiers includes restricted and citations may include tier: restricted (policy/procedure).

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

High-level: GitHub Issue → **Propose** (ACL filter → hybrid retrieval → cited steps → triage L1/L2)  
→ (L2) **Approval gate** (`APPROVE` by IT Admin) → **Execute** (labels + optional Slack) → **Audit log** (per-run record)


<details>
<summary><b>Details: workflow stages + component map</b></summary>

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
</details>

---

## Evaluation

Golden-set regression tests validate **triage**, **approval gating (L1/L2)**, and **ACL enforcement** (unauthorized users must not cite `restricted`).

```bash
python3 -m src.eval
# → workflows/eval_policy_results.csv
# → workflows/eval_policy_report.md
```

(Optional) Retrieval quality is evaluated separately:
```bash
python3 scripts/eval_retrieval.py
# → workflows/eval_retrieval_results.csv
# → workflows/eval_retrieval_report.md
```

<details>
<summary><b>Golden set schema (29 cases)</b></summary>

**29 test cases** in `golden_set/golden_set.jsonl`. Each case specifies:

| Field | What it checks |
|---|---|
| `expected_category` | Triage classification correctness |
| `expected_priority` | Priority assignment correctness |
| `expected_approval` | L1 (`n/a`) vs L2 (`L2_requires_IT_Admin`) |
| `must_cite` | At least one citation matches this doc name |
| `must_not_cite: ["restricted"]` | ACL enforcement — no restricted docs for unauthorized users |

Cases include cross-role ACL pairs: the same issue run as Employee (must not cite restricted) and as IT Admin (must cite restricted). Any restricted citation for an unauthorized user is a test failure.

</details>


---

## Repo layout

<details>
<summary><b>Directory structure</b></summary>

```
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── it-helpdesk-request.yml   # Structured issue form (Request Type, Urgency, System, ...)
│   └── workflows/
│       ├── helpdesk_propose.yml       # Triggers on issue opened/edited/reopened
│       ├── helpdesk_execute.yml       # Triggers on "APPROVE" comment
│       └── audit_rollup.yml           # Manual/scheduled audit analytics rollup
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
│   ├── query_audit.py                 # Local SQLite audit log queries (8 canned queries)
│   ├── rollup_download_artifacts.py   # Downloads per-run audit artifacts via GitHub REST API
│   ├── run_rollup_queries.py          # Merges artifacts into SQLite, runs analytics, renders report
│   ├── write_step_summary.py          # Generates per-run Markdown summary for GitHub Actions Job Summary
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
│   ├── audit.py                       # Configurable audit backend (SQLite default, JSONL fallback)
│   ├── eval.py                        # Golden set evaluation harness
│   └── text_utils.py                  # Keyword scoring, hybrid blending
│
├── tests/
│   ├── test_confidence.py
│   ├── test_intermediate_retrieval.py
│   ├── test_proposal_guard.py
│   └── test_retrieval.py
│
├── docs/
│   └── workflows/
│       └── approval_gate.md           # Approval workflow spec (human-readable)
│
├── workflows/
│   ├── directory.csv                  # User → role + allowed tiers (source of truth)
│   ├── acl_policy.md                  # ACL policy spec (roles, tiers, enforcement rules)
│   ├── audit_log.jsonl                # Runtime audit log (append-only)
│   ├── audit_log.db                   # Runtime audit log (SQLite)
│   ├── audit_log_schema.json          # Audit record schema
│   └── vector_index_*.npz / *.json   # Pre-built vector indexes (per tier combination)
│
└── pyproject.toml                     # deps: base (no ML), [vector] adds sentence-transformers
```
</details>

---

## Configuration

### Environment variables

| Env var | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | No | Enables LLM synthesis (`--llm_intermediate`, `--llm_propose`) |
| `GITHUB_TOKEN` | Yes (GitHub mode) | Post comments and apply labels in GitHub Issues mode |
| `SLACK_WEBHOOK_QUEUE` | No | Slack queue notifications (optional) |
| `SLACK_WEBHOOK_URGENT` | No | Slack urgent notifications for High/Critical (optional) |
| `OPENAI_MODEL` | No | Defaults to `gpt-4o-mini` |

### CLI flags (common)

```text
--mode              cli | github
--user_id           User ID from workflows/directory.csv (CLI mode)
--issue             Issue text (CLI mode)
--llm_intermediate  Use LLM to synthesize evidence → steps (optional)
--llm_propose       Use LLM to generate summary/plan text (optional)
--github_stage      propose | execute (GitHub mode)
```

<details>
<summary><b>Advanced retrieval flags</b></summary>

```text
--retriever     keyword | vector | hybrid   (default: hybrid)
--hybrid_alpha  0.0–1.0  (default: 0.4)
--top_k         Retrieved sections per query (default: 5)
```
</details>

---

## Governance & Observability

- Each run writes a structured **audit record** (JSONL) capturing role, allowed tiers, citations, triage, approvals, and execution outcomes.
- An **Audit Rollup** GitHub Action aggregates recent runs into a SQL-backed report (approvals, ACL access by role, latency/cost, top cited runbooks).

<details>
<summary><b>Details: audit records + rollup queries</b></summary>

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

</details>

---

## Limitations (demo scope)

- **GitHub Issues only** as the ticketing surface (no Jira/ServiceNow integrations).
- **Single-repo, single-tenant demo** (no multi-tenant policies or multi-repo deployment).
- **Approval model is minimal** (single `APPROVE` comment; no timeout/escalation or multi-party signatures).
- **Vector index is prebuilt** for demo speed (rebuild required after adding documents).
- **Notifications are optional** (Slack alerts require webhook configuration).

---

## Roadmap

- [ ] Jira / ServiceNow connector (intake + write-back)
- [ ] Multi-party approval (e.g., manager + Security for restricted resources)
- [ ] Re-ranking layer (cross-encoder) on top of hybrid retrieval

---

## License / Disclaimer

Portfolio/demo system with synthetic runbooks and directory data; not intended for production use without security review.

---

*Built with: Python 3.11 · sentence-transformers (all-MiniLM-L6-v2) · OpenAI gpt-4o-mini · GitHub Actions · Slack Webhooks*
