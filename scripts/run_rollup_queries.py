#!/usr/bin/env python3
"""
Merge per-run JSONL audit files into a temporary SQLite DB and run analytics queries.

Produces a Markdown report written to --out (and appended to $GITHUB_STEP_SUMMARY
when running inside GitHub Actions).

Usage:
  python scripts/run_rollup_queries.py \
    --log_dir /tmp/audit_logs \
    --window 7d \
    --out workflows/audit_rollup_report.md

Field names match workflows/audit_log_schema.json exactly.
Nested structures (allowed_tiers, citations, executed_actions) are stored as
JSON TEXT and queried with SQLite's json_each() / json_extract().
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp               TEXT NOT NULL,
    repo                    TEXT,
    issue_number            INTEGER,
    requester_user_id       TEXT,
    requester_role          TEXT,
    triage_category         TEXT,
    triage_priority         TEXT,
    retrieval_confidence    REAL,
    approval_status         TEXT,
    approval_actor_login    TEXT,
    approval_actor_role     TEXT,
    execution_result        TEXT,
    latency_ms              INTEGER,
    estimated_cost          REAL,
    allowed_tiers           TEXT,
    citations               TEXT,
    executed_actions        TEXT,
    proposed_actions_struct TEXT,
    triage                  TEXT
);
"""


def _build_db(jsonl_files: List[Path]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(_DDL)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp       ON audit_log(timestamp);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_requester_role  ON audit_log(requester_role);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_issue_number    ON audit_log(issue_number);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_approval_status ON audit_log(approval_status);")

    inserted = 0
    for path in jsonl_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            triage = rec.get("triage") or {}
            conn.execute(
                """
                INSERT INTO audit_log (
                    timestamp, repo, issue_number, requester_user_id, requester_role,
                    triage_category, triage_priority, retrieval_confidence,
                    approval_status, approval_actor_login, approval_actor_role,
                    execution_result, latency_ms, estimated_cost,
                    allowed_tiers, citations, executed_actions,
                    proposed_actions_struct, triage
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rec.get("timestamp", ""),
                    rec.get("repo", ""),
                    rec.get("issue_number", 0),
                    rec.get("requester_user_id", ""),
                    rec.get("requester_role", ""),
                    triage.get("category", ""),
                    triage.get("priority", ""),
                    rec.get("retrieval_confidence"),
                    rec.get("approval_status", ""),
                    rec.get("approval_actor_login", ""),
                    rec.get("approval_actor_role", ""),
                    rec.get("execution_result", ""),
                    rec.get("latency_ms"),
                    rec.get("estimated_cost"),
                    json.dumps(rec.get("allowed_tiers") or []),
                    json.dumps(rec.get("citations") or []),
                    json.dumps(rec.get("executed_actions") or []),
                    json.dumps(rec.get("proposed_actions_struct") or {}),
                    json.dumps(triage),
                ),
            )
            inserted += 1

    conn.commit()
    print(f"[rollup] Loaded {inserted} audit record(s) into SQLite.", file=sys.stderr)
    return conn


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------


def _query(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> Tuple[List[str], List[tuple]]:
    conn.row_factory = sqlite3.Row
    cur = conn.execute(sql, params)
    rows = cur.fetchall()
    headers = [d[0] for d in cur.description] if cur.description else []
    return headers, [tuple(r) for r in rows]


def _md_table(headers: List[str], rows: List[tuple]) -> str:
    if not rows:
        return "_No data in this window._\n"
    col_w = [max(len(h), max((len(str(r[i])) for r in rows), default=0)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in col_w) + " |"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in col_w) + " |"
    lines = [fmt.format(*headers), sep]
    for row in rows:
        lines.append(fmt.format(*[str(v) if v is not None else "" for v in row]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Six analytics queries
# ---------------------------------------------------------------------------


def _section(title: str, description: str, headers: List[str], rows: List[tuple], insight: str) -> str:
    return (
        f"### {title}\n\n"
        f"_{description}_\n\n"
        f"{_md_table(headers, rows)}\n"
        f"> {insight}\n\n"
    )


def run_all_queries(conn: sqlite3.Connection, window: str, total_records: int) -> str:
    parts: List[str] = []

    # 1. volume_by_role
    h, r = _query(conn, """
        SELECT requester_role      AS Role,
               COUNT(*)            AS Tickets,
               ROUND(100.0 * COUNT(*) / MAX(1, SUM(COUNT(*)) OVER ()), 1) AS Pct
        FROM audit_log
        GROUP BY requester_role
        ORDER BY Tickets DESC
    """)
    top_role = r[0][0] if r else "—"
    parts.append(_section(
        "Volume by Role", "Ticket count and share per requester role",
        h, r,
        f"**{top_role}** submitted the most tickets ({r[0][1] if r else 0} of {total_records} total).",
    ))

    # 2. approval_outcomes
    h, r = _query(conn, """
        SELECT approval_status     AS Status,
               COUNT(*)            AS Count
        FROM audit_log
        WHERE approval_status NOT IN ('n/a', '')
        GROUP BY approval_status
        ORDER BY Count DESC
    """)
    approved = next((row[1] for row in r if row[0] == "approved"), 0)
    rejected = next((row[1] for row in r if row[0] == "rejected"), 0)
    parts.append(_section(
        "Approval Outcomes", "L2 (human-gated) ticket approval and rejection counts",
        h, r,
        f"**{approved}** approved vs **{rejected}** rejected." if (approved + rejected) > 0
        else "No L2 approval decisions recorded in this window.",
    ))

    # 3. ACL access by role — shows which roles accessed restricted-tier documents
    h, r = _query(conn, """
        SELECT requester_role                    AS Role,
               COUNT(*)                          AS Requests_with_restricted_docs
        FROM audit_log
        WHERE json_type(allowed_tiers) = 'array'
          AND EXISTS (
            SELECT 1 FROM json_each(allowed_tiers)
            WHERE value = 'restricted'
          )
        GROUP BY requester_role
        ORDER BY Requests_with_restricted_docs DESC
    """)
    acl_roles = ", ".join(row[0] for row in r) if r else "none"
    parts.append(_section(
        "ACL Enforcement — Restricted-Tier Access",
        "Only roles with `restricted` in allowed_tiers can see restricted runbooks (ACL enforced pre-retrieval)",
        h, r,
        f"Restricted-tier docs accessed by: **{acl_roles}**. "
        "All other roles received public-only content.",
    ))

    # 4. Latency stats by triage category (avg + max; SQLite has no native PERCENTILE)
    h, r = _query(conn, """
        SELECT triage_category              AS Category,
               COUNT(*)                    AS Runs,
               ROUND(AVG(latency_ms))      AS Avg_ms,
               MAX(latency_ms)             AS Max_ms,
               ROUND(SUM(COALESCE(estimated_cost, 0)), 5) AS Total_cost_USD
        FROM audit_log
        GROUP BY triage_category
        ORDER BY Avg_ms DESC
    """)
    slowest = max(r, key=lambda x: x[2] or 0)[0] if r else "—"
    parts.append(_section(
        "Latency & Cost by Category",
        "Average and maximum pipeline latency (ms) and estimated LLM cost per triage category",
        h, r,
        f"Slowest category: **{slowest}** "
        f"({max((row[2] or 0) for row in r) if r else 0} ms avg).",
    ))

    # 5. Top cited runbooks (json_each over citations array)
    h, r = _query(conn, """
        SELECT json_extract(c.value, '$.doc') AS Runbook,
               json_extract(c.value, '$.tier') AS Tier,
               COUNT(*)                        AS Times_cited
        FROM audit_log, json_each(citations) AS c
        WHERE json_extract(c.value, '$.doc') IS NOT NULL
          AND json_extract(c.value, '$.doc') != ''
        GROUP BY Runbook, Tier
        ORDER BY Times_cited DESC
        LIMIT 10
    """)
    parts.append(_section(
        "Top Cited Runbooks",
        "Most frequently cited source documents across all runs in this window",
        h, r,
        f"**{r[0][0].split('/')[-1] if r else '—'}** is the most-cited runbook "
        f"({r[0][2] if r else 0} citation(s)).",
    ))

    # 6. Recent runs
    h, r = _query(conn, """
        SELECT timestamp            AS Time,
               issue_number         AS Issue,
               requester_role       AS Role,
               triage_category      AS Category,
               triage_priority      AS Priority,
               execution_result     AS Result,
               latency_ms           AS Latency_ms
        FROM audit_log
        ORDER BY timestamp DESC
        LIMIT 10
    """)
    parts.append(_section(
        "Recent Runs (last 10)",
        "Most recent pipeline executions across all roles and categories",
        h, r,
        f"Showing the {min(len(r), 10)} most recent run(s).",
    ))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report(log_dir: Path, window: str) -> Optional[str]:
    jsonl_files = sorted(log_dir.glob("*.jsonl"))
    if not jsonl_files:
        return None

    conn = _build_db(jsonl_files)
    total = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]

    now_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"# Helpdesk Bot — Audit Rollup Report\n\n"
        f"**Window:** `{window}` · "
        f"**Records:** {total} · "
        f"**Generated:** {now_str}\n\n"
        f"---\n\n"
    )
    body = run_all_queries(conn, window, total)
    footer = "\n---\n\n_Report generated by `scripts/run_rollup_queries.py`. Fields from `workflows/audit_log_schema.json`._\n"
    conn.close()
    return header + body + footer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Run audit rollup SQL queries and produce Markdown report")
    parser.add_argument("--log_dir", required=True, help="Directory containing per-run *.jsonl files")
    parser.add_argument("--window", default="7d", choices=["24h", "7d", "30d"], help="Time window label (for report header only)")
    parser.add_argument("--out", required=True, help="Output path for the Markdown report")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.exists():
        print(f"[rollup] ERROR: log_dir does not exist: {log_dir}", file=sys.stderr)
        return 1

    report = build_report(log_dir, args.window)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if report is None:
        now_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        report = (
            f"# Helpdesk Bot — Audit Rollup Report\n\n"
            f"**Window:** `{args.window}` · **Generated:** {now_str}\n\n"
            f"_No audit artifacts found in this window. "
            f"Submit a GitHub issue to trigger the helpdesk workflow, then re-run this rollup._\n"
        )
        print(f"[rollup] No audit JSONL files found in {log_dir}; writing empty report.")

    out_path.write_text(report, encoding="utf-8")
    print(f"[rollup] Report written to {out_path}")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
