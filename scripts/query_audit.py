#!/usr/bin/env python3
"""
Demo-friendly audit log query tool.

Requires the pipeline to have run at least once with AUDIT_BACKEND=sqlite (default).

Usage:
  python scripts/query_audit.py --query volume_by_role
  python scripts/query_audit.py --query recent --days 30
  python scripts/query_audit.py --query latency_by_category
  python scripts/query_audit.py --query approval_outcomes
  python scripts/query_audit.py --query rejections
  python scripts/query_audit.py --query acl_restricted_access
  python scripts/query_audit.py --query high_priority --days 7
  python scripts/query_audit.py --query cost_by_role
  python scripts/query_audit.py --query cost_by_role --role "IT Admin"
"""

import argparse
import sqlite3
from pathlib import Path

# ---------------------------------------------------------------------------
# Canned queries
# Each entry: sql, params(args) -> tuple, insight(rows, args) -> str
# ---------------------------------------------------------------------------

QUERIES = {
    "volume_by_role": {
        "description": "Ticket count broken down by requester role",
        "sql": """
            SELECT requester_role      AS Role,
                   COUNT(*)            AS Tickets
            FROM audit_log
            GROUP BY requester_role
            ORDER BY Tickets DESC
        """,
        "params": lambda args: (),
        "insight": lambda rows, args: (
            f"→ {rows[0][0]} accounts for the most tickets "
            f"({rows[0][1]} of {sum(r[1] for r in rows)} total)."
            if rows else "→ No data yet."
        ),
    },
    "recent": {
        "description": "Most recent tickets within a lookback window",
        "sql": """
            SELECT timestamp           AS Time,
                   issue_number        AS Issue,
                   requester_role      AS Role,
                   triage_category     AS Category,
                   execution_result    AS Result
            FROM audit_log
            WHERE timestamp > datetime('now', '-' || ? || ' days')
            ORDER BY timestamp DESC
            LIMIT 20
        """,
        "params": lambda args: (args.days,),
        "insight": lambda rows, args: f"→ {len(rows)} ticket(s) in the last {args.days} days.",
    },
    "latency_by_category": {
        "description": "Average pipeline latency and total cost per triage category",
        "sql": """
            SELECT triage_category                         AS Category,
                   COUNT(*)                               AS Runs,
                   ROUND(AVG(latency_ms))                 AS Avg_ms,
                   ROUND(SUM(COALESCE(estimated_cost, 0)), 5) AS Total_cost_USD
            FROM audit_log
            GROUP BY triage_category
            ORDER BY Runs DESC
        """,
        "params": lambda args: (),
        "insight": lambda rows, args: (
            f"→ Highest avg latency: {max(rows, key=lambda r: r[2] or 0)[0]} "
            f"({max(rows, key=lambda r: r[2] or 0)[2]} ms avg)."
            if rows else "→ No data yet."
        ),
    },
    "approval_outcomes": {
        "description": "Approval vs rejection counts for L2 (human-gated) tickets",
        "sql": """
            SELECT approval_status     AS Status,
                   COUNT(*)            AS Count
            FROM audit_log
            WHERE approval_status NOT IN ('n/a', '')
            GROUP BY approval_status
            ORDER BY Count DESC
        """,
        "params": lambda args: (),
        "insight": lambda rows, args: (
            f"→ Approval rate: "
            f"{next((r[1] for r in rows if r[0]=='approved'), 0)} approved "
            f"vs {next((r[1] for r in rows if r[0]=='rejected'), 0)} rejected."
            if rows else "→ No L2 approval records yet."
        ),
    },
    "rejections": {
        "description": "Breakdown of rejection reasons and which approver role rejected",
        "sql": """
            SELECT execution_result    AS Reason,
                   approval_actor_role AS Approver_Role,
                   COUNT(*)            AS Count
            FROM audit_log
            WHERE execution_result LIKE 'rejected%'
            GROUP BY execution_result, approval_actor_role
            ORDER BY Count DESC
        """,
        "params": lambda args: (),
        "insight": lambda rows, args: (
            f"→ {sum(r[2] for r in rows)} total rejection(s) across {len(rows)} reason(s)."
            if rows else "→ No rejections recorded."
        ),
    },
    "acl_restricted_access": {
        "description": "Which roles have ever accessed restricted-tier documents (ACL enforcement check)",
        "sql": """
            SELECT requester_role      AS Role,
                   COUNT(*)            AS Restricted_Tier_Requests
            FROM audit_log
            WHERE json_type(allowed_tiers) = 'array'
              AND EXISTS (
                SELECT 1 FROM json_each(allowed_tiers)
                WHERE value = 'restricted'
              )
            GROUP BY requester_role
            ORDER BY Restricted_Tier_Requests DESC
        """,
        "params": lambda args: (),
        "insight": lambda rows, args: (
            f"→ ACL enforced: only {', '.join(r[0] for r in rows)} "
            f"role(s) accessed restricted-tier docs."
            if rows else "→ No restricted-tier access recorded."
        ),
    },
    "high_priority": {
        "description": "High and Critical priority tickets within a lookback window",
        "sql": """
            SELECT timestamp           AS Time,
                   issue_number        AS Issue,
                   requester_role      AS Role,
                   triage_priority     AS Priority,
                   execution_result    AS Result
            FROM audit_log
            WHERE triage_priority IN ('High', 'Critical')
              AND timestamp > datetime('now', '-' || ? || ' days')
            ORDER BY timestamp DESC
        """,
        "params": lambda args: (args.days,),
        "insight": lambda rows, args: (
            f"→ {len(rows)} High/Critical ticket(s) in the last {args.days} days."
        ),
    },
    "cost_by_role": {
        "description": "Estimated LLM API cost broken down by requester role",
        "sql": """
            SELECT requester_role                              AS Role,
                   COUNT(*)                                   AS Tickets,
                   ROUND(SUM(COALESCE(estimated_cost, 0)), 5) AS Total_cost_USD,
                   ROUND(AVG(COALESCE(estimated_cost, 0)), 6) AS Avg_cost_USD
            FROM audit_log
            {role_filter}
            GROUP BY requester_role
            ORDER BY Total_cost_USD DESC
        """,
        "params": lambda args: (args.role,) if args.role else (),
        "insight": lambda rows, args: (
            f"→ Total estimated API cost: "
            f"${sum(r[2] or 0 for r in rows):.5f} USD "
            f"across {sum(r[1] for r in rows)} ticket(s)."
            if rows else "→ No cost data recorded yet."
        ),
    },
}

# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------


def _print_table(headers: list, rows: list) -> None:
    if not rows:
        print("  (no results)")
        return
    col_widths = [
        max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
        for i, h in enumerate(headers)
    ]
    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in col_widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*[str(v) if v is not None else "" for v in row]))
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query the ACL RAG audit log (SQLite)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {name:25s} {info['description']}"
            for name, info in QUERIES.items()
        ),
    )
    parser.add_argument(
        "--query", required=True, choices=list(QUERIES),
        metavar="QUERY", help=f"Canned query name. Choices: {', '.join(QUERIES)}",
    )
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30)")
    parser.add_argument("--role", type=str, default=None, help="Filter by requester_role (e.g. 'IT Admin')")
    parser.add_argument(
        "--db", type=str, default=None,
        help="Path to audit_log.db (default: workflows/audit_log.db)",
    )
    args = parser.parse_args()

    db_path = (
        Path(args.db) if args.db
        else Path(__file__).parent.parent / "workflows" / "audit_log.db"
    )
    if not db_path.exists():
        print(f"[error] DB not found at {db_path}")
        print("  Run the pipeline first (AUDIT_BACKEND=sqlite is the default).")
        print("  Or run:  python scripts/seed_demo_audit.py  to generate sample data.")
        return 1

    entry = QUERIES[args.query]
    sql = entry["sql"]

    if args.query == "cost_by_role":
        sql = sql.replace("{role_filter}", "WHERE requester_role = ?" if args.role else "")

    params = entry["params"](args)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        headers = [d[0] for d in cursor.description] if cursor.description else []
        plain_rows = [tuple(row) for row in rows]
    finally:
        conn.close()

    print(f"\n=== {args.query.upper().replace('_', ' ')} ===")
    print(f"    {entry['description']}\n")
    _print_table(headers, plain_rows)
    print()
    print(entry["insight"](plain_rows, args))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
