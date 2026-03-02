"""
Append-only audit log with configurable backend.

Backends (AUDIT_BACKEND env var):
  sqlite (default) — writes to workflows/audit_log.db
  jsonl            — writes to workflows/audit_log.jsonl (original format)
  both             — dual-write; SQLite failure silently falls back to JSONL

Column mapping strategy:
  Core queryable fields are first-class SQL columns for fast filtering/aggregation.
  Nested structures (arrays, objects) are stored as JSON TEXT columns for full fidelity
  and can be queried with SQLite's json_extract() / json_each() functions.
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL = """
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
    retrieved               TEXT,
    citations               TEXT,
    executed_actions        TEXT,
    proposed_actions_struct TEXT,
    triage                  TEXT
);
"""

_CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_timestamp       ON audit_log(timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_requester_role  ON audit_log(requester_role);",
    "CREATE INDEX IF NOT EXISTS idx_issue_number    ON audit_log(issue_number);",
    "CREATE INDEX IF NOT EXISTS idx_approval_status ON audit_log(approval_status);",
]

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _db_path(repo_root: Optional[Path] = None) -> Path:
    return (repo_root or Path.cwd()) / "workflows" / "audit_log.db"


def _jsonl_path(repo_root: Optional[Path] = None, path: Optional[Path] = None) -> Path:
    if path is not None:
        return Path(path)
    return (repo_root or Path.cwd()) / "workflows" / "audit_log.jsonl"


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------


def _ensure_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(_CREATE_TABLE_SQL)
    for idx_sql in _CREATE_INDEXES_SQL:
        conn.execute(idx_sql)
    conn.commit()
    return conn


def _append_sqlite(record: Dict[str, Any], repo_root: Optional[Path] = None) -> None:
    triage = record.get("triage") or {}
    conn = _ensure_db(_db_path(repo_root))
    try:
        conn.execute(
            """
            INSERT INTO audit_log (
                timestamp, repo, issue_number, requester_user_id, requester_role,
                triage_category, triage_priority, retrieval_confidence,
                approval_status, approval_actor_login, approval_actor_role,
                execution_result, latency_ms, estimated_cost,
                allowed_tiers, retrieved, citations, executed_actions,
                proposed_actions_struct, triage
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record.get("timestamp", ""),
                record.get("repo", ""),
                record.get("issue_number", 0),
                record.get("requester_user_id", ""),
                record.get("requester_role", ""),
                triage.get("category", ""),
                triage.get("priority", ""),
                record.get("retrieval_confidence"),
                record.get("approval_status", ""),
                record.get("approval_actor_login", ""),
                record.get("approval_actor_role", ""),
                record.get("execution_result", ""),
                record.get("latency_ms"),
                record.get("estimated_cost"),
                json.dumps(record.get("allowed_tiers") or [], ensure_ascii=False),
                json.dumps(record.get("retrieved") or [], ensure_ascii=False),
                json.dumps(record.get("citations") or [], ensure_ascii=False),
                json.dumps(record.get("executed_actions") or [], ensure_ascii=False),
                json.dumps(record.get("proposed_actions_struct") or {}, ensure_ascii=False),
                json.dumps(triage, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# JSONL helper
# ---------------------------------------------------------------------------


def _append_jsonl(
    record: Dict[str, Any],
    path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> None:
    p = _jsonl_path(repo_root, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def append_record(
    record: Dict[str, Any],
    path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> None:
    """
    Append a single audit record using the configured backend.

    Backend is controlled by the AUDIT_BACKEND environment variable:
      sqlite (default) — core columns + JSON TEXT for nested structs
      jsonl            — append-only JSONL (original format)
      both             — dual-write; SQLite failure silently falls back to JSONL

    Audit failures never crash the main pipeline.
    """
    backend = os.environ.get("AUDIT_BACKEND", "sqlite").lower()

    if backend == "jsonl":
        _append_jsonl(record, path=path, repo_root=repo_root)
        return

    if backend == "both":
        _append_jsonl(record, path=path, repo_root=repo_root)

    # sqlite or both: attempt SQLite; on failure silently fall back to JSONL
    try:
        _append_sqlite(record, repo_root=repo_root)
    except Exception:
        if backend == "sqlite":
            _append_jsonl(record, path=path, repo_root=repo_root)

