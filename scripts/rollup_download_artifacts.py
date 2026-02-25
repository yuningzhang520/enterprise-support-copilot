#!/usr/bin/env python3
"""
Download per-run audit artifacts from recent successful GitHub Actions workflow runs.

Each helpdesk_propose / helpdesk_execute run uploads an artifact named
audit-{run_id} containing workflows/audit_log.jsonl. This script downloads
all such artifacts within the requested time window, extracts the JSONL files,
and writes them into --out_dir as individual files named {run_id}.jsonl.

Usage:
  python scripts/rollup_download_artifacts.py \
    --repo owner/name \
    --workflows helpdesk_propose.yml helpdesk_execute.yml \
    --window 7d \
    --max_runs 50 \
    --out_dir /tmp/audit_logs

Requires: GITHUB_TOKEN env var with actions:read permission.
"""

import argparse
import io
import json
import os
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_GH_API = "https://api.github.com"


def _api_get(path: str, token: str) -> Any:
    url = f"{_GH_API}{path}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Raises HTTPError on any redirect so we can extract the Location manually."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


def _download_bytes(url: str, token: str) -> bytes:
    """
    Download an artifact zip from GitHub's API, handling the Azure redirect correctly.

    GitHub's artifact download endpoint returns a 302 to Azure Blob Storage.
    Python's urllib propagates ALL headers (including Authorization) on redirect;
    Azure rejects the Bearer token with 401. We stop at the 302, extract the
    Location URL from the error headers, then download from Azure with no auth.
    """
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    # _NoRedirectHandler is a subclass of HTTPRedirectHandler; build_opener skips
    # the default HTTPRedirectHandler in favour of ours, which raises on redirect.
    opener = urllib.request.build_opener(_NoRedirectHandler())

    azure_url = ""
    try:
        with opener.open(req, timeout=30) as resp:
            return resp.read()  # Direct 200 — unlikely for artifact downloads
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        azure_url = exc.headers.get("Location", "")
        if not azure_url:
            raise RuntimeError(f"Redirect {exc.code} but no Location header") from exc

    # Download from Azure Blob Storage — no Authorization header
    with urllib.request.urlopen(urllib.request.Request(azure_url), timeout=120) as resp:
        return resp.read()


def _parse_window(window: str) -> datetime:
    """Return the UTC datetime cutoff for the given window string (24h / 7d / 30d)."""
    now = datetime.now(tz=timezone.utc)
    if window == "24h":
        return now - timedelta(hours=24)
    if window == "30d":
        return now - timedelta(days=30)
    return now - timedelta(days=7)  # default: 7d


def _list_successful_runs(repo: str, workflow_filename: str, token: str, max_runs: int) -> List[Dict]:
    """Return up to max_runs successful runs for a workflow, newest first."""
    runs: List[Dict] = []
    page = 1
    while len(runs) < max_runs:
        data = _api_get(
            f"/repos/{repo}/actions/workflows/{workflow_filename}/runs"
            f"?status=success&per_page=100&page={page}",
            token,
        )
        batch = data.get("workflow_runs") or []
        if not batch:
            break
        runs.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return runs[:max_runs]


def _list_artifacts_for_run(repo: str, run_id: int, token: str) -> List[Dict]:
    data = _api_get(f"/repos/{repo}/actions/runs/{run_id}/artifacts", token)
    return data.get("artifacts") or []


def download_audit_artifacts(
    repo: str,
    workflow_filenames: List[str],
    window: str,
    max_runs: int,
    out_dir: Path,
    token: str,
) -> int:
    """
    Download audit artifacts from recent successful runs.
    Returns the number of JSONL files successfully extracted.
    """
    cutoff = _parse_window(window)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0

    for workflow_filename in workflow_filenames:
        print(f"[rollup] Fetching runs for {workflow_filename} (window={window}, max={max_runs})...")
        try:
            runs = _list_successful_runs(repo, workflow_filename, token, max_runs)
        except urllib.error.HTTPError as e:
            print(f"[rollup] WARNING: could not list runs for {workflow_filename}: {e}", file=sys.stderr)
            continue

        # Filter to time window
        in_window = [
            r for r in runs
            if datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= cutoff
        ]
        print(f"[rollup]   {len(in_window)} run(s) within window (of {len(runs)} fetched)")

        for run in in_window:
            run_id = run["id"]
            try:
                artifacts = _list_artifacts_for_run(repo, run_id, token)
            except urllib.error.HTTPError as e:
                print(f"[rollup]   WARNING: could not list artifacts for run {run_id}: {e}", file=sys.stderr)
                continue

            # Find the audit artifact for this run
            audit_artifact: Optional[Dict] = next(
                (a for a in artifacts if a.get("name", "").startswith("audit-")),
                None,
            )
            if audit_artifact is None:
                print(f"[rollup]   run {run_id}: no audit artifact found, skipping")
                continue

            artifact_id = audit_artifact["id"]
            dest_jsonl = out_dir / f"{run_id}.jsonl"
            if dest_jsonl.exists():
                print(f"[rollup]   run {run_id}: already downloaded, skipping")
                downloaded += 1
                continue

            try:
                download_url = f"{_GH_API}/repos/{repo}/actions/artifacts/{artifact_id}/zip"
                zip_bytes = _download_bytes(download_url, token)
            except Exception as e:
                print(f"[rollup]   WARNING: download failed for artifact {artifact_id}: {e}", file=sys.stderr)
                continue

            # Extract the JSONL from the zip
            try:
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    # The file inside the zip mirrors the upload path: workflows/audit_log.jsonl
                    jsonl_name = next(
                        (n for n in zf.namelist() if n.endswith(".jsonl")),
                        None,
                    )
                    if jsonl_name is None:
                        print(f"[rollup]   WARNING: no .jsonl in artifact {artifact_id}", file=sys.stderr)
                        continue
                    dest_jsonl.write_bytes(zf.read(jsonl_name))
                downloaded += 1
                print(f"[rollup]   run {run_id}: extracted → {dest_jsonl.name}")
            except Exception as e:
                print(f"[rollup]   WARNING: zip extraction failed for artifact {artifact_id}: {e}", file=sys.stderr)

    return downloaded


def main() -> int:
    parser = argparse.ArgumentParser(description="Download audit artifacts from GitHub Actions runs")
    parser.add_argument("--repo", required=True, help="owner/repo")
    parser.add_argument(
        "--workflows", nargs="+", default=["helpdesk_propose.yml", "helpdesk_execute.yml"],
        help="Workflow filenames to pull runs from",
    )
    parser.add_argument(
        "--window", default="7d", choices=["24h", "7d", "30d"],
        help="Time window for filtering runs (default: 7d)",
    )
    parser.add_argument("--max_runs", type=int, default=50, help="Max runs per workflow (default: 50)")
    parser.add_argument("--out_dir", required=True, help="Directory to write extracted JSONL files")
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("[rollup] ERROR: GITHUB_TOKEN environment variable not set.", file=sys.stderr)
        return 1

    n = download_audit_artifacts(
        repo=args.repo,
        workflow_filenames=args.workflows,
        window=args.window,
        max_runs=args.max_runs,
        out_dir=Path(args.out_dir),
        token=token,
    )

    if n == 0:
        print(f"[rollup] No audit artifacts found in the {args.window} window. Nothing to roll up.")
    else:
        print(f"[rollup] Downloaded {n} JSONL file(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
