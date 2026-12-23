#!/usr/bin/env python3
"""Remove stale upload files and optional orphan screening artifact folders."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPLOADS = ROOT / "outputs" / "uploads"
DEFAULT_ARTIFACTS = ROOT / "outputs" / "screenings"
DEFAULT_DB = ROOT / "data" / "db" / "screenings.db"


def _known_screening_ids(db_path: Path) -> set[str]:
    if not db_path.is_file():
        return set()
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT screening_id FROM screenings").fetchall()
    return {r[0] for r in rows}


def cleanup_uploads(
    uploads_dir: Path,
    *,
    older_than_days: int,
    dry_run: bool,
) -> tuple[int, int]:
    """Delete files in uploads_dir older than N days. Returns (candidates, deleted)."""
    if not uploads_dir.is_dir():
        return 0, 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
    candidates = 0
    deleted = 0
    for path in uploads_dir.iterdir():
        if not path.is_file():
            continue
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if mtime >= cutoff:
            continue
        candidates += 1
        if dry_run:
            print(f"[dry-run] would delete upload: {path}")
        else:
            try:
                path.unlink()
                deleted += 1
                print(f"deleted upload: {path}")
            except OSError as e:
                print(f"failed to delete {path}: {e}", file=sys.stderr)
    return candidates, deleted


def prune_orphan_artifacts(
    artifacts_dir: Path,
    db_path: Path,
    *,
    dry_run: bool,
) -> tuple[int, int]:
    """Remove artifact folders with no matching screenings row."""
    if not artifacts_dir.is_dir():
        return 0, 0
    known = _known_screening_ids(db_path)
    candidates = 0
    removed = 0
    for path in artifacts_dir.iterdir():
        if not path.is_dir():
            continue
        if path.name in known:
            continue
        candidates += 1
        if dry_run:
            print(f"[dry-run] would remove orphan artifact dir: {path}")
        else:
            import shutil

            try:
                shutil.rmtree(path)
                removed += 1
                print(f"removed orphan artifact dir: {path}")
            except OSError as e:
                print(f"failed to remove {path}: {e}", file=sys.stderr)
    return candidates, removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean old uploads and optional orphan screening outputs.")
    parser.add_argument("--days", type=int, default=7, help="Delete uploads older than N days (default: 7).")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without deleting.")
    parser.add_argument(
        "--prune-orphans",
        action="store_true",
        help="Remove outputs/screenings/<id> folders with no DB row.",
    )
    parser.add_argument("--uploads-dir", type=Path, default=DEFAULT_UPLOADS)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    up_cand, up_del = cleanup_uploads(args.uploads_dir, older_than_days=args.days, dry_run=args.dry_run)
    print(f"Uploads: {up_cand} candidate(s), {up_del} deleted.")

    if args.prune_orphans:
        or_cand, or_del = prune_orphan_artifacts(
            args.artifacts_dir, args.db, dry_run=args.dry_run
        )
        print(f"Orphan artifacts: {or_cand} candidate(s), {or_del} removed.")


if __name__ == "__main__":
    main()