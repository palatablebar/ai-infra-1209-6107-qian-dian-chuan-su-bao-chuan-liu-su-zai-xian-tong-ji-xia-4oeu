"""Structured CLI entrypoint for liveaboard diving charter ranking and seasonal policy ops."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from diving_charter_rank.core.charter_wal_db import CharterStorageError, OptimisticLockError
from diving_charter_rank.server import DEFAULT_POLICY_FILE, PROJECT_ROOT, create_app

DEFAULT_CANDIDATES_FILE = PROJECT_ROOT / "sample_data" / "charter_candidates.json"
DEFAULT_DIRTY_FILE = PROJECT_ROOT / "sample_data" / "dirty_voyage_requests.json"
DEFAULT_SEASON_UPDATE_FILE = PROJECT_ROOT / "sample_data" / "season_policies.json"


def _load_json_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


def _print_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def run_demo(
    db_path: str | Path | None = None,
    receipt_dir: str | Path | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run clean weekend liveaboard ranking demo plus policy publish/rollback cycle."""
    if db_path is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="diving_charter_demo_"))
        db_path = tmp_dir / "demo_wal.sqlite3"
        receipt_dir = tmp_dir / "receipts"
    app = create_app(db_path=db_path, receipt_dir=receipt_dir, seed_policy_path=DEFAULT_POLICY_FILE)
    sample = _load_json_file(DEFAULT_CANDIDATES_FILE)

    initial_receipt = app.rank_charters(
        raw_request=sample["request"],
        raw_candidates=sample["candidates"],
        top_k=top_k,
    )
    cached_receipt = app.rank_charters(
        raw_request=sample["request"],
        raw_candidates=sample["candidates"],
        top_k=top_k,
    )
    v2_policy = _load_json_file(DEFAULT_SEASON_UPDATE_FILE)
    publish_report = app.publish_season(policy_data=v2_policy, expected_version=1)
    after_publish_receipt = app.rank_charters(
        raw_request=sample["request"],
        raw_candidates=sample["candidates"],
        top_k=top_k,
    )
    return {
        "mode": "demo",
        "initial_policy_hash": initial_receipt["policy_hash"],
        "cached_second_call_hit": cached_receipt["cache_hit"],
        "published_version": publish_report["snapshot"]["version_id"],
        "published_policy_hash": publish_report["snapshot"]["policy_hash"],
        "invalidated_modules": publish_report["invalidated_modules"],
        "after_publish_cache_hit": after_publish_receipt["cache_hit"],
        "initial_receipt": initial_receipt,
        "after_publish_receipt": after_publish_receipt,
    }


def run_degraded(top_k: int = 4) -> dict[str, Any]:
    """Demonstrate graceful degradation on dirty inputs and read-only storage path fallback."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="diving_charter_degraded_"))
    blocker_file = tmp_dir / "readonly_blocker"
    blocker_file.write_text("blocker", encoding="utf-8")
    # Passing a path nested beneath a regular file reliably forces storage fallback even under root.
    blocked_db_path = blocker_file / "nested" / "charter_wal.sqlite3"
    blocked_receipt_dir = blocker_file / "receipts"

    app = create_app(
        db_path=blocked_db_path,
        receipt_dir=blocked_receipt_dir,
        seed_policy_path=DEFAULT_POLICY_FILE,
    )
    dirty_sample = _load_json_file(DEFAULT_DIRTY_FILE)
    receipt = app.rank_charters(
        raw_request=dirty_sample["request"],
        raw_candidates=dirty_sample["candidates"],
        top_k=top_k,
    )
    return {
        "mode": "degraded",
        "degraded_storage": app.policy_service.degraded_storage,
        "storage_fallback_reason": app.policy_service.storage_fallback_reason,
        "receipt": receipt,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diving-charter-rank",
        description="Liveaboard diving charter fine ranking, MMR diversity, and tide urgency CLI.",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("CHARTER_DB_PATH", str(PROJECT_ROOT / "data" / "charter_rank.sqlite3")),
        help="SQLite WAL ledger path.",
    )
    parser.add_argument(
        "--receipt-dir",
        default=os.environ.get("CHARTER_RECEIPT_DIR", str(PROJECT_ROOT / "data" / "receipts")),
        help="Directory for atomic JSON ranking receipts.",
    )
    parser.add_argument(
        "--policy-path",
        default=os.environ.get("CHARTER_POLICY_PATH", str(DEFAULT_POLICY_FILE)),
        help="Seed seasonal policy JSON path.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo with policy publish & cache invalidation.")
    p_demo.add_argument("--top-k", type=int, default=6)

    p_deg = sub.add_parser("degraded", help="Run dirty-data and read-only storage fallback demo.")
    p_deg.add_argument("--top-k", type=int, default=4)

    p_rank = sub.add_parser("rank-charters", help="Rank charter candidates from a JSON bundle.")
    p_rank.add_argument("--candidates", default=str(DEFAULT_CANDIDATES_FILE))
    p_rank.add_argument("--top-k", type=int, default=6)
    p_rank.add_argument("--now-iso", default=None)

    p_pub = sub.add_parser("publish-season", help="Publish a new seasonal closure & diversity policy.")
    p_pub.add_argument("--policy-file", required=True)
    p_pub.add_argument("--expected-version", type=int, required=True)
    p_pub.add_argument("--notes", default=None)

    p_rb = sub.add_parser("rollback-season", help="Rollback seasonal policy to a prior version.")
    p_rb.add_argument("--target-version", type=int, required=True)
    p_rb.add_argument("--expected-version", type=int, required=True)
    p_rb.add_argument("--reason", default="CLI operator rollback")

    p_insp = sub.add_parser("inspect-receipts", help="Inspect persisted ranking receipts from WAL ledger.")
    p_insp.add_argument("--limit", type=int, default=10)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            result = run_demo(top_k=args.top_k)
            _print_json(result)
            return 0

        if args.command == "degraded":
            result = run_degraded(top_k=args.top_k)
            _print_json(result)
            return 0

        app = create_app(
            db_path=args.db_path,
            receipt_dir=args.receipt_dir,
            seed_policy_path=args.policy_path,
        )

        if args.command == "rank-charters":
            bundle = _load_json_file(args.candidates)
            request_obj = dict(bundle["request"])
            if args.now_iso:
                request_obj["now_iso"] = args.now_iso
            result = app.rank_charters(
                raw_request=request_obj,
                raw_candidates=bundle["candidates"],
                top_k=args.top_k,
            )
            _print_json(result)
            return 0

        if args.command == "publish-season":
            policy_data = _load_json_file(args.policy_file)
            result = app.publish_season(
                policy_data=policy_data,
                expected_version=args.expected_version,
                notes=args.notes,
            )
            _print_json(result)
            return 0

        if args.command == "rollback-season":
            result = app.rollback_season(
                target_version=args.target_version,
                expected_version=args.expected_version,
                reason=args.reason,
            )
            _print_json(result)
            return 0

        if args.command == "inspect-receipts":
            result = app.inspect_receipts(limit=args.limit)
            _print_json(result)
            return 0

    except (OptimisticLockError, CharterStorageError) as exc:
        _print_json(exc.to_dict())
        return 2
    except Exception as exc:
        _print_json({"error_code": "ERR_CLI_EXECUTION", "message": str(exc)})
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
