"""SQLite WAL persistence with optimistic lock, read-only fallback, and atomic JSON I/O."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CharterStorageError(RuntimeError):
    """Base persistence error with structured machine-readable error code."""

    def __init__(self, code: str, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "message": self.message,
            "detail": dict(self.detail),
        }


class OptimisticLockError(CharterStorageError):
    """Raised when a policy mutation targets a stale baseline version."""

    def __init__(self, expected_version: int, active_version: int) -> None:
        super().__init__(
            code="ERR_POLICY_STALE_VERSION",
            message=(
                f"Season policy version conflict: expected version {expected_version}, "
                f"but active version is {active_version}."
            ),
            detail={
                "expected_version": expected_version,
                "active_version": active_version,
            },
        )


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json_dumps(payload: Any) -> str:
    """Serialize payload into canonical deterministic JSON without extraneous whitespace."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_digest(payload: Any, length: int = 16) -> str:
    """Return truncated SHA-256 hex digest over canonical JSON representation."""
    encoded = canonical_json_dumps(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def atomic_write_json(target_path: str | Path, payload: Any) -> tuple[Path, bool, str | None]:
    """Atomically write JSON via sibling temp file + os.replace, with tempdir fallback."""
    requested = Path(target_path)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        requested.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{requested.name}.",
            suffix=".tmp",
            dir=str(requested.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, requested)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return requested, False, None
    except OSError as exc:
        fallback_dir = Path(tempfile.mkdtemp(prefix="diving_charter_receipt_"))
        fallback_path = fallback_dir / requested.name
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{requested.name}.",
            suffix=".tmp",
            dir=str(fallback_dir),
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, fallback_path)
        return fallback_path, True, f"Read-only or invalid path fallback: {exc}"


class CharterWalDatabase:
    """Thread-safe SQLite WAL ledger supporting optimistic lock and read-only fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_path = Path(db_path)
        self.active_path = self.requested_path
        self.degraded_mode = False
        self.fallback_reason: str | None = None
        self._lock = threading.RLock()
        self._initialize_storage()

    def _connect_to(self, path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS season_policy_revisions (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_version INTEGER NOT NULL,
                    policy_name TEXT NOT NULL,
                    policy_hash TEXT NOT NULL UNIQUE,
                    content_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS charter_ranking_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    diver_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    selected_count INTEGER NOT NULL,
                    blocked_count INTEGER NOT NULL,
                    degraded_mode INTEGER NOT NULL,
                    receipt_path TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise

    def _initialize_storage(self) -> None:
        try:
            if self.requested_path.exists() and self.requested_path.is_dir():
                raise OSError(f"Database path points to a directory: {self.requested_path}")
            self.requested_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect_to(self.requested_path)
            try:
                self._ensure_schema(conn)
            finally:
                conn.close()
            self.active_path = self.requested_path
            self.degraded_mode = False
            self.fallback_reason = None
        except (OSError, sqlite3.Error) as exc:
            fallback_dir = Path(tempfile.mkdtemp(prefix="diving_charter_wal_"))
            fallback_db = fallback_dir / (self.requested_path.name or "charter_rank.sqlite3")
            conn = self._connect_to(fallback_db)
            try:
                self._ensure_schema(conn)
            finally:
                conn.close()
            self.active_path = fallback_db
            self.degraded_mode = True
            self.fallback_reason = f"SQLite WAL fallback to tempdir due to storage error: {exc}"

    def connect(self) -> sqlite3.Connection:
        """Open a WAL-configured connection to the active SQLite file."""
        return self._connect_to(self.active_path)

    def get_active_policy_row(self) -> dict[str, Any] | None:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM season_policy_revisions
                    WHERE status = 'active'
                    ORDER BY version_id DESC
                    LIMIT 1;
                    """
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                conn.close()

    def get_policy_row(self, version_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute(
                    "SELECT * FROM season_policy_revisions WHERE version_id = ?;",
                    (version_id,),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                conn.close()

    def list_policy_rows(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM season_policy_revisions
                    ORDER BY version_id DESC
                    LIMIT ?;
                    """,
                    (max(1, limit),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def commit_policy_revision(
        self,
        expected_version: int,
        policy_name: str,
        policy_payload: dict[str, Any],
        action: str,
        notes: str,
    ) -> dict[str, Any]:
        """Atomically commit a new policy revision under BEGIN IMMEDIATE optimistic lock."""
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                current = conn.execute(
                    """
                    SELECT version_id FROM season_policy_revisions
                    WHERE status = 'active'
                    ORDER BY version_id DESC
                    LIMIT 1;
                    """
                ).fetchone()
                active_version = int(current["version_id"]) if current is not None else 0
                if active_version != expected_version:
                    conn.execute("ROLLBACK;")
                    raise OptimisticLockError(expected_version=expected_version, active_version=active_version)

                max_row = conn.execute(
                    "SELECT COALESCE(MAX(version_id), 0) AS max_ver FROM season_policy_revisions;"
                ).fetchone()
                next_version = int(max_row["max_ver"]) + 1
                policy_json = canonical_json_dumps(policy_payload)
                content_digest = compute_digest(policy_payload, length=16)
                policy_hash = compute_digest(
                    {"version": next_version, "content_digest": content_digest, "action": action},
                    length=16,
                )
                created_at = utc_now_iso()

                if active_version > 0:
                    conn.execute(
                        "UPDATE season_policy_revisions SET status = 'superseded' WHERE status = 'active';"
                    )

                conn.execute(
                    """
                    INSERT INTO season_policy_revisions (
                        version_id, parent_version, policy_name, policy_hash,
                        content_digest, status, action, policy_json, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?);
                    """,
                    (
                        next_version,
                        active_version,
                        policy_name,
                        policy_hash,
                        content_digest,
                        action,
                        policy_json,
                        notes,
                        created_at,
                    ),
                )
                conn.execute("COMMIT;")
                inserted = conn.execute(
                    "SELECT * FROM season_policy_revisions WHERE version_id = ?;",
                    (next_version,),
                ).fetchone()
                return dict(inserted)
            except OptimisticLockError:
                raise
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CharterStorageError("ERR_POLICY_COMMIT_FAILED", str(exc)) from exc
            finally:
                conn.close()

    def save_receipt_record(self, record: dict[str, Any]) -> None:
        """Persist ranking receipt metadata and payload into SQLite WAL ledger."""
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO charter_ranking_receipts (
                        receipt_id, request_id, diver_id, policy_version, policy_hash,
                        top_k, selected_count, blocked_count, degraded_mode,
                        receipt_path, payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        record["receipt_id"],
                        record["request_id"],
                        record["diver_id"],
                        int(record["policy_version"]),
                        record["policy_hash"],
                        int(record["top_k"]),
                        int(record["selected_count"]),
                        int(record["blocked_count"]),
                        1 if record.get("degraded_mode") else 0,
                        record["receipt_path"],
                        canonical_json_dumps(record["payload"]),
                        record["created_at"],
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def list_receipt_records(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT receipt_id, request_id, diver_id, policy_version, policy_hash,
                           top_k, selected_count, blocked_count, degraded_mode,
                           receipt_path, payload_json, created_at
                    FROM charter_ranking_receipts
                    ORDER BY created_at DESC, receipt_id DESC
                    LIMIT ?;
                    """,
                    (max(1, limit),),
                ).fetchall()
                result: list[dict[str, Any]] = []
                for row in rows:
                    item = dict(row)
                    item["degraded_mode"] = bool(item["degraded_mode"])
                    item["payload"] = json.loads(item.pop("payload_json"))
                    result.append(item)
                return result
            finally:
                conn.close()
