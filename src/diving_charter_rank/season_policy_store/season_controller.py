"""Optimistic-lock policy publication, rollback, and downstream invalidation broadcast."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from diving_charter_rank.core.charter_wal_db import (
    CharterStorageError,
    CharterWalDatabase,
    OptimisticLockError,
)
from diving_charter_rank.season_policy_store.contracts import (
    PolicyBroadcastReport,
    SeasonPolicyPayload,
    SeasonPolicySnapshot,
)

InvalidationCallback = Callable[[SeasonPolicySnapshot], int]


def row_to_snapshot(row: dict[str, Any]) -> SeasonPolicySnapshot:
    """Hydrate a SeasonPolicySnapshot from a SQLite WAL revision row."""
    raw_payload = json.loads(row["policy_json"])
    return SeasonPolicySnapshot(
        version_id=int(row["version_id"]),
        parent_version=int(row["parent_version"]),
        policy_hash=str(row["policy_hash"]),
        content_digest=str(row["content_digest"]),
        status=str(row["status"]),
        action=str(row["action"]),
        notes=str(row["notes"]),
        created_at=str(row["created_at"]),
        payload=SeasonPolicyPayload.from_dict(raw_payload),
    )


class SeasonPolicyController:
    """Controls seasonal policy lifecycle in SQLite WAL and notifies downstream caches."""

    def __init__(
        self,
        db: CharterWalDatabase,
        seed_policy_path: str | Path | None = None,
        seed_payload: dict[str, Any] | None = None,
    ) -> None:
        self._db = db
        self._listeners: dict[str, InvalidationCallback] = {}
        self._broadcast_history: list[dict[str, Any]] = []
        self._ensure_seeded(seed_policy_path=seed_policy_path, seed_payload=seed_payload)

    def _ensure_seeded(
        self,
        seed_policy_path: str | Path | None,
        seed_payload: dict[str, Any] | None,
    ) -> None:
        existing = self._db.get_active_policy_row()
        if existing is not None:
            return
        raw: dict[str, Any] = {}
        if seed_payload is not None:
            raw = dict(seed_payload)
        elif seed_policy_path is not None:
            path = Path(seed_policy_path)
            if path.is_file():
                raw = json.loads(path.read_text(encoding="utf-8"))
        payload = SeasonPolicyPayload.from_dict(raw)
        try:
            self._db.commit_policy_revision(
                expected_version=0,
                policy_name=payload.policy_name,
                policy_payload=payload.to_dict(),
                action="bootstrap",
                notes=payload.version_notes,
            )
        except OptimisticLockError:
            # Another concurrent initializer already seeded version 1.
            return

    def register_listener(self, module_name: str, callback: InvalidationCallback) -> None:
        """Register a downstream cache invalidation hook keyed by module name."""
        self._listeners[module_name] = callback

    def unregister_listener(self, module_name: str) -> None:
        self._listeners.pop(module_name, None)

    def registered_modules(self) -> tuple[str, ...]:
        return tuple(sorted(self._listeners.keys()))

    def get_active_snapshot(self) -> SeasonPolicySnapshot:
        row = self._db.get_active_policy_row()
        if row is None:
            raise CharterStorageError("ERR_POLICY_MISSING", "No active seasonal policy in ledger.")
        return row_to_snapshot(row)

    def get_snapshot_by_version(self, version_id: int) -> SeasonPolicySnapshot:
        row = self._db.get_policy_row(version_id)
        if row is None:
            raise CharterStorageError(
                "ERR_POLICY_VERSION_NOT_FOUND",
                f"Policy version {version_id} does not exist.",
                detail={"version_id": version_id},
            )
        return row_to_snapshot(row)

    def list_revisions(self, limit: int = 20) -> list[SeasonPolicySnapshot]:
        return [row_to_snapshot(row) for row in self._db.list_policy_rows(limit=limit)]

    def _broadcast_invalidation(self, snapshot: SeasonPolicySnapshot) -> PolicyBroadcastReport:
        evicted: dict[str, int] = {}
        for module_name in sorted(self._listeners.keys()):
            callback = self._listeners[module_name]
            removed = int(callback(snapshot))
            evicted[module_name] = removed
        report = PolicyBroadcastReport(
            snapshot=snapshot,
            invalidated_modules=tuple(sorted(self._listeners.keys())),
            evicted_entries_by_module=evicted,
        )
        self._broadcast_history.append(
            {
                "version_id": snapshot.version_id,
                "policy_hash": snapshot.policy_hash,
                "action": snapshot.action,
                "invalidated_modules": list(report.invalidated_modules),
                "evicted_entries_by_module": dict(evicted),
            }
        )
        return report

    def publish_policy(
        self,
        policy_data: SeasonPolicyPayload | dict[str, Any],
        expected_version: int,
        notes: str | None = None,
    ) -> PolicyBroadcastReport:
        """Publish a new policy revision with strict optimistic locking and cache broadcast."""
        payload = (
            policy_data
            if isinstance(policy_data, SeasonPolicyPayload)
            else SeasonPolicyPayload.from_dict(policy_data)
        )
        commit_notes = notes if notes is not None else payload.version_notes
        row = self._db.commit_policy_revision(
            expected_version=expected_version,
            policy_name=payload.policy_name,
            policy_payload=payload.to_dict(),
            action="publish",
            notes=commit_notes,
        )
        snapshot = row_to_snapshot(row)
        return self._broadcast_invalidation(snapshot)

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        reason: str = "Operator rollback to prior verified seasonal policy",
    ) -> PolicyBroadcastReport:
        """Rollback active policy to a prior version while preserving monotonic WAL history."""
        target = self.get_snapshot_by_version(target_version)
        row = self._db.commit_policy_revision(
            expected_version=expected_version,
            policy_name=target.payload.policy_name,
            policy_payload=target.payload.to_dict(),
            action=f"rollback_to_v{target_version}",
            notes=reason,
        )
        snapshot = row_to_snapshot(row)
        return self._broadcast_invalidation(snapshot)

    def broadcast_history(self) -> list[dict[str, Any]]:
        return list(self._broadcast_history)
