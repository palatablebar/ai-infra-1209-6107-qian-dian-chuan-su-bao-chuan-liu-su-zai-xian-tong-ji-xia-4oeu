"""Public service facade for SQLite WAL seasonal policy version management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diving_charter_rank.core.charter_wal_db import CharterWalDatabase
from diving_charter_rank.season_policy_store.contracts import (
    PolicyBroadcastReport,
    SeasonPolicyPayload,
    SeasonPolicySnapshot,
)
from diving_charter_rank.season_policy_store.season_controller import (
    InvalidationCallback,
    SeasonPolicyController,
)


class SeasonPolicyStoreService:
    """Facade exposing seasonal policy publish, rollback, inspection, and cache invalidation."""

    def __init__(
        self,
        db: CharterWalDatabase,
        seed_policy_path: str | Path | None = None,
        seed_payload: dict[str, Any] | None = None,
    ) -> None:
        self._db = db
        self._controller = SeasonPolicyController(
            db=db,
            seed_policy_path=seed_policy_path,
            seed_payload=seed_payload,
        )

    @property
    def degraded_storage(self) -> bool:
        return self._db.degraded_mode

    @property
    def storage_fallback_reason(self) -> str | None:
        return self._db.fallback_reason

    def register_invalidation_listener(
        self, module_name: str, callback: InvalidationCallback
    ) -> None:
        self._controller.register_listener(module_name, callback)

    def registered_listeners(self) -> tuple[str, ...]:
        return self._controller.registered_modules()

    def active_policy(self) -> SeasonPolicySnapshot:
        return self._controller.get_active_snapshot()

    def get_policy_version(self, version_id: int) -> SeasonPolicySnapshot:
        return self._controller.get_snapshot_by_version(version_id)

    def list_history(self, limit: int = 20) -> list[SeasonPolicySnapshot]:
        return self._controller.list_revisions(limit=limit)

    def publish(
        self,
        policy_data: SeasonPolicyPayload | dict[str, Any],
        expected_version: int,
        notes: str | None = None,
    ) -> PolicyBroadcastReport:
        return self._controller.publish_policy(
            policy_data=policy_data,
            expected_version=expected_version,
            notes=notes,
        )

    def rollback(
        self,
        target_version: int,
        expected_version: int,
        reason: str = "Rollback seasonal closure and diversity policy",
    ) -> PolicyBroadcastReport:
        return self._controller.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            reason=reason,
        )

    def broadcast_history(self) -> list[dict[str, Any]]:
        return self._controller.broadcast_history()
