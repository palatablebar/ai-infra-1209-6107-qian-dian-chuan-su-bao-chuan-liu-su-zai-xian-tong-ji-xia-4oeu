"""Unit tests for season_policy_store SQLite WAL optimistic locking, rollback, and broadcast."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from diving_charter_rank.core.charter_wal_db import (
    CharterStorageError,
    CharterWalDatabase,
    OptimisticLockError,
)
from diving_charter_rank.season_policy_store import SeasonPolicyStoreService


class TestSeasonPolicyStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_season_policy_")
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "policy_wal.sqlite3"
        self.db = CharterWalDatabase(self.db_path)
        self.store = SeasonPolicyStoreService(
            self.db,
            seed_payload={
                "policy_name": "seed-v1",
                "temperature": 1.35,
                "ood_energy_threshold": 6.5,
                "reef_quota_weights": {
                    "coral_wall": 0.35,
                    "wreck": 0.25,
                    "drift": 0.25,
                    "macro": 0.15,
                },
            },
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_wal_journal_mode_enabled_and_seeded_v1(self) -> None:
        active = self.store.active_policy()
        self.assertEqual(active.version_id, 1)
        self.assertEqual(active.status, "active")
        conn = self.db.connect()
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
        finally:
            conn.close()

    def test_optimistic_lock_rejects_stale_policy_commit(self) -> None:
        report_v2 = self.store.publish(
            policy_data={"policy_name": "v2", "temperature": 1.75},
            expected_version=1,
            notes="Bump temperature to 1.75",
        )
        self.assertEqual(report_v2.snapshot.version_id, 2)

        with self.assertRaises(OptimisticLockError) as ctx:
            self.store.publish(
                policy_data={"policy_name": "stale-overwrite", "temperature": 2.1},
                expected_version=1,
            )
        self.assertEqual(ctx.exception.code, "ERR_POLICY_STALE_VERSION")
        self.assertEqual(self.store.active_policy().version_id, 2)

    def test_rollback_restores_content_digest_and_rotates_policy_hash(self) -> None:
        v1 = self.store.active_policy()
        v2_rep = self.store.publish(
            policy_data={"policy_name": "v2-monsoon", "temperature": 1.9},
            expected_version=1,
        )
        v2 = v2_rep.snapshot
        self.assertNotEqual(v1.policy_hash, v2.policy_hash)
        self.assertNotEqual(v1.content_digest, v2.content_digest)

        v3_rep = self.store.rollback(target_version=1, expected_version=2, reason="Revert monsoon test")
        v3 = v3_rep.snapshot
        self.assertEqual(v3.version_id, 3)
        self.assertEqual(v3.content_digest, v1.content_digest)
        self.assertNotEqual(v3.policy_hash, v2.policy_hash)
        self.assertEqual(v3.payload.temperature, v1.payload.temperature)

    def test_publish_and_rollback_broadcast_to_three_listeners(self) -> None:
        seen_hashes: dict[str, list[str]] = {
            "dive_fine_scorer": [],
            "reef_diversity_mmr": [],
            "tide_urgency_guard": [],
        }
        for mod in seen_hashes:
            self.store.register_invalidation_listener(
                mod,
                lambda snap, m=mod: (seen_hashes[m].append(snap.policy_hash) or 1),
            )

        pub = self.store.publish({"policy_name": "v2", "temperature": 1.5}, expected_version=1)
        rb = self.store.rollback(target_version=1, expected_version=2)

        self.assertEqual(len(pub.invalidated_modules), 3)
        self.assertEqual(len(rb.invalidated_modules), 3)
        for mod, hashes in seen_hashes.items():
            self.assertEqual(hashes, [pub.snapshot.policy_hash, rb.snapshot.policy_hash])
        self.assertEqual(len(self.store.broadcast_history()), 2)

    def test_missing_rollback_target_raises_storage_error(self) -> None:
        with self.assertRaises(CharterStorageError) as ctx:
            self.store.rollback(target_version=99, expected_version=1)
        self.assertEqual(ctx.exception.code, "ERR_POLICY_VERSION_NOT_FOUND")

    def test_readonly_blocker_path_triggers_automatic_tempdir_fallback(self) -> None:
        blocker = self.tmp_dir / "file_blocker"
        blocker.write_text("cannot-be-directory", encoding="utf-8")
        impossible_db = blocker / "sub" / "charter_wal.sqlite3"

        degraded_db = CharterWalDatabase(impossible_db)
        degraded_store = SeasonPolicyStoreService(degraded_db, seed_payload={"policy_name": "fallback-v1"})
        self.assertTrue(degraded_store.degraded_storage)
        self.assertIsNotNone(degraded_store.storage_fallback_reason)
        self.assertEqual(degraded_store.active_policy().version_id, 1)
        pub = degraded_store.publish({"policy_name": "fallback-v2", "temperature": 1.6}, expected_version=1)
        self.assertEqual(pub.snapshot.version_id, 2)


if __name__ == "__main__":
    unittest.main()
