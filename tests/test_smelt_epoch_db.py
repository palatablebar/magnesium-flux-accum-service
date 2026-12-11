"""Dedicated unit tests for smelt_epoch_db."""

from __future__ import annotations

import os
import tempfile
import unittest

from magnesium_flux_accum.smelt_epoch_db import (
    EpochNotFoundError,
    SmeltEpochDbService,
    VersionConflictError,
)


class TestSmeltEpochDb(unittest.TestCase):
    """Verify SQLite WAL storage, optimistic locking, idempotency, retractions, and rollback."""

    def setUp(self) -> None:
        self.db = SmeltEpochDbService(":memory:")

    def tearDown(self) -> None:
        self.db.close()

    def test_bootstrap_creates_active_epoch_one(self) -> None:
        rule = self.db.get_active_rule()
        self.assertEqual(rule.epoch_version, 1)
        self.assertEqual(rule.status, "ACTIVE")
        self.assertEqual(rule.activation_seq, 1)

    def test_publish_epoch_enforces_optimistic_locking(self) -> None:
        rule2 = self.db.publish_epoch(
            expected_version=1,
            flux_clip_norm=2.0,
            oxide_alert_ceiling=40.0,
            decay_factor=0.8,
            step_rate=0.06,
            reason="alloy_shift",
        )
        self.assertEqual(rule2.epoch_version, 2)
        self.assertEqual(self.db.get_rule(1).status, "SUPERSEDED")

        with self.assertRaises(VersionConflictError):
            self.db.publish_epoch(
                expected_version=1,
                flux_clip_norm=1.5,
                oxide_alert_ceiling=35.0,
                decay_factor=0.7,
                step_rate=0.05,
            )

    def test_rollback_epoch_reactivates_prior_epoch_and_bumps_activation_seq(self) -> None:
        r2 = self.db.publish_epoch(1, 1.9, 38.0, 0.75, 0.05, reason="v2_trial")
        rolled = self.db.rollback_epoch(target_epoch=1, expected_version=r2.epoch_version, reason="spike")
        self.assertEqual(rolled.epoch_version, 1)
        self.assertEqual(rolled.status, "ACTIVE")
        self.assertGreater(rolled.activation_seq, r2.activation_seq)
        self.assertEqual(self.db.get_rule(2).status, "ROLLED_BACK")

    def test_rollback_conflict_and_missing_target_errors(self) -> None:
        self.db.publish_epoch(1, 2.0, 42.0, 0.8, 0.07)
        with self.assertRaises(VersionConflictError):
            self.db.rollback_epoch(target_epoch=1, expected_version=1)
        with self.assertRaises(EpochNotFoundError):
            self.db.rollback_epoch(target_epoch=99, expected_version=2)

    def test_idempotent_commit_batch_replays_original_payload(self) -> None:
        receipt1, replayed1 = self.db.commit_batch(
            commit_key="batch-k1",
            epoch_version=1,
            watermark_ms=10000,
            active_count=12,
            digest="deadbeef00001111",
            response_payload={"active_count": 12, "digest": "deadbeef00001111"},
        )
        self.assertFalse(replayed1)

        receipt2, replayed2 = self.db.commit_batch(
            commit_key="batch-k1",
            epoch_version=1,
            watermark_ms=99999,
            active_count=99,
            digest="different",
            response_payload={"active_count": 99},
        )
        self.assertTrue(replayed2)
        self.assertEqual(receipt2.digest, receipt1.digest)
        self.assertEqual(receipt2.active_count, 12)

    def test_record_retraction_is_idempotent(self) -> None:
        self.db.commit_batch("batch-r1", 1, 10000, 6, "d1", {"ok": True})
        self.assertTrue(self.db.record_retraction("batch-r1", reason="late_slag"))
        self.assertFalse(self.db.record_retraction("batch-r1", reason="late_slag"))
        stored = self.db.get_commit("batch-r1")
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored.status, "RETRACTED")

    def test_wal_mode_enabled_on_file_backed_database_and_audit_trail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "smelt.db")
            file_db = SmeltEpochDbService(db_file)
            try:
                mode = file_db._conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
                file_db.save_hearth_snapshot(1, "H01", 10, (0.1, -0.2, 0.3), "snap01")
                trail = file_db.fetch_audit_trail(limit=10)
                self.assertEqual(len(trail.snapshots), 1)
                self.assertEqual(trail.snapshots[0].hearth_id, "H01")
            finally:
                file_db.close()


if __name__ == "__main__":
    unittest.main()
