"""Public SQLite WAL persistence facade with optimistic locking and idempotency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .dto import (
    AuditTrailView,
    CommittedShardArchive,
    EpochNotFoundError,
    HearthSnapshotRecord,
    SmeltEpochRule,
    TapCommitReceipt,
    VersionConflictError,
)


class SmeltEpochDbService:
    """Manages versioned refining epochs, idempotent commits, and hearth checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for pragma in (
            "PRAGMA journal_mode=WAL",
            "PRAGMA synchronous=NORMAL",
            "PRAGMA foreign_keys=ON",
            "PRAGMA busy_timeout=3000",
        ):
            self._conn.execute(pragma)
        self._init_schema()
        self._ensure_bootstrap_epoch()

    def _init_schema(self) -> None:
        with self._immediate_tx() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS smelt_epochs ("
                "epoch_version INTEGER PRIMARY KEY, flux_clip_norm REAL NOT NULL, "
                "oxide_alert_ceiling REAL NOT NULL, decay_factor REAL NOT NULL, "
                "step_rate REAL NOT NULL, weight_temp REAL NOT NULL, status TEXT NOT NULL, "
                "reason TEXT NOT NULL, activation_seq INTEGER NOT NULL, "
                "shadow_epoch_version INTEGER, created_at_ms INTEGER NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS tap_commits ("
                "commit_key TEXT PRIMARY KEY, epoch_version INTEGER NOT NULL, "
                "watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, "
                "digest TEXT NOT NULL, payload_json TEXT NOT NULL, status TEXT NOT NULL, "
                "created_at_ms INTEGER NOT NULL, "
                "FOREIGN KEY(epoch_version) REFERENCES smelt_epochs(epoch_version))"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS commit_shards ("
                "commit_key TEXT PRIMARY KEY, epoch_version INTEGER NOT NULL, "
                "activation_seq INTEGER NOT NULL, decay_hint REAL NOT NULL, "
                "shards_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
                "FOREIGN KEY(commit_key) REFERENCES tap_commits(commit_key))"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS hearth_snapshots ("
                "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, "
                "hearth_id TEXT NOT NULL, sample_count INTEGER NOT NULL, grad_json TEXT NOT NULL, "
                "digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
                "FOREIGN KEY(epoch_version) REFERENCES smelt_epochs(epoch_version))"
            )

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def _row_to_rule(self, row: sqlite3.Row) -> SmeltEpochRule:
        shadow = row["shadow_epoch_version"]
        return SmeltEpochRule(
            epoch_version=int(row["epoch_version"]),
            flux_clip_norm=float(row["flux_clip_norm"]),
            oxide_alert_ceiling=float(row["oxide_alert_ceiling"]),
            decay_factor=float(row["decay_factor"]),
            step_rate=float(row["step_rate"]),
            weight_temp=float(row["weight_temp"]),
            status=str(row["status"]),
            reason=str(row["reason"]),
            activation_seq=int(row["activation_seq"]),
            shadow_epoch_version=int(shadow) if shadow is not None else None,
        )

    def _row_to_commit(self, row: sqlite3.Row) -> TapCommitReceipt:
        return TapCommitReceipt(
            commit_key=str(row["commit_key"]),
            epoch_version=int(row["epoch_version"]),
            watermark_ms=int(row["watermark_ms"]),
            active_count=int(row["active_count"]),
            digest=str(row["digest"]),
            response_payload=json.loads(str(row["payload_json"])),
            status=str(row["status"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def _row_to_archive(self, row: sqlite3.Row) -> CommittedShardArchive:
        return CommittedShardArchive(
            commit_key=str(row["commit_key"]),
            epoch_version=int(row["epoch_version"]),
            activation_seq=int(row["activation_seq"]),
            watermark_ms=int(row["watermark_ms"]),
            decay_hint=float(row["decay_hint"]),
            shards_payload=json.loads(str(row["shards_json"])),
            response_payload=json.loads(str(row["payload_json"])),
            created_at_ms=int(row["created_at_ms"]),
        )

    def _ensure_bootstrap_epoch(self) -> None:
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT COUNT(*) AS cnt FROM smelt_epochs").fetchone()
            if int(row["cnt"]) == 0:
                cur.execute(
                    "INSERT INTO smelt_epochs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (1, 2.5, 45.0, 0.85, 0.08, 10.0, "ACTIVE", "initial_bootstrap", 1, None, self._now_ms()),
                )

    def get_active_rule(self) -> SmeltEpochRule:
        """Return the currently active refining epoch rule."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM smelt_epochs WHERE status = 'ACTIVE' ORDER BY activation_seq DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise EpochNotFoundError("No ACTIVE refining epoch found")
            return self._row_to_rule(row)

    def get_rule(self, epoch_version: int) -> SmeltEpochRule:
        """Fetch a specific refining epoch rule by version number."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM smelt_epochs WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            if row is None:
                raise EpochNotFoundError(f"Epoch version {epoch_version} not found")
            return self._row_to_rule(row)

    def publish_epoch(
        self,
        expected_version: int,
        flux_clip_norm: float,
        oxide_alert_ceiling: float,
        decay_factor: float,
        step_rate: float,
        weight_temp: float = 10.0,
        reason: str = "recipe_update",
    ) -> SmeltEpochRule:
        """Atomically create and activate the next refining epoch under optimistic locking."""
        if flux_clip_norm <= 0.0 or step_rate <= 0.0 or weight_temp <= 0.0:
            raise ValueError("flux_clip_norm, step_rate, and weight_temp must be positive")
        if not (0.0 <= decay_factor <= 1.0):
            raise ValueError("decay_factor must lie in [0.0, 1.0]")

        with self._immediate_tx() as cur:
            active_row = cur.execute(
                "SELECT * FROM smelt_epochs WHERE status = 'ACTIVE' ORDER BY activation_seq DESC LIMIT 1"
            ).fetchone()
            if active_row is None:
                raise EpochNotFoundError("No ACTIVE epoch present")
            current_version = int(active_row["epoch_version"])
            if current_version != expected_version:
                raise VersionConflictError(
                    f"Expected active epoch {expected_version}, found {current_version}"
                )
            max_row = cur.execute(
                "SELECT MAX(epoch_version) AS max_ver, MAX(activation_seq) AS max_seq FROM smelt_epochs"
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            next_seq = int(max_row["max_seq"]) + 1
            cur.execute(
                "UPDATE smelt_epochs SET status = 'SUPERSEDED' WHERE epoch_version = ?",
                (current_version,),
            )
            cur.execute(
                "INSERT INTO smelt_epochs VALUES (?,?,?,?,?,?,'ACTIVE',?,?,NULL,?)",
                (
                    next_version, flux_clip_norm, oxide_alert_ceiling,
                    decay_factor, step_rate, weight_temp, reason, next_seq, self._now_ms(),
                ),
            )
            created = cur.execute(
                "SELECT * FROM smelt_epochs WHERE epoch_version = ?", (next_version,)
            ).fetchone()
            return self._row_to_rule(created)

    def rollback_epoch(
        self, target_epoch: int, expected_version: int, reason: str = "operator_rollback"
    ) -> SmeltEpochRule:
        """Atomically reactivate a prior refining epoch and mark the active epoch rolled back."""
        with self._immediate_tx() as cur:
            active_row = cur.execute(
                "SELECT * FROM smelt_epochs WHERE status = 'ACTIVE' ORDER BY activation_seq DESC LIMIT 1"
            ).fetchone()
            if active_row is None:
                raise EpochNotFoundError("No ACTIVE epoch present")
            current_version = int(active_row["epoch_version"])
            if current_version != expected_version:
                raise VersionConflictError(
                    f"Rollback conflict: expected {expected_version}, active is {current_version}"
                )
            if cur.execute("SELECT 1 FROM smelt_epochs WHERE epoch_version = ?", (target_epoch,)).fetchone() is None:
                raise EpochNotFoundError(f"Target epoch {target_epoch} does not exist")
            if target_epoch == current_version:
                raise ValueError("target_epoch must differ from currently active epoch")
            max_seq = int(cur.execute("SELECT MAX(activation_seq) FROM smelt_epochs").fetchone()[0])
            cur.execute(
                "UPDATE smelt_epochs SET status = 'ROLLED_BACK', reason = ? WHERE epoch_version = ?",
                (reason, current_version),
            )
            cur.execute(
                "UPDATE smelt_epochs SET status = 'ACTIVE', activation_seq = ?, reason = ? WHERE epoch_version = ?",
                (max_seq + 1, f"rollback_target:{reason}", target_epoch),
            )
            row = cur.execute(
                "SELECT * FROM smelt_epochs WHERE epoch_version = ?", (target_epoch,)
            ).fetchone()
            return self._row_to_rule(row)

    def commit_batch(
        self,
        commit_key: str,
        epoch_version: int,
        watermark_ms: int,
        active_count: int,
        digest: str,
        response_payload: dict[str, Any],
        activation_seq: int = 1,
        decay_hint: float = 1.0,
        shard_archive: dict[str, Any] | None = None,
    ) -> tuple[TapCommitReceipt, bool]:
        """Persist a batch commit idempotently; returns (receipt, is_replay).

        When ``shard_archive`` is provided, the per-hearth shard payload is written
        to ``commit_shards`` inside the same BEGIN IMMEDIATE transaction so a crash
        can never leave a commit without its retraction archive.
        """
        if not commit_key.strip():
            raise ValueError("commit_key must be non-empty")
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM tap_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            if existing is not None:
                return (self._row_to_commit(existing), True)
            now_ms = self._now_ms()
            cur.execute(
                "INSERT INTO tap_commits VALUES (?,?,?,?,?,?,'COMMITTED',?)",
                (
                    commit_key, epoch_version, watermark_ms, active_count,
                    digest, json.dumps(response_payload, sort_keys=True), now_ms,
                ),
            )
            if shard_archive is not None:
                cur.execute(
                    "INSERT INTO commit_shards VALUES (?,?,?,?,?,?)",
                    (
                        commit_key, epoch_version, activation_seq, float(decay_hint),
                        json.dumps(shard_archive, sort_keys=True), now_ms,
                    ),
                )
            return (
                TapCommitReceipt(
                    commit_key, epoch_version, watermark_ms, active_count,
                    digest, response_payload, "COMMITTED", now_ms,
                ),
                False,
            )

    def get_commit(self, commit_key: str) -> TapCommitReceipt | None:
        """Lookup a commit receipt by idempotency key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tap_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            return None if row is None else self._row_to_commit(row)

    def get_commit_archive(self, commit_key: str) -> CommittedShardArchive | None:
        """Fetch the archived shard payload for one commit, if present."""
        with self._lock:
            row = self._conn.execute(
                "SELECT cs.commit_key, cs.epoch_version, cs.activation_seq, cs.decay_hint, "
                "cs.shards_json, cs.created_at_ms, tc.watermark_ms, tc.payload_json "
                "FROM commit_shards cs JOIN tap_commits tc ON tc.commit_key = cs.commit_key "
                "WHERE cs.commit_key = ?",
                (commit_key,),
            ).fetchone()
            return None if row is None else self._row_to_archive(row)

    def iter_activation_archives(
        self, epoch_version: int, activation_seq: int
    ) -> Iterator[CommittedShardArchive]:
        """Stream COMMITTED shard archives of one activation in original commit order.

        Rows are yielded one at a time so recovery and compaction stay O(1) in
        transient memory per commit instead of materializing the full history.
        """
        cursor = self._conn.execute(
            "SELECT cs.commit_key, cs.epoch_version, cs.activation_seq, cs.decay_hint, "
            "cs.shards_json, cs.created_at_ms, tc.watermark_ms, tc.payload_json "
            "FROM commit_shards cs JOIN tap_commits tc ON tc.commit_key = cs.commit_key "
            "WHERE tc.status = 'COMMITTED' AND cs.epoch_version = ? AND cs.activation_seq = ? "
            "ORDER BY cs.rowid ASC",
            (epoch_version, activation_seq),
        )
        for row in cursor:
            yield self._row_to_archive(row)

    def fetch_retracted_commit_keys(self, epoch_version: int, activation_seq: int) -> frozenset[str]:
        """Return commit keys already marked RETRACTED within the given activation."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT cs.commit_key FROM commit_shards cs "
                "JOIN tap_commits tc ON tc.commit_key = cs.commit_key "
                "WHERE tc.status = 'RETRACTED' AND cs.epoch_version = ? AND cs.activation_seq = ?",
                (epoch_version, activation_seq),
            ).fetchall()
            return frozenset(str(r["commit_key"]) for r in rows)

    def record_retraction(self, commit_key: str, reason: str = "late_shard_retract") -> bool:
        """Idempotently mark an existing batch commit as retracted."""
        with self._immediate_tx() as cur:
            row = cur.execute(
                "SELECT status, payload_json FROM tap_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            if row is None or str(row["status"]) == "RETRACTED":
                return False
            payload = json.loads(str(row["payload_json"]))
            payload["retraction_reason"] = reason
            cur.execute(
                "UPDATE tap_commits SET status = 'RETRACTED', payload_json = ? WHERE commit_key = ?",
                (json.dumps(payload, sort_keys=True), commit_key),
            )
            return True

    def save_hearth_snapshot(
        self, epoch_version: int, hearth_id: str, sample_count: int, grad_vector: tuple[float, ...], digest: str
    ) -> HearthSnapshotRecord:
        """Persist a per-hearth reduction checkpoint for the given epoch."""
        now_ms = self._now_ms()
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT INTO hearth_snapshots (epoch_version, hearth_id, sample_count, grad_json, digest, created_at_ms) "
                "VALUES (?,?,?,?,?,?)",
                (epoch_version, hearth_id, sample_count, json.dumps(list(grad_vector)), digest, now_ms),
            )
        return HearthSnapshotRecord(epoch_version, hearth_id, sample_count, grad_vector, digest, now_ms)

    def fetch_audit_trail(self, limit: int = 50) -> AuditTrailView:
        """Return recent epochs, batch commits, and hearth snapshots for diagnostics."""
        with self._lock:
            active_rule = self.get_active_rule()
            epoch_rows = self._conn.execute("SELECT * FROM smelt_epochs ORDER BY epoch_version ASC").fetchall()
            commit_rows = self._conn.execute(
                "SELECT * FROM tap_commits ORDER BY created_at_ms DESC, commit_key ASC LIMIT ?", (limit,)
            ).fetchall()
            snap_rows = self._conn.execute(
                "SELECT * FROM hearth_snapshots ORDER BY snapshot_id DESC LIMIT ?", (limit,)
            ).fetchall()

        snaps = tuple(
            HearthSnapshotRecord(
                int(r["epoch_version"]),
                str(r["hearth_id"]),
                int(r["sample_count"]),
                tuple(float(v) for v in json.loads(str(r["grad_json"]))),
                str(r["digest"]),
                int(r["created_at_ms"]),
            )
            for r in snap_rows
        )
        return AuditTrailView(
            active_rule=active_rule,
            epoch_history=tuple(self._row_to_rule(r) for r in epoch_rows),
            commits=tuple(self._row_to_commit(r) for r in commit_rows),
            snapshots=snaps,
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
