"""Data contracts and exceptions for the SQLite WAL refining epoch store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class VersionConflictError(RuntimeError):
    """Raised when an optimistic-lock expected epoch version does not match active state."""


class EpochNotFoundError(KeyError):
    """Raised when a requested refining epoch version does not exist in storage."""


@dataclass(frozen=True)
class SmeltEpochRule:
    """Versioned refining parameter set propagated across gating, merge, and gradient modules."""

    epoch_version: int
    flux_clip_norm: float = 2.5
    oxide_alert_ceiling: float = 45.0
    decay_factor: float = 0.85
    step_rate: float = 0.08
    weight_temp: float = 10.0
    status: str = "ACTIVE"
    reason: str = "initial_bootstrap"
    activation_seq: int = 1
    shadow_epoch_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize rule into a JSON-compatible dictionary."""
        return {
            "epoch_version": self.epoch_version,
            "flux_clip_norm": self.flux_clip_norm,
            "oxide_alert_ceiling": self.oxide_alert_ceiling,
            "decay_factor": self.decay_factor,
            "step_rate": self.step_rate,
            "weight_temp": self.weight_temp,
            "status": self.status,
            "reason": self.reason,
            "activation_seq": self.activation_seq,
            "shadow_epoch_version": self.shadow_epoch_version,
        }


@dataclass(frozen=True)
class TapCommitReceipt:
    """Persistent idempotency record for an ingested tap batch or shard."""

    commit_key: str
    epoch_version: int
    watermark_ms: int
    active_count: int
    digest: str
    response_payload: dict[str, Any]
    status: str = "COMMITTED"
    created_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize receipt into a JSON-compatible dictionary."""
        return {
            "commit_key": self.commit_key,
            "epoch_version": self.epoch_version,
            "watermark_ms": self.watermark_ms,
            "active_count": self.active_count,
            "digest": self.digest,
            "status": self.status,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommittedShardArchive:
    """Archived per-commit shard sufficient statistics used for deferred retraction and recovery."""

    commit_key: str
    epoch_version: int
    activation_seq: int
    watermark_ms: int
    decay_hint: float
    shards_payload: dict[str, Any]
    response_payload: dict[str, Any]
    created_at_ms: int = 0


@dataclass(frozen=True)
class HearthSnapshotRecord:
    """Checkpointed per-hearth reduction digest saved per refining epoch."""

    epoch_version: int
    hearth_id: str
    sample_count: int
    grad_vector: tuple[float, ...]
    digest: str
    created_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot into a JSON-compatible dictionary."""
        return {
            "epoch_version": self.epoch_version,
            "hearth_id": self.hearth_id,
            "sample_count": self.sample_count,
            "grad_vector": list(self.grad_vector),
            "digest": self.digest,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class AuditTrailView:
    """Combined audit view over epochs, batch commits, retractions, and snapshots."""

    active_rule: SmeltEpochRule
    epoch_history: tuple[SmeltEpochRule, ...]
    commits: tuple[TapCommitReceipt, ...]
    snapshots: tuple[HearthSnapshotRecord, ...]
