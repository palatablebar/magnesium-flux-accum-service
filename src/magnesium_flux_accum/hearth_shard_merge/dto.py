"""Data contracts for quantized multi-hearth shard reduction and late retraction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class EpochMismatchError(ValueError):
    """Raised when attempting to merge or retract hearth shards from different epochs."""


@dataclass(frozen=True)
class HearthShardAccumulator:
    """Fixed-grid 24-digit Decimal sufficient statistics for one holding hearth."""

    epoch_version: int
    hearth_id: str
    sample_count: int
    weight_sum: Decimal
    weighted_grad_sum: tuple[Decimal, Decimal, Decimal]
    weighted_sq_residual_sum: Decimal
    digest: str

    def mean_grad(self) -> tuple[float, float, float]:
        """Compute weighted average refining gradient for this hearth."""
        if self.sample_count <= 0 or self.weight_sum <= Decimal("0"):
            return (0.0, 0.0, 0.0)
        return (
            float(self.weighted_grad_sum[0] / self.weight_sum),
            float(self.weighted_grad_sum[1] / self.weight_sum),
            float(self.weighted_grad_sum[2] / self.weight_sum),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator to JSON-compatible primitives."""
        return {
            "epoch_version": self.epoch_version,
            "hearth_id": self.hearth_id,
            "sample_count": self.sample_count,
            "weight_sum": str(self.weight_sum),
            "mean_grad": list(self.mean_grad()),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class MergedHearthSummary:
    """Global reduction result merged across all active holding-furnace hearths."""

    epoch_version: int
    total_count: int
    total_weight: Decimal
    mean_grad: tuple[float, float, float]
    weighted_loss: float
    hearth_accumulators: dict[str, HearthShardAccumulator]
    merged_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize merged summary into JSON-compatible primitives."""
        return {
            "epoch_version": self.epoch_version,
            "total_count": self.total_count,
            "total_weight": float(self.total_weight),
            "mean_grad": list(self.mean_grad),
            "weighted_loss": self.weighted_loss,
            "hearth_count": len(self.hearth_accumulators),
            "merged_digest": self.merged_digest,
        }


@dataclass(frozen=True)
class ShardRetractionReceipt:
    """Result of an idempotent late-shard retraction operation."""

    shard_id: str
    hearth_id: str
    epoch_version: int
    applied: bool
    retracted_samples: int
    remaining_samples: int
    updated_accumulator: HearthShardAccumulator
