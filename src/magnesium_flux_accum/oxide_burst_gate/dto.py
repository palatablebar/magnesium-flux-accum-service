"""Data transfer objects for oxide inclusion burst detection and hearth isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HearthOxideStatus:
    """Aggregated oxide inclusion severity and isolation decision for one hearth."""

    hearth_id: str
    sample_count: int
    peak_oxide_ppm: float
    mean_oxide_ppm: float
    risk_score: float
    attention_weight: float
    isolated: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize hearth oxide status to JSON-compatible dict."""
        return {
            "hearth_id": self.hearth_id,
            "sample_count": self.sample_count,
            "peak_oxide_ppm": self.peak_oxide_ppm,
            "mean_oxide_ppm": self.mean_oxide_ppm,
            "risk_score": self.risk_score,
            "attention_weight": self.attention_weight,
            "isolated": self.isolated,
        }


@dataclass(frozen=True)
class OxideGateVerdict:
    """Batch-level oxide inclusion verdict tied to the active refining epoch rule."""

    epoch_version: int
    oxide_alert_ceiling: float
    burst_detected: bool
    max_oxide_ppm: float
    sample_weights: dict[str, float]
    hearth_attention_weights: dict[str, float]
    hearth_statuses: tuple[HearthOxideStatus, ...]
    isolated_hearths: tuple[str, ...]
    adaptive_decay_hint: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict to JSON-compatible dict."""
        return {
            "epoch_version": self.epoch_version,
            "oxide_alert_ceiling": self.oxide_alert_ceiling,
            "burst_detected": self.burst_detected,
            "max_oxide_ppm": self.max_oxide_ppm,
            "hearth_attention_weights": dict(self.hearth_attention_weights),
            "isolated_hearths": list(self.isolated_hearths),
            "hearth_statuses": [h.to_dict() for h in self.hearth_statuses],
            "adaptive_decay_hint": self.adaptive_decay_hint,
        }
