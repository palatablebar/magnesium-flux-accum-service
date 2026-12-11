"""Data transfer contracts for crucible tap intake and causal window filtering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class MaskReason(str, Enum):
    """Reason classification for an ingested crucible tap sample."""

    VALID = "valid"
    PURGE_PAD = "purge_pad"
    NON_FINITE = "non_finite"
    INVALID_IDENTITY = "invalid_identity"
    FUTURE_WINDOW = "future_window"


@dataclass(frozen=True)
class CrucibleTapRecord:
    """Single refining-stage sample drawn from a magnesium holding furnace crucible."""

    tap_id: str
    hearth_id: str
    sample_ts_ms: int
    flux_ratio_ppm: float
    oxide_ppm: float
    bath_temp_c: float
    target_dross_delta: float
    is_purge_pad: bool = False
    alloy_grade: str = "AZ91D"

    def canonical_key(self) -> tuple[str, int, str]:
        """Deterministic sort key invariant to arrival order."""
        return (self.hearth_id, self.sample_ts_ms, self.tap_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible mapping."""
        return {
            "tap_id": self.tap_id,
            "hearth_id": self.hearth_id,
            "sample_ts_ms": self.sample_ts_ms,
            "flux_ratio_ppm": self.flux_ratio_ppm,
            "oxide_ppm": self.oxide_ppm,
            "bath_temp_c": self.bath_temp_c,
            "target_dross_delta": self.target_dross_delta,
            "is_purge_pad": self.is_purge_pad,
            "alloy_grade": self.alloy_grade,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CrucibleTapRecord:
        """Construct a record from a decoded JSON dictionary."""
        return cls(
            tap_id=str(payload["tap_id"]).strip(),
            hearth_id=str(payload["hearth_id"]).strip(),
            sample_ts_ms=int(payload["sample_ts_ms"]),
            flux_ratio_ppm=float(payload["flux_ratio_ppm"]),
            oxide_ppm=float(payload["oxide_ppm"]),
            bath_temp_c=float(payload["bath_temp_c"]),
            target_dross_delta=float(payload["target_dross_delta"]),
            is_purge_pad=bool(payload.get("is_purge_pad", False)),
            alloy_grade=str(payload.get("alloy_grade", "AZ91D")).strip() or "AZ91D",
        )


@dataclass(frozen=True)
class StampedTapRecord:
    """Sample annotated with mask disposition and canonical sequence rank."""

    record: CrucibleTapRecord
    active: bool
    mask_reason: MaskReason
    canonical_rank: int


@dataclass(frozen=True)
class IntakeBatchResult:
    """Output of causal watermark fencing, mask isolation, and canonical sorting."""

    watermark_ms: int
    active_records: tuple[CrucibleTapRecord, ...]
    masked_records: tuple[StampedTapRecord, ...]
    future_quarantined: tuple[CrucibleTapRecord, ...]
    hearth_counts: dict[str, int]
    intake_digest: str
    duplicate_dropped: int = 0
