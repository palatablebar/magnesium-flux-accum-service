"""Data transfer objects for shifted-center magnesium assay scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class AssayChannelMoments:
    """Mergeable high-precision shifted moments for one numeric assay channel."""

    count: int
    anchor: Decimal
    sum_delta: Decimal
    sum_sq_delta: Decimal

    @classmethod
    def empty(cls) -> AssayChannelMoments:
        """Create a neutral identity moment accumulator."""
        zero = Decimal("0")
        return cls(count=0, anchor=zero, sum_delta=zero, sum_sq_delta=zero)

    def mean_decimal(self) -> Decimal:
        """Return exact channel mean as Decimal, or 0 when empty."""
        if self.count <= 0:
            return Decimal("0")
        return self.anchor + (self.sum_delta / Decimal(self.count))

    def variance_decimal(self) -> Decimal:
        """Return non-negative population variance as Decimal."""
        if self.count <= 1:
            return Decimal("0")
        n_dec = Decimal(self.count)
        mean_delta = self.sum_delta / n_dec
        raw_var = (self.sum_sq_delta / n_dec) - (mean_delta * mean_delta)
        return raw_var if raw_var > Decimal("0") else Decimal("0")


@dataclass(frozen=True)
class AssayScalerStats:
    """Channel-wise scaling statistics across flux ratio, oxide ppm, and bath temperature."""

    sample_count: int
    flux_moments: AssayChannelMoments
    oxide_moments: AssayChannelMoments
    temp_moments: AssayChannelMoments
    means: tuple[float, float, float]
    stds: tuple[float, float, float]
    zero_variance_flags: tuple[bool, bool, bool]

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary statistics into JSON-ready primitives."""
        return {
            "sample_count": self.sample_count,
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_variance_flags": list(self.zero_variance_flags),
        }


@dataclass(frozen=True)
class ScaledTapFeature:
    """Standardized 3-channel refining feature vector paired with tap metadata."""

    tap_id: str
    hearth_id: str
    sample_ts_ms: int
    features: tuple[float, float, float]
    target_dross_delta: float
    raw_oxide_ppm: float
    alloy_grade: str = "AZ91D"
