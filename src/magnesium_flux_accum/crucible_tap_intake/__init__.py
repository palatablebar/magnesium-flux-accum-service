"""Crucible tap sampling intake, causal watermark fencing, and purge mask isolation."""

from .dto import (
    CrucibleTapRecord,
    IntakeBatchResult,
    MaskReason,
    StampedTapRecord,
)
from .facade import (
    CrucibleTapIntakeService,
    classify_record,
    is_finite_record,
)

__all__ = [
    "CrucibleTapIntakeService",
    "CrucibleTapRecord",
    "IntakeBatchResult",
    "MaskReason",
    "StampedTapRecord",
    "classify_record",
    "is_finite_record",
]
