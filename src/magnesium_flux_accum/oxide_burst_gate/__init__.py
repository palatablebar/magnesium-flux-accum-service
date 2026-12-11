"""Oxide inclusion burst gating, overflow-safe normalized weighting, and hearth isolation."""

from .dto import (
    HearthOxideStatus,
    OxideGateVerdict,
)
from .facade import (
    OxideBurstGateService,
    compute_stable_normalized_weights,
    stable_logistic_weight,
)

__all__ = [
    "HearthOxideStatus",
    "OxideBurstGateService",
    "OxideGateVerdict",
    "compute_stable_normalized_weights",
    "stable_logistic_weight",
]
