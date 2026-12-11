"""Public facade for oxide inclusion burst detection and extreme-score safe weighting."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Mapping, Sequence

from magnesium_flux_accum.crucible_tap_intake.dto import CrucibleTapRecord
from magnesium_flux_accum.smelt_epoch_db.dto import SmeltEpochRule

from .dto import HearthOxideStatus, OxideGateVerdict

_EXP_UNDERFLOW_FLOOR = -700.0
_MIN_SAMPLE_WEIGHT = 0.05


def stable_logistic_weight(oxide_ppm: float, ceiling_ppm: float, weight_temp: float) -> float:
    """Compute overflow/underflow-safe refining reliability weight in [0.05, 1.0]."""
    if not (math.isfinite(oxide_ppm) and math.isfinite(ceiling_ppm) and math.isfinite(weight_temp)):
        return 0.0
    if weight_temp <= 0.0:
        raise ValueError("weight_temp must be strictly positive")
    # Higher oxide above ceiling reduces sample trust monotonically without overflow.
    z = (ceiling_ppm - oxide_ppm) / weight_temp
    if z >= 0.0:
        if z > 700.0:
            raw = 1.0
        else:
            raw = 1.0 / (1.0 + math.exp(-z))
    else:
        if z < _EXP_UNDERFLOW_FLOOR:
            raw = 0.0
        else:
            exp_z = math.exp(z)
            raw = exp_z / (1.0 + exp_z)
    return _MIN_SAMPLE_WEIGHT + (1.0 - _MIN_SAMPLE_WEIGHT) * raw


def compute_stable_normalized_weights(scores: Mapping[str, float]) -> dict[str, float]:
    """Normalize arbitrary finite risk scores to sum to 1.0 without overflow or underflow."""
    finite_items = [
        (key, float(val))
        for key, val in sorted(scores.items())
        if math.isfinite(val)
    ]
    if not finite_items:
        return {}

    max_score = max(val for _, val in finite_items)
    unnormalized: list[tuple[str, Decimal]] = []
    with localcontext() as ctx:
        ctx.prec = 28
        total = Decimal("0")
        for key, val in finite_items:
            shifted = val - max_score
            if shifted < _EXP_UNDERFLOW_FLOOR:
                weight_dec = Decimal("0")
            else:
                weight_dec = Decimal(repr(math.exp(shifted)))
            unnormalized.append((key, weight_dec))
            total += weight_dec

        if total <= Decimal("0"):
            uniform = 1.0 / len(finite_items)
            return {key: uniform for key, _ in finite_items}
        return {key: float(w / total) for key, w in unnormalized}


class OxideBurstGateService:
    """Monitors oxide inclusion bursts per hearth and isolates outlier furnaces."""

    def score_sample_weight(
        self,
        record: CrucibleTapRecord,
        rule: SmeltEpochRule,
    ) -> float:
        """Compute deterministic per-tap weight governed by the active epoch rule."""
        if record.is_purge_pad or not math.isfinite(record.oxide_ppm):
            return 0.0
        return stable_logistic_weight(
            oxide_ppm=record.oxide_ppm,
            ceiling_ppm=rule.oxide_alert_ceiling,
            weight_temp=rule.weight_temp,
        )

    def evaluate_batch(
        self,
        records: Sequence[CrucibleTapRecord],
        rule: SmeltEpochRule,
    ) -> OxideGateVerdict:
        """Score active records, normalize hearth burst attention, and isolate outliers."""
        active = [
            r
            for r in records
            if not r.is_purge_pad
            and math.isfinite(r.oxide_ppm)
            and bool(r.hearth_id)
        ]
        if not active:
            return OxideGateVerdict(
                epoch_version=rule.epoch_version,
                oxide_alert_ceiling=rule.oxide_alert_ceiling,
                burst_detected=False,
                max_oxide_ppm=0.0,
                sample_weights={},
                hearth_attention_weights={},
                hearth_statuses=(),
                isolated_hearths=(),
                adaptive_decay_hint=1.0,
            )

        sample_weights: dict[str, float] = {}
        hearth_oxides: dict[str, list[float]] = defaultdict(list)
        for rec in sorted(active, key=lambda r: r.canonical_key()):
            sample_weights[rec.tap_id] = self.score_sample_weight(rec, rule)
            hearth_oxides[rec.hearth_id].append(rec.oxide_ppm)

        hearth_risk_scores: dict[str, float] = {}
        for hearth_id, vals in sorted(hearth_oxides.items()):
            peak = max(vals)
            hearth_risk_scores[hearth_id] = (peak - rule.oxide_alert_ceiling) / rule.weight_temp

        attention_weights = compute_stable_normalized_weights(hearth_risk_scores)

        statuses: list[HearthOxideStatus] = []
        isolated: list[str] = []
        overall_max = max(r.oxide_ppm for r in active)

        for hearth_id in sorted(hearth_oxides.keys()):
            vals = hearth_oxides[hearth_id]
            peak = max(vals)
            with localcontext() as ctx:
                ctx.prec = 28
                mean_ox = float(
                    sum((Decimal(repr(v)) for v in vals), Decimal("0")) / Decimal(len(vals))
                )
            is_isolated = peak > rule.oxide_alert_ceiling
            if is_isolated:
                isolated.append(hearth_id)
            statuses.append(
                HearthOxideStatus(
                    hearth_id=hearth_id,
                    sample_count=len(vals),
                    peak_oxide_ppm=peak,
                    mean_oxide_ppm=mean_ox,
                    risk_score=hearth_risk_scores[hearth_id],
                    attention_weight=attention_weights.get(hearth_id, 0.0),
                    isolated=is_isolated,
                )
            )

        isolated_ratio = len(isolated) / len(statuses)
        adaptive_decay_hint = max(0.5, 1.0 - 0.5 * isolated_ratio)

        return OxideGateVerdict(
            epoch_version=rule.epoch_version,
            oxide_alert_ceiling=rule.oxide_alert_ceiling,
            burst_detected=bool(isolated),
            max_oxide_ppm=overall_max,
            sample_weights=sample_weights,
            hearth_attention_weights=attention_weights,
            hearth_statuses=tuple(statuses),
            isolated_hearths=tuple(isolated),
            adaptive_decay_hint=adaptive_decay_hint,
        )

    def filter_isolated_hearths(
        self,
        records: Sequence[CrucibleTapRecord],
        verdict: OxideGateVerdict,
    ) -> tuple[CrucibleTapRecord, ...]:
        """Exclude records belonging to isolated outlier hearths."""
        isolated_set = set(verdict.isolated_hearths)
        return tuple(
            rec
            for rec in records
            if not rec.is_purge_pad and rec.hearth_id not in isolated_set
        )
