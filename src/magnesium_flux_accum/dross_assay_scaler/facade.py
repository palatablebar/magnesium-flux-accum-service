"""Public facade for high-baseline assay normalization and moment merging."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from magnesium_flux_accum.crucible_tap_intake.dto import CrucibleTapRecord

from .dto import AssayChannelMoments, AssayScalerStats, ScaledTapFeature

_PRECISION = 32
_ZERO_VAR_EPS = Decimal("1e-24")


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _recenter_moments(moments: AssayChannelMoments, new_anchor: Decimal) -> AssayChannelMoments:
    """Shift a moment accumulator to a new anchor without losing high-baseline bits."""
    if moments.count == 0 or moments.anchor == new_anchor:
        return moments
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        shift = moments.anchor - new_anchor
        n_dec = Decimal(moments.count)
        new_sum = moments.sum_delta + n_dec * shift
        new_sum_sq = (
            moments.sum_sq_delta
            + Decimal(2) * shift * moments.sum_delta
            + n_dec * shift * shift
        )
        return AssayChannelMoments(
            count=moments.count,
            anchor=new_anchor,
            sum_delta=new_sum,
            sum_sq_delta=new_sum_sq,
        )


def merge_channel_moments(
    left: AssayChannelMoments,
    right: AssayChannelMoments,
) -> AssayChannelMoments:
    """Associatively and commutatively combine two shifted moment accumulators."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    common_anchor = left.anchor if left.anchor <= right.anchor else right.anchor
    l_shifted = _recenter_moments(left, common_anchor)
    r_shifted = _recenter_moments(right, common_anchor)
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        return AssayChannelMoments(
            count=l_shifted.count + r_shifted.count,
            anchor=common_anchor,
            sum_delta=l_shifted.sum_delta + r_shifted.sum_delta,
            sum_sq_delta=l_shifted.sum_sq_delta + r_shifted.sum_sq_delta,
        )


def _accumulate_values(values: Sequence[float]) -> AssayChannelMoments:
    if not values:
        return AssayChannelMoments.empty()
    dec_vals = [_to_dec(v) for v in values]
    anchor = min(dec_vals)
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        sum_delta = Decimal("0")
        sum_sq_delta = Decimal("0")
        for val in dec_vals:
            delta = val - anchor
            sum_delta += delta
            sum_sq_delta += delta * delta
        return AssayChannelMoments(
            count=len(dec_vals),
            anchor=anchor,
            sum_delta=sum_delta,
            sum_sq_delta=sum_sq_delta,
        )


class DrossAssayScalerService:
    """Computes cancellation-safe scaling statistics and standardized assay vectors."""

    def fit_stats(self, records: Sequence[CrucibleTapRecord]) -> AssayScalerStats:
        """Fit shifted-center moments over active finite crucible tap records."""
        active = [
            rec
            for rec in records
            if not rec.is_purge_pad
            and math.isfinite(rec.flux_ratio_ppm)
            and math.isfinite(rec.oxide_ppm)
            and math.isfinite(rec.bath_temp_c)
            and math.isfinite(rec.target_dross_delta)
        ]
        if not active:
            empty = AssayChannelMoments.empty()
            return AssayScalerStats(
                sample_count=0,
                flux_moments=empty,
                oxide_moments=empty,
                temp_moments=empty,
                means=(0.0, 0.0, 0.0),
                stds=(0.0, 0.0, 0.0),
                zero_variance_flags=(True, True, True),
            )
        flux_m = _accumulate_values([r.flux_ratio_ppm for r in active])
        oxide_m = _accumulate_values([r.oxide_ppm for r in active])
        temp_m = _accumulate_values([r.bath_temp_c for r in active])
        return self.stats_from_moments(flux_m, oxide_m, temp_m)

    def merge_stats(
        self,
        left: AssayScalerStats,
        right: AssayScalerStats,
    ) -> AssayScalerStats:
        """Combine scaling statistics computed on disjoint micro-batches or shards."""
        return self.stats_from_moments(
            merge_channel_moments(left.flux_moments, right.flux_moments),
            merge_channel_moments(left.oxide_moments, right.oxide_moments),
            merge_channel_moments(left.temp_moments, right.temp_moments),
        )

    def stats_from_moments(
        self,
        flux_m: AssayChannelMoments,
        oxide_m: AssayChannelMoments,
        temp_m: AssayChannelMoments,
    ) -> AssayScalerStats:
        """Materialize float mean/std and zero-variance flags from channel moments."""
        channels = (flux_m, oxide_m, temp_m)
        means: list[float] = []
        stds: list[float] = []
        zv_flags: list[bool] = []
        with localcontext() as ctx:
            ctx.prec = _PRECISION
            for ch in channels:
                if ch.count == 0:
                    means.append(0.0)
                    stds.append(0.0)
                    zv_flags.append(True)
                    continue
                mean_d = ch.mean_decimal()
                var_d = ch.variance_decimal()
                if var_d <= _ZERO_VAR_EPS:
                    means.append(float(mean_d))
                    stds.append(0.0)
                    zv_flags.append(True)
                else:
                    std_d = var_d.sqrt()
                    means.append(float(mean_d))
                    stds.append(float(std_d))
                    zv_flags.append(False)
        return AssayScalerStats(
            sample_count=flux_m.count,
            flux_moments=flux_m,
            oxide_moments=oxide_m,
            temp_moments=temp_m,
            means=(means[0], means[1], means[2]),
            stds=(stds[0], stds[1], stds[2]),
            zero_variance_flags=(zv_flags[0], zv_flags[1], zv_flags[2]),
        )

    def transform_records(
        self,
        records: Sequence[CrucibleTapRecord],
        stats: AssayScalerStats,
    ) -> tuple[ScaledTapFeature, ...]:
        """Standardize active records using high-precision anchor-relative differences."""
        moments = (stats.flux_moments, stats.oxide_moments, stats.temp_moments)
        with localcontext() as ctx:
            ctx.prec = _PRECISION
            mean_decs = [m.mean_decimal() for m in moments]
            std_decs = [
                Decimal("0") if flag else m.variance_decimal().sqrt()
                for m, flag in zip(moments, stats.zero_variance_flags)
            ]
            scaled: list[ScaledTapFeature] = []
            for rec in records:
                if rec.is_purge_pad:
                    continue
                raw_vals = (_to_dec(rec.flux_ratio_ppm), _to_dec(rec.oxide_ppm), _to_dec(rec.bath_temp_c))
                feats: list[float] = []
                for idx, raw_d in enumerate(raw_vals):
                    if stats.zero_variance_flags[idx] or std_decs[idx] <= Decimal("0"):
                        feats.append(0.0)
                    else:
                        feats.append(float((raw_d - mean_decs[idx]) / std_decs[idx]))
                scaled.append(
                    ScaledTapFeature(
                        tap_id=rec.tap_id,
                        hearth_id=rec.hearth_id,
                        sample_ts_ms=rec.sample_ts_ms,
                        features=(feats[0], feats[1], feats[2]),
                        target_dross_delta=rec.target_dross_delta,
                        raw_oxide_ppm=rec.oxide_ppm,
                        alloy_grade=rec.alloy_grade,
                    )
                )
        return tuple(scaled)

    def fit_transform(
        self,
        records: Sequence[CrucibleTapRecord],
    ) -> tuple[AssayScalerStats, tuple[ScaledTapFeature, ...]]:
        """Fit statistics and return standardized features in one call."""
        stats = self.fit_stats(records)
        return stats, self.transform_records(records, stats)
