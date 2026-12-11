"""Public facade for 24-digit quantized multi-hearth reduction and reversible retraction."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Sequence

from magnesium_flux_accum.dross_assay_scaler.dto import ScaledTapFeature
from magnesium_flux_accum.oxide_burst_gate.dto import OxideGateVerdict

from .dto import (
    EpochMismatchError,
    HearthShardAccumulator,
    MergedHearthSummary,
    ShardRetractionReceipt,
)

DECIMAL_PRECISION = 24
QUANT_UNIT = Decimal("1e-15")
_ZERO = Decimal("0").quantize(QUANT_UNIT)


def quantize_decimal(value: float | Decimal) -> Decimal:
    """Project a numeric value onto the deterministic 1e-15 fixed-point lattice."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        dec_val = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
        return dec_val.quantize(QUANT_UNIT)


def _accumulator_digest(
    epoch_version: int, hearth_id: str, sample_count: int,
    weight_sum: Decimal, grad_sum: tuple[Decimal, Decimal, Decimal], sq_res_sum: Decimal,
) -> str:
    payload = (
        f"{epoch_version}|{hearth_id}|{sample_count}|"
        f"{weight_sum}|{grad_sum[0]}|{grad_sum[1]}|{grad_sum[2]}|{sq_res_sum}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _make_accumulator(
    epoch_version: int, hearth_id: str, sample_count: int,
    weight_sum: Decimal, grad_sum: tuple[Decimal, Decimal, Decimal], sq_res_sum: Decimal,
) -> HearthShardAccumulator:
    q_weight = quantize_decimal(weight_sum)
    q_grad = (quantize_decimal(grad_sum[0]), quantize_decimal(grad_sum[1]), quantize_decimal(grad_sum[2]))
    q_sq = quantize_decimal(sq_res_sum)
    digest = _accumulator_digest(epoch_version, hearth_id, sample_count, q_weight, q_grad, q_sq)
    return HearthShardAccumulator(epoch_version, hearth_id, sample_count, q_weight, q_grad, q_sq, digest)


def accumulator_to_payload(acc: HearthShardAccumulator) -> dict[str, str | int]:
    """Serialize an accumulator into JSON-compatible primitives (Decimals as strings)."""
    return {
        "sample_count": acc.sample_count,
        "weight_sum": str(acc.weight_sum),
        "grad_sum": [str(acc.weighted_grad_sum[0]), str(acc.weighted_grad_sum[1]), str(acc.weighted_grad_sum[2])],
        "sq_res_sum": str(acc.weighted_sq_residual_sum),
    }


def accumulator_from_payload(
    epoch_version: int, hearth_id: str, payload: Mapping[str, object]
) -> HearthShardAccumulator:
    """Rebuild an accumulator from its archived payload, re-quantized on the 1e-15 lattice."""
    grad_raw = payload["grad_sum"]
    if not isinstance(grad_raw, Sequence) or len(grad_raw) != 3:
        raise ValueError("archived grad_sum must be a 3-element sequence")
    return _make_accumulator(
        epoch_version,
        hearth_id,
        int(payload["sample_count"]),  # type: ignore[arg-type]
        Decimal(str(payload["weight_sum"])),
        (Decimal(str(grad_raw[0])), Decimal(str(grad_raw[1])), Decimal(str(grad_raw[2]))),
        Decimal(str(payload["sq_res_sum"])),
    )


class HearthShardMergeService:
    """Order-invariant 24-digit Decimal shard reducer supporting exact late retraction."""

    def __init__(self) -> None:
        self._retracted_shards: set[tuple[int, str]] = set()

    def empty_accumulator(self, epoch_version: int, hearth_id: str) -> HearthShardAccumulator:
        """Create an empty identity accumulator for a hearth in the given epoch."""
        return _make_accumulator(epoch_version, hearth_id, 0, _ZERO, (_ZERO, _ZERO, _ZERO), _ZERO)

    def build_hearth_accumulators(
        self,
        features: Sequence[ScaledTapFeature],
        verdict: OxideGateVerdict,
        exclude_isolated: bool = False,
    ) -> dict[str, HearthShardAccumulator]:
        """Accumulate quantized per-hearth sufficient statistics in one streaming pass."""
        isolated = set(verdict.isolated_hearths) if exclude_isolated else set()
        grouped: dict[str, list[ScaledTapFeature]] = defaultdict(list)
        for feat in features:
            if feat.hearth_id not in isolated and verdict.sample_weights.get(feat.tap_id, 0.0) > 0.0:
                grouped[feat.hearth_id].append(feat)

        accumulators: dict[str, HearthShardAccumulator] = {}
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for hearth_id in sorted(grouped.keys()):
                w_sum, g0, g1, g2, sq_sum = _ZERO, _ZERO, _ZERO, _ZERO, _ZERO
                items = grouped[hearth_id]
                for feat in items:
                    w = verdict.sample_weights[feat.tap_id]
                    t = feat.target_dross_delta
                    w_sum += quantize_decimal(w)
                    g0 += quantize_decimal(w * feat.features[0] * t)
                    g1 += quantize_decimal(w * feat.features[1] * t)
                    g2 += quantize_decimal(w * feat.features[2] * t)
                    sq_sum += quantize_decimal(w * t * t)
                accumulators[hearth_id] = _make_accumulator(
                    verdict.epoch_version, hearth_id, len(items), w_sum, (g0, g1, g2), sq_sum
                )
        return accumulators

    def merge_accumulators(
        self, left: HearthShardAccumulator, right: HearthShardAccumulator
    ) -> HearthShardAccumulator:
        """Associatively and commutatively combine two accumulators from the same epoch."""
        if left.epoch_version != right.epoch_version:
            raise EpochMismatchError(f"Cannot merge epoch {left.epoch_version} with {right.epoch_version}")
        if left.hearth_id != right.hearth_id:
            raise ValueError(f"Cannot merge mismatched hearths: {left.hearth_id} vs {right.hearth_id}")
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            grads = tuple(left.weighted_grad_sum[i] + right.weighted_grad_sum[i] for i in range(3))
            return _make_accumulator(
                left.epoch_version,
                left.hearth_id,
                left.sample_count + right.sample_count,
                left.weight_sum + right.weight_sum,
                (grads[0], grads[1], grads[2]),
                left.weighted_sq_residual_sum + right.weighted_sq_residual_sum,
            )

    def merge_shard_maps(
        self,
        shard_maps: Sequence[Mapping[str, HearthShardAccumulator]],
        epoch_version: int,
    ) -> dict[str, HearthShardAccumulator]:
        """Merge a sequence of per-hearth accumulator maps into one canonical map."""
        merged: dict[str, HearthShardAccumulator] = {}
        for shard_map in shard_maps:
            for hearth_id in sorted(shard_map.keys()):
                acc = shard_map[hearth_id]
                if acc.epoch_version != epoch_version:
                    raise EpochMismatchError(
                        f"Shard {hearth_id} belongs to epoch {acc.epoch_version}, expected {epoch_version}"
                    )
                merged[hearth_id] = (
                    acc if hearth_id not in merged else self.merge_accumulators(merged[hearth_id], acc)
                )
        return dict(sorted(merged.items()))

    def retract_shard(
        self, shard_id: str, base: HearthShardAccumulator, late_shard: HearthShardAccumulator
    ) -> ShardRetractionReceipt:
        """Idempotently subtract a retracted shard with zero floating-point drift."""
        if base.epoch_version != late_shard.epoch_version:
            raise EpochMismatchError(
                f"Cannot retract epoch {late_shard.epoch_version} shard from epoch {base.epoch_version}"
            )
        if base.hearth_id != late_shard.hearth_id:
            raise ValueError(f"Hearth mismatch on retraction: {base.hearth_id} vs {late_shard.hearth_id}")
        key = (base.epoch_version, shard_id)
        if key in self._retracted_shards:
            return ShardRetractionReceipt(
                shard_id, base.hearth_id, base.epoch_version, False, 0, base.sample_count, base
            )
        if late_shard.sample_count > base.sample_count:
            raise ValueError("Cannot retract more samples than accumulated in base")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            rem_count = base.sample_count - late_shard.sample_count
            if rem_count == 0:
                updated = self.empty_accumulator(base.epoch_version, base.hearth_id)
            else:
                grads = tuple(base.weighted_grad_sum[i] - late_shard.weighted_grad_sum[i] for i in range(3))
                updated = _make_accumulator(
                    base.epoch_version,
                    base.hearth_id,
                    rem_count,
                    base.weight_sum - late_shard.weight_sum,
                    (grads[0], grads[1], grads[2]),
                    base.weighted_sq_residual_sum - late_shard.weighted_sq_residual_sum,
                )
        self._retracted_shards.add(key)
        return ShardRetractionReceipt(
            shard_id, base.hearth_id, base.epoch_version, True, late_shard.sample_count, updated.sample_count, updated
        )

    def summarize(
        self, accumulators: Mapping[str, HearthShardAccumulator], epoch_version: int
    ) -> MergedHearthSummary:
        """Reduce per-hearth accumulators into a single global epoch summary."""
        total_count = 0
        total_weight, g0, g1, g2, sq_sum = _ZERO, _ZERO, _ZERO, _ZERO, _ZERO
        ordered: dict[str, HearthShardAccumulator] = {}

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for hearth_id in sorted(accumulators.keys()):
                acc = accumulators[hearth_id]
                if acc.epoch_version != epoch_version:
                    raise EpochMismatchError(f"Accumulator {hearth_id} epoch {acc.epoch_version} != {epoch_version}")
                ordered[hearth_id] = acc
                total_count += acc.sample_count
                total_weight += acc.weight_sum
                g0 += acc.weighted_grad_sum[0]
                g1 += acc.weighted_grad_sum[1]
                g2 += acc.weighted_grad_sum[2]
                sq_sum += acc.weighted_sq_residual_sum

            if total_count <= 0 or total_weight <= _ZERO:
                mean_grad, weighted_loss = (0.0, 0.0, 0.0), 0.0
            else:
                mean_grad = (float(g0 / total_weight), float(g1 / total_weight), float(g2 / total_weight))
                weighted_loss = float(sq_sum / total_weight)

        q_w = quantize_decimal(total_weight)
        q_g = (quantize_decimal(g0), quantize_decimal(g1), quantize_decimal(g2))
        digest = _accumulator_digest(epoch_version, "*", total_count, q_w, q_g, quantize_decimal(sq_sum))
        return MergedHearthSummary(epoch_version, total_count, q_w, mean_grad, weighted_loss, ordered, digest)
