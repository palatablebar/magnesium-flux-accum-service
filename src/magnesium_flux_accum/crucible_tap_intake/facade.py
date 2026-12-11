"""Public facade for crucible tap intake, causal fencing, and canonical ordering."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Sequence

from .dto import (
    CrucibleTapRecord,
    IntakeBatchResult,
    MaskReason,
    StampedTapRecord,
)


def is_finite_record(record: CrucibleTapRecord) -> bool:
    """Return True only if all numeric assay channels are finite real numbers."""
    return (
        math.isfinite(record.flux_ratio_ppm)
        and math.isfinite(record.oxide_ppm)
        and math.isfinite(record.bath_temp_c)
        and math.isfinite(record.target_dross_delta)
    )


def classify_record(record: CrucibleTapRecord, watermark_ms: int) -> MaskReason:
    """Determine whether a tap sample is active, masked, or fenced beyond watermark."""
    if not record.tap_id or not record.hearth_id:
        return MaskReason.INVALID_IDENTITY
    if record.is_purge_pad:
        return MaskReason.PURGE_PAD
    if not is_finite_record(record):
        return MaskReason.NON_FINITE
    if record.sample_ts_ms > watermark_ms:
        return MaskReason.FUTURE_WINDOW
    return MaskReason.VALID


def _compute_active_digest(records: Sequence[CrucibleTapRecord]) -> str:
    """Hash canonical active samples only so masks and future rows yield zero drift."""
    hasher = hashlib.sha256()
    for rec in records:
        token = (
            f"{rec.hearth_id}|{rec.sample_ts_ms}|{rec.tap_id}|"
            f"{rec.flux_ratio_ppm:.12e}|{rec.oxide_ppm:.12e}|"
            f"{rec.bath_temp_c:.12e}|{rec.target_dross_delta:.12e}|{rec.alloy_grade}\n"
        )
        hasher.update(token.encode("utf-8"))
    return hasher.hexdigest()[:16]


class CrucibleTapIntakeService:
    """Filters, fences, deduplicates, and canonically orders magnesium tap batches."""

    def ingest_batch(
        self,
        records: Sequence[CrucibleTapRecord],
        watermark_ms: int,
    ) -> IntakeBatchResult:
        """Partition raw samples into active canonical records, masks, and future fence."""
        active_candidates: list[CrucibleTapRecord] = []
        masked: list[StampedTapRecord] = []
        future: list[CrucibleTapRecord] = []

        for idx, rec in enumerate(records):
            reason = classify_record(rec, watermark_ms)
            if reason is MaskReason.VALID:
                active_candidates.append(rec)
            elif reason is MaskReason.FUTURE_WINDOW:
                future.append(rec)
            else:
                masked.append(
                    StampedTapRecord(
                        record=rec,
                        active=False,
                        mask_reason=reason,
                        canonical_rank=idx,
                    )
                )

        active_candidates.sort(key=lambda r: r.canonical_key())
        deduped_active: list[CrucibleTapRecord] = []
        seen_ids: set[str] = set()
        duplicate_dropped = 0
        for rec in active_candidates:
            if rec.tap_id in seen_ids:
                duplicate_dropped += 1
                continue
            seen_ids.add(rec.tap_id)
            deduped_active.append(rec)

        future.sort(key=lambda r: (r.sample_ts_ms, r.hearth_id, r.tap_id))

        hearth_counts: dict[str, int] = defaultdict(int)
        for rec in deduped_active:
            hearth_counts[rec.hearth_id] += 1

        active_tuple = tuple(deduped_active)
        return IntakeBatchResult(
            watermark_ms=watermark_ms,
            active_records=active_tuple,
            masked_records=tuple(masked),
            future_quarantined=tuple(future),
            hearth_counts=dict(sorted(hearth_counts.items())),
            intake_digest=_compute_active_digest(active_tuple),
            duplicate_dropped=duplicate_dropped,
        )

    def partition_by_hearth(
        self,
        records: Sequence[CrucibleTapRecord],
    ) -> dict[str, tuple[CrucibleTapRecord, ...]]:
        """Group active records into deterministically sorted per-hearth shards."""
        buckets: dict[str, list[CrucibleTapRecord]] = defaultdict(list)
        for rec in records:
            if not rec.is_purge_pad and is_finite_record(rec) and rec.hearth_id:
                buckets[rec.hearth_id].append(rec)
        result: dict[str, tuple[CrucibleTapRecord, ...]] = {}
        for hearth_id in sorted(buckets.keys()):
            buckets[hearth_id].sort(key=lambda r: r.canonical_key())
            result[hearth_id] = tuple(buckets[hearth_id])
        return result

    def slice_micro_batches(
        self,
        records: Sequence[CrucibleTapRecord],
        batch_size: int,
    ) -> list[tuple[CrucibleTapRecord, ...]]:
        """Split a sequence of records into contiguous micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        return [
            tuple(records[offset : offset + batch_size])
            for offset in range(0, len(records), batch_size)
        ]

    def parse_payload_records(
        self,
        raw_items: Sequence[dict[str, Any]],
    ) -> list[CrucibleTapRecord]:
        """Convert wire dictionaries into CrucibleTapRecord objects."""
        return [CrucibleTapRecord.from_dict(item) for item in raw_items]

    def summarize_intake(self, result: IntakeBatchResult) -> dict[str, Any]:
        """Build a compact diagnostic summary dictionary for an intake batch."""
        reason_counts: dict[str, int] = defaultdict(int)
        for item in result.masked_records:
            reason_counts[item.mask_reason.value] += 1
        return {
            "watermark_ms": result.watermark_ms,
            "active_count": len(result.active_records),
            "masked_count": len(result.masked_records),
            "future_quarantined_count": len(result.future_quarantined),
            "duplicate_dropped": result.duplicate_dropped,
            "hearth_counts": dict(result.hearth_counts),
            "mask_breakdown": dict(sorted(reason_counts.items())),
            "intake_digest": result.intake_digest,
        }
