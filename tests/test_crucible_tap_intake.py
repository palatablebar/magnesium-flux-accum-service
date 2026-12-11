"""Dedicated unit tests for crucible_tap_intake."""

from __future__ import annotations

import unittest

from magnesium_flux_accum.crucible_tap_intake import (
    CrucibleTapIntakeService,
    CrucibleTapRecord,
    MaskReason,
    classify_record,
)


def _rec(
    tap_id: str,
    hearth_id: str = "H01",
    ts: int = 1000,
    flux: float = 100.0,
    oxide: float = 15.0,
    temp: float = 685.0,
    delta: float = -0.1,
    purge: bool = False,
) -> CrucibleTapRecord:
    return CrucibleTapRecord(
        tap_id=tap_id,
        hearth_id=hearth_id,
        sample_ts_ms=ts,
        flux_ratio_ppm=flux,
        oxide_ppm=oxide,
        bath_temp_c=temp,
        target_dross_delta=delta,
        is_purge_pad=purge,
    )


class TestCrucibleTapIntake(unittest.TestCase):
    """Verify causal watermark fencing, mask zero-contribution, and canonical ordering."""

    def setUp(self) -> None:
        self.svc = CrucibleTapIntakeService()

    def test_causal_watermark_fences_future_samples(self) -> None:
        records = [
            _rec("T1", "H01", ts=1000),
            _rec("T2", "H01", ts=2000),
            _rec("T3", "H02", ts=2001),
            _rec("T4", "H03", ts=5000),
        ]
        res = self.svc.ingest_batch(records, watermark_ms=2000)
        self.assertEqual([r.tap_id for r in res.active_records], ["T1", "T2"])
        self.assertEqual([r.tap_id for r in res.future_quarantined], ["T3", "T4"])

    def test_purge_pad_and_non_finite_masks_yield_identical_active_digest(self) -> None:
        clean = [_rec("T2", "H02", ts=1500), _rec("T1", "H01", ts=1200)]
        padded = clean + [
            _rec("P1", "H01", ts=1100, purge=True),
            _rec("N1", "H02", ts=1300, flux=float("nan")),
            _rec("I1", "H03", ts=1400, oxide=float("inf")),
            _rec("F1", "H01", ts=9999),
        ]
        res_clean = self.svc.ingest_batch(clean, watermark_ms=2000)
        res_padded = self.svc.ingest_batch(padded, watermark_ms=2000)
        self.assertEqual(res_clean.active_records, res_padded.active_records)
        self.assertEqual(res_clean.intake_digest, res_padded.intake_digest)
        self.assertEqual(len(res_padded.masked_records), 3)
        self.assertEqual(len(res_padded.future_quarantined), 1)

    def test_canonical_sort_invariant_to_arrival_order(self) -> None:
        ordered = [
            _rec("T1", "H01", ts=1000),
            _rec("T2", "H01", ts=1100),
            _rec("T3", "H02", ts=900),
        ]
        reversed_in = list(reversed(ordered))
        res_a = self.svc.ingest_batch(ordered, watermark_ms=2000)
        res_b = self.svc.ingest_batch(reversed_in, watermark_ms=2000)
        self.assertEqual(res_a.active_records, res_b.active_records)
        self.assertEqual(res_a.intake_digest, res_b.intake_digest)

    def test_duplicate_tap_id_deduplicated_deterministically(self) -> None:
        records = [
            _rec("T1", "H01", ts=1000, flux=101.0),
            _rec("T1", "H01", ts=1000, flux=101.0),
            _rec("T2", "H02", ts=1200),
        ]
        res = self.svc.ingest_batch(records, watermark_ms=2000)
        self.assertEqual(len(res.active_records), 2)
        self.assertEqual(res.duplicate_dropped, 1)

    def test_invalid_identity_classified_as_masked(self) -> None:
        bad = _rec("", hearth_id="H01", ts=1000)
        self.assertEqual(classify_record(bad, watermark_ms=2000), MaskReason.INVALID_IDENTITY)
        res = self.svc.ingest_batch([bad], watermark_ms=2000)
        self.assertEqual(len(res.active_records), 0)
        self.assertEqual(len(res.masked_records), 1)

    def test_partition_by_hearth_and_micro_batch_slicing(self) -> None:
        records = [_rec(f"T{i}", f"H0{(i % 3) + 1}", ts=1000 + i) for i in range(7)]
        buckets = self.svc.partition_by_hearth(records)
        self.assertEqual(list(buckets.keys()), ["H01", "H02", "H03"])
        self.assertEqual(sum(len(v) for v in buckets.values()), 7)

        slices = self.svc.slice_micro_batches(records, batch_size=3)
        self.assertEqual([len(s) for s in slices], [3, 3, 1])
        with self.assertRaises(ValueError):
            self.svc.slice_micro_batches(records, batch_size=0)

    def test_payload_parsing_and_summary_counts(self) -> None:
        raw = [
            {
                "tap_id": "T9",
                "hearth_id": "H04",
                "sample_ts_ms": 1500,
                "flux_ratio_ppm": 200.5,
                "oxide_ppm": 12.0,
                "bath_temp_c": 688.0,
                "target_dross_delta": -0.25,
            }
        ]
        parsed = self.svc.parse_payload_records(raw)
        res = self.svc.ingest_batch(parsed, watermark_ms=2000)
        summary = self.svc.summarize_intake(res)
        self.assertEqual(summary["active_count"], 1)
        self.assertEqual(summary["hearth_counts"], {"H04": 1})


if __name__ == "__main__":
    unittest.main()
