"""Dedicated unit tests for oxide_burst_gate."""

from __future__ import annotations

import math
import unittest

from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.oxide_burst_gate import (
    OxideBurstGateService,
    compute_stable_normalized_weights,
    stable_logistic_weight,
)
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule


def _tap(tap_id: str, hearth: str, oxide: float, purge: bool = False) -> CrucibleTapRecord:
    return CrucibleTapRecord(
        tap_id=tap_id,
        hearth_id=hearth,
        sample_ts_ms=1000,
        flux_ratio_ppm=100.0,
        oxide_ppm=oxide,
        bath_temp_c=685.0,
        target_dross_delta=-0.2,
        is_purge_pad=purge,
    )


class TestOxideBurstGate(unittest.TestCase):
    """Verify overflow/underflow-safe weighting, burst isolation, and epoch propagation."""

    def setUp(self) -> None:
        self.svc = OxideBurstGateService()
        self.rule = SmeltEpochRule(epoch_version=1, oxide_alert_ceiling=45.0, weight_temp=10.0)

    def test_extreme_scores_normalize_without_overflow_or_underflow(self) -> None:
        huge = {"H01": 1500.0, "H02": 1499.0, "H03": -1500.0}
        weights = compute_stable_normalized_weights(huge)
        self.assertAlmostEqual(sum(weights.values()), 1.0, delta=1e-12)
        self.assertGreater(weights["H01"], weights["H02"])
        self.assertEqual(weights["H03"], 0.0)
        for val in weights.values():
            self.assertTrue(math.isfinite(val))

        tiny = {"H01": -2000.0, "H02": -2000.0}
        weights_tiny = compute_stable_normalized_weights(tiny)
        self.assertAlmostEqual(weights_tiny["H01"], 0.5, delta=1e-12)
        self.assertAlmostEqual(weights_tiny["H02"], 0.5, delta=1e-12)

    def test_stable_logistic_weight_bounds_under_extreme_oxide_spikes(self) -> None:
        w_high = stable_logistic_weight(oxide_ppm=50000.0, ceiling_ppm=45.0, weight_temp=1.0)
        w_low = stable_logistic_weight(oxide_ppm=-50000.0, ceiling_ppm=45.0, weight_temp=1.0)
        self.assertAlmostEqual(w_high, 0.05, delta=1e-12)
        self.assertAlmostEqual(w_low, 1.0, delta=1e-12)
        self.assertEqual(stable_logistic_weight(float("nan"), 45.0, 1.0), 0.0)

    def test_outlier_hearth_isolation_follows_epoch_ceiling(self) -> None:
        records = [
            _tap("T1", "H01", oxide=20.0),
            _tap("T2", "H02", oxide=38.0),
            _tap("T3", "H03", oxide=62.0),
        ]
        verdict_v1 = self.svc.evaluate_batch(records, self.rule)
        self.assertTrue(verdict_v1.burst_detected)
        self.assertEqual(verdict_v1.isolated_hearths, ("H03",))

        strict_rule = SmeltEpochRule(epoch_version=2, oxide_alert_ceiling=30.0, weight_temp=5.0)
        verdict_v2 = self.svc.evaluate_batch(records, strict_rule)
        self.assertEqual(verdict_v2.epoch_version, 2)
        self.assertEqual(verdict_v2.isolated_hearths, ("H02", "H03"))

    def test_purge_pad_samples_have_zero_weight_and_do_not_trigger_burst(self) -> None:
        records = [
            _tap("T1", "H01", oxide=18.0),
            _tap("P1", "H04", oxide=99999.0, purge=True),
        ]
        verdict = self.svc.evaluate_batch(records, self.rule)
        self.assertFalse(verdict.burst_detected)
        self.assertEqual(verdict.isolated_hearths, ())
        self.assertNotIn("P1", verdict.sample_weights)
        self.assertEqual(self.svc.score_sample_weight(records[1], self.rule), 0.0)

    def test_empty_batch_verdict_is_clean(self) -> None:
        verdict = self.svc.evaluate_batch([], self.rule)
        self.assertFalse(verdict.burst_detected)
        self.assertEqual(verdict.max_oxide_ppm, 0.0)
        self.assertEqual(verdict.hearth_attention_weights, {})

    def test_filter_isolated_hearths_removes_outlier_records(self) -> None:
        records = [
            _tap("T1", "H01", oxide=15.0),
            _tap("T2", "H02", oxide=85.0),
        ]
        verdict = self.svc.evaluate_batch(records, self.rule)
        kept = self.svc.filter_isolated_hearths(records, verdict)
        self.assertEqual([r.tap_id for r in kept], ["T1"])

    def test_non_positive_temperature_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            stable_logistic_weight(20.0, 45.0, 0.0)


if __name__ == "__main__":
    unittest.main()
