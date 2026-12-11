"""Dedicated unit tests for alloy_equiv_probe."""

from __future__ import annotations

import unittest

from magnesium_flux_accum.alloy_equiv_probe import (
    AlloyEquivProbeService,
    generate_synthetic_taps,
)
from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule


class TestAlloyEquivProbe(unittest.TestCase):
    """Verify five-mode numerical parity, pad invariance, and O(N) streaming memory."""

    def setUp(self) -> None:
        self.probe = AlloyEquivProbeService()
        self.rule = SmeltEpochRule(epoch_version=1)
        self.watermark = 1_700_010_000_000

    def test_five_mode_parity_passes_within_strict_tolerance(self) -> None:
        records = generate_synthetic_taps(
            count=36,
            watermark_ms=self.watermark,
            seed=9910,
            high_baseline=1e8,
            include_purge_pads=4,
            include_future=2,
        )
        report = self.probe.run_five_mode_parity(
            records=records,
            watermark_ms=self.watermark,
            rule=self.rule,
            micro_batch_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.digests_identical)
        self.assertLessEqual(report.max_grad_delta, 1e-12)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_mean_delta, 1e-12)
        self.assertEqual(len(report.snapshots), 5)

    def test_injected_purge_pads_and_future_rows_yield_identical_gradients(self) -> None:
        clean = generate_synthetic_taps(
            count=24,
            watermark_ms=self.watermark,
            seed=123,
            include_purge_pads=0,
            include_future=0,
        )
        noisy = list(clean) + [
            CrucibleTapRecord("PAD-X1", "H01", self.watermark - 10, 0.0, 5000.0, 0.0, 99.0, True),
            CrucibleTapRecord("PAD-X2", "H02", self.watermark - 20, float("nan"), 10.0, 685.0, 1.0, False),
            CrucibleTapRecord("FUT-X1", "H03", self.watermark + 5000, 1e8 + 50.0, 99.0, 700.0, 8.0, False),
        ]
        rep_clean = self.probe.run_five_mode_parity(clean, self.watermark, self.rule)
        rep_noisy = self.probe.run_five_mode_parity(noisy, self.watermark, self.rule)
        self.assertEqual(rep_clean.snapshots[0].merged_digest, rep_noisy.snapshots[0].merged_digest)
        self.assertEqual(rep_clean.snapshots[0].mean_grad, rep_noisy.snapshots[0].mean_grad)

    def test_high_baseline_1e9_dataset_maintains_five_mode_equivalence(self) -> None:
        records = generate_synthetic_taps(
            count=20,
            watermark_ms=self.watermark,
            seed=777,
            high_baseline=1e9,
            include_purge_pads=2,
            include_future=1,
        )
        report = self.probe.run_five_mode_parity(records, self.watermark, self.rule, micro_batch_size=3)
        self.assertTrue(report.passed)
        self.assertTrue(report.digests_identical)

    def test_empty_dataset_parity_returns_zero_state_cleanly(self) -> None:
        report = self.probe.run_five_mode_parity([], self.watermark, self.rule)
        self.assertTrue(report.passed)
        self.assertEqual(report.snapshots[0].active_count, 0)
        self.assertEqual(report.snapshots[0].mean_grad, (0.0, 0.0, 0.0))

    def test_streaming_memory_and_throughput_benchmark_is_linear(self) -> None:
        metrics = self.probe.run_memory_throughput_bench(total_items=240, batch_count=6, rule=self.rule)
        self.assertTrue(metrics.linear_memory_ok)
        self.assertGreater(metrics.items_per_sec, 0.0)
        self.assertGreater(metrics.peak_mem_bytes, 0)
        self.assertLessEqual(metrics.scaling_ratio, 6.0)

    def test_synthetic_generator_is_deterministic_per_seed(self) -> None:
        batch_a = generate_synthetic_taps(count=12, watermark_ms=self.watermark, seed=55)
        batch_b = generate_synthetic_taps(count=12, watermark_ms=self.watermark, seed=55)
        self.assertEqual(len(batch_a), len(batch_b))
        self.assertEqual([repr(r) for r in batch_a], [repr(r) for r in batch_b])


if __name__ == "__main__":
    unittest.main()
