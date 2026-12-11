"""Dedicated unit tests for dross_assay_scaler."""

from __future__ import annotations

import math
import unittest

from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.dross_assay_scaler import (
    DrossAssayScalerService,
    merge_channel_moments,
)


def _tap(
    tap_id: str,
    flux: float,
    oxide: float = 20.0,
    temp: float = 685.0,
    purge: bool = False,
) -> CrucibleTapRecord:
    return CrucibleTapRecord(
        tap_id=tap_id,
        hearth_id="H01",
        sample_ts_ms=1000,
        flux_ratio_ppm=flux,
        oxide_ppm=oxide,
        bath_temp_c=temp,
        target_dross_delta=-0.2,
        is_purge_pad=purge,
    )


class TestDrossAssayScaler(unittest.TestCase):
    """Verify high-baseline cancellation safety, zero-variance guard, and moment merging."""

    def setUp(self) -> None:
        self.svc = DrossAssayScalerService()

    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 1e9
        records = [
            _tap("T1", base + 0.1, oxide=1e8 + 1.0, temp=1e7 + 0.5),
            _tap("T2", base + 0.2, oxide=1e8 + 2.0, temp=1e7 + 1.5),
            _tap("T3", base + 0.3, oxide=1e8 + 3.0, temp=1e7 + 2.5),
        ]
        stats, scaled = self.svc.fit_transform(records)
        expected_std_flux = math.sqrt(((0.1**2) + 0.0 + (0.1**2)) / 3.0)
        self.assertAlmostEqual(stats.stds[0], expected_std_flux, delta=1e-12)
        self.assertFalse(stats.zero_variance_flags[0])
        self.assertAlmostEqual(scaled[0].features[0], -math.sqrt(1.5), delta=1e-11)
        self.assertAlmostEqual(scaled[1].features[0], 0.0, delta=1e-11)
        self.assertAlmostEqual(scaled[2].features[0], math.sqrt(1.5), delta=1e-11)

    def test_zero_variance_constant_channel_returns_neutral_zero(self) -> None:
        records = [
            _tap("T1", 1e8 + 5.0, oxide=22.0, temp=685.0),
            _tap("T2", 1e8 + 5.0, oxide=22.0, temp=685.0),
            _tap("T3", 1e8 + 5.0, oxide=22.0, temp=685.0),
        ]
        stats, scaled = self.svc.fit_transform(records)
        self.assertEqual(stats.zero_variance_flags, (True, True, True))
        self.assertEqual(stats.stds, (0.0, 0.0, 0.0))
        for feat in scaled:
            self.assertEqual(feat.features, (0.0, 0.0, 0.0))

    def test_empty_and_all_masked_batch_handled_safely(self) -> None:
        stats_empty, scaled_empty = self.svc.fit_transform([])
        self.assertEqual(stats_empty.sample_count, 0)
        self.assertEqual(scaled_empty, ())

        pads = [_tap("P1", 999.0, purge=True), _tap("P2", float("nan"), purge=False)]
        stats_pad, scaled_pad = self.svc.fit_transform(pads)
        self.assertEqual(stats_pad.sample_count, 0)
        self.assertEqual(stats_pad.means, (0.0, 0.0, 0.0))

    def test_merge_stats_matches_full_batch_across_high_baseline_splits(self) -> None:
        base = 1e9
        records = [
            _tap(f"T{i}", base + i * 0.07, oxide=1e8 + i * 0.3, temp=1e7 + i * 0.11)
            for i in range(12)
        ]
        full_stats = self.svc.fit_stats(records)
        left_stats = self.svc.fit_stats(records[:5])
        right_stats = self.svc.fit_stats(records[5:])
        merged = self.svc.merge_stats(right_stats, left_stats)

        self.assertEqual(merged.sample_count, full_stats.sample_count)
        for idx in range(3):
            self.assertAlmostEqual(merged.means[idx], full_stats.means[idx], delta=1e-12)
            self.assertAlmostEqual(merged.stds[idx], full_stats.stds[idx], delta=1e-12)

    def test_single_record_batch_triggers_zero_variance_flag(self) -> None:
        stats, scaled = self.svc.fit_transform([_tap("T1", 1e8 + 1.25)])
        self.assertEqual(stats.sample_count, 1)
        self.assertEqual(stats.zero_variance_flags, (True, True, True))
        self.assertEqual(scaled[0].features, (0.0, 0.0, 0.0))

    def test_purge_pad_rows_excluded_from_fit_and_transform(self) -> None:
        clean = [_tap("T1", 10.0), _tap("T2", 20.0)]
        mixed = clean + [_tap("P1", 1e12, oxide=1e9, temp=1e9, purge=True)]
        s_clean, f_clean = self.svc.fit_transform(clean)
        s_mixed, f_mixed = self.svc.fit_transform(mixed)
        self.assertEqual(s_clean.means, s_mixed.means)
        self.assertEqual(s_clean.stds, s_mixed.stds)
        self.assertEqual(f_clean, f_mixed)

    def test_merge_channel_moments_identity_element(self) -> None:
        stats = self.svc.fit_stats([_tap("T1", 12.0), _tap("T2", 18.0)])
        empty = self.svc.fit_stats([]).flux_moments
        self.assertEqual(merge_channel_moments(empty, stats.flux_moments), stats.flux_moments)
        self.assertEqual(merge_channel_moments(stats.flux_moments, empty), stats.flux_moments)


if __name__ == "__main__":
    unittest.main()
