"""Dedicated unit tests for hearth_shard_merge."""

from __future__ import annotations

import unittest

from magnesium_flux_accum.dross_assay_scaler import ScaledTapFeature
from magnesium_flux_accum.hearth_shard_merge import (
    EpochMismatchError,
    HearthShardMergeService,
)
from magnesium_flux_accum.oxide_burst_gate import OxideGateVerdict


def _feat(tap_id: str, hearth: str, vec: tuple[float, float, float], target: float) -> ScaledTapFeature:
    return ScaledTapFeature(
        tap_id=tap_id,
        hearth_id=hearth,
        sample_ts_ms=1000,
        features=vec,
        target_dross_delta=target,
        raw_oxide_ppm=20.0,
    )


def _verdict(epoch: int, weights: dict[str, float], isolated: tuple[str, ...] = ()) -> OxideGateVerdict:
    return OxideGateVerdict(
        epoch_version=epoch,
        oxide_alert_ceiling=45.0,
        burst_detected=bool(isolated),
        max_oxide_ppm=25.0,
        sample_weights=weights,
        hearth_attention_weights={},
        hearth_statuses=(),
        isolated_hearths=isolated,
    )


class TestHearthShardMerge(unittest.TestCase):
    """Verify 24-digit Decimal order-invariant merging, epoch guards, and exact retraction."""

    def setUp(self) -> None:
        self.svc = HearthShardMergeService()

    def test_single_micro_full_and_reversed_order_produce_exact_digest(self) -> None:
        feats = [
            _feat("T1", "H01", (0.31, -0.42, 0.17), -0.35),
            _feat("T2", "H01", (-0.88, 0.51, -0.23), 0.44),
            _feat("T3", "H02", (1.12, 0.19, -0.77), -0.18),
            _feat("T4", "H02", (-0.45, -0.63, 0.91), 0.29),
        ]
        verdict = _verdict(1, {"T1": 0.91, "T2": 0.77, "T3": 0.84, "T4": 0.62})

        full_map = self.svc.build_hearth_accumulators(feats, verdict)
        full_sum = self.svc.summarize(full_map, epoch_version=1)

        single_maps = [self.svc.build_hearth_accumulators([f], verdict) for f in reversed(feats)]
        merged_single = self.svc.merge_shard_maps(single_maps, epoch_version=1)
        single_sum = self.svc.summarize(merged_single, epoch_version=1)

        self.assertEqual(full_sum.merged_digest, single_sum.merged_digest)
        self.assertEqual(full_sum.mean_grad, single_sum.mean_grad)
        self.assertEqual(full_sum.weighted_loss, single_sum.weighted_loss)

    def test_late_shard_retraction_is_bit_exact_and_idempotent(self) -> None:
        feats_a = [_feat("T1", "H01", (0.5, -0.2, 0.1), -0.4)]
        feats_b = [_feat("T2", "H01", (-0.9, 0.8, -0.3), 0.7)]
        verdict = _verdict(1, {"T1": 0.95, "T2": 0.65})

        acc_a = self.svc.build_hearth_accumulators(feats_a, verdict)["H01"]
        acc_b = self.svc.build_hearth_accumulators(feats_b, verdict)["H01"]
        combined = self.svc.merge_accumulators(acc_a, acc_b)

        receipt1 = self.svc.retract_shard("late-shard-01", combined, acc_b)
        self.assertTrue(receipt1.applied)
        self.assertEqual(receipt1.updated_accumulator, acc_a)
        self.assertEqual(receipt1.updated_accumulator.digest, acc_a.digest)

        receipt2 = self.svc.retract_shard("late-shard-01", receipt1.updated_accumulator, acc_b)
        self.assertFalse(receipt2.applied)
        self.assertEqual(receipt2.updated_accumulator, acc_a)

    def test_retracting_all_samples_resets_to_exact_empty_accumulator(self) -> None:
        feats = [_feat("T1", "H03", (0.2, 0.3, 0.4), -0.5)]
        verdict = _verdict(1, {"T1": 0.8})
        acc = self.svc.build_hearth_accumulators(feats, verdict)["H03"]
        receipt = self.svc.retract_shard("full-retract", acc, acc)
        self.assertTrue(receipt.applied)
        self.assertEqual(receipt.remaining_samples, 0)
        self.assertEqual(receipt.updated_accumulator.mean_grad(), (0.0, 0.0, 0.0))

    def test_cross_epoch_merge_and_retract_raise_epoch_mismatch(self) -> None:
        f = [_feat("T1", "H01", (0.1, 0.2, 0.3), -0.2)]
        acc_v1 = self.svc.build_hearth_accumulators(f, _verdict(1, {"T1": 0.9}))["H01"]
        acc_v2 = self.svc.build_hearth_accumulators(f, _verdict(2, {"T1": 0.9}))["H01"]

        with self.assertRaises(EpochMismatchError):
            self.svc.merge_accumulators(acc_v1, acc_v2)
        with self.assertRaises(EpochMismatchError):
            self.svc.retract_shard("bad-epoch", acc_v1, acc_v2)

    def test_exclude_isolated_hearths_drops_quarantined_hearth(self) -> None:
        feats = [
            _feat("T1", "H01", (0.4, 0.1, -0.2), -0.3),
            _feat("T2", "H04", (0.9, -0.7, 0.5), 0.8),
        ]
        verdict = _verdict(1, {"T1": 0.9, "T2": 0.1}, isolated=("H04",))
        accs = self.svc.build_hearth_accumulators(feats, verdict, exclude_isolated=True)
        self.assertEqual(list(accs.keys()), ["H01"])

    def test_zero_weight_samples_ignored_during_accumulation(self) -> None:
        feats = [
            _feat("T1", "H01", (0.5, 0.5, 0.5), -0.2),
            _feat("P1", "H01", (99.0, 99.0, 99.0), 99.0),
        ]
        verdict = _verdict(1, {"T1": 0.8, "P1": 0.0})
        accs = self.svc.build_hearth_accumulators(feats, verdict)
        self.assertEqual(accs["H01"].sample_count, 1)

    def test_empty_summary_returns_zero_gradient_and_loss(self) -> None:
        summary = self.svc.summarize({}, epoch_version=1)
        self.assertEqual(summary.total_count, 0)
        self.assertEqual(summary.mean_grad, (0.0, 0.0, 0.0))
        self.assertEqual(summary.weighted_loss, 0.0)


if __name__ == "__main__":
    unittest.main()
