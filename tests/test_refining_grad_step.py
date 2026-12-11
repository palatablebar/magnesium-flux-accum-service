"""Dedicated unit tests for refining_grad_step."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from magnesium_flux_accum.hearth_shard_merge import MergedHearthSummary
from magnesium_flux_accum.refining_grad_step import (
    DEFAULT_FLUX_WEIGHTS,
    RefiningGradStepService,
    clip_gradient_vector,
)
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule


def _summary(
    epoch: int,
    grad: tuple[float, float, float],
    count: int = 8,
) -> MergedHearthSummary:
    return MergedHearthSummary(
        epoch_version=epoch,
        total_count=count,
        total_weight=Decimal(str(count)),
        mean_grad=grad,
        weighted_loss=0.12,
        hearth_accumulators={},
        merged_digest="abc123",
    )


class TestRefiningGradStep(unittest.TestCase):
    """Verify norm clipping, decay scheduling, zero-sample isolation, and epoch resets."""

    def setUp(self) -> None:
        self.svc = RefiningGradStepService()
        self.rule_v1 = SmeltEpochRule(
            epoch_version=1,
            flux_clip_norm=2.0,
            decay_factor=0.8,
            step_rate=0.1,
            activation_seq=1,
        )

    def test_gradient_clipping_bounds_large_norm_precisely(self) -> None:
        clipped, raw_norm, was_clipped = clip_gradient_vector((3.0, 4.0, 0.0), clip_norm=2.5)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, delta=1e-12)
        self.assertAlmostEqual(math.hypot(*clipped), 2.5, delta=1e-12)
        self.assertAlmostEqual(clipped[0], 1.5, delta=1e-12)
        self.assertAlmostEqual(clipped[1], 2.0, delta=1e-12)

    def test_non_finite_gradient_clamped_safely_to_zero(self) -> None:
        clipped, raw_norm, was_clipped = clip_gradient_vector((float("nan"), 1.0, 2.0), clip_norm=2.0)
        self.assertTrue(was_clipped)
        self.assertEqual(clipped, (0.0, 0.0, 0.0))
        self.assertEqual(raw_norm, 0.0)

    def test_epoch_switch_and_rollback_isolate_stale_momentum_and_weights(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        out1 = self.svc.apply_merged_summary(state, _summary(1, (1.0, -0.5, 0.25)), self.rule_v1)
        self.assertNotEqual(out1.state.flux_weights, DEFAULT_FLUX_WEIGHTS)
        self.assertEqual(out1.state.step_index, 1)

        rule_v2 = SmeltEpochRule(
            epoch_version=2,
            flux_clip_norm=1.5,
            decay_factor=0.7,
            step_rate=0.05,
            activation_seq=2,
        )
        out2 = self.svc.apply_merged_summary(out1.state, _summary(2, (0.4, 0.0, 0.0)), rule_v2)
        self.assertTrue(out2.epoch_isolated)
        self.assertEqual(out2.state.isolated_resets, 1)
        self.assertEqual(out2.state.step_index, 1)
        self.assertAlmostEqual(out2.state.flux_weights[0], DEFAULT_FLUX_WEIGHTS[0] - 0.05 * 0.4, delta=1e-12)

        rule_v1_rollback = SmeltEpochRule(
            epoch_version=1,
            flux_clip_norm=2.0,
            decay_factor=0.8,
            step_rate=0.1,
            activation_seq=3,
        )
        reset_state, isolated = self.svc.isolate_if_epoch_changed(out2.state, rule_v1_rollback)
        self.assertTrue(isolated)
        self.assertEqual(reset_state.momentum_grad, (0.0, 0.0, 0.0))
        self.assertEqual(reset_state.flux_weights, DEFAULT_FLUX_WEIGHTS)

    def test_mismatched_summary_epoch_raises_value_error(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        with self.assertRaises(ValueError):
            self.svc.apply_merged_summary(state, _summary(2, (0.1, 0.1, 0.1)), self.rule_v1)

    def test_empty_summary_does_not_mutate_weights_or_step_index(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        out1 = self.svc.apply_merged_summary(state, _summary(1, (0.5, 0.2, -0.1)), self.rule_v1)
        out_empty = self.svc.apply_merged_summary(out1.state, _summary(1, (0.0, 0.0, 0.0), count=0), self.rule_v1)
        self.assertEqual(out_empty.state, out1.state)
        self.assertEqual(out_empty.applied_samples, 0)

    def test_decay_schedule_reduces_effective_lr_monotonically(self) -> None:
        lr0 = self.svc.scheduled_step_rate(self.rule_v1, 0)
        lr1 = self.svc.scheduled_step_rate(self.rule_v1, 1)
        lr5 = self.svc.scheduled_step_rate(self.rule_v1, 5)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr5)

    def test_momentum_blends_across_consecutive_steps(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        out1 = self.svc.apply_merged_summary(state, _summary(1, (1.0, 0.0, 0.0)), self.rule_v1)
        out2 = self.svc.apply_merged_summary(out1.state, _summary(1, (0.0, 1.0, 0.0)), self.rule_v1)
        self.assertAlmostEqual(out2.state.momentum_grad[0], 0.8, delta=1e-12)
        self.assertAlmostEqual(out2.state.momentum_grad[1], 0.2, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
