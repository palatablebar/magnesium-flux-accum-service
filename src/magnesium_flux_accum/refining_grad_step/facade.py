"""Public facade for norm-clipped refining flux gradient updates and epoch isolation."""

from __future__ import annotations

import math

from magnesium_flux_accum.hearth_shard_merge.dto import MergedHearthSummary
from magnesium_flux_accum.smelt_epoch_db.dto import SmeltEpochRule

from .dto import DEFAULT_FLUX_WEIGHTS, GradStepOutcome, RefiningFluxState


def clip_gradient_vector(
    grad: tuple[float, float, float],
    clip_norm: float,
) -> tuple[tuple[float, float, float], float, bool]:
    """Scale a 3D gradient vector smoothly when its Euclidean norm exceeds clip_norm."""
    if clip_norm <= 0.0 or not math.isfinite(clip_norm):
        raise ValueError("clip_norm must be a positive finite number")
    for comp in grad:
        if not math.isfinite(comp):
            return ((0.0, 0.0, 0.0), 0.0, True)
    norm = math.hypot(grad[0], grad[1], grad[2])
    if norm <= clip_norm or norm == 0.0:
        return (grad, norm, False)
    scale = clip_norm / norm
    clipped = (grad[0] * scale, grad[1] * scale, grad[2] * scale)
    return (clipped, norm, True)


class RefiningGradStepService:
    """Applies clipped, decayed flux gradient steps with strict cross-epoch isolation."""

    def initial_state(
        self,
        rule: SmeltEpochRule,
        base_weights: tuple[float, float, float] = DEFAULT_FLUX_WEIGHTS,
    ) -> RefiningFluxState:
        """Create a fresh refining flux controller state bound to an epoch rule."""
        return RefiningFluxState(
            epoch_version=rule.epoch_version,
            activation_seq=rule.activation_seq,
            step_index=0,
            flux_weights=base_weights,
            momentum_grad=(0.0, 0.0, 0.0),
            accumulated_samples=0,
            isolated_resets=0,
        )

    def isolate_if_epoch_changed(
        self,
        state: RefiningFluxState,
        rule: SmeltEpochRule,
        base_weights: tuple[float, float, float] = DEFAULT_FLUX_WEIGHTS,
    ) -> tuple[RefiningFluxState, bool]:
        """Reset stale momentum and weights whenever rule epoch or activation changes."""
        if state.epoch_version == rule.epoch_version and state.activation_seq == rule.activation_seq:
            return (state, False)
        reset_state = RefiningFluxState(
            epoch_version=rule.epoch_version,
            activation_seq=rule.activation_seq,
            step_index=0,
            flux_weights=base_weights,
            momentum_grad=(0.0, 0.0, 0.0),
            accumulated_samples=0,
            isolated_resets=state.isolated_resets + 1,
        )
        return (reset_state, True)

    def scheduled_step_rate(self, rule: SmeltEpochRule, step_index: int) -> float:
        """Compute deterministic inverse-time step rate decay for step_index."""
        if step_index < 0:
            raise ValueError("step_index must be non-negative")
        return rule.step_rate / (1.0 + 0.05 * float(step_index))

    def apply_merged_summary(
        self,
        state: RefiningFluxState,
        summary: MergedHearthSummary,
        rule: SmeltEpochRule,
        effective_decay_scale: float = 1.0,
    ) -> GradStepOutcome:
        """Apply one merged hearth gradient summary with norm clipping and epoch guard."""
        if summary.epoch_version != rule.epoch_version:
            raise ValueError(
                f"Merged summary epoch {summary.epoch_version} does not match active rule {rule.epoch_version}"
            )
        if not (0.0 <= effective_decay_scale <= 1.0):
            raise ValueError("effective_decay_scale must lie in [0.0, 1.0]")

        working_state, epoch_isolated = self.isolate_if_epoch_changed(state, rule)
        if summary.total_count <= 0:
            return GradStepOutcome(
                state=working_state,
                raw_grad=(0.0, 0.0, 0.0),
                clipped_grad=(0.0, 0.0, 0.0),
                grad_norm=0.0,
                was_clipped=False,
                epoch_isolated=epoch_isolated,
                effective_lr=0.0,
                applied_samples=0,
            )

        raw_grad = summary.mean_grad
        clipped, norm, was_clipped = clip_gradient_vector(raw_grad, rule.flux_clip_norm)
        eff_decay = max(0.0, min(1.0, rule.decay_factor * effective_decay_scale))
        if working_state.step_index == 0:
            new_momentum = clipped
        else:
            prev = working_state.momentum_grad
            new_momentum = (
                eff_decay * prev[0] + (1.0 - eff_decay) * clipped[0],
                eff_decay * prev[1] + (1.0 - eff_decay) * clipped[1],
                eff_decay * prev[2] + (1.0 - eff_decay) * clipped[2],
            )

        effective_lr = self.scheduled_step_rate(rule, working_state.step_index)
        old_w = working_state.flux_weights
        new_weights = (
            old_w[0] - effective_lr * new_momentum[0],
            old_w[1] - effective_lr * new_momentum[1],
            old_w[2] - effective_lr * new_momentum[2],
        )
        next_state = RefiningFluxState(
            epoch_version=rule.epoch_version,
            activation_seq=rule.activation_seq,
            step_index=working_state.step_index + 1,
            flux_weights=new_weights,
            momentum_grad=new_momentum,
            accumulated_samples=working_state.accumulated_samples + summary.total_count,
            isolated_resets=working_state.isolated_resets,
        )
        return GradStepOutcome(
            state=next_state,
            raw_grad=raw_grad,
            clipped_grad=clipped,
            grad_norm=norm,
            was_clipped=was_clipped,
            epoch_isolated=epoch_isolated,
            effective_lr=effective_lr,
            applied_samples=summary.total_count,
        )

    def max_vector_delta(
        self,
        left: tuple[float, float, float],
        right: tuple[float, float, float],
    ) -> float:
        """Compute maximum element-wise absolute difference between two 3D vectors."""
        return max(abs(a - b) for a, b in zip(left, right))
