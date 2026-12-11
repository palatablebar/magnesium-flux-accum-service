"""Data contracts for refining flux gradient accumulation and epoch-isolated state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_FLUX_WEIGHTS: tuple[float, float, float] = (1.0, 0.5, 0.25)


@dataclass(frozen=True)
class RefiningFluxState:
    """Mutable-by-replacement state of the refining flux dosing controller."""

    epoch_version: int
    activation_seq: int
    step_index: int
    flux_weights: tuple[float, float, float]
    momentum_grad: tuple[float, float, float]
    accumulated_samples: int
    isolated_resets: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize controller state to JSON-compatible dict."""
        return {
            "epoch_version": self.epoch_version,
            "activation_seq": self.activation_seq,
            "step_index": self.step_index,
            "flux_weights": list(self.flux_weights),
            "momentum_grad": list(self.momentum_grad),
            "accumulated_samples": self.accumulated_samples,
            "isolated_resets": self.isolated_resets,
        }


@dataclass(frozen=True)
class GradStepOutcome:
    """Diagnostic record emitted after applying a merged hearth summary."""

    state: RefiningFluxState
    raw_grad: tuple[float, float, float]
    clipped_grad: tuple[float, float, float]
    grad_norm: float
    was_clipped: bool
    epoch_isolated: bool
    effective_lr: float
    applied_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize gradient step outcome to JSON-compatible dict."""
        return {
            "epoch_version": self.state.epoch_version,
            "step_index": self.state.step_index,
            "raw_grad": list(self.raw_grad),
            "clipped_grad": list(self.clipped_grad),
            "grad_norm": self.grad_norm,
            "was_clipped": self.was_clipped,
            "epoch_isolated": self.epoch_isolated,
            "effective_lr": self.effective_lr,
            "applied_samples": self.applied_samples,
            "flux_weights": list(self.state.flux_weights),
            "momentum_grad": list(self.state.momentum_grad),
        }
