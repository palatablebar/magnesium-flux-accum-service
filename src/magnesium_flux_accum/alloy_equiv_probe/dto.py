"""Data contracts for five-mode equivalence verification and memory/latency benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    """Numerical output captured from one execution topology (single, micro, full, etc.)."""

    mode_name: str
    active_count: int
    means: tuple[float, float, float]
    stds: tuple[float, float, float]
    mean_grad: tuple[float, float, float]
    flux_weights: tuple[float, float, float]
    merged_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode snapshot into JSON-compatible primitives."""
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "means": list(self.means),
            "stds": list(self.stds),
            "mean_grad": list(self.mean_grad),
            "flux_weights": list(self.flux_weights),
            "merged_digest": self.merged_digest,
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Cross-topology equivalence summary against the full-batch reference."""

    passed: bool
    tolerance: float
    max_grad_delta: float
    max_weight_delta: float
    max_mean_delta: float
    digests_identical: bool
    snapshots: tuple[ModeExecutionSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to JSON-compatible primitives."""
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_grad_delta": self.max_grad_delta,
            "max_weight_delta": self.max_weight_delta,
            "max_mean_delta": self.max_mean_delta,
            "digests_identical": self.digests_identical,
            "modes_checked": [s.mode_name for s in self.snapshots],
            "reference_digest": self.snapshots[0].merged_digest if self.snapshots else "",
        }


@dataclass(frozen=True)
class BenchMetricsReport:
    """Throughput, latency, and tracemalloc O(N) memory profile."""

    total_items: int
    batch_count: int
    elapsed_sec: float
    items_per_sec: float
    p95_batch_ms: float
    peak_mem_bytes: int
    bytes_per_item: float
    small_peak_bytes: int
    large_peak_bytes: int
    scaling_ratio: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics into JSON-compatible primitives."""
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_mem_bytes": self.peak_mem_bytes,
            "bytes_per_item": round(self.bytes_per_item, 2),
            "small_peak_bytes": self.small_peak_bytes,
            "large_peak_bytes": self.large_peak_bytes,
            "scaling_ratio": round(self.scaling_ratio, 3),
            "linear_memory_ok": self.linear_memory_ok,
        }
