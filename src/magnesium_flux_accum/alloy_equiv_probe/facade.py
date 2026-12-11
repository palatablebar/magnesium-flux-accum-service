"""Public facade for five-mode numerical parity checks and O(N) streaming benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from magnesium_flux_accum.crucible_tap_intake import CrucibleTapIntakeService, CrucibleTapRecord
from magnesium_flux_accum.dross_assay_scaler import AssayScalerStats, DrossAssayScalerService
from magnesium_flux_accum.hearth_shard_merge import HearthShardAccumulator, HearthShardMergeService
from magnesium_flux_accum.oxide_burst_gate import OxideBurstGateService
from magnesium_flux_accum.refining_grad_step import RefiningGradStepService
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule

from .dto import BenchMetricsReport, FiveModeParityReport, ModeExecutionSnapshot


def generate_synthetic_taps(
    count: int = 48,
    watermark_ms: int = 1_700_010_000_000,
    seed: int = 9910,
    high_baseline: float = 1e8,
    include_purge_pads: int = 4,
    include_future: int = 2,
    include_oxide_burst: bool = True,
) -> list[CrucibleTapRecord]:
    """Generate deterministic synthetic magnesium holding-furnace refining tap samples."""
    rng = random.Random(seed)
    hearths = ("H01", "H02", "H03", "H04")
    records: list[CrucibleTapRecord] = []

    for idx in range(count):
        hearth = hearths[idx % len(hearths)]
        oxide_ppm = 78.5 if (include_oxide_burst and hearth == "H04" and idx == count - 1) else 18.0 + rng.uniform(-4.5, 9.5)
        records.append(
            CrucibleTapRecord(
                tap_id=f"TAP-{idx:05d}",
                hearth_id=hearth,
                sample_ts_ms=watermark_ms - (count - idx) * 1000,
                flux_ratio_ppm=high_baseline + 12.0 + rng.uniform(-0.85, 0.85) + (idx % 5) * 0.12,
                oxide_ppm=oxide_ppm,
                bath_temp_c=1e7 + 685.0 + rng.uniform(-3.2, 3.2),
                target_dross_delta=rng.uniform(-0.6, 0.6),
                is_purge_pad=False,
            )
        )

    for p_idx in range(include_purge_pads):
        records.append(
            CrucibleTapRecord(
                f"PAD-{p_idx:03d}", hearths[p_idx % 4], watermark_ms - 500 - p_idx,
                0.0 if p_idx % 2 == 0 else float("nan"), 9999.0, 0.0, 50.0, True,
            )
        )
    for f_idx in range(include_future):
        records.append(
            CrucibleTapRecord(
                f"FUT-{f_idx:03d}", "H02", watermark_ms + 5000 + f_idx * 1000,
                high_baseline + 42.0, 120.0, 1e7 + 710.0, 9.5, False,
            )
        )
    return records


class AlloyEquivProbeService:
    """Runs multi-topology numerical alignment checks and bounded-memory benchmarks."""

    def __init__(self) -> None:
        self._intake = CrucibleTapIntakeService()
        self._scaler = DrossAssayScalerService()
        self._gate = OxideBurstGateService()
        self._merge = HearthShardMergeService()
        self._grad = RefiningGradStepService()

    def _run_chunks(
        self,
        mode_name: str,
        chunks: Sequence[Sequence[CrucibleTapRecord]],
        watermark_ms: int,
        rule: SmeltEpochRule,
    ) -> ModeExecutionSnapshot:
        """Execute intake, moment merge, oxide gating, shard merge, and gradient step over chunks."""
        filtered_chunks: list[tuple[CrucibleTapRecord, ...]] = []
        merged_stats: AssayScalerStats | None = None
        for chunk in chunks:
            intake_res = self._intake.ingest_batch(chunk, watermark_ms)
            if not intake_res.active_records:
                continue
            filtered_chunks.append(intake_res.active_records)
            chunk_stats = self._scaler.fit_stats(intake_res.active_records)
            merged_stats = chunk_stats if merged_stats is None else self._scaler.merge_stats(merged_stats, chunk_stats)

        if merged_stats is None:
            merged_stats = self._scaler.fit_stats(())

        shard_maps: list[dict[str, HearthShardAccumulator]] = []
        for active_chunk in filtered_chunks:
            scaled = self._scaler.transform_records(active_chunk, merged_stats)
            verdict = self._gate.evaluate_batch(active_chunk, rule)
            shard_maps.append(self._merge.build_hearth_accumulators(scaled, verdict, exclude_isolated=False))

        merged_accs = self._merge.merge_shard_maps(shard_maps, epoch_version=rule.epoch_version)
        summary = self._merge.summarize(merged_accs, epoch_version=rule.epoch_version)
        outcome = self._grad.apply_merged_summary(self._grad.initial_state(rule), summary, rule)
        return ModeExecutionSnapshot(
            mode_name, summary.total_count, merged_stats.means, merged_stats.stds,
            summary.mean_grad, outcome.state.flux_weights, summary.merged_digest,
        )

    def run_five_mode_parity(
        self,
        records: Sequence[CrucibleTapRecord],
        watermark_ms: int,
        rule: SmeltEpochRule,
        micro_batch_size: int = 5,
        tolerance: float = 1e-12,
        shuffle_seed: int = 42,
    ) -> FiveModeParityReport:
        """Compare full, single, micro-batch, shuffled, and hearth-sharded pipelines."""
        full_snap = self._run_chunks("full_batch", [records], watermark_ms, rule)
        single_snap = self._run_chunks("single_record", [(r,) for r in records], watermark_ms, rule)
        micro_snap = self._run_chunks(
            "micro_batch", self._intake.slice_micro_batches(records, micro_batch_size), watermark_ms, rule
        )

        shuffled = list(records)
        random.Random(shuffle_seed).shuffle(shuffled)
        shuffled_snap = self._run_chunks("shuffled_order", [shuffled], watermark_ms, rule)

        active_all = self._intake.ingest_batch(records, watermark_ms).active_records
        hearth_buckets = self._intake.partition_by_hearth(active_all)
        sharded_chunks = [hearth_buckets[h] for h in reversed(sorted(hearth_buckets.keys()))]
        sharded_snap = self._run_chunks("hearth_sharded", sharded_chunks, watermark_ms, rule)

        snapshots = (full_snap, single_snap, micro_snap, shuffled_snap, sharded_snap)
        max_grad = max(self._grad.max_vector_delta(full_snap.mean_grad, s.mean_grad) for s in snapshots[1:])
        max_weight = max(self._grad.max_vector_delta(full_snap.flux_weights, s.flux_weights) for s in snapshots[1:])
        max_mean = max(self._grad.max_vector_delta(full_snap.means, s.means) for s in snapshots[1:])
        digests_ok = all(s.merged_digest == full_snap.merged_digest for s in snapshots[1:])
        passed = max_grad <= tolerance and max_weight <= tolerance and max_mean <= tolerance and digests_ok
        return FiveModeParityReport(passed, tolerance, max_grad, max_weight, max_mean, digests_ok, snapshots)

    def _measure_streaming_peak(
        self, total_items: int, batch_count: int, rule: SmeltEpochRule
    ) -> tuple[float, float, int]:
        """Measure elapsed time, P95 batch latency, and tracemalloc peak memory."""
        batch_size = max(1, math.ceil(total_items / max(1, batch_count)))
        watermark_ms = 1_700_050_000_000
        latencies_ms: list[float] = []

        tracemalloc.start()
        t_start = time.perf_counter()
        running_accs: dict[str, HearthShardAccumulator] = {}
        state = self._grad.initial_state(rule)

        produced = 0
        for b_idx in range(batch_count):
            cur_n = min(batch_size, total_items - produced)
            if cur_n <= 0:
                break
            produced += cur_n
            t0 = time.perf_counter()
            wm = watermark_ms + b_idx * 1000
            chunk = generate_synthetic_taps(cur_n, wm, 9910 + b_idx, 1e8, 1, 0, False)
            intake = self._intake.ingest_batch(chunk, wm)
            _, scaled = self._scaler.fit_transform(intake.active_records)
            verdict = self._gate.evaluate_batch(intake.active_records, rule)
            shard_map = self._merge.build_hearth_accumulators(scaled, verdict)
            running_accs = self._merge.merge_shard_maps([running_accs, shard_map], rule.epoch_version)
            summary = self._merge.summarize(running_accs, rule.epoch_version)
            state = self._grad.apply_merged_summary(state, summary, rule).state
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p95_ms = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))] if latencies_ms else 0.0
        return elapsed, p95_ms, peak_bytes

    def run_memory_throughput_bench(
        self, total_items: int = 400, batch_count: int = 8, rule: SmeltEpochRule | None = None
    ) -> BenchMetricsReport:
        """Verify linear O(N) streaming memory scaling and capture throughput metrics."""
        active_rule = rule or SmeltEpochRule(epoch_version=1)
        small_n = max(40, total_items // 4)
        _, _, small_peak = self._measure_streaming_peak(small_n, max(2, batch_count // 2), active_rule)
        elapsed, p95_ms, large_peak = self._measure_streaming_peak(total_items, batch_count, active_rule)
        scaling_ratio = large_peak / max(1, small_peak)
        return BenchMetricsReport(
            total_items, batch_count, elapsed, total_items / elapsed, p95_ms,
            large_peak, large_peak / max(1, total_items), small_peak, large_peak,
            scaling_ratio, scaling_ratio <= 6.0,
        )
