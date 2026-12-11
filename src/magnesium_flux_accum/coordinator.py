"""Top-level pipeline coordinator propagating epoch state across all 7 domain modules."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Sequence

from .alloy_equiv_probe import AlloyEquivProbeService, generate_synthetic_taps
from .crucible_tap_intake import CrucibleTapIntakeService, CrucibleTapRecord
from .dross_assay_scaler import DrossAssayScalerService
from .hearth_shard_merge import HearthShardAccumulator, HearthShardMergeService
from .oxide_burst_gate import OxideBurstGateService
from .refining_grad_step import RefiningFluxState, RefiningGradStepService
from .smelt_epoch_db import SmeltEpochDbService, SmeltEpochRule

_MAX_RETRACTABLE_HISTORY = 128


class SmeltingCoordinator:
    """Thread-safe orchestrator for magnesium refining tap alignment and epoch lifecycle."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self.db = SmeltEpochDbService(db_path=db_path)
        self.intake = CrucibleTapIntakeService()
        self.scaler = DrossAssayScalerService()
        self.gate = OxideBurstGateService()
        self.merge = HearthShardMergeService()
        self.grad = RefiningGradStepService()
        self.probe = AlloyEquivProbeService()

        active_rule = self.db.get_active_rule()
        self._grad_state: RefiningFluxState = self.grad.initial_state(active_rule)
        self._hearth_accs: dict[str, HearthShardAccumulator] = {}
        self._commit_shards: OrderedDict[str, dict[str, HearthShardAccumulator]] = OrderedDict()
        self._latest_watermark_ms: int = 0
        self._last_isolated_hearths: tuple[str, ...] = ()
        self._last_digest: str = ""

    def _sync_epoch_isolation(self, active_rule: SmeltEpochRule) -> bool:
        isolated_state, changed = self.grad.isolate_if_epoch_changed(self._grad_state, active_rule)
        if changed:
            self._grad_state = isolated_state
            self._hearth_accs = {}
            self._commit_shards.clear()
            self._last_isolated_hearths = ()
            self._last_digest = ""
        return changed

    def submit_tap_batch(
        self,
        commit_key: str,
        records: Sequence[CrucibleTapRecord],
        watermark_ms: int,
        exclude_isolated: bool = False,
    ) -> dict[str, Any]:
        """Ingest, scale, gate, reduce, step, and checkpoint one batch idempotently."""
        with self._lock:
            existing = self.db.get_commit(commit_key)
            if existing is not None:
                replayed = dict(existing.response_payload)
                replayed["idempotent_replay"] = True
                return replayed

            active_rule = self.db.get_active_rule()
            self._sync_epoch_isolation(active_rule)

            intake_res = self.intake.ingest_batch(records, watermark_ms)
            stats, scaled = self.scaler.fit_transform(intake_res.active_records)
            verdict = self.gate.evaluate_batch(intake_res.active_records, active_rule)
            batch_shards = self.merge.build_hearth_accumulators(
                scaled, verdict, exclude_isolated=exclude_isolated
            )

            self._hearth_accs = self.merge.merge_shard_maps(
                [self._hearth_accs, batch_shards],
                epoch_version=active_rule.epoch_version,
            )
            summary = self.merge.summarize(self._hearth_accs, epoch_version=active_rule.epoch_version)
            step_outcome = self.grad.apply_merged_summary(
                state=self._grad_state,
                summary=summary,
                rule=active_rule,
                effective_decay_scale=verdict.adaptive_decay_hint,
            )
            self._grad_state = step_outcome.state
            self._latest_watermark_ms = max(self._latest_watermark_ms, watermark_ms)
            self._last_isolated_hearths = verdict.isolated_hearths
            self._last_digest = summary.merged_digest

            self._commit_shards[commit_key] = batch_shards
            while len(self._commit_shards) > _MAX_RETRACTABLE_HISTORY:
                self._commit_shards.popitem(last=False)

            for hearth_id, acc in sorted(batch_shards.items()):
                self.db.save_hearth_snapshot(
                    epoch_version=active_rule.epoch_version,
                    hearth_id=hearth_id,
                    sample_count=acc.sample_count,
                    grad_vector=acc.mean_grad(),
                    digest=acc.digest,
                )

            payload: dict[str, Any] = {
                "commit_key": commit_key,
                "idempotent_replay": False,
                "epoch_version": active_rule.epoch_version,
                "watermark_ms": watermark_ms,
                "active_count": len(intake_res.active_records),
                "masked_count": len(intake_res.masked_records),
                "future_quarantined_count": len(intake_res.future_quarantined),
                "isolated_hearths": list(verdict.isolated_hearths),
                "burst_detected": verdict.burst_detected,
                "scaler_stats": stats.to_dict(),
                "grad_vector": list(summary.mean_grad),
                "flux_weights": list(step_outcome.state.flux_weights),
                "was_clipped": step_outcome.was_clipped,
                "merged_digest": summary.merged_digest,
                "intake_digest": intake_res.intake_digest,
            }
            self.db.commit_batch(
                commit_key=commit_key,
                epoch_version=active_rule.epoch_version,
                watermark_ms=watermark_ms,
                active_count=len(intake_res.active_records),
                digest=summary.merged_digest,
                response_payload=payload,
            )
            return payload

    def retract_committed_batch(
        self,
        commit_key: str,
        reason: str = "late_shard_retract",
    ) -> dict[str, Any]:
        """Idempotently retract a previously committed batch from active hearth accumulators."""
        with self._lock:
            active_rule = self.db.get_active_rule()
            shards = self._commit_shards.get(commit_key)
            if not shards:
                marked = self.db.record_retraction(commit_key, reason=reason)
                return {
                    "commit_key": commit_key,
                    "retracted": marked,
                    "retracted_samples": 0,
                    "epoch_version": active_rule.epoch_version,
                    "merged_digest": self._last_digest,
                }

            retracted_total = 0
            any_applied = False
            for hearth_id, shard_acc in sorted(shards.items()):
                base_acc = self._hearth_accs.get(hearth_id)
                if base_acc is None or base_acc.epoch_version != shard_acc.epoch_version:
                    continue
                receipt = self.merge.retract_shard(
                    shard_id=f"{commit_key}:{hearth_id}",
                    base=base_acc,
                    late_shard=shard_acc,
                )
                if receipt.applied:
                    any_applied = True
                    retracted_total += receipt.retracted_samples
                    self._hearth_accs[hearth_id] = receipt.updated_accumulator

            self.db.record_retraction(commit_key, reason=reason)
            summary = self.merge.summarize(self._hearth_accs, epoch_version=active_rule.epoch_version)
            self._last_digest = summary.merged_digest
            return {
                "commit_key": commit_key,
                "retracted": any_applied,
                "retracted_samples": retracted_total,
                "epoch_version": active_rule.epoch_version,
                "remaining_samples": summary.total_count,
                "merged_digest": summary.merged_digest,
            }

    def publish_epoch(
        self,
        expected_version: int,
        flux_clip_norm: float,
        oxide_alert_ceiling: float,
        decay_factor: float,
        step_rate: float,
        weight_temp: float = 10.0,
        reason: str = "recipe_update",
    ) -> dict[str, Any]:
        """Publish a new refining rule epoch and isolate stale accumulators."""
        with self._lock:
            rule = self.db.publish_epoch(
                expected_version=expected_version,
                flux_clip_norm=flux_clip_norm,
                oxide_alert_ceiling=oxide_alert_ceiling,
                decay_factor=decay_factor,
                step_rate=step_rate,
                weight_temp=weight_temp,
                reason=reason,
            )
            isolated = self._sync_epoch_isolation(rule)
            return {
                "rule": rule.to_dict(),
                "accumulator_isolated": isolated,
                "state": self._grad_state.to_dict(),
            }

    def rollback_epoch(
        self,
        target_epoch: int,
        expected_version: int,
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        """Rollback to target_epoch with optimistic locking and wipe stale accumulators."""
        with self._lock:
            rule = self.db.rollback_epoch(
                target_epoch=target_epoch,
                expected_version=expected_version,
                reason=reason,
            )
            isolated = self._sync_epoch_isolation(rule)
            return {
                "rule": rule.to_dict(),
                "accumulator_isolated": isolated,
                "state": self._grad_state.to_dict(),
            }

    def get_state(self) -> dict[str, Any]:
        """Return active epoch rule, flux controller state, and hearth reduction snapshot."""
        with self._lock:
            rule = self.db.get_active_rule()
            summary = self.merge.summarize(self._hearth_accs, epoch_version=rule.epoch_version)
            return {
                "active_rule": rule.to_dict(),
                "latest_watermark_ms": self._latest_watermark_ms,
                "grad_state": self._grad_state.to_dict(),
                "merged_summary": summary.to_dict(),
                "isolated_hearths": list(self._last_isolated_hearths),
                "hearth_snapshots": {
                    hid: acc.to_dict() for hid, acc in sorted(self._hearth_accs.items())
                },
            }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        """Return epoch history, commits/retractions, and persisted hearth checkpoints."""
        with self._lock:
            trail = self.db.fetch_audit_trail(limit=limit)
            return {
                "active_rule": trail.active_rule.to_dict(),
                "epoch_history": [e.to_dict() for e in trail.epoch_history],
                "commits": [c.to_dict() for c in trail.commits],
                "snapshots": [s.to_dict() for s in trail.snapshots],
            }

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end synthetic magnesium refining batch alignment demo."""
        watermark_ms = 1_700_010_000_000
        records = generate_synthetic_taps(count=48, watermark_ms=watermark_ms, seed=9910)
        rule = self.db.get_active_rule()
        parity = self.probe.run_five_mode_parity(records, watermark_ms, rule)
        commit_res = self.submit_tap_batch("demo-batch-001", records, watermark_ms)
        return {
            "service": "magnesium_flux_accum",
            "active_epoch": rule.epoch_version,
            "watermark_ms": watermark_ms,
            "parity": parity.to_dict(),
            "batch_result": {
                "active_count": commit_res["active_count"],
                "masked_count": commit_res["masked_count"],
                "future_quarantined_count": commit_res["future_quarantined_count"],
                "isolated_hearths": commit_res["isolated_hearths"],
                "grad_vector": commit_res["grad_vector"],
                "flux_weights": commit_res["flux_weights"],
                "checkpoint_digest": commit_res["merged_digest"],
            },
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Verify five-mode parity, purge isolation, late retraction, and rollback isolation."""
        watermark_ms = 1_700_020_000_000
        base_records = generate_synthetic_taps(
            count=36,
            watermark_ms=watermark_ms,
            seed=9910,
            include_purge_pads=6,
            include_future=3,
        )
        rule_v1 = self.db.get_active_rule()
        parity = self.probe.run_five_mode_parity(base_records, watermark_ms, rule_v1)

        clean_records = [r for r in base_records if not r.is_purge_pad and r.sample_ts_ms <= watermark_ms]
        shard_a = clean_records[:24]
        shard_b = clean_records[24:]

        res_a = self.submit_tap_batch("replay-shard-a", shard_a, watermark_ms)
        digest_after_a = res_a["merged_digest"]
        replay_a = self.submit_tap_batch("replay-shard-a", shard_a, watermark_ms)
        self.submit_tap_batch("replay-shard-b", shard_b, watermark_ms)
        retract_res = self.retract_committed_batch("replay-shard-b", reason="late_slag_fault")
        retraction_exact = retract_res["merged_digest"] == digest_after_a

        self.publish_epoch(
            expected_version=rule_v1.epoch_version,
            flux_clip_norm=1.8,
            oxide_alert_ceiling=35.0,
            decay_factor=0.75,
            step_rate=0.05,
            reason="fault_replay_upgrade",
        )
        rollback_res = self.rollback_epoch(
            target_epoch=rule_v1.epoch_version,
            expected_version=rule_v1.epoch_version + 1,
            reason="fault_replay_rollback",
        )
        rollback_isolated = (
            rollback_res["accumulator_isolated"]
            and rollback_res["state"]["step_index"] == 0
            and rollback_res["state"]["accumulated_samples"] == 0
        )

        all_passed = (
            parity.passed
            and bool(replay_a["idempotent_replay"])
            and retraction_exact
            and rollback_isolated
        )
        return {
            "passed": all_passed,
            "five_mode_parity": parity.to_dict(),
            "idempotent_replay_verified": bool(replay_a["idempotent_replay"]),
            "late_retraction_exact": retraction_exact,
            "rollback_accumulator_isolated": rollback_isolated,
            "digest_after_a": digest_after_a,
            "digest_after_retract": retract_res["merged_digest"],
        }

    def close(self) -> None:
        """Close underlying database resources."""
        self.db.close()
