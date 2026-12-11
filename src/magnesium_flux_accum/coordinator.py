"""Top-level pipeline coordinator propagating epoch state across all 7 domain modules."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import replace
from typing import Any, NamedTuple, Sequence

from .alloy_equiv_probe import AlloyEquivProbeService, generate_synthetic_taps
from .crucible_tap_intake import CrucibleTapIntakeService, CrucibleTapRecord
from .dross_assay_scaler import DrossAssayScalerService
from .hearth_shard_merge import (
    HearthShardAccumulator,
    HearthShardMergeService,
    accumulator_from_payload,
    accumulator_to_payload,
)
from .oxide_burst_gate import OxideBurstGateService
from .refining_grad_step import RefiningFluxState, RefiningGradStepService
from .smelt_epoch_db import SmeltEpochDbService, SmeltEpochRule

_MAX_RETRACTABLE_HISTORY = 128


class _WindowEntry(NamedTuple):
    """In-memory retraction detail for one same-shift committed batch."""

    shards: dict[str, HearthShardAccumulator]
    decay_hint: float
    isolated_hearths: tuple[str, ...]


class SmeltingCoordinator:
    """Thread-safe orchestrator for magnesium refining tap alignment and epoch lifecycle.

    Retraction policy (tiered, within the existing time/memory budgets):

    * Same-shift window (``retraction_window`` newest commits, default 128): the
      per-batch shard details stay in memory, so a retraction is corrected
      **immediately** by replaying checkpoint + window minus the retracted batch.
      Summary, flux weights, and snapshots are consistent with a whole-batch
      recomputation excluding that batch by the time the call returns.
    * Older batches (evicted from the window, i.e. cross-shift): the retraction is
      **registered durably** in SQLite at once (audit-visible, idempotent, crash-safe),
      and the numeric correction is **deferred** to the next shift-boundary compaction
      — the first new batch submitted while a compaction is pending, or service
      recovery after a restart. Compaction replays the archived per-commit shards
      from ``commit_shards`` excluding retracted commits, so it never needs the
      details to linger in memory and never pays the archive scan per retraction.
    """

    def __init__(self, db_path: str = ":memory:", retraction_window: int = _MAX_RETRACTABLE_HISTORY) -> None:
        self._lock = threading.RLock()
        self.db = SmeltEpochDbService(db_path=db_path)
        self.intake = CrucibleTapIntakeService()
        self.scaler = DrossAssayScalerService()
        self.gate = OxideBurstGateService()
        self.merge = HearthShardMergeService()
        self.grad = RefiningGradStepService()
        self.probe = AlloyEquivProbeService()

        self._retraction_window = max(1, int(retraction_window))
        self._latest_watermark_ms: int = 0
        active_rule = self.db.get_active_rule()
        self._reset_activation_state(active_rule, isolated_resets=0)
        # Service-interruption recovery: rebuild furnace condition from the archive.
        self._rebuild_from_archive(active_rule)

    # ------------------------------------------------------------------
    # Internal state management
    # ------------------------------------------------------------------

    def _reset_activation_state(self, active_rule: SmeltEpochRule, isolated_resets: int) -> None:
        """Reset all in-memory accumulators for a fresh rule activation."""
        self._grad_state = replace(
            self.grad.initial_state(active_rule), isolated_resets=isolated_resets
        )
        self._ckpt_grad: RefiningFluxState = self._grad_state
        self._hearth_accs: dict[str, HearthShardAccumulator] = {}
        self._ckpt_accs: dict[str, HearthShardAccumulator] = {}
        self._commit_shards: OrderedDict[str, _WindowEntry] = OrderedDict()
        self._retracted_keys: set[str] = set()
        self._known_hearths: set[str] = set()
        self._pending_cold_retract: bool = False
        self._last_isolated_hearths: tuple[str, ...] = ()
        self._last_digest: str = ""

    def _sync_epoch_isolation(self, active_rule: SmeltEpochRule) -> bool:
        isolated_state, changed = self.grad.isolate_if_epoch_changed(self._grad_state, active_rule)
        if changed:
            self._reset_activation_state(active_rule, isolated_resets=isolated_state.isolated_resets)
        return changed

    def _fold_live_commit(
        self,
        commit_key: str,
        shards: dict[str, HearthShardAccumulator],
        decay_hint: float,
        watermark_ms: int,
        isolated_hearths: Sequence[str],
        active_rule: SmeltEpochRule,
    ):
        """Incrementally fold one committed batch into live state, checkpoint, and window."""
        epoch = active_rule.epoch_version
        self._hearth_accs = self.merge.merge_shard_maps(
            [self._hearth_accs, shards], epoch_version=epoch
        )
        summary = self.merge.summarize(self._hearth_accs, epoch_version=epoch)
        outcome = self.grad.apply_merged_summary(
            state=self._grad_state,
            summary=summary,
            rule=active_rule,
            effective_decay_scale=decay_hint,
        )
        self._grad_state = outcome.state
        self._latest_watermark_ms = max(self._latest_watermark_ms, watermark_ms)
        self._last_isolated_hearths = tuple(isolated_hearths)
        self._last_digest = summary.merged_digest
        self._known_hearths.update(shards.keys())
        self._commit_shards[commit_key] = _WindowEntry(
            shards=dict(shards), decay_hint=float(decay_hint), isolated_hearths=tuple(isolated_hearths)
        )
        while len(self._commit_shards) > self._retraction_window:
            old_key, old_entry = self._commit_shards.popitem(last=False)
            if old_key in self._retracted_keys:
                # Already subtracted from live state; must not leak into the checkpoint.
                continue
            self._ckpt_accs = self.merge.merge_shard_maps(
                [self._ckpt_accs, old_entry.shards], epoch_version=epoch
            )
            ckpt_summary = self.merge.summarize(self._ckpt_accs, epoch_version=epoch)
            self._ckpt_grad = self.grad.apply_merged_summary(
                state=self._ckpt_grad,
                summary=ckpt_summary,
                rule=active_rule,
                effective_decay_scale=old_entry.decay_hint,
            ).state
        return summary, outcome

    def _replay_window_over_checkpoint(self, active_rule: SmeltEpochRule) -> None:
        """Rebuild live state as checkpoint + window minus retracted commits (same-shift path)."""
        epoch = active_rule.epoch_version
        accs = dict(self._ckpt_accs)
        state = self._ckpt_grad
        isolated: tuple[str, ...] | None = None
        for key, entry in self._commit_shards.items():
            if key in self._retracted_keys:
                continue
            accs = self.merge.merge_shard_maps([accs, entry.shards], epoch_version=epoch)
            summary = self.merge.summarize(accs, epoch_version=epoch)
            state = self.grad.apply_merged_summary(
                state=state, summary=summary, rule=active_rule, effective_decay_scale=entry.decay_hint
            ).state
            isolated = entry.isolated_hearths
        self._hearth_accs = accs
        self._grad_state = state
        if isolated is not None:
            self._last_isolated_hearths = isolated
        self._last_digest = self.merge.summarize(self._hearth_accs, epoch_version=epoch).merged_digest

    def _rebuild_from_archive(self, active_rule: SmeltEpochRule) -> None:
        """Compact: replay archived commits of the active activation, skipping retracted ones.

        Used for service-interruption recovery and for applying deferred cross-shift
        retractions at a shift boundary. Streams commit rows one at a time, so
        transient memory stays O(1) per commit plus the bounded hot window.
        """
        self._reset_activation_state(active_rule, isolated_resets=self._grad_state.isolated_resets)
        self._retracted_keys = set(
            self.db.fetch_retracted_commit_keys(active_rule.epoch_version, active_rule.activation_seq)
        )
        for archive in self.db.iter_activation_archives(active_rule.epoch_version, active_rule.activation_seq):
            shards = {
                hearth_id: accumulator_from_payload(active_rule.epoch_version, hearth_id, payload)
                for hearth_id, payload in archive.shards_payload.items()
            }
            isolated = tuple(archive.response_payload.get("isolated_hearths", ()))
            self._fold_live_commit(
                archive.commit_key, shards, archive.decay_hint, archive.watermark_ms, isolated, active_rule
            )
        self._pending_cold_retract = False
        if self._retracted_keys:
            # Retractions took effect here; persist the corrected furnace snapshots.
            self._persist_cumulative_snapshots(active_rule)

    def _persist_cumulative_snapshots(self, active_rule: SmeltEpochRule) -> None:
        """Checkpoint the current cumulative furnace condition for every known hearth."""
        for hearth_id in sorted(self._known_hearths | set(self._hearth_accs.keys())):
            acc = self._hearth_accs.get(hearth_id)
            if acc is None:
                acc = self.merge.empty_accumulator(active_rule.epoch_version, hearth_id)
            self.db.save_hearth_snapshot(
                epoch_version=active_rule.epoch_version,
                hearth_id=hearth_id,
                sample_count=acc.sample_count,
                grad_vector=acc.mean_grad(),
                digest=acc.digest,
            )

    # ------------------------------------------------------------------
    # Batch submission and retraction
    # ------------------------------------------------------------------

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
            if self._pending_cold_retract:
                # Shift boundary: deferred cross-shift retractions take effect now,
                # before the new batch is folded onto the corrected state.
                self._rebuild_from_archive(active_rule)

            intake_res = self.intake.ingest_batch(records, watermark_ms)
            stats, scaled = self.scaler.fit_transform(intake_res.active_records)
            verdict = self.gate.evaluate_batch(intake_res.active_records, active_rule)
            batch_shards = self.merge.build_hearth_accumulators(
                scaled, verdict, exclude_isolated=exclude_isolated
            )

            summary, step_outcome = self._fold_live_commit(
                commit_key,
                batch_shards,
                verdict.adaptive_decay_hint,
                watermark_ms,
                verdict.isolated_hearths,
                active_rule,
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
                activation_seq=active_rule.activation_seq,
                decay_hint=verdict.adaptive_decay_hint,
                shard_archive={
                    hearth_id: accumulator_to_payload(acc)
                    for hearth_id, acc in sorted(batch_shards.items())
                },
            )
            self._persist_cumulative_snapshots(active_rule)
            return payload

    def retract_committed_batch(
        self,
        commit_key: str,
        reason: str = "late_shard_retract",
    ) -> dict[str, Any]:
        """Idempotently retract a committed batch.

        Same-shift batches (still in the hot window) are corrected immediately;
        older batches are registered durably and take numeric effect at the next
        shift-boundary compaction or service recovery. Retrying a retraction never
        double-deducts: state is always rebuilt by replaying non-retracted commits.
        """
        with self._lock:
            active_rule = self.db.get_active_rule()
            commit = self.db.get_commit(commit_key)
            if commit is None:
                return {
                    "commit_key": commit_key,
                    "commit_found": False,
                    "retracted": False,
                    "already_retracted": False,
                    "effective": "none",
                    "retracted_samples": 0,
                    "pending_samples": 0,
                    "pending_compaction": self._pending_cold_retract,
                    "epoch_version": active_rule.epoch_version,
                    "merged_digest": self._last_digest,
                }

            already_retracted = commit.status == "RETRACTED"
            marked = self.db.record_retraction(commit_key, reason=reason)
            archive = self.db.get_commit_archive(commit_key)
            in_current_activation = (
                archive is not None
                and archive.epoch_version == active_rule.epoch_version
                and archive.activation_seq == active_rule.activation_seq
            )

            retracted_now = 0
            pending_samples = 0
            if not in_current_activation:
                # Belongs to a superseded/rolled-back activation: its data was already
                # isolated from live state by the epoch transition, nothing to correct.
                effective = "none"
            elif commit_key in self._commit_shards:
                # Same-shift correction: exact immediate rebuild, effective on return.
                self._retracted_keys.add(commit_key)
                entry = self._commit_shards[commit_key]
                retracted_now = sum(acc.sample_count for acc in entry.shards.values())
                self._replay_window_over_checkpoint(active_rule)
                self._persist_cumulative_snapshots(active_rule)
                effective = "immediate"
            else:
                # Cross-shift batch: registered now, numeric effect deferred to the
                # next shift-boundary compaction or service recovery.
                self._retracted_keys.add(commit_key)
                self._pending_cold_retract = True
                pending_samples = commit.active_count
                effective = "deferred"

            summary = self.merge.summarize(self._hearth_accs, epoch_version=active_rule.epoch_version)
            self._last_digest = summary.merged_digest
            return {
                "commit_key": commit_key,
                "commit_found": True,
                "retracted": marked,
                "already_retracted": already_retracted,
                "effective": effective,
                "retracted_samples": retracted_now,
                "pending_samples": pending_samples,
                "pending_compaction": self._pending_cold_retract,
                "epoch_version": active_rule.epoch_version,
                "remaining_samples": summary.total_count,
                "merged_digest": summary.merged_digest,
                "reason": reason,
            }

    # ------------------------------------------------------------------
    # Epoch lifecycle
    # ------------------------------------------------------------------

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
                "retraction": {
                    "window_size": len(self._commit_shards),
                    "window_limit": self._retraction_window,
                    "pending_compaction": self._pending_cold_retract,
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
        weights_after_a = list(res_a["flux_weights"])
        replay_a = self.submit_tap_batch("replay-shard-a", shard_a, watermark_ms)
        self.submit_tap_batch("replay-shard-b", shard_b, watermark_ms)
        retract_res = self.retract_committed_batch("replay-shard-b", reason="late_slag_fault")
        retraction_exact = retract_res["merged_digest"] == digest_after_a
        flux_weights_restored = list(self._grad_state.flux_weights) == weights_after_a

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
            and flux_weights_restored
            and rollback_isolated
        )
        return {
            "passed": all_passed,
            "five_mode_parity": parity.to_dict(),
            "idempotent_replay_verified": bool(replay_a["idempotent_replay"]),
            "late_retraction_exact": retraction_exact,
            "flux_weights_restored": flux_weights_restored,
            "rollback_accumulator_isolated": rollback_isolated,
            "digest_after_a": digest_after_a,
            "digest_after_retract": retract_res["merged_digest"],
        }

    def close(self) -> None:
        """Close underlying database resources."""
        self.db.close()
