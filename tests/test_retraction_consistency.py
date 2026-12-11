"""Retraction consistency: same-shift immediate correction, deferred cross-shift
compaction, service-interruption recovery, and idempotent retraction retries."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from magnesium_flux_accum.coordinator import SmeltingCoordinator
from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.http_api import SmeltingRouter

_BASE_WM = 1_700_100_000_000


def _recs(tag: str, count: int, watermark_ms: int, hearths: tuple[str, ...] = ("H01", "H02", "H03")):
    """Deterministic in-window tap records for one committed batch."""
    records = []
    for i in range(count):
        records.append(
            CrucibleTapRecord(
                tap_id=f"{tag}-{i:03d}",
                hearth_id=hearths[i % len(hearths)],
                sample_ts_ms=watermark_ms - (count - i) * 1000,
                flux_ratio_ppm=1e8 + 10.0 + i * 0.05,
                oxide_ppm=18.0 + (i % 5),
                bath_temp_c=1e7 + 680.0 + i * 0.1,
                target_dross_delta=-0.3 + 0.05 * (i % 7),
                is_purge_pad=False,
            )
        )
    return records


def _submit(coord: SmeltingCoordinator, key: str, wm_offset: int, count: int = 4) -> None:
    coord.submit_tap_batch(key, _recs(key, count, _BASE_WM + wm_offset), _BASE_WM + wm_offset)


def _latest_persisted_snapshots(coord: SmeltingCoordinator) -> dict[str, tuple]:
    """Latest persisted hearth snapshot per hearth from the audit trail."""
    latest: dict[str, tuple] = {}
    for snap in coord.get_audit(limit=500)["snapshots"]:  # ordered newest first
        if snap["hearth_id"] not in latest:
            latest[snap["hearth_id"]] = (
                snap["sample_count"],
                tuple(snap["grad_vector"]),
                snap["digest"],
            )
    return latest


class TestSameShiftImmediateRetraction(unittest.TestCase):
    """当班窗口内撤回：撤回调用返回时汇总/配比/快照即与剔除该批后的整批计算一致。"""

    def setUp(self) -> None:
        self.coord = SmeltingCoordinator(":memory:", retraction_window=8)
        for idx, key in enumerate(("k1", "k2", "k3")):
            _submit(self.coord, key, wm_offset=idx * 10_000, count=6)
        self.retract_res = self.coord.retract_committed_batch("k2", reason="assay_abnormal")

        self.ref = SmeltingCoordinator(":memory:", retraction_window=8)
        for idx, key in enumerate(("k1", "k3")):
            _submit(self.ref, key, wm_offset=(0 if key == "k1" else 2) * 10_000, count=6)

    def tearDown(self) -> None:
        self.coord.close()
        self.ref.close()

    def test_immediate_retraction_matches_whole_batch_recompute(self) -> None:
        self.assertEqual(self.retract_res["effective"], "immediate")
        self.assertTrue(self.retract_res["retracted"])
        self.assertFalse(self.retract_res["pending_compaction"])
        self.assertEqual(self.retract_res["retracted_samples"], 6)

        state = self.coord.get_state()
        ref_state = self.ref.get_state()
        # 配比（梯度步进状态）与整批重算逐位一致
        self.assertEqual(state["grad_state"], ref_state["grad_state"])
        # 汇总一致
        self.assertEqual(
            state["merged_summary"]["merged_digest"],
            ref_state["merged_summary"]["merged_digest"],
        )
        self.assertEqual(state["merged_summary"]["total_count"], 12)
        # 炉膛快照（内存视图与持久化归档）一致
        self.assertEqual(state["hearth_snapshots"], ref_state["hearth_snapshots"])
        self.assertEqual(
            _latest_persisted_snapshots(self.coord),
            _latest_persisted_snapshots(self.ref),
        )

    def test_retraction_retry_is_idempotent_without_double_deduction(self) -> None:
        digest_after_first = self.retract_res["merged_digest"]
        grad_after_first = self.coord.get_state()["grad_state"]

        retry = self.coord.retract_committed_batch("k2", reason="assay_abnormal")
        self.assertFalse(retry["retracted"])
        self.assertTrue(retry["already_retracted"])
        self.assertEqual(retry["merged_digest"], digest_after_first)
        self.assertEqual(self.coord.get_state()["grad_state"], grad_after_first)
        self.assertEqual(self.coord.get_state()["merged_summary"]["total_count"], 12)

    def test_unknown_commit_reports_not_found(self) -> None:
        res = self.coord.retract_committed_batch("no-such-batch")
        self.assertFalse(res["commit_found"])
        self.assertFalse(res["retracted"])
        self.assertEqual(res["effective"], "none")


class TestCrossShiftDeferredRetraction(unittest.TestCase):
    """隔班旧批撤回：登记即时持久，数值修正延后到班次边界压实，压实后与整批重算一致。"""

    def setUp(self) -> None:
        self.coord = SmeltingCoordinator(":memory:", retraction_window=3)
        for idx in range(6):
            _submit(self.coord, f"b{idx}", wm_offset=idx * 10_000)

    def tearDown(self) -> None:
        self.coord.close()

    def test_deferred_retraction_takes_effect_at_shift_boundary(self) -> None:
        res = self.coord.retract_committed_batch("b1", reason="cross_shift_assay_fix")
        # 登记即生效于审计与幂等语义
        self.assertTrue(res["retracted"])
        self.assertEqual(res["effective"], "deferred")
        self.assertTrue(res["pending_compaction"])
        self.assertEqual(res["pending_samples"], 4)
        statuses = {c["commit_key"]: c["status"] for c in self.coord.get_audit()["commits"]}
        self.assertEqual(statuses["b1"], "RETRACTED")

        # 数值修正尚未生效：汇总/配比保持登记前状态
        self.assertEqual(
            self.coord.get_state()["merged_summary"]["merged_digest"],
            res["merged_digest"],
        )
        self.assertTrue(self.coord.get_state()["retraction"]["pending_compaction"])

        # 班次边界：下一批提交触发压实，撤回在此刻数值生效
        _submit(self.coord, "b6", wm_offset=6 * 10_000)
        self.assertFalse(self.coord.get_state()["retraction"]["pending_compaction"])

        ref = SmeltingCoordinator(":memory:", retraction_window=3)
        try:
            for idx in (0, 2, 3, 4, 5, 6):
                _submit(ref, f"b{idx}", wm_offset=idx * 10_000)
            state, ref_state = self.coord.get_state(), ref.get_state()
            self.assertEqual(state["grad_state"], ref_state["grad_state"])
            self.assertEqual(
                state["merged_summary"]["merged_digest"],
                ref_state["merged_summary"]["merged_digest"],
            )
            self.assertEqual(state["hearth_snapshots"], ref_state["hearth_snapshots"])
            self.assertEqual(
                _latest_persisted_snapshots(self.coord),
                _latest_persisted_snapshots(ref),
            )
        finally:
            ref.close()


class TestServiceRecoveryAfterInterruption(unittest.TestCase):
    """服务中断后从归档恢复炉况；恢复后重试撤回不重复扣减。"""

    def test_recovery_restores_state_and_retry_stays_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "smelt.db")
            coord = SmeltingCoordinator(db_path, retraction_window=4)
            for idx in range(5):
                _submit(coord, f"s{idx}", wm_offset=idx * 10_000)
            hot = coord.retract_committed_batch("s3", reason="hot_fix")
            self.assertEqual(hot["effective"], "immediate")
            before = coord.get_state()
            coord.close()

            # 服务重启：炉况从 SQLite 归档恢复，与中断前一致
            recovered = SmeltingCoordinator(db_path, retraction_window=4)
            try:
                restored = recovered.get_state()
                self.assertEqual(restored["grad_state"], before["grad_state"])
                self.assertEqual(
                    restored["merged_summary"]["merged_digest"],
                    before["merged_summary"]["merged_digest"],
                )
                self.assertEqual(restored["hearth_snapshots"], before["hearth_snapshots"])
                self.assertEqual(restored["latest_watermark_ms"], before["latest_watermark_ms"])

                # 恢复后重试同一撤回：不重复扣减
                retry = recovered.retract_committed_batch("s3", reason="hot_fix")
                self.assertTrue(retry["already_retracted"])
                self.assertFalse(retry["retracted"])
                self.assertEqual(restored["grad_state"], recovered.get_state()["grad_state"])
                self.assertEqual(
                    before["merged_summary"]["merged_digest"],
                    recovered.get_state()["merged_summary"]["merged_digest"],
                )

                # 恢复后继续提交并撤回当班批，仍与整批重算一致
                _submit(recovered, "s5", wm_offset=5 * 10_000)
                recovered.retract_committed_batch("s4", reason="post_recovery_fix")
                ref = SmeltingCoordinator(":memory:", retraction_window=4)
                try:
                    for idx in (0, 1, 2, 5):
                        _submit(ref, f"s{idx}", wm_offset=idx * 10_000)
                    self.assertEqual(
                        recovered.get_state()["grad_state"], ref.get_state()["grad_state"]
                    )
                    self.assertEqual(
                        recovered.get_state()["merged_summary"]["merged_digest"],
                        ref.get_state()["merged_summary"]["merged_digest"],
                    )
                finally:
                    ref.close()
            finally:
                recovered.close()


class TestEpochIsolationAndHttpRetract(unittest.TestCase):
    """换版后旧批撤回无需数值修正；HTTP 撤回端点契约。"""

    def setUp(self) -> None:
        self.coord = SmeltingCoordinator(":memory:")
        self.router = SmeltingRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_retracting_batch_from_superseded_epoch_is_a_noop(self) -> None:
        _submit(self.coord, "e1-a", wm_offset=0)
        self.coord.publish_epoch(
            expected_version=1,
            flux_clip_norm=2.0,
            oxide_alert_ceiling=40.0,
            decay_factor=0.8,
            step_rate=0.06,
            reason="recipe_shift",
        )
        _submit(self.coord, "e2-a", wm_offset=10_000)
        digest_before = self.coord.get_state()["merged_summary"]["merged_digest"]

        res = self.coord.retract_committed_batch("e1-a", reason="stale_epoch_batch")
        self.assertTrue(res["retracted"])  # 审计登记成功
        self.assertEqual(res["effective"], "none")  # 旧代际状态已隔离，无需修正
        self.assertEqual(
            self.coord.get_state()["merged_summary"]["merged_digest"], digest_before
        )

    def test_http_retract_endpoint_and_routes(self) -> None:
        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/v1/smelting/retract", paths)

        for idx, key in enumerate(("http-b1", "http-b2")):
            req = {
                "commit_key": key,
                "watermark_ms": _BASE_WM + idx * 10_000,
                "records": [
                    {
                        "tap_id": f"{key}-t",
                        "hearth_id": "H01",
                        "sample_ts_ms": _BASE_WM + idx * 10_000 - 1000,
                        "flux_ratio_ppm": 1e8 + 11.0,
                        "oxide_ppm": 19.0,
                        "bath_temp_c": 1e7 + 681.0,
                        "target_dross_delta": -0.2,
                    }
                ],
            }
            st, _ = self.router.dispatch("POST", "/api/v1/smelting/taps", json.dumps(req).encode())
            self.assertEqual(st, 200)

        st_ok, body_ok = self.router.dispatch(
            "POST", "/api/v1/smelting/retract", json.dumps({"commit_key": "http-b2"}).encode()
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(body_ok["effective"], "immediate")
        self.assertTrue(body_ok["retracted"])

        st_retry, body_retry = self.router.dispatch(
            "POST", "/api/v1/smelting/retract", json.dumps({"commit_key": "http-b2"}).encode()
        )
        self.assertEqual(st_retry, 200)
        self.assertTrue(body_retry["already_retracted"])

        st_nf, body_nf = self.router.dispatch(
            "POST", "/api/v1/smelting/retract", json.dumps({"commit_key": "ghost"}).encode()
        )
        self.assertEqual(st_nf, 404)
        self.assertEqual(body_nf["error"], "commit_not_found")

        st_bad, _ = self.router.dispatch("POST", "/api/v1/smelting/retract", b"{}")
        self.assertEqual(st_bad, 400)


if __name__ == "__main__":
    unittest.main()
