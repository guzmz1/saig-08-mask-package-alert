"""SAIG #08 特殊装束与遮面提示系统 - 自动化离线评测脚本。

评测维度：
1. 默认关闭与手动开关/生效时段策略验证（含跨午夜时段与审计日志）；
2. 两类目标（全脸遮挡并持续停留、携带超大件不明包裹）识别召回率；
3. 正常游玩装束（汉服、cosplay、帽子、普通口罩、普通背包/手提袋）误报率（目标 <= 5%）；
4. 全脸遮挡短暂停留（未达阈值）不误触发验证；
5. 输出结构化评测报告 results/eval_report.json。
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2

from backend.config import BASE_DIR, COMPLIANCE_GUARDRAILS, DEFAULT_CONFIG
from backend.database import DatabaseManager, evaluate_prompt_activation
from backend.detector import vision_engine
from backend.tracker import StayDurationTracker

DATASET_DIR = BASE_DIR / "dataset"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
REPORT_PATH = BASE_DIR / "results" / "eval_report.json"


def verify_default_off_and_schedule() -> Dict[str, Any]:
    """验证默认关闭、手动开启、时段生效与跨午夜时段以及审计日志持久化。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = DatabaseManager(Path(tmpdir) / "test_eval.db")
        cfg0 = tmp_db.get_config()
        active0, reason0, _ = evaluate_prompt_activation(cfg0, check_hhmm="20:00")
        assert cfg0["master_enabled"] is False, "默认配置 master_enabled 必须为 False"
        assert active0 is False, "默认关闭状态下 prompt_active 必须为 False"

        # 手动开启 + 设置生效时段 18:00 - 23:00
        cfg1 = tmp_db.update_config(
            {
                "master_enabled": True,
                "schedule_enabled": True,
                "schedule_start": "18:00",
                "schedule_end": "23:00",
            },
            operator_name="评测值班员",
            reason="验证夜间生效时段",
        )
        active_in, _, _ = evaluate_prompt_activation(cfg1, check_hhmm="20:30")
        active_out, reason_out, _ = evaluate_prompt_activation(cfg1, check_hhmm="14:00")
        assert active_in is True, "20:30 应在 18:00-23:00 生效时段内"
        assert active_out is False, "14:00 不应在 18:00-23:00 生效时段内"

        # 验证跨午夜时段 22:00 - 06:00
        cfg2 = tmp_db.update_config(
            {
                "schedule_start": "22:00",
                "schedule_end": "06:00",
            },
            operator_name="评测值班员",
            reason="验证跨午夜时段",
        )
        active_midnight_in, _, _ = evaluate_prompt_activation(cfg2, check_hhmm="02:15")
        active_midnight_out, _, _ = evaluate_prompt_activation(cfg2, check_hhmm="10:30")
        assert active_midnight_in is True, "02:15 应在 22:00-06:00 跨午夜时段内"
        assert active_midnight_out is False, "10:30 不应在 22:00-06:00 跨午夜时段内"

        # 验证手动关闭
        cfg3 = tmp_db.update_config(
            {"master_enabled": False},
            operator_name="评测值班员",
            reason="执勤结束恢复关闭",
        )
        active_closed, _, _ = evaluate_prompt_activation(cfg3, check_hhmm="23:30")
        assert active_closed is False, "手动关闭后即使在时段内也必须静默"

        logs = tmp_db.list_audit_logs(limit=20)
        assert len(logs) >= 4, "开关变更审计日志数量不足"

        return {
            "passed": True,
            "default_master_enabled": cfg0["master_enabled"],
            "default_prompt_active": active0,
            "default_inactive_reason": reason0,
            "schedule_in_window_2030": active_in,
            "schedule_out_window_1400": active_out,
            "schedule_out_reason": reason_out,
            "overnight_in_window_0215": active_midnight_in,
            "overnight_out_window_1030": active_midnight_out,
            "manual_close_effective": not active_closed,
            "audit_log_count": len(logs),
        }


def run_evaluation() -> Dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"未找到自测集清单文件: {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = manifest.get("samples", [])
    eval_cfg = dict(DEFAULT_CONFIG)
    eval_cfg["master_enabled"] = True

    print(f"[INFO] 加载本地离线模型并开始评测 {len(samples)} 组样本...")
    vision_engine.ensure_loaded()

    policy_check = verify_default_off_and_schedule()

    results_detail: List[Dict[str, Any]] = []
    latencies: List[float] = []

    counters = {
        "full_face_stay": {"total": 0, "hit": 0},
        "full_face_short_control": {"total": 0, "correctly_silent": 0},
        "oversized_package": {"total": 0, "hit": 0},
        "normal_hanfu_cosplay": {"total": 0, "fp": 0},
        "normal_hat_mask_bag": {"total": 0, "fp": 0},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        eval_db = DatabaseManager(Path(tmpdir) / "eval_tracker.db")
        tracker = StayDurationTracker(eval_db)

        for sample in samples:
            sid = sample["id"]
            group = sample["group"]
            expected_alert = sample["expected_alert"]  # 'full_face_stay' | 'oversized_package' | 'none'
            mode = sample.get("mode", "single")
            files = sample.get("files") or [sample["file"]]
            t0 = time.perf_counter()

            triggered_types = set()
            max_face_score = 0.0
            max_pkg_score = 0.0
            stay_duration_observed = 0.0

            if mode == "sequence":
                interval = float(sample.get("frame_interval_seconds", 45.0))
                base_ts = time.time()
                cam_key = f"eval-{sid}"
                for idx, rel in enumerate(files):
                    img = cv2.imread(str(DATASET_DIR / rel))
                    if img is None:
                        continue
                    res = vision_engine.analyze_image(img, eval_cfg, save_crops=False)
                    w, h = res["image_size"]
                    for p in res["person_summaries"]:
                        max_face_score = max(max_face_score, p["full_face_score"])
                    for cand in res["full_face_candidates"]:
                        ti = tracker.update_observation(
                            camera_id=cam_key,
                            bbox=cand["person_bbox"],
                            img_w=w,
                            img_h=h,
                            timestamp_s=base_ts + idx * interval,
                            confidence=cand["confidence"],
                            stay_threshold_seconds=float(eval_cfg["stay_threshold_seconds"]),
                        )
                        stay_duration_observed = max(stay_duration_observed, ti["duration_seconds"])
                        if ti["triggered"]:
                            triggered_types.add("full_face_stay")
                    for pkg in res["oversized_pkg_candidates"]:
                        max_pkg_score = max(max_pkg_score, pkg["confidence"])
                        triggered_types.add("oversized_package")
            else:
                img = cv2.imread(str(DATASET_DIR / files[0]))
                if img is None:
                    raise FileNotFoundError(f"无法读取测试图片: {DATASET_DIR / files[0]}")
                res = vision_engine.analyze_image(img, eval_cfg, save_crops=False)
                w, h = res["image_size"]
                sim_stay = float(sample.get("simulated_stay_seconds", 0.0))
                for p in res["person_summaries"]:
                    max_face_score = max(max_face_score, p["full_face_score"])
                for cand in res["full_face_candidates"]:
                    ti = tracker.update_observation(
                        camera_id=f"eval-{sid}",
                        bbox=cand["person_bbox"],
                        img_w=w,
                        img_h=h,
                        timestamp_s=time.time(),
                        confidence=cand["confidence"],
                        stay_threshold_seconds=float(eval_cfg["stay_threshold_seconds"]),
                        simulated_stay_seconds=sim_stay if sim_stay > 0 else None,
                    )
                    stay_duration_observed = max(stay_duration_observed, ti["duration_seconds"])
                    if ti["triggered"]:
                        triggered_types.add("full_face_stay")
                for pkg in res["oversized_pkg_candidates"]:
                    max_pkg_score = max(max_pkg_score, pkg["confidence"])
                    triggered_types.add("oversized_package")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            # 统计各组指标
            if group == "full_face_stay":
                counters["full_face_stay"]["total"] += 1
                passed = "full_face_stay" in triggered_types
                if passed:
                    counters["full_face_stay"]["hit"] += 1
            elif group == "full_face_short_control":
                counters["full_face_short_control"]["total"] += 1
                passed = "full_face_stay" not in triggered_types
                if passed:
                    counters["full_face_short_control"]["correctly_silent"] += 1
            elif group == "oversized_package":
                counters["oversized_package"]["total"] += 1
                passed = "oversized_package" in triggered_types
                if passed:
                    counters["oversized_package"]["hit"] += 1
            elif group in ("normal_hanfu_cosplay", "normal_hat_mask_bag"):
                counters[group]["total"] += 1
                passed = len(triggered_types) == 0
                if not passed:
                    counters[group]["fp"] += 1
            else:
                passed = (expected_alert == "none" and len(triggered_types) == 0) or (
                    expected_alert in triggered_types
                )

            results_detail.append(
                {
                    "id": sid,
                    "title": sample.get("title", sid),
                    "group": group,
                    "mode": mode,
                    "expected_alert": expected_alert,
                    "triggered_types": sorted(triggered_types),
                    "passed": passed,
                    "max_face_score": round(max_face_score, 4),
                    "max_pkg_score": round(max_pkg_score, 4),
                    "stay_duration_observed": round(stay_duration_observed, 1),
                    "latency_ms": round(elapsed_ms, 1),
                }
            )
            status_str = "PASS" if passed else "FAIL"
            print(
                f"  [{status_str}] {sid:28s} | group={group:22s} | "
                f"pred={sorted(triggered_types)} | face={max_face_score:.2f} pkg={max_pkg_score:.2f} stay={stay_duration_observed:.0f}s"
            )

    ff_tot = counters["full_face_stay"]["total"]
    ff_hit = counters["full_face_stay"]["hit"]
    pkg_tot = counters["oversized_package"]["total"]
    pkg_hit = counters["oversized_package"]["hit"]
    norm_tot = (
        counters["normal_hanfu_cosplay"]["total"] + counters["normal_hat_mask_bag"]["total"]
    )
    norm_fp = (
        counters["normal_hanfu_cosplay"]["fp"] + counters["normal_hat_mask_bag"]["fp"]
    )
    short_tot = counters["full_face_short_control"]["total"]
    short_ok = counters["full_face_short_control"]["correctly_silent"]

    ff_recall = (ff_hit / ff_tot) if ff_tot else 0.0
    pkg_recall = (pkg_hit / pkg_tot) if pkg_tot else 0.0
    overall_pos_recall = ((ff_hit + pkg_hit) / (ff_tot + pkg_tot)) if (ff_tot + pkg_tot) else 0.0
    normal_fpr = (norm_fp / norm_tot) if norm_tot else 0.0

    report = {
        "project": COMPLIANCE_GUARDRAILS["system_name"],
        "order_id": COMPLIANCE_GUARDRAILS["order_id"],
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "offline_only": True,
        "models": [
            "Ultralytics YOLOv11n (yolo11n.pt)",
            "Ultralytics YOLOv11n-pose (yolo11n-pose.pt)",
            "OpenCLIP ViT-B/32 (vit_b_32_local.pt)",
        ],
        "policy_and_schedule_verification": policy_check,
        "metrics": {
            "full_face_stay_recall": round(ff_recall, 4),
            "full_face_stay_hits": f"{ff_hit}/{ff_tot}",
            "full_face_short_stay_silence": f"{short_ok}/{short_tot}",
            "oversized_package_recall": round(pkg_recall, 4),
            "oversized_package_hits": f"{pkg_hit}/{pkg_tot}",
            "overall_positive_recall": round(overall_pos_recall, 4),
            "normal_play_false_positive_rate": round(normal_fpr, 4),
            "normal_play_false_positives": f"{norm_fp}/{norm_tot}",
            "hanfu_cosplay_false_positives": f"{counters['normal_hanfu_cosplay']['fp']}/{counters['normal_hanfu_cosplay']['total']}",
            "hat_mask_bag_false_positives": f"{counters['normal_hat_mask_bag']['fp']}/{counters['normal_hat_mask_bag']['total']}",
            "meets_fpr_target_le_5pct": normal_fpr <= 0.05,
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        },
        "details": results_detail,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ 评测汇总 ================")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"评测报告已写入: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    run_evaluation()
