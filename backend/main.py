"""FastAPI 后端主入口（默认端口 8008）。

系统名称：特殊装束与遮面提示系统（SAIG #08）
核心原则：
1. 提示默认关闭（OFF），仅由值班人员在特定时段手动开启并留存审计日志；
2. 仅针对全脸遮挡持续停留、携带超大件不明包裹两类情况生成人工复核提示；
3. 自动排除汉服、cosplay、帽子、普通口罩、普通背包与手提袋等正常游玩状态；
4. 100% 本地离线运行，不做人脸识别，不输出身份信息，不按服装风格/民族/宗教打标签。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    BASE_DIR,
    COMPLIANCE_GUARDRAILS,
    CROPS_DIR,
    FRONTEND_DIST_DIR,
    OPENCLIP_WEIGHTS,
    YOLO_DET_WEIGHTS,
    YOLO_POSE_WEIGHTS,
)
from backend.database import DatabaseManager, evaluate_prompt_activation
from backend.detector import vision_engine
from backend.schemas import ConfigUpdateRequest, DetectionResponse, ReviewUpdateRequest
from backend.tracker import StayDurationTracker

DATASET_DIR = BASE_DIR / "dataset"

app = FastAPI(
    title="特殊装束与遮面提示系统 API",
    description="全本地离线公共安全视觉辅助提示系统：全脸遮挡持续停留与携带超大件不明包裹人工复核提示。",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = DatabaseManager()
tracker = StayDurationTracker(db)

# 挂载局部截图静态目录
app.mount("/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")


def _decode_upload_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解析上传的图像文件，请上传 JPG/PNG 格式图片")
    return img


def _normalize_simulate_time(simulate_time: Optional[str]) -> Optional[str]:
    if not simulate_time or not simulate_time.strip():
        return None
    val = simulate_time.strip()
    parts = val.split(":")
    if len(parts) != 2:
        raise HTTPException(status_code=400, detail="simulate_time 格式必须为 HH:MM")
    try:
        hh, mm = int(parts[0]), int(parts[1])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=400, detail="simulate_time 时间范围必须在 00:00 - 23:59")
    return f"{hh:02d}:{mm:02d}"


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    cfg = db.get_config()
    active, reason, eff_time = evaluate_prompt_activation(cfg)
    return {
        "status": "ok",
        "service": COMPLIANCE_GUARDRAILS["system_name"],
        "offline_only": True,
        "models_present": {
            "yolo11n": YOLO_DET_WEIGHTS.exists(),
            "yolo11n_pose": YOLO_POSE_WEIGHTS.exists(),
            "openclip_vit_b_32": OPENCLIP_WEIGHTS.exists(),
        },
        "prompt_active": active,
        "inactive_reason": reason,
        "effective_time": eff_time,
        "compliance": COMPLIANCE_GUARDRAILS,
    }


@app.get("/api/config")
def get_config(
    simulate_time: Optional[str] = Query(default=None, description="可选 HH:MM 用于预览时段生效状态")
) -> Dict[str, Any]:
    cfg = db.get_config()
    sim_t = _normalize_simulate_time(simulate_time)
    active, reason, eff_time = evaluate_prompt_activation(cfg, check_hhmm=sim_t)
    return {
        "config": cfg,
        "prompt_active": active,
        "inactive_reason": reason,
        "effective_time": eff_time,
        "compliance": COMPLIANCE_GUARDRAILS,
    }


@app.put("/api/config")
def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
    updates = req.model_dump(exclude={"operator_name", "reason"})
    new_cfg = db.update_config(
        updates=updates,
        operator_name=req.operator_name.strip() or "值班员",
        reason=req.reason.strip() or "值班人员手动调整配置",
    )
    active, reason, eff_time = evaluate_prompt_activation(new_cfg)
    return {
        "config": new_cfg,
        "prompt_active": active,
        "inactive_reason": reason,
        "effective_time": eff_time,
        "compliance": COMPLIANCE_GUARDRAILS,
    }


@app.get("/api/audit-logs")
def get_audit_logs(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    return {"items": db.list_audit_logs(limit=limit)}


@app.get("/api/stats")
def get_stats() -> Dict[str, Any]:
    cfg = db.get_config()
    active, reason, eff_time = evaluate_prompt_activation(cfg)
    return {
        "stats": db.get_dashboard_stats(),
        "prompt_active": active,
        "inactive_reason": reason,
        "effective_time": eff_time,
        "master_enabled": cfg["master_enabled"],
    }


@app.get("/api/alerts")
def list_alerts(
    status: str = Query(default="all"),
    alert_type: str = Query(default="all"),
    limit: int = Query(default=100, ge=1, le=300),
) -> Dict[str, Any]:
    return {"items": db.list_alerts(status=status, alert_type=alert_type, limit=limit)}


@app.patch("/api/alerts/{alert_id}/review")
def review_alert(alert_id: int, req: ReviewUpdateRequest) -> Dict[str, Any]:
    updated = db.update_alert_review(
        alert_id=alert_id,
        review_status=req.review_status,
        reviewer_name=req.reviewer_name.strip() or "值班员",
        review_note=req.review_note.strip(),
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到复核提示记录 #{alert_id}")
    return {"item": updated}


@app.get("/api/records")
def list_records(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    return {"items": db.list_records(limit=limit)}


@app.get("/api/stay-sessions")
def list_stay_sessions(
    camera_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
) -> Dict[str, Any]:
    return {"items": db.list_stay_sessions(camera_id=camera_id, limit=limit)}


@app.delete("/api/stay-sessions")
def clear_stay_sessions(camera_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    deleted = db.clear_stay_sessions(camera_id=camera_id)
    return {"cleared": deleted}


@app.post("/api/detect/single", response_model=DetectionResponse)
async def detect_single_image(
    file: UploadFile = File(...),
    camera_id: str = Form(default="老街主入口-01"),
    simulated_stay_seconds: float = Form(default=0.0),
    simulate_time: Optional[str] = Form(default=None),
) -> DetectionResponse:
    t0 = time.perf_counter()
    cfg = db.get_config()
    sim_t = _normalize_simulate_time(simulate_time)
    prompt_active, inactive_reason, eff_time = evaluate_prompt_activation(cfg, check_hhmm=sim_t)

    raw_bytes = await file.read()
    img_bgr = _decode_upload_image(raw_bytes)

    # 即使提示关闭，也记录本次请求但不产生任何提示（避免静默漏记审计）
    if not prompt_active:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec_id = db.create_detection_record(
            camera_id=camera_id,
            mode="single",
            image_count=1,
            prompt_active=False,
            inactive_reason=inactive_reason,
            total_persons=0,
            excluded_normal_count=0,
            alert_count=0,
            processing_ms=elapsed_ms,
            summary={"status": "prompt_inactive", "reason": inactive_reason},
        )
        return DetectionResponse(
            record_id=rec_id,
            camera_id=camera_id,
            mode="single",
            image_count=1,
            prompt_active=False,
            inactive_reason=inactive_reason,
            effective_time=eff_time,
            total_persons=0,
            excluded_normal_count=0,
            observing_stay_count=0,
            alert_count=0,
            processing_ms=round(elapsed_ms, 2),
            alerts=[],
            person_summaries=[],
            compliance_notice=COMPLIANCE_GUARDRAILS["review_policy"],
        )

    res = vision_engine.analyze_image(img_bgr, cfg, save_crops=True)
    img_w, img_h = res["image_size"]
    now_ts = time.time()
    stay_thr = float(cfg["stay_threshold_seconds"])

    pending_alerts: List[Dict[str, Any]] = []
    observing_stay_count = 0

    # 1) 处理全脸遮挡持续停留候选
    if cfg.get("full_face_stay_enabled", True):
        for cand in res["full_face_candidates"]:
            track_info = tracker.update_observation(
                camera_id=camera_id,
                bbox=cand["person_bbox"],
                img_w=img_w,
                img_h=img_h,
                timestamp_s=now_ts,
                confidence=cand["confidence"],
                stay_threshold_seconds=stay_thr,
                simulated_stay_seconds=simulated_stay_seconds if simulated_stay_seconds > 0 else None,
            )
            if track_info["triggered"]:
                pending_alerts.append(
                    {
                        "alert_type": "full_face_stay",
                        "alert_label": "全脸遮挡并持续停留（待人工复核）",
                        "confidence": cand["confidence"],
                        "stay_seconds": track_info["duration_seconds"],
                        "package_ratio": 0.0,
                        "bbox": cand["head_bbox"],
                        "crop_url": cand["crop_url"],
                        "explanation": (
                            f"检测到全脸遮挡（头套/全脸面具）目标持续停留约 "
                            f"{int(track_info['duration_seconds'])} 秒（阈值 {int(stay_thr)} 秒），"
                            f"已排除正常露脸与普通口罩/帽子装束，请值班人员人工复核。"
                        ),
                    }
                )
            else:
                observing_stay_count += 1

    # 2) 处理携带超大件不明包裹候选
    if cfg.get("oversized_package_enabled", True):
        for pkg in res["oversized_pkg_candidates"]:
            pending_alerts.append(
                {
                    "alert_type": "oversized_package",
                    "alert_label": "携带超大件不明包裹（待人工复核）",
                    "confidence": pkg["confidence"],
                    "stay_seconds": 0.0,
                    "package_ratio": pkg["area_ratio"],
                    "bbox": pkg["bbox"],
                    "crop_url": pkg["crop_url"],
                    "explanation": (
                        f"检测到携带超大件不明包裹（包裹/人体面积比 {pkg['area_ratio']:.2f}，"
                        f"高于阈值 {cfg['package_ratio_threshold']:.2f}，已区分普通背包与手提袋），"
                        f"请值班人员人工复核。"
                    ),
                }
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rec_id = db.create_detection_record(
        camera_id=camera_id,
        mode="single",
        image_count=1,
        prompt_active=True,
        inactive_reason=None,
        total_persons=res["total_persons"],
        excluded_normal_count=res["excluded_normal_count"],
        alert_count=len(pending_alerts),
        processing_ms=elapsed_ms,
        summary={
            "observing_stay_count": observing_stay_count,
            "person_summaries": res["person_summaries"],
        },
    )

    saved_alerts = [
        db.insert_alert(record_id=rec_id, camera_id=camera_id, **item)
        for item in pending_alerts
    ]

    return DetectionResponse(
        record_id=rec_id,
        camera_id=camera_id,
        mode="single",
        image_count=1,
        prompt_active=True,
        inactive_reason=None,
        effective_time=eff_time,
        total_persons=res["total_persons"],
        excluded_normal_count=res["excluded_normal_count"],
        observing_stay_count=observing_stay_count,
        alert_count=len(saved_alerts),
        processing_ms=round(elapsed_ms, 2),
        alerts=saved_alerts,
        person_summaries=res["person_summaries"],
        compliance_notice=COMPLIANCE_GUARDRAILS["review_policy"],
    )


@app.post("/api/detect/sequence", response_model=DetectionResponse)
async def detect_image_sequence(
    files: List[UploadFile] = File(...),
    camera_id: str = Form(default="老街主入口-01"),
    frame_interval_seconds: float = Form(default=45.0),
    simulate_time: Optional[str] = Form(default=None),
) -> DetectionResponse:
    """多张时间序列图片连续分析：精确计算全脸遮挡目标的连续停留时长。"""
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传 1 张图片")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="单次时间序列最多支持 20 张图片")

    t0 = time.perf_counter()
    cfg = db.get_config()
    sim_t = _normalize_simulate_time(simulate_time)
    prompt_active, inactive_reason, eff_time = evaluate_prompt_activation(cfg, check_hhmm=sim_t)

    if not prompt_active:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec_id = db.create_detection_record(
            camera_id=camera_id,
            mode="sequence",
            image_count=len(files),
            prompt_active=False,
            inactive_reason=inactive_reason,
            total_persons=0,
            excluded_normal_count=0,
            alert_count=0,
            processing_ms=elapsed_ms,
            summary={"status": "prompt_inactive", "reason": inactive_reason},
        )
        return DetectionResponse(
            record_id=rec_id,
            camera_id=camera_id,
            mode="sequence",
            image_count=len(files),
            prompt_active=False,
            inactive_reason=inactive_reason,
            effective_time=eff_time,
            total_persons=0,
            excluded_normal_count=0,
            observing_stay_count=0,
            alert_count=0,
            processing_ms=round(elapsed_ms, 2),
            alerts=[],
            person_summaries=[],
            compliance_notice=COMPLIANCE_GUARDRAILS["review_policy"],
        )

    # 独立序列使用隔离的会话前缀，避免与旧会话混淆
    seq_camera_key = f"{camera_id}#seq-{int(time.time())}"
    base_ts = time.time()
    stay_thr = float(cfg["stay_threshold_seconds"])

    total_persons_max = 0
    excluded_normal_total = 0
    observing_stay_count = 0
    triggered_sessions: Dict[str, Dict[str, Any]] = {}
    best_pkg_alert: Optional[Dict[str, Any]] = None
    last_summaries: List[Dict[str, Any]] = []

    for idx, f in enumerate(files):
        raw_bytes = await f.read()
        img_bgr = _decode_upload_image(raw_bytes)
        res = vision_engine.analyze_image(img_bgr, cfg, save_crops=True)
        img_w, img_h = res["image_size"]
        frame_ts = base_ts + idx * max(1.0, float(frame_interval_seconds))

        total_persons_max = max(total_persons_max, res["total_persons"])
        excluded_normal_total += res["excluded_normal_count"]
        last_summaries = res["person_summaries"]

        if cfg.get("full_face_stay_enabled", True):
            for cand in res["full_face_candidates"]:
                track_info = tracker.update_observation(
                    camera_id=seq_camera_key,
                    bbox=cand["person_bbox"],
                    img_w=img_w,
                    img_h=img_h,
                    timestamp_s=frame_ts,
                    confidence=cand["confidence"],
                    stay_threshold_seconds=stay_thr,
                )
                if track_info["triggered"]:
                    triggered_sessions[track_info["session_id"]] = {
                        "alert_type": "full_face_stay",
                        "alert_label": "全脸遮挡并持续停留（待人工复核）",
                        "confidence": cand["confidence"],
                        "stay_seconds": track_info["duration_seconds"],
                        "package_ratio": 0.0,
                        "bbox": cand["head_bbox"],
                        "crop_url": cand["crop_url"],
                        "explanation": (
                            f"连续 {track_info['frame_count']} 帧检测到全脸遮挡目标在同一区域持续停留约 "
                            f"{int(track_info['duration_seconds'])} 秒（阈值 {int(stay_thr)} 秒），"
                            f"请值班人员人工复核。"
                        ),
                    }
                else:
                    observing_stay_count += 1

        if cfg.get("oversized_package_enabled", True):
            for pkg in res["oversized_pkg_candidates"]:
                if best_pkg_alert is None or pkg["confidence"] > best_pkg_alert["confidence"]:
                    best_pkg_alert = {
                        "alert_type": "oversized_package",
                        "alert_label": "携带超大件不明包裹（待人工复核）",
                        "confidence": pkg["confidence"],
                        "stay_seconds": 0.0,
                        "package_ratio": pkg["area_ratio"],
                        "bbox": pkg["bbox"],
                        "crop_url": pkg["crop_url"],
                        "explanation": (
                            f"在时间序列画面中检测到携带超大件不明包裹（面积比 {pkg['area_ratio']:.2f}，"
                            f"高于阈值 {cfg['package_ratio_threshold']:.2f}），请值班人员人工复核。"
                        ),
                    }

    pending_alerts = list(triggered_sessions.values())
    if best_pkg_alert is not None:
        pending_alerts.append(best_pkg_alert)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rec_id = db.create_detection_record(
        camera_id=camera_id,
        mode="sequence",
        image_count=len(files),
        prompt_active=True,
        inactive_reason=None,
        total_persons=total_persons_max,
        excluded_normal_count=excluded_normal_total,
        alert_count=len(pending_alerts),
        processing_ms=elapsed_ms,
        summary={
            "frame_interval_seconds": frame_interval_seconds,
            "observing_stay_count": observing_stay_count,
            "person_summaries": last_summaries,
        },
    )

    saved_alerts = [
        db.insert_alert(record_id=rec_id, camera_id=camera_id, **item)
        for item in pending_alerts
    ]

    return DetectionResponse(
        record_id=rec_id,
        camera_id=camera_id,
        mode="sequence",
        image_count=len(files),
        prompt_active=True,
        inactive_reason=None,
        effective_time=eff_time,
        total_persons=total_persons_max,
        excluded_normal_count=excluded_normal_total,
        observing_stay_count=observing_stay_count,
        alert_count=len(saved_alerts),
        processing_ms=round(elapsed_ms, 2),
        alerts=saved_alerts,
        person_summaries=last_summaries,
        compliance_notice=COMPLIANCE_GUARDRAILS["review_policy"],
    )


@app.get("/api/samples")
def list_dataset_samples() -> Dict[str, Any]:
    """返回本地自测数据集中的代表性测试样例，供前端一键加载测试。"""
    manifest_path = DATASET_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"items": []}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"items": data.get("samples", [])}


@app.get("/api/samples/{category}/{filename}")
def get_dataset_sample_file(category: str, filename: str) -> FileResponse:
    if ".." in category or ".." in filename or "/" in category or "\\" in category:
        raise HTTPException(status_code=400, detail="非法路径参数")
    target = (DATASET_DIR / category / filename).resolve()
    if not str(target).startswith(str(DATASET_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="样例图片不存在")
    return FileResponse(str(target))


# 若前端已构建至 frontend/dist，则直接由 FastAPI 托管（一键启动友好）
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path.startswith("crops/"):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8008, reload=False)
