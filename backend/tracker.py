"""全脸遮挡持续停留追踪模块。

仅基于空间位置（点位边界框中心距离 / IoU）跟踪同一摄像头下全脸遮挡目标的停留时长，
绝对不提取人脸特征，不做任何身份识别或跨摄像头身份比对。
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Optional, Tuple

from backend.database import DatabaseManager


def _bbox_iou(a: List[int], b: List[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _norm_center_dist(a: List[int], b: List[int], img_w: int, img_h: int) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    diag = math.hypot(max(1, img_w), max(1, img_h))
    return math.hypot(acx - bcx, acy - bcy) / diag


class StayDurationTracker:
    """持久化停留追踪器：支持单图带停留参数与多帧时间序列图片追踪。"""

    def __init__(self, db: DatabaseManager, expire_gap_seconds: float = 600.0) -> None:
        self.db = db
        self.expire_gap_seconds = expire_gap_seconds

    def update_observation(
        self,
        camera_id: str,
        bbox: List[int],
        img_w: int,
        img_h: int,
        timestamp_s: float,
        confidence: float,
        stay_threshold_seconds: float,
        simulated_stay_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """更新一次全脸遮挡观测，返回当前停留会话及是否达到提示阈值。"""
        if simulated_stay_seconds is not None and simulated_stay_seconds > 0:
            # 单图验证/序列模拟模式：使用显式传入的停留时长
            duration = float(simulated_stay_seconds)
            triggered = duration >= stay_threshold_seconds
            sid = f"{camera_id}-sim-{uuid.uuid4().hex[:8]}"
            self.db.upsert_stay_session(
                session_id=sid,
                camera_id=camera_id,
                first_seen_ts=timestamp_s - duration,
                last_seen_ts=timestamp_s,
                duration_seconds=duration,
                frame_count=max(2, int(duration // 30) + 1),
                bbox=bbox,
                last_confidence=confidence,
                triggered=triggered,
                status="triggered" if triggered else "observing",
            )
            return {
                "session_id": sid,
                "duration_seconds": duration,
                "frame_count": max(2, int(duration // 30) + 1),
                "triggered": triggered,
            }

        sessions = self.db.list_stay_sessions(camera_id=camera_id, limit=25)
        matched: Optional[Dict[str, Any]] = None
        best_score = -1.0
        for s in sessions:
            gap = timestamp_s - float(s["last_seen_ts"])
            if gap < -1.0 or gap > self.expire_gap_seconds:
                continue
            iou = _bbox_iou(bbox, s["bbox"])
            dist = _norm_center_dist(bbox, s["bbox"], img_w, img_h)
            if iou >= 0.25 or dist <= 0.14:
                score = iou + max(0.0, 0.2 - dist)
                if score > best_score:
                    best_score = score
                    matched = s

        if matched is not None:
            first_ts = float(matched["first_seen_ts"])
            duration = max(0.0, timestamp_s - first_ts)
            frame_count = int(matched["frame_count"]) + 1
            triggered = duration >= stay_threshold_seconds
            sid = matched["session_id"]
            self.db.upsert_stay_session(
                session_id=sid,
                camera_id=camera_id,
                first_seen_ts=first_ts,
                last_seen_ts=timestamp_s,
                duration_seconds=duration,
                frame_count=frame_count,
                bbox=bbox,
                last_confidence=confidence,
                triggered=triggered,
                status="triggered" if triggered else "observing",
            )
            return {
                "session_id": sid,
                "duration_seconds": duration,
                "frame_count": frame_count,
                "triggered": triggered,
            }

        # 新建观测会话（首帧停留时长为 0，持续观察不立即触发提示）
        sid = f"{camera_id}-{uuid.uuid4().hex[:8]}"
        self.db.upsert_stay_session(
            session_id=sid,
            camera_id=camera_id,
            first_seen_ts=timestamp_s,
            last_seen_ts=timestamp_s,
            duration_seconds=0.0,
            frame_count=1,
            bbox=bbox,
            last_confidence=confidence,
            triggered=False,
            status="observing",
        )
        return {
            "session_id": sid,
            "duration_seconds": 0.0,
            "frame_count": 1,
            "triggered": False,
        }
