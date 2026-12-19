"""SQLite 持久化层（data/app.db）。

持久化内容：
- system_config: 提示总开关（默认关闭）、分类开关、生效时段与阈值
- switch_audit_logs: 开关与时段变更审计日志
- stay_sessions: 全脸遮挡持续停留追踪会话状态
- detection_records: 历史检测批次记录
- review_alerts: 命中目标人工复核提示记录
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from backend.config import DB_PATH, DEFAULT_CONFIG


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_hhmm() -> str:
    return datetime.now().strftime("%H:%M")


def parse_hhmm_minutes(hhmm: str) -> int:
    hh, mm = map(int, hhmm.strip().split(":"))
    return hh * 60 + mm


def is_within_schedule(start_hhmm: str, end_hhmm: str, check_hhmm: Optional[str] = None) -> bool:
    """判断 check_hhmm 是否在 [start_hhmm, end_hhmm] 生效时段内，支持跨午夜时段。"""
    current_str = check_hhmm or now_hhmm()
    cur = parse_hhmm_minutes(current_str)
    start = parse_hhmm_minutes(start_hhmm)
    end = parse_hhmm_minutes(end_hhmm)
    if start == end:
        return True
    if start < end:
        return start <= cur <= end
    # 跨午夜，如 22:00 - 06:00
    return cur >= start or cur <= end


def evaluate_prompt_activation(
    config: Dict[str, Any], check_hhmm: Optional[str] = None
) -> Tuple[bool, Optional[str], str]:
    """根据当前配置和检查时间判断提示功能是否处于生效状态。

    Returns:
        (is_active, inactive_reason, effective_time_hhmm)
    """
    eff_time = check_hhmm or now_hhmm()
    if not config.get("master_enabled", False):
        return (
            False,
            "提示总开关当前为关闭状态（默认关闭，需值班人员在特定时段手动开启）",
            eff_time,
        )
    if not (
        config.get("full_face_stay_enabled", True)
        or config.get("oversized_package_enabled", True)
    ):
        return (
            False,
            "两类子提示开关均已关闭，当前不产生人工复核提示",
            eff_time,
        )
    if config.get("schedule_enabled", False):
        start_t = config.get("schedule_start", "18:00")
        end_t = config.get("schedule_end", "23:00")
        if not is_within_schedule(start_t, end_t, eff_time):
            return (
                False,
                f"当前时段（{eff_time}）不在设定的生效时段（{start_t} - {end_t}）内，提示自动静默",
                eff_time,
            )
    return (True, None, eff_time)


class DatabaseManager:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS system_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    master_enabled INTEGER NOT NULL DEFAULT 0,
                    full_face_stay_enabled INTEGER NOT NULL DEFAULT 1,
                    oversized_package_enabled INTEGER NOT NULL DEFAULT 1,
                    schedule_enabled INTEGER NOT NULL DEFAULT 0,
                    schedule_start TEXT NOT NULL DEFAULT '18:00',
                    schedule_end TEXT NOT NULL DEFAULT '23:00',
                    stay_threshold_seconds INTEGER NOT NULL DEFAULT 120,
                    package_ratio_threshold REAL NOT NULL DEFAULT 0.28,
                    confidence_threshold REAL NOT NULL DEFAULT 0.52,
                    updated_by TEXT NOT NULL DEFAULT '系统默认初始化',
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS switch_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operator_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    prev_state_json TEXT NOT NULL,
                    new_state_json TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS stay_sessions (
                    session_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    first_seen_ts REAL NOT NULL,
                    last_seen_ts REAL NOT NULL,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    frame_count INTEGER NOT NULL DEFAULT 1,
                    bbox_json TEXT NOT NULL,
                    last_confidence REAL NOT NULL DEFAULT 0.0,
                    triggered INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'observing',
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    image_count INTEGER NOT NULL DEFAULT 1,
                    prompt_active INTEGER NOT NULL DEFAULT 0,
                    inactive_reason TEXT,
                    total_persons INTEGER NOT NULL DEFAULT 0,
                    excluded_normal_count INTEGER NOT NULL DEFAULT 0,
                    alert_count INTEGER NOT NULL DEFAULT 0,
                    processing_ms REAL NOT NULL DEFAULT 0.0,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS review_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id INTEGER NOT NULL,
                    camera_id TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    alert_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    stay_seconds REAL NOT NULL DEFAULT 0.0,
                    package_ratio REAL NOT NULL DEFAULT 0.0,
                    bbox_json TEXT NOT NULL,
                    crop_url TEXT,
                    explanation TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewer_name TEXT,
                    review_note TEXT,
                    reviewed_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (record_id) REFERENCES detection_records(id)
                )
                """
            )
            # 确保默认配置行存在，且默认 master_enabled = 0（关闭）
            row = cur.execute("SELECT id FROM system_config WHERE id = 1").fetchone()
            if row is None:
                ts = now_iso()
                cur.execute(
                    """
                    INSERT INTO system_config (
                        id, master_enabled, full_face_stay_enabled, oversized_package_enabled,
                        schedule_enabled, schedule_start, schedule_end,
                        stay_threshold_seconds, package_ratio_threshold, confidence_threshold,
                        updated_by, updated_at
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(DEFAULT_CONFIG["master_enabled"]),
                        int(DEFAULT_CONFIG["full_face_stay_enabled"]),
                        int(DEFAULT_CONFIG["oversized_package_enabled"]),
                        int(DEFAULT_CONFIG["schedule_enabled"]),
                        DEFAULT_CONFIG["schedule_start"],
                        DEFAULT_CONFIG["schedule_end"],
                        DEFAULT_CONFIG["stay_threshold_seconds"],
                        DEFAULT_CONFIG["package_ratio_threshold"],
                        DEFAULT_CONFIG["confidence_threshold"],
                        DEFAULT_CONFIG["updated_by"],
                        ts,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO switch_audit_logs (
                        operator_name, action, prev_state_json, new_state_json, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "系统默认初始化",
                        "INIT_DEFAULT_OFF",
                        json.dumps({}, ensure_ascii=False),
                        json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                        "系统首次初始化，提示总开关保持默认关闭（OFF）",
                        ts,
                    ),
                )

    def get_config(self) -> Dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM system_config WHERE id = 1").fetchone()
            assert row is not None
            return {
                "master_enabled": bool(row["master_enabled"]),
                "full_face_stay_enabled": bool(row["full_face_stay_enabled"]),
                "oversized_package_enabled": bool(row["oversized_package_enabled"]),
                "schedule_enabled": bool(row["schedule_enabled"]),
                "schedule_start": row["schedule_start"],
                "schedule_end": row["schedule_end"],
                "stay_threshold_seconds": int(row["stay_threshold_seconds"]),
                "package_ratio_threshold": float(row["package_ratio_threshold"]),
                "confidence_threshold": float(row["confidence_threshold"]),
                "updated_by": row["updated_by"],
                "updated_at": row["updated_at"],
            }

    def update_config(
        self, updates: Dict[str, Any], operator_name: str, reason: str
    ) -> Dict[str, Any]:
        prev = self.get_config()
        new_cfg = dict(prev)
        editable_fields = [
            "master_enabled",
            "full_face_stay_enabled",
            "oversized_package_enabled",
            "schedule_enabled",
            "schedule_start",
            "schedule_end",
            "stay_threshold_seconds",
            "package_ratio_threshold",
            "confidence_threshold",
        ]
        changed_keys = []
        for k in editable_fields:
            if k in updates and updates[k] is not None and updates[k] != prev[k]:
                new_cfg[k] = updates[k]
                changed_keys.append(k)

        ts = now_iso()
        new_cfg["updated_by"] = operator_name
        new_cfg["updated_at"] = ts

        if "master_enabled" in changed_keys:
            action = "ENABLE_MASTER_PROMPT" if new_cfg["master_enabled"] else "DISABLE_MASTER_PROMPT"
        elif any(k.startswith("schedule_") for k in changed_keys):
            action = "UPDATE_SCHEDULE"
        elif changed_keys:
            action = "UPDATE_RULES"
        else:
            action = "NOOP_SAVE"

        with self.connect() as conn:
            conn.execute(
                """
                UPDATE system_config SET
                    master_enabled = ?,
                    full_face_stay_enabled = ?,
                    oversized_package_enabled = ?,
                    schedule_enabled = ?,
                    schedule_start = ?,
                    schedule_end = ?,
                    stay_threshold_seconds = ?,
                    package_ratio_threshold = ?,
                    confidence_threshold = ?,
                    updated_by = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    int(new_cfg["master_enabled"]),
                    int(new_cfg["full_face_stay_enabled"]),
                    int(new_cfg["oversized_package_enabled"]),
                    int(new_cfg["schedule_enabled"]),
                    new_cfg["schedule_start"],
                    new_cfg["schedule_end"],
                    int(new_cfg["stay_threshold_seconds"]),
                    float(new_cfg["package_ratio_threshold"]),
                    float(new_cfg["confidence_threshold"]),
                    operator_name,
                    ts,
                ),
            )
            conn.execute(
                """
                INSERT INTO switch_audit_logs (
                    operator_name, action, prev_state_json, new_state_json, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    operator_name,
                    action,
                    json.dumps(prev, ensure_ascii=False),
                    json.dumps(new_cfg, ensure_ascii=False),
                    reason or "值班人员手动调整配置",
                    ts,
                ),
            )
        return new_cfg

    def list_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM switch_audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                result.append(
                    {
                        "id": r["id"],
                        "operator_name": r["operator_name"],
                        "action": r["action"],
                        "prev_state": json.loads(r["prev_state_json"]),
                        "new_state": json.loads(r["new_state_json"]),
                        "reason": r["reason"],
                        "created_at": r["created_at"],
                    }
                )
            return result

    def create_detection_record(
        self,
        camera_id: str,
        mode: str,
        image_count: int,
        prompt_active: bool,
        inactive_reason: Optional[str],
        total_persons: int,
        excluded_normal_count: int,
        alert_count: int,
        processing_ms: float,
        summary: Dict[str, Any],
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detection_records (
                    camera_id, mode, image_count, prompt_active, inactive_reason,
                    total_persons, excluded_normal_count, alert_count,
                    processing_ms, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    mode,
                    image_count,
                    int(prompt_active),
                    inactive_reason,
                    total_persons,
                    excluded_normal_count,
                    alert_count,
                    round(processing_ms, 2),
                    json.dumps(summary, ensure_ascii=False),
                    now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def insert_alert(
        self,
        record_id: int,
        camera_id: str,
        alert_type: str,
        alert_label: str,
        confidence: float,
        stay_seconds: float,
        package_ratio: float,
        bbox: List[int],
        crop_url: Optional[str],
        explanation: str,
    ) -> Dict[str, Any]:
        ts = now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_alerts (
                    record_id, camera_id, alert_type, alert_label, confidence,
                    stay_seconds, package_ratio, bbox_json, crop_url,
                    explanation, review_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    record_id,
                    camera_id,
                    alert_type,
                    alert_label,
                    round(float(confidence), 4),
                    round(float(stay_seconds), 1),
                    round(float(package_ratio), 4),
                    json.dumps(bbox),
                    crop_url,
                    explanation,
                    ts,
                ),
            )
            alert_id = int(cur.lastrowid)
        return {
            "id": alert_id,
            "record_id": record_id,
            "camera_id": camera_id,
            "alert_type": alert_type,
            "alert_label": alert_label,
            "confidence": round(float(confidence), 4),
            "stay_seconds": round(float(stay_seconds), 1),
            "package_ratio": round(float(package_ratio), 4),
            "bbox": bbox,
            "crop_url": crop_url,
            "explanation": explanation,
            "review_status": "pending",
            "reviewer_name": None,
            "review_note": None,
            "reviewed_at": None,
            "created_at": ts,
        }

    def list_alerts(
        self,
        status: Optional[str] = None,
        alert_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM review_alerts WHERE 1=1"
        params: List[Any] = []
        if status and status != "all":
            query += " AND review_status = ?"
            params.append(status)
        if alert_type and alert_type != "all":
            query += " AND alert_type = ?"
            params.append(alert_type)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_alert(r) for r in rows]

    def update_alert_review(
        self, alert_id: int, review_status: str, reviewer_name: str, review_note: str
    ) -> Optional[Dict[str, Any]]:
        ts = now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE review_alerts
                SET review_status = ?, reviewer_name = ?, review_note = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (review_status, reviewer_name, review_note, ts, alert_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM review_alerts WHERE id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row) if row else None

    def list_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_records ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "camera_id": r["camera_id"],
                    "mode": r["mode"],
                    "image_count": r["image_count"],
                    "prompt_active": bool(r["prompt_active"]),
                    "inactive_reason": r["inactive_reason"],
                    "total_persons": r["total_persons"],
                    "excluded_normal_count": r["excluded_normal_count"],
                    "alert_count": r["alert_count"],
                    "processing_ms": r["processing_ms"],
                    "summary": json.loads(r["summary_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def upsert_stay_session(
        self,
        session_id: str,
        camera_id: str,
        first_seen_ts: float,
        last_seen_ts: float,
        duration_seconds: float,
        frame_count: int,
        bbox: List[int],
        last_confidence: float,
        triggered: bool,
        status: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO stay_sessions (
                    session_id, camera_id, first_seen_ts, last_seen_ts,
                    duration_seconds, frame_count, bbox_json, last_confidence,
                    triggered, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    last_seen_ts = excluded.last_seen_ts,
                    duration_seconds = excluded.duration_seconds,
                    frame_count = excluded.frame_count,
                    bbox_json = excluded.bbox_json,
                    last_confidence = excluded.last_confidence,
                    triggered = excluded.triggered,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    camera_id,
                    first_seen_ts,
                    last_seen_ts,
                    round(duration_seconds, 1),
                    frame_count,
                    json.dumps(bbox),
                    round(last_confidence, 4),
                    int(triggered),
                    status,
                    now_iso(),
                ),
            )

    def list_stay_sessions(self, camera_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if camera_id:
                rows = conn.execute(
                    "SELECT * FROM stay_sessions WHERE camera_id = ? ORDER BY last_seen_ts DESC LIMIT ?",
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM stay_sessions ORDER BY last_seen_ts DESC LIMIT ?", (limit,)
                ).fetchall()
            return [
                {
                    "session_id": r["session_id"],
                    "camera_id": r["camera_id"],
                    "first_seen_ts": r["first_seen_ts"],
                    "last_seen_ts": r["last_seen_ts"],
                    "duration_seconds": r["duration_seconds"],
                    "frame_count": r["frame_count"],
                    "bbox": json.loads(r["bbox_json"]),
                    "last_confidence": r["last_confidence"],
                    "triggered": bool(r["triggered"]),
                    "status": r["status"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def clear_stay_sessions(self, camera_id: Optional[str] = None) -> int:
        with self.connect() as conn:
            if camera_id:
                cur = conn.execute("DELETE FROM stay_sessions WHERE camera_id = ?", (camera_id,))
            else:
                cur = conn.execute("DELETE FROM stay_sessions")
            return cur.rowcount

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            total_records = conn.execute("SELECT COUNT(*) FROM detection_records").fetchone()[0]
            total_persons = conn.execute("SELECT COALESCE(SUM(total_persons), 0) FROM detection_records").fetchone()[0]
            excluded_normal = conn.execute(
                "SELECT COALESCE(SUM(excluded_normal_count), 0) FROM detection_records"
            ).fetchone()[0]
            total_alerts = conn.execute("SELECT COUNT(*) FROM review_alerts").fetchone()[0]
            pending_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE review_status = 'pending'"
            ).fetchone()[0]
            confirmed_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE review_status = 'confirmed'"
            ).fetchone()[0]
            fp_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE review_status = 'false_positive'"
            ).fetchone()[0]
            handled_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE review_status = 'handled'"
            ).fetchone()[0]
            full_face_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE alert_type = 'full_face_stay'"
            ).fetchone()[0]
            pkg_alerts = conn.execute(
                "SELECT COUNT(*) FROM review_alerts WHERE alert_type = 'oversized_package'"
            ).fetchone()[0]
            active_sessions = conn.execute(
                "SELECT COUNT(*) FROM stay_sessions WHERE status IN ('observing', 'triggered')"
            ).fetchone()[0]
            return {
                "total_records": total_records,
                "total_persons": total_persons,
                "excluded_normal_count": excluded_normal,
                "total_alerts": total_alerts,
                "pending_alerts": pending_alerts,
                "confirmed_alerts": confirmed_alerts,
                "false_positive_alerts": fp_alerts,
                "handled_alerts": handled_alerts,
                "full_face_stay_alerts": full_face_alerts,
                "oversized_package_alerts": pkg_alerts,
                "active_stay_sessions": active_sessions,
            }

    @staticmethod
    def _row_to_alert(r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": r["id"],
            "record_id": r["record_id"],
            "camera_id": r["camera_id"],
            "alert_type": r["alert_type"],
            "alert_label": r["alert_label"],
            "confidence": r["confidence"],
            "stay_seconds": r["stay_seconds"],
            "package_ratio": r["package_ratio"],
            "bbox": json.loads(r["bbox_json"]),
            "crop_url": r["crop_url"],
            "explanation": r["explanation"],
            "review_status": r["review_status"],
            "reviewer_name": r["reviewer_name"],
            "review_note": r["review_note"],
            "reviewed_at": r["reviewed_at"],
            "created_at": r["created_at"],
        }
