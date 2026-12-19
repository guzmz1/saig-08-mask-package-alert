"""Pydantic 数据模型定义。"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ConfigUpdateRequest(BaseModel):
    master_enabled: Optional[bool] = None
    full_face_stay_enabled: Optional[bool] = None
    oversized_package_enabled: Optional[bool] = None
    schedule_enabled: Optional[bool] = None
    schedule_start: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    schedule_end: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    stay_threshold_seconds: Optional[int] = Field(default=None, ge=10, le=1800)
    package_ratio_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.80)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.30, le=0.95)
    operator_name: str = Field(default="值班员", min_length=1, max_length=64)
    reason: str = Field(default="值班人员手动调整提示策略", max_length=200)

    @field_validator("schedule_start", "schedule_end")
    @classmethod
    def validate_hhmm(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        hh, mm = map(int, v.split(":"))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError("时间格式必须为 HH:MM（00:00 - 23:59）")
        return v


class ReviewUpdateRequest(BaseModel):
    review_status: str = Field(..., pattern=r"^(pending|confirmed|false_positive|handled)$")
    reviewer_name: str = Field(default="值班员", min_length=1, max_length=64)
    review_note: str = Field(default="", max_length=300)


class AlertItem(BaseModel):
    id: Optional[int] = None
    record_id: Optional[int] = None
    camera_id: str
    alert_type: str
    alert_label: str
    confidence: float
    stay_seconds: float = 0.0
    package_ratio: float = 0.0
    bbox: List[int]
    crop_url: Optional[str] = None
    explanation: str
    review_status: str = "pending"
    reviewer_name: Optional[str] = None
    review_note: Optional[str] = None
    reviewed_at: Optional[str] = None
    created_at: Optional[str] = None


class DetectionResponse(BaseModel):
    record_id: int
    camera_id: str
    mode: str
    image_count: int
    prompt_active: bool
    inactive_reason: Optional[str] = None
    effective_time: str
    total_persons: int
    excluded_normal_count: int
    observing_stay_count: int = 0
    alert_count: int
    processing_ms: float
    alerts: List[AlertItem]
    person_summaries: List[Dict[str, Any]]
    compliance_notice: str
