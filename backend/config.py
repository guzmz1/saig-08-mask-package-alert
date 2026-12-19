"""全局配置与红线合规常量。

本模块仅面向：
1) 全脸遮挡（头套、全脸面具）并持续停留
2) 携带超大件不明包裹
所有结果仅作人工复核提示，不做人脸识别，不按服装风格/民族/宗教打标签，默认关闭提示。
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
DB_PATH = DATA_DIR / "app.db"

YOLO_DET_WEIGHTS = MODELS_DIR / "yolo11n.pt"
YOLO_POSE_WEIGHTS = MODELS_DIR / "yolo11n-pose.pt"
OPENCLIP_WEIGHTS = MODELS_DIR / "open_clip" / "vit_b_32_local.pt"

# 默认提示配置：启动与初始化必须保持关闭状态（OFF）
DEFAULT_CONFIG = {
    "master_enabled": False,
    "full_face_stay_enabled": True,
    "oversized_package_enabled": True,
    "schedule_enabled": False,
    "schedule_start": "18:00",
    "schedule_end": "23:00",
    "stay_threshold_seconds": 120,
    "package_ratio_threshold": 0.28,
    "confidence_threshold": 0.52,
    "updated_by": "系统默认初始化",
}

# 系统合规红线声明（只读展示，不可通过接口关闭）
COMPLIANCE_GUARDRAILS = {
    "system_name": "特殊装束与遮面提示系统",
    "order_id": "#08",
    "offline_only": True,
    "face_recognition_enabled": False,
    "identity_matching_enabled": False,
    "auto_disposition_enabled": False,
    "clothing_style_tagging_enabled": False,
    "default_prompt_state": "OFF",
    "review_policy": "所有命中结果仅作人工复核提示，系统不自动定性、不自动处置",
    "normal_play_exclusion": "对汉服、cosplay、帽子、普通口罩、普通背包与手提袋等正常游玩状态自动排除不提示",
}

DATA_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)
