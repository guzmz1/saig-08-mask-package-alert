# 本地离线模型权重说明

本系统坚持 **100% 本地离线推理**，不向任何第三方云端服务上传图像。请将以下开源模型权重放置在本目录中：

| 模型文件 | 模型架构 | 用途 | 官方来源与许可证 |
| :--- | :--- | :--- | :--- |
| `models/yolo11n.pt` | Ultralytics YOLOv11n | 行人、背包、手提包、行李箱及大型包裹候选框检测 | [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0) |
| `models/yolo11n-pose.pt` | Ultralytics YOLOv11n-pose | 人体 17 关键点（鼻、双耳、双眼、双肩）提取，精确定位头部 ROI 并排除非人目标 | [Ultralytics YOLO11 Pose](https://docs.ultralytics.com/tasks/pose/) (AGPL-3.0) |
| `models/open_clip/vit_b_32_local.pt` | OpenCLIP ViT-B/32 (LAION-2B / OpenAI 兼容权重) | 头部全脸遮挡与正常装束（汉服/cosplay/帽子/普通口罩）零样本语义区分，以及超大件不明包裹语义校验 | [OpenCLIP](https://github.com/mlfoundations/open_clip) (MIT) |

> 说明：大体积 `.pt` 权重文件未直接提交至 Git 仓库，部署环境中已随本地 `models/` 目录预置，或可按上表官方链接离线放入。
