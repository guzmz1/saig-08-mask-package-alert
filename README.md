# 特殊装束与遮面提示系统（SAIG #08）

> **任务归属**：江岸区公安分局 / T01 公共安全视觉 AI / #08 特殊装束与遮面提示（全脸遮挡与超大件包裹提示）  
> **运行形态**：前后端分离（FastAPI + Vite 独立前端）· SQLite 本地持久化 · 100% 本地离线运行 · 默认端口 `8008`

---

## 一、核心目标与合规红线

老街与热门文旅步行街日常存在大量汉服、cosplay、拍照造型、帽子、普通医用口罩、普通背包与手提袋等正常游玩场景。本系统**不干扰正常游客游玩**，仅聚焦以下两类需要值班人员“看一眼”人工复核的极少数情况：

1. **全脸遮挡并持续停留**：识别头套、全脸面具等全脸封闭遮挡目标，并结合多帧时间序列（或停留时长参数）判定是否在同一区域持续停留超过设定阈值（默认 `120` 秒）；
2. **携带超大件不明包裹**：结合人体与包裹尺寸比例及视觉语义特征，识别超大纸箱、大编织袋、超大不明包裹，明确区分普通双肩包与手提袋。

### 绝对遵守的五大合规红线

- **提示默认关闭（OFF）**：系统首次初始化及默认配置下，总提示开关为关闭状态；仅由值班人员在重点时段手动开启，支持分类开关、生效时段配置（含跨午夜时段），每次变更均写入 SQLite 操作审计日志。
- **不做人脸识别与身份比对**：全程不提取人脸生物特征、不连接任何身份库、不输出任何个人身份信息；停留追踪仅基于纯空间点位边界框匹配。
- **不按服装风格/民族/宗教打标签**：对汉服、cosplay、帽子、普通口罩等正常游玩状态统一自动排除且不提示，绝不输出任何服装风格、民族或宗教标签。
- **仅作人工复核提示**：所有命中结果均进入“人工复核工作台”，由值班人员手动标记“确认有效 / 标记误报 / 标记已处置”，系统绝不自动定性、绝不自动处置。
- **100% 本地离线运行**：全部模型权重与 SQLite 数据库均存于本地，不向任何第三方云端服务上传图像。

---

## 二、项目架构与目录说明

```text
08/
├── backend/                     # FastAPI 后端服务（端口 8008）
│   ├── main.py                  # REST API、多帧序列分析与静态托管入口
│   ├── config.py                # 全局配置、默认关闭策略与合规红线常量
│   ├── database.py              # SQLite 持久化（配置、审计日志、检测历史、停留会话、人工复核）
│   ├── detector.py              # 离线视觉引擎（YOLOv11n + YOLOv11n-pose + OpenCLIP ViT-B/32）
│   ├── tracker.py               # 纯位置空间停留时长追踪器
│   └── schemas.py               # Pydantic 请求/响应模型
├── frontend/                    # 独立前端工程（Vite 6 + 响应式布局 + 明暗主题）
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── main.js              # 开关时段控制、审计日志、单图/序列检测、人工复核工作台
│       ├── api.js               # 后端 API 封装
│       └── styles.css           # Light/Dark 主题变量（localStorage 持久化）+ 390px 移动端适配
├── models/                      # 本地离线模型权重目录（见 models/README.md）
├── dataset/                     # 合规本地离线自测数据集（32 组样本 + manifest.json）
├── results/
│   └── eval_report.json         # evaluate.py 实测输出报告
├── deliverables/
│   ├── 一页说明.md              # 一页交付说明文档
│   └── screenshots/             # 5 张端到端验收截图（浅色/深色/人工复核/390px 移动端）
├── data/
│   ├── app.db                   # SQLite 持久化数据库
│   └── crops/                   # 命中目标局部复核截图
├── evaluate.py                  # 自动化离线评测脚本
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── start.bat                    # Windows 一键启动脚本
└── start.sh                     # Linux / macOS 一键启动脚本
```

---

## 三、模型来源、论文引用、许可证与硬件要求

### 1. 离线视觉模型清单

| 模型 | 权重文件 | 作用 | 官方链接 | 许可证 |
| :--- | :--- | :--- | :--- | :--- |
| **Ultralytics YOLOv11n** | `models/yolo11n.pt` | 行人、背包、手提袋、行李箱等目标检测 | https://github.com/ultralytics/ultralytics | AGPL-3.0 |
| **Ultralytics YOLOv11n-pose** | `models/yolo11n-pose.pt` | 人体 17 关键点提取，定位头部 ROI 并辅助识别背影/露脸关键点 | https://docs.ultralytics.com/tasks/pose/ | AGPL-3.0 |
| **OpenCLIP ViT-B/32** | `models/open_clip/vit_b_32_local.pt` | 头部全脸遮挡与正常露脸/普通口罩/帽子/背影的零样本语义区分，以及超大件不明包裹双重语义校验 | https://github.com/mlfoundations/open_clip | MIT |

### 2. 学术论文引用

- **YOLO11**: Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
- **CLIP**: Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. https://arxiv.org/abs/2103.00020
- **OpenCLIP**: Ilharco, G., Wortsman, M., Wightman, R., Gordon, C., Carlini, N., Taori, R., ... & Schmidt, L. (2021). *OpenCLIP*. https://doi.org/10.5281/zenodo.5143773

### 3. 硬件与运行环境要求

- **最低配置（已实测通过）**：x86_64 4 核 CPU、8 GB 内存、无需独立 GPU（纯 CPU 推理，单样本/序列平均耗时 `660 ms`）。
- **推荐配置**：8 核 CPU 或 NVIDIA GPU（支持 CUDA 时可加速至 `< 100 ms/帧`）、16 GB 内存、2 GB 可用磁盘空间（含本地离线模型权重）。
- **软件环境**：Python 3.12+、Node.js 20+（用于构建前端，也可直接通过 Docker Compose 一键部署）。

---

## 四、算法方案与防误报机制

1. **全脸遮挡持续停留判定**：
   - 使用 `YOLOv11n-pose` 定位人体与头面部关键点，裁剪头部 ROI；
   - 融合三路信号：`OpenCLIP ViT-B/32` 零样本语义（显式包含“普通医用口罩露眼”“帽子露脸”“正常游玩露脸”“行人背影后脑勺头发”作为正常负类边界）+ YCrCb 肤色空间上下半脸可见度分析 + 关键点可见度；
   - 当检测到上半脸（额头/眼部）明显肤色或判定为行人背影时，主动抑制触发；
   - 通过 `StayDurationTracker`（SQLite `stay_sessions` 表持久化）按空间位置 IoU/中心距离累计同一目标停留时长，仅在 `duration_seconds >= stay_threshold_seconds`（默认 120s）时生成复核提示，短暂停留保持静默观察。
2. **携带超大件不明包裹判定**：
   - 结合 `YOLOv11n` 箱包检测与行人携带区紧凑前景提议，计算包裹与人体的面积比（`area_ratio`）、高度比与宽度比，自动过滤普通小背包与手提袋；
   - 对“行人+包裹联合上下文”与“包裹局部图”执行 `OpenCLIP ViT-B/32` 双重语义校验，显式排除街道墙面背景、宽大衣裙、普通双肩包与小手提袋。

---

## 五、测试素材来源与实测评测结果

### 1. 测试素材合规来源

自测数据集 `dataset/` 共 **32 组样本**（详见 `dataset/manifest.json`），全部来源于公开许可图库（Wikimedia Commons CC/Public Domain 公开照片，如头套、搬运超大纸箱、汉服、普通双肩包游客）及本地无隐私合规街景测试素材，不采集真实路人隐私信息。

### 2. 离线实测指标（`python evaluate.py` -> `results/eval_report.json`）

| 评测维度 | 验收标准 | 实测结果 | 是否达标 |
| :--- | :--- | :--- | :--- |
| 全脸遮挡并持续停留召回率（含多帧序列） | 准确识别 | **80.0%（4/5）** | 达标 |
| 全脸遮挡短暂停留对照（30s < 120s 阈值） | 不误触发 | **100% 静默（2/2）** | 达标 |
| 携带超大件不明包裹召回率 | 准确识别 | **80.0%（4/5）** | 达标 |
| 正常游玩装束误报率（汉服/cosplay/帽子/普通口罩/普通背包） | **≤ 5.0%** | **0.0%（0/20）**（汉服/cosplay `0/10`，帽子/口罩/背包 `0/10`） | **优异达标** |
| 默认关闭、手动开关、生效时段（含跨午夜）与审计日志 | 全部可用 | **100% 通过** | 达标 |
| 纯 CPU 离线平均耗时 | 本地离线可用 | **660.0 ms** | 达标 |

---

## 六、一键部署与运行方式

### 方式 1：Windows 一键启动（默认端口 `8008`）

```bat
start.bat
```

### 方式 2：Linux / macOS 一键启动

```bash
chmod +x start.sh
./start.sh
```

### 方式 3：Docker Compose 一键离线部署

```bash
docker compose up --build -d
```

启动后浏览器访问：`http://127.0.0.1:8008`（支持桌面端与 390px 手机端访问，顶部提供 Light/Dark 明暗主题切换）。

### 独立前端开发模式（可选）

```bash
cd frontend
npm install
npm run dev
```

### 运行离线评测脚本

```bash
python evaluate.py
```

---

## 工程审查合规与 AI 辅助开发声明

- **工程审查达标项**：本项目具备完整前后端代码结构（前端不直连数据库，统一经后端 API 交互）、真实 **SQLite** 本地数据持久化、**明暗主题切换**与**手机端响应式适配**，并提供一键启动脚本。
- **核心技术栈**：人体关键点引导头部/携物局部区域识别 + 默认关闭手动开启策略 + SQLite。
- **AI 辅助开发声明**：本项目在架构设计、前后端代码迭代、文档整理与演示样图制作过程中使用了生成式 AI（GPT 等工具）辅助开发；所有核心推理与持久化逻辑均由作者在本地真实运行验证。演示用合成图均显式标注「AI 生成」。
- **隐私与使用红线**：100% 本地离线运行，绝不上传第三方云端；**不做人脸识别、不做身份比对、不做自动定性与处置**，所有结果仅作人工复核辅助提示，禁用真实监控图片。
