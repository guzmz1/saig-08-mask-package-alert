"""全本地离线视觉分析引擎（YOLOv11n + YOLOv11n-pose + OpenCLIP ViT-B/32）。

核心职责：
1. 全脸遮挡（头套、全脸面具）识别 + 持续停留判定；
2. 携带超大件不明包裹识别（人体-包裹几何比例 + OpenCLIP 语义校验，排除普通背包/手提袋）；
3. 明确排除汉服、cosplay、帽子、普通口罩等正常游玩状态（不输出任何服装风格/民族/宗教标签）。

合规声明：
- 完全本地离线运行，不调用任何外部云端 API；
- 绝不做人脸识别、绝不提取身份特征、绝不输出身份信息；
- 所有命中结果仅作人工复核提示。
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from ultralytics import YOLO

from backend.config import (
    CROPS_DIR,
    OPENCLIP_WEIGHTS,
    YOLO_DET_WEIGHTS,
    YOLO_POSE_WEIGHTS,
)

# COCO 类别索引
COCO_PERSON = 0
COCO_BAG_CLASSES = {24, 26, 28}  # backpack, handbag, suitcase

# OpenCLIP 零样本语义提示词（仅用于技术侧区分“全脸封闭遮挡”与“正常露脸/常规配饰”，不向外部输出任何服装风格标签）
FULL_FACE_POSITIVE_PROMPTS = [
    "a close-up of a person wearing a full-face balaclava ski mask covering eyes nose and mouth",
    "a person wearing a full-face opaque mask or helmet completely hiding the whole face",
    "a person with a black fabric hood covering the entire head and face",
    "a person wearing a full-head mask obscuring all facial features",
]

FULL_FACE_NORMAL_PROMPTS = [
    "a close-up of a person with a clearly visible bare human face outdoors",
    "a person wearing a surgical face mask with eyes eyebrows and forehead clearly visible",
    "a person wearing a baseball cap or sun hat with a visible human face",
    "a tourist smiling with uncovered face wearing traditional costume or cosplay",
    "a person wearing eyeglasses with a visible normal face",
]

OVERSIZED_PKG_POSITIVE_PROMPTS = [
    "a person carrying a huge oversized bulky cardboard box or giant parcel",
    "a person carrying a massive heavy woven sack or huge wrapped bundle",
    "a person hauling an unusually oversized large suitcase or huge unidentified package",
    "a giant bulky brown box or oversized wrapped cargo held by a person",
]

OVERSIZED_PKG_NORMAL_PROMPTS = [
    "a person wearing a small ordinary backpack or light daypack",
    "a person holding a small handbag, tote bag, or small shopping bag",
    "a tourist walking empty-handed without any large package or box",
    "a person holding a small umbrella, folding fan, or camera prop",
]


def _clamp_box(box: Tuple[float, float, float, float], w: int, h: int) -> List[int]:
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    return [x1, y1, x2, y2]


def _box_area(box: List[int]) -> int:
    return max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _box_iou(a: List[int], b: List[int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / float(_box_area(a) + _box_area(b) - inter)


def _skin_ratios_in_head(head_bgr: np.ndarray) -> Tuple[float, float]:
    """计算头部 ROI 上半区（额头+眼部）和下半区（口鼻）的肤色像素比例（YCrCb 空间）。"""
    if head_bgr is None or head_bgr.size == 0:
        return 0.0, 0.0
    h, w = head_bgr.shape[:2]
    if h < 12 or w < 12:
        return 0.0, 0.0
    # 聚焦中心面部区域（排除左右背景边缘）
    cx1, cx2 = int(w * 0.18), int(w * 0.82)
    cy1, cy2 = int(h * 0.12), int(h * 0.92)
    roi = head_bgr[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return 0.0, 0.0

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = (
        (ycrcb[:, :, 0] > 60)
        & (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 175)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 127)
    )
    mid = max(1, mask.shape[0] // 2)
    upper_ratio = float(mask[:mid, :].mean())
    lower_ratio = float(mask[mid:, :].mean())
    return upper_ratio, lower_ratio


class OfflineVisionEngine:
    """线程安全的单例离线视觉推理引擎。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.det_model: Optional[YOLO] = None
        self.pose_model: Optional[YOLO] = None
        self.clip_model: Any = None
        self.clip_preprocess: Any = None
        self.clip_device = torch.device("cpu")
        self._face_text_emb: Optional[torch.Tensor] = None
        self._pkg_text_emb: Optional[torch.Tensor] = None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            for p in (YOLO_DET_WEIGHTS, YOLO_POSE_WEIGHTS, OPENCLIP_WEIGHTS):
                if not p.exists():
                    raise FileNotFoundError(f"缺少本地离线模型权重: {p}")

            self.det_model = YOLO(str(YOLO_DET_WEIGHTS))
            self.pose_model = YOLO(str(YOLO_POSE_WEIGHTS))
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained=str(OPENCLIP_WEIGHTS), device=self.clip_device
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer("ViT-B-32")

            with torch.no_grad():
                face_tokens = tokenizer(FULL_FACE_POSITIVE_PROMPTS + FULL_FACE_NORMAL_PROMPTS)
                face_emb = model.encode_text(face_tokens)
                self._face_text_emb = face_emb / face_emb.norm(dim=-1, keepdim=True)

                pkg_tokens = tokenizer(OVERSIZED_PKG_POSITIVE_PROMPTS + OVERSIZED_PKG_NORMAL_PROMPTS)
                pkg_emb = model.encode_text(pkg_tokens)
                self._pkg_text_emb = pkg_emb / pkg_emb.norm(dim=-1, keepdim=True)

            self.clip_model = model
            self.clip_preprocess = preprocess
            self._loaded = True

    def _clip_binary_score(
        self, bgr_crop: np.ndarray, text_emb: torch.Tensor, pos_count: int
    ) -> float:
        """返回裁剪图在正类 prompt 组上的聚合概率（0.0 ~ 1.0）。"""
        if bgr_crop is None or bgr_crop.size == 0:
            return 0.0
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.clip_preprocess(pil_img).unsqueeze(0).to(self.clip_device)
        with torch.no_grad():
            img_emb = self.clip_model.encode_image(tensor)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            logits = (100.0 * img_emb @ text_emb.T).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        pos_prob = float(probs[:pos_count].sum())
        return max(0.0, min(1.0, pos_prob))

    def _detect_persons_and_bags(
        self, img_bgr: np.ndarray
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """运行 YOLOv11n-pose + YOLOv11n，返回行人列表（含关键点）与箱包候选列表。"""
        h, w = img_bgr.shape[:2]
        persons: List[Dict[str, Any]] = []
        bags: List[Dict[str, Any]] = []

        # 1) Pose 检测人体与关键点
        pose_res = self.pose_model.predict(img_bgr, conf=0.25, verbose=False)[0]
        if pose_res.boxes is not None and len(pose_res.boxes) > 0:
            boxes_xyxy = pose_res.boxes.xyxy.cpu().numpy()
            confs = pose_res.boxes.conf.cpu().numpy()
            kpts_xy = pose_res.keypoints.xy.cpu().numpy() if pose_res.keypoints is not None else None
            kpts_cf = (
                pose_res.keypoints.conf.cpu().numpy()
                if (pose_res.keypoints is not None and pose_res.keypoints.conf is not None)
                else None
            )
            for idx, (b, c) in enumerate(zip(boxes_xyxy, confs)):
                box = _clamp_box(tuple(b), w, h)
                if (box[2] - box[0]) < 24 or (box[3] - box[1]) < 48:
                    continue
                persons.append(
                    {
                        "bbox": box,
                        "conf": float(c),
                        "kpts_xy": kpts_xy[idx] if kpts_xy is not None else None,
                        "kpts_conf": kpts_cf[idx] if kpts_cf is not None else None,
                    }
                )

        # 2) 通用目标检测补充行人及提取箱包候选
        det_res = self.det_model.predict(img_bgr, conf=0.22, verbose=False)[0]
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            boxes_xyxy = det_res.boxes.xyxy.cpu().numpy()
            confs = det_res.boxes.conf.cpu().numpy()
            clss = det_res.boxes.cls.cpu().numpy().astype(int)
            for b, c, cls_id in zip(boxes_xyxy, confs, clss):
                box = _clamp_box(tuple(b), w, h)
                if cls_id == COCO_PERSON:
                    if (box[2] - box[0]) < 24 or (box[3] - box[1]) < 48:
                        continue
                    if not any(_box_iou(box, p["bbox"]) > 0.45 for p in persons):
                        persons.append({"bbox": box, "conf": float(c), "kpts_xy": None, "kpts_conf": None})
                elif cls_id in COCO_BAG_CLASSES:
                    bags.append({"bbox": box, "conf": float(c), "cls_id": int(cls_id), "source": "yolo"})

        return persons, bags

    def _extract_head_roi(
        self, img_bgr: np.ndarray, person: Dict[str, Any]
    ) -> Tuple[List[int], float]:
        """定位行人头部区域，并返回 (head_bbox, pose_face_visible_score)。"""
        h, w = img_bgr.shape[:2]
        px1, py1, px2, py2 = person["bbox"]
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)

        face_vis = 0.0
        kpts_xy = person.get("kpts_xy")
        kpts_cf = person.get("kpts_conf")

        if kpts_xy is not None and kpts_cf is not None and len(kpts_cf) >= 7:
            # COCO pose: 0=nose, 1=l_eye, 2=r_eye, 3=l_ear, 4=r_ear, 5=l_shoulder, 6=r_shoulder
            face_confs = [float(kpts_cf[i]) for i in (0, 1, 2)]
            face_vis = float(np.mean(face_confs))
            valid_head_pts = [kpts_xy[i] for i in range(5) if kpts_cf[i] > 0.35]
            if len(valid_head_pts) >= 2:
                xs = [p[0] for p in valid_head_pts]
                ys = [p[1] for p in valid_head_pts]
                cx = float(np.mean(xs))
                cy = float(np.mean(ys))
                # 估算头部边长
                shoulder_w = (
                    abs(float(kpts_xy[5][0] - kpts_xy[6][0]))
                    if (kpts_cf[5] > 0.35 and kpts_cf[6] > 0.35)
                    else pw * 0.45
                )
                head_size = max(pw * 0.36, ph * 0.16, shoulder_w * 0.72)
                hx1 = cx - head_size * 0.55
                hx2 = cx + head_size * 0.55
                hy1 = max(py1 - head_size * 0.12, cy - head_size * 0.62)
                hy2 = cy + head_size * 0.58
                return _clamp_box((hx1, hy1, hx2, hy2), w, h), face_vis

        # 回退到人体上部区域（全脸头套常导致面部关键点缺失）
        hx1 = px1 + pw * 0.16
        hx2 = px2 - pw * 0.16
        hy1 = py1
        hy2 = py1 + ph * 0.25
        return _clamp_box((hx1, hy1, hx2, hy2), w, h), face_vis

    def _propose_carried_large_objects(
        self, img_bgr: np.ndarray, person_box: List[int], existing_bags: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """在行人周边提取大体积携带物候选框（弥补 COCO 未收录超大纸箱/蛇皮袋/捆扎包裹）。"""
        h, w = img_bgr.shape[:2]
        px1, py1, px2, py2 = person_box
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)
        p_area = float(pw * ph)

        # 行人周围搜索范围（躯干到膝下及左右手臂外延）
        sx1 = max(0, int(px1 - pw * 0.75))
        sx2 = min(w, int(px2 + pw * 0.75))
        sy1 = max(0, int(py1 + ph * 0.18))
        sy2 = min(h, int(py2 + ph * 0.08))
        roi = img_bgr[sy1:sy2, sx1:sx2]
        if roi.size == 0 or roi.shape[0] < 32 or roi.shape[1] < 32:
            return []

        # 通过边缘+闭运算找大块规整包裹（纸箱、大编织袋、大捆扎物）
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 45, 130)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        proposals: List[Dict[str, Any]] = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            area = rw * rh
            if area < p_area * 0.22 or area > p_area * 2.2:
                continue
            if rw < pw * 0.35 or rh < ph * 0.25:
                continue
            gx1, gy1, gx2, gy2 = sx1 + rx, sy1 + ry, sx1 + rx + rw, sy1 + ry + rh
            cbox = [gx1, gy1, gx2, gy2]
            # 排除与整个人体框几乎完全重合的轮廓（那其实是行人自己）
            if _box_iou(cbox, person_box) > 0.72:
                continue
            if any(_box_iou(cbox, eb["bbox"]) > 0.45 for eb in existing_bags):
                continue
            proposals.append({"bbox": cbox, "conf": 0.55, "cls_id": -1, "source": "contour"})
        return proposals

    def _associate_person_bags(
        self, person_box: List[int], all_bags: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """筛选与当前行人空间相邻/重叠（即正在携带）的包裹候选。"""
        px1, py1, px2, py2 = person_box
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)
        # 扩大行人携带区域
        ex1, ey1 = px1 - pw * 0.60, py1 - ph * 0.05
        ex2, ey2 = px2 + pw * 0.60, py2 + ph * 0.12
        associated = []
        for bag in all_bags:
            bx1, by1, bx2, by2 = bag["bbox"]
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            if ex1 <= bcx <= ex2 and ey1 <= bcy <= ey2:
                associated.append(bag)
            else:
                # 若边界框有显著交叠也视为携带
                if _box_iou(person_box, bag["bbox"]) > 0.06:
                    associated.append(bag)
        return associated

    def _save_crop(
        self, img_bgr: np.ndarray, box: List[int], label_color: Tuple[int, int, int]
    ) -> str:
        """保存局部复核截图到 data/crops/ 并返回相对 URL。"""
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = int((x2 - x1) * 0.25)
        pad_y = int((y2 - y1) * 0.20)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

        crop = img_bgr[cy1:cy2, cx1:cx2].copy()
        # 在局部截图上标出目标框（便于值班人员快速复核）
        cv2.rectangle(
            crop,
            (x1 - cx1, y1 - cy1),
            (x2 - cx1, y2 - cy1),
            label_color,
            2,
        )
        fname = f"crop_{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = CROPS_DIR / fname
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return f"/crops/{fname}"

    def analyze_image(
        self,
        img_bgr: np.ndarray,
        config: Dict[str, Any],
        save_crops: bool = True,
    ) -> Dict[str, Any]:
        """对单张图像执行完整检测分析，返回结构化行人摘要与两类候选命中。

        注意：本函数仅返回视觉分析结果，是否真正对外触发“人工复核提示”以及持续停留累加
        由上层业务结合“默认关闭/时段开关”与 StayDurationTracker 统一裁决。
        """
        self.ensure_loaded()
        h, w = img_bgr.shape[:2]
        persons, yolo_bags = self._detect_persons_and_bags(img_bgr)

        conf_thr = float(config.get("confidence_threshold", 0.52))
        pkg_ratio_thr = float(config.get("package_ratio_threshold", 0.28))

        full_face_candidates: List[Dict[str, Any]] = []
        oversized_pkg_candidates: List[Dict[str, Any]] = []
        person_summaries: List[Dict[str, Any]] = []
        excluded_normal_count = 0

        for idx, person in enumerate(persons):
            pbox = person["bbox"]
            p_area = float(_box_area(pbox))
            pw, ph = max(1, pbox[2] - pbox[0]), max(1, pbox[3] - pbox[1])

            # --- 1) 全脸遮挡检测与正常游玩装束排除 ---
            head_box, face_vis = self._extract_head_roi(img_bgr, person)
            head_crop = img_bgr[head_box[1] : head_box[3], head_box[0] : head_box[2]]
            clip_face_pos = self._clip_binary_score(
                head_crop, self._face_text_emb, len(FULL_FACE_POSITIVE_PROMPTS)
            )
            upper_skin, lower_skin = _skin_ratios_in_head(head_crop)
            total_skin = (upper_skin + lower_skin) * 0.5

            # 物理线索：全脸遮挡时上下脸肤色均极低；普通口罩时上半脸（额头+眼部）仍有明显肤色；帽子/汉服/cosplay 裸露肤色更高
            low_skin_score = float(np.clip(1.0 - (upper_skin * 4.5 + lower_skin * 2.5), 0.0, 1.0))
            pose_hidden_score = float(np.clip(1.0 - face_vis * 1.15, 0.0, 1.0))

            fused_face_score = (
                0.68 * clip_face_pos + 0.20 * low_skin_score + 0.12 * pose_hidden_score
            )

            # 明确排除规则：若上半脸（眼部/额头）肤色清晰可见（如普通医用口罩/帽子/汉服/cosplay），则大幅抑制误报
            if upper_skin >= 0.14 or total_skin >= 0.16:
                fused_face_score *= 0.55

            is_full_face_masked = (
                clip_face_pos >= 0.50 and fused_face_score >= conf_thr
            )

            # --- 2) 携带超大件不明包裹检测（区分普通背包/手提袋） ---
            contour_props = self._propose_carried_large_objects(img_bgr, pbox, yolo_bags)
            person_bags = self._associate_person_bags(pbox, yolo_bags + contour_props)

            best_pkg: Optional[Dict[str, Any]] = None
            for bag in person_bags:
                bbox = bag["bbox"]
                b_area = float(_box_area(bbox))
                bw, bh = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
                area_ratio = b_area / p_area
                height_ratio = bh / float(ph)
                width_ratio = bw / float(pw)

                # 几何过滤：普通背包/手提袋尺寸较小，直接排除
                size_exceeded = (
                    area_ratio >= pkg_ratio_thr
                    or (height_ratio >= 0.48 and width_ratio >= 0.45)
                )
                if not size_exceeded:
                    continue

                # 结合“行人+包裹”联合上下文做 OpenCLIP 语义校验
                ux1 = min(pbox[0], bbox[0])
                uy1 = min(pbox[1], bbox[1])
                ux2 = max(pbox[2], bbox[2])
                uy2 = max(pbox[3], bbox[3])
                union_crop = img_bgr[uy1:uy2, ux1:ux2]
                pkg_crop = img_bgr[bbox[1] : bbox[3], bbox[0] : bbox[2]]

                clip_union_pos = self._clip_binary_score(
                    union_crop, self._pkg_text_emb, len(OVERSIZED_PKG_POSITIVE_PROMPTS)
                )
                clip_pkg_pos = self._clip_binary_score(
                    pkg_crop, self._pkg_text_emb, len(OVERSIZED_PKG_POSITIVE_PROMPTS)
                )
                size_bonus = float(np.clip((area_ratio - pkg_ratio_thr) * 0.65, 0.0, 0.18))
                fused_pkg_score = min(
                    0.99, 0.52 * clip_union_pos + 0.36 * clip_pkg_pos + 0.12 + size_bonus
                )

                # 语义过滤：若 OpenCLIP 明确偏向普通背包/手提袋/空手，则不提示
                if max(clip_union_pos, clip_pkg_pos) >= 0.48 and fused_pkg_score >= conf_thr:
                    if best_pkg is None or fused_pkg_score > best_pkg["confidence"]:
                        best_pkg = {
                            "person_index": idx,
                            "bbox": bbox,
                            "union_bbox": [ux1, uy1, ux2, uy2],
                            "confidence": round(fused_pkg_score, 4),
                            "area_ratio": round(area_ratio, 4),
                            "height_ratio": round(height_ratio, 4),
                            "width_ratio": round(width_ratio, 4),
                            "clip_score": round(max(clip_union_pos, clip_pkg_pos), 4),
                            "source": bag["source"],
                        }

            # 汇总该行人的状态（不输出任何服装风格/民族/宗教标签）
            status_tag = "normal_excluded"
            if is_full_face_masked:
                status_tag = "full_face_candidate"
                crop_url = (
                    self._save_crop(img_bgr, head_box, (0, 120, 255)) if save_crops else None
                )
                full_face_candidates.append(
                    {
                        "person_index": idx,
                        "person_bbox": pbox,
                        "head_bbox": head_box,
                        "confidence": round(fused_face_score, 4),
                        "clip_score": round(clip_face_pos, 4),
                        "upper_skin_ratio": round(upper_skin, 4),
                        "crop_url": crop_url,
                    }
                )

            if best_pkg is not None:
                status_tag = (
                    "both_candidates" if is_full_face_masked else "oversized_package_candidate"
                )
                best_pkg["crop_url"] = (
                    self._save_crop(img_bgr, best_pkg["union_bbox"], (0, 69, 255))
                    if save_crops
                    else None
                )
                oversized_pkg_candidates.append(best_pkg)

            if not is_full_face_masked and best_pkg is None:
                excluded_normal_count += 1

            person_summaries.append(
                {
                    "person_index": idx + 1,
                    "bbox": pbox,
                    "status": status_tag,
                    "status_label": (
                        "正常游玩状态（已自动排除，不提示）"
                        if status_tag == "normal_excluded"
                        else "待复核候选（进入规则与时段判定）"
                    ),
                    "full_face_score": round(fused_face_score, 4),
                    "has_oversized_package": best_pkg is not None,
                    "package_ratio": best_pkg["area_ratio"] if best_pkg else 0.0,
                }
            )

        return {
            "image_size": [w, h],
            "total_persons": len(persons),
            "excluded_normal_count": excluded_normal_count,
            "full_face_candidates": full_face_candidates,
            "oversized_pkg_candidates": oversized_pkg_candidates,
            "person_summaries": person_summaries,
        }


# 全局单例推理引擎
vision_engine = OfflineVisionEngine()
