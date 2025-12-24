from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# COCO keypoints: 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear
HEAD_KP = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class PipelineConfig:
    pose_model: str = "yolo11l-pose.pt"
    cls_weights_path: str = "models/helmet_cls_best.pt"

    pose_conf: float = 0.25
    kp_thr: float = 0.35
    pad: float = 0.55
    fallback_top: float = 0.35

    cls_imgsz: int = 224


@dataclass(frozen=True)
class HelmetDetection:
    person_idx: int
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class PipelineResult:
    detections: List[HelmetDetection]
    annotated_bgr: np.ndarray


def bgr_from_pil(img) -> np.ndarray:
    """PIL RGB -> OpenCV BGR uint8."""
    rgb = np.array(img)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def pil_from_bgr(bgr: np.ndarray):
    """OpenCV BGR -> PIL RGB."""
    from PIL import Image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def head_box_from_pose_result(
    r,
    person_idx: int,
    kp_thr: float,
    pad: float,
    fallback_top: float,
) -> Tuple[int, int, int, int]:
    """
    Возвращает bbox головы (x1,y1,x2,y2) в пикселях.
    Если keypoints головы плохие — берём верхнюю часть bbox человека.
    """
    img_h, img_w = r.orig_img.shape[:2]

    bx1, by1, bx2, by2 = r.boxes.xyxy[person_idx].cpu().numpy()
    bw, bh = (bx2 - bx1), (by2 - by1)

    def fallback() -> Tuple[int, int, int, int]:
        y2 = by1 + float(fallback_top) * float(bh)
        return int(bx1), int(by1), int(bx2), int(y2)

    if r.keypoints is None:
        return fallback()

    kxy = r.keypoints.xy[person_idx].cpu().numpy()  # (17,2)
    kcf = r.keypoints.conf[person_idx].cpu().numpy()  # (17,)

    pts = []
    for k in HEAD_KP:
        if k < len(kcf) and float(kcf[k]) >= float(kp_thr):
            pts.append(kxy[k])

    if len(pts) < 2:
        return fallback()

    pts_arr = np.array(pts, dtype=np.float32)
    x1, y1 = pts_arr.min(axis=0)
    x2, y2 = pts_arr.max(axis=0)

    w = float(x2 - x1)
    h = float(y2 - y1)
    s = max(w, h) * (1.0 + float(pad))
    cx = float(x1 + x2) / 2.0
    cy = float(y1 + y2) / 2.0

    x1 = _clamp(cx - s / 2.0, 0, img_w - 1)
    x2 = _clamp(cx + s / 2.0, 0, img_w - 1)
    y1 = _clamp(cy - s / 2.0, 0, img_h - 1)
    y2 = _clamp(cy + s / 2.0, 0, img_h - 1)
    return int(x1), int(y1), int(x2), int(y2)


def draw_label_box(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, label: str, conf: float) -> None:
    """
    Аккуратная отрисовка: тонкая рамка + тонкий шрифт + полупрозрачная плашка.
    """
    h, w = img_bgr.shape[:2]

    box_th = max(1, round(min(h, w) / 900))  # 1-2 обычно
    font_scale = min(0.65, max(0.35, min(h, w) / 1400))
    text_th = max(1, box_th)

    color = (0, 200, 0) if label == "helmet" else (40, 40, 255)

    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, box_th, lineType=cv2.LINE_AA)

    text = f"{label} {conf:.2f}"
    (tw, th_text), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_th)

    pad = 3
    bx1 = x1
    by2 = y1
    by1 = max(0, by2 - th_text - baseline - pad * 2)
    bx2 = min(w - 1, bx1 + tw + pad * 2)

    overlay = img_bgr.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1, lineType=cv2.LINE_AA)
    alpha = 0.22
    img_bgr[:] = cv2.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0)

    cv2.putText(
        img_bgr,
        text,
        (bx1 + pad, by2 - baseline - pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        text_th,
        cv2.LINE_AA,
    )


class HelmetPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

        cls_path = Path(cfg.cls_weights_path)
        if not cls_path.exists():
            raise FileNotFoundError(f"Classification weights not found: {cls_path.resolve()}")

        self.pose = YOLO(cfg.pose_model)
        self.cls_model = YOLO(str(cls_path))

    def _classify_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        pr = self.cls_model.predict(source=crop_bgr, imgsz=self.cfg.cls_imgsz, verbose=False)[0]
        top1 = int(pr.probs.top1)
        conf = float(pr.probs.top1conf)
        label = str(pr.names[top1])
        return label, conf

    def predict(self, img_bgr: np.ndarray) -> PipelineResult:
        r = self.pose.predict(source=img_bgr, conf=self.cfg.pose_conf, verbose=False)[0]
        annotated = r.orig_img.copy()

        detections: List[HelmetDetection] = []

        if r.boxes is None or len(r.boxes) == 0:
            return PipelineResult(detections=detections, annotated_bgr=annotated)

        for i in range(len(r.boxes)):
            x1, y1, x2, y2 = head_box_from_pose_result(
                r,
                i,
                kp_thr=self.cfg.kp_thr,
                pad=self.cfg.pad,
                fallback_top=self.cfg.fallback_top,
            )
            crop = annotated[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            label, conf = self._classify_crop(crop)
            draw_label_box(annotated, x1, y1, x2, y2, label, conf)
            detections.append(
                HelmetDetection(
                    person_idx=i,
                    label=label,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        return PipelineResult(detections=detections, annotated_bgr=annotated)


