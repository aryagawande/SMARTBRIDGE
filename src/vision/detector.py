"""Offline participant face detection, privacy blurring, and multi-target tracking."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.models import FaceObservation
from src.vision.head_pose_motion import compute_roi_motion, estimate_head_pose


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x_left = max(ax, bx)
    y_top = max(ay, by)
    x_right = min(ax + aw, bx + bw)
    y_bottom = min(ay + ah, by + bh)

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    inter = float((x_right - x_left) * (y_bottom - y_top))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0 else 0.0


def _deduplicate_boxes(
    boxes: List[Tuple[int, int, int, int, bool]], iou_thresh: float = 0.35
) -> List[Tuple[int, int, int, int, bool]]:
    """Keep frontal detections over overlapping profile detections."""
    # Sort frontal first, then larger boxes
    ordered = sorted(boxes, key=lambda b: (1 if b[4] else 0, b[2] * b[3]), reverse=True)
    kept: List[Tuple[int, int, int, int, bool]] = []
    for cand in ordered:
        cand_box = cand[:4]
        if any(_iou(cand_box, k[:4]) > iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


class OfflineVisionAnalyzer:
    """Offline OpenCV Haar-cascade detector + head pose & motion analyzer."""

    def __init__(self) -> None:
        cascades_dir = cv2.data.haarcascades
        self.frontal_cascade = cv2.CascadeClassifier(
            cascades_dir + "haarcascade_frontalface_default.xml"
        )
        self.profile_cascade = cv2.CascadeClassifier(
            cascades_dir + "haarcascade_profileface.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cascades_dir + "haarcascade_eye.xml"
        )
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def analyze_frame(self, frame_bgr: np.ndarray) -> List[FaceObservation]:
        """Detect participants in frame_bgr and estimate head pose & motion."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        h_img, w_img = gray.shape[:2]
        min_face = max(36, int(min(h_img, w_img) * 0.07))

        raw_boxes: List[Tuple[int, int, int, int, bool]] = []

        if not self.frontal_cascade.empty():
            frontal = self.frontal_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(min_face, min_face),
            )
            for x, y, w, h in frontal:
                raw_boxes.append((int(x), int(y), int(w), int(h), True))

        # Check left & right profile faces only if helpful to catch turned-away participants
        if not self.profile_cascade.empty():
            profiles_left = self.profile_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(min_face, min_face),
            )
            for x, y, w, h in profiles_left:
                raw_boxes.append((int(x), int(y), int(w), int(h), False))

            flipped = cv2.flip(gray_eq, 1)
            profiles_right = self.profile_cascade.detectMultiScale(
                flipped,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(min_face, min_face),
            )
            for x, y, w, h in profiles_right:
                orig_x = w_img - int(x) - int(w)
                raw_boxes.append((orig_x, int(y), int(w), int(h), False))

        merged = _deduplicate_boxes(raw_boxes)
        observations: List[FaceObservation] = []

        for x, y, w, h, is_frontal in merged:
            bbox = (x, y, w, h)
            pose_score, eye_count, yaw_label = estimate_head_pose(
                gray_eq, bbox, is_frontal, self.eye_cascade
            )
            motion = compute_roi_motion(self._prev_gray, gray, bbox)
            observations.append(
                FaceObservation(
                    bbox=bbox,
                    is_frontal=is_frontal,
                    eyes_detected=eye_count,
                    head_pose_score=pose_score,
                    motion_score=motion,
                    yaw_label=yaw_label,
                )
            )

        self._prev_gray = gray
        return observations

    @staticmethod
    def annotate_frame(
        frame_bgr: np.ndarray,
        overlays: List[Dict],
        blur_faces: bool = True,
    ) -> np.ndarray:
        """Render privacy-preserving bounding boxes and status overlays onto a copy of frame_bgr."""
        canvas = frame_bgr.copy()
        h_img, w_img = canvas.shape[:2]

        for item in overlays:
            bbox = item.get("bbox")
            if not bbox:
                continue
            x, y, w, h = bbox
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w_img, x + w), min(h_img, y + h)
            if x1 <= x0 or y1 <= y0:
                continue

            if blur_faces:
                roi = canvas[y0:y1, x0:x1]
                ksize = max(15, (min(w, h) // 3) | 1)
                canvas[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (ksize, ksize), 0)

            status = item.get("status", "Verifying")
            eng_score = item.get("engagement_score", 0.0)
            label = item.get("label", "Participant")
            yaw = item.get("yaw_label", "")

            if status == "Present":
                color = (46, 204, 113) if eng_score >= 60 else (243, 156, 18)
            elif status == "Verifying":
                color = (52, 152, 219)
            else:
                color = (149, 165, 166)

            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            text = f"{label} | {status} | {eng_score:.0f}% ({yaw})"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tag_y0 = max(0, y0 - th - 10)
            cv2.rectangle(canvas, (x0, tag_y0), (min(w_img, x0 + tw + 8), y0), color, -1)
            cv2.putText(
                canvas,
                text,
                (x0 + 4, max(12, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        return canvas
