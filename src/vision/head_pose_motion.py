"""Head pose estimation (offline cascade + eye geometry) and ROI movement analysis."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def estimate_head_pose(
    gray_frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    is_frontal: bool,
    eye_cascade: cv2.CascadeClassifier,
) -> Tuple[float, int, str]:
    """Estimate head pose alignment score [0.0..1.0], eye count, and yaw label.

    Uses offline Haar eye detection inside the upper face ROI and eye-center symmetry
    relative to the face bounding box to classify frontal attention vs angled/turned pose.
    """
    if not is_frontal:
        return 0.28, 0, "Turned Away"

    x, y, w, h = bbox
    frame_h, frame_w = gray_frame.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(frame_w, x + w)
    y1 = min(frame_h, y + max(1, int(h * 0.62)))

    if x1 - x0 < 20 or y1 - y0 < 20 or eye_cascade.empty():
        return 0.65, 0, "Center"

    upper_face = gray_frame[y0:y1, x0:x1]
    min_eye = max(10, int(min(w, h) * 0.14))
    eyes = eye_cascade.detectMultiScale(
        upper_face,
        scaleFactor=1.12,
        minNeighbors=4,
        minSize=(min_eye, min_eye),
    )

    eye_count = int(len(eyes))
    if eye_count >= 2:
        # Take the two largest eye detections and measure horizontal symmetry
        sorted_eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        centers_x = [e[0] + e[2] / 2.0 for e in sorted_eyes]
        avg_cx = sum(centers_x) / 2.0
        face_cx = (x1 - x0) / 2.0
        lateral_offset = abs(avg_cx - face_cx) / max(1.0, (x1 - x0) / 2.0)

        # Vertical position check (looking strongly down shifts eyes lower)
        centers_y = [e[1] + e[3] / 2.0 for e in sorted_eyes]
        avg_cy_norm = (sum(centers_y) / 2.0) / max(1.0, float(y1 - y0))

        symmetry_penalty = min(0.35, lateral_offset * 0.45)
        pitch_penalty = 0.15 if avg_cy_norm > 0.72 else 0.0
        score = max(0.55, min(1.0, 0.96 - symmetry_penalty - pitch_penalty))
        label = "Center" if lateral_offset < 0.22 and pitch_penalty == 0.0 else "Angled"
        return round(score, 3), 2, label

    if eye_count == 1:
        ex, _, ew, _ = eyes[0]
        eye_cx = ex + ew / 2.0
        face_cx = (x1 - x0) / 2.0
        offset = abs(eye_cx - face_cx) / max(1.0, (x1 - x0) / 2.0)
        score = max(0.45, min(0.76, 0.74 - offset * 0.25))
        return round(score, 3), 1, "Angled"

    # Frontal face contour detected, but eyes not clearly visible (e.g. looking down / glasses glare)
    return 0.52, 0, "Looking Down"


def compute_roi_motion(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> float:
    """Compute normalized motion score [0.0..1.0] in an expanded ROI around a participant."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0

    x, y, w, h = bbox
    frame_h, frame_w = curr_gray.shape[:2]
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.30)

    x0 = max(0, x - pad_x)
    y0 = max(0, y - int(h * 0.10))
    x1 = min(frame_w, x + w + pad_x)
    y1 = min(frame_h, y + h + pad_y)

    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0

    prev_roi = prev_gray[y0:y1, x0:x1]
    curr_roi = curr_gray[y0:y1, x0:x1]
    diff = cv2.absdiff(curr_roi, prev_roi)

    # Suppress tiny sensor/compression noise (< 8 intensity levels)
    _, thresh = cv2.threshold(diff, 8, 255, cv2.THRESH_TOZERO)
    mean_norm = float(np.mean(thresh)) / 255.0

    # Map typical subtle classroom motion (0.005 .. 0.08) smoothly to [0..1]
    scaled = min(1.0, mean_norm * 14.0)
    return round(scaled, 4)
