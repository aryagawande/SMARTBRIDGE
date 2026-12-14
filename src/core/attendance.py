"""Scenario 1: Sustained-presence automated attendance tracker."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.config import AttendanceConfig
from src.models import AttendanceRecord, AttendanceStatus, FaceObservation


def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0 else 0.0


class SustainedAttendanceTracker:
    """Tracks participants over time and marks attendance only upon sustained presence.

    Prevents single-frame false positives from walk-bys or transient noise detections.
    """

    def __init__(self, config: AttendanceConfig | None = None) -> None:
        self.config = config or AttendanceConfig()
        self._records: Dict[str, AttendanceRecord] = {}
        self._next_id = 1
        self._last_tick_s: Optional[float] = None
        self._transient_ignored_count = 0

    def reset(self) -> None:
        self._records.clear()
        self._next_id = 1
        self._last_tick_s = None
        self._transient_ignored_count = 0

    def update(
        self,
        observations: List[FaceObservation],
        timestamp_s: float,
        wall_time: Optional[str] = None,
    ) -> Dict[str, FaceObservation]:
        """Match observations to existing participant tracks and update attendance states.

        Returns mapping {participant_id: matched FaceObservation} for the current frame.
        """
        now_wall = wall_time or datetime.now().strftime("%H:%M:%S")
        dt = (
            max(0.0, timestamp_s - self._last_tick_s)
            if self._last_tick_s is not None
            else 0.0
        )
        self._last_tick_s = timestamp_s

        # Increment total observation frames for active (non-departed) tracks
        for rec in self._records.values():
            if rec.status != AttendanceStatus.DEPARTED:
                rec.total_frames_since_first_seen += 1

        matched_obs: Dict[str, FaceObservation] = {}
        used_tracks = set()
        used_obs = set()

        # Build candidate pairs scored by IoU and centroid distance
        pairs: List[Tuple[float, str, int]] = []
        for pid, rec in self._records.items():
            if rec.bbox is None:
                continue
            # Allow re-identifying departed tracks if they return near their previous seat
            pcx, pcy = _bbox_center(rec.bbox)
            for idx, obs in enumerate(observations):
                ocx, ocy = _bbox_center(obs.bbox)
                dist = math.hypot(pcx - ocx, pcy - ocy)
                iou = _bbox_iou(rec.bbox, obs.bbox)
                if iou >= self.config.min_iou_match or dist <= self.config.max_match_distance_px:
                    score = iou * 2.0 - (dist / max(1.0, self.config.max_match_distance_px))
                    pairs.append((score, pid, idx))

        pairs.sort(key=lambda t: t[0], reverse=True)

        for _, pid, idx in pairs:
            if pid in used_tracks or idx in used_obs:
                continue
            used_tracks.add(pid)
            used_obs.add(idx)

            obs = observations[idx]
            rec = self._records[pid]
            rec.bbox = obs.bbox
            rec.frames_seen += 1
            rec.last_seen_s = timestamp_s
            rec.last_seen_wall = now_wall
            rec.cumulative_presence_s = round(rec.cumulative_presence_s + dt, 2)

            if rec.status == AttendanceStatus.DEPARTED:
                rec.status = (
                    AttendanceStatus.PRESENT
                    if rec.confirmed_at_s is not None
                    else AttendanceStatus.CANDIDATE
                )

            self._evaluate_confirmation(rec, timestamp_s, now_wall)
            matched_obs[pid] = obs

        # Create new candidate tracks for unmatched observations
        for idx, obs in enumerate(observations):
            if idx in used_obs:
                continue
            pid = f"P-{self._next_id:02d}"
            self._next_id += 1
            rec = AttendanceRecord(
                participant_id=pid,
                display_label=f"Participant {pid}",
                status=AttendanceStatus.CANDIDATE,
                first_seen_s=timestamp_s,
                last_seen_s=timestamp_s,
                confirmed_at_s=None,
                cumulative_presence_s=0.0,
                frames_seen=1,
                total_frames_since_first_seen=1,
                first_seen_wall=now_wall,
                confirmed_at_wall=None,
                last_seen_wall=now_wall,
                bbox=obs.bbox,
            )
            self._evaluate_confirmation(rec, timestamp_s, now_wall)
            self._records[pid] = rec
            matched_obs[pid] = obs

        # Handle tracks not seen in this frame
        for pid, rec in self._records.items():
            if pid in used_tracks or pid in matched_obs:
                continue
            absence = timestamp_s - rec.last_seen_s
            if absence > self.config.occlusion_grace_seconds:
                if rec.confirmed_at_s is None and rec.status == AttendanceStatus.CANDIDATE:
                    rec.status = AttendanceStatus.TRANSIENT
                    self._transient_ignored_count += 1
                elif rec.confirmed_at_s is not None:
                    rec.status = AttendanceStatus.DEPARTED

        return matched_obs

    def _evaluate_confirmation(
        self, rec: AttendanceRecord, timestamp_s: float, wall_time: str
    ) -> None:
        if rec.confirmed_at_s is not None:
            rec.status = AttendanceStatus.PRESENT
            return

        elapsed_since_first = timestamp_s - rec.first_seen_s
        sustained_enough = (
            rec.cumulative_presence_s >= self.config.sustained_presence_seconds
            or (
                elapsed_since_first >= self.config.sustained_presence_seconds
                and rec.presence_ratio >= self.config.min_detection_ratio
            )
        )
        if sustained_enough and rec.frames_seen >= 3:
            rec.status = AttendanceStatus.PRESENT
            rec.confirmed_at_s = round(timestamp_s, 2)
            rec.confirmed_at_wall = wall_time

    def rename_participant(self, participant_id: str, new_label: str) -> bool:
        rec = self._records.get(participant_id)
        if not rec or not new_label.strip():
            return False
        rec.display_label = new_label.strip()
        return True

    def get_records(self, include_transient: bool = True) -> List[AttendanceRecord]:
        records = list(self._records.values())
        if not include_transient:
            records = [r for r in records if r.status != AttendanceStatus.TRANSIENT]
        return sorted(records, key=lambda r: r.first_seen_s)

    def counts(self) -> Dict[str, int]:
        present = sum(
            1
            for r in self._records.values()
            if r.status in (AttendanceStatus.PRESENT, AttendanceStatus.DEPARTED)
            and r.confirmed_at_s is not None
        )
        active = sum(
            1
            for r in self._records.values()
            if r.status in (AttendanceStatus.PRESENT, AttendanceStatus.CANDIDATE)
        )
        verifying = sum(
            1 for r in self._records.values() if r.status == AttendanceStatus.CANDIDATE
        )
        transient = sum(
            1 for r in self._records.values() if r.status == AttendanceStatus.TRANSIENT
        )
        return {
            "confirmed_present": present,
            "active_tracked": active,
            "verifying": verifying,
            "transient_ignored": transient,
        }
