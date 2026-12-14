"""Session orchestration for live, recorded, and simulated classroom feeds."""

from __future__ import annotations

import csv
import io
import json
import math
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.audio.processor import OfflineAudioProcessor
from src.config import SystemConfig
from src.core.agent import TeachingSuggestionAgent
from src.core.attendance import SustainedAttendanceTracker
from src.core.engagement import MultimodalEngagementEngine
from src.models import (
    AttendanceRecord,
    AudioSnapshot,
    ClassroomTickMetrics,
    FaceObservation,
    ParticipantSessionAnalytics,
    SessionMetadata,
    TeachingSuggestion,
    TimeIntervalSummary,
)
from src.storage.database import OfflineSessionDatabase
from src.vision.detector import OfflineVisionAnalyzer


class ClassroomSessionOrchestrator:
    """Coordinates vision, audio, attendance, engagement, AI agent, and local storage."""

    def __init__(
        self,
        config: SystemConfig | None = None,
        db: OfflineSessionDatabase | None = None,
    ) -> None:
        self.config = config or SystemConfig()
        self.db = db or OfflineSessionDatabase()
        self.vision = OfflineVisionAnalyzer()
        self.audio_processor = OfflineAudioProcessor(self.config.audio)
        self.attendance = SustainedAttendanceTracker(self.config.attendance)
        self.engagement = MultimodalEngagementEngine(self.config.engagement)
        self.agent = TeachingSuggestionAgent(self.config.privacy)
        self.metadata = self._new_metadata("Untitled Session", "Live Webcam + Mic")

    @staticmethod
    def _new_metadata(title: str, source_mode: str) -> SessionMetadata:
        return SessionMetadata(
            session_id=f"SES-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
            title=title,
            source_mode=source_mode,
        )

    def reset_session(self, title: str, source_mode: str) -> None:
        self.vision.reset()
        self.attendance.reset()
        self.engagement.reset()
        self.agent.reset()
        self.metadata = self._new_metadata(title, source_mode)

    def process_frame_step(
        self,
        frame_bgr: np.ndarray,
        audio_snapshot: AudioSnapshot,
        timestamp_s: float,
        wall_time: Optional[str] = None,
        blur_faces: Optional[bool] = None,
    ) -> Tuple[np.ndarray, ClassroomTickMetrics, List[TeachingSuggestion]]:
        """Process one multimodal frame + audio step and return annotated frame & metrics."""
        obs_list = self.vision.analyze_frame(frame_bgr)
        return self._process_observations_step(
            frame_bgr=frame_bgr,
            observations=obs_list,
            audio_snapshot=audio_snapshot,
            timestamp_s=timestamp_s,
            wall_time=wall_time,
            blur_faces=blur_faces,
        )

    def _process_observations_step(
        self,
        frame_bgr: Optional[np.ndarray],
        observations: List[FaceObservation],
        audio_snapshot: AudioSnapshot,
        timestamp_s: float,
        wall_time: Optional[str] = None,
        blur_faces: Optional[bool] = None,
    ) -> Tuple[Optional[np.ndarray], ClassroomTickMetrics, List[TeachingSuggestion]]:
        matched = self.attendance.update(observations, timestamp_s, wall_time=wall_time)
        counts = self.attendance.counts()
        tick = self.engagement.process_tick(
            timestamp_s=timestamp_s,
            matched_observations=matched,
            audio=audio_snapshot,
            attendance_counts=counts,
            wall_time=wall_time,
        )
        intervals = self.engagement.compute_intervals()
        new_suggestions = self.agent.evaluate(self.engagement.class_history, intervals)
        self.metadata.duration_s = max(self.metadata.duration_s, timestamp_s)

        annotated = None
        if frame_bgr is not None:
            latest_scores = self.engagement.get_latest_participant_scores()
            records = {r.participant_id: r for r in self.attendance.get_records()}
            overlays = []
            for pid, obs in matched.items():
                rec = records.get(pid)
                snap = latest_scores.get(pid)
                overlays.append(
                    {
                        "bbox": obs.bbox,
                        "label": rec.display_label if rec else pid,
                        "status": rec.status.value if rec else "Verifying",
                        "engagement_score": snap.engagement_score if snap else 50.0,
                        "yaw_label": obs.yaw_label,
                    }
                )
            should_blur = (
                self.config.privacy.blur_faces_in_ui if blur_faces is None else blur_faces
            )
            annotated = self.vision.annotate_frame(frame_bgr, overlays, blur_faces=should_blur)

        return annotated, tick, new_suggestions

    def process_recorded_video(
        self,
        video_path: str,
        wav_path: Optional[str] = None,
        sample_fps: float = 2.0,
        max_frames: Optional[int] = None,
        title: str = "Recorded Classroom Session",
        progress_cb: Optional[Callable[[float, np.ndarray | None], None]] = None,
    ) -> SessionMetadata:
        """Process a recorded video file (and optional WAV audio) completely offline."""
        self.reset_session(title=title, source_mode="Recorded Video")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        audio_timeline: List[AudioSnapshot] = []
        if wav_path and Path(wav_path).exists():
            audio_timeline = self.audio_processor.analyze_wav_chunks(
                wav_path, chunk_seconds=1.0 / max(0.5, sample_fps)
            )

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(native_fps / max(0.5, sample_fps))))

        base_dt = datetime.now()
        frame_idx = 0
        processed = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    ts = round(frame_idx / native_fps, 2)
                    wall = (base_dt + timedelta(seconds=ts)).strftime("%H:%M:%S")
                    audio_snap = self._lookup_audio_at(audio_timeline, ts)
                    annotated, _, _ = self.process_frame_step(
                        frame_bgr=frame,
                        audio_snapshot=audio_snap,
                        timestamp_s=ts,
                        wall_time=wall,
                    )
                    processed += 1
                    if progress_cb:
                        frac = (
                            min(1.0, frame_idx / max(1, total_frames))
                            if total_frames > 0
                            else 0.5
                        )
                        progress_cb(frac, annotated)
                    if max_frames and processed >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()

        self.finalize_and_save()
        return self.metadata

    @staticmethod
    def _lookup_audio_at(
        timeline: List[AudioSnapshot], timestamp_s: float
    ) -> AudioSnapshot:
        if not timeline:
            return AudioSnapshot(
                timestamp_s=timestamp_s,
                rms_energy=0.0,
                zcr=0.0,
                speech_band_ratio=0.0,
                voice_active=False,
                activity_score=0.15,
                interaction_label="No Audio Track",
            )
        closest = min(timeline, key=lambda a: abs(a.timestamp_s - timestamp_s))
        return closest

    def run_simulated_classroom(
        self,
        duration_s: float = 120.0,
        step_s: float = 1.0,
        title: str = "Simulated Offline Classroom Session",
    ) -> SessionMetadata:
        """Generate a deterministic, realistic multi-phase classroom scenario offline.

        Covers:
        - 4 sustained participants + 1 transient walk-by (filtered out!)
        - Phase 1 (0-35s): High focus + interactive Q&A peak
        - Phase 2 (35-75s): Continuous lecture + rising inactivity -> Pacing Warning
        - Phase 3 (75-100s): Attention drop -> Re-engagement suggestion
        - Phase 4 (100-120s): Recovery interaction peak
        """
        self.reset_session(title=title, source_mode="Simulated Classroom")
        base_dt = datetime.now()
        steps = int(duration_s / step_s)

        for i in range(steps + 1):
            ts = round(i * step_s, 2)
            wall = (base_dt + timedelta(seconds=ts)).strftime("%H:%M:%S")
            observations: List[FaceObservation] = []

            # 4 regular participants seated at fixed canvas coordinates
            seats = [
                (80, 90, 95, 95),
                (230, 95, 95, 95),
                (380, 90, 95, 95),
                (520, 100, 95, 95),
            ]
            for idx, bbox in enumerate(seats):
                # Participant 3 arrives slightly later (at 12s)
                if idx == 3 and ts < 12.0:
                    continue

                if ts < 35.0:
                    pose = 0.88 - 0.04 * (idx % 2)
                    motion = 0.25 + 0.08 * math.sin(ts + idx)
                    yaw = "Center"
                    is_frontal = True
                elif ts < 75.0:
                    # Continuous lecture: subtle downward drift and very low movement
                    pose = 0.64 if idx != 2 else 0.48
                    motion = 0.005
                    yaw = "Angled" if idx == 2 else "Center"
                    is_frontal = True
                elif ts < 100.0:
                    # Attention drop: some turned away / looking down
                    pose = 0.34 if idx in (1, 2) else 0.50
                    motion = 0.004
                    yaw = "Turned Away" if idx in (1, 2) else "Looking Down"
                    is_frontal = idx not in (1, 2)
                else:
                    # Recovery after interactive prompt
                    pose = 0.90
                    motion = 0.32
                    yaw = "Center"
                    is_frontal = True

                observations.append(
                    FaceObservation(
                        bbox=bbox,
                        is_frontal=is_frontal,
                        eyes_detected=2 if pose >= 0.75 else (1 if pose >= 0.5 else 0),
                        head_pose_score=round(pose, 3),
                        motion_score=round(max(0.0, motion), 4),
                        yaw_label=yaw,
                    )
                )

            # Transient walk-by between 18s and 20s (2s < 5s threshold -> ignored!)
            if 18.0 <= ts <= 20.0:
                observations.append(
                    FaceObservation(
                        bbox=(10 + int((ts - 18.0) * 60), 220, 80, 80),
                        is_frontal=False,
                        eyes_detected=0,
                        head_pose_score=0.30,
                        motion_score=0.70,
                        yaw_label="Turned Away",
                    )
                )

            # Simulated audio activity aligned with classroom phases
            if ts < 35.0 or ts >= 100.0:
                audio = AudioSnapshot(
                    timestamp_s=ts,
                    rms_energy=0.06,
                    zcr=0.14,
                    speech_band_ratio=0.72,
                    voice_active=True,
                    activity_score=0.78 if (int(ts) % 3 != 0) else 0.55,
                    interaction_label="Discussion Burst",
                )
            elif ts < 75.0:
                audio = AudioSnapshot(
                    timestamp_s=ts,
                    rms_energy=0.045,
                    zcr=0.11,
                    speech_band_ratio=0.68,
                    voice_active=True,
                    activity_score=0.62,
                    interaction_label="Active Speech",
                )
            else:
                audio = AudioSnapshot(
                    timestamp_s=ts,
                    rms_energy=0.005,
                    zcr=0.04,
                    speech_band_ratio=0.22,
                    voice_active=False,
                    activity_score=0.10,
                    interaction_label="Silent",
                )

            self._process_observations_step(
                frame_bgr=None,
                observations=observations,
                audio_snapshot=audio,
                timestamp_s=ts,
                wall_time=wall,
            )

        self.finalize_and_save()
        return self.metadata

    def finalize_and_save(self) -> None:
        self.metadata.ended_at = datetime.now().isoformat(timespec="seconds")
        intervals = self.engagement.compute_intervals()
        records = self.attendance.get_records()
        analytics = self.engagement.compute_participant_analytics(records)
        history = self.engagement.class_history
        avg_eng = (
            sum(h.engagement_score for h in history) / len(history) if history else 0.0
        )
        self.db.save_session(
            metadata=self.metadata,
            attendance=records,
            intervals=intervals,
            analytics=analytics,
            suggestions=self.agent.suggestions,
            avg_engagement=avg_eng,
        )

    def get_summary_bundle(self) -> Dict:
        records = self.attendance.get_records()
        intervals = self.engagement.compute_intervals()
        analytics = self.engagement.compute_participant_analytics(records)
        return {
            "metadata": asdict(self.metadata),
            "attendance": [asdict(r) for r in records],
            "intervals": [asdict(iv) for iv in intervals],
            "participant_analytics": [asdict(a) for a in analytics],
            "suggestions": [asdict(s) for s in self.agent.suggestions],
        }

    def export_attendance_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Participant ID",
                "Label",
                "Status",
                "First Seen (Time)",
                "Confirmed At (Time)",
                "Last Seen (Time)",
                "Cumulative Presence (s)",
                "Presence Ratio",
            ]
        )
        for rec in self.attendance.get_records():
            writer.writerow(
                [
                    rec.participant_id,
                    rec.display_label,
                    rec.status.value,
                    rec.first_seen_wall,
                    rec.confirmed_at_wall or "-",
                    rec.last_seen_wall,
                    rec.cumulative_presence_s,
                    round(rec.presence_ratio, 2),
                ]
            )
        return buf.getvalue()

    def export_session_json(self) -> str:
        return json.dumps(self.get_summary_bundle(), indent=2, default=str)
