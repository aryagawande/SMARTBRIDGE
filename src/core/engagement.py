"""Scenario 2: Multimodal engagement fusion, interval dynamics, and student analytics."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Optional

from src.config import EngagementConfig
from src.models import (
    AttendanceRecord,
    AudioSnapshot,
    ClassroomTickMetrics,
    EngagementState,
    FaceObservation,
    ParticipantEngagementSnapshot,
    ParticipantSessionAnalytics,
    TimeIntervalSummary,
)


def classify_engagement(score: float) -> EngagementState:
    if score >= 75.0:
        return EngagementState.HIGHLY_ENGAGED
    if score >= 55.0:
        return EngagementState.ATTENTIVE
    if score >= 35.0:
        return EngagementState.PASSIVE
    return EngagementState.DISTRACTED


def _movement_utility(motion_score: float) -> float:
    """Convert raw motion [0..1] into an attentiveness utility [0..1].

    Moderate natural movement (0.08..0.55) reflects active note-taking/nodding;
    complete stillness (0.0) or frantic movement (>0.85) scores lower.
    """
    if motion_score <= 0.01:
        return 0.15
    if motion_score <= 0.55:
        return min(1.0, 0.35 + (motion_score / 0.55) * 0.65)
    return max(0.35, 1.0 - (motion_score - 0.55) * 1.1)


class MultimodalEngagementEngine:
    """Fuses head pose, movement patterns, inactivity duration, and audio activity."""

    def __init__(self, config: EngagementConfig | None = None) -> None:
        self.config = config or EngagementConfig()
        self._inactivity_timers: Dict[str, float] = defaultdict(float)
        self._last_ts: Optional[float] = None
        self.participant_history: List[ParticipantEngagementSnapshot] = []
        self.class_history: List[ClassroomTickMetrics] = []

    def reset(self) -> None:
        self._inactivity_timers.clear()
        self._last_ts = None
        self.participant_history.clear()
        self.class_history.clear()

    def process_tick(
        self,
        timestamp_s: float,
        matched_observations: Dict[str, FaceObservation],
        audio: AudioSnapshot,
        attendance_counts: Dict[str, int],
        wall_time: Optional[str] = None,
    ) -> ClassroomTickMetrics:
        """Fuse visual and audio signals for one analysis frame/tick."""
        now_wall = wall_time or datetime.now().strftime("%H:%M:%S")
        dt = max(0.0, timestamp_s - self._last_ts) if self._last_ts is not None else 0.0
        self._last_ts = timestamp_s

        tick_snapshots: List[ParticipantEngagementSnapshot] = []
        w = self.config
        total_positive_w = max(
            1e-6, w.weight_head_pose + w.weight_movement + w.weight_audio
        )

        for pid, obs in matched_observations.items():
            # Update inactivity duration when participant is motionless and not speaking/focused
            is_inactive = (
                obs.motion_score < w.inactivity_motion_threshold
                and obs.head_pose_score < 0.72
                and not audio.voice_active
            )
            if is_inactive:
                self._inactivity_timers[pid] += dt
            elif obs.motion_score >= w.inactivity_motion_threshold * 1.5 or obs.head_pose_score >= 0.78:
                self._inactivity_timers[pid] = max(0.0, self._inactivity_timers[pid] - dt * 1.5)

            inactivity_s = round(self._inactivity_timers[pid], 2)
            inactivity_ratio = min(1.0, inactivity_s / max(1.0, w.inactivity_warning_seconds))

            move_util = _movement_utility(obs.motion_score)
            positive_score = (
                w.weight_head_pose * obs.head_pose_score
                + w.weight_movement * move_util
                + w.weight_audio * audio.activity_score
            ) / total_positive_w

            # Apply inactivity penalty cleanly bounded [0, 100]
            penalty = w.weight_inactivity_penalty * inactivity_ratio
            fused_0_1 = max(0.0, min(1.0, positive_score * (1.0 - penalty * 0.65) + 0.05 * (1.0 - inactivity_ratio)))
            score = round(fused_0_1 * 100.0, 1)

            snap = ParticipantEngagementSnapshot(
                timestamp_s=round(timestamp_s, 2),
                participant_id=pid,
                head_pose_score=obs.head_pose_score,
                movement_score=obs.motion_score,
                inactivity_duration_s=inactivity_s,
                audio_activity_score=audio.activity_score,
                engagement_score=score,
                state=classify_engagement(score),
                yaw_label=obs.yaw_label,
            )
            tick_snapshots.append(snap)
            self.participant_history.append(snap)

        if tick_snapshots:
            avg_pose = sum(s.head_pose_score for s in tick_snapshots) / len(tick_snapshots)
            avg_move = sum(s.movement_score for s in tick_snapshots) / len(tick_snapshots)
            avg_inact = sum(s.inactivity_duration_s for s in tick_snapshots) / len(tick_snapshots)
            avg_eng = sum(s.engagement_score for s in tick_snapshots) / len(tick_snapshots)
        else:
            avg_pose = 0.0
            avg_move = 0.0
            avg_inact = 0.0
            avg_eng = round(audio.activity_score * 35.0, 1)

        metrics = ClassroomTickMetrics(
            timestamp_s=round(timestamp_s, 2),
            wall_time=now_wall,
            active_participants=len(tick_snapshots),
            confirmed_present=attendance_counts.get("confirmed_present", 0),
            transient_ignored=attendance_counts.get("transient_ignored", 0),
            avg_head_pose=round(avg_pose, 3),
            avg_movement=round(avg_move, 3),
            avg_inactivity_s=round(avg_inact, 2),
            audio_activity=audio.activity_score,
            audio_label=audio.interaction_label,
            engagement_score=round(avg_eng, 1),
            engagement_state=classify_engagement(avg_eng),
        )
        self.class_history.append(metrics)
        return metrics

    def get_latest_participant_scores(self) -> Dict[str, ParticipantEngagementSnapshot]:
        latest: Dict[str, ParticipantEngagementSnapshot] = {}
        for snap in self.participant_history:
            latest[snap.participant_id] = snap
        return latest

    def compute_intervals(
        self, interval_seconds: Optional[int] = None
    ) -> List[TimeIntervalSummary]:
        """Aggregate tick metrics into time intervals and tag drops, peaks, and pacing."""
        if not self.class_history:
            return []

        bucket_s = max(5, interval_seconds or self.config.interval_seconds)
        buckets: Dict[int, List[ClassroomTickMetrics]] = defaultdict(list)
        for item in self.class_history:
            idx = int(item.timestamp_s // bucket_s)
            buckets[idx].append(item)

        summaries: List[TimeIntervalSummary] = []
        prev_avg: Optional[float] = None

        for idx in sorted(buckets.keys()):
            items = buckets[idx]
            start_s = float(idx * bucket_s)
            end_s = float((idx + 1) * bucket_s)
            eng_vals = [m.engagement_score for m in items]
            avg_eng = sum(eng_vals) / len(eng_vals)
            avg_pose = sum(m.avg_head_pose for m in items) / len(items)
            avg_move = sum(m.avg_movement for m in items) / len(items)
            avg_inact = sum(m.avg_inactivity_s for m in items) / len(items)
            speech_ratio = sum(1 for m in items if m.audio_activity >= 0.35) / len(items)
            avg_parts = sum(m.active_participants for m in items) / len(items)
            delta = (avg_eng - prev_avg) if prev_avg is not None else 0.0

            event_tag = "Normal"
            if (
                delta <= -self.config.attention_drop_threshold
                or (avg_eng < 48.0 and avg_parts > 0)
            ):
                event_tag = "Attention Drop"
            elif (
                avg_eng >= self.config.interaction_peak_threshold
                and speech_ratio >= 0.35
            ):
                event_tag = "Interaction Peak"
            elif speech_ratio >= 0.75 and avg_inact >= self.config.inactivity_warning_seconds * 0.65:
                event_tag = "Pacing Warning"

            summaries.append(
                TimeIntervalSummary(
                    interval_index=idx + 1,
                    start_s=start_s,
                    end_s=end_s,
                    label=f"{int(start_s)}s–{int(end_s)}s",
                    avg_engagement=round(avg_eng, 1),
                    min_engagement=round(min(eng_vals), 1),
                    max_engagement=round(max(eng_vals), 1),
                    avg_head_pose=round(avg_pose, 3),
                    avg_movement=round(avg_move, 3),
                    avg_inactivity_s=round(avg_inact, 2),
                    speech_ratio=round(speech_ratio, 2),
                    avg_participants=round(avg_parts, 1),
                    trend_delta=round(delta, 1),
                    event_tag=event_tag,
                )
            )
            prev_avg = avg_eng

        return summaries

    def compute_participant_analytics(
        self, records: List[AttendanceRecord]
    ) -> List[ParticipantSessionAnalytics]:
        """Generate per-participant session analytics combining attendance + engagement."""
        grouped: Dict[str, List[ParticipantEngagementSnapshot]] = defaultdict(list)
        for snap in self.participant_history:
            grouped[snap.participant_id].append(snap)

        analytics: List[ParticipantSessionAnalytics] = []
        for rec in records:
            snaps = grouped.get(rec.participant_id, [])
            if snaps:
                avg_eng = sum(s.engagement_score for s in snaps) / len(snaps)
                peak_eng = max(s.engagement_score for s in snaps)
                avg_pose = sum(s.head_pose_score for s in snaps) / len(snaps)
                max_inact = max(s.inactivity_duration_s for s in snaps)
                dominant = Counter(s.state.value for s in snaps).most_common(1)[0][0]
            else:
                avg_eng = 0.0
                peak_eng = 0.0
                avg_pose = 0.0
                max_inact = 0.0
                dominant = EngagementState.PASSIVE.value

            analytics.append(
                ParticipantSessionAnalytics(
                    participant_id=rec.participant_id,
                    display_label=rec.display_label,
                    attendance_status=rec.status.value,
                    first_seen_wall=rec.first_seen_wall,
                    confirmed_at_wall=rec.confirmed_at_wall,
                    cumulative_presence_s=rec.cumulative_presence_s,
                    avg_engagement=round(avg_eng, 1),
                    peak_engagement=round(peak_eng, 1),
                    avg_head_pose=round(avg_pose, 3),
                    max_inactivity_s=round(max_inact, 1),
                    dominant_state=dominant,
                    samples_count=len(snaps),
                )
            )
        return analytics
