"""Tests for Scenario 2 & 3: Multimodal engagement fusion and AI teaching suggestions."""

from src.config import EngagementConfig
from src.core.agent import TeachingSuggestionAgent
from src.core.engagement import MultimodalEngagementEngine
from src.models import AudioSnapshot, FaceObservation


def _obs(pose: float, motion: float, yaw: str = "Center") -> FaceObservation:
    return FaceObservation(
        bbox=(100, 100, 80, 80),
        is_frontal=pose >= 0.45,
        eyes_detected=2 if pose >= 0.7 else 0,
        head_pose_score=pose,
        motion_score=motion,
        yaw_label=yaw,
    )


def _audio(ts: float, active: bool, score: float) -> AudioSnapshot:
    return AudioSnapshot(
        timestamp_s=ts,
        rms_energy=0.05 if active else 0.004,
        zcr=0.12 if active else 0.03,
        speech_band_ratio=0.75 if active else 0.2,
        voice_active=active,
        activity_score=score,
        interaction_label="Active Speech" if active else "Silent",
    )


def test_engagement_drop_triggers_assistive_suggestions():
    eng = MultimodalEngagementEngine(EngagementConfig(interval_seconds=15))
    agent = TeachingSuggestionAgent()

    # Interval 1 (0-14s): High engagement & active discussion
    for ts in range(0, 15, 2):
        tick = eng.process_tick(
            timestamp_s=float(ts),
            matched_observations={"P-01": _obs(0.92, 0.28, "Center")},
            audio=_audio(float(ts), active=True, score=0.82),
            attendance_counts={"confirmed_present": 1, "transient_ignored": 0},
            wall_time=f"10:00:{ts:02d}",
        )
        assert tick.engagement_score >= 70.0

    # Interval 2 (16-30s): Low head pose, stillness, silent -> attention drop
    for ts in range(16, 32, 2):
        tick = eng.process_tick(
            timestamp_s=float(ts),
            matched_observations={"P-01": _obs(0.30, 0.002, "Turned Away")},
            audio=_audio(float(ts), active=False, score=0.08),
            attendance_counts={"confirmed_present": 1, "transient_ignored": 0},
            wall_time=f"10:00:{ts:02d}",
        )
        intervals = eng.compute_intervals()
        agent.evaluate(eng.class_history, intervals)

    intervals = eng.compute_intervals()
    assert len(intervals) >= 2
    assert intervals[0].event_tag == "Interaction Peak"
    assert intervals[1].event_tag == "Attention Drop"

    assert len(agent.suggestions) >= 1
    categories = {s.category for s in agent.suggestions}
    assert "Interaction" in categories or "Re-engagement" in categories

    first_id = agent.suggestions[0].suggestion_id
    assert agent.update_feedback(first_id, "Helpful")
    assert agent.suggestions[0].status == "Helpful"
