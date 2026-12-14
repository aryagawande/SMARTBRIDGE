"""Tests for Scenario 1: Sustained-presence attendance tracking."""

from src.config import AttendanceConfig
from src.core.attendance import SustainedAttendanceTracker
from src.models import AttendanceStatus, FaceObservation


def _obs(x: int = 100, y: int = 100, w: int = 80, h: int = 80) -> FaceObservation:
    return FaceObservation(
        bbox=(x, y, w, h),
        is_frontal=True,
        eyes_detected=2,
        head_pose_score=0.9,
        motion_score=0.2,
        yaw_label="Center",
    )


def test_sustained_presence_confirms_after_threshold():
    cfg = AttendanceConfig(sustained_presence_seconds=4.0, occlusion_grace_seconds=2.0)
    tracker = SustainedAttendanceTracker(cfg)

    for sec in [0.0, 1.0, 2.0, 3.0]:
        tracker.update([_obs()], timestamp_s=sec, wall_time=f"10:00:0{int(sec)}")

    records = tracker.get_records()
    assert len(records) == 1
    assert records[0].status == AttendanceStatus.CANDIDATE
    assert records[0].confirmed_at_s is None

    tracker.update([_obs()], timestamp_s=4.5, wall_time="10:00:04")
    records = tracker.get_records()
    assert records[0].status == AttendanceStatus.PRESENT
    assert records[0].confirmed_at_s == 4.5
    assert records[0].cumulative_presence_s == 4.5


def test_transient_appearance_is_filtered_not_present():
    cfg = AttendanceConfig(sustained_presence_seconds=5.0, occlusion_grace_seconds=2.0)
    tracker = SustainedAttendanceTracker(cfg)

    # Single-second walk-by
    tracker.update([_obs(50, 50)], timestamp_s=0.0, wall_time="10:00:00")
    tracker.update([_obs(65, 50)], timestamp_s=1.0, wall_time="10:00:01")
    # Disappears for longer than grace period
    tracker.update([], timestamp_s=4.5, wall_time="10:00:04")

    records = tracker.get_records(include_transient=True)
    assert len(records) == 1
    assert records[0].status == AttendanceStatus.TRANSIENT
    assert records[0].confirmed_at_s is None
    counts = tracker.counts()
    assert counts["confirmed_present"] == 0
    assert counts["transient_ignored"] == 1


def test_brief_occlusion_preserves_track_and_presence():
    cfg = AttendanceConfig(sustained_presence_seconds=4.0, occlusion_grace_seconds=3.0)
    tracker = SustainedAttendanceTracker(cfg)

    tracker.update([_obs(100, 100)], timestamp_s=0.0)
    tracker.update([_obs(102, 100)], timestamp_s=1.5)
    # Brief 1.5s occlusion (< 3.0s grace)
    tracker.update([], timestamp_s=3.0)
    tracker.update([_obs(101, 100)], timestamp_s=4.5)
    tracker.update([_obs(101, 100)], timestamp_s=6.0)

    records = tracker.get_records()
    assert len(records) == 1
    assert records[0].status == AttendanceStatus.PRESENT
    assert records[0].confirmed_at_s is not None
