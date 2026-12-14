"""End-to-end integration tests: simulated classroom + recorded video + SQLite storage."""

import cv2
import numpy as np

from src.core.session_manager import ClassroomSessionOrchestrator
from src.storage.database import OfflineSessionDatabase


def test_simulated_session_e2e_and_sqlite_persistence(tmp_path):
    db = OfflineSessionDatabase(db_path=tmp_path / "test_smartbridge.db")
    orch = ClassroomSessionOrchestrator(db=db)

    meta = orch.run_simulated_classroom(duration_s=90.0, step_s=1.0, title="E2E Sim Test")
    assert meta.title == "E2E Sim Test"

    counts = orch.attendance.counts()
    assert counts["confirmed_present"] == 4
    assert counts["transient_ignored"] == 1

    intervals = orch.engagement.compute_intervals()
    assert len(intervals) >= 3
    tags = {iv.event_tag for iv in intervals}
    assert "Attention Drop" in tags or "Interaction Peak" in tags
    assert len(orch.agent.suggestions) >= 1

    csv_text = orch.export_attendance_csv()
    assert "P-01" in csv_text
    assert "Present" in csv_text

    sessions = db.list_sessions()
    assert len(sessions) == 1
    bundle = db.load_session_bundle(meta.session_id)
    assert len(bundle["attendance"]) == 5  # 4 confirmed + 1 transient
    assert len(bundle["analytics"]) == 5
    assert len(bundle["suggestions"]) == len(orch.agent.suggestions)


def test_recorded_video_pipeline_runs_offline(tmp_path):
    video_path = tmp_path / "classroom.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
    assert writer.isOpened()

    for idx in range(20):
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        cv2.putText(frame, f"Frame {idx}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()

    db = OfflineSessionDatabase(db_path=tmp_path / "video_test.db")
    orch = ClassroomSessionOrchestrator(db=db)
    meta = orch.process_recorded_video(
        video_path=str(video_path),
        sample_fps=2.0,
        title="Recorded Clip Test",
    )
    assert meta.source_mode == "Recorded Video"
    assert len(orch.engagement.class_history) >= 3
    assert len(db.list_sessions()) == 1
