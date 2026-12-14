"""Offline SQLite persistence for sessions, attendance, intervals, and suggestions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from src.config import DB_PATH
from src.models import (
    AttendanceRecord,
    ParticipantSessionAnalytics,
    SessionMetadata,
    TeachingSuggestion,
    TimeIntervalSummary,
)


class OfflineSessionDatabase:
    """Stores privacy-preserving session logs locally in SQLite (no raw biometrics)."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_mode TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_s REAL NOT NULL,
                    confirmed_count INTEGER DEFAULT 0,
                    avg_engagement REAL DEFAULT 0.0,
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    display_label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    first_seen_s REAL NOT NULL,
                    confirmed_at_s REAL,
                    last_seen_s REAL NOT NULL,
                    cumulative_presence_s REAL NOT NULL,
                    first_seen_wall TEXT NOT NULL,
                    confirmed_at_wall TEXT,
                    last_seen_wall TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS interval_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    interval_index INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    avg_engagement REAL NOT NULL,
                    avg_head_pose REAL NOT NULL,
                    avg_movement REAL NOT NULL,
                    avg_inactivity_s REAL NOT NULL,
                    speech_ratio REAL NOT NULL,
                    event_tag TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS participant_analytics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    display_label TEXT NOT NULL,
                    attendance_status TEXT NOT NULL,
                    cumulative_presence_s REAL NOT NULL,
                    avg_engagement REAL NOT NULL,
                    peak_engagement REAL NOT NULL,
                    avg_head_pose REAL NOT NULL,
                    max_inactivity_s REAL NOT NULL,
                    dominant_state TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS teaching_suggestions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    suggestion_id TEXT NOT NULL,
                    timestamp_s REAL NOT NULL,
                    wall_time TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    title TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )

    def save_session(
        self,
        metadata: SessionMetadata,
        attendance: List[AttendanceRecord],
        intervals: List[TimeIntervalSummary],
        analytics: List[ParticipantSessionAnalytics],
        suggestions: List[TeachingSuggestion],
        avg_engagement: float,
    ) -> None:
        confirmed = sum(1 for r in attendance if r.confirmed_at_s is not None)
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (metadata.session_id,))
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, source_mode, started_at, ended_at,
                    duration_s, confirmed_count, avg_engagement, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.session_id,
                    metadata.title,
                    metadata.source_mode,
                    metadata.started_at,
                    metadata.ended_at,
                    round(metadata.duration_s, 2),
                    confirmed,
                    round(avg_engagement, 1),
                    metadata.notes,
                ),
            )
            conn.executemany(
                """
                INSERT INTO attendance_logs (
                    session_id, participant_id, display_label, status,
                    first_seen_s, confirmed_at_s, last_seen_s, cumulative_presence_s,
                    first_seen_wall, confirmed_at_wall, last_seen_wall
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        metadata.session_id,
                        r.participant_id,
                        r.display_label,
                        r.status.value,
                        r.first_seen_s,
                        r.confirmed_at_s,
                        r.last_seen_s,
                        r.cumulative_presence_s,
                        r.first_seen_wall,
                        r.confirmed_at_wall,
                        r.last_seen_wall,
                    )
                    for r in attendance
                ],
            )
            conn.executemany(
                """
                INSERT INTO interval_summaries (
                    session_id, interval_index, label, avg_engagement,
                    avg_head_pose, avg_movement, avg_inactivity_s, speech_ratio, event_tag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        metadata.session_id,
                        iv.interval_index,
                        iv.label,
                        iv.avg_engagement,
                        iv.avg_head_pose,
                        iv.avg_movement,
                        iv.avg_inactivity_s,
                        iv.speech_ratio,
                        iv.event_tag,
                    )
                    for iv in intervals
                ],
            )
            conn.executemany(
                """
                INSERT INTO participant_analytics (
                    session_id, participant_id, display_label, attendance_status,
                    cumulative_presence_s, avg_engagement, peak_engagement,
                    avg_head_pose, max_inactivity_s, dominant_state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        metadata.session_id,
                        a.participant_id,
                        a.display_label,
                        a.attendance_status,
                        a.cumulative_presence_s,
                        a.avg_engagement,
                        a.peak_engagement,
                        a.avg_head_pose,
                        a.max_inactivity_s,
                        a.dominant_state,
                    )
                    for a in analytics
                ],
            )
            conn.executemany(
                """
                INSERT INTO teaching_suggestions (
                    session_id, suggestion_id, timestamp_s, wall_time,
                    category, priority, title, recommendation, rationale,
                    evidence_json, source, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        metadata.session_id,
                        s.suggestion_id,
                        s.timestamp_s,
                        s.wall_time,
                        s.category,
                        s.priority.value,
                        s.title,
                        s.recommendation,
                        s.rationale,
                        json.dumps(s.evidence),
                        s.source,
                        s.status,
                    )
                    for s in suggestions
                ],
            )

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def load_session_bundle(self, session_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            session = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not session:
                return {}
            return {
                "session": dict(session),
                "attendance": [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM attendance_logs WHERE session_id = ? ORDER BY first_seen_s",
                        (session_id,),
                    ).fetchall()
                ],
                "intervals": [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM interval_summaries WHERE session_id = ? ORDER BY interval_index",
                        (session_id,),
                    ).fetchall()
                ],
                "analytics": [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM participant_analytics WHERE session_id = ? ORDER BY participant_id",
                        (session_id,),
                    ).fetchall()
                ],
                "suggestions": [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM teaching_suggestions WHERE session_id = ? ORDER BY timestamp_s",
                        (session_id,),
                    ).fetchall()
                ],
            }
