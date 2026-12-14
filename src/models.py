"""Data models for attendance, multimodal engagement, and teaching suggestions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple


class AttendanceStatus(str, Enum):
    TRANSIENT = "Transient"
    CANDIDATE = "Verifying"
    PRESENT = "Present"
    DEPARTED = "Departed"


class EngagementState(str, Enum):
    HIGHLY_ENGAGED = "Highly Engaged"
    ATTENTIVE = "Attentive"
    PASSIVE = "Passive"
    DISTRACTED = "Distracted / Inactive"


class SuggestionPriority(str, Enum):
    INFO = "Info"
    MODERATE = "Moderate"
    HIGH = "High"


@dataclass
class FaceObservation:
    """Single-frame visual observation for one detected participant."""

    bbox: Tuple[int, int, int, int]  # x, y, w, h
    is_frontal: bool
    eyes_detected: int
    head_pose_score: float  # 0.0 to 1.0
    motion_score: float  # 0.0 to 1.0
    yaw_label: str  # "Center", "Angled", "Turned Away"


@dataclass
class AudioSnapshot:
    """Windowed audio activity measurement."""

    timestamp_s: float
    rms_energy: float
    zcr: float
    speech_band_ratio: float
    voice_active: bool
    activity_score: float  # 0.0 to 1.0
    interaction_label: str  # "Silent", "Ambient", "Active Speech", "Discussion Burst"


@dataclass
class AttendanceRecord:
    """Tracked participant attendance state and timestamped log."""

    participant_id: str
    display_label: str
    status: AttendanceStatus
    first_seen_s: float
    last_seen_s: float
    confirmed_at_s: Optional[float]
    cumulative_presence_s: float
    frames_seen: int
    total_frames_since_first_seen: int
    first_seen_wall: str
    confirmed_at_wall: Optional[str] = None
    last_seen_wall: str = ""
    bbox: Optional[Tuple[int, int, int, int]] = None

    @property
    def presence_ratio(self) -> float:
        if self.total_frames_since_first_seen <= 0:
            return 0.0
        return min(1.0, self.frames_seen / self.total_frames_since_first_seen)


@dataclass
class ParticipantEngagementSnapshot:
    """Engagement snapshot for a single participant at timestamp_s."""

    timestamp_s: float
    participant_id: str
    head_pose_score: float
    movement_score: float
    inactivity_duration_s: float
    audio_activity_score: float
    engagement_score: float  # 0.0 to 100.0
    state: EngagementState
    yaw_label: str


@dataclass
class ClassroomTickMetrics:
    """Class-level multimodal summary at a single analysis step."""

    timestamp_s: float
    wall_time: str
    active_participants: int
    confirmed_present: int
    transient_ignored: int
    avg_head_pose: float
    avg_movement: float
    avg_inactivity_s: float
    audio_activity: float
    audio_label: str
    engagement_score: float
    engagement_state: EngagementState


@dataclass
class TimeIntervalSummary:
    """Aggregated engagement and pacing metrics for a session time bucket."""

    interval_index: int
    start_s: float
    end_s: float
    label: str
    avg_engagement: float
    min_engagement: float
    max_engagement: float
    avg_head_pose: float
    avg_movement: float
    avg_inactivity_s: float
    speech_ratio: float
    avg_participants: float
    trend_delta: float
    event_tag: str  # "Normal", "Attention Drop", "Interaction Peak", "Pacing Warning"


@dataclass
class TeachingSuggestion:
    """Assistive, context-aware teaching recommendation."""

    suggestion_id: str
    timestamp_s: float
    wall_time: str
    category: str  # "Pacing", "Interaction", "Re-engagement", "Classroom Management", "Reinforcement"
    priority: SuggestionPriority
    title: str
    recommendation: str
    rationale: str
    evidence: Dict[str, float | str] = field(default_factory=dict)
    source: str = "Offline Reasoning Agent"
    status: str = "Pending"  # "Pending", "Helpful", "Dismissed"


@dataclass
class ParticipantSessionAnalytics:
    """Per-participant end-of-session or live analytics summary."""

    participant_id: str
    display_label: str
    attendance_status: str
    first_seen_wall: str
    confirmed_at_wall: Optional[str]
    cumulative_presence_s: float
    avg_engagement: float
    peak_engagement: float
    avg_head_pose: float
    max_inactivity_s: float
    dominant_state: str
    samples_count: int


@dataclass
class SessionMetadata:
    """Metadata for a classroom analysis session."""

    session_id: str
    title: str
    source_mode: str  # "Live Webcam + Mic", "Recorded Video", "Simulated Classroom"
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    ended_at: Optional[str] = None
    duration_s: float = 0.0
    notes: str = ""
