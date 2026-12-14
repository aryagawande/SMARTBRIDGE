"""Configuration defaults for the offline Multimodal Attendance & Engagement Agent."""

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "smartbridge.db"
EXPORTS_DIR = DATA_DIR / "exports"


@dataclass
class AttendanceConfig:
    """Parameters controlling sustained-presence attendance tracking."""

    sustained_presence_seconds: float = 5.0
    min_detection_ratio: float = 0.6
    occlusion_grace_seconds: float = 4.0
    max_match_distance_px: float = 110.0
    min_iou_match: float = 0.15


@dataclass
class EngagementConfig:
    """Weights and thresholds for multimodal engagement fusion."""

    weight_head_pose: float = 0.38
    weight_movement: float = 0.22
    weight_inactivity_penalty: float = 0.22
    weight_audio: float = 0.18
    inactivity_motion_threshold: float = 0.012
    inactivity_warning_seconds: float = 20.0
    interval_seconds: int = 30
    attention_drop_threshold: float = 12.0
    interaction_peak_threshold: float = 72.0


@dataclass
class AudioConfig:
    """Offline audio processing and Voice Activity Detection settings."""

    sample_rate: int = 16000
    chunk_duration_s: float = 0.5
    energy_threshold: float = 0.015
    speech_band_low_hz: float = 300.0
    speech_band_high_hz: float = 3400.0
    min_speech_band_ratio: float = 0.45


@dataclass
class PrivacyConfig:
    """Offline & privacy-preserving defaults."""

    offline_only: bool = True
    blur_faces_in_ui: bool = True
    store_raw_video: bool = False
    store_raw_audio: bool = False
    anonymize_participant_ids: bool = True
    ollama_enabled: bool = False
    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "llama3.2"


@dataclass
class SystemConfig:
    """Top-level configuration container."""

    attendance: AttendanceConfig = field(default_factory=AttendanceConfig)
    engagement: EngagementConfig = field(default_factory=EngagementConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
