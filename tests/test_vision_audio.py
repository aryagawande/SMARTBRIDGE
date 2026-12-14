"""Tests for offline audio VAD/spectral detection and vision ROI motion + privacy blur."""

import numpy as np

from src.audio.processor import OfflineAudioProcessor, write_synthetic_wav
from src.config import AudioConfig
from src.vision.detector import OfflineVisionAnalyzer
from src.vision.head_pose_motion import compute_roi_motion


def test_audio_processor_distinguishes_silence_vs_speech_band():
    cfg = AudioConfig(sample_rate=16000, energy_threshold=0.015)
    proc = OfflineAudioProcessor(cfg)

    silence = np.zeros(8000, dtype=np.float32)
    snap_silent = proc.analyze_chunk(silence, timestamp_s=0.5)
    assert not snap_silent.voice_active
    assert snap_silent.interaction_label == "Silent"

    # 800 Hz sine wave inside speech band (300-3400 Hz)
    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    speech_like = 0.22 * np.sin(2.0 * np.pi * 800.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1400.0 * t)
    snap_speech = proc.analyze_chunk(speech_like, timestamp_s=1.0)
    assert snap_speech.voice_active
    assert snap_speech.speech_band_ratio > 0.8
    assert snap_speech.activity_score > 0.6


def test_wav_chunk_analysis(tmp_path):
    wav_file = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    part_silent = np.zeros(sr, dtype=np.float32)
    part_voice = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    audio = np.concatenate([part_silent, part_voice])
    write_synthetic_wav(str(wav_file), audio, sample_rate=sr)

    proc = OfflineAudioProcessor()
    chunks = proc.analyze_wav_chunks(str(wav_file), chunk_seconds=0.5)
    assert len(chunks) == 4
    assert not chunks[0].voice_active
    assert chunks[2].voice_active


def test_roi_motion_and_privacy_blur():
    prev_gray = np.zeros((240, 320), dtype=np.uint8)
    curr_gray = prev_gray.copy()
    curr_gray[70:130, 90:150] = 180

    motion_static = compute_roi_motion(prev_gray, prev_gray, (80, 60, 80, 80))
    motion_active = compute_roi_motion(prev_gray, curr_gray, (80, 60, 80, 80))
    assert motion_static == 0.0
    assert motion_active > 0.2

    frame_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    frame_bgr[70:110, 90:130] = (200, 180, 150)
    frame_bgr[85:95, 105:115] = (10, 10, 10)  # sharp eye-like patch inside ROI

    annotated = OfflineVisionAnalyzer.annotate_frame(
        frame_bgr,
        [
            {
                "bbox": (80, 60, 70, 70),
                "label": "P-01",
                "status": "Present",
                "engagement_score": 82.0,
                "yaw_label": "Center",
            }
        ],
        blur_faces=True,
    )
    # Verify face pixels were altered (blurred) and frame dimensions preserved
    assert annotated.shape == frame_bgr.shape
    assert not np.array_equal(annotated[85:95, 105:115], frame_bgr[85:95, 105:115])
