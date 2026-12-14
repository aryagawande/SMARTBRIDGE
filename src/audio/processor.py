"""Offline audio signal processing: live microphone stream & WAV/audio analysis."""

from __future__ import annotations

import threading
import wave
from collections import deque
from typing import Deque, List, Optional

import numpy as np
from scipy.io import wavfile

from src.config import AudioConfig
from src.models import AudioSnapshot

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional hardware driver fallback
    sd = None


class OfflineAudioProcessor:
    """Computes offline Voice Activity Detection (VAD) and interaction metrics.

    Does not store raw audio buffers or perform cloud transcription.
    """

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()
        self._recent_activities: Deque[float] = deque(maxlen=12)

    def analyze_chunk(self, samples: np.ndarray, timestamp_s: float) -> AudioSnapshot:
        """Analyze a mono float32/int16 audio chunk and return AudioSnapshot."""
        if samples is None or len(samples) == 0:
            return AudioSnapshot(
                timestamp_s=timestamp_s,
                rms_energy=0.0,
                zcr=0.0,
                speech_band_ratio=0.0,
                voice_active=False,
                activity_score=0.0,
                interaction_label="Silent",
            )

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)

        # Normalize int16-scale PCM if needed
        max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if max_abs > 1.5:
            arr = arr / 32768.0

        rms = float(np.sqrt(np.mean(arr * arr)))

        # Zero-Crossing Rate
        signs = np.signbit(arr)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if len(arr) > 1 else 0.0

        # Spectral speech-band energy ratio (300 Hz - 3400 Hz)
        speech_ratio = 0.0
        if len(arr) >= 64:
            windowed = arr * np.hanning(len(arr))
            spectrum = np.abs(np.fft.rfft(windowed)) ** 2
            freqs = np.fft.rfftfreq(len(windowed), d=1.0 / self.config.sample_rate)
            total_power = float(np.sum(spectrum)) + 1e-12
            speech_mask = (freqs >= self.config.speech_band_low_hz) & (
                freqs <= self.config.speech_band_high_hz
            )
            speech_power = float(np.sum(spectrum[speech_mask]))
            speech_ratio = speech_power / total_power

        voice_active = (
            rms >= self.config.energy_threshold
            and speech_ratio >= self.config.min_speech_band_ratio
            and 0.01 <= zcr <= 0.45
        )

        # Scaled activity score [0.0..1.0]
        energy_component = min(1.0, rms / max(1e-5, self.config.energy_threshold * 5.0))
        raw_score = (
            0.65 * energy_component + 0.35 * speech_ratio
            if voice_active
            else 0.25 * energy_component
        )
        activity_score = round(min(1.0, max(0.0, raw_score)), 3)
        self._recent_activities.append(activity_score)

        # Detect discussion bursts from variance/switches in recent activity
        if not voice_active and rms < self.config.energy_threshold * 0.6:
            label = "Silent"
        elif not voice_active:
            label = "Ambient"
        else:
            recent = list(self._recent_activities)
            variability = float(np.std(recent)) if len(recent) >= 4 else 0.0
            if activity_score >= 0.68 and variability >= 0.12:
                label = "Discussion Burst"
            else:
                label = "Active Speech"

        return AudioSnapshot(
            timestamp_s=timestamp_s,
            rms_energy=round(rms, 5),
            zcr=round(zcr, 4),
            speech_band_ratio=round(speech_ratio, 3),
            voice_active=voice_active,
            activity_score=activity_score,
            interaction_label=label,
        )

    def analyze_wav_chunks(
        self, wav_path: str, chunk_seconds: float | None = None
    ) -> List[AudioSnapshot]:
        """Split a local WAV file into timed chunks and analyze offline."""
        sr, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            data = data.astype(np.float32) / max_val
        else:
            data = data.astype(np.float32)

        step_s = chunk_seconds or self.config.chunk_duration_s
        orig_sr = self.config.sample_rate
        self.config.sample_rate = int(sr)
        try:
            chunk_len = max(256, int(sr * step_s))
            snapshots: List[AudioSnapshot] = []
            for idx in range(0, len(data), chunk_len):
                chunk = data[idx : idx + chunk_len]
                ts = round(idx / float(sr), 2)
                snapshots.append(self.analyze_chunk(chunk, ts))
            return snapshots
        finally:
            self.config.sample_rate = orig_sr


class LiveMicrophoneMonitor:
    """Non-blocking offline microphone capture thread backed by sounddevice."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()
        self.processor = OfflineAudioProcessor(self.config)
        self._lock = threading.Lock()
        self._buffer: Deque[np.ndarray] = deque(maxlen=8)
        self._stream = None
        self._running = False
        self._error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return sd is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    def start(self) -> bool:
        if sd is None:
            self._error = "sounddevice library unavailable."
            return False
        if self._running:
            return True
        try:
            blocksize = int(self.config.sample_rate * 0.25)

            def _callback(indata, frames, time_info, status):  # pragma: no cover
                with self._lock:
                    self._buffer.append(indata[:, 0].copy())

            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=_callback,
            )
            self._stream.start()
            self._running = True
            self._error = None
            return True
        except Exception as exc:  # pragma: no cover - depends on OS mic hardware
            self._error = str(exc)
            self._running = False
            return False

    def read_snapshot(self, timestamp_s: float) -> AudioSnapshot:
        with self._lock:
            chunks = list(self._buffer)
            self._buffer.clear()
        if not chunks:
            return self.processor.analyze_chunk(np.zeros(0, dtype=np.float32), timestamp_s)
        merged = np.concatenate(chunks)
        return self.processor.analyze_chunk(merged, timestamp_s)

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def write_synthetic_wav(path: str, samples: np.ndarray, sample_rate: int = 16000) -> None:
    """Helper to write float32 [-1, 1] mono audio to a local WAV file."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
