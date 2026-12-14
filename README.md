# Multimodal Attendance & Engagement Agent

An **AI-powered, 100% offline, privacy-preserving classroom intelligence system** built with Python, OpenCV, SciPy/SoundDevice, Streamlit, Plotly, and SQLite.

## Core Capabilities

### 1. Automated Attendance Tracking (Scenario 1)
- Processes **live webcam** or **recorded video** feeds completely offline using OpenCV Haar Cascades (`frontalface`, `profileface`, `eye`).
- Uses centroid + IoU multi-participant tracking with configurable **sustained presence thresholds** (default `5.0s`) and occlusion grace windows (`4.0s`) to eliminate single-frame false positives from walk-bys.
- Generates timestamped attendance logs (`First Seen`, `Confirmed At`, `Last Seen`, `Cumulative Presence`, `Consistency %`) with CSV and JSON export.

### 2. Engagement & Session Dynamics Analysis (Scenario 2)
- Extracts and fuses four behavioral signals:
  1. **Head Pose / Visual Focus**: Frontal vs. profile orientation and dual-eye symmetry geometry.
  2. **Movement Patterns**: ROI pixel motion magnitude distinguishing active note-taking/nodding from stillness.
  3. **Inactivity Duration**: Continuous low-motion / non-attentive intervals per tracked participant.
  4. **Audio Activity (Offline VAD)**: RMS energy, Zero-Crossing Rate (ZCR), and speech-band (`300–3400 Hz`) spectral ratio from live microphone (`sounddevice`) or `.wav` audio.
- Aggregates session timelines into configurable intervals to detect **Attention Drops**, **Interaction Peaks**, and **Pacing Warnings**, alongside **Student Session Analytics**.

### 3. AI-Driven Teaching Suggestions (Scenario 3)
- Evaluates sliding multimodal windows and interval trends via an offline temporal reasoning agent (`src/core/agent.py`) to emit non-enforcing, assistive pedagogical suggestions (with evidence metrics and Helpful/Dismiss feedback tracking).
- Supports optional **local-only** Ollama phrasing refinement (`http://localhost:11434`) while maintaining strict offline operation.

### Privacy-Preserving Design
- **No cloud API calls** and **no raw biometric face embeddings** stored on disk.
- Optional **Face Blur Privacy Mode** blurs faces directly in the UI preview while retaining anonymous tracking IDs (`P-01`, `P-02`, ...).
- Raw video and audio streams are processed in memory and discarded; only aggregate timestamped analytics are saved locally in `data/smartbridge.db`.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
python -m pytest -v
```

## Project Structure

```text
smartbridge/
├── app.py                      # Streamlit interactive dashboard
├── requirements.txt
├── src/
│   ├── config.py               # Thresholds, weights, and privacy settings
│   ├── models.py               # Typed data models
│   ├── vision/
│   │   ├── detector.py         # Offline face/profile detector & privacy annotator
│   │   └── head_pose_motion.py # Eye-geometry head pose & ROI motion estimation
│   ├── audio/
│   │   └── processor.py        # Offline VAD & live microphone monitor
│   ├── core/
│   │   ├── attendance.py       # Sustained-presence state machine
│   │   ├── engagement.py       # Multimodal fusion & interval analytics
│   │   ├── agent.py            # Context-aware assistive teaching agent
│   │   └── session_manager.py  # Live, recorded, and simulated orchestrator
│   └── storage/
│       └── database.py         # Local SQLite persistence
└── tests/
    ├── test_attendance.py
    ├── test_vision_audio.py
    ├── test_engagement_agent.py
    └── test_session_e2e.py
```
