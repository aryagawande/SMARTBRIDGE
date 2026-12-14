"""Scenario 3: AI-driven, context-aware assistive teaching suggestions agent."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional

import requests

from src.config import PrivacyConfig
from src.models import (
    ClassroomTickMetrics,
    SuggestionPriority,
    TeachingSuggestion,
    TimeIntervalSummary,
)


class TeachingSuggestionAgent:
    """Offline context-aware reasoning agent for assistive pedagogical support.

    Evaluates sliding multimodal windows and interval dynamics to recommend pacing,
    interaction, and classroom management adjustments without enforcing decisions.
    Optionally enriches phrasing via a local Ollama instance if explicitly enabled.
    """

    def __init__(self, privacy_config: PrivacyConfig | None = None) -> None:
        self.privacy = privacy_config or PrivacyConfig()
        self.suggestions: List[TeachingSuggestion] = []
        self._last_fired_by_category: Dict[str, float] = {}
        self._counter = 0

    def reset(self) -> None:
        self.suggestions.clear()
        self._last_fired_by_category.clear()
        self._counter = 0

    def _cooldown_ready(self, key: str, timestamp_s: float, cooldown_s: float = 25.0) -> bool:
        prev = self._last_fired_by_category.get(key)
        return prev is None or (timestamp_s - prev) >= cooldown_s

    def _make_suggestion(
        self,
        timestamp_s: float,
        wall_time: str,
        key: str,
        category: str,
        priority: SuggestionPriority,
        title: str,
        recommendation: str,
        rationale: str,
        evidence: Dict[str, float | str],
    ) -> TeachingSuggestion:
        self._counter += 1
        self._last_fired_by_category[key] = timestamp_s
        source = "Offline Reasoning Agent"

        if self.privacy.ollama_enabled:
            refined = self._try_local_ollama_refinement(title, recommendation, rationale, evidence)
            if refined:
                recommendation = refined
                source = f"Local Ollama ({self.privacy.ollama_model})"

        sug = TeachingSuggestion(
            suggestion_id=f"SUG-{self._counter:03d}",
            timestamp_s=round(timestamp_s, 1),
            wall_time=wall_time,
            category=category,
            priority=priority,
            title=title,
            recommendation=recommendation,
            rationale=rationale,
            evidence=evidence,
            source=source,
        )
        self.suggestions.append(sug)
        return sug

    def _try_local_ollama_refinement(
        self,
        title: str,
        recommendation: str,
        rationale: str,
        evidence: Dict[str, float | str],
    ) -> Optional[str]:
        """Strictly local-only Ollama refinement (refuses non-localhost endpoints)."""
        url = self.privacy.ollama_url.strip()
        if not (url.startswith("http://localhost") or url.startswith("http://127.0.0.1")):
            return None
        prompt = (
            "You are an offline classroom teaching assistant. Rewrite the following "
            "teaching suggestion concisely in 1-2 supportive sentences for an instructor:\n"
            f"Signal: {title}\nRationale: {rationale}\nEvidence: {json.dumps(evidence)}\n"
            f"Draft suggestion: {recommendation}"
        )
        try:
            resp = requests.post(
                url,
                json={"model": self.privacy.ollama_model, "prompt": prompt, "stream": False},
                timeout=3.0,
            )
            if resp.status_code == 200:
                text = resp.json().get("response", "").strip()
                if text:
                    return text
        except Exception:
            return None
        return None

    def evaluate(
        self,
        history: List[ClassroomTickMetrics],
        intervals: List[TimeIntervalSummary],
    ) -> List[TeachingSuggestion]:
        """Evaluate recent classroom dynamics and emit new assistive suggestions if warranted."""
        if len(history) < 3:
            return []

        latest = history[-1]
        ts = latest.timestamp_s
        wall = latest.wall_time or datetime.now().strftime("%H:%M:%S")
        window = history[-min(len(history), 8) :]

        avg_eng = sum(m.engagement_score for m in window) / len(window)
        avg_pose = sum(m.avg_head_pose for m in window) / len(window)
        avg_inact = sum(m.avg_inactivity_s for m in window) / len(window)
        speech_active_frac = sum(1 for m in window if m.audio_activity >= 0.35) / len(window)

        emitted: List[TeachingSuggestion] = []

        # 1. Sustained Attention Drop with Low Audio Interaction
        if (
            latest.active_participants > 0
            and avg_eng < 48.0
            and speech_active_frac < 0.30
            and self._cooldown_ready("attention_drop_quiet", ts, cooldown_s=20.0)
        ):
            emitted.append(
                self._make_suggestion(
                    timestamp_s=ts,
                    wall_time=wall,
                    key="attention_drop_quiet",
                    category="Interaction",
                    priority=SuggestionPriority.HIGH,
                    title="Attention Dip During Quiet Segment",
                    recommendation=(
                        "Consider pausing the current explanation for a 60-second quick poll, "
                        "open-ended check-in question, or think-pair-share prompt to reactivate learners."
                    ),
                    rationale=(
                        "Recent engagement dropped below 48% alongside minimal vocal interaction "
                        "and reduced frontal gaze alignment."
                    ),
                    evidence={
                        "avg_engagement": round(avg_eng, 1),
                        "avg_head_pose": round(avg_pose, 2),
                        "speech_ratio": round(speech_active_frac, 2),
                    },
                )
            )

        # 2. Pacing / Monologue Fatigue (continuous speech + rising physical inactivity)
        if (
            latest.active_participants > 0
            and speech_active_frac >= 0.70
            and avg_inact >= 10.0
            and self._cooldown_ready("pacing_monologue", ts, cooldown_s=25.0)
        ):
            emitted.append(
                self._make_suggestion(
                    timestamp_s=ts,
                    wall_time=wall,
                    key="pacing_monologue",
                    category="Pacing",
                    priority=SuggestionPriority.MODERATE,
                    title="Pacing Check: Continuous Lecture & Rising Inactivity",
                    recommendation=(
                        "Continuous lecture density is high while learner movement is flattening. "
                        "A brief worked example, live demonstration, or Q&A pause may restore pacing."
                    ),
                    rationale=(
                        "Sustained speech activity combined with rising learner inactivity indicates "
                        "cognitive load or passive listening fatigue."
                    ),
                    evidence={
                        "speech_ratio": round(speech_active_frac, 2),
                        "avg_inactivity_s": round(avg_inact, 1),
                        "avg_engagement": round(avg_eng, 1),
                    },
                )
            )

        # 3. Sharp Interval Drop compared to prior interval
        if intervals and len(intervals) >= 2:
            curr_iv = intervals[-1]
            if (
                curr_iv.event_tag == "Attention Drop"
                and curr_iv.trend_delta <= -12.0
                and self._cooldown_ready("interval_drop", ts, cooldown_s=25.0)
            ):
                emitted.append(
                    self._make_suggestion(
                        timestamp_s=ts,
                        wall_time=wall,
                        key="interval_drop",
                        category="Re-engagement",
                        priority=SuggestionPriority.HIGH,
                        title=f"Sharp Engagement Drop in Interval {curr_iv.label}",
                        recommendation=(
                            "Summarize the last concept in 2–3 bullet points and ask learners which step "
                            "needs clarification before advancing to the next topic."
                        ),
                        rationale=(
                            f"Class engagement fell by {abs(curr_iv.trend_delta):.1f} points compared to "
                            "the preceding session interval."
                        ),
                        evidence={
                            "interval": curr_iv.label,
                            "trend_delta": curr_iv.trend_delta,
                            "avg_engagement": curr_iv.avg_engagement,
                        },
                    )
                )

        # 4. Gaze / Head Pose Distraction Signal
        if (
            latest.active_participants > 0
            and avg_pose < 0.50
            and self._cooldown_ready("head_pose_drift", ts, cooldown_s=22.0)
        ):
            emitted.append(
                self._make_suggestion(
                    timestamp_s=ts,
                    wall_time=wall,
                    key="head_pose_drift",
                    category="Classroom Management",
                    priority=SuggestionPriority.MODERATE,
                    title="Visual Focus Drift Detected",
                    recommendation=(
                        "Several participants appear turned away or looking down. Consider shifting "
                        "visual focus with a slide/diagram change or inviting front-and-center discussion."
                    ),
                    rationale="Average frontal head-pose alignment fell below 0.50 across active tracks.",
                    evidence={
                        "avg_head_pose": round(avg_pose, 2),
                        "active_participants": latest.active_participants,
                    },
                )
            )

        # 5. Positive Interaction Peak Reinforcement
        if (
            latest.active_participants > 0
            and avg_eng >= 76.0
            and speech_active_frac >= 0.40
            and self._cooldown_ready("interaction_peak", ts, cooldown_s=35.0)
        ):
            emitted.append(
                self._make_suggestion(
                    timestamp_s=ts,
                    wall_time=wall,
                    key="interaction_peak",
                    category="Reinforcement",
                    priority=SuggestionPriority.INFO,
                    title="High Interaction Peak Observed",
                    recommendation=(
                        "Engagement and vocal participation are peaking. Consider capturing key learner "
                        "insights on the board before transitioning to the next module."
                    ),
                    rationale="Multimodal focus and audio interaction are both strongly elevated.",
                    evidence={
                        "avg_engagement": round(avg_eng, 1),
                        "speech_ratio": round(speech_active_frac, 2),
                    },
                )
            )

        return emitted

    def update_feedback(self, suggestion_id: str, new_status: str) -> bool:
        for sug in self.suggestions:
            if sug.suggestion_id == suggestion_id:
                sug.status = new_status
                return True
        return False
