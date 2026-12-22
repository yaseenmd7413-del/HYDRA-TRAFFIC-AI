"""Advisory-only traffic signal green-time recommender with strict safety bounds."""

from __future__ import annotations

from dataclasses import dataclass

import config
from src.prediction.predict import TrafficPrediction

SIGNAL_SAFETY_DISCLAIMER = (
    "Advisory-only single-approach green-time suggestion. Does NOT control real traffic "
    "hardware and does NOT handle pedestrian phases, yellow/amber intervals, all-red "
    "clearance times, opposing traffic movements, or legal traffic-engineering standards. "
    "Not a complete or safe-to-deploy traffic signal plan."
)

_CONGESTION_BASE_GREEN: dict[str, float] = {
    "low": 25.0,
    "medium": 45.0,
    "high": 70.0,
}


@dataclass(frozen=True, slots=True)
class SignalRecommendation:
    """Advisory-only green-time output clamped to [min_green_seconds, max_green_seconds]."""

    advisory_only: bool
    recommended_green_seconds: int
    min_green_seconds: int
    max_green_seconds: int
    fallback_used: bool
    basis: str
    reasoning: str
    safety_disclaimer: str = SIGNAL_SAFETY_DISCLAIMER


class SignalAdvisor:
    """Computes bounded, advisory-only green-time suggestions from traffic forecasts."""

    def __init__(
        self,
        min_green_seconds: int = config.MIN_GREEN_SECONDS,
        max_green_seconds: int = config.MAX_GREEN_SECONDS,
        default_green_seconds: int = config.DEFAULT_BASE_GREEN_SECONDS,
    ) -> None:
        if min_green_seconds < 5:
            raise ValueError("min_green_seconds must be >= 5.")
        if max_green_seconds <= min_green_seconds:
            raise ValueError("max_green_seconds must be > min_green_seconds.")
        if not (min_green_seconds <= default_green_seconds <= max_green_seconds):
            raise ValueError(
                "default_green_seconds must lie within [min_green_seconds, max_green_seconds]."
            )
        self.min_green_seconds = int(min_green_seconds)
        self.max_green_seconds = int(max_green_seconds)
        self.default_green_seconds = int(default_green_seconds)

    def _clamp(self, seconds: float) -> int:
        bounded = max(self.min_green_seconds, min(self.max_green_seconds, round(seconds)))
        return int(bounded)

    def recommend(self, prediction: TrafficPrediction) -> SignalRecommendation:
        """
        Produce a safe, bounded advisory green duration from a TrafficPrediction.

        Falls back to default_green_seconds whenever data is insufficient or
        prediction uncertainty is flagged as high.
        """
        if prediction.status != "OK" or prediction.high_uncertainty:
            why = (
                "insufficient training data"
                if prediction.status != "OK"
                else "high prediction uncertainty or domain shift"
            )
            return SignalRecommendation(
                advisory_only=True,
                recommended_green_seconds=self._clamp(self.default_green_seconds),
                min_green_seconds=self.min_green_seconds,
                max_green_seconds=self.max_green_seconds,
                fallback_used=True,
                basis="safe_default_fallback",
                reasoning=(
                    f"Using safe default advisory green time ({self.default_green_seconds}s) "
                    f"due to {why}."
                ),
            )

        congestion = prediction.predicted_next_congestion or "low"
        base = _CONGESTION_BASE_GREEN.get(congestion, float(self.default_green_seconds))

        # Bounded adjustment for forecasted flow and current queue occupancy proxy
        pred_flow = max(0.0, float(prediction.predicted_next_flow_rate or 0.0))
        flow_bonus = min(15.0, pred_flow * 0.25)

        queue_bonus = 0.0
        context = prediction.latest_observation_context or {}
        queue_est = context.get("queue_estimate")
        if queue_est is not None:
            queue_bonus = min(15.0, max(0.0, float(queue_est)) * 2.0)

        raw_green = base + flow_bonus + queue_bonus
        clamped = self._clamp(raw_green)

        return SignalRecommendation(
            advisory_only=True,
            recommended_green_seconds=clamped,
            min_green_seconds=self.min_green_seconds,
            max_green_seconds=self.max_green_seconds,
            fallback_used=False,
            basis=f"forecast_{prediction.congestion_model_used}",
            reasoning=(
                f"Advisory green time {clamped}s (clamped to "
                f"[{self.min_green_seconds}s, {self.max_green_seconds}s]) based on "
                f"predicted congestion={congestion!r}, predicted flow={pred_flow:.1f}/min, "
                f"and queue proxy={queue_est}."
            ),
        )
