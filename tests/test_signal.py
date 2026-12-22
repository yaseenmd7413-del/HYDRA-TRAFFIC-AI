"""Tests for Stage 1C advisory-only signal timing safety bounds and fallbacks."""

from __future__ import annotations

import pytest

from src.prediction import TrafficPrediction
from src.signal import SIGNAL_SAFETY_DISCLAIMER, SignalAdvisor


def test_signal_advisor_uses_safe_fallback_when_insufficient_data() -> None:
    advisor = SignalAdvisor(min_green_seconds=15, max_green_seconds=90, default_green_seconds=30)
    prediction = TrafficPrediction(
        status="INSUFFICIENT_DATA",
        reason="Need more observations",
        model_version=None,
        flow_model_used="none",
        congestion_model_used="none",
        predicted_next_flow_rate=None,
        flow_uncertainty_std=None,
        flow_heuristic_range=None,
        flow_uncertainty_kind="unavailable",
        predicted_next_congestion=None,
        congestion_probability_estimates=None,
        congestion_probability_margin=None,
        congestion_probability_kind="unavailable",
        high_uncertainty=True,
        domain_shift_warning=False,
        uncertainty_notes=("Not enough data",),
    )

    rec = advisor.recommend(prediction)
    assert rec.advisory_only is True
    assert rec.fallback_used is True
    assert rec.recommended_green_seconds == 30
    assert rec.min_green_seconds <= rec.recommended_green_seconds <= rec.max_green_seconds
    assert "pedestrian" in rec.safety_disclaimer.lower()
    assert rec.safety_disclaimer == SIGNAL_SAFETY_DISCLAIMER


def test_signal_advisor_uses_safe_fallback_on_high_uncertainty() -> None:
    advisor = SignalAdvisor(min_green_seconds=15, max_green_seconds=90, default_green_seconds=30)
    uncertain_pred = TrafficPrediction(
        status="OK",
        reason="OK",
        model_version="v1",
        flow_model_used="random_forest",
        congestion_model_used="random_forest",
        predicted_next_flow_rate=80.0,
        flow_uncertainty_std=50.0,
        flow_heuristic_range=(10.0, 140.0),
        flow_uncertainty_kind="heuristic_tree_std_and_p10_p90",
        predicted_next_congestion="high",
        congestion_probability_estimates={"low": 0.3, "medium": 0.34, "high": 0.36},
        congestion_probability_margin=0.02,
        congestion_probability_kind="uncalibrated_rf_probability_estimate",
        high_uncertainty=True,
        domain_shift_warning=False,
        uncertainty_notes=("High uncertainty",),
    )

    rec = advisor.recommend(uncertain_pred)
    assert rec.advisory_only is True
    assert rec.fallback_used is True
    assert rec.recommended_green_seconds == 30


def test_signal_advisor_clamps_extreme_demand_within_safety_bounds() -> None:
    advisor = SignalAdvisor(min_green_seconds=15, max_green_seconds=90, default_green_seconds=30)
    extreme_pred = TrafficPrediction(
        status="OK",
        reason="OK",
        model_version="v1",
        flow_model_used="random_forest",
        congestion_model_used="random_forest",
        predicted_next_flow_rate=500.0,
        flow_uncertainty_std=5.0,
        flow_heuristic_range=(490.0, 510.0),
        flow_uncertainty_kind="heuristic_tree_std_and_p10_p90",
        predicted_next_congestion="high",
        congestion_probability_estimates={"low": 0.05, "medium": 0.1, "high": 0.85},
        congestion_probability_margin=0.75,
        congestion_probability_kind="uncalibrated_rf_probability_estimate",
        high_uncertainty=False,
        domain_shift_warning=False,
        uncertainty_notes=("OK",),
        latest_observation_context={"queue_estimate": 50.0},
    )

    rec = advisor.recommend(extreme_pred)
    assert rec.advisory_only is True
    assert rec.fallback_used is False
    assert rec.recommended_green_seconds == 90


def test_signal_advisor_validates_bounds_on_init() -> None:
    with pytest.raises(ValueError):
        SignalAdvisor(min_green_seconds=2, max_green_seconds=60, default_green_seconds=30)
    with pytest.raises(ValueError):
        SignalAdvisor(min_green_seconds=20, max_green_seconds=20, default_green_seconds=20)
    with pytest.raises(ValueError):
        SignalAdvisor(min_green_seconds=20, max_green_seconds=60, default_green_seconds=10)
