"""Traffic prediction inference with honest heuristic uncertainty and domain-shift flags."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.prediction.dataset import build_supervised_dataset
from src.storage.repository import TrafficRepository


@dataclass(frozen=True, slots=True)
class TrafficPrediction:
    """Next-window traffic forecast with explicit uncertainty and honesty metadata."""

    status: str  # "OK" | "INSUFFICIENT_DATA"
    reason: str
    model_version: str | None
    flow_model_used: str
    congestion_model_used: str
    predicted_next_flow_rate: float | None
    flow_uncertainty_std: float | None
    flow_heuristic_range: tuple[float, float] | None
    flow_uncertainty_kind: str
    predicted_next_congestion: str | None
    congestion_probability_estimates: dict[str, float] | None
    congestion_probability_margin: float | None
    congestion_probability_kind: str
    high_uncertainty: bool
    domain_shift_warning: bool
    uncertainty_notes: tuple[str, ...]
    latest_observation_context: dict[str, Any] | None = None


def _extract_latest_context(latest_row: pd.Series) -> dict[str, Any]:
    queue_val = latest_row["queue_estimate"]
    return {
        "source_id": str(latest_row["source_id"]),
        "roi_id": str(latest_row["roi_id"]) if pd.notna(latest_row["roi_id"]) else None,
        "session_id": str(latest_row["session_id"]),
        "is_live": bool(latest_row["is_live"] >= 0.5),
        "video_timestamp_sec": float(latest_row["video_timestamp_sec"]),
        "flow_rate_per_min": float(latest_row["flow_rate_per_min"]),
        "density_score": float(latest_row["density_score"]),
        "pcu_load": float(latest_row["pcu_load"]),
        "queue_estimate": float(queue_val) if pd.notna(queue_val) else None,
        "congestion_level_current": (
            str(latest_row["congestion_level_current"])
            if pd.notna(latest_row["congestion_level_current"])
            else None
        ),
    }


class TrafficPredictor:
    """Loads a validated model bundle (if present) to predict window t + 1."""

    def __init__(
        self,
        artifact_path: Path = config.MODEL_ARTIFACT_PATH,
    ) -> None:
        self.artifact_path = Path(artifact_path)

    def _load_bundle(self) -> dict[str, Any] | None:
        if not self.artifact_path.is_file():
            return None
        return joblib.load(self.artifact_path)

    def predict_from_features(self, features_df: pd.DataFrame) -> TrafficPrediction:
        """Predict next-window flow and congestion from a 1-row causal feature DataFrame."""
        if features_df.empty:
            return TrafficPrediction(
                status="INSUFFICIENT_DATA",
                reason="No feature rows provided for inference.",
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
                uncertainty_notes=("No observation features available.",),
                latest_observation_context=None,
            )

        latest_row = features_df.iloc[-1]
        context = _extract_latest_context(latest_row)
        bundle = self._load_bundle()

        if bundle is None:
            return TrafficPrediction(
                status="INSUFFICIENT_DATA",
                reason=(
                    "No trained model artifact exists yet. Process more traffic video "
                    f"windows (at least {config.MIN_VALID_PAIRS} consecutive pairs) before training."
                ),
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
                uncertainty_notes=(
                    "Model is not trained yet; predictions are withheld to avoid fabricating forecasts.",
                ),
                latest_observation_context=context,
            )

        feature_names = list(bundle["feature_names"])
        X_latest = features_df.iloc[[-1]][feature_names]

        notes: list[str] = [
            "Predictions are short-horizon estimates only and do not guarantee future traffic conditions."
        ]

        # Domain-shift check against sources/ROIs observed during training
        trained_sources = set(bundle.get("training_source_ids", ()))
        trained_rois = set(bundle.get("training_roi_ids", ()))
        domain_shift = False
        if trained_sources and context["source_id"] not in trained_sources:
            domain_shift = True
            notes.append(
                f"Domain shift warning: source_id {context['source_id']!r} was not seen during training."
            )
        if trained_rois and context["roi_id"] is not None and context["roi_id"] not in trained_rois:
            domain_shift = True
            notes.append(
                f"Domain shift warning: roi_id {context['roi_id']!r} was not seen during training."
            )

        # 1. Flow Prediction
        preferred_flow = bundle["preferred_flow_model"]
        flow_std: float | None = None
        flow_range: tuple[float, float] | None = None
        if preferred_flow == "random_forest":
            flow_pipe = bundle["flow_pipeline"]
            X_trans = flow_pipe.named_steps["preprocess"].transform(X_latest)
            rf_reg = flow_pipe.named_steps["model"]
            tree_preds = np.array(
                [max(0.0, float(tree.predict(X_trans)[0])) for tree in rf_reg.estimators_],
                dtype=np.float64,
            )
            pred_flow = round(float(np.mean(tree_preds)), 4)
            flow_std = round(float(np.std(tree_preds)), 4)
            p10, p90 = np.percentile(tree_preds, [10, 90])
            flow_range = (round(float(p10), 4), round(float(p90), 4))
            flow_uncertainty_kind = "heuristic_tree_std_and_p10_p90"
            notes.append(
                "Flow spread is a heuristic Random Forest tree-ensemble variance estimate, "
                "not a calibrated statistical confidence interval."
            )
        else:
            pred_flow = round(max(0.0, context["flow_rate_per_min"]), 4)
            flow_uncertainty_kind = "persistence_baseline_no_interval"
            notes.append(
                "Persistence baseline retained for flow because Random Forest did not outperform it."
            )

        # 2. Congestion Classification
        preferred_cls = bundle["preferred_congestion_model"]
        prob_map: dict[str, float] | None = None
        prob_margin: float | None = None
        top_prob: float | None = None
        cls_pipe = bundle.get("congestion_pipeline")
        if preferred_cls == "random_forest" and cls_pipe is not None:
            probs = cls_pipe.predict_proba(X_latest)[0]
            classes = [str(c) for c in cls_pipe.classes_]
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs, strict=True)}
            sorted_probs = sorted(probs, reverse=True)
            top_prob = float(sorted_probs[0])
            prob_margin = round(
                float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else float(sorted_probs[0]),
                4,
            )
            pred_congestion = classes[int(np.argmax(probs))]
            congestion_prob_kind = "uncalibrated_rf_probability_estimate"
            notes.append(
                "Congestion probabilities are uncalibrated Random Forest class frequencies, "
                "not calibrated probability confidence."
            )
        else:
            pred_congestion = context["congestion_level_current"] or "low"
            congestion_prob_kind = "persistence_baseline_no_probability"
            notes.append(
                "Persistence baseline retained for congestion level."
            )

        high_uncertainty = domain_shift
        if flow_std is not None and flow_std > 0.35 * max(pred_flow, 1.0):
            high_uncertainty = True
            notes.append("High uncertainty: tree-level flow spread is large relative to forecast.")
        if top_prob is not None and top_prob < 0.55:
            high_uncertainty = True
            notes.append("High uncertainty: top predicted congestion class probability < 0.55.")

        return TrafficPrediction(
            status="OK",
            reason="Forecast generated from saved model bundle.",
            model_version=str(bundle["model_version"]),
            flow_model_used=preferred_flow,
            congestion_model_used=preferred_cls,
            predicted_next_flow_rate=pred_flow,
            flow_uncertainty_std=flow_std,
            flow_heuristic_range=flow_range,
            flow_uncertainty_kind=flow_uncertainty_kind,
            predicted_next_congestion=pred_congestion,
            congestion_probability_estimates=prob_map,
            congestion_probability_margin=prob_margin,
            congestion_probability_kind=congestion_prob_kind,
            high_uncertainty=high_uncertainty,
            domain_shift_warning=domain_shift,
            uncertainty_notes=tuple(notes),
            latest_observation_context=context,
        )

    def predict_latest(
        self,
        repository: TrafficRepository,
        expected_window_sec: float = config.DEFAULT_WINDOW_SECONDS,
    ) -> TrafficPrediction:
        """Build causal features for the latest stored SQLite observation and predict t + 1."""
        dataset = build_supervised_dataset(
            repository=repository,
            expected_window_sec=expected_window_sec,
        )
        if dataset.latest_features_df is None:
            return TrafficPrediction(
                status="INSUFFICIENT_DATA",
                reason="No traffic observations found in database.",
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
                uncertainty_notes=("Database contains zero traffic observations.",),
                latest_observation_context=None,
            )
        return self.predict_from_features(dataset.latest_features_df)
