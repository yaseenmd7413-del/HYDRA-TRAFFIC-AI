"""Traffic flow and congestion prediction engine for HYDRA."""

from src.prediction.dataset import (
    FEATURE_COLUMNS,
    VALID_CONGESTION_LABELS,
    PreparedTrafficDataset,
    build_supervised_dataset,
)
from src.prediction.predict import TrafficPrediction, TrafficPredictor
from src.prediction.retrainer import PeriodicRetrainer, RetrainDecision
from src.prediction.train import (
    ClassificationMetrics,
    RegressionMetrics,
    TrainingOutcome,
    save_bundle_atomically,
    select_preferred_congestion_model,
    select_preferred_flow_model,
    train_and_evaluate,
    train_from_repository,
)

__all__ = [
    "FEATURE_COLUMNS",
    "VALID_CONGESTION_LABELS",
    "ClassificationMetrics",
    "PeriodicRetrainer",
    "PreparedTrafficDataset",
    "RegressionMetrics",
    "RetrainDecision",
    "TrafficPrediction",
    "TrafficPredictor",
    "TrainingOutcome",
    "build_supervised_dataset",
    "save_bundle_atomically",
    "select_preferred_congestion_model",
    "select_preferred_flow_model",
    "train_and_evaluate",
    "train_from_repository",
]
