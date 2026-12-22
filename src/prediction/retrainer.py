"""Controlled periodic retraining and model-promotion safeguards for HYDRA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

import config
from src.prediction.dataset import PreparedTrafficDataset, build_supervised_dataset
from src.prediction.train import (
    TrainingOutcome,
    save_bundle_atomically,
    train_and_evaluate,
)
from src.storage.repository import TrafficRepository


@dataclass(frozen=True, slots=True)
class RetrainDecision:
    """Outcome of evaluating whether a candidate model should replace the incumbent."""

    status: str  # "PROMOTED" | "SKIPPED" | "INSUFFICIENT_DATA" | "REJECTED_QUALITY" | "REJECTED_PROMOTION"
    promoted: bool
    reason: str
    valid_pairs: int
    new_valid_pairs: int
    training_outcome: TrainingOutcome | None = None


def _load_incumbent_metadata(
    artifact_path: Path,
    metadata_path: Path,
) -> dict[str, Any] | None:
    if not artifact_path.is_file() or not metadata_path.is_file():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _selected_flow_test_mae(test_metrics: dict[str, Any]) -> float | None:
    flow_metrics = test_metrics.get("flow", {})
    preferred = flow_metrics.get("preferred_model", "persistence_baseline")
    entry = flow_metrics.get(preferred, {})
    return entry.get("mae")


def _check_training_data_quality(dataset: PreparedTrafficDataset) -> str | None:
    df = dataset.supervised_df
    if df.empty:
        return "Supervised dataset is empty."
    flow_targets = df["target_next_flow_rate"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(flow_targets)):
        return "Flow prediction target contains non-finite values."
    if float(np.std(flow_targets)) <= 1e-9:
        return "Flow prediction target has zero variance; cannot train a meaningful model."
    if df["target_next_congestion"].isna().any():
        return "Congestion target contains missing labels."
    return None


class PeriodicRetrainer:
    """
    Manages controlled periodic retraining without retraining on every frame/window.

    Preserves the currently approved model artifact if cooldown/threshold,
    data-quality, or promotion gates fail.
    """

    def __init__(
        self,
        min_valid_pairs: int = config.MIN_VALID_PAIRS,
        min_new_pairs: int = config.RETRAIN_MIN_NEW_PAIRS,
        cooldown_sec: float = config.RETRAIN_COOLDOWN_SEC,
        max_mae_degradation_ratio: float = 0.10,
        artifact_path: Path = config.MODEL_ARTIFACT_PATH,
        metadata_path: Path = config.MODEL_METADATA_PATH,
    ) -> None:
        if min_valid_pairs < 30:
            raise ValueError("min_valid_pairs must be >= 30.")
        if min_new_pairs < 1:
            raise ValueError("min_new_pairs must be >= 1.")
        if cooldown_sec < 0.0:
            raise ValueError("cooldown_sec must be >= 0.0.")
        if max_mae_degradation_ratio < 0.0:
            raise ValueError("max_mae_degradation_ratio must be >= 0.0.")

        self.min_valid_pairs = int(min_valid_pairs)
        self.min_new_pairs = int(min_new_pairs)
        self.cooldown_sec = float(cooldown_sec)
        self.max_mae_degradation_ratio = float(max_mae_degradation_ratio)
        self.artifact_path = Path(artifact_path)
        self.metadata_path = Path(metadata_path)

    def maybe_retrain(
        self,
        repository: TrafficRepository,
        expected_window_sec: float = config.DEFAULT_WINDOW_SECONDS,
        now_utc: datetime | None = None,
        force: bool = False,
    ) -> RetrainDecision:
        """Check retraining eligibility, train in memory, validate, and atomically promote."""
        current_time = now_utc or datetime.now(UTC)
        incumbent = _load_incumbent_metadata(self.artifact_path, self.metadata_path)
        dataset = build_supervised_dataset(
            repository=repository,
            expected_window_sec=expected_window_sec,
        )

        incumbent_pairs = 0
        if incumbent is not None:
            incumbent_pairs = int(
                incumbent.get("training_data_range", {}).get("valid_pairs_used", 0)
            )
        new_valid_pairs = max(0, dataset.valid_pairs - incumbent_pairs)

        # 1. Cooldown and minimum-new-pairs guard when an incumbent exists
        if incumbent is not None and not force:
            trained_at_raw = incumbent.get("trained_at_utc")
            if isinstance(trained_at_raw, str):
                try:
                    trained_at = datetime.fromisoformat(trained_at_raw)
                    elapsed_sec = (current_time - trained_at).total_seconds()
                    if elapsed_sec < self.cooldown_sec:
                        return RetrainDecision(
                            status="SKIPPED",
                            promoted=False,
                            reason=(
                                f"Retraining cooldown active ({elapsed_sec:.1f}s < "
                                f"{self.cooldown_sec:.1f}s). Incumbent preserved."
                            ),
                            valid_pairs=dataset.valid_pairs,
                            new_valid_pairs=new_valid_pairs,
                        )
                except ValueError:
                    pass

            if new_valid_pairs < self.min_new_pairs:
                return RetrainDecision(
                    status="SKIPPED",
                    promoted=False,
                    reason=(
                        f"Only {new_valid_pairs} new valid pairs since last training "
                        f"(requires >= {self.min_new_pairs}). Incumbent preserved."
                    ),
                    valid_pairs=dataset.valid_pairs,
                    new_valid_pairs=new_valid_pairs,
                )

        # 2. Minimum data guard
        if dataset.valid_pairs < self.min_valid_pairs:
            return RetrainDecision(
                status="INSUFFICIENT_DATA",
                promoted=False,
                reason=(
                    f"Found {dataset.valid_pairs} valid consecutive pairs; requires "
                    f">= {self.min_valid_pairs}."
                ),
                valid_pairs=dataset.valid_pairs,
                new_valid_pairs=new_valid_pairs,
            )

        # 3. Data-quality checks
        quality_error = _check_training_data_quality(dataset)
        if quality_error is not None:
            return RetrainDecision(
                status="REJECTED_QUALITY",
                promoted=False,
                reason=f"Data-quality check failed: {quality_error}",
                valid_pairs=dataset.valid_pairs,
                new_valid_pairs=new_valid_pairs,
            )

        # 4. Train candidate in memory without touching incumbent files yet
        outcome = train_and_evaluate(
            dataset=dataset,
            min_valid_pairs=self.min_valid_pairs,
            save_artifacts=False,
            artifact_path=self.artifact_path,
            metadata_path=self.metadata_path,
        )
        if outcome.status != "TRAINED" or outcome.bundle is None or outcome.metadata is None:
            return RetrainDecision(
                status="INSUFFICIENT_DATA",
                promoted=False,
                reason=outcome.reason,
                valid_pairs=dataset.valid_pairs,
                new_valid_pairs=new_valid_pairs,
                training_outcome=outcome,
            )

        # 5. Promotion gate vs incumbent (when incumbent exists)
        if incumbent is not None and not force:
            inc_mae = _selected_flow_test_mae(incumbent.get("test_metrics", {}))
            cand_mae = _selected_flow_test_mae(outcome.test_metrics)
            if inc_mae is not None and cand_mae is not None:
                max_allowed = inc_mae * (1.0 + self.max_mae_degradation_ratio)
                if cand_mae > max_allowed:
                    return RetrainDecision(
                        status="REJECTED_PROMOTION",
                        promoted=False,
                        reason=(
                            f"Candidate flow MAE ({cand_mae:.4f}) exceeded allowed threshold "
                            f"({max_allowed:.4f} vs incumbent {inc_mae:.4f}). Incumbent preserved."
                        ),
                        valid_pairs=dataset.valid_pairs,
                        new_valid_pairs=new_valid_pairs,
                        training_outcome=outcome,
                    )

        # 6. Atomic write and promotion
        save_bundle_atomically(
            bundle=outcome.bundle,
            metadata=outcome.metadata,
            artifact_path=self.artifact_path,
            metadata_path=self.metadata_path,
        )
        return RetrainDecision(
            status="PROMOTED",
            promoted=True,
            reason="Candidate passed data-quality, validation, and promotion checks.",
            valid_pairs=dataset.valid_pairs,
            new_valid_pairs=new_valid_pairs,
            training_outcome=outcome,
        )
