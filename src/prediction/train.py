"""Chronological training, baseline comparison, and atomic artifact persistence."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.prediction.dataset import PreparedTrafficDataset, build_supervised_dataset
from src.storage.repository import TrafficRepository


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Honest regression evaluation metrics (handles zero-variance R2 safely)."""

    mae: float | None
    rmse: float | None
    r2: float | None


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Honest classification evaluation metrics (handles single-class splits safely)."""

    accuracy: float | None
    macro_f1: float | None
    single_class_split: bool


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    """Complete result of chronological validation, testing, and optional persistence."""

    status: str  # "TRAINED" | "INSUFFICIENT_DATA"
    reason: str
    valid_pairs: int
    train_rows: int
    test_rows: int
    preferred_flow_model: str
    preferred_congestion_model: str
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    metadata: dict[str, Any] | None
    bundle: dict[str, Any] | None


def _build_preprocessor(feature_names: tuple[str, ...]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_transformer, list(feature_names))],
        remainder="drop",
    )


def _safe_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    if len(y_true) == 0:
        return RegressionMetrics(mae=None, rmse=None, r2=None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2: float | None
    if len(y_true) < 2 or float(np.var(y_true)) <= 1e-12:
        r2 = None
    else:
        r2 = float(r2_score(y_true, y_pred))
    return RegressionMetrics(mae=round(mae, 4), rmse=round(rmse, 4), r2=round(r2, 4) if r2 is not None else None)


def _safe_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ClassificationMetrics:
    if len(y_true) == 0:
        return ClassificationMetrics(accuracy=None, macro_f1=None, single_class_split=True)
    unique_classes = len(set(y_true.tolist()))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return ClassificationMetrics(
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        single_class_split=unique_classes < 2,
    )


def _build_flow_pipeline(
    feature_names: tuple[str, ...],
    max_depth: int,
    random_state: int,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(feature_names)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=max_depth,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _build_congestion_pipeline(
    feature_names: tuple[str, ...],
    max_depth: int,
    random_state: int,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(feature_names)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=max_depth,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _chronological_cv_flow(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    random_state: int,
) -> tuple[int, dict[str, Any]]:
    """Use TimeSeriesSplit on train_df ONLY to select RF depth and compare vs persistence."""
    X = train_df[list(feature_names)]
    y = train_df["target_next_flow_rate"].to_numpy(dtype=np.float64)
    persist_all = train_df["flow_rate_per_min"].to_numpy(dtype=np.float64)

    n_splits = min(3, max(2, len(train_df) // 10))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    candidate_depths = (6, 10)
    depth_maes: dict[int, list[float]] = {d: [] for d in candidate_depths}
    persist_maes: list[float] = []
    dummy_maes: list[float] = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        persist_maes.append(float(mean_absolute_error(y_val, persist_all[val_idx])))
        dummy = DummyRegressor(strategy="median").fit(X_tr, y_tr)
        dummy_maes.append(float(mean_absolute_error(y_val, dummy.predict(X_val))))

        for depth in candidate_depths:
            pipe = _build_flow_pipeline(feature_names, max_depth=depth, random_state=random_state)
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_val)
            depth_maes[depth].append(float(mean_absolute_error(y_val, preds)))

    mean_by_depth = {d: float(np.mean(vals)) for d, vals in depth_maes.items()}
    best_depth = min(mean_by_depth, key=lambda d: mean_by_depth[d])
    return best_depth, {
        "n_splits": n_splits,
        "selected_max_depth": best_depth,
        "random_forest_cv_mae": round(mean_by_depth[best_depth], 4),
        "persistence_cv_mae": round(float(np.mean(persist_maes)), 4),
        "dummy_cv_mae": round(float(np.mean(dummy_maes)), 4),
    }


def _chronological_cv_congestion(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    random_state: int,
) -> tuple[int, dict[str, Any]]:
    """Use TimeSeriesSplit on train_df ONLY to select RF depth for congestion classification."""
    X = train_df[list(feature_names)]
    y = train_df["target_next_congestion"].to_numpy(dtype=str)
    persist_all = train_df["congestion_level_current"].fillna("low").to_numpy(dtype=str)

    if len(set(y.tolist())) < 2:
        return 6, {
            "n_splits": 0,
            "status": "INSUFFICIENT_CLASS_DIVERSITY",
            "random_forest_cv_macro_f1": None,
            "persistence_cv_macro_f1": None,
            "dummy_cv_macro_f1": None,
        }

    n_splits = min(3, max(2, len(train_df) // 10))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    candidate_depths = (6, 10)
    depth_f1s: dict[int, list[float]] = {d: [] for d in candidate_depths}
    persist_f1s: list[float] = []
    dummy_f1s: list[float] = []
    valid_folds = 0

    for train_idx, val_idx in tscv.split(X):
        y_tr, y_val = y[train_idx], y[val_idx]
        if len(set(y_tr.tolist())) < 2:
            continue
        valid_folds += 1
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]

        persist_f1s.append(
            float(f1_score(y_val, persist_all[val_idx], average="macro", zero_division=0))
        )
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        dummy_f1s.append(
            float(f1_score(y_val, dummy.predict(X_val), average="macro", zero_division=0))
        )

        for depth in candidate_depths:
            pipe = _build_congestion_pipeline(feature_names, max_depth=depth, random_state=random_state)
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_val)
            depth_f1s[depth].append(
                float(f1_score(y_val, preds, average="macro", zero_division=0))
            )

    if valid_folds == 0:
        return 6, {
            "n_splits": 0,
            "status": "INSUFFICIENT_VALIDATION_CLASS_DIVERSITY",
            "random_forest_cv_macro_f1": None,
            "persistence_cv_macro_f1": None,
            "dummy_cv_macro_f1": None,
        }

    mean_by_depth = {d: float(np.mean(vals)) for d, vals in depth_f1s.items()}
    best_depth = max(mean_by_depth, key=lambda d: mean_by_depth[d])
    return best_depth, {
        "n_splits": valid_folds,
        "status": "OK",
        "selected_max_depth": best_depth,
        "random_forest_cv_macro_f1": round(mean_by_depth[best_depth], 4),
        "persistence_cv_macro_f1": round(float(np.mean(persist_f1s)), 4),
        "dummy_cv_macro_f1": round(float(np.mean(dummy_f1s)), 4),
    }


def select_preferred_flow_model(flow_val_metrics: dict[str, Any]) -> str:
    """Select between random_forest and persistence_baseline using CV metrics ONLY."""
    rf_cv = flow_val_metrics.get("random_forest_cv_mae")
    persist_cv = flow_val_metrics.get("persistence_cv_mae")
    if rf_cv is not None and persist_cv is not None and rf_cv < persist_cv:
        return "random_forest"
    return "persistence_baseline"


def select_preferred_congestion_model(cls_val_metrics: dict[str, Any]) -> str:
    """Select between random_forest and persistence_baseline using CV metrics ONLY."""
    val_rf_f1 = cls_val_metrics.get("random_forest_cv_macro_f1")
    val_persist_f1 = cls_val_metrics.get("persistence_cv_macro_f1")
    if val_rf_f1 is not None and val_persist_f1 is not None and val_rf_f1 > val_persist_f1:
        return "random_forest"
    return "persistence_baseline"


def save_bundle_atomically(
    bundle: dict[str, Any],
    metadata: dict[str, Any],
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
) -> None:
    """Write model artifact and metadata to temporary files, verify, then atomically replace."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_artifact = artifact_path.with_name(f".{artifact_path.name}.tmp.{uuid.uuid4().hex[:8]}")
    tmp_metadata = metadata_path.with_name(f".{metadata_path.name}.tmp.{uuid.uuid4().hex[:8]}")

    try:
        joblib.dump(bundle, tmp_artifact, compress=3)
        # Verify the written bundle can be read back before promoting.
        _ = joblib.load(tmp_artifact)
        tmp_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        os.replace(tmp_artifact, artifact_path)
        os.replace(tmp_metadata, metadata_path)
    finally:
        if tmp_artifact.exists():
            tmp_artifact.unlink(missing_ok=True)
        if tmp_metadata.exists():
            tmp_metadata.unlink(missing_ok=True)


def train_and_evaluate(
    dataset: PreparedTrafficDataset,
    min_valid_pairs: int = config.MIN_VALID_PAIRS,
    min_train_rows: int = config.MIN_TRAIN_ROWS,
    min_test_rows: int = config.MIN_TEST_ROWS,
    test_fraction: float = config.DEFAULT_TEST_FRACTION,
    random_state: int = config.RANDOM_SEED,
    save_artifacts: bool = True,
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
) -> TrainingOutcome:
    """
    Train and chronologically evaluate baseline vs Random Forest traffic predictors.

    Returns status="INSUFFICIENT_DATA" and writes NO artifacts when minimum-data
    requirements are not satisfied.
    """
    n_rows = dataset.valid_pairs
    if n_rows < min_valid_pairs:
        return TrainingOutcome(
            status="INSUFFICIENT_DATA",
            reason=(
                f"Need at least {min_valid_pairs} valid consecutive pairs for an 80/20 "
                f"chronological split; found {n_rows}."
            ),
            valid_pairs=n_rows,
            train_rows=0,
            test_rows=0,
            preferred_flow_model="none",
            preferred_congestion_model="none",
            validation_metrics={},
            test_metrics={},
            metadata=None,
            bundle=None,
        )

    n_test = max(min_test_rows, round(n_rows * test_fraction))
    n_train = n_rows - n_test
    if n_train < min_train_rows or n_test < min_test_rows:
        return TrainingOutcome(
            status="INSUFFICIENT_DATA",
            reason=(
                f"Chronological split produced train={n_train}, test={n_test}; "
                f"minimum required is train>={min_train_rows}, test>={min_test_rows}."
            ),
            valid_pairs=n_rows,
            train_rows=n_train,
            test_rows=n_test,
            preferred_flow_model="none",
            preferred_congestion_model="none",
            validation_metrics={},
            test_metrics={},
            metadata=None,
            bundle=None,
        )

    df = dataset.supervised_df
    train_df = df.iloc[:n_train].reset_index(drop=True)
    test_df = df.iloc[n_train:].reset_index(drop=True)

    # 1. Chronological validation on train_df ONLY (test_df remains untouched)
    best_flow_depth, flow_val_metrics = _chronological_cv_flow(
        train_df, dataset.feature_names, random_state=random_state
    )
    best_cls_depth, cls_val_metrics = _chronological_cv_congestion(
        train_df, dataset.feature_names, random_state=random_state
    )

    X_train = train_df[list(dataset.feature_names)]
    X_test = test_df[list(dataset.feature_names)]
    y_flow_train = train_df["target_next_flow_rate"].to_numpy(dtype=np.float64)
    y_flow_test = test_df["target_next_flow_rate"].to_numpy(dtype=np.float64)

    # 2. Fit final flow models on train_df and evaluate ONCE on test_df
    flow_pipeline = _build_flow_pipeline(
        dataset.feature_names, max_depth=best_flow_depth, random_state=random_state
    )
    flow_pipeline.fit(X_train, y_flow_train)
    dummy_flow = DummyRegressor(strategy="median").fit(X_train, y_flow_train)

    rf_flow_test_preds = flow_pipeline.predict(X_test)
    dummy_flow_test_preds = dummy_flow.predict(X_test)
    persist_flow_test_preds = test_df["flow_rate_per_min"].to_numpy(dtype=np.float64)

    rf_flow_test_m = _safe_regression_metrics(y_flow_test, rf_flow_test_preds)
    persist_flow_test_m = _safe_regression_metrics(y_flow_test, persist_flow_test_preds)
    dummy_flow_test_m = _safe_regression_metrics(y_flow_test, dummy_flow_test_preds)

    # Model selection depends strictly on chronological CV (never held-out test metrics)
    preferred_flow_model = select_preferred_flow_model(flow_val_metrics)

    # 3. Fit congestion classifier if train_df has >= 2 classes; evaluate ONCE on test_df
    y_cls_train = train_df["target_next_congestion"].to_numpy(dtype=str)
    y_cls_test = test_df["target_next_congestion"].to_numpy(dtype=str)
    persist_cls_test_preds = test_df["congestion_level_current"].fillna("low").to_numpy(dtype=str)
    persist_cls_test_m = _safe_classification_metrics(y_cls_test, persist_cls_test_preds)

    dummy_cls = DummyClassifier(strategy="most_frequent").fit(X_train, y_cls_train)
    dummy_cls_test_m = _safe_classification_metrics(y_cls_test, dummy_cls.predict(X_test))

    congestion_pipeline: Pipeline | None = None
    rf_cls_test_m = ClassificationMetrics(accuracy=None, macro_f1=None, single_class_split=True)
    preferred_congestion_model = "persistence_baseline"

    if len(set(y_cls_train.tolist())) >= 2:
        congestion_pipeline = _build_congestion_pipeline(
            dataset.feature_names, max_depth=best_cls_depth, random_state=random_state
        )
        congestion_pipeline.fit(X_train, y_cls_train)
        rf_cls_test_m = _safe_classification_metrics(y_cls_test, congestion_pipeline.predict(X_test))
        preferred_congestion_model = select_preferred_congestion_model(cls_val_metrics)

    validation_metrics = {
        "flow": flow_val_metrics,
        "congestion": cls_val_metrics,
    }
    test_metrics = {
        "flow": {
            "random_forest": asdict(rf_flow_test_m),
            "persistence_baseline": asdict(persist_flow_test_m),
            "dummy_median": asdict(dummy_flow_test_m),
            "preferred_model": preferred_flow_model,
        },
        "congestion": {
            "random_forest": asdict(rf_cls_test_m),
            "persistence_baseline": asdict(persist_cls_test_m),
            "dummy_most_frequent": asdict(dummy_cls_test_m),
            "preferred_model": preferred_congestion_model,
        },
    }

    trained_at_utc = datetime.now(UTC).isoformat()
    model_version = f"hydra_pred_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"

    metadata: dict[str, Any] = {
        "model_version": model_version,
        "trained_at_utc": trained_at_utc,
        "feature_names": list(dataset.feature_names),
        "training_data_range": {
            "total_observations_seen": dataset.total_observations,
            "valid_pairs_used": n_rows,
            "train_rows": n_train,
            "test_rows": n_test,
            "gaps_detected": dataset.gaps_detected,
            "min_video_timestamp_sec": float(df["video_timestamp_sec"].min()),
            "max_video_timestamp_sec": float(df["video_timestamp_sec"].max()),
            "min_processing_timestamp": str(df["processing_timestamp"].iloc[0]),
            "max_processing_timestamp": str(df["processing_timestamp"].iloc[-1]),
        },
        "session_ids": list(dataset.session_ids),
        "source_ids": list(dataset.source_ids),
        "roi_ids": list(dataset.roi_ids),
        "preferred_flow_model": preferred_flow_model,
        "preferred_congestion_model": preferred_congestion_model,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }

    bundle: dict[str, Any] = {
        "model_version": model_version,
        "trained_at_utc": trained_at_utc,
        "feature_names": tuple(dataset.feature_names),
        "flow_pipeline": flow_pipeline,
        "congestion_pipeline": congestion_pipeline,
        "preferred_flow_model": preferred_flow_model,
        "preferred_congestion_model": preferred_congestion_model,
        "training_source_ids": dataset.source_ids,
        "training_roi_ids": dataset.roi_ids,
    }

    if save_artifacts:
        save_bundle_atomically(
            bundle=bundle,
            metadata=metadata,
            artifact_path=artifact_path,
            metadata_path=metadata_path,
        )

    return TrainingOutcome(
        status="TRAINED",
        reason="Chronological validation and held-out test evaluation completed.",
        valid_pairs=n_rows,
        train_rows=n_train,
        test_rows=n_test,
        preferred_flow_model=preferred_flow_model,
        preferred_congestion_model=preferred_congestion_model,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        metadata=metadata,
        bundle=bundle,
    )


def train_from_repository(
    repository: TrafficRepository,
    expected_window_sec: float = config.DEFAULT_WINDOW_SECONDS,
    save_artifacts: bool = True,
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
) -> TrainingOutcome:
    """Build supervised data from SQLite and run chronological training/evaluation."""
    dataset = build_supervised_dataset(
        repository=repository,
        expected_window_sec=expected_window_sec,
    )
    return train_and_evaluate(
        dataset=dataset,
        save_artifacts=save_artifacts,
        artifact_path=artifact_path,
        metadata_path=metadata_path,
    )
