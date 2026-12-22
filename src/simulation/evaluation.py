"""Simulation-based validation of Stage 1C prediction and Stage 1C SignalAdvisor."""

from __future__ import annotations

import tempfile
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import classification_report, confusion_matrix

import config
from src.prediction.dataset import (
    PreparedTrafficDataset,
    build_supervised_dataset,
)
from src.prediction.predict import TrafficPrediction, TrafficPredictor
from src.prediction.train import (
    ClassificationMetrics,
    TrainingOutcome,
    _build_congestion_pipeline,
    _build_flow_pipeline,
    _chronological_cv_congestion,
    _chronological_cv_flow,
    _safe_classification_metrics,
    _safe_regression_metrics,
    save_bundle_atomically,
    select_preferred_congestion_model,
    select_preferred_flow_model,
    train_and_evaluate,
)
from src.signal.recommender import SignalAdvisor, SignalRecommendation
from src.simulation.models import SimulatedTrafficObservation, SimulationSession
from src.simulation.storage import SimulationRepository
from src.storage.repository import TrafficRepository

CONGESTION_LABELS: tuple[str, ...] = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class ScenarioDatasetSummary:
    """Validation statistics for one individual simulation session."""

    session_id: str
    scenario_name: str
    observations: int
    valid_pairs: int
    gaps_detected: int
    target_class_counts: dict[str, int]
    status: str


@dataclass(frozen=True, slots=True)
class SimulationDatasetReport:
    """Complete dataset readiness and isolation report for hydra_simulation.db."""

    db_path: Path
    total_observations: int
    valid_pairs: int
    train_rows: int
    test_rows: int
    contiguous_segments: int
    gaps_detected: int
    target_class_counts: dict[str, int]
    missing_values_by_feature: dict[str, int]
    per_scenario: tuple[ScenarioDatasetSummary, ...]
    status: str  # "SUFFICIENT_DATA" | "INSUFFICIENT_DATA"
    real_db_exists: bool
    real_db_observations: int


@dataclass(frozen=True, slots=True)
class SplitEvaluationResult:
    """Chronological evaluation metrics for a combined or per-scenario split."""

    name: str
    status: str  # "TRAINED" | "INSUFFICIENT_DATA"
    reason: str
    valid_pairs: int
    train_rows: int
    test_rows: int
    train_class_counts: dict[str, int]
    test_class_counts: dict[str, int]
    single_class_train: bool
    single_class_test: bool
    preferred_flow_model: str
    preferred_congestion_model: str
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    confusion_matrix_labels: tuple[str, ...]
    confusion_matrix_values: list[list[int]] | None
    per_class_metrics: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class SimulationEvaluationReport:
    """Combined, within-session chronological, and per-scenario evaluation report."""

    dataset_report: SimulationDatasetReport
    combined_training: TrainingOutcome
    confusion_matrix_labels: tuple[str, ...]
    confusion_matrix_values: list[list[int]] | None
    per_class_metrics: dict[str, Any] | None
    per_scenario_training: dict[str, TrainingOutcome]
    advisory_examples: tuple[tuple[str, TrafficPrediction, SignalRecommendation], ...]
    within_session_chronological: SplitEvaluationResult | None = None
    per_scenario_evaluations: dict[str, SplitEvaluationResult] | None = None


class _FilteredSimulationView:
    """Read-only adapter exposing selected simulation sessions to build_supervised_dataset."""

    def __init__(self, repo: SimulationRepository, session_ids: set[str]) -> None:
        self._repo = repo
        self._session_ids = session_ids

    def get_sessions(self) -> list[SimulationSession]:
        return [s for s in self._repo.get_sessions() if s.session_id in self._session_ids]

    def get_observations(self) -> list[SimulatedTrafficObservation]:
        return [o for o in self._repo.get_observations() if o.session_id in self._session_ids]


def _compute_split_sizes(
    n_rows: int,
    min_valid_pairs: int = config.MIN_VALID_PAIRS,
    min_train_rows: int = config.MIN_TRAIN_ROWS,
    min_test_rows: int = config.MIN_TEST_ROWS,
    test_fraction: float = config.DEFAULT_TEST_FRACTION,
) -> tuple[int, int]:
    if n_rows < min_valid_pairs:
        return 0, 0
    n_test = max(min_test_rows, round(n_rows * test_fraction))
    n_train = n_rows - n_test
    if n_train < min_train_rows or n_test < min_test_rows:
        return 0, 0
    return n_train, n_test


def _within_session_chronological_split(
    df: pd.DataFrame,
    session_ids: tuple[str, ...],
    test_fraction: float = config.DEFAULT_TEST_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split EACH session chronologically (first 80% train, last 20% test).

    Preserves session boundaries, guarantees zero future leakage, avoids random
    shuffling, and keeps multi-scenario representation across both partitions.
    """
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for sid in session_ids:
        sess_df = df[df["session_id"] == sid]
        n = len(sess_df)
        if n == 0:
            continue
        n_test = max(1, round(n * test_fraction)) if n >= 5 else 0
        split_idx = n - n_test
        if split_idx > 0:
            train_parts.append(sess_df.iloc[:split_idx])
        if n_test > 0:
            test_parts.append(sess_df.iloc[split_idx:])

    train_df = (
        pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0].copy()
    )
    test_df = (
        pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0].copy()
    )
    return train_df, test_df


def _evaluate_train_test_split(
    name: str,
    dataset: PreparedTrafficDataset,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    min_valid_pairs: int = config.MIN_VALID_PAIRS,
    min_train_rows: int = config.MIN_TRAIN_ROWS,
    min_test_rows: int = config.MIN_TEST_ROWS,
    random_state: int = config.RANDOM_SEED,
) -> tuple[SplitEvaluationResult, dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate baseline vs Random Forest on an explicit chronological train/test split."""
    n_rows = len(train_df) + len(test_df)
    train_classes = (
        dict(Counter(train_df["target_next_congestion"].tolist()))
        if not train_df.empty
        else {}
    )
    test_classes = (
        dict(Counter(test_df["target_next_congestion"].tolist()))
        if not test_df.empty
        else {}
    )

    if (
        n_rows < min_valid_pairs
        or len(train_df) < min_train_rows
        or len(test_df) < min_test_rows
    ):
        return (
            SplitEvaluationResult(
                name=name,
                status="INSUFFICIENT_DATA",
                reason=(
                    f"Found valid_pairs={n_rows} (train={len(train_df)}, test={len(test_df)}); "
                    f"requires valid_pairs>={min_valid_pairs}, train>={min_train_rows}, test>={min_test_rows}."
                ),
                valid_pairs=n_rows,
                train_rows=len(train_df),
                test_rows=len(test_df),
                train_class_counts=train_classes,
                test_class_counts=test_classes,
                single_class_train=len(train_classes) < 2,
                single_class_test=len(test_classes) < 2,
                preferred_flow_model="none",
                preferred_congestion_model="none",
                validation_metrics={},
                test_metrics={},
                confusion_matrix_labels=CONGESTION_LABELS,
                confusion_matrix_values=None,
                per_class_metrics=None,
            ),
            None,
            None,
        )

    best_flow_depth, flow_val = _chronological_cv_flow(
        train_df, dataset.feature_names, random_state=random_state
    )
    best_cls_depth, cls_val = _chronological_cv_congestion(
        train_df, dataset.feature_names, random_state=random_state
    )

    X_train = train_df[list(dataset.feature_names)]
    X_test = test_df[list(dataset.feature_names)]
    y_flow_train = train_df["target_next_flow_rate"].to_numpy(dtype=np.float64)
    y_flow_test = test_df["target_next_flow_rate"].to_numpy(dtype=np.float64)

    flow_pipe = _build_flow_pipeline(
        dataset.feature_names, max_depth=best_flow_depth, random_state=random_state
    )
    flow_pipe.fit(X_train, y_flow_train)
    dummy_flow = DummyRegressor(strategy="median").fit(X_train, y_flow_train)

    rf_flow_m = _safe_regression_metrics(y_flow_test, flow_pipe.predict(X_test))
    persist_flow_m = _safe_regression_metrics(
        y_flow_test, test_df["flow_rate_per_min"].to_numpy(dtype=np.float64)
    )
    dummy_flow_m = _safe_regression_metrics(y_flow_test, dummy_flow.predict(X_test))

    # Model selection depends strictly on chronological CV (never held-out test metrics)
    preferred_flow = select_preferred_flow_model(flow_val)

    y_cls_train = train_df["target_next_congestion"].to_numpy(dtype=str)
    y_cls_test = test_df["target_next_congestion"].to_numpy(dtype=str)
    persist_cls_preds = test_df["congestion_level_current"].fillna("low").to_numpy(dtype=str)
    persist_cls_m = _safe_classification_metrics(y_cls_test, persist_cls_preds)
    dummy_cls = DummyClassifier(strategy="most_frequent").fit(X_train, y_cls_train)
    dummy_cls_m = _safe_classification_metrics(y_cls_test, dummy_cls.predict(X_test))

    single_class_train = len(train_classes) < 2
    single_class_test = len(test_classes) < 2
    cls_pipe = None
    rf_cls_m = ClassificationMetrics(accuracy=None, macro_f1=None, single_class_split=single_class_test)
    preferred_cls = "persistence_baseline"
    selected_cls_preds = persist_cls_preds

    if not single_class_train:
        cls_pipe = _build_congestion_pipeline(
            dataset.feature_names, max_depth=best_cls_depth, random_state=random_state
        )
        cls_pipe.fit(X_train, y_cls_train)
        rf_cls_preds = cls_pipe.predict(X_test)
        rf_cls_m = _safe_classification_metrics(y_cls_test, rf_cls_preds)
        preferred_cls = select_preferred_congestion_model(cls_val)
        if preferred_cls == "random_forest":
            selected_cls_preds = rf_cls_preds

    cm_vals = confusion_matrix(
        y_cls_test, selected_cls_preds, labels=list(CONGESTION_LABELS)
    ).tolist()
    per_class = classification_report(
        y_cls_test,
        selected_cls_preds,
        labels=list(CONGESTION_LABELS),
        output_dict=True,
        zero_division=0,
    )

    val_metrics = {"flow": flow_val, "congestion": cls_val}
    test_metrics = {
        "flow": {
            "random_forest": asdict(rf_flow_m),
            "persistence_baseline": asdict(persist_flow_m),
            "dummy_median": asdict(dummy_flow_m),
            "preferred_model": preferred_flow,
        },
        "congestion": {
            "random_forest": asdict(rf_cls_m),
            "persistence_baseline": asdict(persist_cls_m),
            "dummy_most_frequent": asdict(dummy_cls_m),
            "preferred_model": preferred_cls,
        },
    }

    trained_at = datetime.now(UTC).isoformat()
    version = f"sim_eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    bundle = {
        "model_version": version,
        "trained_at_utc": trained_at,
        "feature_names": tuple(dataset.feature_names),
        "flow_pipeline": flow_pipe,
        "congestion_pipeline": cls_pipe,
        "preferred_flow_model": preferred_flow,
        "preferred_congestion_model": preferred_cls,
        "training_source_ids": dataset.source_ids,
        "training_roi_ids": dataset.roi_ids,
    }
    metadata = {"model_version": version, "trained_at_utc": trained_at}

    return (
        SplitEvaluationResult(
            name=name,
            status="TRAINED",
            reason="Chronological within-session evaluation completed.",
            valid_pairs=n_rows,
            train_rows=len(train_df),
            test_rows=len(test_df),
            train_class_counts=train_classes,
            test_class_counts=test_classes,
            single_class_train=single_class_train,
            single_class_test=single_class_test,
            preferred_flow_model=preferred_flow,
            preferred_congestion_model=preferred_cls,
            validation_metrics=val_metrics,
            test_metrics=test_metrics,
            confusion_matrix_labels=CONGESTION_LABELS,
            confusion_matrix_values=cm_vals,
            per_class_metrics=per_class,
        ),
        bundle,
        metadata,
    )


def validate_simulation_dataset(
    sim_repo: SimulationRepository,
    real_db_path: Path = config.DB_PATH,
    expected_window_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
) -> tuple[SimulationDatasetReport, PreparedTrafficDataset]:
    """Inspect hydra_simulation.db readiness without mutating real or simulation DBs."""
    dataset = build_supervised_dataset(
        repository=sim_repo,  # type: ignore[arg-type]
        expected_window_sec=expected_window_sec,
    )
    n_train, n_test = _compute_split_sizes(dataset.valid_pairs)
    status = "SUFFICIENT_DATA" if n_train > 0 and n_test > 0 else "INSUFFICIENT_DATA"

    df = dataset.supervised_df
    if df.empty:
        class_counts: dict[str, int] = {}
        missing_counts: dict[str, int] = {col: 0 for col in dataset.feature_names}
    else:
        class_counts = dict(Counter(df["target_next_congestion"].tolist()))
        missing_counts = {
            col: int(df[col].isna().sum()) for col in dataset.feature_names
        }

    per_scenario: list[ScenarioDatasetSummary] = []
    for sess in sim_repo.get_sessions():
        scoped = _FilteredSimulationView(sim_repo, {sess.session_id})
        sess_ds = build_supervised_dataset(
            repository=scoped,  # type: ignore[arg-type]
            expected_window_sec=expected_window_sec,
        )
        sess_train, sess_test = _compute_split_sizes(sess_ds.valid_pairs)
        sess_status = (
            "SUFFICIENT_DATA" if sess_train > 0 and sess_test > 0 else "INSUFFICIENT_DATA"
        )
        sess_classes = (
            dict(Counter(sess_ds.supervised_df["target_next_congestion"].tolist()))
            if not sess_ds.supervised_df.empty
            else {}
        )
        per_scenario.append(
            ScenarioDatasetSummary(
                session_id=sess.session_id,
                scenario_name=sess.scenario_name,
                observations=sess_ds.total_observations,
                valid_pairs=sess_ds.valid_pairs,
                gaps_detected=sess_ds.gaps_detected,
                target_class_counts=sess_classes,
                status=sess_status,
            )
        )

    real_exists = real_db_path.is_file()
    real_count = (
        TrafficRepository(db_path=real_db_path).count_observations()
        if real_exists
        else 0
    )

    report = SimulationDatasetReport(
        db_path=sim_repo.db_path,
        total_observations=dataset.total_observations,
        valid_pairs=dataset.valid_pairs,
        train_rows=n_train,
        test_rows=n_test,
        contiguous_segments=dataset.contiguous_segments,
        gaps_detected=dataset.gaps_detected,
        target_class_counts=class_counts,
        missing_values_by_feature=missing_counts,
        per_scenario=tuple(per_scenario),
        status=status,
        real_db_exists=real_exists,
        real_db_observations=real_count,
    )
    return report, dataset


def evaluate_simulation_prediction(
    sim_repo: SimulationRepository,
    real_db_path: Path = config.DB_PATH,
    expected_window_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
) -> SimulationEvaluationReport:
    """
    Evaluate Stage 1C prediction & SignalAdvisor on hydra_simulation.db.

    Evaluates:
    1. Global chronological split (`combined_training`)
    2. Within-session chronological 80/20 split (`within_session_chronological`)
    3. Per-scenario chronological evaluation (`per_scenario_evaluations`)
    4. Per-session outcomes (`per_scenario_training` keyed by scenario/session)

    Never writes to models/hydra_predictor.joblib or real hydra_traffic.db.
    """
    dataset_report, dataset = validate_simulation_dataset(
        sim_repo=sim_repo,
        real_db_path=real_db_path,
        expected_window_sec=expected_window_sec,
    )

    combined_outcome = train_and_evaluate(
        dataset=dataset,
        save_artifacts=False,
    )

    cm_values: list[list[int]] | None = None
    per_class: dict[str, Any] | None = None
    if (
        combined_outcome.status == "TRAINED"
        and combined_outcome.bundle is not None
    ):
        df = dataset.supervised_df
        test_df = df.iloc[combined_outcome.train_rows :].reset_index(drop=True)
        y_true = test_df["target_next_congestion"].to_numpy(dtype=str)
        if combined_outcome.preferred_congestion_model == "random_forest":
            cls_pipe = combined_outcome.bundle["congestion_pipeline"]
            y_pred = cls_pipe.predict(test_df[list(dataset.feature_names)])
        else:
            y_pred = test_df["congestion_level_current"].fillna("low").to_numpy(dtype=str)

        cm_values = confusion_matrix(
            y_true, y_pred, labels=list(CONGESTION_LABELS)
        ).tolist()
        per_class = classification_report(
            y_true,
            y_pred,
            labels=list(CONGESTION_LABELS),
            output_dict=True,
            zero_division=0,
        )

    # Within-session chronological 80/20 evaluation (prevents single-class tail collapse)
    if not dataset.supervised_df.empty:
        ws_train, ws_test = _within_session_chronological_split(
            dataset.supervised_df,
            dataset.session_ids,
        )
        within_session_eval, eval_bundle, eval_meta = _evaluate_train_test_split(
            name="within_session_chronological",
            dataset=dataset,
            train_df=ws_train,
            test_df=ws_test,
        )
    else:
        within_session_eval = SplitEvaluationResult(
            name="within_session_chronological",
            status="INSUFFICIENT_DATA",
            reason="No supervised rows available.",
            valid_pairs=0,
            train_rows=0,
            test_rows=0,
            train_class_counts={},
            test_class_counts={},
            single_class_train=True,
            single_class_test=True,
            preferred_flow_model="none",
            preferred_congestion_model="none",
            validation_metrics={},
            test_metrics={},
            confusion_matrix_labels=CONGESTION_LABELS,
            confusion_matrix_values=None,
            per_class_metrics=None,
        )
        eval_bundle, eval_meta = None, None

    # Per-scenario evaluation across all sessions sharing the same scenario_name
    sessions_by_scenario: dict[str, set[str]] = {}
    for sess_summary in dataset_report.per_scenario:
        sessions_by_scenario.setdefault(sess_summary.scenario_name, set()).add(
            sess_summary.session_id
        )

    per_scenario_evals: dict[str, SplitEvaluationResult] = {}
    per_scenario_training: dict[str, TrainingOutcome] = {}
    for scenario_name, sids in sessions_by_scenario.items():
        scoped = _FilteredSimulationView(sim_repo, sids)
        scen_ds = build_supervised_dataset(
            repository=scoped,  # type: ignore[arg-type]
            expected_window_sec=expected_window_sec,
        )
        per_scenario_training[scenario_name] = train_and_evaluate(
            dataset=scen_ds,
            save_artifacts=False,
        )
        if not scen_ds.supervised_df.empty:
            sc_train, sc_test = _within_session_chronological_split(
                scen_ds.supervised_df,
                scen_ds.session_ids,
            )
            sc_eval, _, _ = _evaluate_train_test_split(
                name=scenario_name,
                dataset=scen_ds,
                train_df=sc_train,
                test_df=sc_test,
            )
            per_scenario_evals[scenario_name] = sc_eval
        else:
            per_scenario_evals[scenario_name], _, _ = _evaluate_train_test_split(
                name=scenario_name,
                dataset=scen_ds,
                train_df=scen_ds.supervised_df,
                test_df=scen_ds.supervised_df,
            )

    # Advisory examples using temporary in-memory/tempdir bundle (never touches models/)
    advisor = SignalAdvisor()
    advisory_examples: list[tuple[str, TrafficPrediction, SignalRecommendation]] = []
    active_bundle = eval_bundle or combined_outcome.bundle
    active_meta = eval_meta or combined_outcome.metadata

    if active_bundle is not None and active_meta is not None and not dataset.supervised_df.empty:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_art = Path(tmp_dir) / "sim_eval_only.joblib"
            tmp_meta = Path(tmp_dir) / "sim_eval_only.json"
            save_bundle_atomically(
                bundle=active_bundle,
                metadata=active_meta,
                artifact_path=tmp_art,
                metadata_path=tmp_meta,
            )
            predictor = TrafficPredictor(artifact_path=tmp_art)
            for scenario_name, sids in sessions_by_scenario.items():
                scen_rows = dataset.supervised_df[
                    dataset.supervised_df["session_id"].isin(sids)
                ]
                if scen_rows.empty:
                    continue
                sample_row = scen_rows.iloc[[-1]]
                pred = predictor.predict_from_features(sample_row)
                advisory_examples.append((scenario_name, pred, advisor.recommend(pred)))

    insufficient_pred = TrafficPredictor(
        artifact_path=Path("__nonexistent_sim_artifact__.joblib")
    ).predict_from_features(
        dataset.latest_features_df
        if dataset.latest_features_df is not None
        else dataset.supervised_df.iloc[0:0]
    )
    advisory_examples.append(
        ("insufficient_data_fallback", insufficient_pred, advisor.recommend(insufficient_pred))
    )

    return SimulationEvaluationReport(
        dataset_report=dataset_report,
        combined_training=combined_outcome,
        confusion_matrix_labels=CONGESTION_LABELS,
        confusion_matrix_values=cm_values,
        per_class_metrics=per_class,
        per_scenario_training=per_scenario_training,
        advisory_examples=tuple(advisory_examples),
        within_session_chronological=within_session_eval,
        per_scenario_evaluations=per_scenario_evals,
    )
