"""Tests for Stage 1C dataset building, chronological training, uncertainty, and retraining."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.ingestion import SOURCE_TYPE_RECORDED_DATASET, SOURCE_TYPE_WEBCAM_LIVE
from src.prediction import (
    PeriodicRetrainer,
    PreparedTrafficDataset,
    TrafficPredictor,
    build_supervised_dataset,
    select_preferred_congestion_model,
    select_preferred_flow_model,
    train_and_evaluate,
    train_from_repository,
)
from src.storage import TrafficObservation, TrafficRepository


def _populate_session(
    repo: TrafficRepository,
    source_id: str,
    video_id: str,
    timestamps: list[float],
    flows: list[float],
    congestions: list[str],
    is_live: bool = False,
    roi_id: str = "road_main",
) -> str:
    sess = repo.start_session(
        source_id=source_id,
        source_type=SOURCE_TYPE_WEBCAM_LIVE if is_live else SOURCE_TYPE_RECORDED_DATASET,
        is_live=is_live,
        video_id=None if is_live else video_id,
        source_uri="webcam:0" if is_live else f"data/raw/{video_id}.mp4",
    )
    base_time = datetime(2026, 12, 17, 9, 0, 0, tzinfo=UTC)
    rows = []
    for idx, (ts, flow, cong) in enumerate(zip(timestamps, flows, congestions, strict=True)):
        density = 4.0 if cong == "low" else (11.0 if cong == "medium" else 22.0)
        rows.append(
            TrafficObservation(
                source_id=source_id,
                source_type=sess.source_type,
                video_id=sess.video_id,
                session_id=sess.session_id,
                is_live=is_live,
                video_timestamp_sec=ts,
                processing_timestamp=(base_time + timedelta(seconds=10 * idx)).isoformat(),
                total_vehicles=max(0, round(flow / 6.0)),
                car_count=max(0, round(flow / 12.0)),
                two_wheeler_count=max(0, round(flow / 12.0)),
                pcu_load=density * 1.1,
                flow_rate_per_min=flow,
                density_score=density,
                queue_estimate=density / 4.0,
                congestion_level=cong,
                roi_id=roi_id,
            )
        )
    repo.insert_observations(rows)
    repo.end_session(sess.session_id, status="completed")
    return sess.session_id


def test_dataset_enforces_session_boundaries_and_detects_gaps(
    temp_repo: TrafficRepository,
) -> None:
    # Session 1: 0s, 10s, 20s -> GAP -> 60s, 70s (3 valid pairs: 0->10, 10->20, 60->70)
    s1 = _populate_session(
        temp_repo,
        source_id="dataset:cam1",
        video_id="vid_1",
        timestamps=[0.0, 10.0, 20.0, 60.0, 70.0],
        flows=[10.0, 20.0, 30.0, 40.0, 50.0],
        congestions=["low", "low", "medium", "medium", "high"],
    )
    # Session 2: 0s, 10s (1 valid pair: 0->10)
    s2 = _populate_session(
        temp_repo,
        source_id="dataset:cam2",
        video_id="vid_2",
        timestamps=[0.0, 10.0],
        flows=[12.0, 18.0],
        congestions=["low", "low"],
    )

    dataset = build_supervised_dataset(temp_repo, expected_window_sec=10.0, max_gap_multiplier=1.5)
    df = dataset.supervised_df

    assert dataset.gaps_detected == 1
    assert dataset.contiguous_segments == 3
    assert dataset.valid_pairs == 4

    # Ensure lag1 at post-gap 60.0s in s1 and at 0.0s in s2 are NaN (no cross-gap/cross-session leakage)
    post_gap_row = df[(df["session_id"] == s1) & (df["video_timestamp_sec"] == 60.0)].iloc[0]
    s2_first_row = df[(df["session_id"] == s2) & (df["video_timestamp_sec"] == 0.0)].iloc[0]
    assert np.isnan(post_gap_row["lag1_flow_rate"])
    assert np.isnan(s2_first_row["lag1_flow_rate"])
    assert post_gap_row["target_next_flow_rate"] == pytest.approx(50.0)
    assert s2_first_row["target_next_flow_rate"] == pytest.approx(18.0)


def test_recorded_dataset_omits_calendar_time_while_live_captures_include_it(
    temp_repo: TrafficRepository,
) -> None:
    _populate_session(
        temp_repo,
        source_id="dataset:rec",
        video_id="vid_rec",
        timestamps=[0.0, 10.0],
        flows=[10.0, 12.0],
        congestions=["low", "low"],
        is_live=False,
    )
    ds_rec = build_supervised_dataset(temp_repo, expected_window_sec=10.0)
    row_rec = ds_rec.supervised_df.iloc[0]
    assert row_rec["has_genuine_capture_time"] == 0.0
    assert np.isnan(row_rec["hour_of_day"])
    assert np.isnan(row_rec["day_of_week"])
    assert np.isnan(row_rec["is_weekend"])

    _populate_session(
        temp_repo,
        source_id="webcam:0",
        video_id="unused",
        timestamps=[0.0, 10.0],
        flows=[14.0, 16.0],
        congestions=["low", "medium"],
        is_live=True,
    )
    ds_both = build_supervised_dataset(temp_repo, expected_window_sec=10.0)
    row_live = ds_both.supervised_df.iloc[-1]
    assert row_live["has_genuine_capture_time"] == 1.0
    assert row_live["hour_of_day"] == pytest.approx(9.0)
    assert not np.isnan(row_live["day_of_week"])


def test_insufficient_data_returns_status_and_writes_no_fake_model(
    temp_repo: TrafficRepository,
    tmp_path: Path,
) -> None:
    # 35 observations -> 34 pairs (< 50 required for 80/20 split with >= 10 test rows)
    timestamps = [10.0 * i for i in range(35)]
    flows = [10.0 + (i % 5) * 3.0 for i in range(35)]
    congs = ["low" if i % 2 == 0 else "medium" for i in range(35)]
    _populate_session(temp_repo, "dataset:short", "vid_short", timestamps, flows, congs)

    artifact = tmp_path / "hydra_predictor.joblib"
    metadata = tmp_path / "predictor_metadata.json"

    outcome = train_from_repository(
        temp_repo,
        expected_window_sec=10.0,
        artifact_path=artifact,
        metadata_path=metadata,
    )
    assert outcome.status == "INSUFFICIENT_DATA"
    assert outcome.valid_pairs == 34
    assert not artifact.exists()
    assert not metadata.exists()

    predictor = TrafficPredictor(artifact_path=artifact)
    prediction = predictor.predict_latest(temp_repo, expected_window_sec=10.0)
    assert prediction.status == "INSUFFICIENT_DATA"
    assert prediction.predicted_next_flow_rate is None


def test_chronological_training_metadata_uncertainty_and_domain_shift(
    temp_repo: TrafficRepository,
    tmp_path: Path,
) -> None:
    # 60 consecutive windows -> 59 valid pairs (47 train, 12 test)
    timestamps = [10.0 * i for i in range(60)]
    flows = [12.0 + 10.0 * np.sin(i / 3.0) + (i % 4) for i in range(60)]
    congs = ["low" if f < 11.0 else ("medium" if f < 19.0 else "high") for f in flows]
    sess_id = _populate_session(temp_repo, "dataset:junction_a", "vid_60", timestamps, flows, congs)

    artifact = tmp_path / "hydra_predictor.joblib"
    metadata_path = tmp_path / "predictor_metadata.json"

    outcome = train_from_repository(
        temp_repo,
        expected_window_sec=10.0,
        artifact_path=artifact,
        metadata_path=metadata_path,
    )

    assert outcome.status == "TRAINED"
    assert outcome.valid_pairs == 59
    assert outcome.train_rows == 47
    assert outcome.test_rows == 12
    assert artifact.is_file()
    assert metadata_path.is_file()

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["session_ids"] == [sess_id]
    assert "random_forest" in meta["test_metrics"]["flow"]
    assert "persistence_baseline" in meta["test_metrics"]["flow"]
    assert "dummy_median" in meta["test_metrics"]["flow"]

    predictor = TrafficPredictor(artifact_path=artifact)
    pred = predictor.predict_latest(temp_repo, expected_window_sec=10.0)
    assert pred.status == "OK"
    assert pred.predicted_next_flow_rate is not None
    assert pred.predicted_next_congestion in {"low", "medium", "high"}
    assert pred.domain_shift_warning is False
    if pred.flow_model_used == "random_forest":
        assert "heuristic" in pred.flow_uncertainty_kind
        assert pred.flow_heuristic_range is not None
    if pred.congestion_model_used == "random_forest":
        assert pred.congestion_probability_kind == "uncalibrated_rf_probability_estimate"

    # Predict on an unseen source_id to verify domain shift flag
    latest_df = build_supervised_dataset(temp_repo, expected_window_sec=10.0).latest_features_df
    assert latest_df is not None
    unseen_df = latest_df.copy()
    unseen_df["source_id"] = "dataset:unseen_city_cam"
    unseen_pred = predictor.predict_from_features(unseen_df)
    assert unseen_pred.domain_shift_warning is True
    assert unseen_pred.high_uncertainty is True


def test_persistence_baseline_retained_when_random_forest_does_not_beat_it(
    temp_repo: TrafficRepository,
) -> None:
    # Step-wise flat plateaus where persistence has near-zero MAE on almost every step
    timestamps = [10.0 * i for i in range(60)]
    flows = [10.0 if i < 30 else 30.0 for i in range(60)]
    congs = ["low" if i < 30 else "high" for i in range(60)]
    _populate_session(temp_repo, "dataset:plateau", "vid_plateau", timestamps, flows, congs)

    dataset = build_supervised_dataset(temp_repo, expected_window_sec=10.0)
    outcome = train_and_evaluate(dataset, save_artifacts=False)

    assert outcome.status == "TRAINED"
    assert outcome.preferred_flow_model == "persistence_baseline"
    assert outcome.preferred_congestion_model == "persistence_baseline"


def test_retrainer_guards_cooldown_min_new_pairs_and_preserves_incumbent(
    temp_repo: TrafficRepository,
    tmp_path: Path,
) -> None:
    timestamps = [10.0 * i for i in range(56)]
    flows = [15.0 + (i % 7) * 2.5 for i in range(56)]
    congs = ["low" if f < 20.0 else "medium" for f in flows]
    _populate_session(temp_repo, "dataset:retrain_cam", "vid_base", timestamps, flows, congs)

    artifact = tmp_path / "hydra_predictor.joblib"
    metadata_path = tmp_path / "predictor_metadata.json"
    retrainer = PeriodicRetrainer(
        min_valid_pairs=50,
        min_new_pairs=20,
        cooldown_sec=300.0,
        artifact_path=artifact,
        metadata_path=metadata_path,
    )

    first = retrainer.maybe_retrain(temp_repo, expected_window_sec=10.0)
    assert first.status == "PROMOTED"
    assert first.promoted is True
    incumbent_bytes = artifact.read_bytes()

    # Cooldown active -> skipped, incumbent preserved
    too_soon = retrainer.maybe_retrain(
        temp_repo,
        expected_window_sec=10.0,
        now_utc=datetime.now(UTC) + timedelta(seconds=30),
    )
    assert too_soon.status == "SKIPPED"
    assert too_soon.promoted is False
    assert artifact.read_bytes() == incumbent_bytes

    # Cooldown passed, but < 20 new valid pairs -> skipped, incumbent preserved
    _populate_session(
        temp_repo,
        "dataset:retrain_cam",
        "vid_small_extra",
        [10.0 * i for i in range(6)],
        [14.0 + i for i in range(6)],
        ["low"] * 6,
    )
    too_few = retrainer.maybe_retrain(
        temp_repo,
        expected_window_sec=10.0,
        now_utc=datetime.now(UTC) + timedelta(minutes=15),
    )
    assert too_few.status == "SKIPPED"
    assert too_few.new_valid_pairs == 5
    assert artifact.read_bytes() == incumbent_bytes

    # Cooldown passed and >= 20 consistent new pairs -> promoted atomically
    _populate_session(
        temp_repo,
        "dataset:retrain_cam",
        "vid_consistent_extra",
        [10.0 * i for i in range(25)],
        [15.0 + (i % 7) * 2.5 for i in range(25)],
        ["low" if (15.0 + (i % 7) * 2.5) < 20.0 else "medium" for i in range(25)],
    )
    promoted = retrainer.maybe_retrain(
        temp_repo,
        expected_window_sec=10.0,
        now_utc=datetime.now(UTC) + timedelta(minutes=25),
    )
    assert promoted.status == "PROMOTED"
    assert promoted.promoted is True
    assert promoted.new_valid_pairs == 29
    assert artifact.read_bytes() != incumbent_bytes


def test_retrainer_rejects_degraded_model_and_preserves_incumbent(
    temp_repo: TrafficRepository,
    tmp_path: Path,
) -> None:
    timestamps = [10.0 * i for i in range(56)]
    flows = [15.0 + (i % 7) * 2.5 for i in range(56)]
    congs = ["low" if f < 20.0 else "medium" for f in flows]
    _populate_session(temp_repo, "dataset:retrain_cam", "vid_base", timestamps, flows, congs)

    artifact = tmp_path / "hydra_predictor.joblib"
    metadata_path = tmp_path / "predictor_metadata.json"
    retrainer = PeriodicRetrainer(
        min_valid_pairs=50,
        min_new_pairs=20,
        cooldown_sec=0.0,
        max_mae_degradation_ratio=0.05,
        artifact_path=artifact,
        metadata_path=metadata_path,
    )

    first = retrainer.maybe_retrain(temp_repo, expected_window_sec=10.0)
    assert first.status == "PROMOTED"
    incumbent_bytes = artifact.read_bytes()

    # Add >= 20 noisy/erratic pairs -> candidate MAE worsens, incumbent preserved
    _populate_session(
        temp_repo,
        "dataset:retrain_cam",
        "vid_noisy_extra",
        [10.0 * i for i in range(25)],
        [5.0 if i % 2 == 0 else 45.0 for i in range(25)],
        ["low" if i % 2 == 0 else "high" for i in range(25)],
    )
    rejected = retrainer.maybe_retrain(temp_repo, expected_window_sec=10.0)
    assert rejected.status == "REJECTED_PROMOTION"
    assert rejected.promoted is False
    assert artifact.read_bytes() == incumbent_bytes


def test_model_selection_uses_cv_only_and_ignores_held_out_test_outcomes(
    temp_repo: TrafficRepository,
) -> None:
    assert select_preferred_flow_model({"random_forest_cv_mae": 5.0, "persistence_cv_mae": 8.0}) == "random_forest"
    assert select_preferred_flow_model({"random_forest_cv_mae": 8.0, "persistence_cv_mae": 8.0}) == "persistence_baseline"
    assert select_preferred_flow_model({}) == "persistence_baseline"

    assert select_preferred_congestion_model(
        {"random_forest_cv_macro_f1": 0.80, "persistence_cv_macro_f1": 0.65}
    ) == "random_forest"
    assert select_preferred_congestion_model(
        {"random_forest_cv_macro_f1": 0.65, "persistence_cv_macro_f1": 0.65}
    ) == "persistence_baseline"
    assert select_preferred_congestion_model({}) == "persistence_baseline"

    timestamps = [10.0 * i for i in range(60)]
    flows = [12.0 + 10.0 * np.sin(i / 2.5) + (i % 4) for i in range(60)]
    congs = ["low" if f < 11.0 else ("medium" if f < 19.0 else "high") for f in flows]
    _populate_session(temp_repo, "dataset:cv_only", "vid_cv_only", timestamps, flows, congs)

    dataset = build_supervised_dataset(temp_repo, expected_window_sec=10.0)
    base = train_and_evaluate(dataset, save_artifacts=False)
    assert base.status == "TRAINED"

    # Alter ONLY the held-out test slice (last 12 rows) so Persistence looks perfect on test
    perfect_persist_df = dataset.supervised_df.copy()
    test_idx = perfect_persist_df.index[base.train_rows :]
    perfect_persist_df.loc[test_idx, "target_next_flow_rate"] = perfect_persist_df.loc[
        test_idx, "flow_rate_per_min"
    ]
    perfect_persist_df.loc[test_idx, "target_next_congestion"] = perfect_persist_df.loc[
        test_idx, "congestion_level_current"
    ]
    dataset_persist_test = PreparedTrafficDataset(
        supervised_df=perfect_persist_df,
        feature_names=dataset.feature_names,
        latest_features_df=dataset.latest_features_df,
        total_observations=dataset.total_observations,
        sessions_seen=dataset.sessions_seen,
        session_ids=dataset.session_ids,
        source_ids=dataset.source_ids,
        roi_ids=dataset.roi_ids,
        contiguous_segments=dataset.contiguous_segments,
        gaps_detected=dataset.gaps_detected,
        valid_pairs=dataset.valid_pairs,
    )
    altered = train_and_evaluate(dataset_persist_test, save_artifacts=False)

    assert altered.validation_metrics == base.validation_metrics
    assert altered.preferred_flow_model == base.preferred_flow_model
    assert altered.preferred_congestion_model == base.preferred_congestion_model
    assert altered.test_metrics["flow"]["persistence_baseline"]["mae"] == 0.0
    assert altered.test_metrics != base.test_metrics
