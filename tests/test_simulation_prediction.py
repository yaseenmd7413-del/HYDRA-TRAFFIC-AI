"""Tests for Milestone 3 simulation-based prediction and SignalAdvisor validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import config
from src.prediction import build_supervised_dataset
from src.simulation import (
    SUMO_SOURCE_TYPE,
    SimulatedTrafficObservation,
    SimulationRepository,
    evaluate_simulation_prediction,
    validate_simulation_dataset,
)
from src.storage import TrafficRepository


def _seed_simulation_sessions(
    sim_repo: SimulationRepository,
    sessions_spec: list[tuple[str, int, float]],
) -> list[str]:
    """Populate isolated synthetic simulation observations in temp sim_repo for testing."""
    session_ids: list[str] = []
    for scenario_name, n_windows, base_flow in sessions_spec:
        sess = sim_repo.start_session(
            source_id=f"sumo:test:{scenario_name}",
            scenario_name=scenario_name,
        )
        session_ids.append(sess.session_id)
        rows = []
        for idx in range(n_windows):
            flow = base_flow + (idx % 5) * 4.0
            cong = "low" if flow < 22.0 else ("medium" if flow < 42.0 else "high")
            density = 5.0 if cong == "low" else (12.0 if cong == "medium" else 24.0)
            rows.append(
                SimulatedTrafficObservation(
                    source_id=sess.source_id,
                    source_type=SUMO_SOURCE_TYPE,
                    video_id=f"sumo:{scenario_name}",
                    session_id=sess.session_id,
                    is_live=False,
                    is_simulated=True,
                    video_timestamp_sec=float(idx * 10.0),
                    total_vehicles=max(1, round(flow / 6.0)),
                    car_count=2,
                    two_wheeler_count=2,
                    auto_rickshaw_count=1,
                    bus_count=0,
                    truck_count=0,
                    mean_active_vehicles=density,
                    mean_speed_mps=6.5,
                    halting_vehicles=max(0.0, density / 3.0),
                    pcu_load=density * 1.1,
                    flow_rate_per_min=flow,
                    density_score=density,
                    queue_estimate=max(0.0, density / 3.0),
                    congestion_level=cong,
                    roi_id="north_in,south_in,east_in,west_in",
                )
            )
        sim_repo.insert_observations(rows)
        sim_repo.end_session(sess.session_id, status="completed")
    return session_ids


def test_simulation_dataset_enforces_session_isolation_and_provenance(tmp_path: Path) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    sim_db = tmp_path / "hydra_simulation.db"
    real_repo = TrafficRepository(db_path=real_db)
    sim_repo = SimulationRepository(db_path=sim_db, real_db_path=real_db)

    sids = _seed_simulation_sessions(
        sim_repo,
        [("normal_hour", 18, 12.0), ("peak_hour", 18, 30.0), ("heavy_congestion", 18, 52.0)],
    )

    report, dataset = validate_simulation_dataset(sim_repo, real_db_path=real_db)

    assert report.db_path == sim_db
    assert report.total_observations == 54
    assert report.valid_pairs == 51  # 3 * (18 - 1): no cross-session targets
    assert report.train_rows == 41
    assert report.test_rows == 10
    assert report.contiguous_segments == 3
    assert report.gaps_detected == 0
    assert report.status == "SUFFICIENT_DATA"
    assert report.real_db_observations == 0
    assert real_repo.count_observations() == 0

    df = dataset.supervised_df
    assert np.all(df["is_live"] == 0.0)
    assert np.all(df["has_genuine_capture_time"] == 0.0)
    assert int(df["lag1_flow_rate"].isna().sum()) == 3
    assert int(df["lag2_flow_rate"].isna().sum()) == 6
    assert int(df["hour_of_day"].isna().sum()) == 51

    # Verify first row of second session never receives lag from first session
    s2_first = df[df["session_id"] == sids[1]].iloc[0]
    assert np.isnan(s2_first["lag1_flow_rate"])


def test_simulation_evaluation_does_not_overwrite_real_artifacts_and_checks_advisory(
    tmp_path: Path,
) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    sim_db = tmp_path / "hydra_simulation.db"
    sim_repo = SimulationRepository(db_path=sim_db, real_db_path=real_db)

    _seed_simulation_sessions(
        sim_repo,
        [("normal_hour", 18, 12.0), ("peak_hour", 18, 30.0), ("heavy_congestion", 18, 52.0)],
    )

    eval_report = evaluate_simulation_prediction(sim_repo, real_db_path=real_db)

    assert eval_report.combined_training.status == "TRAINED"
    assert eval_report.confusion_matrix_values is not None
    assert eval_report.per_class_metrics is not None

    # Each individual 18-row scenario has 17 pairs (< 50) -> INSUFFICIENT_DATA
    assert len(eval_report.per_scenario_training) == 3
    for outcome in eval_report.per_scenario_training.values():
        assert outcome.status == "INSUFFICIENT_DATA"

    # Real model artifacts directory must NOT receive simulation models
    assert not config.MODEL_ARTIFACT_PATH.exists()
    assert not config.MODEL_METADATA_PATH.exists()

    # Verify all SignalAdvisor examples obey safety limits & disclaimers
    assert len(eval_report.advisory_examples) >= 2
    for label, _pred, rec in eval_report.advisory_examples:
        assert rec.advisory_only is True
        assert rec.min_green_seconds <= rec.recommended_green_seconds <= rec.max_green_seconds
        assert "pedestrian" in rec.safety_disclaimer.lower()
        assert "yellow" in rec.safety_disclaimer.lower()
        if label == "insufficient_data_fallback":
            assert rec.fallback_used is True
            assert rec.recommended_green_seconds == config.DEFAULT_BASE_GREEN_SECONDS


def test_simulation_insufficient_data_behavior_blocks_forced_training(tmp_path: Path) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    sim_db = tmp_path / "hydra_simulation.db"
    sim_repo = SimulationRepository(db_path=sim_db, real_db_path=real_db)

    _seed_simulation_sessions(sim_repo, [("normal_hour", 18, 12.0)])
    eval_report = evaluate_simulation_prediction(sim_repo, real_db_path=real_db)

    assert eval_report.dataset_report.status == "INSUFFICIENT_DATA"
    assert eval_report.dataset_report.valid_pairs == 17
    assert eval_report.combined_training.status == "INSUFFICIENT_DATA"
    assert eval_report.confusion_matrix_values is None
    assert eval_report.advisory_examples[-1][2].fallback_used is True
    assert eval_report.advisory_examples[-1][2].recommended_green_seconds == pytest.approx(
        config.DEFAULT_BASE_GREEN_SECONDS
    )


def test_build_supervised_dataset_directly_with_simulation_repo(tmp_path: Path) -> None:
    sim_db = tmp_path / "hydra_simulation.db"
    sim_repo = SimulationRepository(db_path=sim_db, real_db_path=tmp_path / "hydra_traffic.db")
    _seed_simulation_sessions(sim_repo, [("peak_hour", 12, 28.0)])

    ds = build_supervised_dataset(sim_repo, expected_window_sec=10.0)  # type: ignore[arg-type]
    assert ds.total_observations == 12
    assert ds.valid_pairs == 11


def test_within_session_chronological_and_per_scenario_evaluations(tmp_path: Path) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    sim_db = tmp_path / "hydra_simulation.db"
    sim_repo = SimulationRepository(db_path=sim_db, real_db_path=real_db)

    # Seed 60 windows per scenario (59 valid pairs each -> >= 50 per scenario)
    _seed_simulation_sessions(
        sim_repo,
        [("normal_hour", 60, 14.0), ("peak_hour", 60, 32.0)],
    )
    eval_report = evaluate_simulation_prediction(sim_repo, real_db_path=real_db)

    ws = eval_report.within_session_chronological
    assert ws is not None
    assert ws.status == "TRAINED"
    assert ws.valid_pairs == 118
    assert ws.train_rows + ws.test_rows == 118
    assert ws.single_class_test is False
    assert ws.confusion_matrix_values is not None

    assert eval_report.per_scenario_evaluations is not None
    assert eval_report.per_scenario_evaluations["normal_hour"].status == "TRAINED"
    assert eval_report.per_scenario_evaluations["peak_hour"].status == "TRAINED"


def test_simulation_evaluation_selection_ignores_held_out_test_outcomes(tmp_path: Path) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    sim_db_a = tmp_path / "sim_a.db"
    sim_db_b = tmp_path / "sim_b.db"
    repo_a = SimulationRepository(db_path=sim_db_a, real_db_path=real_db)
    repo_b = SimulationRepository(db_path=sim_db_b, real_db_path=real_db)

    def _fill_repo(repo: SimulationRepository, tail_constant: bool) -> None:
        for scenario_name, base_flow in [("normal_hour", 14.0), ("peak_hour", 32.0)]:
            sess = repo.start_session(
                source_id=f"sumo:test:{scenario_name}",
                scenario_name=scenario_name,
            )
            rows = []
            for idx in range(60):
                if idx < 48 or not tail_constant:
                    flow = base_flow + (idx % 5) * 4.0
                else:
                    # Identical training slice (< 48), altered test tail (>= 48)
                    flow = 10.0 if scenario_name == "normal_hour" else 50.0
                cong = "low" if flow < 22.0 else ("medium" if flow < 42.0 else "high")
                density = 5.0 if cong == "low" else (12.0 if cong == "medium" else 24.0)
                rows.append(
                    SimulatedTrafficObservation(
                        source_id=sess.source_id,
                        source_type=SUMO_SOURCE_TYPE,
                        video_id=f"sumo:{scenario_name}",
                        session_id=sess.session_id,
                        is_live=False,
                        is_simulated=True,
                        video_timestamp_sec=float(idx * 10.0),
                        total_vehicles=max(1, round(flow / 6.0)),
                        car_count=2,
                        two_wheeler_count=2,
                        auto_rickshaw_count=1,
                        mean_active_vehicles=density,
                        mean_speed_mps=6.5,
                        halting_vehicles=max(0.0, density / 3.0),
                        pcu_load=density * 1.1,
                        flow_rate_per_min=flow,
                        density_score=density,
                        queue_estimate=max(0.0, density / 3.0),
                        congestion_level=cong,
                        roi_id="north_in,south_in,east_in,west_in",
                    )
                )
            repo.insert_observations(rows)
            repo.end_session(sess.session_id, status="completed")

    _fill_repo(repo_a, tail_constant=False)
    _fill_repo(repo_b, tail_constant=True)

    rep_a = evaluate_simulation_prediction(repo_a, real_db_path=real_db)
    rep_b = evaluate_simulation_prediction(repo_b, real_db_path=real_db)

    ws_a = rep_a.within_session_chronological
    ws_b = rep_b.within_session_chronological
    assert ws_a is not None and ws_b is not None
    assert ws_a.validation_metrics == ws_b.validation_metrics
    assert ws_a.preferred_flow_model == ws_b.preferred_flow_model
    assert ws_a.preferred_congestion_model == ws_b.preferred_congestion_model
    assert ws_a.test_metrics != ws_b.test_metrics
