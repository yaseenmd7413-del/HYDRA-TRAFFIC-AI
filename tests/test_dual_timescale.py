"""Unit tests for Milestone 4.4 dual-timescale traffic prediction experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import config
from src.prediction import TrafficPrediction
from src.signal import SignalAdvisor
from src.simulation import (
    FEATURE_SET_BASELINE_10S,
    FEATURE_SET_DUAL_30S,
    FEATURE_SET_DUAL_30S_60S,
    SUMO_SOURCE_TYPE,
    DualTimescaleRepository,
    ExperimentObservation,
    SimulationProvenanceError,
    build_dual_timescale_dataset,
    evaluate_dual_timescale_experiment,
)


def _seed_dual_session(
    repo: DualTimescaleRepository,
    *,
    scenario_name: str,
    seed: int,
    timestamps_sec: list[float],
    flows: list[float],
    speeds: list[float] | None = None,
    haltings: list[float] | None = None,
) -> str:
    sess = repo.start_session(
        source_id=f"sumo:{scenario_name}",
        scenario_name=scenario_name,
        seed=seed,
        window_size_seconds=10.0,
        duration_sec=float(len(timestamps_sec) * 10.0),
        sumocfg_path="dummy.sumocfg",
    )
    rows: list[ExperimentObservation] = []
    for idx, (ts, flow) in enumerate(zip(timestamps_sec, flows, strict=True)):
        cong = "low" if flow < 24.0 else ("medium" if flow < 42.0 else "high")
        density = 4.0 if cong == "low" else (12.0 if cong == "medium" else 24.0)
        spd = speeds[idx] if speeds is not None else max(1.0, 12.0 - density / 3.0)
        hlt = haltings[idx] if haltings is not None else density / 3.0
        rows.append(
            ExperimentObservation(
                source_id=sess.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id=f"sumo:{scenario_name}:seed{seed}:w10s",
                session_id=sess.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=float(ts),
                total_vehicles=max(1, round(flow / 6.0)),
                car_count=2,
                two_wheeler_count=2,
                auto_rickshaw_count=1,
                mean_active_vehicles=density,
                mean_speed_mps=float(spd),
                halting_vehicles=float(hlt),
                pcu_load=density * 1.1,
                flow_rate_per_min=float(flow),
                density_score=density,
                queue_estimate=float(hlt),
                congestion_level=cong,
                roi_id="north_in,south_in,east_in,west_in",
                window_size_seconds=10.0,
                scenario_name=scenario_name,
                seed=seed,
                window_start_sec=float(ts - 10.0),
                window_end_sec=float(ts),
            )
        )
    repo.insert_observations(rows)
    repo.end_session(sess.session_id)
    return sess.session_id


def _isolated_test_repo(tmp_path: Path, name: str = "hydra_dual_timescale.db") -> DualTimescaleRepository:
    return DualTimescaleRepository(
        db_path=tmp_path / name,
        blocked_db_paths=(
            tmp_path / "hydra_traffic.db",
            tmp_path / "hydra_simulation.db",
            tmp_path / "hydra_sim_window_exp.db",
        ),
    )


def test_rolling_features_strictly_causal_and_no_target_leakage(tmp_path: Path) -> None:
    repo_a = _isolated_test_repo(tmp_path, "exp_a.db")
    repo_b = _isolated_test_repo(tmp_path, "exp_b.db")

    timestamps = [10.0 * (i + 1) for i in range(10)]
    flows_a = [12.0, 18.0, 24.0, 30.0, 36.0, 48.0, 15.0, 60.0, 20.0, 25.0]
    flows_b = [12.0, 18.0, 24.0, 30.0, 36.0, 48.0, 999.0, 888.0, 777.0, 666.0]

    _seed_dual_session(repo_a, scenario_name="normal_hour", seed=42, timestamps_sec=timestamps, flows=flows_a)
    _seed_dual_session(repo_b, scenario_name="normal_hour", seed=42, timestamps_sec=timestamps, flows=flows_b)

    ds_a = build_dual_timescale_dataset(repo_a, feature_config=FEATURE_SET_DUAL_30S_60S)
    ds_b = build_dual_timescale_dataset(repo_b, feature_config=FEATURE_SET_DUAL_30S_60S)

    df_a = ds_a.supervised_df
    df_b = ds_b.supervised_df

    # Row idx=5 (timestamp 60s) must use ONLY rows 0..5, never target idx=6 (timestamp 70s)
    row_5_a = df_a.iloc[5]
    row_5_b = df_b.iloc[5]

    expected_30s_mean = np.mean([30.0, 36.0, 48.0])
    expected_30s_max = 48.0
    expected_60s_mean = np.mean([12.0, 18.0, 24.0, 30.0, 36.0, 48.0])

    assert row_5_a["ctx30_mean_flow_rate"] == pytest.approx(expected_30s_mean)
    assert row_5_a["ctx30_max_flow_rate"] == pytest.approx(expected_30s_max)
    assert row_5_a["ctx60_mean_flow_rate"] == pytest.approx(expected_60s_mean)
    assert row_5_a["trend_flow_30s_vs_60s"] == pytest.approx(expected_30s_mean - expected_60s_mean)

    for col in ds_a.feature_names:
        if np.isnan(float(row_5_a[col])):
            assert np.isnan(float(row_5_b[col]))
        else:
            assert float(row_5_a[col]) == pytest.approx(float(row_5_b[col]))
    assert row_5_a["target_next_flow_rate"] == pytest.approx(15.0)
    assert row_5_b["target_next_flow_rate"] == pytest.approx(999.0)


def test_session_and_gap_boundaries_reset_rolling_features(tmp_path: Path) -> None:
    repo = _isolated_test_repo(tmp_path)

    # Session 1 has a 40s gap after t=70s (jumps directly to t=110s)
    ts_s1 = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0]
    flows_s1 = [20.0] * len(ts_s1)
    s1 = _seed_dual_session(repo, scenario_name="normal_hour", seed=42, timestamps_sec=ts_s1, flows=flows_s1)

    ts_s2 = [10.0 * (i + 1) for i in range(8)]
    flows_s2 = [45.0] * len(ts_s2)
    s2 = _seed_dual_session(repo, scenario_name="peak_hour", seed=42, timestamps_sec=ts_s2, flows=flows_s2)

    ds = build_dual_timescale_dataset(repo, feature_config=FEATURE_SET_DUAL_30S_60S)
    assert ds.gaps_detected == 1
    assert ds.contiguous_segments == 3
    # 7 pre-gap (6 pairs) + 7 post-gap (6 pairs) + 8 session2 (7 pairs) = 19 pairs (no gap/session crossing)
    assert ds.valid_pairs == 19

    df = ds.supervised_df
    s1_df = df[df["session_id"] == s1].reset_index(drop=True)
    # Index 0..1 of session 1 lack 30s history; index 0..4 lack 60s history
    assert np.isnan(s1_df.loc[0, "ctx30_mean_flow_rate"])
    assert np.isnan(s1_df.loc[1, "ctx30_mean_flow_rate"])
    assert np.isfinite(s1_df.loc[2, "ctx30_mean_flow_rate"])
    assert np.isnan(s1_df.loc[4, "ctx60_mean_flow_rate"])
    assert np.isfinite(s1_df.loc[5, "ctx60_mean_flow_rate"])

    # Post-gap segment starts at row 6 (t=110s): must reset both 30s and 60s context!
    assert s1_df.loc[5, "video_timestamp_sec"] == pytest.approx(60.0)
    assert s1_df.loc[6, "video_timestamp_sec"] == pytest.approx(110.0)
    assert np.isnan(s1_df.loc[6, "ctx30_mean_flow_rate"])
    assert np.isnan(s1_df.loc[7, "ctx30_mean_flow_rate"])
    assert np.isfinite(s1_df.loc[8, "ctx30_mean_flow_rate"])
    assert np.isnan(s1_df.loc[10, "ctx60_mean_flow_rate"])
    assert np.isfinite(s1_df.loc[11, "ctx60_mean_flow_rate"])

    # Session 2 starts fresh without absorbing flows_s1
    s2_df = df[df["session_id"] == s2].reset_index(drop=True)
    assert np.isnan(s2_df.loc[0, "ctx30_mean_flow_rate"])
    assert np.isnan(s2_df.loc[4, "ctx60_mean_flow_rate"])
    assert s2_df.loc[2, "ctx30_mean_flow_rate"] == pytest.approx(45.0)


def test_all_three_configs_share_identical_10s_targets_and_splits(tmp_path: Path) -> None:
    repo = _isolated_test_repo(tmp_path)
    timestamps = [10.0 * (i + 1) for i in range(60)]
    flows = [14.0 + (i % 7) * 6.0 for i in range(60)]
    _seed_dual_session(repo, scenario_name="peak_hour", seed=42, timestamps_sec=timestamps, flows=flows)

    ds_a = build_dual_timescale_dataset(repo, FEATURE_SET_BASELINE_10S)
    ds_b = build_dual_timescale_dataset(repo, FEATURE_SET_DUAL_30S)
    ds_c = build_dual_timescale_dataset(repo, FEATURE_SET_DUAL_30S_60S)

    assert len(ds_a.feature_names) == 24
    assert len(ds_b.feature_names) == 32
    assert len(ds_c.feature_names) == 41

    assert ds_a.valid_pairs == ds_b.valid_pairs == ds_c.valid_pairs == 59
    assert ds_a.session_ids == ds_b.session_ids == ds_c.session_ids
    assert ds_a.supervised_df["target_next_flow_rate"].equals(ds_b.supervised_df["target_next_flow_rate"])
    assert ds_a.supervised_df["target_next_flow_rate"].equals(ds_c.supervised_df["target_next_flow_rate"])
    assert ds_a.supervised_df["target_next_congestion"].equals(
        ds_c.supervised_df["target_next_congestion"]
    )


def test_cv_only_selection_and_protected_db_isolation(tmp_path: Path) -> None:
    with pytest.raises(SimulationProvenanceError, match="protected database"):
        DualTimescaleRepository(db_path=config.DB_PATH)
    with pytest.raises(SimulationProvenanceError, match="protected database"):
        DualTimescaleRepository(db_path=config.SIMULATION_DB_PATH)
    with pytest.raises(SimulationProvenanceError, match="protected database"):
        DualTimescaleRepository(db_path=config.SIMULATION_WINDOW_EXP_DB_PATH)

    repo_a = _isolated_test_repo(tmp_path, "cv_a.db")
    repo_b = _isolated_test_repo(tmp_path, "cv_b.db")
    timestamps = [10.0 * (i + 1) for i in range(60)]
    train_flows = [14.0 + (i % 7) * 6.0 for i in range(48)]
    tail_a = [16.0 + (i % 5) * 7.0 for i in range(12)]
    tail_b = [55.0 if i % 2 == 0 else 10.0 for i in range(12)]

    _seed_dual_session(
        repo_a, scenario_name="peak_hour", seed=42, timestamps_sec=timestamps, flows=train_flows + tail_a
    )
    _seed_dual_session(
        repo_b, scenario_name="peak_hour", seed=42, timestamps_sec=timestamps, flows=train_flows + tail_b
    )

    rep_a = evaluate_dual_timescale_experiment(db_path=repo_a.db_path)
    rep_b = evaluate_dual_timescale_experiment(db_path=repo_b.db_path)

    for cfg in (FEATURE_SET_BASELINE_10S, FEATURE_SET_DUAL_30S, FEATURE_SET_DUAL_30S_60S):
        ca = rep_a.combined_results[cfg].split_eval
        cb = rep_b.combined_results[cfg].split_eval
        assert ca.validation_metrics == cb.validation_metrics
        assert ca.preferred_flow_model == cb.preferred_flow_model
        assert ca.preferred_congestion_model == cb.preferred_congestion_model
        assert ca.test_metrics != cb.test_metrics

    assert not config.MODEL_ARTIFACT_PATH.exists()
    assert not config.MODEL_METADATA_PATH.exists()


def test_signal_advisor_safety_bounds_and_fallback_unchanged() -> None:
    advisor = SignalAdvisor()
    uncertain_pred = TrafficPrediction(
        status="OK",
        reason="Test forecast",
        model_version="test_v1",
        flow_model_used="random_forest",
        congestion_model_used="random_forest",
        predicted_next_flow_rate=120.0,
        flow_uncertainty_std=60.0,
        flow_heuristic_range=(50.0, 190.0),
        flow_uncertainty_kind="heuristic_tree_std_and_p10_p90",
        predicted_next_congestion="high",
        congestion_probability_estimates={"low": 0.1, "medium": 0.2, "high": 0.7},
        congestion_probability_margin=0.5,
        congestion_probability_kind="uncalibrated_rf_probability_estimate",
        high_uncertainty=True,
        domain_shift_warning=False,
        uncertainty_notes=("High uncertainty test",),
    )
    rec = advisor.recommend(uncertain_pred)
    assert rec.advisory_only is True
    assert rec.fallback_used is True
    assert rec.recommended_green_seconds == config.DEFAULT_BASE_GREEN_SECONDS
    assert config.MIN_GREEN_SECONDS <= rec.recommended_green_seconds <= config.MAX_GREEN_SECONDS
