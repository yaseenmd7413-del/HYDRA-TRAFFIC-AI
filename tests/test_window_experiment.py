"""Tests for Milestone 4.3 controlled observation-window experiment."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import config
from src.prediction import build_supervised_dataset
from src.simulation import (
    SUMO_SOURCE_TYPE,
    ExperimentObservation,
    ExperimentRepository,
    SimulationProvenanceError,
    SUMOTrafficSource,
    compute_multiclass_brier_score,
    evaluate_window_experiment,
    run_window_size_experiment,
)


def _build_mock_traci_stream(n_steps: int, seed_offset: int = 0) -> Mock:
    state = {"idx": -1}

    def _step_vehicles(step_idx: int) -> list[tuple[str, str, float]]:
        wave = (step_idx + seed_offset) % 15
        n_active = 2 + (wave % 6)
        vtypes = ["car", "motorcycle", "auto_rickshaw", "bus", "truck"]
        items: list[tuple[str, str, float]] = []
        for slot in range(n_active):
            vid = f"veh_{seed_offset}_{(step_idx // 5) * 10 + slot}"
            vt = vtypes[(step_idx + slot) % len(vtypes)]
            spd = 0.0 if (wave > 10 and slot % 2 == 0) else 7.5
            items.append((vid, vt, spd))
        return items

    def sim_step() -> None:
        state["idx"] += 1

    def get_time() -> float:
        return float(state["idx"] + 1)

    def get_min_expected() -> int:
        return 1 if state["idx"] + 1 < n_steps else 0

    def get_id_list() -> list[str]:
        return [vid for vid, _vt, _spd in _step_vehicles(state["idx"])]

    def get_type_id(vid: str) -> str:
        for item_id, vt, _spd in _step_vehicles(state["idx"]):
            if item_id == vid:
                return vt
        raise KeyError(vid)

    def get_speed(vid: str) -> float:
        for item_id, _vt, spd in _step_vehicles(state["idx"]):
            if item_id == vid:
                return spd
        raise KeyError(vid)

    def get_edge_vehicles(_edge_id: str) -> list[str]:
        return get_id_list()

    def get_edge_halting(_edge_id: str) -> int:
        return sum(1 for _vid, _vt, spd in _step_vehicles(state["idx"]) if spd < 0.1)

    traci = Mock()
    traci.simulation = SimpleNamespace(
        getTime=get_time,
        getMinExpectedNumber=get_min_expected,
    )
    traci.simulationStep = Mock(side_effect=sim_step)
    traci.vehicle = SimpleNamespace(
        getIDList=get_id_list,
        getTypeID=get_type_id,
        getSpeed=get_speed,
    )
    traci.edge = SimpleNamespace(
        getLastStepVehicleIDs=get_edge_vehicles,
        getLastStepHaltingNumber=get_edge_halting,
    )
    return traci


def test_sumo_source_passes_seed_flag_to_traci(tmp_path: Path) -> None:
    cfg = tmp_path / "dummy.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")
    mock_traci = _build_mock_traci_stream(n_steps=2)

    src = SUMOTrafficSource(
        sumocfg_path=cfg,
        source_id="sumo:seed_test",
        scenario_name="normal_hour",
        traci_client=mock_traci,
        binary_resolver=lambda _name: "sumo",
        seed=77,
    )
    src.open()
    try:
        started_cmd = mock_traci.start.call_args[0][0]
        assert "--seed" in started_cmd
        seed_idx = started_cmd.index("--seed")
        assert started_cmd[seed_idx + 1] == "77"
    finally:
        src.close()


def test_experiment_repository_blocks_production_and_simulation_dbs() -> None:
    with pytest.raises(SimulationProvenanceError, match="protected database"):
        ExperimentRepository(db_path=config.DB_PATH)

    with pytest.raises(SimulationProvenanceError, match="protected database"):
        ExperimentRepository(db_path=config.SIMULATION_DB_PATH)


def test_window_sizes_never_mix_in_supervised_sequence(tmp_path: Path) -> None:
    exp_db = tmp_path / "hydra_sim_window_exp.db"
    repo = ExperimentRepository(
        db_path=exp_db,
        blocked_db_paths=(tmp_path / "hydra_traffic.db", tmp_path / "hydra_simulation.db"),
    )

    for window_sec, n_rows in [(10.0, 12), (30.0, 4)]:
        sess = repo.start_session(
            source_id="sumo:test",
            scenario_name="normal_hour",
            seed=42,
            window_size_seconds=window_sec,
            duration_sec=120.0,
            sumocfg_path="dummy.sumocfg",
        )
        rows = [
            ExperimentObservation(
                source_id=sess.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id=f"sumo:normal_hour:w{int(window_sec)}",
                session_id=sess.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=float((idx + 1) * window_sec),
                total_vehicles=5,
                car_count=2,
                two_wheeler_count=2,
                auto_rickshaw_count=1,
                mean_active_vehicles=4.0,
                mean_speed_mps=6.5,
                halting_vehicles=1.0,
                pcu_load=4.5,
                flow_rate_per_min=30.0,
                density_score=4.0,
                queue_estimate=1.0,
                congestion_level="low",
                roi_id="north_in",
                window_size_seconds=window_sec,
                scenario_name="normal_hour",
                seed=42,
                window_start_sec=float(idx * window_sec),
                window_end_sec=float((idx + 1) * window_sec),
            )
            for idx in range(n_rows)
        ]
        repo.insert_observations(rows)
        repo.end_session(sess.session_id)

    view_10 = repo.scoped_view(window_size_seconds=10.0)
    view_30 = repo.scoped_view(window_size_seconds=30.0)
    ds_10 = build_supervised_dataset(view_10, expected_window_sec=10.0)  # type: ignore[arg-type]
    ds_30 = build_supervised_dataset(view_30, expected_window_sec=30.0)  # type: ignore[arg-type]

    assert ds_10.total_observations == 12
    assert ds_10.valid_pairs == 11
    assert ds_30.total_observations == 4
    assert ds_30.valid_pairs == 3


def test_run_window_size_experiment_non_overlapping_and_provenance(tmp_path: Path) -> None:
    cfg = tmp_path / "dummy.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")
    exp_db = tmp_path / "hydra_sim_window_exp.db"

    def _factory(**kwargs: object) -> SUMOTrafficSource:
        seed = int(kwargs["seed"])  # type: ignore[arg-type]
        sc_name = str(kwargs["scenario_name"])
        return SUMOTrafficSource(
            sumocfg_path=cfg,
            source_id=f"sumo:{sc_name}",
            scenario_name=sc_name,
            traci_client=_build_mock_traci_stream(n_steps=60, seed_offset=seed),
            binary_resolver=lambda _name: "sumo",
            seed=seed,
        )

    summary = run_window_size_experiment(
        db_path=exp_db,
        scenarios=("normal_hour",),
        window_sizes=(10.0, 30.0, 60.0),
        seeds=(42, 43),
        duration_sec=60.0,
        source_factory=_factory,
    )

    # 2 seeds * (6 windows at 10s + 2 windows at 30s + 1 window at 60s) = 18 observations
    assert summary.total_sessions == 6
    assert summary.total_observations == 18

    repo = ExperimentRepository(db_path=exp_db)
    for w, expected_count in [(10.0, 12), (30.0, 4), (60.0, 2)]:
        obs = repo.get_observations(window_size_seconds=w)
        assert len(obs) == expected_count
        for row in obs:
            assert row.source_type == SUMO_SOURCE_TYPE
            assert row.is_live is False
            assert row.is_simulated is True
            assert row.window_size_seconds == pytest.approx(w)
            assert row.window_end_sec - row.window_start_sec == pytest.approx(w)


def test_multiclass_brier_score_and_evaluation_pipeline_with_mock_data(tmp_path: Path) -> None:
    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]], dtype=float)
    brier = compute_multiclass_brier_score(probs, ["low", "high"])
    expected_row0 = (0.8 - 1.0) ** 2 + 0.1**2 + 0.1**2
    expected_row1 = 0.2**2 + 0.5**2 + (0.3 - 1.0) ** 2
    assert brier == pytest.approx((expected_row0 + expected_row1) / 2.0)

    exp_db = tmp_path / "hydra_sim_window_exp.db"
    repo = ExperimentRepository(
        db_path=exp_db,
        blocked_db_paths=(tmp_path / "hydra_traffic.db", tmp_path / "hydra_simulation.db"),
    )

    for seed in (42, 43):
        for window_sec, n_windows in [(10.0, 30), (30.0, 30)]:
            sess = repo.start_session(
                source_id="sumo:normal_hour",
                scenario_name="normal_hour",
                seed=seed,
                window_size_seconds=window_sec,
                duration_sec=n_windows * window_sec,
                sumocfg_path="dummy.sumocfg",
            )
            rows = []
            for idx in range(n_windows):
                flow = 10.0 + ((idx + seed) % 6) * 8.0
                cong = "low" if flow < 22.0 else ("medium" if flow < 38.0 else "high")
                density = 4.0 if cong == "low" else (12.0 if cong == "medium" else 22.0)
                rows.append(
                    ExperimentObservation(
                        source_id=sess.source_id,
                        source_type=SUMO_SOURCE_TYPE,
                        video_id=f"sumo:normal_hour:w{int(window_sec)}",
                        session_id=sess.session_id,
                        is_live=False,
                        is_simulated=True,
                        video_timestamp_sec=float((idx + 1) * window_sec),
                        total_vehicles=max(1, round(flow / 6.0)),
                        car_count=2,
                        two_wheeler_count=2,
                        auto_rickshaw_count=1,
                        mean_active_vehicles=density,
                        mean_speed_mps=6.5,
                        halting_vehicles=density / 3.0,
                        pcu_load=density * 1.1,
                        flow_rate_per_min=flow,
                        density_score=density,
                        queue_estimate=density / 3.0,
                        congestion_level=cong,
                        roi_id="north_in",
                        window_size_seconds=window_sec,
                        scenario_name="normal_hour",
                        seed=seed,
                        window_start_sec=float(idx * window_sec),
                        window_end_sec=float((idx + 1) * window_sec),
                    )
                )
            repo.insert_observations(rows)
            repo.end_session(sess.session_id)

    report = evaluate_window_experiment(db_path=exp_db)
    assert report.window_sizes == (10.0, 30.0)
    assert report.scenarios == ("normal_hour",)
    assert not config.MODEL_ARTIFACT_PATH.exists()
    assert not config.MODEL_METADATA_PATH.exists()

    cell_30 = report.per_cell_results[("normal_hour", 30.0)]
    assert cell_30.split_eval.status == "TRAINED"
    assert cell_30.responsiveness.additional_latency_vs_10s_sec == pytest.approx(20.0)
    assert cell_30.uncertainty_metrics is not None
    assert 0.0 <= (cell_30.uncertainty_metrics.rf_multiclass_brier_score or 0.0) <= 2.0
    assert 0.0 <= cell_30.uncertainty_metrics.pipeline_fallback_pct <= 100.0
