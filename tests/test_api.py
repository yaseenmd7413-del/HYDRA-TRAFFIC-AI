"""API endpoint and read-only safety tests for HYDRA Stage 1E.1 backend."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import config
from src.api import ApiPathsConfig, create_app
from src.simulation import (
    SUMO_SOURCE_TYPE,
    ExperimentObservation,
    ExperimentRepository,
    SimulatedTrafficObservation,
    SimulationRepository,
)


def _seed_temp_simulation_db(sim_db: Path, real_db: Path) -> tuple[str, str]:
    repo = SimulationRepository(db_path=sim_db, real_db_path=real_db)
    s1 = repo.start_session(
        source_id="sumo:indian_4way:normal_hour",
        scenario_name="normal_hour",
        session_id="sim_test_normal_01",
    )
    repo.insert_observations(
        [
            SimulatedTrafficObservation(
                source_id=s1.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id="sumo:normal_hour",
                session_id=s1.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=10.0,
                total_vehicles=6,
                car_count=2,
                two_wheeler_count=2,
                auto_rickshaw_count=1,
                bus_count=1,
                truck_count=0,
                mean_active_vehicles=5.0,
                mean_speed_mps=8.0,
                halting_vehicles=1.0,
                pcu_load=6.0,
                flow_rate_per_min=36.0,
                density_score=5.0,
                queue_estimate=1.0,
                congestion_level="low",
                roi_id="north_in,south_in,east_in,west_in",
            ),
            SimulatedTrafficObservation(
                source_id=s1.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id="sumo:normal_hour",
                session_id=s1.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=20.0,
                total_vehicles=9,
                car_count=3,
                two_wheeler_count=3,
                auto_rickshaw_count=2,
                bus_count=0,
                truck_count=1,
                mean_active_vehicles=10.0,
                mean_speed_mps=5.5,
                halting_vehicles=3.0,
                pcu_load=10.5,
                flow_rate_per_min=54.0,
                density_score=10.0,
                queue_estimate=3.0,
                congestion_level="medium",
                roi_id="north_in,south_in,east_in,west_in",
            ),
        ]
    )
    repo.end_session(s1.session_id, status="completed")

    s2 = repo.start_session(
        source_id="sumo:indian_4way:heavy_congestion",
        scenario_name="heavy_congestion",
        session_id="sim_test_heavy_02",
    )
    repo.insert_observations(
        [
            SimulatedTrafficObservation(
                source_id=s2.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id="sumo:heavy_congestion",
                session_id=s2.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=10.0,
                total_vehicles=15,
                car_count=5,
                two_wheeler_count=6,
                auto_rickshaw_count=2,
                bus_count=1,
                truck_count=1,
                mean_active_vehicles=22.0,
                mean_speed_mps=2.5,
                halting_vehicles=12.0,
                pcu_load=22.5,
                flow_rate_per_min=90.0,
                density_score=22.0,
                queue_estimate=12.0,
                congestion_level="high",
                roi_id="north_in,south_in,east_in,west_in",
            )
        ]
    )
    repo.end_session(s2.session_id, status="completed")
    return s1.session_id, s2.session_id


def test_api_handles_missing_databases_gracefully_and_creates_nothing(tmp_path: Path) -> None:
    paths = ApiPathsConfig(
        simulation_db_path=tmp_path / "missing_sim.db",
        real_db_path=tmp_path / "missing_real.db",
        window_exp_db_path=tmp_path / "missing_win.db",
        dual_timescale_db_path=tmp_path / "missing_dual.db",
        model_artifact_path=tmp_path / "missing_model.joblib",
        model_metadata_path=tmp_path / "missing_meta.json",
    )
    client = TestClient(create_app(paths=paths))

    health = client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["mode"] == "read_only"
    assert h_json["databases"]["simulation_db"]["available"] is False
    assert h_json["databases"]["real_traffic_db"]["available"] is False
    assert h_json["prediction_artifacts"]["model_available"] is False

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    o_json = overview.json()
    assert o_json["total_simulation_sessions"] == 0
    assert o_json["total_recorded_observations"] == 0
    assert o_json["latest_observation"]["available"] is False
    assert all(src["available"] is False for src in o_json["data_sources"])

    summary = client.get("/api/traffic/summary")
    assert summary.status_code == 200
    assert summary.json()["has_data"] is False

    sessions = client.get("/api/simulations/sessions")
    assert sessions.status_code == 200
    assert sessions.json()["total_sessions"] == 0

    missing_obs = client.get("/api/simulations/sessions/nonexistent/observations")
    assert missing_obs.status_code == 404

    assert not (tmp_path / "missing_sim.db").exists()
    assert not (tmp_path / "missing_real.db").exists()


def test_api_handles_empty_zero_byte_db_without_error(tmp_path: Path) -> None:
    empty_sim = tmp_path / "empty.db"
    empty_sim.write_bytes(b"")
    paths = ApiPathsConfig(
        simulation_db_path=empty_sim,
        real_db_path=tmp_path / "missing_real.db",
        window_exp_db_path=tmp_path / "missing_win.db",
        dual_timescale_db_path=tmp_path / "missing_dual.db",
        model_artifact_path=tmp_path / "missing_model.joblib",
        model_metadata_path=tmp_path / "missing_meta.json",
    )
    client = TestClient(create_app(paths=paths))
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["databases"]["simulation_db"]["available"] is True
    assert res.json()["databases"]["simulation_db"]["readable"] is False


def test_api_endpoints_serve_simulation_data_and_never_mix_experiments_or_leak_paths(
    tmp_path: Path,
) -> None:
    sim_db = tmp_path / "sim.db"
    real_db = tmp_path / "real.db"
    win_db = tmp_path / "win_exp.db"
    s1_id, s2_id = _seed_temp_simulation_db(sim_db, real_db)

    # Seed isolated experiment DB to prove it is NOT combined into main simulation analytics
    exp_repo = ExperimentRepository(
        db_path=win_db,
        blocked_db_paths=(real_db, sim_db),
    )
    exp_sess = exp_repo.start_session(
        source_id="sumo:normal_hour",
        scenario_name="normal_hour",
        seed=42,
        window_size_seconds=10.0,
        duration_sec=10.0,
        sumocfg_path="dummy.sumocfg",
    )
    exp_repo.insert_observations(
        [
            ExperimentObservation(
                source_id=exp_sess.source_id,
                source_type=SUMO_SOURCE_TYPE,
                video_id="exp:dummy",
                session_id=exp_sess.session_id,
                is_live=False,
                is_simulated=True,
                video_timestamp_sec=10.0,
                total_vehicles=999,
                car_count=999,
                mean_active_vehicles=50.0,
                mean_speed_mps=1.0,
                halting_vehicles=10.0,
                pcu_load=999.0,
                flow_rate_per_min=5994.0,
                density_score=50.0,
                queue_estimate=10.0,
                congestion_level="high",
                roi_id="north_in",
                window_size_seconds=10.0,
                scenario_name="normal_hour",
                seed=42,
                window_start_sec=0.0,
                window_end_sec=10.0,
            )
        ]
    )
    exp_repo.end_session(exp_sess.session_id)

    paths = ApiPathsConfig(
        simulation_db_path=sim_db,
        real_db_path=real_db,
        window_exp_db_path=win_db,
        dual_timescale_db_path=tmp_path / "missing_dual.db",
        model_artifact_path=tmp_path / "missing_model.joblib",
        model_metadata_path=tmp_path / "missing_meta.json",
    )
    client = TestClient(create_app(paths=paths))

    # CORS check
    health = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert health.status_code == 200
    assert health.headers.get("access-control-allow-origin") == "http://localhost:5173"
    h_json = health.json()
    assert h_json["databases"]["simulation_db"]["session_count"] == 2
    assert h_json["databases"]["simulation_db"]["observation_count"] == 3
    assert h_json["databases"]["experiment_dbs"]["window_experiment_available"] is True
    assert h_json["databases"]["experiment_dbs"]["included_in_main_analytics"] is False

    # Overview check
    ov = client.get("/api/overview").json()
    assert ov["total_simulation_sessions"] == 2
    assert ov["total_simulation_observations"] == 3
    assert ov["total_recorded_observations"] == 0
    assert ov["total_live_observations"] == 0
    assert ov["data_source_availability"] == {
        "sumo_simulation": True,
        "recorded_dataset": False,
        "live_camera": False,
    }
    assert set(ov["available_scenarios"]) == {"heavy_congestion", "normal_hour"}
    # Make sure experiment 999 vehicle count is NOT merged!
    assert ov["simulation_overview_metrics"]["total_counted_vehicles"] == 30

    # Scenarios endpoint
    sc = client.get("/api/simulations/scenarios").json()
    assert sc["is_simulated"] is True
    assert sc["is_live"] is False
    assert [item["scenario_name"] for item in sc["scenarios"]] == [
        "normal_hour",
        "peak_hour",
        "heavy_congestion",
    ]

    # Sessions endpoint
    sess_res = client.get("/api/simulations/sessions?scenario_name=normal_hour").json()
    assert sess_res["total_sessions"] == 1
    assert sess_res["sessions"][0]["session_id"] == s1_id
    assert sess_res["sessions"][0]["observation_count"] == 2

    # Session observations endpoint + 404 check
    obs_res = client.get(f"/api/simulations/sessions/{s1_id}/observations").json()
    assert obs_res["total_observations"] == 2
    assert obs_res["returned_count"] == 2
    assert [o["sim_timestamp_sec"] for o in obs_res["observations"]] == [10.0, 20.0]
    assert obs_res["observations"][0]["is_simulated"] is True
    assert obs_res["observations"][0]["is_live"] is False
    assert client.get("/api/simulations/sessions/does_not_exist/observations").status_code == 404

    # Summary endpoint (filtered by session s2)
    sum_res = client.get(f"/api/traffic/summary?session_id={s2_id}").json()
    assert sum_res["has_data"] is True
    assert sum_res["summary"]["total_counted_vehicles"] == 15
    assert sum_res["summary"]["congestion_distribution"] == {"low": 0, "medium": 0, "high": 1}
    assert sum_res["summary"]["vehicle_type_totals"]["auto_rickshaw"] == 2

    # Verify host filesystem paths never leak in JSON payloads
    for endpoint in (
        "/api/health",
        "/api/overview",
        "/api/simulations/scenarios",
        "/api/simulations/sessions",
        f"/api/simulations/sessions/{s1_id}/observations",
        "/api/traffic/summary",
    ):
        text = client.get(endpoint).text
        assert str(tmp_path) not in text
        assert "Users" not in text


def test_real_project_simulation_db_loads_readonly_without_modification() -> None:
    if not config.SIMULATION_DB_PATH.is_file():
        return
    mtime_before = config.SIMULATION_DB_PATH.stat().st_mtime_ns

    uri = f"{config.SIMULATION_DB_PATH.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON;")
        expected_sessions = int(
            conn.execute("SELECT COUNT(*) FROM simulation_sessions;").fetchone()[0]
        )
        expected_observations = int(
            conn.execute("SELECT COUNT(*) FROM simulated_traffic_observations;").fetchone()[0]
        )
    finally:
        conn.close()

    assert expected_sessions >= 1
    assert expected_observations >= 1

    client = TestClient(create_app())

    health = client.get("/api/health").json()
    assert health["databases"]["simulation_db"]["available"] is True
    assert health["databases"]["simulation_db"]["session_count"] == expected_sessions
    assert health["databases"]["simulation_db"]["observation_count"] == expected_observations

    summary = client.get("/api/traffic/summary").json()
    assert summary["has_data"] is True
    assert summary["summary"]["observation_count"] == expected_observations
    assert summary["is_simulated"] is True
    assert summary["is_live"] is False

    assert config.SIMULATION_DB_PATH.stat().st_mtime_ns == mtime_before
