"""Tests for HYDRA Stage 1E.2 interactive SUMO simulation API controls."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import config
from src.api import ApiPathsConfig, SimulationExecutionManager, create_app
from src.api.schemas import SimulationStartRequest
from src.simulation import (
    SimulationProvenanceError,
    SUMOConnectionError,
    SUMOTrafficSource,
)


def _build_controllable_mock_traci(
    total_steps: int,
    *,
    pause_after_step: int | None = None,
    step_gate: threading.Event | None = None,
    paused_reached: threading.Event | None = None,
) -> Mock:
    """Create a stateful mock TraCI module supporting mid-window step gating."""
    state = {"idx": -1}

    def sim_step() -> None:
        next_idx = state["idx"] + 1
        if (
            pause_after_step is not None
            and next_idx >= pause_after_step
            and step_gate is not None
        ):
            if paused_reached is not None:
                paused_reached.set()
            step_gate.wait(timeout=10.0)
        state["idx"] = next_idx

    def get_time() -> float:
        return float(state["idx"] + 1)

    def get_min_expected() -> int:
        return 1 if state["idx"] + 1 < total_steps else 0

    def get_id_list() -> list[str]:
        idx = max(0, state["idx"])
        return [f"veh_{idx // 5}_a", f"veh_{idx // 5}_b"]

    def get_type_id(vid: str) -> str:
        return "auto_rickshaw" if vid.endswith("_a") else "car"

    def get_speed(_vid: str) -> float:
        return 6.5

    def get_edge_vehicles(_edge_id: str) -> list[str]:
        return get_id_list()

    def get_edge_halting(_edge_id: str) -> int:
        return 1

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


def _make_test_paths(tmp_path: Path) -> ApiPathsConfig:
    return ApiPathsConfig(
        simulation_db_path=tmp_path / "sim.db",
        real_db_path=tmp_path / "real.db",
        window_exp_db_path=tmp_path / "win_exp.db",
        dual_timescale_db_path=tmp_path / "dual_exp.db",
        model_artifact_path=tmp_path / "model.joblib",
        model_metadata_path=tmp_path / "meta.json",
    )


def _poll_until_inactive(client: TestClient, timeout_sec: float = 10.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = client.get("/api/simulations/status")
        assert res.status_code == 200
        body = res.json()
        if not body["active"]:
            return body
        time.sleep(0.05)
    raise AssertionError("Simulation worker did not finish before timeout.")


def test_api_simulation_start_runs_in_background_and_completes(tmp_path: Path) -> None:
    cfg = tmp_path / "normal_hour.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")
    mock_traci = _build_controllable_mock_traci(total_steps=30)

    def _factory(scenario_name: str, seed: int | None) -> SUMOTrafficSource:
        return SUMOTrafficSource(
            sumocfg_path=cfg,
            source_id=f"sumo:{scenario_name}",
            scenario_name=scenario_name,
            traci_client=mock_traci,
            binary_resolver=lambda _name: "sumo",
            seed=seed,
        )

    paths = _make_test_paths(tmp_path)
    with TestClient(create_app(paths=paths, sim_source_factory=_factory)) as client:
        init_status = client.get("/api/simulations/status").json()
        assert init_status["state"] == "idle"
        assert init_status["active"] is False

        start_res = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 30.0, "seed": 42},
        )
        assert start_res.status_code == 202
        start_body = start_res.json()
        assert start_body["is_simulated"] is True
        assert start_body["is_live"] is False
        assert start_body["scenario_name"] == "normal_hour"
        assert start_body["seed"] == 42

        final_status = _poll_until_inactive(client)
        assert final_status["state"] == "completed"
        assert final_status["windows_written"] == 3
        assert final_status["progress_pct"] == pytest.approx(100.0)
        session_id = final_status["session_id"]
        assert session_id is not None

        sessions = client.get("/api/simulations/sessions").json()
        assert sessions["total_sessions"] == 1
        assert sessions["sessions"][0]["status"] == "completed"
        assert sessions["sessions"][0]["observation_count"] == 3

        obs = client.get(f"/api/simulations/sessions/{session_id}/observations").json()
        assert obs["total_observations"] == 3
        assert all(item["is_simulated"] is True and item["is_live"] is False for item in obs["observations"])

        overview = client.get("/api/overview").json()
        assert overview["total_simulation_sessions"] == 1
        assert overview["total_simulation_observations"] == 3
        assert overview["total_recorded_observations"] == 0
        assert overview["total_live_observations"] == 0

    assert not paths.real_db_path.exists()
    assert not paths.window_exp_db_path.exists()
    assert not paths.dual_timescale_db_path.exists()


def test_api_rejects_concurrent_simulation_with_409_and_stops_mid_window(tmp_path: Path) -> None:
    cfg = tmp_path / "peak_hour.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")

    step_gate = threading.Event()
    paused_reached = threading.Event()
    mock_traci = _build_controllable_mock_traci(
        total_steps=300,
        pause_after_step=4,
        step_gate=step_gate,
        paused_reached=paused_reached,
    )

    def _factory(scenario_name: str, seed: int | None) -> SUMOTrafficSource:
        return SUMOTrafficSource(
            sumocfg_path=cfg,
            source_id=f"sumo:{scenario_name}",
            scenario_name=scenario_name,
            traci_client=mock_traci,
            binary_resolver=lambda _name: "sumo",
            seed=seed,
        )

    paths = _make_test_paths(tmp_path)
    with TestClient(create_app(paths=paths, sim_source_factory=_factory)) as client:
        res1 = client.post(
            "/api/simulations/start",
            json={"scenario_name": "peak_hour", "duration_sec": 300.0},
        )
        assert res1.status_code == 202
        assert paused_reached.wait(timeout=5.0)

        # Second concurrent start must be rejected with 409 Conflict
        res2 = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 60.0},
        )
        assert res2.status_code == 409

        # Stop mid-window before step 10 even finishes!
        stop_res = client.post("/api/simulations/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["state"] == "stopping"
        step_gate.set()

        stopped_status = _poll_until_inactive(client)
        assert stopped_status["state"] == "stopped"
        assert stopped_status["elapsed_sim_sec"] < 30.0
        mock_traci.close.assert_called()

        # SQLite session preserves existing CHECK constraint ('failed') with clear stop note
        sessions = client.get("/api/simulations/sessions").json()["sessions"]
        assert len(sessions) == 1
        assert sessions[0]["status"] == "failed"
        assert "Stopped by user" in (sessions[0]["notes"] or "")


def test_api_validates_payload_cors_and_handles_startup_failure_without_path_leaks(
    tmp_path: Path,
) -> None:
    paths = _make_test_paths(tmp_path)

    def _failing_factory(scenario_name: str, seed: int | None) -> SUMOTrafficSource:
        raise SUMOConnectionError(f"Secret host path C:\\Users\\admin\\{scenario_name}_{seed}")

    with TestClient(create_app(paths=paths, sim_source_factory=_failing_factory)) as client:
        # Invalid scenario & duration -> 422
        assert (
            client.post(
                "/api/simulations/start",
                json={"scenario_name": "unknown_scenario", "duration_sec": 60.0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/simulations/start",
                json={"scenario_name": "normal_hour", "duration_sec": 5.0},
            ).status_code
            == 422
        )
        # Stop when idle -> 409
        assert client.post("/api/simulations/stop").status_code == 409

        # CORS preflight allows POST
        preflight = client.options(
            "/api/simulations/start",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert "POST" in preflight.headers.get("access-control-allow-methods", "")

        # Failing startup transitions cleanly to 'failed' without leaking host paths
        fail_start = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 60.0},
        )
        assert fail_start.status_code == 202
        final_status = _poll_until_inactive(client)
        assert final_status["state"] == "failed"
        assert final_status["active"] is False
        msg = final_status["error_message"] or ""
        assert "Users" not in msg
        assert "admin" not in msg
        assert "C:\\" not in msg


def test_simulation_manager_refuses_protected_databases(tmp_path: Path) -> None:
    real_db = tmp_path / "hydra_traffic.db"
    win_db = tmp_path / "hydra_sim_window_exp.db"
    dual_db = tmp_path / "hydra_dual_timescale.db"

    for protected in (real_db, win_db, dual_db):
        paths = ApiPathsConfig(
            simulation_db_path=protected,
            real_db_path=real_db,
            window_exp_db_path=win_db,
            dual_timescale_db_path=dual_db,
        )
        manager = SimulationExecutionManager(paths=paths)
        with pytest.raises(SimulationProvenanceError, match="protected database"):
            manager.start(SimulationStartRequest(scenario_name="normal_hour", duration_sec=30.0))

        with TestClient(create_app(paths=paths)) as client:
            res = client.post(
                "/api/simulations/start",
                json={"scenario_name": "normal_hour", "duration_sec": 30.0},
            )
            assert res.status_code == 400
            assert not protected.exists()


def test_real_headless_sumo_control_via_api(tmp_path: Path) -> None:
    """Short real Eclipse SUMO headless run triggered cleanly through Stage 1E.2 endpoints."""
    sim_before_mtime = (
        config.SIMULATION_DB_PATH.stat().st_mtime_ns
        if config.SIMULATION_DB_PATH.is_file()
        else None
    )
    paths = _make_test_paths(tmp_path)

    with TestClient(create_app(paths=paths)) as client:
        res = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 30.0, "seed": 42},
        )
        assert res.status_code == 202

        final_status = _poll_until_inactive(client, timeout_sec=60.0)
        assert final_status["state"] == "completed"
        assert final_status["windows_written"] == 3
        assert final_status["is_simulated"] is True
        assert final_status["is_live"] is False

        sess_id = final_status["session_id"]
        assert sess_id is not None
        obs = client.get(f"/api/simulations/sessions/{sess_id}/observations").json()
        assert obs["total_observations"] == 3

    assert not paths.real_db_path.exists()
    if sim_before_mtime is not None:
        assert config.SIMULATION_DB_PATH.stat().st_mtime_ns == sim_before_mtime
