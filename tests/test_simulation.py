"""Unit and integration tests for HYDRA Stage 1D SUMO + TraCI foundation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import config
from src.prediction import build_supervised_dataset
from src.simulation import (
    SUMO_SOURCE_TYPE,
    SimulatedTrafficObservation,
    SimulationProvenanceError,
    SimulationRepository,
    SUMOConnectionError,
    SUMOTrafficSource,
    map_sumo_vehicle_type,
    run_simulation_to_db,
)
from src.storage import TrafficRepository


def _build_mock_traci(
    step_vehicles: list[list[tuple[str, str, float]]],
    halting_per_step: list[int] | None = None,
) -> Mock:
    """Create a stateful mock TraCI module stepping through step_vehicles."""
    state = {"idx": -1}

    def sim_step() -> None:
        state["idx"] += 1

    def get_time() -> float:
        return float(state["idx"] + 1)

    def get_min_expected() -> int:
        return 1 if state["idx"] + 1 < len(step_vehicles) else 0

    def get_id_list() -> list[str]:
        return [vid for vid, _vt, _spd in step_vehicles[state["idx"]]]

    def get_type_id(vid: str) -> str:
        for item_id, vtype, _spd in step_vehicles[state["idx"]]:
            if item_id == vid:
                return vtype
        raise KeyError(vid)

    def get_speed(vid: str) -> float:
        for item_id, _vtype, spd in step_vehicles[state["idx"]]:
            if item_id == vid:
                return spd
        raise KeyError(vid)

    def get_edge_vehicles(_edge_id: str) -> list[str]:
        return get_id_list()

    def get_edge_halting(_edge_id: str) -> int:
        if halting_per_step is not None:
            return halting_per_step[state["idx"]]
        return sum(1 for _vid, _vt, spd in step_vehicles[state["idx"]] if spd < 0.1)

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


def test_sumo_source_initialization_and_missing_config_failures(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "missing.sumocfg"
    src = SUMOTrafficSource(
        sumocfg_path=missing_cfg,
        source_id="sumo:test_junction",
        scenario_name="normal_hour",
    )
    assert src.source_type == SUMO_SOURCE_TYPE
    assert src.is_live is False
    assert src.is_simulated is True

    with pytest.raises(SUMOConnectionError, match="not found"):
        src.open()

    valid_cfg = tmp_path / "valid.sumocfg"
    valid_cfg.write_text("<configuration/>", encoding="utf-8")
    broken_resolver = SUMOTrafficSource(
        sumocfg_path=valid_cfg,
        binary_resolver=Mock(side_effect=FileNotFoundError("sumo missing")),
    )
    with pytest.raises(SUMOConnectionError, match="Could not locate"):
        broken_resolver.open()


def test_sumo_vehicle_type_mapping_covers_indian_classes() -> None:
    assert map_sumo_vehicle_type("car") == "car"
    assert map_sumo_vehicle_type("passenger_sedan") == "car"
    assert map_sumo_vehicle_type("motorcycle_0") == "motorcycle"
    assert map_sumo_vehicle_type("auto_rickshaw") == "auto_rickshaw"
    assert map_sumo_vehicle_type("auto_3w") == "auto_rickshaw"
    assert map_sumo_vehicle_type("bus_city") == "bus"
    assert map_sumo_vehicle_type("truck_heavy") == "truck"
    assert map_sumo_vehicle_type("unknown_cart") == "other"


def test_sumo_source_aggregates_10s_windows_and_releases_traci(tmp_path: Path) -> None:
    cfg = tmp_path / "indian.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")

    # 20 steps (t=1..20s):
    # Steps 0..9 (Window 1): v1(car, 8 m/s), v2(auto_rickshaw, 0 m/s halted), v3(motorcycle, 10 m/s)
    # Steps 10..19 (Window 2): v1 persists (NOT recounted!), plus v4(bus, 5 m/s) & v5(truck, 0 m/s)
    steps: list[list[tuple[str, str, float]]] = []
    for i in range(20):
        if i < 10:
            steps.append(
                [
                    ("v1", "car", 8.0),
                    ("v2", "auto_rickshaw", 0.0),
                    ("v3", "motorcycle", 10.0),
                ]
            )
        else:
            steps.append(
                [
                    ("v1", "car", 6.0),
                    ("v4", "bus", 5.0),
                    ("v5", "truck", 0.0),
                ]
            )

    mock_traci = _build_mock_traci(steps)
    source = SUMOTrafficSource(
        sumocfg_path=cfg,
        source_id="sumo:indian_4way",
        scenario_name="peak_hour",
        step_length_sec=1.0,
        window_duration_sec=10.0,
        monitored_edges=("north_in",),
        traci_client=mock_traci,
        binary_resolver=lambda _name: "sumo.exe",
    )

    windows = list(source.iter_windows())
    assert source.is_opened is False
    mock_traci.close.assert_called_once()

    assert len(windows) == 2
    w1, w2 = windows

    assert w1.window_start_sec == 0.0
    assert w1.window_end_sec == 10.0
    assert w1.steps_sampled == 10
    assert w1.newly_counted_vehicles == 3
    assert w1.car_count == 1
    assert w1.auto_rickshaw_count == 1
    assert w1.two_wheeler_count == 1
    assert w1.flow_rate_per_min == pytest.approx(18.0)
    assert w1.mean_active_vehicles == pytest.approx(3.0)
    assert w1.mean_speed_mps == pytest.approx(6.0)
    assert w1.halting_vehicles == pytest.approx(1.0)
    assert w1.pcu_load == pytest.approx(2.5)  # 1.0 + 1.0 + 0.5

    # v1 remained from Window 1 -> only v4 (bus) and v5 (truck) counted as new arrivals!
    assert w2.window_start_sec == 10.0
    assert w2.window_end_sec == 20.0
    assert w2.steps_sampled == 10
    assert w2.newly_counted_vehicles == 2
    assert w2.car_count == 0
    assert w2.bus_count == 1
    assert w2.truck_count == 1
    assert w2.flow_rate_per_min == pytest.approx(12.0)
    assert w2.mean_active_vehicles == pytest.approx(3.0)
    assert w2.halting_vehicles == pytest.approx(1.0)
    assert w2.pcu_load == pytest.approx(7.0)  # 1.0 + 3.0 + 3.0


def test_simulation_provenance_enforced() -> None:
    with pytest.raises(SimulationProvenanceError, match="is_live=True"):
        SimulatedTrafficObservation(
            source_id="sumo:j1",
            session_id="sim_1",
            video_timestamp_sec=0.0,
            is_live=True,
        )

    with pytest.raises(SimulationProvenanceError, match="is_simulated=True"):
        SimulatedTrafficObservation(
            source_id="sumo:j1",
            session_id="sim_1",
            video_timestamp_sec=0.0,
            is_simulated=False,
        )

    with pytest.raises(SimulationProvenanceError, match="sumo_simulation"):
        SimulatedTrafficObservation(
            source_id="sumo:j1",
            session_id="sim_1",
            video_timestamp_sec=0.0,
            source_type="recorded_dataset",
        )


def test_simulation_database_isolation_never_writes_to_real_db(tmp_path: Path) -> None:
    real_db_path = tmp_path / "hydra_traffic.db"
    sim_db_path = tmp_path / "hydra_simulation.db"
    real_repo = TrafficRepository(db_path=real_db_path)

    with pytest.raises(SimulationProvenanceError, match="real traffic database"):
        SimulationRepository(db_path=real_db_path, real_db_path=real_db_path)

    cfg = tmp_path / "sim.sumocfg"
    cfg.write_text("<configuration/>", encoding="utf-8")
    steps = [[("v1", "auto_rickshaw", 4.0)] for _ in range(20)]
    mock_traci = _build_mock_traci(steps)

    source = SUMOTrafficSource(
        sumocfg_path=cfg,
        source_id="sumo:junction_iso",
        scenario_name="normal_hour",
        traci_client=mock_traci,
        binary_resolver=lambda _n: "sumo.exe",
    )
    sim_repo = SimulationRepository(db_path=sim_db_path, real_db_path=real_db_path)
    result = run_simulation_to_db(source, repository=sim_repo)

    assert result.observations_written == 2
    assert result.db_path == sim_db_path
    assert sim_repo.count_observations() == 2
    # Real traffic database must stay completely isolated and empty
    assert real_repo.count_observations() == 0

    stored = sim_repo.get_observations(session_id=result.session_id)
    assert [row.video_timestamp_sec for row in stored] == [0.0, 10.0]
    assert all(row.source_type == SUMO_SOURCE_TYPE for row in stored)
    assert all(row.is_live is False for row in stored)
    assert all(row.is_simulated is True for row in stored)
    assert stored[0].auto_rickshaw_count == 1
    assert stored[0].mean_speed_mps == pytest.approx(4.0)

    # Explicitly querying sim_repo with Stage 1C dataset builder works cleanly
    sim_dataset = build_supervised_dataset(sim_repo, expected_window_sec=10.0)
    assert sim_dataset.valid_pairs == 1
    assert config.SIMULATION_DB_PATH.name == "hydra_simulation.db"
