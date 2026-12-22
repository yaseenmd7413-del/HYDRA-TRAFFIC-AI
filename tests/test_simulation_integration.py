"""Real Eclipse SUMO + TraCI integration tests (headless, no GUI required)."""

from __future__ import annotations

from pathlib import Path

import pytest
import sumolib

from src.simulation import (
    SUMO_SOURCE_TYPE,
    SimulationRepository,
    get_scenario_config,
    list_scenarios,
    run_scenario,
)
from src.storage import TrafficRepository


def _sumo_available() -> bool:
    try:
        path = sumolib.checkBinary("sumo")
        return bool(path)
    except (FileNotFoundError, OSError, SystemExit):
        return False


pytestmark = pytest.mark.skipif(
    not _sumo_available(),
    reason="Eclipse SUMO binary not found in environment.",
)


def test_real_sumo_runs_all_three_scenarios_into_isolated_db(tmp_path: Path) -> None:
    real_db_path = tmp_path / "hydra_traffic.db"
    sim_db_path = tmp_path / "hydra_simulation.db"
    real_repo = TrafficRepository(db_path=real_db_path)
    sim_repo = SimulationRepository(db_path=sim_db_path, real_db_path=real_db_path)

    assert list_scenarios() == ("normal_hour", "peak_hour", "heavy_congestion")

    results = {}
    for name in ("normal_hour", "peak_hour", "heavy_congestion"):
        results[name] = run_scenario(
            scenario_name=name,
            duration_sec=120.0,
            repository=sim_repo,
            use_gui=False,
        )

    # Distinct sessions and 12 x 10s windows per scenario
    session_ids = {r.session_id for r in results.values()}
    assert len(session_ids) == 3
    for name, res in results.items():
        assert res.observations_written == 12
        rows = sim_repo.get_observations(session_id=res.session_id)
        assert len(rows) == 12
        assert all(row.source_type == SUMO_SOURCE_TYPE for row in rows)
        assert all(row.is_live is False for row in rows)
        assert all(row.is_simulated is True for row in rows)
        assert sum(row.total_vehicles for row in rows) > 0, f"{name} had zero vehicles"

    # Verify all 5 Indian vehicle types are recognized across the simulated network
    all_rows = sim_repo.get_observations()
    assert sum(r.car_count for r in all_rows) > 0
    assert sum(r.two_wheeler_count for r in all_rows) > 0
    assert sum(r.auto_rickshaw_count for r in all_rows) > 0
    assert sum(r.bus_count for r in all_rows) > 0
    assert sum(r.truck_count for r in all_rows) > 0

    # Verify congestion progression: heavy_congestion > normal_hour on active/halting load
    normal_mean_active = sum(w.mean_active_vehicles for w in results["normal_hour"].windows) / 12.0
    heavy_mean_active = sum(w.mean_active_vehicles for w in results["heavy_congestion"].windows) / 12.0
    normal_halting = sum(w.halting_vehicles for w in results["normal_hour"].windows) / 12.0
    heavy_halting = sum(w.halting_vehicles for w in results["heavy_congestion"].windows) / 12.0

    assert heavy_mean_active > normal_mean_active
    assert heavy_halting > normal_halting

    # Real traffic database must stay untouched
    assert real_repo.count_observations() == 0


def test_unknown_scenario_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario_config("midnight_ghost_town")
