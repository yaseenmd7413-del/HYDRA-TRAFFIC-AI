"""Simulation runner that persists SUMO 10s metrics into hydra_simulation.db."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import config
from src.simulation.models import (
    SUMO_SOURCE_TYPE,
    SimulatedTrafficObservation,
    SimulationWindowMetrics,
)
from src.simulation.storage import SimulationRepository
from src.simulation.sumo_source import SUMOTrafficSource


@dataclass(frozen=True, slots=True)
class SimulationRunResult:
    """Summary returned after running a SUMO simulation into hydra_simulation.db."""

    session_id: str
    scenario_name: str
    db_path: Path
    windows: list[SimulationWindowMetrics]
    observations_written: int


def window_to_simulated_observation(
    metrics: SimulationWindowMetrics,
    source: SUMOTrafficSource,
    session_id: str,
) -> SimulatedTrafficObservation:
    """Convert one SimulationWindowMetrics object into a simulated SQLite record."""
    return SimulatedTrafficObservation(
        source_id=source.source_id,
        source_type=SUMO_SOURCE_TYPE,
        video_id=f"sumo:{source.scenario_name}",
        session_id=session_id,
        is_live=False,
        is_simulated=True,
        video_timestamp_sec=metrics.window_start_sec,
        total_vehicles=metrics.newly_counted_vehicles,
        car_count=metrics.car_count,
        two_wheeler_count=metrics.two_wheeler_count,
        auto_rickshaw_count=metrics.auto_rickshaw_count,
        bus_count=metrics.bus_count,
        truck_count=metrics.truck_count,
        other_count=metrics.other_count,
        mean_active_vehicles=metrics.mean_active_vehicles,
        mean_speed_mps=metrics.mean_speed_mps,
        halting_vehicles=metrics.halting_vehicles,
        pcu_load=metrics.pcu_load,
        flow_rate_per_min=metrics.flow_rate_per_min,
        density_score=metrics.density_score,
        queue_estimate=metrics.queue_estimate,
        congestion_level=metrics.congestion_level,
        roi_id=metrics.monitored_region_id,
    )


def run_simulation_to_db(
    source: SUMOTrafficSource,
    repository: SimulationRepository | None = None,
    max_sim_time_sec: float | None = None,
) -> SimulationRunResult:
    """Stream SUMO TraCI windows into the isolated simulation SQLite database."""
    sim_repo = repository or SimulationRepository(db_path=config.SIMULATION_DB_PATH)
    session = sim_repo.start_session(
        source_id=source.source_id,
        scenario_name=source.scenario_name,
        config_path=str(source.sumocfg_path),
        step_length_sec=source.step_length_sec,
        window_duration_sec=source.window_duration_sec,
    )

    windows: list[SimulationWindowMetrics] = []
    try:
        for metrics in source.iter_windows(max_sim_time_sec=max_sim_time_sec):
            obs = window_to_simulated_observation(
                metrics=metrics,
                source=source,
                session_id=session.session_id,
            )
            sim_repo.insert_observation(obs)
            windows.append(metrics)
        sim_repo.end_session(session.session_id, status="completed")
    except Exception as exc:
        sim_repo.end_session(
            session.session_id,
            status="failed",
            notes=f"SUMO simulation failed: {type(exc).__name__}: {exc}",
        )
        raise

    return SimulationRunResult(
        session_id=session.session_id,
        scenario_name=source.scenario_name,
        db_path=sim_repo.db_path,
        windows=windows,
        observations_written=len(windows),
    )
