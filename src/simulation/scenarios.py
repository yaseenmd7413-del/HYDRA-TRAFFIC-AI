"""Preconfigured virtual Indian 4-way intersection scenarios for HYDRA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import config
from src.simulation.runner import SimulationRunResult, run_simulation_to_db
from src.simulation.storage import SimulationRepository
from src.simulation.sumo_source import SUMOTrafficSource


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for one virtual Indian 4-way intersection scenario."""

    name: str
    description: str
    sumocfg_path: Path
    source_id: str
    total_vehs_per_hour: int
    default_duration_sec: float = config.DEFAULT_SIMULATION_DURATION_SEC
    monitored_edges: tuple[str, ...] = config.DEFAULT_MONITORED_APPROACH_EDGES


_SCENARIOS_DIR = config.SIMULATION_DIR / "scenarios"

SCENARIO_REGISTRY: dict[str, ScenarioConfig] = {
    "normal_hour": ScenarioConfig(
        name="normal_hour",
        description=(
            "Multi-wave moderate traffic (400-1200 veh/h, E/W shift, 66s balanced signal plan)."
        ),
        sumocfg_path=_SCENARIOS_DIR / "normal_hour.sumocfg",
        source_id="sumo:indian_4way:normal_hour",
        total_vehs_per_hour=790,
    ),
    "peak_hour": ScenarioConfig(
        name="peak_hour",
        description=(
            "Multi-wave asymmetric commuter peak (720-2560 veh/h, N/S priority 82s signal plan)."
        ),
        sumocfg_path=_SCENARIOS_DIR / "peak_hour.sumocfg",
        source_id="sumo:indian_4way:peak_hour",
        total_vehs_per_hour=1710,
    ),
    "heavy_congestion": ScenarioConfig(
        name="heavy_congestion",
        description=(
            "Multi-wave saturation & discharge (600-4200 veh/h, 101s long signal cycle)."
        ),
        sumocfg_path=_SCENARIOS_DIR / "heavy_congestion.sumocfg",
        source_id="sumo:indian_4way:heavy_congestion",
        total_vehs_per_hour=2600,
    ),
}


def list_scenarios() -> tuple[str, ...]:
    """Return available SUMO scenario names."""
    return tuple(SCENARIO_REGISTRY.keys())


def get_scenario_config(scenario_name: str) -> ScenarioConfig:
    """Look up a registered SUMO scenario by name."""
    key = scenario_name.strip().lower()
    cfg = SCENARIO_REGISTRY.get(key)
    if cfg is None:
        supported = ", ".join(SCENARIO_REGISTRY)
        raise ValueError(f"Unknown scenario {scenario_name!r}. Expected one of: {supported}")
    return cfg


def create_scenario_source(
    scenario_name: str,
    use_gui: bool = False,
    step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
    window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
    monitored_edges: tuple[str, ...] | None = None,
) -> SUMOTrafficSource:
    """Instantiate a SUMOTrafficSource for the selected virtual intersection scenario."""
    cfg = get_scenario_config(scenario_name)
    return SUMOTrafficSource(
        sumocfg_path=cfg.sumocfg_path,
        source_id=cfg.source_id,
        scenario_name=cfg.name,
        use_gui=use_gui,
        step_length_sec=step_length_sec,
        window_duration_sec=window_duration_sec,
        monitored_edges=monitored_edges or cfg.monitored_edges,
    )


def run_scenario(
    scenario_name: str,
    duration_sec: float | None = None,
    repository: SimulationRepository | None = None,
    use_gui: bool = False,
    step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
    window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
) -> SimulationRunResult:
    """Execute one SUMO scenario and store 10-second windows in hydra_simulation.db."""
    cfg = get_scenario_config(scenario_name)
    resolved_duration = (
        float(duration_sec) if duration_sec is not None else cfg.default_duration_sec
    )
    source = create_scenario_source(
        scenario_name=cfg.name,
        use_gui=use_gui,
        step_length_sec=step_length_sec,
        window_duration_sec=window_duration_sec,
    )
    return run_simulation_to_db(
        source=source,
        repository=repository,
        max_sim_time_sec=resolved_duration,
    )
