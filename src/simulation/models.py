"""Data models and provenance validation for HYDRA virtual SUMO simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import config

SUMO_SOURCE_TYPE = config.SOURCE_TYPE_SUMO_SIMULATION
SUPPORTED_SIMULATED_CLASSES: tuple[str, ...] = (
    "car",
    "motorcycle",
    "auto_rickshaw",
    "bus",
    "truck",
)


class SimulationError(Exception):
    """Base exception for HYDRA SUMO simulation failures."""


class SimulationProvenanceError(SimulationError, ValueError):
    """Raised when simulation provenance invariants are violated."""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def validate_simulation_provenance(
    source_id: str,
    source_type: str,
    is_live: bool,
    is_simulated: bool,
) -> None:
    """Enforce strict simulation provenance: simulated, non-live, sumo_simulation."""
    if not source_id or not source_id.strip():
        raise SimulationProvenanceError("source_id must be a non-empty string.")
    if source_type != SUMO_SOURCE_TYPE:
        raise SimulationProvenanceError(
            f"Simulation records must set source_type={SUMO_SOURCE_TYPE!r}, got {source_type!r}."
        )
    if is_live:
        raise SimulationProvenanceError(
            "Simulated observations must never be labeled is_live=True."
        )
    if not is_simulated:
        raise SimulationProvenanceError(
            "Simulated observations must always set is_simulated=True."
        )


@dataclass(slots=True)
class SimulationSession:
    """Metadata describing one Eclipse SUMO + TraCI simulation run."""

    session_id: str
    source_id: str
    scenario_name: str
    source_type: str = SUMO_SOURCE_TYPE
    is_live: bool = False
    is_simulated: bool = True
    config_path: str | None = None
    step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC
    window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC
    started_at: str = field(default_factory=utc_now_iso)
    ended_at: str | None = None
    status: str = "active"
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id or not self.session_id.strip():
            raise SimulationProvenanceError("session_id must be non-empty.")
        if not self.scenario_name or not self.scenario_name.strip():
            raise SimulationProvenanceError("scenario_name must be non-empty.")
        validate_simulation_provenance(
            source_id=self.source_id,
            source_type=self.source_type,
            is_live=self.is_live,
            is_simulated=self.is_simulated,
        )


@dataclass(frozen=True, slots=True)
class SimulationWindowMetrics:
    """Aggregated 10-second SUMO simulation metrics (explicitly from TraCI, not YOLO)."""

    window_start_sec: float
    window_end_sec: float
    window_duration_sec: float
    steps_sampled: int
    newly_counted_vehicles: int
    car_count: int
    two_wheeler_count: int
    auto_rickshaw_count: int
    bus_count: int
    truck_count: int
    other_count: int
    flow_rate_per_min: float
    mean_active_vehicles: float
    peak_active_vehicles: int
    mean_speed_mps: float
    halting_vehicles: float
    queue_estimate: float
    pcu_load: float
    density_score: float
    congestion_level: str
    monitored_region_id: str


@dataclass(slots=True)
class SimulatedTrafficObservation:
    """
    Single simulated time-window observation stored in hydra_simulation.db.

    Implements the standard observation fields expected by Stage 1C dataset
    builders when explicitly querying simulation data, while preserving strict
    simulated provenance flags.
    """

    source_id: str
    session_id: str
    video_timestamp_sec: float
    source_type: str = SUMO_SOURCE_TYPE
    video_id: str | None = None
    is_live: bool = False
    is_simulated: bool = True
    processing_timestamp: str = field(default_factory=utc_now_iso)
    total_vehicles: int = 0
    car_count: int = 0
    two_wheeler_count: int = 0
    bus_count: int = 0
    truck_count: int = 0
    auto_rickshaw_count: int = 0
    other_count: int = 0
    mean_active_vehicles: float = 0.0
    mean_speed_mps: float = 0.0
    halting_vehicles: float = 0.0
    pcu_load: float = 0.0
    flow_rate_per_min: float = 0.0
    density_score: float = 0.0
    queue_estimate: float = 0.0
    congestion_level: str = "low"
    roi_id: str | None = None
    id: int | None = None

    def __post_init__(self) -> None:
        if not self.session_id or not self.session_id.strip():
            raise SimulationProvenanceError("session_id must be non-empty.")
        if self.video_timestamp_sec < 0.0:
            raise SimulationProvenanceError("video_timestamp_sec must be >= 0.")
        validate_simulation_provenance(
            source_id=self.source_id,
            source_type=self.source_type,
            is_live=self.is_live,
            is_simulated=self.is_simulated,
        )
