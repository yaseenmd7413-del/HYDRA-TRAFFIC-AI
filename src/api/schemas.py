"""Pydantic response schemas for HYDRA Stage 1E.1 FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

import config


class DatabaseStatusItem(BaseModel):
    """Availability and aggregate counts for a single SQLite store (no file paths exposed)."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    readable: bool
    session_count: int = 0
    observation_count: int = 0


class RealDatabaseStatusItem(BaseModel):
    """Availability for hydra_traffic.db split strictly into recorded vs live counts."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    readable: bool
    session_count: int = 0
    recorded_observation_count: int = 0
    live_observation_count: int = 0


class ExperimentDatabasesStatus(BaseModel):
    """Read-only availability check for Stage 1D Milestone 4.3/4.4 experiment DBs."""

    model_config = ConfigDict(extra="forbid")

    window_experiment_available: bool
    dual_timescale_available: bool
    included_in_main_analytics: bool = False


class PredictionArtifactsStatus(BaseModel):
    """Availability of trained Stage 1C model artifacts."""

    model_config = ConfigDict(extra="forbid")

    model_available: bool
    metadata_available: bool


class HealthDatabasesSummary(BaseModel):
    """Grouped database availability returned by GET /api/health."""

    model_config = ConfigDict(extra="forbid")

    simulation_db: DatabaseStatusItem
    real_traffic_db: RealDatabaseStatusItem
    experiment_dbs: ExperimentDatabasesStatus


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    model_config = ConfigDict(extra="forbid")

    app_name: str
    app_version: str
    status: str
    mode: str = "read_only"
    databases: HealthDatabasesSummary
    prediction_artifacts: PredictionArtifactsStatus


class DataSourceInfo(BaseModel):
    """Provenance and availability status for a distinct HYDRA traffic source."""

    model_config = ConfigDict(extra="forbid")

    source_key: str
    label: str
    source_type: str
    available: bool
    is_live: bool
    is_simulated: bool
    session_count: int = 0
    observation_count: int = 0
    status_note: str


class LatestObservationRef(BaseModel):
    """Pointer to the most recent observation across known non-experiment stores."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    source_type: str | None = None
    is_live: bool | None = None
    is_simulated: bool | None = None
    session_id: str | None = None
    scenario_name: str | None = None
    sim_timestamp_sec: float | None = None
    video_timestamp_sec: float | None = None
    processing_timestamp: str | None = None


class CongestionCounts(BaseModel):
    """Observation counts grouped by congestion level."""

    model_config = ConfigDict(extra="forbid")

    low: int = 0
    medium: int = 0
    high: int = 0


class VehicleTypeTotals(BaseModel):
    """Vehicle counts summed across selected simulation windows."""

    model_config = ConfigDict(extra="forbid")

    car: int = 0
    motorcycle: int = 0
    auto_rickshaw: int = 0
    bus: int = 0
    truck: int = 0
    other: int = 0


class OverviewResponse(BaseModel):
    """Response model for GET /api/overview."""

    model_config = ConfigDict(extra="forbid")

    data_sources: list[DataSourceInfo]
    total_simulation_sessions: int
    total_simulation_observations: int
    total_recorded_observations: int
    total_live_observations: int
    latest_observation: LatestObservationRef
    available_scenarios: list[str]
    data_source_availability: dict[str, bool]
    simulation_overview_metrics: TrafficSummaryMetrics | None = None
    prediction_artifacts: PredictionArtifactsStatus
    prediction_status_note: str
    experiment_dbs: ExperimentDatabasesStatus


class SimulationScenarioInfo(BaseModel):
    """Metadata and stored counts for one SUMO intersection scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    description: str
    target_vehicles_per_hour: int
    default_duration_sec: float
    monitored_edges: list[str]
    session_count: int = 0
    observation_count: int = 0
    is_simulated: bool = True
    is_live: bool = False


class ScenariosResponse(BaseModel):
    """Response model for GET /api/simulations/scenarios."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "sumo_simulation"
    is_simulated: bool = True
    is_live: bool = False
    scenarios: list[SimulationScenarioInfo]


class SimulationSessionSummary(BaseModel):
    """Read-only summary of one stored simulation session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    source_id: str
    source_type: str
    scenario_name: str
    is_live: bool
    is_simulated: bool
    step_length_sec: float
    window_duration_sec: float
    started_at: str
    ended_at: str | None = None
    status: str
    notes: str | None = None
    observation_count: int = 0
    min_sim_timestamp_sec: float | None = None
    max_sim_timestamp_sec: float | None = None


class SessionsResponse(BaseModel):
    """Response model for GET /api/simulations/sessions."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "sumo_simulation"
    is_simulated: bool = True
    is_live: bool = False
    total_sessions: int
    sessions: list[SimulationSessionSummary]


class SimulationObservationItem(BaseModel):
    """Single 10s simulation observation row from simulated_traffic_observations."""

    model_config = ConfigDict(extra="forbid")

    id: int
    session_id: str
    source_id: str
    source_type: str
    video_id: str | None = None
    is_live: bool
    is_simulated: bool
    sim_timestamp_sec: float
    processing_timestamp: str
    total_vehicles: int
    car_count: int
    two_wheeler_count: int
    auto_rickshaw_count: int
    bus_count: int
    truck_count: int
    other_count: int
    mean_active_vehicles: float
    mean_speed_mps: float
    halting_vehicles: float
    pcu_load: float
    flow_rate_per_min: float
    density_score: float
    queue_estimate: float
    congestion_level: str
    roi_id: str | None = None


class SessionObservationsResponse(BaseModel):
    """Response model for GET /api/simulations/sessions/{session_id}/observations."""

    model_config = ConfigDict(extra="forbid")

    session: SimulationSessionSummary
    total_observations: int
    returned_count: int
    offset: int
    limit: int
    observations: list[SimulationObservationItem]


class TrafficTimeSeriesPoint(BaseModel):
    """Time-ordered observation point for Traffic Analytics charts."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    scenario_name: str
    sim_timestamp_sec: float
    flow_rate_per_min: float
    mean_active_vehicles: float
    mean_speed_mps: float
    halting_vehicles: float
    pcu_load: float
    density_score: float
    queue_estimate: float
    congestion_level: str


class ScenarioTrafficBreakdown(BaseModel):
    """Aggregated simulation statistics grouped by scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    session_count: int
    observation_count: int
    total_counted_vehicles: int
    mean_flow_rate_per_min: float
    mean_speed_mps: float
    mean_halting_vehicles: float
    congestion_distribution: CongestionCounts


class TrafficSummaryMetrics(BaseModel):
    """Aggregated traffic metrics computed strictly within simulated observations."""

    model_config = ConfigDict(extra="forbid")

    session_count: int
    observation_count: int
    total_counted_vehicles: int
    mean_flow_rate_per_min: float
    max_flow_rate_per_min: float
    mean_active_vehicles: float
    mean_speed_mps: float
    min_speed_mps: float
    max_speed_mps: float
    mean_halting_vehicles: float
    mean_pcu_load: float
    mean_density_score: float
    mean_queue_estimate: float
    vehicle_type_totals: VehicleTypeTotals
    congestion_distribution: CongestionCounts


class TrafficSummaryResponse(BaseModel):
    """Response model for GET /api/traffic/summary."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "sumo_simulation"
    source_label: str = "SUMO Virtual Simulation (Non-Live Simulated Data)"
    is_simulated: bool = True
    is_live: bool = False
    has_data: bool
    scenario_filter: str | None = None
    session_filter: str | None = None
    summary: TrafficSummaryMetrics
    scenario_breakdown: list[ScenarioTrafficBreakdown] = Field(default_factory=list)
    time_series: list[TrafficTimeSeriesPoint] = Field(default_factory=list)


class SimulationStartRequest(BaseModel):
    """Request body for POST /api/simulations/start."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: Literal["normal_hour", "peak_hour", "heavy_congestion"]
    duration_sec: float = Field(
        default=config.DEFAULT_INTERACTIVE_SIMULATION_DURATION_SEC,
        ge=config.MIN_INTERACTIVE_SIMULATION_DURATION_SEC,
        le=config.MAX_INTERACTIVE_SIMULATION_DURATION_SEC,
    )
    seed: int | None = Field(default=None, ge=0, le=1_000_000)


class SimulationJobStatusResponse(BaseModel):
    """Non-blocking status snapshot for the background SUMO simulation worker."""

    model_config = ConfigDict(extra="forbid")

    state: Literal[
        "idle",
        "starting",
        "running",
        "stopping",
        "completed",
        "stopped",
        "failed",
    ]
    active: bool
    session_id: str | None = None
    scenario_name: str | None = None
    duration_sec: float | None = None
    seed: int | None = None
    elapsed_sim_sec: float = 0.0
    windows_written: int = 0
    progress_pct: float = 0.0
    started_at: str | None = None
    ended_at: str | None = None
    error_message: str | None = None
    source_type: str = "sumo_simulation"
    is_simulated: bool = True
    is_live: bool = False


class RawVideoFileInfo(BaseModel):
    """Safe metadata for one .mp4 file in data/raw/ (never leaks full host path)."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    file_size_mb: float
    video_id: str | None = None
    fps: float | None = None
    frame_count: int | None = None
    duration_sec_estimate: float | None = None
    width: int | None = None
    height: int | None = None
    readable: bool
    already_processed: bool = False
    status_note: str | None = None


class RawVideoFilesResponse(BaseModel):
    """Response model for GET /api/videos/files."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "recorded_dataset"
    is_simulated: bool = False
    is_live: bool = False
    allowed_extensions: list[str]
    total_files: int
    files: list[RawVideoFileInfo]


class VideoProcessStartRequest(BaseModel):
    """Request body for POST /api/videos/process."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    frame_stride: int = Field(
        default=config.DEFAULT_VIDEO_FRAME_STRIDE,
        ge=config.MIN_VIDEO_FRAME_STRIDE,
        le=config.MAX_VIDEO_FRAME_STRIDE,
    )
    window_duration_sec: float = Field(
        default=config.DEFAULT_WINDOW_SECONDS,
        ge=config.MIN_VIDEO_WINDOW_SECONDS,
        le=config.MAX_VIDEO_WINDOW_SECONDS,
    )
    confidence_threshold: float = Field(
        default=config.DEFAULT_CONFIDENCE_THRESHOLD,
        ge=config.MIN_VIDEO_CONFIDENCE_THRESHOLD,
        le=config.MAX_VIDEO_CONFIDENCE_THRESHOLD,
    )
    replace_existing: bool = False
    max_frames: int | None = Field(
        default=config.DEFAULT_MAX_VIDEO_FRAMES,
        ge=1,
        le=config.MAX_CONFIGURABLE_VIDEO_FRAMES,
    )


class VideoJobStatusResponse(BaseModel):
    """Non-blocking status snapshot for the background recorded-video worker."""

    model_config = ConfigDict(extra="forbid")

    state: Literal[
        "idle",
        "starting",
        "running",
        "stopping",
        "completed",
        "stopped",
        "failed",
    ]
    active: bool
    filename: str | None = None
    session_id: str | None = None
    video_id: str | None = None
    frame_stride: int = config.DEFAULT_VIDEO_FRAME_STRIDE
    window_duration_sec: float = config.DEFAULT_WINDOW_SECONDS
    confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD
    replace_existing: bool = False
    max_frames: int | None = None
    frames_sampled: int = 0
    estimated_total_samples: int | None = None
    elapsed_video_sec: float = 0.0
    windows_written: int = 0
    total_counted_vehicles: int = 0
    progress_pct: float | None = None
    effective_processing_fps: float = 0.0
    mean_inference_ms: float = 0.0
    peak_rss_mb: float = 0.0
    started_at: str | None = None
    ended_at: str | None = None
    error_message: str | None = None
    source_type: str = "recorded_dataset"
    is_simulated: bool = False
    is_live: bool = False
    speed_available: bool = False
    auto_rickshaw_supported: bool = False
    limitations: str = (
        "Physical vehicle speed is unavailable on uncalibrated video. "
        "Pretrained COCO YOLO11n does not detect auto-rickshaws."
    )


class RecordedSessionSummary(BaseModel):
    """Read-only summary of one recorded-video session from hydra_traffic.db."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    source_id: str
    source_type: str
    video_id: str | None = None
    filename: str | None = None
    is_live: bool
    is_simulated: bool = False
    started_at: str
    ended_at: str | None = None
    status: str
    notes: str | None = None
    observation_count: int = 0
    total_counted_vehicles: int = 0
    min_video_timestamp_sec: float | None = None
    max_video_timestamp_sec: float | None = None


class RecordedSessionsResponse(BaseModel):
    """Response model for GET /api/videos/sessions."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "recorded_dataset"
    is_simulated: bool = False
    is_live: bool = False
    total_sessions: int
    sessions: list[RecordedSessionSummary]


class RecordedObservationItem(BaseModel):
    """Single window observation row from hydra_traffic.db."""

    model_config = ConfigDict(extra="forbid")

    id: int
    session_id: str
    source_id: str
    source_type: str
    video_id: str | None = None
    is_live: bool
    is_simulated: bool = False
    video_timestamp_sec: float
    processing_timestamp: str
    total_vehicles: int
    car_count: int
    two_wheeler_count: int
    bus_count: int
    truck_count: int
    auto_rickshaw_count: int | None = None
    pcu_load: float
    flow_rate_per_min: float
    density_score: float
    queue_estimate: float | None = None
    congestion_level: str
    roi_id: str | None = None


class RecordedSessionObservationsResponse(BaseModel):
    """Response model for GET /api/videos/sessions/{session_id}/observations."""

    model_config = ConfigDict(extra="forbid")

    session: RecordedSessionSummary
    total_observations: int
    returned_count: int
    offset: int
    limit: int
    speed_available: bool = False
    auto_rickshaw_supported: bool = False
    limitations: str
    observations: list[RecordedObservationItem]


class RecordedVehicleTypeTotals(BaseModel):
    """Vehicle counts summed across recorded-video windows (COCO classes only)."""

    model_config = ConfigDict(extra="forbid")

    car: int = 0
    motorcycle: int = 0
    bus: int = 0
    truck: int = 0
    auto_rickshaw: int | None = None


class RecordedTimeSeriesPoint(BaseModel):
    """Time-ordered recorded-video observation point for charts."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    video_id: str | None = None
    video_timestamp_sec: float
    flow_rate_per_min: float
    total_vehicles: int
    pcu_load: float
    density_score: float
    queue_estimate: float | None = None
    congestion_level: str


class RecordedSummaryMetrics(BaseModel):
    """Aggregated traffic metrics computed strictly from recorded_dataset rows."""

    model_config = ConfigDict(extra="forbid")

    session_count: int
    observation_count: int
    total_counted_vehicles: int
    mean_flow_rate_per_min: float
    max_flow_rate_per_min: float
    mean_pcu_load: float
    mean_density_score: float
    mean_queue_estimate: float | None = None
    vehicle_type_totals: RecordedVehicleTypeTotals
    congestion_distribution: CongestionCounts


class RecordedTrafficSummaryResponse(BaseModel):
    """Response model for GET /api/videos/summary."""

    model_config = ConfigDict(extra="forbid")

    source_type: str = "recorded_dataset"
    source_label: str = "Recorded Traffic Video (COCO YOLO11n CPU, Non-Live)"
    is_simulated: bool = False
    is_live: bool = False
    has_data: bool
    session_filter: str | None = None
    speed_available: bool = False
    auto_rickshaw_supported: bool = False
    limitations: str
    summary: RecordedSummaryMetrics
    time_series: list[RecordedTimeSeriesPoint] = Field(default_factory=list)


OverviewResponse.model_rebuild()
