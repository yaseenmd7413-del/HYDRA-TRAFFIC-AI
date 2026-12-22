"""FastAPI application factory and Stage 1F recorded-video & simulation routes for HYDRA."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import config
from src.api.coordination import HeavyJobCoordinator
from src.api.schemas import (
    HealthResponse,
    OverviewResponse,
    RawVideoFilesResponse,
    RecordedSessionObservationsResponse,
    RecordedSessionsResponse,
    RecordedTrafficSummaryResponse,
    ScenariosResponse,
    SessionObservationsResponse,
    SessionsResponse,
    SimulationJobStatusResponse,
    SimulationStartRequest,
    TrafficSummaryResponse,
    VideoJobStatusResponse,
    VideoProcessStartRequest,
)
from src.api.service import ApiPathsConfig, HydraReadOnlyService, SessionNotFoundError
from src.api.simulation_manager import (
    SimulationConflictError,
    SimulationExecutionManager,
)
from src.api.video_manager import (
    InvalidVideoFilenameError,
    VideoConflictError,
    VideoDbIsolationError,
    VideoFileNotFoundError,
    VideoProcessingManager,
)
from src.detection.detector import YOLOVehicleDetector
from src.ingestion.base import VideoSourceConnectionError
from src.simulation.models import SimulationProvenanceError
from src.simulation.sumo_source import SUMOTrafficSource

logger = logging.getLogger("hydra.api")


def _resolve_cors_origins(override: list[str] | None = None) -> list[str]:
    if override is not None:
        return override
    raw = os.environ.get("HYDRA_CORS_ORIGINS")
    if raw:
        parsed = [item.strip() for item in raw.split(",") if item.strip()]
        if parsed:
            return parsed
    return list(config.DEFAULT_CORS_ORIGINS)


def _resolve_paths(override: ApiPathsConfig | None = None) -> ApiPathsConfig:
    if override is not None:
        return override
    sim_env = os.environ.get("HYDRA_SIMULATION_DB_PATH")
    real_env = os.environ.get("HYDRA_DB_PATH")
    raw_env = os.environ.get("HYDRA_RAW_DATA_DIR")
    weights_env = os.environ.get("HYDRA_YOLO_WEIGHTS_PATH")
    return ApiPathsConfig(
        simulation_db_path=Path(sim_env) if sim_env else config.SIMULATION_DB_PATH,
        real_db_path=Path(real_env) if real_env else config.DB_PATH,
        raw_data_dir=Path(raw_env) if raw_env else config.RAW_DATA_DIR,
        yolo_weights_path=Path(weights_env) if weights_env else config.YOLO_WEIGHTS_PATH,
    )


def create_app(
    paths: ApiPathsConfig | None = None,
    cors_origins: list[str] | None = None,
    sim_source_factory: Callable[..., SUMOTrafficSource] | None = None,
    video_detector_factory: Callable[[Path, float], YOLOVehicleDetector] | None = None,
) -> FastAPI:
    """Create the HYDRA Stage 1F FastAPI application."""
    resolved_paths = _resolve_paths(paths)
    service = HydraReadOnlyService(paths=resolved_paths)
    coordinator = HeavyJobCoordinator()
    sim_manager = SimulationExecutionManager(
        paths=resolved_paths,
        source_factory=sim_source_factory,
        coordinator=coordinator,
    )
    video_manager = VideoProcessingManager(
        paths=resolved_paths,
        detector_factory=video_detector_factory,
        coordinator=coordinator,
    )
    origins = _resolve_cors_origins(cors_origins)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            sim_manager.shutdown(timeout_sec=5.0)
            video_manager.shutdown(timeout_sec=5.0)

    fastapi_app = FastAPI(
        title=config.PROJECT_NAME,
        version=config.APP_VERSION,
        description=(
            "Traffic monitoring, provenance inspection, interactive SUMO simulation, and "
            "CPU recorded-video processing API for HYDRA Stage 1F."
        ),
        lifespan=_lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    fastapi_app.state.hydra_service = service
    fastapi_app.state.simulation_manager = sim_manager
    fastapi_app.state.video_manager = video_manager
    fastapi_app.state.job_coordinator = coordinator

    @fastapi_app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def get_health() -> HealthResponse:
        """Return application health, read-only database status, and artifact flags."""
        logger.debug("Health check requested")
        return service.get_health()

    @fastapi_app.get("/api/overview", response_model=OverviewResponse, tags=["Overview"])
    def get_overview() -> OverviewResponse:
        """Return high-level data source availability and summary telemetry."""
        return service.get_overview()

    @fastapi_app.get(
        "/api/simulations/scenarios",
        response_model=ScenariosResponse,
        tags=["Simulations"],
    )
    def get_simulation_scenarios() -> ScenariosResponse:
        """Return registered virtual Indian intersection SUMO scenarios."""
        return service.get_scenarios()

    @fastapi_app.get(
        "/api/simulations/sessions",
        response_model=SessionsResponse,
        tags=["Simulations"],
    )
    def get_simulation_sessions(
        scenario_name: str | None = Query(default=None, max_length=64),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> SessionsResponse:
        """Return stored SUMO simulation sessions ordered newest-first."""
        return service.get_sessions(scenario_name=scenario_name, limit=limit)

    @fastapi_app.get(
        "/api/simulations/status",
        response_model=SimulationJobStatusResponse,
        tags=["Simulations"],
    )
    def get_simulation_status() -> SimulationJobStatusResponse:
        """Return current or most recent interactive SUMO worker status."""
        return sim_manager.get_status()

    @fastapi_app.post(
        "/api/simulations/start",
        response_model=SimulationJobStatusResponse,
        status_code=202,
        tags=["Simulations"],
    )
    def start_simulation(request: SimulationStartRequest) -> SimulationJobStatusResponse:
        """Start one headless SUMO simulation in a background worker thread."""
        try:
            return sim_manager.start(request)
        except SimulationConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except SimulationProvenanceError as exc:
            raise HTTPException(
                status_code=400,
                detail="Target database rejected by simulation provenance safeguards.",
            ) from exc

    @fastapi_app.post(
        "/api/simulations/stop",
        response_model=SimulationJobStatusResponse,
        tags=["Simulations"],
    )
    def stop_simulation() -> SimulationJobStatusResponse:
        """Request graceful stop for the currently active SUMO simulation."""
        try:
            return sim_manager.stop()
        except SimulationConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @fastapi_app.get(
        "/api/simulations/sessions/{session_id}/observations",
        response_model=SessionObservationsResponse,
        tags=["Simulations"],
    )
    def get_session_observations(
        session_id: str,
        limit: int = Query(default=500, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ) -> SessionObservationsResponse:
        """Return chronological 10s simulation observations for a single session."""
        try:
            return service.get_session_observations(
                session_id=session_id,
                limit=limit,
                offset=offset,
            )
        except SessionNotFoundError as exc:
            logger.info("Unknown simulation session requested: %s", session_id)
            raise HTTPException(status_code=404, detail="Simulation session not found.") from exc

    @fastapi_app.get(
        "/api/traffic/summary",
        response_model=TrafficSummaryResponse,
        tags=["Analytics"],
    )
    def get_traffic_summary(
        scenario_name: str | None = Query(default=None, max_length=64),
        session_id: str | None = Query(default=None, max_length=64),
        limit_series: int = Query(default=500, ge=1, le=2000),
    ) -> TrafficSummaryResponse:
        """Return aggregated SUMO simulated traffic summary and chart series."""
        return service.get_traffic_summary(
            scenario_name=scenario_name,
            session_id=session_id,
            limit_series=limit_series,
            include_time_series=True,
        )

    @fastapi_app.get(
        "/api/videos/files",
        response_model=RawVideoFilesResponse,
        tags=["Recorded Videos"],
    )
    def list_raw_videos() -> RawVideoFilesResponse:
        """List .mp4 files available in data/raw/ safely without exposing OS paths."""
        return video_manager.list_raw_videos()

    @fastapi_app.get(
        "/api/videos/status",
        response_model=VideoJobStatusResponse,
        tags=["Recorded Videos"],
    )
    def get_video_processing_status() -> VideoJobStatusResponse:
        """Return current or most recent recorded-video CPU worker status."""
        return video_manager.get_status()

    @fastapi_app.post(
        "/api/videos/process",
        response_model=VideoJobStatusResponse,
        status_code=202,
        tags=["Recorded Videos"],
    )
    def start_video_processing(request: VideoProcessStartRequest) -> VideoJobStatusResponse:
        """Start background CPU detection/tracking/analytics for one .mp4 in data/raw/."""
        try:
            return video_manager.start(request)
        except InvalidVideoFilenameError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VideoFileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except VideoConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except VideoDbIsolationError as exc:
            raise HTTPException(
                status_code=400,
                detail="Target database rejected by recorded-video isolation safeguards.",
            ) from exc
        except VideoSourceConnectionError as exc:
            raise HTTPException(
                status_code=422,
                detail="Selected recorded video could not be opened for decoding.",
            ) from exc

    @fastapi_app.post(
        "/api/videos/stop",
        response_model=VideoJobStatusResponse,
        tags=["Recorded Videos"],
    )
    def stop_video_processing() -> VideoJobStatusResponse:
        """Request graceful cancellation of the active recorded-video worker."""
        try:
            return video_manager.stop()
        except VideoConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @fastapi_app.get(
        "/api/videos/sessions",
        response_model=RecordedSessionsResponse,
        tags=["Recorded Videos"],
    )
    def get_recorded_video_sessions(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> RecordedSessionsResponse:
        """Return stored recorded-video sessions from hydra_traffic.db."""
        return service.get_recorded_sessions(limit=limit)

    @fastapi_app.get(
        "/api/videos/sessions/{session_id}/observations",
        response_model=RecordedSessionObservationsResponse,
        tags=["Recorded Videos"],
    )
    def get_recorded_session_observations(
        session_id: str,
        limit: int = Query(default=500, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ) -> RecordedSessionObservationsResponse:
        """Return chronological recorded-video window observations for a session."""
        try:
            return service.get_recorded_session_observations(
                session_id=session_id,
                limit=limit,
                offset=offset,
            )
        except SessionNotFoundError as exc:
            logger.info("Unknown recorded video session requested: %s", session_id)
            raise HTTPException(status_code=404, detail="Recorded video session not found.") from exc

    @fastapi_app.get(
        "/api/videos/summary",
        response_model=RecordedTrafficSummaryResponse,
        tags=["Recorded Videos"],
    )
    def get_recorded_video_summary(
        session_id: str | None = Query(default=None, max_length=64),
        limit_series: int = Query(default=500, ge=1, le=2000),
    ) -> RecordedTrafficSummaryResponse:
        """Return aggregated recorded-video metrics strictly from hydra_traffic.db."""
        return service.get_recorded_traffic_summary(
            session_id=session_id,
            limit_series=limit_series,
        )

    return fastapi_app


app = create_app()
