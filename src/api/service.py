"""Read-only SQLite inspection and query service for HYDRA Stage 1E.1 API."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
from src.analytics.metrics import DEFAULT_LIMITATIONS
from src.api.schemas import (
    CongestionCounts,
    DatabaseStatusItem,
    DataSourceInfo,
    ExperimentDatabasesStatus,
    HealthDatabasesSummary,
    HealthResponse,
    LatestObservationRef,
    OverviewResponse,
    PredictionArtifactsStatus,
    RealDatabaseStatusItem,
    RecordedObservationItem,
    RecordedSessionObservationsResponse,
    RecordedSessionsResponse,
    RecordedSessionSummary,
    RecordedSummaryMetrics,
    RecordedTimeSeriesPoint,
    RecordedTrafficSummaryResponse,
    RecordedVehicleTypeTotals,
    ScenariosResponse,
    ScenarioTrafficBreakdown,
    SessionObservationsResponse,
    SessionsResponse,
    SimulationObservationItem,
    SimulationScenarioInfo,
    SimulationSessionSummary,
    TrafficSummaryMetrics,
    TrafficSummaryResponse,
    TrafficTimeSeriesPoint,
    VehicleTypeTotals,
)
from src.simulation.scenarios import SCENARIO_REGISTRY

logger = logging.getLogger(__name__)
_RECORDED_LIMITATIONS = " ".join(DEFAULT_LIMITATIONS)


class SessionNotFoundError(LookupError):
    """Raised when a requested simulation session_id does not exist."""


@dataclass(frozen=True, slots=True)
class ApiPathsConfig:
    """Filesystem locations checked read-only or managed by the API service."""

    simulation_db_path: Path = config.SIMULATION_DB_PATH
    real_db_path: Path = config.DB_PATH
    window_exp_db_path: Path = config.SIMULATION_WINDOW_EXP_DB_PATH
    dual_timescale_db_path: Path = config.SIMULATION_DUAL_TIMESCALE_DB_PATH
    model_artifact_path: Path = config.MODEL_ARTIFACT_PATH
    model_metadata_path: Path = config.MODEL_METADATA_PATH
    raw_data_dir: Path = config.RAW_DATA_DIR
    yolo_weights_path: Path = config.YOLO_WEIGHTS_PATH


@contextmanager
def _open_readonly_sqlite(db_path: Path) -> Iterator[sqlite3.Connection | None]:
    """Open an existing SQLite file strictly in read-only URI mode without creating files."""
    if not db_path.is_file():
        yield None
        return

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        yield conn
    except sqlite3.Error as exc:
        logger.warning("Read-only SQLite open failed: %s", type(exc).__name__)
        yield None
    finally:
        if conn is not None:
            conn.close()


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("PRAGMA table_list;").fetchall()
    return {
        str(row["name"])
        for row in rows
        if str(row["type"]).endswith("table") and not str(row["name"]).startswith("sqlite_")
    }


def _zero_summary_metrics() -> TrafficSummaryMetrics:
    return TrafficSummaryMetrics(
        session_count=0,
        observation_count=0,
        total_counted_vehicles=0,
        mean_flow_rate_per_min=0.0,
        max_flow_rate_per_min=0.0,
        mean_active_vehicles=0.0,
        mean_speed_mps=0.0,
        min_speed_mps=0.0,
        max_speed_mps=0.0,
        mean_halting_vehicles=0.0,
        mean_pcu_load=0.0,
        mean_density_score=0.0,
        mean_queue_estimate=0.0,
        vehicle_type_totals=VehicleTypeTotals(),
        congestion_distribution=CongestionCounts(),
    )


def _row_to_summary_metrics(row: sqlite3.Row, session_count: int) -> TrafficSummaryMetrics:
    obs_count = int(row["obs_count"] or 0)
    if obs_count == 0:
        empty = _zero_summary_metrics()
        return empty.model_copy(update={"session_count": session_count})
    return TrafficSummaryMetrics(
        session_count=session_count,
        observation_count=obs_count,
        total_counted_vehicles=int(row["total_counted"] or 0),
        mean_flow_rate_per_min=round(float(row["avg_flow"] or 0.0), 2),
        max_flow_rate_per_min=round(float(row["max_flow"] or 0.0), 2),
        mean_active_vehicles=round(float(row["avg_active"] or 0.0), 2),
        mean_speed_mps=round(float(row["avg_speed"] or 0.0), 2),
        min_speed_mps=round(float(row["min_speed"] or 0.0), 2),
        max_speed_mps=round(float(row["max_speed"] or 0.0), 2),
        mean_halting_vehicles=round(float(row["avg_halting"] or 0.0), 2),
        mean_pcu_load=round(float(row["avg_pcu"] or 0.0), 2),
        mean_density_score=round(float(row["avg_density"] or 0.0), 2),
        mean_queue_estimate=round(float(row["avg_queue"] or 0.0), 2),
        vehicle_type_totals=VehicleTypeTotals(
            car=int(row["cars"] or 0),
            motorcycle=int(row["motorcycles"] or 0),
            auto_rickshaw=int(row["auto_rickshaws"] or 0),
            bus=int(row["buses"] or 0),
            truck=int(row["trucks"] or 0),
            other=int(row["others"] or 0),
        ),
        congestion_distribution=CongestionCounts(
            low=int(row["low_count"] or 0),
            medium=int(row["medium_count"] or 0),
            high=int(row["high_count"] or 0),
        ),
    )


class HydraReadOnlyService:
    """Provides strictly read-only inspection across HYDRA SQLite databases."""

    def __init__(self, paths: ApiPathsConfig | None = None) -> None:
        self.paths = paths or ApiPathsConfig()

    def _inspect_simulation_db(self) -> DatabaseStatusItem:
        with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
            if conn is None:
                return DatabaseStatusItem(available=False, readable=False)
            try:
                tables = _existing_tables(conn)
                if not {"simulation_sessions", "simulated_traffic_observations"} <= tables:
                    return DatabaseStatusItem(available=True, readable=False)
                sess_cnt = int(conn.execute("SELECT COUNT(*) FROM simulation_sessions;").fetchone()[0])
                obs_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM simulated_traffic_observations;").fetchone()[0]
                )
                return DatabaseStatusItem(
                    available=True,
                    readable=True,
                    session_count=sess_cnt,
                    observation_count=obs_cnt,
                )
            except sqlite3.Error:
                return DatabaseStatusItem(available=True, readable=False)

    def _inspect_real_db(self) -> RealDatabaseStatusItem:
        with _open_readonly_sqlite(self.paths.real_db_path) as conn:
            if conn is None:
                return RealDatabaseStatusItem(available=False, readable=False)
            try:
                tables = _existing_tables(conn)
                if not {"processing_sessions", "traffic_observations"} <= tables:
                    return RealDatabaseStatusItem(available=True, readable=False)
                sess_cnt = int(conn.execute("SELECT COUNT(*) FROM processing_sessions;").fetchone()[0])
                rec_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM traffic_observations WHERE is_live = 0;"
                    ).fetchone()[0]
                )
                live_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM traffic_observations WHERE is_live = 1;"
                    ).fetchone()[0]
                )
                return RealDatabaseStatusItem(
                    available=True,
                    readable=True,
                    session_count=sess_cnt,
                    recorded_observation_count=rec_cnt,
                    live_observation_count=live_cnt,
                )
            except sqlite3.Error:
                return RealDatabaseStatusItem(available=True, readable=False)

    def _inspect_experiment_dbs(self) -> ExperimentDatabasesStatus:
        def _has_observations(path: Path) -> bool:
            with _open_readonly_sqlite(path) as conn:
                if conn is None:
                    return False
                try:
                    tables = _existing_tables(conn)
                    if "experiment_observations" not in tables:
                        return False
                    cnt = int(conn.execute("SELECT COUNT(*) FROM experiment_observations;").fetchone()[0])
                    return cnt > 0
                except sqlite3.Error:
                    return False

        return ExperimentDatabasesStatus(
            window_experiment_available=_has_observations(self.paths.window_exp_db_path),
            dual_timescale_available=_has_observations(self.paths.dual_timescale_db_path),
            included_in_main_analytics=False,
        )

    def _prediction_status(self) -> PredictionArtifactsStatus:
        return PredictionArtifactsStatus(
            model_available=self.paths.model_artifact_path.is_file(),
            metadata_available=self.paths.model_metadata_path.is_file(),
        )

    def get_health(self) -> HealthResponse:
        """Return backend health, read-only DB availability, and model artifact status."""
        sim_db = self._inspect_simulation_db()
        real_db = self._inspect_real_db()
        exp_dbs = self._inspect_experiment_dbs()
        pred_artifacts = self._prediction_status()

        return HealthResponse(
            app_name=config.PROJECT_NAME,
            app_version=config.APP_VERSION,
            status="ok",
            mode="read_only",
            databases=HealthDatabasesSummary(
                simulation_db=sim_db,
                real_traffic_db=real_db,
                experiment_dbs=exp_dbs,
            ),
            prediction_artifacts=pred_artifacts,
        )

    def get_overview(self) -> OverviewResponse:
        """Return overall HYDRA provenance, source availability, and simulation overview metrics."""
        sim_status = self._inspect_simulation_db()
        real_status = self._inspect_real_db()
        exp_dbs = self._inspect_experiment_dbs()
        pred_artifacts = self._prediction_status()

        latest_obs = LatestObservationRef(available=False)
        available_scenarios: list[str] = []
        sim_overview: TrafficSummaryMetrics | None = None

        if sim_status.readable and sim_status.observation_count > 0:
            summary_resp = self.get_traffic_summary(include_time_series=False)
            sim_overview = summary_resp.summary
            with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
                if conn is not None:
                    scen_rows = conn.execute(
                        "SELECT DISTINCT scenario_name FROM simulation_sessions ORDER BY scenario_name ASC;"
                    ).fetchall()
                    available_scenarios = [str(r["scenario_name"]) for r in scen_rows]

                    latest_row = conn.execute(
                        """
                        SELECT o.source_type, o.is_live, o.is_simulated, o.session_id,
                               o.sim_timestamp_sec, o.processing_timestamp, s.scenario_name
                        FROM simulated_traffic_observations o
                        JOIN simulation_sessions s ON s.session_id = o.session_id
                        ORDER BY o.processing_timestamp DESC, o.id DESC
                        LIMIT 1;
                        """
                    ).fetchone()
                    if latest_row is not None:
                        latest_obs = LatestObservationRef(
                            available=True,
                            source_type=str(latest_row["source_type"]),
                            is_live=bool(latest_row["is_live"]),
                            is_simulated=bool(latest_row["is_simulated"]),
                            session_id=str(latest_row["session_id"]),
                            scenario_name=str(latest_row["scenario_name"]),
                            sim_timestamp_sec=float(latest_row["sim_timestamp_sec"]),
                            processing_timestamp=str(latest_row["processing_timestamp"]),
                        )

        recorded_session_count = 0
        live_session_count = 0
        if real_status.readable:
            with _open_readonly_sqlite(self.paths.real_db_path) as conn:
                if conn is not None:
                    recorded_session_count = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM processing_sessions WHERE is_live = 0;"
                        ).fetchone()[0]
                    )
                    live_session_count = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM processing_sessions WHERE is_live = 1;"
                        ).fetchone()[0]
                    )
                    if not latest_obs.available and (
                        real_status.recorded_observation_count > 0
                        or real_status.live_observation_count > 0
                    ):
                        real_latest = conn.execute(
                            """
                            SELECT source_type, is_live, session_id, video_timestamp_sec, processing_timestamp
                            FROM traffic_observations
                            ORDER BY processing_timestamp DESC, id DESC
                            LIMIT 1;
                            """
                        ).fetchone()
                        if real_latest is not None:
                            latest_obs = LatestObservationRef(
                                available=True,
                                source_type=str(real_latest["source_type"]),
                                is_live=bool(real_latest["is_live"]),
                                is_simulated=False,
                                session_id=str(real_latest["session_id"]),
                                video_timestamp_sec=float(real_latest["video_timestamp_sec"]),
                                processing_timestamp=str(real_latest["processing_timestamp"]),
                            )

        data_sources = [
            DataSourceInfo(
                source_key="sumo_simulation",
                label="SUMO Virtual Simulation",
                source_type="sumo_simulation",
                available=sim_status.readable and sim_status.observation_count > 0,
                is_live=False,
                is_simulated=True,
                session_count=sim_status.session_count,
                observation_count=sim_status.observation_count,
                status_note=(
                    f"{sim_status.session_count} simulated sessions ({sim_status.observation_count} windows) ready."
                    if sim_status.readable and sim_status.observation_count > 0
                    else "No SUMO simulation observations found yet."
                ),
            ),
            DataSourceInfo(
                source_key="recorded_dataset",
                label="Recorded Traffic Video",
                source_type="recorded_dataset",
                available=real_status.readable and real_status.recorded_observation_count > 0,
                is_live=False,
                is_simulated=False,
                session_count=recorded_session_count,
                observation_count=real_status.recorded_observation_count,
                status_note=(
                    f"{real_status.recorded_observation_count} recorded-video observations stored."
                    if real_status.readable and real_status.recorded_observation_count > 0
                    else "No recorded traffic video observations processed yet."
                ),
            ),
            DataSourceInfo(
                source_key="live_camera",
                label="Live Camera Stream (Webcam / RTSP)",
                source_type="webcam_live / rtsp_live",
                available=real_status.readable and real_status.live_observation_count > 0,
                is_live=True,
                is_simulated=False,
                session_count=live_session_count,
                observation_count=real_status.live_observation_count,
                status_note=(
                    f"{real_status.live_observation_count} live-camera observations stored."
                    if real_status.readable and real_status.live_observation_count > 0
                    else "No live USB webcam or RTSP stream connected yet (Phase 2 hardware pending)."
                ),
            ),
        ]

        if pred_artifacts.model_available and pred_artifacts.metadata_available:
            pred_note = (
                "Production predictor artifact detected. Inference remains gated by data sufficiency "
                "and uncertainty thresholds."
            )
        else:
            pred_note = (
                "Production predictor artifact is not trained yet. Forecasting requires at least "
                f"{config.MIN_VALID_PAIRS} consecutive real traffic observation pairs before promotion."
            )

        return OverviewResponse(
            data_sources=data_sources,
            total_simulation_sessions=sim_status.session_count,
            total_simulation_observations=sim_status.observation_count,
            total_recorded_observations=real_status.recorded_observation_count,
            total_live_observations=real_status.live_observation_count,
            latest_observation=latest_obs,
            available_scenarios=available_scenarios,
            data_source_availability={src.source_key: src.available for src in data_sources},
            simulation_overview_metrics=sim_overview,
            prediction_artifacts=pred_artifacts,
            prediction_status_note=pred_note,
            experiment_dbs=exp_dbs,
        )

    def get_scenarios(self) -> ScenariosResponse:
        """Return registered SUMO scenarios enriched with stored session/observation counts."""
        counts_by_scenario: dict[str, tuple[int, int]] = {}
        with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
            if conn is not None:
                tables = _existing_tables(conn)
                if {"simulation_sessions", "simulated_traffic_observations"} <= tables:
                    rows = conn.execute(
                        """
                        SELECT s.scenario_name,
                               COUNT(DISTINCT s.session_id) AS sess_cnt,
                               COUNT(o.id) AS obs_cnt
                        FROM simulation_sessions s
                        LEFT JOIN simulated_traffic_observations o
                            ON o.session_id = s.session_id
                        GROUP BY s.scenario_name;
                        """
                    ).fetchall()
                    counts_by_scenario = {
                        str(r["scenario_name"]): (int(r["sess_cnt"]), int(r["obs_cnt"]))
                        for r in rows
                    }

        scenarios = []
        for name, cfg in SCENARIO_REGISTRY.items():
            sess_cnt, obs_cnt = counts_by_scenario.get(name, (0, 0))
            scenarios.append(
                SimulationScenarioInfo(
                    scenario_name=cfg.name,
                    description=cfg.description,
                    target_vehicles_per_hour=cfg.total_vehs_per_hour,
                    default_duration_sec=cfg.default_duration_sec,
                    monitored_edges=list(cfg.monitored_edges),
                    session_count=sess_cnt,
                    observation_count=obs_cnt,
                )
            )
        return ScenariosResponse(scenarios=scenarios)

    def get_sessions(
        self,
        scenario_name: str | None = None,
        limit: int = 100,
    ) -> SessionsResponse:
        """Return simulation sessions ordered newest-first without exposing host config paths."""
        sessions: list[SimulationSessionSummary] = []
        with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
            if conn is not None:
                tables = _existing_tables(conn)
                if {"simulation_sessions", "simulated_traffic_observations"} <= tables:
                    clauses = ["1 = 1"]
                    params: list[Any] = []
                    if scenario_name:
                        clauses.append("s.scenario_name = ?")
                        params.append(scenario_name.strip())
                    params.append(limit)
                    rows = conn.execute(
                        f"""
                        SELECT s.session_id, s.source_id, s.source_type, s.scenario_name,
                               s.is_live, s.is_simulated, s.step_length_sec,
                               s.window_duration_sec, s.started_at, s.ended_at,
                               s.status, s.notes,
                               COUNT(o.id) AS obs_cnt,
                               MIN(o.sim_timestamp_sec) AS min_ts,
                               MAX(o.sim_timestamp_sec) AS max_ts
                        FROM simulation_sessions s
                        LEFT JOIN simulated_traffic_observations o
                            ON o.session_id = s.session_id
                        WHERE {' AND '.join(clauses)}
                        GROUP BY s.session_id
                        ORDER BY s.started_at DESC, s.session_id DESC
                        LIMIT ?;
                        """,
                        params,
                    ).fetchall()
                    for r in rows:
                        sessions.append(
                            SimulationSessionSummary(
                                session_id=str(r["session_id"]),
                                source_id=str(r["source_id"]),
                                source_type=str(r["source_type"]),
                                scenario_name=str(r["scenario_name"]),
                                is_live=bool(r["is_live"]),
                                is_simulated=bool(r["is_simulated"]),
                                step_length_sec=float(r["step_length_sec"]),
                                window_duration_sec=float(r["window_duration_sec"]),
                                started_at=str(r["started_at"]),
                                ended_at=str(r["ended_at"]) if r["ended_at"] is not None else None,
                                status=str(r["status"]),
                                notes=str(r["notes"]) if r["notes"] is not None else None,
                                observation_count=int(r["obs_cnt"] or 0),
                                min_sim_timestamp_sec=(
                                    float(r["min_ts"]) if r["min_ts"] is not None else None
                                ),
                                max_sim_timestamp_sec=(
                                    float(r["max_ts"]) if r["max_ts"] is not None else None
                                ),
                            )
                        )
        return SessionsResponse(total_sessions=len(sessions), sessions=sessions)

    def get_session_observations(
        self,
        session_id: str,
        limit: int = 500,
        offset: int = 0,
    ) -> SessionObservationsResponse:
        """Return chronological observations for one verified simulation session."""
        with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
            if conn is None:
                raise SessionNotFoundError(f"Simulation database unavailable; session {session_id!r} not found.")
            tables = _existing_tables(conn)
            if not {"simulation_sessions", "simulated_traffic_observations"} <= tables:
                raise SessionNotFoundError(f"Session {session_id!r} not found.")

            sess_row = conn.execute(
                """
                SELECT s.session_id, s.source_id, s.source_type, s.scenario_name,
                       s.is_live, s.is_simulated, s.step_length_sec,
                       s.window_duration_sec, s.started_at, s.ended_at,
                       s.status, s.notes,
                       COUNT(o.id) AS obs_cnt,
                       MIN(o.sim_timestamp_sec) AS min_ts,
                       MAX(o.sim_timestamp_sec) AS max_ts
                FROM simulation_sessions s
                LEFT JOIN simulated_traffic_observations o ON o.session_id = s.session_id
                WHERE s.session_id = ?
                GROUP BY s.session_id;
                """,
                (session_id,),
            ).fetchone()
            if sess_row is None:
                raise SessionNotFoundError(f"Simulation session {session_id!r} does not exist.")

            session_summary = SimulationSessionSummary(
                session_id=str(sess_row["session_id"]),
                source_id=str(sess_row["source_id"]),
                source_type=str(sess_row["source_type"]),
                scenario_name=str(sess_row["scenario_name"]),
                is_live=bool(sess_row["is_live"]),
                is_simulated=bool(sess_row["is_simulated"]),
                step_length_sec=float(sess_row["step_length_sec"]),
                window_duration_sec=float(sess_row["window_duration_sec"]),
                started_at=str(sess_row["started_at"]),
                ended_at=str(sess_row["ended_at"]) if sess_row["ended_at"] is not None else None,
                status=str(sess_row["status"]),
                notes=str(sess_row["notes"]) if sess_row["notes"] is not None else None,
                observation_count=int(sess_row["obs_cnt"] or 0),
                min_sim_timestamp_sec=(
                    float(sess_row["min_ts"]) if sess_row["min_ts"] is not None else None
                ),
                max_sim_timestamp_sec=(
                    float(sess_row["max_ts"]) if sess_row["max_ts"] is not None else None
                ),
            )

            obs_rows = conn.execute(
                """
                SELECT id, session_id, source_id, source_type, video_id, is_live, is_simulated,
                       sim_timestamp_sec, processing_timestamp, total_vehicles, car_count,
                       two_wheeler_count, auto_rickshaw_count, bus_count, truck_count,
                       other_count, mean_active_vehicles, mean_speed_mps, halting_vehicles,
                       pcu_load, flow_rate_per_min, density_score, queue_estimate,
                       congestion_level, roi_id
                FROM simulated_traffic_observations
                WHERE session_id = ?
                ORDER BY sim_timestamp_sec ASC, id ASC
                LIMIT ? OFFSET ?;
                """,
                (session_id, limit, offset),
            ).fetchall()

            items = [
                SimulationObservationItem(
                    id=int(r["id"]),
                    session_id=str(r["session_id"]),
                    source_id=str(r["source_id"]),
                    source_type=str(r["source_type"]),
                    video_id=str(r["video_id"]) if r["video_id"] is not None else None,
                    is_live=bool(r["is_live"]),
                    is_simulated=bool(r["is_simulated"]),
                    sim_timestamp_sec=float(r["sim_timestamp_sec"]),
                    processing_timestamp=str(r["processing_timestamp"]),
                    total_vehicles=int(r["total_vehicles"]),
                    car_count=int(r["car_count"]),
                    two_wheeler_count=int(r["two_wheeler_count"]),
                    auto_rickshaw_count=int(r["auto_rickshaw_count"]),
                    bus_count=int(r["bus_count"]),
                    truck_count=int(r["truck_count"]),
                    other_count=int(r["other_count"]),
                    mean_active_vehicles=float(r["mean_active_vehicles"]),
                    mean_speed_mps=float(r["mean_speed_mps"]),
                    halting_vehicles=float(r["halting_vehicles"]),
                    pcu_load=float(r["pcu_load"]),
                    flow_rate_per_min=float(r["flow_rate_per_min"]),
                    density_score=float(r["density_score"]),
                    queue_estimate=float(r["queue_estimate"]),
                    congestion_level=str(r["congestion_level"]),
                    roi_id=str(r["roi_id"]) if r["roi_id"] is not None else None,
                )
                for r in obs_rows
            ]

            return SessionObservationsResponse(
                session=session_summary,
                total_observations=session_summary.observation_count,
                returned_count=len(items),
                offset=offset,
                limit=limit,
                observations=items,
            )

    def get_traffic_summary(
        self,
        scenario_name: str | None = None,
        session_id: str | None = None,
        limit_series: int = 500,
        include_time_series: bool = True,
    ) -> TrafficSummaryResponse:
        """Return aggregated traffic stats strictly from hydra_simulation.db."""
        clean_scenario = scenario_name.strip() if scenario_name else None
        clean_session = session_id.strip() if session_id else None

        with _open_readonly_sqlite(self.paths.simulation_db_path) as conn:
            if conn is None:
                return TrafficSummaryResponse(
                    has_data=False,
                    scenario_filter=clean_scenario,
                    session_filter=clean_session,
                    summary=_zero_summary_metrics(),
                )
            tables = _existing_tables(conn)
            if not {"simulation_sessions", "simulated_traffic_observations"} <= tables:
                return TrafficSummaryResponse(
                    has_data=False,
                    scenario_filter=clean_scenario,
                    session_filter=clean_session,
                    summary=_zero_summary_metrics(),
                )

            clauses = ["1 = 1"]
            params: list[Any] = []
            if clean_scenario:
                clauses.append("s.scenario_name = ?")
                params.append(clean_scenario)
            if clean_session:
                clauses.append("s.session_id = ?")
                params.append(clean_session)
            where_sql = " AND ".join(clauses)

            agg_row = conn.execute(
                f"""
                SELECT COUNT(DISTINCT o.session_id) AS sess_count,
                       COUNT(o.id) AS obs_count,
                       COALESCE(SUM(o.total_vehicles), 0) AS total_counted,
                       AVG(o.flow_rate_per_min) AS avg_flow,
                       MAX(o.flow_rate_per_min) AS max_flow,
                       AVG(o.mean_active_vehicles) AS avg_active,
                       AVG(o.mean_speed_mps) AS avg_speed,
                       MIN(o.mean_speed_mps) AS min_speed,
                       MAX(o.mean_speed_mps) AS max_speed,
                       AVG(o.halting_vehicles) AS avg_halting,
                       AVG(o.pcu_load) AS avg_pcu,
                       AVG(o.density_score) AS avg_density,
                       AVG(o.queue_estimate) AS avg_queue,
                       COALESCE(SUM(o.car_count), 0) AS cars,
                       COALESCE(SUM(o.two_wheeler_count), 0) AS motorcycles,
                       COALESCE(SUM(o.auto_rickshaw_count), 0) AS auto_rickshaws,
                       COALESCE(SUM(o.bus_count), 0) AS buses,
                       COALESCE(SUM(o.truck_count), 0) AS trucks,
                       COALESCE(SUM(o.other_count), 0) AS others,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'low' THEN 1 ELSE 0 END), 0) AS low_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'medium' THEN 1 ELSE 0 END), 0) AS medium_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'high' THEN 1 ELSE 0 END), 0) AS high_count
                FROM simulated_traffic_observations o
                JOIN simulation_sessions s ON s.session_id = o.session_id
                WHERE {where_sql};
                """,
                params,
            ).fetchone()

            if agg_row is None or int(agg_row["obs_count"] or 0) == 0:
                return TrafficSummaryResponse(
                    has_data=False,
                    scenario_filter=clean_scenario,
                    session_filter=clean_session,
                    summary=_zero_summary_metrics(),
                )

            summary_metrics = _row_to_summary_metrics(
                agg_row,
                session_count=int(agg_row["sess_count"] or 0),
            )

            breakdown_rows = conn.execute(
                f"""
                SELECT s.scenario_name,
                       COUNT(DISTINCT o.session_id) AS sess_count,
                       COUNT(o.id) AS obs_count,
                       COALESCE(SUM(o.total_vehicles), 0) AS total_counted,
                       AVG(o.flow_rate_per_min) AS avg_flow,
                       AVG(o.mean_speed_mps) AS avg_speed,
                       AVG(o.halting_vehicles) AS avg_halting,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'low' THEN 1 ELSE 0 END), 0) AS low_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'medium' THEN 1 ELSE 0 END), 0) AS medium_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'high' THEN 1 ELSE 0 END), 0) AS high_count
                FROM simulated_traffic_observations o
                JOIN simulation_sessions s ON s.session_id = o.session_id
                WHERE {where_sql}
                GROUP BY s.scenario_name
                ORDER BY s.scenario_name ASC;
                """,
                params,
            ).fetchall()

            breakdown = [
                ScenarioTrafficBreakdown(
                    scenario_name=str(r["scenario_name"]),
                    session_count=int(r["sess_count"] or 0),
                    observation_count=int(r["obs_count"] or 0),
                    total_counted_vehicles=int(r["total_counted"] or 0),
                    mean_flow_rate_per_min=round(float(r["avg_flow"] or 0.0), 2),
                    mean_speed_mps=round(float(r["avg_speed"] or 0.0), 2),
                    mean_halting_vehicles=round(float(r["avg_halting"] or 0.0), 2),
                    congestion_distribution=CongestionCounts(
                        low=int(r["low_count"] or 0),
                        medium=int(r["medium_count"] or 0),
                        high=int(r["high_count"] or 0),
                    ),
                )
                for r in breakdown_rows
            ]

            series: list[TrafficTimeSeriesPoint] = []
            if include_time_series:
                series_rows = conn.execute(
                    f"""
                    SELECT o.session_id, s.scenario_name, o.sim_timestamp_sec,
                           o.flow_rate_per_min, o.mean_active_vehicles, o.mean_speed_mps,
                           o.halting_vehicles, o.pcu_load, o.density_score,
                           o.queue_estimate, o.congestion_level
                    FROM simulated_traffic_observations o
                    JOIN simulation_sessions s ON s.session_id = o.session_id
                    WHERE {where_sql}
                    ORDER BY s.started_at ASC, o.session_id ASC, o.sim_timestamp_sec ASC, o.id ASC
                    LIMIT ?;
                    """,
                    [*params, limit_series],
                ).fetchall()
                series = [
                    TrafficTimeSeriesPoint(
                        session_id=str(r["session_id"]),
                        scenario_name=str(r["scenario_name"]),
                        sim_timestamp_sec=float(r["sim_timestamp_sec"]),
                        flow_rate_per_min=float(r["flow_rate_per_min"]),
                        mean_active_vehicles=float(r["mean_active_vehicles"]),
                        mean_speed_mps=float(r["mean_speed_mps"]),
                        halting_vehicles=float(r["halting_vehicles"]),
                        pcu_load=float(r["pcu_load"]),
                        density_score=float(r["density_score"]),
                        queue_estimate=float(r["queue_estimate"]),
                        congestion_level=str(r["congestion_level"]),
                    )
                    for r in series_rows
                ]

            return TrafficSummaryResponse(
                has_data=True,
                scenario_filter=clean_scenario,
                session_filter=clean_session,
                summary=summary_metrics,
                scenario_breakdown=breakdown,
                time_series=series,
            )

    def get_recorded_sessions(self, limit: int = 100) -> RecordedSessionsResponse:
        """Return recorded-video sessions from hydra_traffic.db without exposing host paths."""
        sessions: list[RecordedSessionSummary] = []
        with _open_readonly_sqlite(self.paths.real_db_path) as conn:
            if conn is not None:
                tables = _existing_tables(conn)
                if {"processing_sessions", "traffic_observations"} <= tables:
                    rows = conn.execute(
                        """
                        SELECT s.session_id, s.source_id, s.source_type, s.video_id,
                               s.source_uri, s.is_live, s.started_at, s.ended_at,
                               s.status, s.notes,
                               COUNT(o.id) AS obs_cnt,
                               COALESCE(SUM(o.total_vehicles), 0) AS total_counted,
                               MIN(o.video_timestamp_sec) AS min_ts,
                               MAX(o.video_timestamp_sec) AS max_ts
                        FROM processing_sessions s
                        LEFT JOIN traffic_observations o
                            ON o.session_id = s.session_id
                        WHERE s.source_type = 'recorded_dataset' AND s.is_live = 0
                        GROUP BY s.session_id
                        ORDER BY s.started_at DESC, s.session_id DESC
                        LIMIT ?;
                        """,
                        (limit,),
                    ).fetchall()
                    for r in rows:
                        raw_uri = str(r["source_uri"]) if r["source_uri"] is not None else ""
                        safe_filename = Path(raw_uri).name if raw_uri else None
                        sessions.append(
                            RecordedSessionSummary(
                                session_id=str(r["session_id"]),
                                source_id=str(r["source_id"]),
                                source_type=str(r["source_type"]),
                                video_id=str(r["video_id"]) if r["video_id"] is not None else None,
                                filename=safe_filename or None,
                                is_live=bool(r["is_live"]),
                                is_simulated=False,
                                started_at=str(r["started_at"]),
                                ended_at=str(r["ended_at"]) if r["ended_at"] is not None else None,
                                status=str(r["status"]),
                                notes=str(r["notes"]) if r["notes"] is not None else None,
                                observation_count=int(r["obs_cnt"] or 0),
                                total_counted_vehicles=int(r["total_counted"] or 0),
                                min_video_timestamp_sec=(
                                    float(r["min_ts"]) if r["min_ts"] is not None else None
                                ),
                                max_video_timestamp_sec=(
                                    float(r["max_ts"]) if r["max_ts"] is not None else None
                                ),
                            )
                        )
        return RecordedSessionsResponse(total_sessions=len(sessions), sessions=sessions)

    def get_recorded_session_observations(
        self,
        session_id: str,
        limit: int = 500,
        offset: int = 0,
    ) -> RecordedSessionObservationsResponse:
        """Return chronological window observations for one recorded-video session."""
        with _open_readonly_sqlite(self.paths.real_db_path) as conn:
            if conn is None:
                raise SessionNotFoundError(
                    f"Traffic database unavailable; recorded session {session_id!r} not found."
                )
            tables = _existing_tables(conn)
            if not {"processing_sessions", "traffic_observations"} <= tables:
                raise SessionNotFoundError(f"Recorded session {session_id!r} not found.")

            sess_row = conn.execute(
                """
                SELECT s.session_id, s.source_id, s.source_type, s.video_id,
                       s.source_uri, s.is_live, s.started_at, s.ended_at,
                       s.status, s.notes,
                       COUNT(o.id) AS obs_cnt,
                       COALESCE(SUM(o.total_vehicles), 0) AS total_counted,
                       MIN(o.video_timestamp_sec) AS min_ts,
                       MAX(o.video_timestamp_sec) AS max_ts
                FROM processing_sessions s
                LEFT JOIN traffic_observations o ON o.session_id = s.session_id
                WHERE s.session_id = ?
                  AND s.source_type = 'recorded_dataset'
                  AND s.is_live = 0
                GROUP BY s.session_id;
                """,
                (session_id,),
            ).fetchone()
            if sess_row is None:
                raise SessionNotFoundError(f"Recorded session {session_id!r} does not exist.")

            raw_uri = (
                str(sess_row["source_uri"]) if sess_row["source_uri"] is not None else ""
            )
            session_summary = RecordedSessionSummary(
                session_id=str(sess_row["session_id"]),
                source_id=str(sess_row["source_id"]),
                source_type=str(sess_row["source_type"]),
                video_id=str(sess_row["video_id"]) if sess_row["video_id"] is not None else None,
                filename=Path(raw_uri).name if raw_uri else None,
                is_live=bool(sess_row["is_live"]),
                is_simulated=False,
                started_at=str(sess_row["started_at"]),
                ended_at=str(sess_row["ended_at"]) if sess_row["ended_at"] is not None else None,
                status=str(sess_row["status"]),
                notes=str(sess_row["notes"]) if sess_row["notes"] is not None else None,
                observation_count=int(sess_row["obs_cnt"] or 0),
                total_counted_vehicles=int(sess_row["total_counted"] or 0),
                min_video_timestamp_sec=(
                    float(sess_row["min_ts"]) if sess_row["min_ts"] is not None else None
                ),
                max_video_timestamp_sec=(
                    float(sess_row["max_ts"]) if sess_row["max_ts"] is not None else None
                ),
            )

            obs_rows = conn.execute(
                """
                SELECT id, session_id, source_id, source_type, video_id, is_live,
                       video_timestamp_sec, processing_timestamp, total_vehicles,
                       car_count, two_wheeler_count, bus_count, truck_count,
                       auto_rickshaw_count, pcu_load, flow_rate_per_min,
                       density_score, queue_estimate, congestion_level, roi_id
                FROM traffic_observations
                WHERE session_id = ?
                  AND source_type = 'recorded_dataset'
                  AND is_live = 0
                ORDER BY video_timestamp_sec ASC, id ASC
                LIMIT ? OFFSET ?;
                """,
                (session_id, limit, offset),
            ).fetchall()

            items = [
                RecordedObservationItem(
                    id=int(r["id"]),
                    session_id=str(r["session_id"]),
                    source_id=str(r["source_id"]),
                    source_type=str(r["source_type"]),
                    video_id=str(r["video_id"]) if r["video_id"] is not None else None,
                    is_live=bool(r["is_live"]),
                    is_simulated=False,
                    video_timestamp_sec=float(r["video_timestamp_sec"]),
                    processing_timestamp=str(r["processing_timestamp"]),
                    total_vehicles=int(r["total_vehicles"]),
                    car_count=int(r["car_count"]),
                    two_wheeler_count=int(r["two_wheeler_count"]),
                    bus_count=int(r["bus_count"]),
                    truck_count=int(r["truck_count"]),
                    auto_rickshaw_count=(
                        int(r["auto_rickshaw_count"])
                        if r["auto_rickshaw_count"] is not None
                        else None
                    ),
                    pcu_load=float(r["pcu_load"]),
                    flow_rate_per_min=float(r["flow_rate_per_min"]),
                    density_score=float(r["density_score"]),
                    queue_estimate=(
                        float(r["queue_estimate"]) if r["queue_estimate"] is not None else None
                    ),
                    congestion_level=str(r["congestion_level"]),
                    roi_id=str(r["roi_id"]) if r["roi_id"] is not None else None,
                )
                for r in obs_rows
            ]

            return RecordedSessionObservationsResponse(
                session=session_summary,
                total_observations=session_summary.observation_count,
                returned_count=len(items),
                offset=offset,
                limit=limit,
                speed_available=False,
                auto_rickshaw_supported=False,
                limitations=_RECORDED_LIMITATIONS,
                observations=items,
            )

    def get_recorded_traffic_summary(
        self,
        session_id: str | None = None,
        limit_series: int = 500,
    ) -> RecordedTrafficSummaryResponse:
        """Return aggregated recorded-video analytics strictly from hydra_traffic.db."""
        clean_session = session_id.strip() if session_id else None
        empty_metrics = RecordedSummaryMetrics(
            session_count=0,
            observation_count=0,
            total_counted_vehicles=0,
            mean_flow_rate_per_min=0.0,
            max_flow_rate_per_min=0.0,
            mean_pcu_load=0.0,
            mean_density_score=0.0,
            mean_queue_estimate=None,
            vehicle_type_totals=RecordedVehicleTypeTotals(),
            congestion_distribution=CongestionCounts(),
        )

        with _open_readonly_sqlite(self.paths.real_db_path) as conn:
            if conn is None:
                return RecordedTrafficSummaryResponse(
                    has_data=False,
                    session_filter=clean_session,
                    limitations=_RECORDED_LIMITATIONS,
                    summary=empty_metrics,
                )
            tables = _existing_tables(conn)
            if not {"processing_sessions", "traffic_observations"} <= tables:
                return RecordedTrafficSummaryResponse(
                    has_data=False,
                    session_filter=clean_session,
                    limitations=_RECORDED_LIMITATIONS,
                    summary=empty_metrics,
                )

            clauses = ["o.source_type = 'recorded_dataset'", "o.is_live = 0"]
            params: list[Any] = []
            if clean_session:
                clauses.append("o.session_id = ?")
                params.append(clean_session)
            where_sql = " AND ".join(clauses)

            agg_row = conn.execute(
                f"""
                SELECT COUNT(DISTINCT o.session_id) AS sess_count,
                       COUNT(o.id) AS obs_count,
                       COALESCE(SUM(o.total_vehicles), 0) AS total_counted,
                       AVG(o.flow_rate_per_min) AS avg_flow,
                       MAX(o.flow_rate_per_min) AS max_flow,
                       AVG(o.pcu_load) AS avg_pcu,
                       AVG(o.density_score) AS avg_density,
                       AVG(o.queue_estimate) AS avg_queue,
                       COALESCE(SUM(o.car_count), 0) AS cars,
                       COALESCE(SUM(o.two_wheeler_count), 0) AS motorcycles,
                       COALESCE(SUM(o.bus_count), 0) AS buses,
                       COALESCE(SUM(o.truck_count), 0) AS trucks,
                       SUM(o.auto_rickshaw_count) AS auto_rickshaws,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'low' THEN 1 ELSE 0 END), 0) AS low_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'medium' THEN 1 ELSE 0 END), 0) AS medium_count,
                       COALESCE(SUM(CASE WHEN o.congestion_level = 'high' THEN 1 ELSE 0 END), 0) AS high_count
                FROM traffic_observations o
                JOIN processing_sessions s ON s.session_id = o.session_id
                WHERE {where_sql};
                """,
                params,
            ).fetchone()

            if agg_row is None or int(agg_row["obs_count"] or 0) == 0:
                return RecordedTrafficSummaryResponse(
                    has_data=False,
                    session_filter=clean_session,
                    limitations=_RECORDED_LIMITATIONS,
                    summary=empty_metrics,
                )

            auto_sum = (
                int(agg_row["auto_rickshaws"])
                if agg_row["auto_rickshaws"] is not None
                else None
            )
            summary_metrics = RecordedSummaryMetrics(
                session_count=int(agg_row["sess_count"] or 0),
                observation_count=int(agg_row["obs_count"] or 0),
                total_counted_vehicles=int(agg_row["total_counted"] or 0),
                mean_flow_rate_per_min=round(float(agg_row["avg_flow"] or 0.0), 2),
                max_flow_rate_per_min=round(float(agg_row["max_flow"] or 0.0), 2),
                mean_pcu_load=round(float(agg_row["avg_pcu"] or 0.0), 2),
                mean_density_score=round(float(agg_row["avg_density"] or 0.0), 2),
                mean_queue_estimate=(
                    round(float(agg_row["avg_queue"]), 2)
                    if agg_row["avg_queue"] is not None
                    else None
                ),
                vehicle_type_totals=RecordedVehicleTypeTotals(
                    car=int(agg_row["cars"] or 0),
                    motorcycle=int(agg_row["motorcycles"] or 0),
                    bus=int(agg_row["buses"] or 0),
                    truck=int(agg_row["trucks"] or 0),
                    auto_rickshaw=auto_sum,
                ),
                congestion_distribution=CongestionCounts(
                    low=int(agg_row["low_count"] or 0),
                    medium=int(agg_row["medium_count"] or 0),
                    high=int(agg_row["high_count"] or 0),
                ),
            )

            series_rows = conn.execute(
                f"""
                SELECT o.session_id, o.video_id, o.video_timestamp_sec,
                       o.flow_rate_per_min, o.total_vehicles, o.pcu_load,
                       o.density_score, o.queue_estimate, o.congestion_level
                FROM traffic_observations o
                JOIN processing_sessions s ON s.session_id = o.session_id
                WHERE {where_sql}
                ORDER BY s.started_at ASC, o.session_id ASC, o.video_timestamp_sec ASC, o.id ASC
                LIMIT ?;
                """,
                [*params, limit_series],
            ).fetchall()

            series = [
                RecordedTimeSeriesPoint(
                    session_id=str(r["session_id"]),
                    video_id=str(r["video_id"]) if r["video_id"] is not None else None,
                    video_timestamp_sec=float(r["video_timestamp_sec"]),
                    flow_rate_per_min=float(r["flow_rate_per_min"]),
                    total_vehicles=int(r["total_vehicles"]),
                    pcu_load=float(r["pcu_load"]),
                    density_score=float(r["density_score"]),
                    queue_estimate=(
                        float(r["queue_estimate"]) if r["queue_estimate"] is not None else None
                    ),
                    congestion_level=str(r["congestion_level"]),
                )
                for r in series_rows
            ]

            return RecordedTrafficSummaryResponse(
                has_data=True,
                session_filter=clean_session,
                speed_available=False,
                auto_rickshaw_supported=False,
                limitations=_RECORDED_LIMITATIONS,
                summary=summary_metrics,
                time_series=series,
            )
