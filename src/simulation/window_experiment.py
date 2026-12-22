"""Isolated Milestone 4.3 controlled observation-window experiment (10s vs 30s vs 60s).

Compares non-overlapping 10s, 30s, and 60s observation windows across SUMO scenarios
without altering production databases, model artifacts, or uncertainty thresholds.
"""

from __future__ import annotations

import sqlite3
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

import config
from src.prediction.dataset import PreparedTrafficDataset, build_supervised_dataset
from src.prediction.predict import TrafficPrediction, TrafficPredictor
from src.prediction.train import (
    _build_congestion_pipeline,
    _build_flow_pipeline,
    save_bundle_atomically,
)
from src.signal.recommender import SignalAdvisor
from src.simulation.evaluation import (
    CONGESTION_LABELS,
    SplitEvaluationResult,
    _evaluate_train_test_split,
    _within_session_chronological_split,
)
from src.simulation.models import (
    SUMO_SOURCE_TYPE,
    SimulatedTrafficObservation,
    SimulationProvenanceError,
    SimulationWindowMetrics,
    utc_now_iso,
)
from src.simulation.scenarios import SCENARIO_REGISTRY, get_scenario_config
from src.simulation.sumo_source import SUMOTrafficSource, SUMOWindowAggregator

DEFAULT_EXPERIMENT_SEEDS: tuple[int, ...] = (42, 43, 44, 45)


@dataclass(frozen=True, slots=True)
class ExperimentSession:
    """Session record for a single scenario/seed/window-size simulation run."""

    session_id: str
    source_id: str
    scenario_name: str
    seed: int
    window_size_seconds: float
    duration_sec: float
    sumocfg_path: str
    started_at: str
    ended_at: str | None
    status: str = "completed"
    source_type: str = SUMO_SOURCE_TYPE
    is_live: bool = False
    is_simulated: bool = True


@dataclass(slots=True)
class ExperimentObservation(SimulatedTrafficObservation):
    """Simulation observation tagged with explicit scenario, seed, and window size."""

    window_size_seconds: float = config.DEFAULT_SIMULATION_WINDOW_SEC
    scenario_name: str = ""
    seed: int = 0
    window_start_sec: float = 0.0
    window_end_sec: float = 0.0


class ExperimentDatabaseManager:
    """Isolated SQLite manager exclusively for the Milestone 4.3 window experiment."""

    def __init__(
        self,
        db_path: str | Path = config.SIMULATION_WINDOW_EXP_DB_PATH,
        blocked_db_paths: tuple[str | Path, ...] = (
            config.DB_PATH,
            config.SIMULATION_DB_PATH,
        ),
    ) -> None:
        self.db_path = Path(db_path)
        self.blocked_db_paths = tuple(Path(p) for p in blocked_db_paths)
        resolved = self.db_path.resolve()
        for blocked in self.blocked_db_paths:
            if resolved == blocked.resolve():
                raise SimulationProvenanceError(
                    f"ExperimentDatabaseManager refuses to use protected database {blocked}. "
                    "Use an isolated experiment DB path."
                )

    def initialize(self) -> None:
        """Create experiment schema tables and indexes if absent."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiment_sessions (
                    session_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL CHECK (source_type = 'sumo_simulation'),
                    scenario_name TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    window_size_seconds REAL NOT NULL CHECK (window_size_seconds > 0),
                    duration_sec REAL NOT NULL CHECK (duration_sec > 0),
                    sumocfg_path TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'completed',
                    is_live INTEGER NOT NULL DEFAULT 0 CHECK (is_live = 0),
                    is_simulated INTEGER NOT NULL DEFAULT 1 CHECK (is_simulated = 1)
                );

                CREATE TABLE IF NOT EXISTS experiment_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL CHECK (source_type = 'sumo_simulation'),
                    video_id TEXT NOT NULL,
                    scenario_name TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    window_size_seconds REAL NOT NULL CHECK (window_size_seconds > 0),
                    window_start_sec REAL NOT NULL,
                    window_end_sec REAL NOT NULL,
                    video_timestamp_sec REAL NOT NULL,
                    processing_timestamp TEXT NOT NULL,
                    is_live INTEGER NOT NULL DEFAULT 0 CHECK (is_live = 0),
                    is_simulated INTEGER NOT NULL DEFAULT 1 CHECK (is_simulated = 1),
                    total_vehicles INTEGER NOT NULL,
                    car_count INTEGER NOT NULL,
                    two_wheeler_count INTEGER NOT NULL,
                    bus_count INTEGER NOT NULL,
                    truck_count INTEGER NOT NULL,
                    auto_rickshaw_count INTEGER NOT NULL,
                    other_count INTEGER NOT NULL,
                    mean_active_vehicles REAL NOT NULL,
                    mean_speed_mps REAL NOT NULL,
                    halting_vehicles REAL NOT NULL,
                    pcu_load REAL NOT NULL,
                    flow_rate_per_min REAL NOT NULL,
                    density_score REAL NOT NULL,
                    queue_estimate REAL NOT NULL,
                    congestion_level TEXT NOT NULL CHECK (congestion_level IN ('low', 'medium', 'high')),
                    roi_id TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES experiment_sessions (session_id) ON DELETE CASCADE,
                    UNIQUE (session_id, window_start_sec, window_end_sec, roi_id)
                );

                CREATE INDEX IF NOT EXISTS idx_exp_obs_window_scenario
                    ON experiment_observations (window_size_seconds, scenario_name, session_id, video_timestamp_sec);
                """
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed SQLite connection and always close it on exit."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()


class _WindowScopedRepositoryView:
    """Read-only repository adapter strictly scoped to a single window_size_seconds."""

    def __init__(
        self,
        repo: ExperimentRepository,
        window_size_seconds: float,
        scenario_name: str | None = None,
    ) -> None:
        if window_size_seconds <= 0.0:
            raise ValueError("window_size_seconds must be > 0.")
        self._repo = repo
        self.window_size_seconds = float(window_size_seconds)
        self.scenario_name = scenario_name

    def get_sessions(self) -> list[ExperimentSession]:
        sessions = self._repo.get_sessions(
            window_size_seconds=self.window_size_seconds,
            scenario_name=self.scenario_name,
        )
        for sess in sessions:
            if abs(sess.window_size_seconds - self.window_size_seconds) > 1e-6:
                raise SimulationProvenanceError(
                    f"Session {sess.session_id} has window_size_seconds={sess.window_size_seconds}, "
                    f"expected {self.window_size_seconds}."
                )
        return sessions

    def get_observations(self) -> list[ExperimentObservation]:
        observations = self._repo.get_observations(
            window_size_seconds=self.window_size_seconds,
            scenario_name=self.scenario_name,
        )
        for obs in observations:
            if abs(obs.window_size_seconds - self.window_size_seconds) > 1e-6:
                raise SimulationProvenanceError(
                    f"Observation id={obs.id} has window_size_seconds={obs.window_size_seconds}, "
                    f"expected {self.window_size_seconds}."
                )
        return observations


class ExperimentRepository:
    """Repository for isolated Milestone 4.3 window-size experiment storage."""

    def __init__(
        self,
        db_path: str | Path = config.SIMULATION_WINDOW_EXP_DB_PATH,
        blocked_db_paths: tuple[str | Path, ...] = (
            config.DB_PATH,
            config.SIMULATION_DB_PATH,
        ),
    ) -> None:
        self.db_manager = ExperimentDatabaseManager(
            db_path=db_path,
            blocked_db_paths=blocked_db_paths,
        )
        self.db_manager.initialize()

    @property
    def db_path(self) -> Path:
        return self.db_manager.db_path

    def scoped_view(
        self,
        window_size_seconds: float,
        scenario_name: str | None = None,
    ) -> _WindowScopedRepositoryView:
        """Return a repository view guaranteed to contain only one window size."""
        return _WindowScopedRepositoryView(
            self,
            window_size_seconds=window_size_seconds,
            scenario_name=scenario_name,
        )

    def clear_all(self) -> None:
        """Remove all rows inside the isolated experiment DB (never touches production DBs)."""
        with self.db_manager.connect() as conn:
            conn.execute("DELETE FROM experiment_observations")
            conn.execute("DELETE FROM experiment_sessions")

    def start_session(
        self,
        source_id: str,
        scenario_name: str,
        seed: int,
        window_size_seconds: float,
        duration_sec: float,
        sumocfg_path: str,
        session_id: str | None = None,
    ) -> ExperimentSession:
        sid = session_id or (
            f"exp_{scenario_name}_w{round(window_size_seconds)}s_seed{seed}_{uuid4().hex[:8]}"
        )
        started_at = utc_now_iso()
        with self.db_manager.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiment_sessions (
                    session_id, source_id, source_type, scenario_name, seed,
                    window_size_seconds, duration_sec, sumocfg_path,
                    started_at, status, is_live, is_simulated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', 0, 1)
                """,
                (
                    sid,
                    source_id,
                    SUMO_SOURCE_TYPE,
                    scenario_name,
                    int(seed),
                    float(window_size_seconds),
                    float(duration_sec),
                    sumocfg_path,
                    started_at,
                ),
            )
        return ExperimentSession(
            session_id=sid,
            source_id=source_id,
            scenario_name=scenario_name,
            seed=int(seed),
            window_size_seconds=float(window_size_seconds),
            duration_sec=float(duration_sec),
            sumocfg_path=sumocfg_path,
            started_at=started_at,
            ended_at=None,
            status="running",
            source_type=SUMO_SOURCE_TYPE,
            is_live=False,
            is_simulated=True,
        )

    def end_session(self, session_id: str, status: str = "completed") -> None:
        ended_at = utc_now_iso()
        with self.db_manager.connect() as conn:
            conn.execute(
                "UPDATE experiment_sessions SET ended_at = ?, status = ? WHERE session_id = ?",
                (ended_at, status, session_id),
            )

    def insert_observations(self, observations: list[ExperimentObservation]) -> int:
        if not observations:
            return 0
        payload = []
        for obs in observations:
            if obs.source_type != SUMO_SOURCE_TYPE or obs.is_live or not obs.is_simulated:
                raise SimulationProvenanceError(
                    "ExperimentObservation must preserve simulated non-live provenance."
                )
            payload.append(
                (
                    obs.session_id,
                    obs.source_id,
                    obs.source_type,
                    obs.video_id,
                    obs.scenario_name,
                    int(obs.seed),
                    float(obs.window_size_seconds),
                    float(obs.window_start_sec),
                    float(obs.window_end_sec),
                    float(obs.video_timestamp_sec),
                    obs.processing_timestamp,
                    0,
                    1,
                    int(obs.total_vehicles),
                    int(obs.car_count),
                    int(obs.two_wheeler_count),
                    int(obs.bus_count),
                    int(obs.truck_count),
                    int(obs.auto_rickshaw_count),
                    int(obs.other_count),
                    float(obs.mean_active_vehicles),
                    float(obs.mean_speed_mps),
                    float(obs.halting_vehicles),
                    float(obs.pcu_load),
                    float(obs.flow_rate_per_min),
                    float(obs.density_score),
                    float(obs.queue_estimate),
                    obs.congestion_level,
                    obs.roi_id,
                )
            )
        with self.db_manager.connect() as conn:
            cursor = conn.executemany(
                """
                INSERT OR IGNORE INTO experiment_observations (
                    session_id, source_id, source_type, video_id, scenario_name,
                    seed, window_size_seconds, window_start_sec, window_end_sec,
                    video_timestamp_sec, processing_timestamp, is_live, is_simulated,
                    total_vehicles, car_count, two_wheeler_count, bus_count, truck_count,
                    auto_rickshaw_count, other_count, mean_active_vehicles, mean_speed_mps,
                    halting_vehicles, pcu_load, flow_rate_per_min, density_score,
                    queue_estimate, congestion_level, roi_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            return int(cursor.rowcount)

    def get_sessions(
        self,
        window_size_seconds: float | None = None,
        scenario_name: str | None = None,
    ) -> list[ExperimentSession]:
        clauses: list[str] = []
        params: list[object] = []
        if window_size_seconds is not None:
            clauses.append("window_size_seconds = ?")
            params.append(float(window_size_seconds))
        if scenario_name is not None:
            clauses.append("scenario_name = ?")
            params.append(scenario_name)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db_manager.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiment_sessions {where_sql} ORDER BY started_at ASC, session_id ASC",
                params,
            ).fetchall()

        return [
            ExperimentSession(
                session_id=str(row["session_id"]),
                source_id=str(row["source_id"]),
                scenario_name=str(row["scenario_name"]),
                seed=int(row["seed"]),
                window_size_seconds=float(row["window_size_seconds"]),
                duration_sec=float(row["duration_sec"]),
                sumocfg_path=str(row["sumocfg_path"]),
                started_at=str(row["started_at"]),
                ended_at=str(row["ended_at"]) if row["ended_at"] is not None else None,
                status=str(row["status"]),
                source_type=str(row["source_type"]),
                is_live=bool(row["is_live"]),
                is_simulated=bool(row["is_simulated"]),
            )
            for row in rows
        ]

    def get_observations(
        self,
        window_size_seconds: float | None = None,
        scenario_name: str | None = None,
        session_id: str | None = None,
    ) -> list[ExperimentObservation]:
        clauses: list[str] = []
        params: list[object] = []
        if window_size_seconds is not None:
            clauses.append("window_size_seconds = ?")
            params.append(float(window_size_seconds))
        if scenario_name is not None:
            clauses.append("scenario_name = ?")
            params.append(scenario_name)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db_manager.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiment_observations {where_sql} ORDER BY session_id ASC, video_timestamp_sec ASC, id ASC",
                params,
            ).fetchall()

        return [
            ExperimentObservation(
                id=int(row["id"]),
                session_id=str(row["session_id"]),
                source_id=str(row["source_id"]),
                source_type=str(row["source_type"]),
                video_id=str(row["video_id"]),
                is_live=bool(row["is_live"]),
                is_simulated=bool(row["is_simulated"]),
                video_timestamp_sec=float(row["video_timestamp_sec"]),
                processing_timestamp=str(row["processing_timestamp"]),
                total_vehicles=int(row["total_vehicles"]),
                car_count=int(row["car_count"]),
                two_wheeler_count=int(row["two_wheeler_count"]),
                bus_count=int(row["bus_count"]),
                truck_count=int(row["truck_count"]),
                auto_rickshaw_count=int(row["auto_rickshaw_count"]),
                other_count=int(row["other_count"]),
                mean_active_vehicles=float(row["mean_active_vehicles"]),
                mean_speed_mps=float(row["mean_speed_mps"]),
                halting_vehicles=float(row["halting_vehicles"]),
                pcu_load=float(row["pcu_load"]),
                flow_rate_per_min=float(row["flow_rate_per_min"]),
                density_score=float(row["density_score"]),
                queue_estimate=float(row["queue_estimate"]),
                congestion_level=str(row["congestion_level"]),
                roi_id=str(row["roi_id"]),
                window_size_seconds=float(row["window_size_seconds"]),
                scenario_name=str(row["scenario_name"]),
                seed=int(row["seed"]),
                window_start_sec=float(row["window_start_sec"]),
                window_end_sec=float(row["window_end_sec"]),
            )
            for row in rows
        ]

    def count_sessions(self) -> int:
        with self.db_manager.connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM experiment_sessions").fetchone()
            return int(row[0]) if row is not None else 0

    def count_observations(self) -> int:
        with self.db_manager.connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM experiment_observations").fetchone()
            return int(row[0]) if row is not None else 0

    def get_window_sizes(self) -> tuple[float, ...]:
        with self.db_manager.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT window_size_seconds FROM experiment_observations ORDER BY window_size_seconds ASC"
            ).fetchall()
            return tuple(float(r[0]) for r in rows)

    def get_scenarios(self) -> tuple[str, ...]:
        with self.db_manager.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT scenario_name FROM experiment_observations ORDER BY scenario_name ASC"
            ).fetchall()
            return tuple(str(r[0]) for r in rows)


@dataclass(frozen=True, slots=True)
class WindowExperimentCellRunStats:
    """Recorded run counts for one (scenario, window_size) cell."""

    scenario_name: str
    window_size_seconds: float
    sessions_count: int
    simulated_seconds_total: float
    observations_inserted: int


@dataclass(frozen=True, slots=True)
class WindowExperimentRunSummary:
    """Summary returned after populating hydra_sim_window_exp.db."""

    db_path: Path
    scenarios: tuple[str, ...]
    window_sizes: tuple[float, ...]
    seeds: tuple[int, ...]
    duration_per_seed_sec: float
    total_sessions: int
    total_observations: int
    elapsed_wall_sec: float
    cell_stats: dict[tuple[str, float], WindowExperimentCellRunStats]


@dataclass(frozen=True, slots=True)
class UncertaintyAndCalibrationMetrics:
    """Uncertainty, signal-advisory fallback, and probability calibration metrics on test rows."""

    test_rows: int
    pipeline_fallback_pct: float
    pipeline_high_uncertainty_pct: float
    rf_median_flow_std_ratio: float | None
    rf_flow_uncertainty_rate_pct: float | None
    rf_median_top_prob: float | None
    rf_median_prob_margin: float | None
    rf_cls_uncertainty_rate_pct: float | None
    rf_both_uncertain_pct: float | None
    rf_only_flow_uncertain_pct: float | None
    rf_only_cls_uncertain_pct: float | None
    rf_multiclass_brier_score: float | None
    rf_mean_confidence: float | None
    rf_empirical_accuracy: float | None
    rf_confidence_minus_accuracy: float | None
    rf_high_conf_accuracy: float | None
    rf_high_conf_count: int
    rf_low_conf_accuracy: float | None
    rf_low_conf_count: int


@dataclass(frozen=True, slots=True)
class ResponsivenessMetrics:
    """Observation-window timing and responsiveness trade-off measurements."""

    window_size_seconds: float
    observation_interval_sec: float
    additional_latency_vs_10s_sec: float


@dataclass(frozen=True, slots=True)
class WindowScenarioCellResult:
    """Full evaluation result for one (scenario_or_combined, window_size) evaluation cell."""

    scenario_name: str
    window_size_seconds: float
    total_observations: int
    sessions_count: int
    simulated_seconds_total: float
    gaps_detected: int
    split_eval: SplitEvaluationResult
    uncertainty_metrics: UncertaintyAndCalibrationMetrics | None
    responsiveness: ResponsivenessMetrics


@dataclass(frozen=True, slots=True)
class WindowExperimentReport:
    """Complete Milestone 4.3 controlled comparison across 10s, 30s, and 60s windows."""

    db_path: Path
    window_sizes: tuple[float, ...]
    scenarios: tuple[str, ...]
    per_cell_results: dict[tuple[str, float], WindowScenarioCellResult]
    combined_by_window: dict[float, WindowScenarioCellResult]
    total_sessions: int
    total_observations: int


def _metrics_to_experiment_observation(
    metrics: SimulationWindowMetrics,
    *,
    session_id: str,
    source_id: str,
    video_id: str,
    scenario_name: str,
    seed: int,
    window_size_seconds: float,
) -> ExperimentObservation:
    return ExperimentObservation(
        source_id=source_id,
        source_type=SUMO_SOURCE_TYPE,
        video_id=video_id,
        session_id=session_id,
        is_live=False,
        is_simulated=True,
        video_timestamp_sec=float(metrics.window_end_sec),
        processing_timestamp=utc_now_iso(),
        total_vehicles=metrics.newly_counted_vehicles,
        car_count=metrics.car_count,
        two_wheeler_count=metrics.two_wheeler_count,
        bus_count=metrics.bus_count,
        truck_count=metrics.truck_count,
        auto_rickshaw_count=metrics.auto_rickshaw_count,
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
        window_size_seconds=float(window_size_seconds),
        scenario_name=scenario_name,
        seed=int(seed),
        window_start_sec=float(metrics.window_start_sec),
        window_end_sec=float(metrics.window_end_sec),
    )


def run_window_size_experiment(
    db_path: str | Path = config.SIMULATION_WINDOW_EXP_DB_PATH,
    scenarios: tuple[str, ...] = tuple(SCENARIO_REGISTRY.keys()),
    window_sizes: tuple[float, ...] = config.EXPERIMENT_WINDOW_SIZES,
    seeds: tuple[int, ...] = DEFAULT_EXPERIMENT_SEEDS,
    duration_sec: float = 900.0,
    step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
    use_gui: bool = False,
    monitored_region_norm_area: float = 1.0,
    clear_existing: bool = True,
    source_factory: Callable[..., SUMOTrafficSource] | None = None,
) -> WindowExperimentRunSummary:
    """Run controlled SUMO sessions across scenarios/seeds and aggregate 10s/30s/60s windows."""
    if duration_sec <= 0.0:
        raise ValueError("duration_sec must be > 0.")
    if not scenarios or not window_sizes or not seeds:
        raise ValueError("scenarios, window_sizes, and seeds must be non-empty.")

    repo = ExperimentRepository(db_path=db_path)
    if clear_existing:
        repo.clear_all()

    started_wall = time.perf_counter()
    cell_counts: dict[tuple[str, float], int] = {
        (sc, float(w)): 0 for sc in scenarios for w in window_sizes
    }
    cell_sessions: dict[tuple[str, float], int] = {
        (sc, float(w)): 0 for sc in scenarios for w in window_sizes
    }
    cell_sim_seconds: dict[tuple[str, float], float] = {
        (sc, float(w)): 0.0 for sc in scenarios for w in window_sizes
    }

    for scenario_name in scenarios:
        sc_cfg = get_scenario_config(scenario_name)
        for seed in seeds:
            if source_factory is not None:
                source = source_factory(
                    scenario_name=scenario_name,
                    seed=seed,
                    step_length_sec=step_length_sec,
                    use_gui=use_gui,
                )
            else:
                source = SUMOTrafficSource(
                    sumocfg_path=sc_cfg.sumocfg_path,
                    source_id=sc_cfg.source_id,
                    scenario_name=sc_cfg.name,
                    use_gui=use_gui,
                    step_length_sec=step_length_sec,
                    window_duration_sec=min(window_sizes),
                    monitored_edges=sc_cfg.monitored_edges,
                    monitored_region_norm_area=monitored_region_norm_area,
                    seed=seed,
                )

            aggregators: dict[float, SUMOWindowAggregator] = {
                float(w): SUMOWindowAggregator(
                    scenario_name=sc_cfg.name,
                    step_length_sec=source.step_length_sec,
                    window_duration_sec=float(w),
                    monitored_edges=source.monitored_edges,
                    monitored_region_norm_area=source.monitored_region_norm_area,
                    pcu_weights=source.pcu_weights,
                    congestion_thresholds=source.congestion_thresholds,
                )
                for w in window_sizes
            }
            collected: dict[float, list[SimulationWindowMetrics]] = {
                float(w): [] for w in window_sizes
            }

            source.open()
            try:
                while True:
                    snapshot = source.step()
                    if snapshot is None:
                        break
                    if snapshot.sim_time_sec > duration_sec:
                        break
                    for w, agg in aggregators.items():
                        completed = agg.record_step(snapshot)
                        if completed is not None:
                            collected[w].append(completed)

                for w, agg in aggregators.items():
                    flushed = agg.flush()
                    if flushed is not None:
                        collected[w].append(flushed)
            finally:
                source.close()

            for w in window_sizes:
                wf = float(w)
                sess = repo.start_session(
                    source_id=source.source_id,
                    scenario_name=scenario_name,
                    seed=seed,
                    window_size_seconds=wf,
                    duration_sec=duration_sec,
                    sumocfg_path=str(source.sumocfg_path),
                )
                obs_batch = [
                    _metrics_to_experiment_observation(
                        metrics,
                        session_id=sess.session_id,
                        source_id=source.source_id,
                        video_id=f"sumo:{scenario_name}:seed{seed}:w{round(wf)}s",
                        scenario_name=scenario_name,
                        seed=seed,
                        window_size_seconds=wf,
                    )
                    for metrics in collected[wf]
                    if metrics.window_duration_sec >= wf - 1e-6
                ]
                inserted = repo.insert_observations(obs_batch)
                repo.end_session(sess.session_id, status="completed")

                cell_counts[(scenario_name, wf)] += inserted
                cell_sessions[(scenario_name, wf)] += 1
                if obs_batch:
                    cell_sim_seconds[(scenario_name, wf)] += sum(
                        m.window_duration_sec for m in collected[wf] if m.window_duration_sec >= wf - 1e-6
                    )

    elapsed_wall = time.perf_counter() - started_wall
    cell_stats = {
        key: WindowExperimentCellRunStats(
            scenario_name=key[0],
            window_size_seconds=key[1],
            sessions_count=cell_sessions[key],
            simulated_seconds_total=round(cell_sim_seconds[key], 3),
            observations_inserted=cell_counts[key],
        )
        for key in cell_counts
    }
    return WindowExperimentRunSummary(
        db_path=repo.db_path,
        scenarios=tuple(scenarios),
        window_sizes=tuple(float(w) for w in window_sizes),
        seeds=tuple(seeds),
        duration_per_seed_sec=float(duration_sec),
        total_sessions=repo.count_sessions(),
        total_observations=repo.count_observations(),
        elapsed_wall_sec=round(elapsed_wall, 3),
        cell_stats=cell_stats,
    )


def compute_multiclass_brier_score(
    prob_matrix: np.ndarray,
    y_true: list[str],
    class_labels: tuple[str, ...] = CONGESTION_LABELS,
) -> float:
    """Compute multiclass Brier score = mean_i sum_k (p_{i,k} - y_{i,k})^2 across all classes."""
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty.")
    label_to_idx = {label: idx for idx, label in enumerate(class_labels)}
    one_hot = np.zeros((len(y_true), len(class_labels)), dtype=float)
    for row_idx, label in enumerate(y_true):
        if label not in label_to_idx:
            raise ValueError(f"Unknown label {label!r}; expected one of {class_labels}.")
        one_hot[row_idx, label_to_idx[label]] = 1.0
    squared_errors = np.sum((prob_matrix - one_hot) ** 2, axis=1)
    return float(np.mean(squared_errors))


def _fit_or_extract_rf_pipelines(
    bundle: dict[str, Any] | None,
    split_eval: SplitEvaluationResult,
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    random_state: int = 42,
) -> tuple[Any, Any]:
    """Retrieve fitted RF pipelines or fit matching CV-depth RF pipelines on train_df only."""
    feature_cols = list(feature_names)
    x_train = train_df[feature_cols]

    flow_pipe = bundle.get("flow_pipeline") if isinstance(bundle, dict) else None
    if flow_pipe is None or not hasattr(flow_pipe, "named_steps"):
        best_flow_depth = int(
            (split_eval.validation_metrics or {}).get("flow", {}).get("best_rf_max_depth", 8)
        )
        flow_pipe = _build_flow_pipeline(
            feature_names,
            max_depth=best_flow_depth,
            random_state=random_state,
        )
        flow_pipe.fit(x_train, train_df["target_next_flow_rate"].astype(float))

    cls_pipe = bundle.get("congestion_pipeline") if isinstance(bundle, dict) else None
    if cls_pipe is None or not hasattr(cls_pipe, "named_steps"):
        best_cls_depth = int(
            (split_eval.validation_metrics or {}).get("congestion", {}).get("best_rf_max_depth", 8)
        )
        cls_pipe = _build_congestion_pipeline(
            feature_names,
            max_depth=best_cls_depth,
            random_state=random_state,
        )
        cls_pipe.fit(x_train, train_df["target_next_congestion"].astype(str))

    return flow_pipe, cls_pipe


def _evaluate_uncertainty_and_calibration(
    split_eval: SplitEvaluationResult,
    bundle: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
    dataset: PreparedTrafficDataset,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> UncertaintyAndCalibrationMetrics | None:
    if split_eval.status != "TRAINED" or bundle is None or metadata is None or test_df.empty:
        return None

    advisor = SignalAdvisor()
    predictions: list[TrafficPrediction] = []
    fallbacks = 0
    high_unc_count = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        artifact_path = tmp_path / "exp_model.joblib"
        meta_path = tmp_path / "exp_metadata.json"
        save_bundle_atomically(bundle, metadata, artifact_path, meta_path)
        predictor = TrafficPredictor(artifact_path=artifact_path)

        for idx in range(len(test_df)):
            row_df = test_df.iloc[[idx]]
            pred = predictor.predict_from_features(row_df)
            rec = advisor.recommend(pred)
            predictions.append(pred)
            if rec.fallback_used:
                fallbacks += 1
            if pred.high_uncertainty:
                high_unc_count += 1

    flow_pipe, cls_pipe = _fit_or_extract_rf_pipelines(
        bundle=bundle,
        split_eval=split_eval,
        train_df=train_df,
        feature_names=dataset.feature_names,
    )

    x_test = test_df[list(dataset.feature_names)]
    transformed_flow = flow_pipe.named_steps["preprocess"].transform(x_test)
    rf_reg = flow_pipe.named_steps["model"]
    tree_preds = np.asarray([tree.predict(transformed_flow) for tree in rf_reg.estimators_])
    pred_flow_mean = np.mean(tree_preds, axis=0)
    pred_flow_std = np.std(tree_preds, axis=0)
    flow_ratios = pred_flow_std / np.maximum(pred_flow_mean, 1.0)
    flow_unc_mask = pred_flow_std > (0.35 * np.maximum(pred_flow_mean, 1.0))

    raw_probs = cls_pipe.predict_proba(x_test)
    model_classes = [str(c) for c in cls_pipe.named_steps["model"].classes_]
    aligned_probs = np.zeros((len(test_df), len(CONGESTION_LABELS)), dtype=float)
    for src_col, cls_label in enumerate(model_classes):
        if cls_label in CONGESTION_LABELS:
            dst_col = CONGESTION_LABELS.index(cls_label)
            aligned_probs[:, dst_col] = raw_probs[:, src_col]

    sorted_probs = np.sort(aligned_probs, axis=1)
    top_probs = sorted_probs[:, -1]
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    cls_unc_mask = top_probs < 0.55

    y_true_cls = test_df["target_next_congestion"].astype(str).tolist()
    y_pred_cls = [CONGESTION_LABELS[int(i)] for i in np.argmax(aligned_probs, axis=1)]
    correct_mask = np.asarray([yp == yt for yp, yt in zip(y_pred_cls, y_true_cls, strict=True)])

    brier_score = compute_multiclass_brier_score(aligned_probs, y_true_cls)
    mean_conf = float(np.mean(top_probs))
    empirical_acc = float(np.mean(correct_mask))

    high_conf_mask = ~cls_unc_mask
    low_conf_mask = cls_unc_mask
    high_conf_acc = float(np.mean(correct_mask[high_conf_mask])) if np.any(high_conf_mask) else None
    low_conf_acc = float(np.mean(correct_mask[low_conf_mask])) if np.any(low_conf_mask) else None

    n_test = len(test_df)
    return UncertaintyAndCalibrationMetrics(
        test_rows=n_test,
        pipeline_fallback_pct=round(100.0 * fallbacks / n_test, 2),
        pipeline_high_uncertainty_pct=round(100.0 * high_unc_count / n_test, 2),
        rf_median_flow_std_ratio=round(float(np.median(flow_ratios)), 4),
        rf_flow_uncertainty_rate_pct=round(float(100.0 * np.mean(flow_unc_mask)), 2),
        rf_median_top_prob=round(float(np.median(top_probs)), 4),
        rf_median_prob_margin=round(float(np.median(margins)), 4),
        rf_cls_uncertainty_rate_pct=round(float(100.0 * np.mean(cls_unc_mask)), 2),
        rf_both_uncertain_pct=round(float(100.0 * np.mean(flow_unc_mask & cls_unc_mask)), 2),
        rf_only_flow_uncertain_pct=round(float(100.0 * np.mean(flow_unc_mask & ~cls_unc_mask)), 2),
        rf_only_cls_uncertain_pct=round(float(100.0 * np.mean(~flow_unc_mask & cls_unc_mask)), 2),
        rf_multiclass_brier_score=round(brier_score, 4),
        rf_mean_confidence=round(mean_conf, 4),
        rf_empirical_accuracy=round(empirical_acc, 4),
        rf_confidence_minus_accuracy=round(mean_conf - empirical_acc, 4),
        rf_high_conf_accuracy=round(high_conf_acc, 4) if high_conf_acc is not None else None,
        rf_high_conf_count=int(np.sum(high_conf_mask)),
        rf_low_conf_accuracy=round(low_conf_acc, 4) if low_conf_acc is not None else None,
        rf_low_conf_count=int(np.sum(low_conf_mask)),
    )


def _evaluate_cell(
    repo: ExperimentRepository,
    window_size_seconds: float,
    scenario_name: str | None,
    baseline_window_sec: float = 10.0,
) -> WindowScenarioCellResult:
    label = scenario_name if scenario_name is not None else "combined"
    view = repo.scoped_view(
        window_size_seconds=window_size_seconds,
        scenario_name=scenario_name,
    )
    sessions = view.get_sessions()
    dataset = build_supervised_dataset(
        view,  # type: ignore[arg-type]
        expected_window_sec=window_size_seconds,
    )

    if dataset.valid_pairs > 0 and dataset.session_ids:
        train_df, test_df = _within_session_chronological_split(
            dataset.supervised_df,
            dataset.session_ids,
            test_fraction=config.DEFAULT_TEST_FRACTION,
        )
    else:
        train_df = pd.DataFrame()
        test_df = pd.DataFrame()

    split_eval, bundle, metadata = _evaluate_train_test_split(
        f"{label}_w{round(window_size_seconds)}s",
        dataset,
        train_df,
        test_df,
    )
    uncertainty_metrics = _evaluate_uncertainty_and_calibration(
        split_eval=split_eval,
        bundle=bundle,
        metadata=metadata,
        dataset=dataset,
        train_df=train_df,
        test_df=test_df,
    )
    sim_seconds = sum(s.duration_sec for s in sessions)
    responsiveness = ResponsivenessMetrics(
        window_size_seconds=float(window_size_seconds),
        observation_interval_sec=float(window_size_seconds),
        additional_latency_vs_10s_sec=float(window_size_seconds - baseline_window_sec),
    )

    return WindowScenarioCellResult(
        scenario_name=label,
        window_size_seconds=float(window_size_seconds),
        total_observations=dataset.total_observations,
        sessions_count=len(sessions),
        simulated_seconds_total=round(sim_seconds, 2),
        gaps_detected=dataset.gaps_detected,
        split_eval=split_eval,
        uncertainty_metrics=uncertainty_metrics,
        responsiveness=responsiveness,
    )


def evaluate_window_experiment(
    db_path: str | Path = config.SIMULATION_WINDOW_EXP_DB_PATH,
    scenarios: tuple[str, ...] | None = None,
    window_sizes: tuple[float, ...] | None = None,
) -> WindowExperimentReport:
    """Evaluate all (scenario, window_size) combinations and combined window totals."""
    repo = ExperimentRepository(db_path=db_path)
    resolved_windows = tuple(float(w) for w in (window_sizes or repo.get_window_sizes()))
    resolved_scenarios = tuple(scenarios or repo.get_scenarios())

    per_cell: dict[tuple[str, float], WindowScenarioCellResult] = {}
    combined: dict[float, WindowScenarioCellResult] = {}

    for wf in resolved_windows:
        for sc in resolved_scenarios:
            per_cell[(sc, wf)] = _evaluate_cell(repo, wf, sc)
        combined[wf] = _evaluate_cell(repo, wf, None)

    return WindowExperimentReport(
        db_path=repo.db_path,
        window_sizes=resolved_windows,
        scenarios=resolved_scenarios,
        per_cell_results=per_cell,
        combined_by_window=combined,
        total_sessions=repo.count_sessions(),
        total_observations=repo.count_observations(),
    )


__all__ = [
    "DEFAULT_EXPERIMENT_SEEDS",
    "ExperimentDatabaseManager",
    "ExperimentObservation",
    "ExperimentRepository",
    "ExperimentSession",
    "ResponsivenessMetrics",
    "UncertaintyAndCalibrationMetrics",
    "WindowExperimentCellRunStats",
    "WindowExperimentReport",
    "WindowExperimentRunSummary",
    "WindowScenarioCellResult",
    "compute_multiclass_brier_score",
    "evaluate_window_experiment",
    "run_window_size_experiment",
]
