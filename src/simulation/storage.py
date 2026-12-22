"""Isolated SQLite storage for HYDRA SUMO simulation runs (hydra_simulation.db)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import config
from src.simulation.models import (
    SUMO_SOURCE_TYPE,
    SimulatedTrafficObservation,
    SimulationError,
    SimulationProvenanceError,
    SimulationSession,
    utc_now_iso,
    validate_simulation_provenance,
)

_SIM_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS simulation_sessions (
    session_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type = 'sumo_simulation'),
    scenario_name TEXT NOT NULL,
    is_live INTEGER NOT NULL CHECK (is_live = 0),
    is_simulated INTEGER NOT NULL CHECK (is_simulated = 1),
    config_path TEXT,
    step_length_sec REAL NOT NULL,
    window_duration_sec REAL NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'completed', 'failed')
    ),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS simulated_traffic_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type = 'sumo_simulation'),
    video_id TEXT,
    session_id TEXT NOT NULL,
    is_live INTEGER NOT NULL CHECK (is_live = 0),
    is_simulated INTEGER NOT NULL CHECK (is_simulated = 1),
    sim_timestamp_sec REAL NOT NULL CHECK (sim_timestamp_sec >= 0.0),
    processing_timestamp TEXT NOT NULL,
    total_vehicles INTEGER NOT NULL DEFAULT 0,
    car_count INTEGER NOT NULL DEFAULT 0,
    two_wheeler_count INTEGER NOT NULL DEFAULT 0,
    auto_rickshaw_count INTEGER NOT NULL DEFAULT 0,
    bus_count INTEGER NOT NULL DEFAULT 0,
    truck_count INTEGER NOT NULL DEFAULT 0,
    other_count INTEGER NOT NULL DEFAULT 0,
    mean_active_vehicles REAL NOT NULL DEFAULT 0.0,
    mean_speed_mps REAL NOT NULL DEFAULT 0.0,
    halting_vehicles REAL NOT NULL DEFAULT 0.0,
    pcu_load REAL NOT NULL DEFAULT 0.0,
    flow_rate_per_min REAL NOT NULL DEFAULT 0.0,
    density_score REAL NOT NULL DEFAULT 0.0,
    queue_estimate REAL NOT NULL DEFAULT 0.0,
    congestion_level TEXT NOT NULL,
    roi_id TEXT,
    FOREIGN KEY (session_id) REFERENCES simulation_sessions(session_id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_sim_session_ts
ON simulated_traffic_observations (session_id, sim_timestamp_sec);

CREATE INDEX IF NOT EXISTS idx_sim_obs_lookup
ON simulated_traffic_observations (source_id, session_id, sim_timestamp_sec);
"""


def _ensure_isolated_db_path(db_path: Path, real_db_path: Path = config.DB_PATH) -> None:
    if db_path.resolve() == real_db_path.resolve():
        raise SimulationProvenanceError(
            f"Simulation storage cannot target the real traffic database ({real_db_path})."
        )


def _row_to_session(row: sqlite3.Row) -> SimulationSession:
    return SimulationSession(
        session_id=row["session_id"],
        source_id=row["source_id"],
        source_type=row["source_type"],
        scenario_name=row["scenario_name"],
        is_live=bool(row["is_live"]),
        is_simulated=bool(row["is_simulated"]),
        config_path=row["config_path"],
        step_length_sec=row["step_length_sec"],
        window_duration_sec=row["window_duration_sec"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        status=row["status"],
        notes=row["notes"],
    )


def _row_to_observation(row: sqlite3.Row) -> SimulatedTrafficObservation:
    return SimulatedTrafficObservation(
        id=row["id"],
        source_id=row["source_id"],
        source_type=row["source_type"],
        video_id=row["video_id"],
        session_id=row["session_id"],
        is_live=bool(row["is_live"]),
        is_simulated=bool(row["is_simulated"]),
        video_timestamp_sec=row["sim_timestamp_sec"],
        processing_timestamp=row["processing_timestamp"],
        total_vehicles=row["total_vehicles"],
        car_count=row["car_count"],
        two_wheeler_count=row["two_wheeler_count"],
        auto_rickshaw_count=row["auto_rickshaw_count"],
        bus_count=row["bus_count"],
        truck_count=row["truck_count"],
        other_count=row["other_count"],
        mean_active_vehicles=row["mean_active_vehicles"],
        mean_speed_mps=row["mean_speed_mps"],
        halting_vehicles=row["halting_vehicles"],
        pcu_load=row["pcu_load"],
        flow_rate_per_min=row["flow_rate_per_min"],
        density_score=row["density_score"],
        queue_estimate=row["queue_estimate"],
        congestion_level=row["congestion_level"],
        roi_id=row["roi_id"],
    )


class SimulationDatabaseManager:
    """Manages SQLite connections strictly for simulated traffic observations."""

    def __init__(
        self,
        db_path: str | Path = config.SIMULATION_DB_PATH,
        real_db_path: str | Path = config.DB_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        _ensure_isolated_db_path(self.db_path, Path(real_db_path))

    @contextmanager
    def session_connection(self) -> Iterator[sqlite3.Connection]:
        """Open a managed SQLite connection that commits and always closes."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create simulation tables and indexes if they do not exist."""
        with self.session_connection() as conn:
            conn.executescript(_SIM_SCHEMA_SQL)


class SimulationRepository:
    """Repository for storing and querying SUMO simulation observations in isolation."""

    def __init__(
        self,
        db_path: str | Path = config.SIMULATION_DB_PATH,
        real_db_path: str | Path = config.DB_PATH,
    ) -> None:
        self._db = SimulationDatabaseManager(db_path=db_path, real_db_path=real_db_path)
        self._db.initialize()

    @property
    def db_path(self) -> Path:
        """Path to the isolated simulation SQLite database."""
        return self._db.db_path

    def start_session(
        self,
        source_id: str,
        scenario_name: str,
        config_path: str | None = None,
        step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
        window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
        session_id: str | None = None,
        notes: str | None = None,
    ) -> SimulationSession:
        """Create a new simulation session with strict simulated provenance."""
        validate_simulation_provenance(
            source_id=source_id,
            source_type=SUMO_SOURCE_TYPE,
            is_live=False,
            is_simulated=True,
        )
        resolved_id = session_id or f"sim_{uuid.uuid4().hex[:12]}"
        session = SimulationSession(
            session_id=resolved_id,
            source_id=source_id.strip(),
            scenario_name=scenario_name.strip(),
            config_path=config_path,
            step_length_sec=float(step_length_sec),
            window_duration_sec=float(window_duration_sec),
            notes=notes,
        )
        with self._db.session_connection() as conn:
            conn.execute(
                """
                INSERT INTO simulation_sessions (
                    session_id, source_id, source_type, scenario_name,
                    is_live, is_simulated, config_path, step_length_sec,
                    window_duration_sec, started_at, ended_at, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session.session_id,
                    session.source_id,
                    session.source_type,
                    session.scenario_name,
                    0,
                    1,
                    session.config_path,
                    session.step_length_sec,
                    session.window_duration_sec,
                    session.started_at,
                    session.ended_at,
                    session.status,
                    session.notes,
                ),
            )
        return session

    def end_session(
        self,
        session_id: str,
        status: str = "completed",
        notes: str | None = None,
    ) -> None:
        """Finalize a simulation session as completed or failed."""
        if status not in {"completed", "failed"}:
            raise ValueError(f"Unsupported simulation session status: {status!r}")
        with self._db.session_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE simulation_sessions
                SET ended_at = ?, status = ?, notes = COALESCE(?, notes)
                WHERE session_id = ?;
                """,
                (utc_now_iso(), status, notes, session_id),
            )
            if cursor.rowcount == 0:
                raise SimulationError(f"Unknown simulation session_id: {session_id!r}")

    def _insert_one(
        self,
        conn: sqlite3.Connection,
        obs: SimulatedTrafficObservation,
    ) -> int:
        row = conn.execute(
            "SELECT source_id FROM simulation_sessions WHERE session_id = ?;",
            (obs.session_id,),
        ).fetchone()
        if row is None:
            raise SimulationError(
                f"Cannot insert observation for unknown simulation session {obs.session_id!r}."
            )
        if row["source_id"] != obs.source_id:
            raise SimulationProvenanceError(
                "Simulated observation source_id must match its parent simulation session."
            )
        cursor = conn.execute(
            """
            INSERT INTO simulated_traffic_observations (
                source_id, source_type, video_id, session_id, is_live, is_simulated,
                sim_timestamp_sec, processing_timestamp,
                total_vehicles, car_count, two_wheeler_count, auto_rickshaw_count,
                bus_count, truck_count, other_count, mean_active_vehicles,
                mean_speed_mps, halting_vehicles, pcu_load, flow_rate_per_min,
                density_score, queue_estimate, congestion_level, roi_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                obs.source_id,
                SUMO_SOURCE_TYPE,
                obs.video_id,
                obs.session_id,
                0,
                1,
                round(obs.video_timestamp_sec, 6),
                obs.processing_timestamp,
                obs.total_vehicles,
                obs.car_count,
                obs.two_wheeler_count,
                obs.auto_rickshaw_count,
                obs.bus_count,
                obs.truck_count,
                obs.other_count,
                obs.mean_active_vehicles,
                obs.mean_speed_mps,
                obs.halting_vehicles,
                obs.pcu_load,
                obs.flow_rate_per_min,
                obs.density_score,
                obs.queue_estimate,
                obs.congestion_level,
                obs.roi_id,
            ),
        )
        row_id = int(cursor.lastrowid)
        obs.id = row_id
        return row_id

    def insert_observation(self, observation: SimulatedTrafficObservation) -> int:
        """Persist a single simulated observation into hydra_simulation.db."""
        with self._db.session_connection() as conn:
            return self._insert_one(conn, observation)

    def insert_observations(
        self,
        observations: Sequence[SimulatedTrafficObservation],
    ) -> list[int]:
        """Persist multiple simulated observations atomically."""
        if not observations:
            return []
        with self._db.session_connection() as conn:
            return [self._insert_one(conn, obs) for obs in observations]

    def get_sessions(
        self,
        source_id: str | None = None,
    ) -> list[SimulationSession]:
        """Return simulation sessions ordered chronologically."""
        query = "SELECT * FROM simulation_sessions WHERE 1=1"
        params: list[Any] = []
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        query += " ORDER BY started_at ASC, session_id ASC;"

        with self._db.session_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row_to_session(r) for r in rows]

    def get_observations(
        self,
        source_id: str | None = None,
        session_id: str | None = None,
        limit: int | None = None,
    ) -> list[SimulatedTrafficObservation]:
        """Fetch simulated traffic observations chronologically."""
        query = "SELECT * FROM simulated_traffic_observations WHERE 1=1"
        params: list[Any] = []
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY sim_timestamp_sec ASC, id ASC"
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be >= 1 when provided.")
            query += " LIMIT ?"
            params.append(limit)
        query += ";"

        with self._db.session_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row_to_observation(r) for r in rows]

    def count_observations(self, session_id: str | None = None) -> int:
        """Count simulated observations in hydra_simulation.db."""
        query = "SELECT COUNT(*) AS cnt FROM simulated_traffic_observations WHERE 1=1"
        params: list[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        query += ";"
        with self._db.session_connection() as conn:
            row = conn.execute(query, params).fetchone()
            return int(row["cnt"])
