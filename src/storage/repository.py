"""Repository layer for storing and querying HYDRA traffic observations."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import config
from src.ingestion.base import SOURCE_TYPE_RECORDED_DATASET
from src.storage.database import DatabaseManager
from src.storage.models import (
    DuplicateProcessingError,
    ProcessingSession,
    ProvenanceValidationError,
    StorageError,
    TrafficObservation,
    current_utc_iso,
    validate_provenance,
)


def _row_to_session(row: sqlite3.Row) -> ProcessingSession:
    return ProcessingSession(
        session_id=row["session_id"],
        source_id=row["source_id"],
        source_type=row["source_type"],
        video_id=row["video_id"],
        is_live=bool(row["is_live"]),
        source_uri=row["source_uri"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        status=row["status"],
        notes=row["notes"],
    )


def _row_to_observation(row: sqlite3.Row) -> TrafficObservation:
    return TrafficObservation(
        id=row["id"],
        source_id=row["source_id"],
        source_type=row["source_type"],
        video_id=row["video_id"],
        session_id=row["session_id"],
        is_live=bool(row["is_live"]),
        video_timestamp_sec=row["video_timestamp_sec"],
        processing_timestamp=row["processing_timestamp"],
        total_vehicles=row["total_vehicles"],
        car_count=row["car_count"],
        two_wheeler_count=row["two_wheeler_count"],
        bus_count=row["bus_count"],
        truck_count=row["truck_count"],
        auto_rickshaw_count=row["auto_rickshaw_count"],
        pcu_load=row["pcu_load"],
        flow_rate_per_min=row["flow_rate_per_min"],
        density_score=row["density_score"],
        queue_estimate=row["queue_estimate"],
        congestion_level=row["congestion_level"],
        roi_id=row["roi_id"],
    )


class TrafficRepository:
    """High-level SQLite storage API with duplicate video reprocessing protection."""

    def __init__(self, db_path: str | Path = config.DB_PATH) -> None:
        self._db = DatabaseManager(db_path=db_path)
        self._db.initialize()

    @property
    def db_path(self) -> Path:
        """Path to the backing SQLite file."""
        return self._db.db_path

    def has_video_observations(
        self,
        video_id: str,
        source_id: str | None = None,
    ) -> bool:
        """Return True if recorded observations already exist for video_id."""
        query = (
            "SELECT 1 FROM traffic_observations "
            "WHERE is_live = 0 AND video_id = ?"
        )
        params: list[Any] = [video_id]
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        query += " LIMIT 1;"

        with self._db.connect() as conn:
            row = conn.execute(query, params).fetchone()
            return row is not None

    def start_session(
        self,
        source_id: str,
        source_type: str,
        is_live: bool,
        video_id: str | None = None,
        source_uri: str | None = None,
        session_id: str | None = None,
        replace_existing: bool = False,
        notes: str | None = None,
    ) -> ProcessingSession:
        """Create a processing session and guard against silent video duplicates."""
        validate_provenance(
            source_id=source_id,
            source_type=source_type,
            video_id=video_id,
            is_live=is_live,
        )
        resolved_session_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        session = ProcessingSession(
            session_id=resolved_session_id,
            source_id=source_id.strip(),
            source_type=source_type,
            video_id=video_id.strip() if video_id else None,
            is_live=is_live,
            source_uri=source_uri,
            notes=notes,
        )

        with self._db.connect() as conn:
            if source_type == SOURCE_TYPE_RECORDED_DATASET and session.video_id:
                existing = conn.execute(
                    """
                    SELECT 1 FROM traffic_observations
                    WHERE is_live = 0 AND source_id = ? AND video_id = ?
                    LIMIT 1;
                    """,
                    (session.source_id, session.video_id),
                ).fetchone()
                if existing is not None:
                    if not replace_existing:
                        raise DuplicateProcessingError(
                            f"Recorded observations already exist for source_id={session.source_id!r}, "
                            f"video_id={session.video_id!r}. Pass replace_existing=True to overwrite "
                            "prior observations explicitly."
                        )
                    # Explicitly remove prior observations for this video and supersede old sessions.
                    conn.execute(
                        """
                        DELETE FROM traffic_observations
                        WHERE is_live = 0 AND source_id = ? AND video_id = ?;
                        """,
                        (session.source_id, session.video_id),
                    )
                    conn.execute(
                        """
                        UPDATE processing_sessions
                        SET status = 'superseded'
                        WHERE is_live = 0 AND source_id = ? AND video_id = ?
                          AND status != 'superseded';
                        """,
                        (session.source_id, session.video_id),
                    )

            conn.execute(
                """
                INSERT INTO processing_sessions (
                    session_id, source_id, source_type, video_id, is_live,
                    source_uri, started_at, ended_at, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session.session_id,
                    session.source_id,
                    session.source_type,
                    session.video_id,
                    int(session.is_live),
                    session.source_uri,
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
        """Mark a processing session as completed or failed."""
        if status not in {"completed", "failed", "superseded"}:
            raise ValueError(f"Unsupported session end status: {status!r}")
        with self._db.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE processing_sessions
                SET ended_at = ?, status = ?, notes = COALESCE(?, notes)
                WHERE session_id = ?;
                """,
                (current_utc_iso(), status, notes, session_id),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown session_id: {session_id!r}")

    def _validate_observation_matches_session(
        self,
        conn: sqlite3.Connection,
        obs: TrafficObservation,
    ) -> None:
        row = conn.execute(
            """
            SELECT source_id, source_type, video_id, is_live
            FROM processing_sessions
            WHERE session_id = ?;
            """,
            (obs.session_id,),
        ).fetchone()
        if row is None:
            raise StorageError(
                f"Cannot insert observation for unknown session_id {obs.session_id!r}."
            )
        if (
            row["source_id"] != obs.source_id
            or row["source_type"] != obs.source_type
            or row["video_id"] != obs.video_id
            or bool(row["is_live"]) != obs.is_live
        ):
            raise ProvenanceValidationError(
                "Observation provenance must match its parent processing session."
            )

    def _insert_one(
        self,
        conn: sqlite3.Connection,
        obs: TrafficObservation,
    ) -> int:
        self._validate_observation_matches_session(conn, obs)
        try:
            cursor = conn.execute(
                """
                INSERT INTO traffic_observations (
                    source_id, source_type, video_id, session_id, is_live,
                    video_timestamp_sec, processing_timestamp,
                    total_vehicles, car_count, two_wheeler_count, bus_count,
                    truck_count, auto_rickshaw_count, pcu_load,
                    flow_rate_per_min, density_score, queue_estimate,
                    congestion_level, roi_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    obs.source_id,
                    obs.source_type,
                    obs.video_id,
                    obs.session_id,
                    int(obs.is_live),
                    round(obs.video_timestamp_sec, 6),
                    obs.processing_timestamp,
                    obs.total_vehicles,
                    obs.car_count,
                    obs.two_wheeler_count,
                    obs.bus_count,
                    obs.truck_count,
                    obs.auto_rickshaw_count,
                    obs.pcu_load,
                    obs.flow_rate_per_min,
                    obs.density_score,
                    obs.queue_estimate,
                    obs.congestion_level,
                    obs.roi_id,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateProcessingError(
                f"Duplicate observation rejected for source_id={obs.source_id!r}, "
                f"video_id={obs.video_id!r}, video_timestamp_sec={obs.video_timestamp_sec}."
            ) from exc

        row_id = int(cursor.lastrowid)
        obs.id = row_id
        return row_id

    def insert_observation(self, observation: TrafficObservation) -> int:
        """Persist a single traffic observation and return its generated row ID."""
        with self._db.connect() as conn:
            return self._insert_one(conn, observation)

    def insert_observations(
        self,
        observations: Sequence[TrafficObservation],
    ) -> list[int]:
        """Persist multiple traffic observations atomically in one transaction."""
        if not observations:
            return []
        with self._db.connect() as conn:
            return [self._insert_one(conn, obs) for obs in observations]

    def get_sessions(
        self,
        source_id: str | None = None,
        video_id: str | None = None,
    ) -> list[ProcessingSession]:
        """Return processing sessions ordered from oldest to newest."""
        query = "SELECT * FROM processing_sessions WHERE 1=1"
        params: list[Any] = []
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        if video_id is not None:
            query += " AND video_id = ?"
            params.append(video_id)
        query += " ORDER BY started_at ASC, session_id ASC;"

        with self._db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row_to_session(row) for row in rows]

    def get_observations(
        self,
        source_id: str | None = None,
        video_id: str | None = None,
        session_id: str | None = None,
        is_live: bool | None = None,
        limit: int | None = None,
    ) -> list[TrafficObservation]:
        """Fetch traffic observations chronologically with optional provenance filters."""
        query = "SELECT * FROM traffic_observations WHERE 1=1"
        params: list[Any] = []
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        if video_id is not None:
            query += " AND video_id = ?"
            params.append(video_id)
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if is_live is not None:
            query += " AND is_live = ?"
            params.append(int(is_live))

        query += " ORDER BY video_timestamp_sec ASC, id ASC"
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be >= 1 when provided.")
            query += " LIMIT ?"
            params.append(limit)
        query += ";"

        with self._db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row_to_observation(row) for row in rows]

    def count_observations(
        self,
        source_id: str | None = None,
        video_id: str | None = None,
        is_live: bool | None = None,
    ) -> int:
        """Count stored observations matching optional provenance filters."""
        query = "SELECT COUNT(*) AS cnt FROM traffic_observations WHERE 1=1"
        params: list[Any] = []
        if source_id is not None:
            query += " AND source_id = ?"
            params.append(source_id)
        if video_id is not None:
            query += " AND video_id = ?"
            params.append(video_id)
        if is_live is not None:
            query += " AND is_live = ?"
            params.append(int(is_live))
        query += ";"

        with self._db.connect() as conn:
            row = conn.execute(query, params).fetchone()
            return int(row["cnt"])
