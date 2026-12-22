"""SQLite connection management and schema initialization for HYDRA."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import config

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS processing_sessions (
    session_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (
        source_type IN ('recorded_dataset', 'webcam_live', 'rtsp_live')
    ),
    video_id TEXT,
    is_live INTEGER NOT NULL CHECK (is_live IN (0, 1)),
    source_uri TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'completed', 'failed', 'superseded')
    ),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS traffic_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (
        source_type IN ('recorded_dataset', 'webcam_live', 'rtsp_live')
    ),
    video_id TEXT,
    session_id TEXT NOT NULL,
    is_live INTEGER NOT NULL CHECK (is_live IN (0, 1)),
    video_timestamp_sec REAL NOT NULL CHECK (video_timestamp_sec >= 0.0),
    processing_timestamp TEXT NOT NULL,
    total_vehicles INTEGER NOT NULL DEFAULT 0,
    car_count INTEGER NOT NULL DEFAULT 0,
    two_wheeler_count INTEGER NOT NULL DEFAULT 0,
    bus_count INTEGER NOT NULL DEFAULT 0,
    truck_count INTEGER NOT NULL DEFAULT 0,
    auto_rickshaw_count INTEGER,
    pcu_load REAL NOT NULL DEFAULT 0.0,
    flow_rate_per_min REAL NOT NULL DEFAULT 0.0,
    density_score REAL NOT NULL DEFAULT 0.0,
    queue_estimate REAL,
    congestion_level TEXT,
    roi_id TEXT,
    FOREIGN KEY (session_id) REFERENCES processing_sessions(session_id) ON DELETE CASCADE
);

-- Prevent silent duplicate historical records when reprocessing the same video.
CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_recorded_observation
ON traffic_observations (source_id, video_id, video_timestamp_sec)
WHERE is_live = 0 AND video_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_observations_lookup
ON traffic_observations (source_id, video_id, video_timestamp_sec);

CREATE INDEX IF NOT EXISTS idx_observations_session
ON traffic_observations (session_id, id);
"""


class DatabaseManager:
    """Manages SQLite database initialization and connections."""

    def __init__(self, db_path: str | Path = config.DB_PATH) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with foreign keys enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def initialize(self) -> None:
        """Create required HYDRA tables and indexes if they do not exist."""
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)
