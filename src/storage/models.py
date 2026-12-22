"""Data models and exceptions for HYDRA traffic observation storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from src.ingestion.base import (
    SOURCE_TYPE_RECORDED_DATASET,
    VALID_SOURCE_TYPES,
)


class StorageError(Exception):
    """Base exception for HYDRA storage errors."""


class ProvenanceValidationError(StorageError, ValueError):
    """Raised when an observation or session violates provenance rules."""


class DuplicateProcessingError(StorageError):
    """Raised when attempting to silently duplicate recorded video observations."""


def current_utc_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def validate_provenance(
    source_id: str,
    source_type: str,
    video_id: str | None,
    is_live: bool,
) -> None:
    """Enforce consistent recorded-vs-live provenance metadata."""
    if not source_id or not source_id.strip():
        raise ProvenanceValidationError("source_id must be a non-empty string.")
    if source_type not in VALID_SOURCE_TYPES:
        raise ProvenanceValidationError(f"Invalid source_type: {source_type!r}")
    if source_type == SOURCE_TYPE_RECORDED_DATASET:
        if is_live:
            raise ProvenanceValidationError(
                "Recorded dataset observations must never be labeled is_live=True."
            )
        if not video_id or not video_id.strip():
            raise ProvenanceValidationError(
                "Recorded dataset records must include a non-empty video_id."
            )
    elif not is_live:
        raise ProvenanceValidationError(
            f"Live camera source_type {source_type!r} must set is_live=True."
        )


@dataclass(slots=True)
class ProcessingSession:
    """Metadata describing one video or camera processing run."""

    session_id: str
    source_id: str
    source_type: str
    is_live: bool
    video_id: str | None = None
    source_uri: str | None = None
    started_at: str = field(default_factory=current_utc_iso)
    ended_at: str | None = None
    status: str = "active"
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id or not self.session_id.strip():
            raise ProvenanceValidationError("session_id must be a non-empty string.")
        validate_provenance(
            source_id=self.source_id,
            source_type=self.source_type,
            video_id=self.video_id,
            is_live=self.is_live,
        )


@dataclass(slots=True)
class TrafficObservation:
    """Single time-window traffic observation with full provenance metadata."""

    source_id: str
    source_type: str
    session_id: str
    is_live: bool
    video_timestamp_sec: float
    video_id: str | None = None
    processing_timestamp: str = field(default_factory=current_utc_iso)
    total_vehicles: int = 0
    car_count: int = 0
    two_wheeler_count: int = 0
    bus_count: int = 0
    truck_count: int = 0
    auto_rickshaw_count: int | None = None
    pcu_load: float = 0.0
    flow_rate_per_min: float = 0.0
    density_score: float = 0.0
    queue_estimate: float | None = None
    congestion_level: str | None = None
    roi_id: str | None = None
    id: int | None = None

    def __post_init__(self) -> None:
        if not self.session_id or not self.session_id.strip():
            raise ProvenanceValidationError("session_id must be a non-empty string.")
        if self.video_timestamp_sec < 0:
            raise ProvenanceValidationError("video_timestamp_sec must be >= 0.")
        if not self.processing_timestamp or not self.processing_timestamp.strip():
            raise ProvenanceValidationError("processing_timestamp must be non-empty.")
        validate_provenance(
            source_id=self.source_id,
            source_type=self.source_type,
            video_id=self.video_id,
            is_live=self.is_live,
        )
