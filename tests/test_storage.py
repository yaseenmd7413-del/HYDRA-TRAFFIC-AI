"""Tests for SQLite observation storage, provenance rules, and duplicate protection."""

from __future__ import annotations

import pytest

from src.ingestion import (
    SOURCE_TYPE_RECORDED_DATASET,
    SOURCE_TYPE_RTSP_LIVE,
    SOURCE_TYPE_WEBCAM_LIVE,
)
from src.storage import (
    DuplicateProcessingError,
    ProvenanceValidationError,
    TrafficObservation,
    TrafficRepository,
)


def test_repository_stores_and_queries_recorded_observations(
    temp_repo: TrafficRepository,
) -> None:
    session = temp_repo.start_session(
        source_id="dataset:blr_junction",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="blr_junction_abc123",
        source_uri="data/raw/blr_junction.mp4",
    )

    obs_late = TrafficObservation(
        source_id=session.source_id,
        source_type=session.source_type,
        video_id=session.video_id,
        session_id=session.session_id,
        is_live=False,
        video_timestamp_sec=20.0,
        total_vehicles=14,
        car_count=6,
        two_wheeler_count=7,
        bus_count=1,
        pcu_load=12.5,
    )
    obs_early = TrafficObservation(
        source_id=session.source_id,
        source_type=session.source_type,
        video_id=session.video_id,
        session_id=session.session_id,
        is_live=False,
        video_timestamp_sec=10.0,
        total_vehicles=9,
        car_count=4,
        two_wheeler_count=5,
        pcu_load=6.5,
    )

    temp_repo.insert_observations([obs_late, obs_early])
    temp_repo.end_session(session.session_id, status="completed")

    stored = temp_repo.get_observations(video_id="blr_junction_abc123")
    assert len(stored) == 2
    assert [row.video_timestamp_sec for row in stored] == [10.0, 20.0]
    assert stored[0].session_id == session.session_id
    assert stored[0].source_id == "dataset:blr_junction"
    assert stored[0].source_type == SOURCE_TYPE_RECORDED_DATASET
    assert stored[0].is_live is False
    assert stored[0].auto_rickshaw_count is None
    assert bool(stored[0].processing_timestamp)

    sessions = temp_repo.get_sessions(video_id="blr_junction_abc123")
    assert len(sessions) == 1
    assert sessions[0].status == "completed"
    assert sessions[0].ended_at is not None


def test_provenance_rejects_recorded_dataset_marked_as_live(
    temp_repo: TrafficRepository,
) -> None:
    with pytest.raises(ProvenanceValidationError, match="is_live=True"):
        temp_repo.start_session(
            source_id="dataset:sample",
            source_type=SOURCE_TYPE_RECORDED_DATASET,
            is_live=True,
            video_id="vid_001",
        )


def test_provenance_rejects_recorded_dataset_without_video_id(
    temp_repo: TrafficRepository,
) -> None:
    with pytest.raises(ProvenanceValidationError, match="video_id"):
        temp_repo.start_session(
            source_id="dataset:sample",
            source_type=SOURCE_TYPE_RECORDED_DATASET,
            is_live=False,
            video_id=None,
        )


def test_provenance_rejects_mismatched_session_and_observation(
    temp_repo: TrafficRepository,
) -> None:
    session = temp_repo.start_session(
        source_id="dataset:clip_a",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="clip_a_hash",
    )
    mismatched = TrafficObservation(
        source_id="dataset:clip_b",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        video_id="clip_b_hash",
        session_id=session.session_id,
        is_live=False,
        video_timestamp_sec=5.0,
    )

    with pytest.raises(ProvenanceValidationError, match="parent processing session"):
        temp_repo.insert_observation(mismatched)


def test_duplicate_video_reprocessing_blocked_by_default(
    temp_repo: TrafficRepository,
) -> None:
    session = temp_repo.start_session(
        source_id="dataset:silkboard",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="silkboard_111",
    )
    temp_repo.insert_observation(
        TrafficObservation(
            source_id=session.source_id,
            source_type=session.source_type,
            video_id=session.video_id,
            session_id=session.session_id,
            is_live=False,
            video_timestamp_sec=0.0,
            total_vehicles=10,
        )
    )
    temp_repo.end_session(session.session_id)

    with pytest.raises(DuplicateProcessingError, match="already exist"):
        temp_repo.start_session(
            source_id="dataset:silkboard",
            source_type=SOURCE_TYPE_RECORDED_DATASET,
            is_live=False,
            video_id="silkboard_111",
            replace_existing=False,
        )

    assert temp_repo.count_observations(video_id="silkboard_111") == 1


def test_duplicate_timestamp_insert_blocked_by_unique_index(
    temp_repo: TrafficRepository,
) -> None:
    session = temp_repo.start_session(
        source_id="dataset:mg_road",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="mg_road_222",
    )
    obs = TrafficObservation(
        source_id=session.source_id,
        source_type=session.source_type,
        video_id=session.video_id,
        session_id=session.session_id,
        is_live=False,
        video_timestamp_sec=12.5,
        total_vehicles=8,
    )
    temp_repo.insert_observation(obs)

    duplicate = TrafficObservation(
        source_id=session.source_id,
        source_type=session.source_type,
        video_id=session.video_id,
        session_id=session.session_id,
        is_live=False,
        video_timestamp_sec=12.5,
        total_vehicles=99,
    )
    with pytest.raises(DuplicateProcessingError, match="Duplicate observation"):
        temp_repo.insert_observation(duplicate)


def test_explicit_replace_existing_replaces_only_target_video(
    temp_repo: TrafficRepository,
) -> None:
    sess_a1 = temp_repo.start_session(
        source_id="dataset:cam1",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="video_a",
    )
    temp_repo.insert_observation(
        TrafficObservation(
            source_id=sess_a1.source_id,
            source_type=sess_a1.source_type,
            video_id="video_a",
            session_id=sess_a1.session_id,
            is_live=False,
            video_timestamp_sec=1.0,
            total_vehicles=5,
        )
    )
    temp_repo.end_session(sess_a1.session_id)

    sess_b = temp_repo.start_session(
        source_id="dataset:cam1",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="video_b",
    )
    temp_repo.insert_observation(
        TrafficObservation(
            source_id=sess_b.source_id,
            source_type=sess_b.source_type,
            video_id="video_b",
            session_id=sess_b.session_id,
            is_live=False,
            video_timestamp_sec=1.0,
            total_vehicles=20,
        )
    )
    temp_repo.end_session(sess_b.session_id)

    # Explicitly reprocess video_a
    sess_a2 = temp_repo.start_session(
        source_id="dataset:cam1",
        source_type=SOURCE_TYPE_RECORDED_DATASET,
        is_live=False,
        video_id="video_a",
        replace_existing=True,
    )
    temp_repo.insert_observation(
        TrafficObservation(
            source_id=sess_a2.source_id,
            source_type=sess_a2.source_type,
            video_id="video_a",
            session_id=sess_a2.session_id,
            is_live=False,
            video_timestamp_sec=1.0,
            total_vehicles=12,
        )
    )

    obs_a = temp_repo.get_observations(video_id="video_a")
    obs_b = temp_repo.get_observations(video_id="video_b")
    assert len(obs_a) == 1
    assert obs_a[0].total_vehicles == 12
    assert obs_a[0].session_id == sess_a2.session_id
    assert len(obs_b) == 1
    assert obs_b[0].total_vehicles == 20

    sessions_a = temp_repo.get_sessions(video_id="video_a")
    assert sessions_a[0].status == "superseded"


def test_live_camera_observations_store_continuous_records(
    temp_repo: TrafficRepository,
) -> None:
    webcam_sess = temp_repo.start_session(
        source_id="webcam:0",
        source_type=SOURCE_TYPE_WEBCAM_LIVE,
        is_live=True,
        video_id=None,
        source_uri="webcam:0",
    )
    rtsp_sess = temp_repo.start_session(
        source_id="rtsp:junction_1",
        source_type=SOURCE_TYPE_RTSP_LIVE,
        is_live=True,
        video_id=None,
        source_uri="rtsp://***:***@192.168.1.10:554/stream",
    )

    temp_repo.insert_observation(
        TrafficObservation(
            source_id="webcam:0",
            source_type=SOURCE_TYPE_WEBCAM_LIVE,
            video_id=None,
            session_id=webcam_sess.session_id,
            is_live=True,
            video_timestamp_sec=0.0,
            total_vehicles=3,
        )
    )
    temp_repo.insert_observation(
        TrafficObservation(
            source_id="rtsp:junction_1",
            source_type=SOURCE_TYPE_RTSP_LIVE,
            video_id=None,
            session_id=rtsp_sess.session_id,
            is_live=True,
            video_timestamp_sec=0.0,
            total_vehicles=18,
        )
    )

    live_rows = temp_repo.get_observations(is_live=True)
    assert len(live_rows) == 2
    assert all(row.is_live is True for row in live_rows)
    assert all(row.video_id is None for row in live_rows)
