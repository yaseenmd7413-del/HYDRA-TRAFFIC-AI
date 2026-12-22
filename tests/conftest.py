"""Shared pytest fixtures for HYDRA Stage 1A tests (synthetic test data only)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.storage import TrafficRepository


@pytest.fixture
def temp_repo(tmp_path: Path) -> TrafficRepository:
    """Provide an isolated temporary SQLite TrafficRepository for each test."""
    return TrafficRepository(db_path=tmp_path / "test_hydra.db")


@pytest.fixture
def sample_video_path(tmp_path: Path) -> Path:
    """Create a tiny 6-frame synthetic test video on disk for DatasetVideoSource tests."""
    video_path = tmp_path / "sample_traffic.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 48))
    assert writer.isOpened(), "OpenCV MJPG VideoWriter must open for synthetic test video."
    try:
        for idx in range(6):
            frame = np.full((48, 64, 3), fill_value=idx * 35, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return video_path
