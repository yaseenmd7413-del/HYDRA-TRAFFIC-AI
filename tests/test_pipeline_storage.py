"""Integration tests for Stage 1B pipeline -> SQLite storage using synthetic fixtures."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from src.analytics import QueueROI, RoadROI, TrafficWindowAggregator
from src.detection import (
    Detection,
    IoUVehicleTracker,
    TrafficProcessingPipeline,
    YOLOVehicleDetector,
)
from src.ingestion import SOURCE_TYPE_RECORDED_DATASET, DatasetVideoSource
from src.storage import DuplicateProcessingError, TrafficRepository


def test_pipeline_streams_dataset_video_and_persists_to_sqlite(
    sample_video_path: Path,
    temp_repo: TrafficRepository,
) -> None:
    # Mock detector responses per sampled frame (synthetic test only)
    detector = YOLOVehicleDetector(model_loader=lambda _p: Mock())
    detector.detect = Mock(
        side_effect=[
            [Detection((40, 60, 120, 140), 2, "car", 0.9)],
            [Detection((45, 60, 125, 140), 2, "car", 0.91)],
            [Detection((50, 60, 130, 140), 2, "car", 0.92)],
        ]
    )

    road_roi = RoadROI.from_box("test_road", 0.0, 0.0, 1.0, 1.0)
    queue_roi = QueueROI.from_box("test_queue", 0.0, 0.0, 1.0, 1.0)
    tracker = IoUVehicleTracker(min_hits=2, road_roi=road_roi)
    aggregator = TrafficWindowAggregator(
        window_duration_sec=0.25,
        road_roi=road_roi,
        queue_roi=queue_roi,
    )
    pipeline = TrafficProcessingPipeline(
        detector=detector,
        tracker=tracker,
        aggregator=aggregator,
        repository=temp_repo,
        frame_stride=2,  # 6 frames at stride 2 -> 3 sampled frames
    )

    source = DatasetVideoSource(
        video_path=sample_video_path,
        source_id="dataset:synthetic_clip",
        target_size=(320, 180),
    )
    result = pipeline.process_source(source)

    assert result.benchmark.frames_sampled == 3
    assert result.benchmark.windows_written >= 1
    assert result.benchmark.total_counted_vehicles == 1
    assert result.benchmark.peak_rss_mb > 0.0
    assert "auto_rickshaw" in result.capabilities.unsupported_classes

    stored = temp_repo.get_observations(session_id=result.session_id)
    assert len(stored) == result.benchmark.windows_written
    assert sum(row.total_vehicles for row in stored) == 1
    assert all(row.source_id == "dataset:synthetic_clip" for row in stored)
    assert all(row.source_type == SOURCE_TYPE_RECORDED_DATASET for row in stored)
    assert all(row.is_live is False for row in stored)
    assert all(row.auto_rickshaw_count is None for row in stored)

    # Reprocessing same dataset video without replace_existing=True must be blocked
    source_again = DatasetVideoSource(
        video_path=sample_video_path,
        source_id="dataset:synthetic_clip",
        target_size=(320, 180),
    )
    detector.detect = Mock(return_value=[])
    with pytest.raises(DuplicateProcessingError, match="already exist"):
        pipeline.process_source(source_again)
    source_again.release()
