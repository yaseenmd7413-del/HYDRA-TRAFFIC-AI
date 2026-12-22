"""Factory helper to switch video input sources via configuration."""

from __future__ import annotations

from typing import Any

from src.ingestion.base import (
    SOURCE_TYPE_RECORDED_DATASET,
    SOURCE_TYPE_RTSP_LIVE,
    SOURCE_TYPE_WEBCAM_LIVE,
    VideoSource,
)
from src.ingestion.dataset_source import DatasetVideoSource
from src.ingestion.rtsp_source import RTSPCameraSource
from src.ingestion.webcam_source import WebcamSource

_SOURCE_REGISTRY: dict[str, type[VideoSource]] = {
    "dataset": DatasetVideoSource,
    SOURCE_TYPE_RECORDED_DATASET: DatasetVideoSource,
    "webcam": WebcamSource,
    SOURCE_TYPE_WEBCAM_LIVE: WebcamSource,
    "rtsp": RTSPCameraSource,
    SOURCE_TYPE_RTSP_LIVE: RTSPCameraSource,
}


def create_video_source(source_type: str, **kwargs: Any) -> VideoSource:
    """Instantiate a configured VideoSource without altering downstream pipeline code."""
    key = source_type.strip().lower()
    source_cls = _SOURCE_REGISTRY.get(key)
    if source_cls is None:
        supported = ", ".join(sorted(_SOURCE_REGISTRY))
        raise ValueError(
            f"Unknown video source_type {source_type!r}. Expected one of: {supported}"
        )
    return source_cls(**kwargs)
