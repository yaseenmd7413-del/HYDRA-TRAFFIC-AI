"""Interchangeable video input sources for HYDRA TRAFFIC AI."""

from src.ingestion.base import (
    SOURCE_TYPE_RECORDED_DATASET,
    SOURCE_TYPE_RTSP_LIVE,
    SOURCE_TYPE_WEBCAM_LIVE,
    VALID_SOURCE_TYPES,
    FramePacket,
    VideoReadError,
    VideoSource,
    VideoSourceConnectionError,
    VideoSourceError,
)
from src.ingestion.dataset_source import DatasetVideoSource, compute_video_id
from src.ingestion.factory import create_video_source
from src.ingestion.rtsp_source import RTSPCameraSource, mask_rtsp_credentials
from src.ingestion.webcam_source import WebcamSource

__all__ = [
    "SOURCE_TYPE_RECORDED_DATASET",
    "SOURCE_TYPE_RTSP_LIVE",
    "SOURCE_TYPE_WEBCAM_LIVE",
    "VALID_SOURCE_TYPES",
    "DatasetVideoSource",
    "FramePacket",
    "RTSPCameraSource",
    "VideoReadError",
    "VideoSource",
    "VideoSourceConnectionError",
    "VideoSourceError",
    "WebcamSource",
    "compute_video_id",
    "create_video_source",
    "mask_rtsp_credentials",
]
