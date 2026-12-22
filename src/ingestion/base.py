"""Base interfaces and data structures for interchangeable HYDRA video sources."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

import cv2
import numpy as np

SOURCE_TYPE_RECORDED_DATASET = "recorded_dataset"
SOURCE_TYPE_WEBCAM_LIVE = "webcam_live"
SOURCE_TYPE_RTSP_LIVE = "rtsp_live"

VALID_SOURCE_TYPES = frozenset(
    {
        SOURCE_TYPE_RECORDED_DATASET,
        SOURCE_TYPE_WEBCAM_LIVE,
        SOURCE_TYPE_RTSP_LIVE,
    }
)


class VideoSourceError(Exception):
    """Base exception for video ingestion failures."""


class VideoSourceConnectionError(VideoSourceError):
    """Raised when a video file or live camera stream cannot be opened or reconnected."""


class VideoReadError(VideoSourceError):
    """Raised when reading frames from an active video source fails unrecoverably."""


@dataclass(slots=True)
class FramePacket:
    """Standardized frame payload yielded by all HYDRA video sources."""

    frame: np.ndarray
    frame_index: int
    source_id: str
    source_type: str
    video_id: str | None
    is_live: bool
    video_timestamp_sec: float
    captured_at_utc: str
    fps: float


CaptureFactory = Callable[[Any], Any]


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def resize_frame(
    frame: np.ndarray,
    target_size: tuple[int, int] | None,
) -> np.ndarray:
    """Resize a BGR frame to (width, height) when target_size is configured."""
    if target_size is None:
        return frame
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size dimensions must be positive, got {target_size}")
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


class VideoSource(ABC):
    """Common interface for dataset videos, USB webcams, and RTSP IP cameras."""

    def __init__(
        self,
        source_id: str,
        source_type: str,
        is_live: bool,
        target_size: tuple[int, int] | None = None,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        if not source_id or not source_id.strip():
            raise ValueError("source_id must be a non-empty string.")
        if source_type not in VALID_SOURCE_TYPES:
            raise ValueError(f"Unsupported source_type: {source_type!r}")
        if source_type == SOURCE_TYPE_RECORDED_DATASET and is_live:
            raise ValueError("Recorded dataset sources must never set is_live=True.")

        self.source_id = source_id.strip()
        self.source_type = source_type
        self.is_live = is_live
        self.target_size = target_size
        self._capture_factory: CaptureFactory = capture_factory or cv2.VideoCapture
        self._capture: Any | None = None
        self._is_opened = False
        self._frame_index = 0

    @property
    def video_id(self) -> str | None:
        """Identifier of the recorded video, or None for live camera streams."""
        return None

    @property
    def is_opened(self) -> bool:
        """Return True when the underlying capture stream is open."""
        return self._is_opened and self._capture is not None

    @property
    @abstractmethod
    def fps(self) -> float:
        """Effective frames-per-second reported or configured for this source."""

    @abstractmethod
    def open(self) -> None:
        """Open the video source and prepare it for frame-by-frame reading."""

    @abstractmethod
    def read_frame(self) -> FramePacket | None:
        """Read the next frame packet, or return None at end-of-stream."""

    def _skip_one_frame(self) -> bool:
        """Advance one frame without decoding/resizing when supported; return False at EOF."""
        if self._capture is not None and hasattr(self._capture, "grab"):
            return bool(self._capture.grab())
        packet = self.read_frame()
        return packet is not None

    def iter_frames(
        self,
        frame_stride: int = 1,
        max_frames: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[FramePacket]:
        """Yield frames one at a time so entire videos are never loaded into RAM."""
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1.")
        if max_frames is not None and max_frames < 0:
            raise ValueError("max_frames must be >= 0 when specified.")

        if not self.is_opened:
            self.open()

        yielded = 0
        try:
            while max_frames is None or yielded < max_frames:
                if stop_event is not None and stop_event.is_set():
                    break
                packet = self.read_frame()
                if packet is None:
                    break
                yield packet
                yielded += 1

                if max_frames is not None and yielded >= max_frames:
                    break

                # Skip intermediate frames to save CPU on slower laptops
                for _ in range(frame_stride - 1):
                    if stop_event is not None and stop_event.is_set():
                        return
                    if not self._skip_one_frame():
                        return
                    self._frame_index += 1
        finally:
            self.release()

    def release(self) -> None:
        """Release the underlying OpenCV capture object safely."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
                self._is_opened = False

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
