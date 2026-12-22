"""USB / built-in webcam video input source for HYDRA Phase 2 deployment."""

from __future__ import annotations

from typing import Any

import cv2

import config
from src.ingestion._live_base import LiveVideoSource
from src.ingestion.base import (
    SOURCE_TYPE_WEBCAM_LIVE,
    CaptureFactory,
    VideoSourceConnectionError,
)


class WebcamSource(LiveVideoSource):
    """Reads live frames from a local USB or built-in camera device index."""

    def __init__(
        self,
        camera_index: int = 0,
        source_id: str | None = None,
        target_size: tuple[int, int] | None = (
            config.DEFAULT_FRAME_WIDTH,
            config.DEFAULT_FRAME_HEIGHT,
        ),
        fallback_fps: float = config.DEFAULT_FALLBACK_FPS,
        reconnect_attempts: int = config.DEFAULT_RECONNECT_ATTEMPTS,
        reconnect_delay_sec: float = config.DEFAULT_RECONNECT_DELAY_SEC,
        max_consecutive_failures: int = config.DEFAULT_MAX_CONSECUTIVE_READ_FAILURES,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be >= 0.")
        self.camera_index = camera_index
        resolved_source_id = source_id or f"webcam:{camera_index}"
        super().__init__(
            source_id=resolved_source_id,
            source_type=SOURCE_TYPE_WEBCAM_LIVE,
            target_size=target_size,
            fallback_fps=fallback_fps,
            reconnect_attempts=reconnect_attempts,
            reconnect_delay_sec=reconnect_delay_sec,
            max_consecutive_failures=max_consecutive_failures,
            capture_factory=capture_factory,
        )

    def _describe_target(self) -> str:
        return f"webcam index {self.camera_index}"

    def _create_opened_capture(self) -> Any:
        capture = self._capture_factory(self.camera_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise VideoSourceConnectionError(
                f"Could not open webcam at index {self.camera_index}."
            )
        # Keep webcam buffer small to reduce latency on CPU inference.
        if hasattr(capture, "set") and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture
