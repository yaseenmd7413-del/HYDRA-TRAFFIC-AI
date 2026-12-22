"""Shared base behavior for live camera video sources (USB webcam and RTSP)."""

from __future__ import annotations

import time
from abc import abstractmethod
from typing import Any

import cv2

import config
from src.ingestion.base import (
    CaptureFactory,
    FramePacket,
    VideoReadError,
    VideoSource,
    VideoSourceConnectionError,
    resize_frame,
    utc_now_iso,
)


class LiveVideoSource(VideoSource):
    """Shared live-stream handling with elapsed timestamps and bounded reconnection."""

    def __init__(
        self,
        source_id: str,
        source_type: str,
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
        super().__init__(
            source_id=source_id,
            source_type=source_type,
            is_live=True,
            target_size=target_size,
            capture_factory=capture_factory,
        )
        if fallback_fps <= 0:
            raise ValueError("fallback_fps must be > 0.")
        if reconnect_attempts < 0:
            raise ValueError("reconnect_attempts must be >= 0.")
        if reconnect_delay_sec < 0:
            raise ValueError("reconnect_delay_sec must be >= 0.")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1.")

        self._fallback_fps = float(fallback_fps)
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay_sec = reconnect_delay_sec
        self._max_consecutive_failures = max_consecutive_failures
        self._fps = self._fallback_fps
        self._stream_started_monotonic: float | None = None
        self.reconnect_count = 0

    @property
    def fps(self) -> float:
        """Reported camera FPS, or configured fallback when driver omits it."""
        return self._fps

    @abstractmethod
    def _create_opened_capture(self) -> Any:
        """Open and configure the underlying capture instance or raise VideoSourceConnectionError."""

    @abstractmethod
    def _describe_target(self) -> str:
        """Return a safe, human-readable description of the stream target (no secrets)."""

    def open(self) -> None:
        """Open the live stream with bounded retries on initial connection failures."""
        if self.is_opened:
            return

        last_error: Exception | None = None
        attempts = 1 + self._reconnect_attempts
        for attempt in range(attempts):
            try:
                capture = self._create_opened_capture()
                reported_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                self._fps = reported_fps if reported_fps > 0 else self._fallback_fps
                self._capture = capture
                self._is_opened = True
                if self._stream_started_monotonic is None:
                    self._stream_started_monotonic = time.monotonic()
                return
            except VideoSourceConnectionError as exc:
                last_error = exc
                if attempt < attempts - 1 and self._reconnect_delay_sec > 0:
                    time.sleep(self._reconnect_delay_sec)

        raise VideoSourceConnectionError(
            f"Unable to connect to {self._describe_target()} after {attempts} attempt(s): {last_error}"
        )

    def _reconnect(self) -> None:
        """Close the broken capture handle and attempt to reopen the live stream."""
        self.release()
        self.reconnect_count += 1
        self.open()

    def read_frame(self) -> FramePacket | None:
        """Read one live frame, attempting bounded reconnection on stream dropouts."""
        if not self.is_opened or self._capture is None:
            raise VideoReadError(f"{self.__class__.__name__} must be opened before reading frames.")

        failures = 0
        while failures < self._max_consecutive_failures:
            if self._capture is None:
                self._reconnect()

            ok, frame = self._capture.read()
            if ok and frame is not None:
                current_index = self._frame_index
                self._frame_index += 1
                elapsed = 0.0
                if self._stream_started_monotonic is not None:
                    elapsed = round(max(0.0, time.monotonic() - self._stream_started_monotonic), 6)
                return FramePacket(
                    frame=resize_frame(frame, self.target_size),
                    frame_index=current_index,
                    source_id=self.source_id,
                    source_type=self.source_type,
                    video_id=None,
                    is_live=True,
                    video_timestamp_sec=elapsed,
                    captured_at_utc=utc_now_iso(),
                    fps=self._fps,
                )

            failures += 1
            if failures >= self._max_consecutive_failures:
                break

            try:
                self._reconnect()
            except VideoSourceConnectionError as exc:
                raise VideoReadError(
                    f"Lost live stream for {self._describe_target()} and reconnection failed: {exc}"
                ) from exc

        raise VideoReadError(
            f"Failed to read frame from {self._describe_target()} "
            f"after {self._max_consecutive_failures} consecutive attempt(s)."
        )
