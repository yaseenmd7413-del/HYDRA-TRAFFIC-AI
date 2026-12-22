"""RTSP CCTV / IP camera video input source for HYDRA Phase 2 deployment."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse, urlunparse

import cv2

import config
from src.ingestion._live_base import LiveVideoSource
from src.ingestion.base import (
    SOURCE_TYPE_RTSP_LIVE,
    CaptureFactory,
    VideoSourceConnectionError,
)


def mask_rtsp_credentials(rtsp_url: str) -> str:
    """Redact username/password from an RTSP URL before logging or error reporting."""
    parsed = urlparse(rtsp_url)
    if parsed.username is None and parsed.password is None:
        return rtsp_url
    host_part = parsed.hostname or ""
    if parsed.port is not None:
        host_part = f"{host_part}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=f"***:***@{host_part}"))


class RTSPCameraSource(LiveVideoSource):
    """Reads live frames from an authorized RTSP IP/CCTV camera stream."""

    def __init__(
        self,
        rtsp_url: str,
        source_id: str | None = None,
        target_size: tuple[int, int] | None = (
            config.DEFAULT_FRAME_WIDTH,
            config.DEFAULT_FRAME_HEIGHT,
        ),
        fallback_fps: float = config.DEFAULT_FALLBACK_FPS,
        reconnect_attempts: int = config.DEFAULT_RECONNECT_ATTEMPTS,
        reconnect_delay_sec: float = config.DEFAULT_RECONNECT_DELAY_SEC,
        max_consecutive_failures: int = config.DEFAULT_MAX_CONSECUTIVE_READ_FAILURES,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        cleaned_url = rtsp_url.strip() if rtsp_url else ""
        parsed = urlparse(cleaned_url)
        if parsed.scheme.lower() not in {"rtsp", "rtsps"} or not parsed.hostname:
            raise ValueError(
                "rtsp_url must be a valid rtsp:// or rtsps:// URL with a hostname."
            )
        if open_timeout_ms <= 0 or read_timeout_ms <= 0:
            raise ValueError("RTSP timeout values must be > 0 ms.")

        self.rtsp_url = cleaned_url
        self.masked_url = mask_rtsp_credentials(cleaned_url)
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        resolved_source_id = source_id or f"rtsp:{parsed.hostname}"
        super().__init__(
            source_id=resolved_source_id,
            source_type=SOURCE_TYPE_RTSP_LIVE,
            target_size=target_size,
            fallback_fps=fallback_fps,
            reconnect_attempts=reconnect_attempts,
            reconnect_delay_sec=reconnect_delay_sec,
            max_consecutive_failures=max_consecutive_failures,
            capture_factory=capture_factory,
        )

    def _describe_target(self) -> str:
        return f"RTSP camera {self.masked_url}"

    def _create_opened_capture(self) -> Any:
        capture = self._capture_factory(self.rtsp_url)
        if capture is None:
            raise VideoSourceConnectionError(
                f"Capture factory returned None for {self.masked_url}."
            )

        if hasattr(capture, "set"):
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            raise VideoSourceConnectionError(
                f"Could not connect to RTSP stream {self.masked_url}."
            )
        return capture

    def __repr__(self) -> str:
        return (
            f"RTSPCameraSource(source_id={self.source_id!r}, "
            f"masked_url={self.masked_url!r})"
        )
