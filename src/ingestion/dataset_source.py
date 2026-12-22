"""Recorded dataset video input source for HYDRA Phase 1 development."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2

import config
from src.ingestion.base import (
    SOURCE_TYPE_RECORDED_DATASET,
    CaptureFactory,
    FramePacket,
    VideoReadError,
    VideoSource,
    VideoSourceConnectionError,
    resize_frame,
    utc_now_iso,
)


def compute_video_id(video_path: Path) -> str:
    """Compute a deterministic video ID from the file's stem and SHA-256 prefix."""
    digest = hashlib.sha256()
    with video_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return f"{video_path.stem}_{digest.hexdigest()[:12]}"


class DatasetVideoSource(VideoSource):
    """Reads recorded traffic dataset videos frame-by-frame with deterministic provenance."""

    def __init__(
        self,
        video_path: str | Path,
        source_id: str | None = None,
        video_id: str | None = None,
        target_size: tuple[int, int] | None = (
            config.DEFAULT_FRAME_WIDTH,
            config.DEFAULT_FRAME_HEIGHT,
        ),
        fallback_fps: float = config.DEFAULT_FALLBACK_FPS,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        resolved_source_id = source_id or f"dataset:{self.video_path.stem}"
        super().__init__(
            source_id=resolved_source_id,
            source_type=SOURCE_TYPE_RECORDED_DATASET,
            is_live=False,
            target_size=target_size,
            capture_factory=capture_factory,
        )
        if fallback_fps <= 0:
            raise ValueError("fallback_fps must be > 0.")
        self._fallback_fps = float(fallback_fps)
        self._custom_video_id = video_id.strip() if video_id else None
        self._computed_video_id: str | None = None
        self._fps: float = self._fallback_fps

    @property
    def video_id(self) -> str | None:
        """Return deterministic video ID for duplicate-processing protection."""
        if self._custom_video_id:
            return self._custom_video_id
        if self._computed_video_id is None and self.video_path.is_file():
            self._computed_video_id = compute_video_id(self.video_path)
        return self._computed_video_id

    @property
    def fps(self) -> float:
        """Video frame rate, falling back cleanly if file metadata lacks FPS."""
        return self._fps

    def open(self) -> None:
        """Open the recorded video file without loading frames into memory."""
        if self.is_opened:
            return
        if not self.video_path.is_file():
            raise VideoSourceConnectionError(
                f"Dataset video file not found: {self.video_path}"
            )

        # Ensure video_id is resolved on open so every FramePacket carries it.
        _ = self.video_id

        capture = self._capture_factory(str(self.video_path))
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise VideoSourceConnectionError(
                f"Failed to open dataset video file: {self.video_path}"
            )

        reported_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = reported_fps if reported_fps > 0 else self._fallback_fps
        self._capture = capture
        self._is_opened = True
        self._frame_index = 0

    def _compute_video_timestamp_sec(self, frame_index: int) -> float:
        """Use stream position in ms when available, else frame_index / fps."""
        if self._capture is not None:
            pos_msec = float(self._capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_msec > 0:
                return round(pos_msec / 1000.0, 6)
        return round(frame_index / self._fps, 6)

    def read_frame(self) -> FramePacket | None:
        """Read one frame from the recorded video; return None cleanly at EOF."""
        if not self.is_opened or self._capture is None:
            raise VideoReadError("DatasetVideoSource must be opened before reading frames.")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None

        current_index = self._frame_index
        self._frame_index += 1

        processed_frame = resize_frame(frame, self.target_size)
        return FramePacket(
            frame=processed_frame,
            frame_index=current_index,
            source_id=self.source_id,
            source_type=self.source_type,
            video_id=self.video_id,
            is_live=False,
            video_timestamp_sec=self._compute_video_timestamp_sec(current_index),
            captured_at_utc=utc_now_iso(),
            fps=self._fps,
        )
