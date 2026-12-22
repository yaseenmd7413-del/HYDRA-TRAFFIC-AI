"""Frame-by-frame CPU detection, tracking, analytics, and SQLite storage pipeline."""

from __future__ import annotations

import os
import threading
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass

import psutil

import config
from src.analytics.metrics import (
    TrafficWindowAggregator,
    WindowMetrics,
    metrics_to_observation,
)
from src.detection.detector import DetectorCapabilities, YOLOVehicleDetector
from src.detection.tracker import IoUVehicleTracker
from src.ingestion.base import FramePacket, VideoSource
from src.storage.repository import TrafficRepository


@dataclass(frozen=True, slots=True)
class PipelineBenchmark:
    """Measured CPU latency, throughput, and process memory for one run."""

    frames_sampled: int
    windows_written: int
    total_counted_vehicles: int
    total_wall_time_sec: float
    total_inference_time_sec: float
    mean_inference_ms: float
    effective_processing_fps: float
    rss_mb_start: float
    rss_mb_end: float
    peak_rss_mb: float
    peak_tracemalloc_mb: float
    id_switch_warnings: int


@dataclass(frozen=True, slots=True)
class PipelineProgress:
    """Live per-frame telemetry reported to interactive callers during execution."""

    frames_sampled: int
    frame_index: int
    video_timestamp_sec: float
    windows_written: int
    total_counted_vehicles: int
    effective_processing_fps: float
    mean_inference_ms: float
    rss_mb: float


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """Complete output of running the HYDRA Stage 1B video processing pipeline."""

    session_id: str
    windows: list[WindowMetrics]
    benchmark: PipelineBenchmark
    capabilities: DetectorCapabilities
    was_stopped: bool = False


def _current_rss_mb(process: psutil.Process) -> float:
    return process.memory_info().rss / (1024.0 * 1024.0)


class TrafficProcessingPipeline:
    """
    Streams frames from any VideoSource -> Detector -> Tracker -> Analytics -> SQLite.

    Processes one FramePacket at a time without loading entire videos into RAM.
    """

    def __init__(
        self,
        detector: YOLOVehicleDetector,
        tracker: IoUVehicleTracker,
        aggregator: TrafficWindowAggregator,
        repository: TrafficRepository,
        frame_stride: int = config.DEFAULT_FRAME_STRIDE,
    ) -> None:
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1.")
        self.detector = detector
        self.tracker = tracker
        self.aggregator = aggregator
        self.repository = repository
        self.frame_stride = int(frame_stride)

    def process_source(
        self,
        source: VideoSource,
        replace_existing: bool = False,
        max_frames: int | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[PipelineProgress], None] | None = None,
        on_session_started: Callable[[str, str | None], None] | None = None,
    ) -> PipelineRunResult:
        """Process a VideoSource frame-by-frame and persist window observations."""
        source_uri = getattr(source, "masked_url", None) or str(
            getattr(source, "video_path", source.source_id)
        )

        # Open source early so recorded video_id is resolved before starting session.
        if not source.is_opened:
            source.open()

        try:
            session = self.repository.start_session(
                source_id=source.source_id,
                source_type=source.source_type,
                is_live=source.is_live,
                video_id=source.video_id,
                source_uri=source_uri,
                replace_existing=replace_existing,
            )
        except Exception:
            source.release()
            raise

        if on_session_started is not None:
            on_session_started(session.session_id, session.video_id)

        try:
            # Pre-load detector weights before tracemalloc.start() so heavy imports
            # are not slowed down by Python allocation tracing and don't skew FPS.
            if (
                hasattr(self.detector, "is_loaded")
                and not self.detector.is_loaded
                and hasattr(self.detector, "load")
            ):
                self.detector.load()
        except Exception as exc:
            self.repository.end_session(
                session.session_id,
                status="failed",
                notes=f"Pipeline failed during detector load: {type(exc).__name__}",
            )
            source.release()
            raise

        process = psutil.Process(os.getpid())
        rss_start = _current_rss_mb(process)
        peak_rss = rss_start
        tracemalloc.start()

        wall_start = time.perf_counter()
        inference_sec = 0.0
        frames_sampled = 0
        windows: list[WindowMetrics] = []
        last_packet: FramePacket | None = None
        was_stopped = False

        try:
            for packet in source.iter_frames(
                frame_stride=self.frame_stride,
                max_frames=max_frames,
                stop_event=stop_event,
            ):
                if stop_event is not None and stop_event.is_set():
                    was_stopped = True
                    break

                last_packet = packet
                frame_h, frame_w = packet.frame.shape[:2]

                inf_t0 = time.perf_counter()
                detections = self.detector.detect(packet.frame)
                inference_sec += time.perf_counter() - inf_t0

                tracking_result = self.tracker.update(detections, frame_w, frame_h)
                completed_window = self.aggregator.record_frame(
                    video_timestamp_sec=packet.video_timestamp_sec,
                    tracking_result=tracking_result,
                    frame_width=frame_w,
                    frame_height=frame_h,
                )
                frames_sampled += 1
                rss_now = _current_rss_mb(process)
                peak_rss = max(peak_rss, rss_now)

                if completed_window is not None:
                    obs = metrics_to_observation(
                        completed_window,
                        sample_packet=packet,
                        session_id=session.session_id,
                    )
                    self.repository.insert_observation(obs)
                    windows.append(completed_window)

                if on_progress is not None:
                    elapsed_wall = max(time.perf_counter() - wall_start, 1e-9)
                    on_progress(
                        PipelineProgress(
                            frames_sampled=frames_sampled,
                            frame_index=packet.frame_index,
                            video_timestamp_sec=packet.video_timestamp_sec,
                            windows_written=len(windows),
                            total_counted_vehicles=self.tracker.total_counted_vehicles,
                            effective_processing_fps=round(frames_sampled / elapsed_wall, 2),
                            mean_inference_ms=round((inference_sec / frames_sampled) * 1000.0, 2),
                            rss_mb=round(rss_now, 2),
                        )
                    )

            if stop_event is not None and stop_event.is_set():
                was_stopped = True

            if was_stopped:
                self.repository.end_session(
                    session.session_id,
                    status="failed",
                    notes=(
                        f"Stopped by user after {frames_sampled} sampled frame(s) and "
                        f"{len(windows)} completed window(s)."
                    ),
                )
            else:
                trailing_window = self.aggregator.flush()
                if trailing_window is not None and last_packet is not None:
                    obs = metrics_to_observation(
                        trailing_window,
                        sample_packet=last_packet,
                        session_id=session.session_id,
                    )
                    self.repository.insert_observation(obs)
                    windows.append(trailing_window)

                self.repository.end_session(session.session_id, status="completed")
        except Exception as exc:
            self.repository.end_session(
                session.session_id,
                status="failed",
                notes=f"Pipeline failed: {type(exc).__name__}",
            )
            raise
        finally:
            source.release()
            _, peak_trace_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        wall_total = max(time.perf_counter() - wall_start, 1e-9)
        rss_end = _current_rss_mb(process)
        peak_rss = max(peak_rss, rss_end)
        mean_inf_ms = (
            (inference_sec / frames_sampled) * 1000.0 if frames_sampled > 0 else 0.0
        )
        eff_fps = frames_sampled / wall_total

        benchmark = PipelineBenchmark(
            frames_sampled=frames_sampled,
            windows_written=len(windows),
            total_counted_vehicles=self.tracker.total_counted_vehicles,
            total_wall_time_sec=round(wall_total, 4),
            total_inference_time_sec=round(inference_sec, 4),
            mean_inference_ms=round(mean_inf_ms, 2),
            effective_processing_fps=round(eff_fps, 2),
            rss_mb_start=round(rss_start, 2),
            rss_mb_end=round(rss_end, 2),
            peak_rss_mb=round(peak_rss, 2),
            peak_tracemalloc_mb=round(peak_trace_bytes / (1024.0 * 1024.0), 3),
            id_switch_warnings=self.tracker.total_id_switch_warnings,
        )

        return PipelineRunResult(
            session_id=session.session_id,
            windows=windows,
            benchmark=benchmark,
            capabilities=self.detector.capabilities(),
            was_stopped=was_stopped,
        )
