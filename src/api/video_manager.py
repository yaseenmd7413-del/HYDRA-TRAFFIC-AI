"""Background recorded-video CPU processing manager for HYDRA Stage 1F."""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2

import config
from src.analytics import RoadROI, TrafficWindowAggregator
from src.api.coordination import HeavyJobCoordinator
from src.api.schemas import (
    RawVideoFileInfo,
    RawVideoFilesResponse,
    VideoJobStatusResponse,
    VideoProcessStartRequest,
)
from src.api.service import ApiPathsConfig
from src.detection import (
    IoUVehicleTracker,
    PipelineProgress,
    TrafficProcessingPipeline,
    YOLOVehicleDetector,
)
from src.ingestion import (
    DatasetVideoSource,
    VideoReadError,
    VideoSourceConnectionError,
    VideoSourceError,
    compute_video_id,
)
from src.ingestion.base import utc_now_iso
from src.storage import (
    DuplicateProcessingError,
    ProvenanceValidationError,
    TrafficRepository,
)

logger = logging.getLogger("hydra.api.video")

VideoJobState = Literal[
    "idle",
    "starting",
    "running",
    "stopping",
    "completed",
    "stopped",
    "failed",
]

_ACTIVE_STATES = frozenset({"starting", "running", "stopping"})


class VideoConflictError(RuntimeError):
    """Raised when video processing conflicts with active jobs or duplicate records."""


class InvalidVideoFilenameError(ValueError):
    """Raised when a requested filename is unsafe, malformed, or disallowed."""


class VideoFileNotFoundError(FileNotFoundError):
    """Raised when a valid requested .mp4 filename does not exist in data/raw/."""


class VideoDbIsolationError(RuntimeError):
    """Raised when recorded-video processing targets a protected simulation/experiment DB."""


def _sanitize_error_message(exc: BaseException) -> str:
    """Map exceptions to safe messages without leaking host OS paths or internal state."""
    if isinstance(exc, DuplicateProcessingError):
        return (
            "Observations already exist for this video. Enable replace_existing to overwrite prior records."
        )
    if isinstance(exc, (VideoDbIsolationError, ProvenanceValidationError)):
        return "Recorded-video database isolation or provenance validation failed."
    if isinstance(exc, VideoSourceConnectionError):
        return "Failed to open the selected recorded video file; verify it is a valid MP4 video."
    if isinstance(exc, (VideoReadError, VideoSourceError)):
        return "The selected video file could not be decoded or contains no readable frames."
    if isinstance(exc, ValueError):
        return "Invalid video processing configuration parameter."
    return f"Video processing failed ({type(exc).__name__})."


def _assert_safe_recorded_db(paths: ApiPathsConfig) -> None:
    """Refuse to write recorded-video observations into SUMO or experiment databases."""
    target = Path(paths.real_db_path).resolve()
    protected = (
        ("simulation_db", paths.simulation_db_path),
        ("window_experiment_db", paths.window_exp_db_path),
        ("dual_timescale_db", paths.dual_timescale_db_path),
    )
    for label, blocked_path in protected:
        if target == Path(blocked_path).resolve():
            raise VideoDbIsolationError(
                f"Recorded-video manager cannot write to protected database ({label})."
            )


def _validate_safe_video_filename(
    filename: str,
    allowed_extensions: tuple[str, ...] = config.ALLOWED_RECORDED_VIDEO_EXTENSIONS,
) -> str:
    """Reject empty names, path traversal, separators, and disallowed extensions."""
    raw_name = filename.strip()
    if not raw_name:
        raise InvalidVideoFilenameError("Filename must not be empty.")
    if "\x00" in raw_name or "/" in raw_name or "\\" in raw_name or ":" in raw_name:
        raise InvalidVideoFilenameError("Filename must be a bare file name without path separators.")
    if raw_name in {".", ".."} or ".." in Path(raw_name).parts:
        raise InvalidVideoFilenameError("Path traversal segments are not permitted.")

    parsed = Path(raw_name)
    if parsed.name != raw_name or parsed.is_absolute():
        raise InvalidVideoFilenameError("Filename must refer only to a file directly inside data/raw/.")

    allowed_lower = tuple(ext.lower() for ext in allowed_extensions)
    if parsed.suffix.lower() not in allowed_lower:
        raise InvalidVideoFilenameError(
            f"Unsupported video extension; allowed: {', '.join(allowed_extensions)}."
        )
    return raw_name


def resolve_raw_video_path(
    raw_data_dir: Path,
    filename: str,
    allowed_extensions: tuple[str, ...] = config.ALLOWED_RECORDED_VIDEO_EXTENSIONS,
) -> Path:
    """Resolve a bare .mp4 filename strictly inside `raw_data_dir`."""
    safe_name = _validate_safe_video_filename(filename, allowed_extensions=allowed_extensions)
    raw_root = raw_data_dir.resolve()
    candidate = (raw_root / safe_name).resolve()
    if candidate.parent != raw_root or not candidate.is_relative_to(raw_root):
        raise InvalidVideoFilenameError("Resolved path escapes the raw video directory.")
    if not candidate.is_file():
        raise VideoFileNotFoundError("Selected recorded video file was not found in data/raw/.")
    return candidate


def _probe_video_metadata(video_path: Path) -> tuple[float | None, int | None, float | None, int | None, int | None, bool, str | None]:
    """Read lightweight metadata from a video file without decoding frames into memory."""
    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if cap is None or not cap.isOpened():
            return None, None, None, None, None, False, "OpenCV could not open this video container."

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        fps_val = round(raw_fps, 2) if raw_fps > 0 else None
        frame_cnt = raw_frames if raw_frames > 0 else None
        duration_est = (
            round(raw_frames / raw_fps, 2) if (raw_frames > 0 and raw_fps > 0) else None
        )
        w_val = raw_w if raw_w > 0 else None
        h_val = raw_h if raw_h > 0 else None
        return fps_val, frame_cnt, duration_est, w_val, h_val, True, None
    except cv2.error:
        return None, None, None, None, None, False, "OpenCV failed while probing video metadata."
    finally:
        if cap is not None:
            cap.release()


def _has_existing_observations_readonly(
    db_path: Path,
    video_id: str,
    source_id: str | None = None,
) -> bool:
    """Check hydra_traffic.db read-only without creating the SQLite file."""
    if not db_path.is_file():
        return False
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only = ON;")
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        if "traffic_observations" not in tables:
            return False
        if source_id is not None:
            row = conn.execute(
                "SELECT 1 FROM traffic_observations WHERE is_live = 0 AND source_id = ? AND video_id = ? LIMIT 1;",
                (source_id, video_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM traffic_observations WHERE is_live = 0 AND video_id = ? LIMIT 1;",
                (video_id,),
            ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False
    finally:
        if conn is not None:
            conn.close()


def _default_detector_factory(
    weights_path: Path,
    confidence_threshold: float,
) -> YOLOVehicleDetector:
    return YOLOVehicleDetector(
        weights_path=weights_path,
        img_size=config.DEFAULT_YOLO_IMG_SIZE,
        confidence_threshold=confidence_threshold,
    )


class VideoProcessingManager:
    """Coordinates at most one non-blocking CPU recorded-video pipeline run."""

    def __init__(
        self,
        paths: ApiPathsConfig | None = None,
        detector_factory: Callable[[Path, float], YOLOVehicleDetector] | None = None,
        coordinator: HeavyJobCoordinator | None = None,
        allowed_extensions: tuple[str, ...] = config.ALLOWED_RECORDED_VIDEO_EXTENSIONS,
    ) -> None:
        self._paths = paths or ApiPathsConfig()
        self._detector_factory = detector_factory or _default_detector_factory
        self._coordinator = coordinator or HeavyJobCoordinator()
        self._allowed_extensions = allowed_extensions
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

        self._state: VideoJobState = "idle"
        self._filename: str | None = None
        self._session_id: str | None = None
        self._video_id: str | None = None
        self._frame_stride: int = config.DEFAULT_VIDEO_FRAME_STRIDE
        self._window_duration_sec: float = config.DEFAULT_WINDOW_SECONDS
        self._confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD
        self._replace_existing: bool = False
        self._max_frames: int | None = config.DEFAULT_MAX_VIDEO_FRAMES
        self._frames_sampled: int = 0
        self._estimated_total_samples: int | None = None
        self._elapsed_video_sec: float = 0.0
        self._windows_written: int = 0
        self._total_counted_vehicles: int = 0
        self._effective_processing_fps: float = 0.0
        self._mean_inference_ms: float = 0.0
        self._peak_rss_mb: float = 0.0
        self._started_at: str | None = None
        self._ended_at: str | None = None
        self._error_message: str | None = None

    def list_raw_videos(self) -> RawVideoFilesResponse:
        """Scan `data/raw/` safely for allowed recorded video files."""
        raw_dir = self._paths.raw_data_dir
        items: list[RawVideoFileInfo] = []
        allowed_lower = tuple(ext.lower() for ext in self._allowed_extensions)

        if raw_dir.is_dir():
            candidates = sorted(
                (
                    entry
                    for entry in raw_dir.iterdir()
                    if entry.is_file() and entry.suffix.lower() in allowed_lower
                ),
                key=lambda p: p.name.lower(),
            )
            for path in candidates:
                size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 3)
                video_id = compute_video_id(path)
                fps_val, frame_cnt, dur_est, width, height, readable, note = _probe_video_metadata(
                    path
                )
                already_done = _has_existing_observations_readonly(
                    self._paths.real_db_path,
                    video_id=video_id,
                    source_id=f"dataset:{path.stem}",
                )
                items.append(
                    RawVideoFileInfo(
                        filename=path.name,
                        file_size_mb=size_mb,
                        video_id=video_id,
                        fps=fps_val,
                        frame_count=frame_cnt,
                        duration_sec_estimate=dur_est,
                        width=width,
                        height=height,
                        readable=readable,
                        already_processed=already_done,
                        status_note=note,
                    )
                )

        return RawVideoFilesResponse(
            allowed_extensions=list(self._allowed_extensions),
            total_files=len(items),
            files=items,
        )

    def get_status(self) -> VideoJobStatusResponse:
        """Return a thread-safe snapshot of the current or most recent video job."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> VideoJobStatusResponse:
        pct: float | None = None
        if self._estimated_total_samples and self._estimated_total_samples > 0:
            pct = round(
                min(100.0, max(0.0, (self._frames_sampled / self._estimated_total_samples) * 100.0)),
                1,
            )
        elif self._state == "completed":
            pct = 100.0

        if self._state == "completed":
            pct = 100.0

        return VideoJobStatusResponse(
            state=self._state,
            active=self._state in _ACTIVE_STATES,
            filename=self._filename,
            session_id=self._session_id,
            video_id=self._video_id,
            frame_stride=self._frame_stride,
            window_duration_sec=self._window_duration_sec,
            confidence_threshold=self._confidence_threshold,
            replace_existing=self._replace_existing,
            max_frames=self._max_frames,
            frames_sampled=self._frames_sampled,
            estimated_total_samples=self._estimated_total_samples,
            elapsed_video_sec=round(self._elapsed_video_sec, 2),
            windows_written=self._windows_written,
            total_counted_vehicles=self._total_counted_vehicles,
            progress_pct=pct,
            effective_processing_fps=round(self._effective_processing_fps, 2),
            mean_inference_ms=round(self._mean_inference_ms, 2),
            peak_rss_mb=round(self._peak_rss_mb, 2),
            started_at=self._started_at,
            ended_at=self._ended_at,
            error_message=self._error_message,
        )

    def start(self, request: VideoProcessStartRequest) -> VideoJobStatusResponse:
        """Validate filename, isolation, concurrency, and duplicate policy, then launch worker."""
        _assert_safe_recorded_db(self._paths)
        video_path = resolve_raw_video_path(
            self._paths.raw_data_dir,
            request.filename,
            allowed_extensions=self._allowed_extensions,
        )

        source_id = f"dataset:{video_path.stem}"
        video_id = compute_video_id(video_path)
        if not request.replace_existing and _has_existing_observations_readonly(
            self._paths.real_db_path,
            video_id=video_id,
            source_id=source_id,
        ):
            raise VideoConflictError(
                "Recorded observations already exist for this video; enable replace_existing to overwrite them."
            )

        _, frame_count, _, _, _, readable, probe_note = _probe_video_metadata(video_path)
        if not readable:
            raise VideoSourceConnectionError(
                probe_note or "Failed to open recorded video file."
            )

        est_samples: int | None = None
        if frame_count is not None and frame_count > 0:
            est_from_stride = max(1, math.ceil(frame_count / request.frame_stride))
            est_samples = (
                min(est_from_stride, request.max_frames)
                if request.max_frames is not None
                else est_from_stride
            )
        elif request.max_frames is not None:
            est_samples = request.max_frames

        stop_event = threading.Event()
        session_ready = threading.Event()

        with self._lock:
            if self._state in _ACTIVE_STATES:
                raise VideoConflictError(
                    "A recorded video processing job is already active; stop or wait for it before starting another."
                )
            conflict_owner = self._coordinator.try_acquire("recorded_video")
            if conflict_owner is not None:
                raise VideoConflictError(
                    f"Another resource-intensive HYDRA job ({conflict_owner}) is currently active; "
                    "stop or wait for it before starting recorded-video processing."
                )

            self._stop_event = stop_event
            self._state = "starting"
            self._filename = video_path.name
            self._session_id = None
            self._video_id = video_id
            self._frame_stride = int(request.frame_stride)
            self._window_duration_sec = float(request.window_duration_sec)
            self._confidence_threshold = float(request.confidence_threshold)
            self._replace_existing = bool(request.replace_existing)
            self._max_frames = request.max_frames
            self._frames_sampled = 0
            self._estimated_total_samples = est_samples
            self._elapsed_video_sec = 0.0
            self._windows_written = 0
            self._total_counted_vehicles = 0
            self._effective_processing_fps = 0.0
            self._mean_inference_ms = 0.0
            self._peak_rss_mb = 0.0
            self._started_at = utc_now_iso()
            self._ended_at = None
            self._error_message = None

            worker = threading.Thread(
                target=self._run_worker,
                args=(video_path, source_id, request, stop_event, session_ready),
                name=f"hydra-video-{video_path.stem[:18]}",
                daemon=True,
            )
            self._thread = worker
            try:
                worker.start()
            except Exception:
                self._state = "idle"
                self._stop_event = None
                self._thread = None
                self._coordinator.release("recorded_video")
                raise

        session_ready.wait(timeout=3.0)
        return self.get_status()

    def stop(self) -> VideoJobStatusResponse:
        """Signal the active recorded-video worker to stop gracefully."""
        with self._lock:
            if self._state not in _ACTIVE_STATES or self._stop_event is None:
                raise VideoConflictError("No active recorded video job is currently running.")
            self._stop_event.set()
            self._state = "stopping"
            return self._snapshot_locked()

    def shutdown(self, timeout_sec: float = 5.0) -> None:
        """Stop any running recorded-video worker cleanly on application shutdown."""
        thread_to_join: threading.Thread | None = None
        with self._lock:
            if self._stop_event is not None and self._state in _ACTIVE_STATES:
                self._stop_event.set()
                self._state = "stopping"
            thread_to_join = self._thread
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=timeout_sec)

    def _run_worker(
        self,
        video_path: Path,
        source_id: str,
        request: VideoProcessStartRequest,
        stop_event: threading.Event,
        session_ready: threading.Event,
    ) -> None:
        source: DatasetVideoSource | None = None
        repo: TrafficRepository | None = None
        active_session_id: str | None = None

        try:
            _assert_safe_recorded_db(self._paths)
            repo = TrafficRepository(db_path=self._paths.real_db_path)
            source = DatasetVideoSource(
                video_path=video_path,
                source_id=source_id,
                target_size=(config.DEFAULT_FRAME_WIDTH, config.DEFAULT_FRAME_HEIGHT),
            )
            detector = self._detector_factory(
                self._paths.yolo_weights_path,
                float(request.confidence_threshold),
            )
            road_roi = RoadROI.from_box("default_road", 0.0, 0.0, 1.0, 1.0)
            tracker = IoUVehicleTracker(
                iou_threshold=config.DEFAULT_TRACKER_IOU_THRESHOLD,
                max_missed_frames=config.DEFAULT_TRACKER_MAX_MISSED_FRAMES,
                min_hits=config.DEFAULT_TRACKER_MIN_HITS,
                road_roi=road_roi,
            )
            aggregator = TrafficWindowAggregator(
                window_duration_sec=float(request.window_duration_sec),
                road_roi=road_roi,
            )
            pipeline = TrafficProcessingPipeline(
                detector=detector,
                tracker=tracker,
                aggregator=aggregator,
                repository=repo,
                frame_stride=int(request.frame_stride),
            )

            def _on_session_started(sess_id: str, vid_id: str | None) -> None:
                nonlocal active_session_id
                active_session_id = sess_id
                with self._lock:
                    self._session_id = sess_id
                    if vid_id:
                        self._video_id = vid_id
                    if not stop_event.is_set():
                        self._state = "running"
                session_ready.set()

            def _on_progress(progress: PipelineProgress) -> None:
                with self._lock:
                    self._frames_sampled = progress.frames_sampled
                    self._elapsed_video_sec = progress.video_timestamp_sec
                    self._windows_written = progress.windows_written
                    self._total_counted_vehicles = progress.total_counted_vehicles
                    self._effective_processing_fps = progress.effective_processing_fps
                    self._mean_inference_ms = progress.mean_inference_ms
                    self._peak_rss_mb = max(self._peak_rss_mb, progress.rss_mb)

            result = pipeline.process_source(
                source=source,
                replace_existing=bool(request.replace_existing),
                max_frames=request.max_frames,
                stop_event=stop_event,
                on_progress=_on_progress,
                on_session_started=_on_session_started,
            )

            if result.benchmark.frames_sampled == 0 and not result.was_stopped:
                if active_session_id is not None:
                    repo.end_session(
                        active_session_id,
                        status="failed",
                        notes="No readable video frames could be decoded.",
                    )
                raise VideoReadError("No readable video frames could be decoded.")

            with self._lock:
                self._session_id = result.session_id
                self._frames_sampled = result.benchmark.frames_sampled
                self._windows_written = result.benchmark.windows_written
                self._total_counted_vehicles = result.benchmark.total_counted_vehicles
                self._effective_processing_fps = result.benchmark.effective_processing_fps
                self._mean_inference_ms = result.benchmark.mean_inference_ms
                self._peak_rss_mb = result.benchmark.peak_rss_mb
                self._ended_at = utc_now_iso()
                self._state = "stopped" if result.was_stopped else "completed"

        except Exception as exc:
            logger.exception("Recorded-video worker failed (%s)", type(exc).__name__)
            safe_msg = _sanitize_error_message(exc)
            with self._lock:
                self._state = "failed"
                self._ended_at = utc_now_iso()
                self._error_message = safe_msg
            session_ready.set()

        finally:
            if source is not None:
                try:
                    source.release()
                except (cv2.error, OSError, VideoSourceError):
                    logger.warning("Error releasing video capture during cleanup")
            with self._lock:
                self._stop_event = None
                self._thread = None
            self._coordinator.release("recorded_video")
            session_ready.set()
