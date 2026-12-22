"""Windowed traffic analytics, PCU calculations, and congestion rules for HYDRA."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import config
from src.analytics.roi import QueueROI, RoadROI
from src.ingestion.base import FramePacket
from src.storage.models import TrafficObservation

if TYPE_CHECKING:
    from src.detection.tracker import TrackingStepResult

DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Pretrained COCO detector does not support auto-rickshaws; auto_rickshaw_count is None.",
    "density_score is an image-based ROI occupancy proxy (active vehicles per normalized ROI area), not physical vehicles/km.",
    "queue_estimate is an image-space QueueROI vehicle occupancy proxy, not physical queue length in meters.",
)


@dataclass(frozen=True, slots=True)
class CongestionThresholds:
    """Configurable thresholds on image-ROI density proxy for congestion labels."""

    medium_density: float = config.CONGESTION_DENSITY_MEDIUM
    high_density: float = config.CONGESTION_DENSITY_HIGH

    def __post_init__(self) -> None:
        if self.medium_density <= 0.0:
            raise ValueError("medium_density must be > 0.")
        if self.high_density <= self.medium_density:
            raise ValueError("high_density must be > medium_density.")


def classify_congestion(
    density_score: float,
    thresholds: CongestionThresholds | None = None,
) -> str:
    """Classify congestion level from image-ROI density proxy using documented rules."""
    rules = thresholds or CongestionThresholds()
    if density_score >= rules.high_density:
        return "high"
    if density_score >= rules.medium_density:
        return "medium"
    return "low"


@dataclass(frozen=True, slots=True)
class WindowMetrics:
    """
    Aggregated traffic metrics for one time window.

    Separates newly counted arrival/crossing events (used for flow_rate_per_min)
    from instantaneous active vehicles inside the ROI (used for density_score
    and queue_estimate).
    """

    window_start_sec: float
    window_end_sec: float
    window_duration_sec: float
    frames_sampled: int
    newly_counted_vehicles: int
    car_count: int
    two_wheeler_count: int
    bus_count: int
    truck_count: int
    auto_rickshaw_count: int | None
    flow_rate_per_min: float
    mean_active_vehicles: float
    peak_active_vehicles: int
    active_pcu_load: float
    arrival_pcu_load: float
    density_score: float
    density_metric_type: str
    queue_estimate: float | None
    congestion_level: str
    roi_id: str
    queue_roi_id: str | None
    limitations: tuple[str, ...] = DEFAULT_LIMITATIONS


class TrafficWindowAggregator:
    """Aggregates frame-level tracking outputs into fixed-duration traffic windows."""

    def __init__(
        self,
        window_duration_sec: float = config.DEFAULT_WINDOW_SECONDS,
        road_roi: RoadROI | None = None,
        queue_roi: QueueROI | None = None,
        pcu_weights: dict[str, float] | None = None,
        congestion_thresholds: CongestionThresholds | None = None,
    ) -> None:
        if window_duration_sec <= 0.0:
            raise ValueError("window_duration_sec must be > 0.")
        self.window_duration_sec = float(window_duration_sec)
        self.road_roi = road_roi or RoadROI(roi_id="full_frame")
        self.queue_roi = queue_roi
        self.pcu_weights = dict(pcu_weights or config.PCU_WEIGHTS)
        self.congestion_thresholds = congestion_thresholds or CongestionThresholds()

        self._window_start_sec: float | None = None
        self._last_timestamp_sec: float = 0.0
        self._frames_sampled = 0
        self._new_counts: Counter[str] = Counter()
        self._active_vehicle_samples: list[int] = []
        self._active_pcu_samples: list[float] = []
        self._queue_samples: list[int] = []

    def _reset_window(self, next_start_sec: float) -> None:
        self._window_start_sec = next_start_sec
        self._frames_sampled = 0
        self._new_counts.clear()
        self._active_vehicle_samples.clear()
        self._active_pcu_samples.clear()
        self._queue_samples.clear()

    def _build_metrics(self, window_end_sec: float) -> WindowMetrics:
        start_sec = 0.0 if self._window_start_sec is None else self._window_start_sec
        actual_duration = max(window_end_sec - start_sec, 1e-6)

        car_count = self._new_counts["car"]
        two_wheeler_count = self._new_counts["motorcycle"]
        bus_count = self._new_counts["bus"]
        truck_count = self._new_counts["truck"]
        newly_counted = car_count + two_wheeler_count + bus_count + truck_count

        arrival_pcu = sum(
            count * self.pcu_weights.get(cls_name, 1.0)
            for cls_name, count in self._new_counts.items()
        )
        flow_rate_per_min = newly_counted * (60.0 / actual_duration)

        mean_active = (
            sum(self._active_vehicle_samples) / len(self._active_vehicle_samples)
            if self._active_vehicle_samples
            else 0.0
        )
        peak_active = max(self._active_vehicle_samples, default=0)
        mean_active_pcu = (
            sum(self._active_pcu_samples) / len(self._active_pcu_samples)
            if self._active_pcu_samples
            else 0.0
        )

        # Image-space ROI occupancy/density proxy (NOT physical vehicles/km)
        density_score = mean_active / self.road_roi.normalized_area
        queue_estimate = (
            sum(self._queue_samples) / len(self._queue_samples)
            if self.queue_roi is not None and self._queue_samples
            else None
        )
        congestion_level = classify_congestion(density_score, self.congestion_thresholds)

        return WindowMetrics(
            window_start_sec=round(start_sec, 6),
            window_end_sec=round(window_end_sec, 6),
            window_duration_sec=round(actual_duration, 6),
            frames_sampled=self._frames_sampled,
            newly_counted_vehicles=newly_counted,
            car_count=car_count,
            two_wheeler_count=two_wheeler_count,
            bus_count=bus_count,
            truck_count=truck_count,
            auto_rickshaw_count=None,
            flow_rate_per_min=round(flow_rate_per_min, 4),
            mean_active_vehicles=round(mean_active, 4),
            peak_active_vehicles=peak_active,
            active_pcu_load=round(mean_active_pcu, 4),
            arrival_pcu_load=round(arrival_pcu, 4),
            density_score=round(density_score, 4),
            density_metric_type="image_roi_vehicles_per_norm_area",
            queue_estimate=round(queue_estimate, 4) if queue_estimate is not None else None,
            congestion_level=congestion_level,
            roi_id=self.road_roi.roi_id,
            queue_roi_id=self.queue_roi.roi_id if self.queue_roi is not None else None,
        )

    def record_frame(
        self,
        video_timestamp_sec: float,
        tracking_result: TrackingStepResult,
        frame_width: int,
        frame_height: int,
    ) -> WindowMetrics | None:
        """
        Add one frame's tracking result; return WindowMetrics when window rolls over.
        """
        if self._window_start_sec is None:
            self._window_start_sec = video_timestamp_sec

        completed: WindowMetrics | None = None
        if video_timestamp_sec - self._window_start_sec >= self.window_duration_sec:
            window_boundary = self._window_start_sec + self.window_duration_sec
            completed = self._build_metrics(window_boundary)
            self._reset_window(video_timestamp_sec)

        self._last_timestamp_sec = video_timestamp_sec
        self._frames_sampled += 1

        # 1. Newly arrived / line-crossed vehicles (counted at most once per track_id)
        for track in tracking_result.newly_counted_tracks:
            self._new_counts[track.class_name] += 1

        # 2. Instantaneous active vehicles in RoadROI (separate from arrival counts)
        active = tracking_result.active_tracks
        self._active_vehicle_samples.append(len(active))
        active_pcu = sum(self.pcu_weights.get(t.class_name, 1.0) for t in active)
        self._active_pcu_samples.append(active_pcu)

        # 3. QueueROI occupancy proxy (only when QueueROI is configured)
        if self.queue_roi is not None:
            in_queue = sum(
                1
                for track in active
                if self.queue_roi.contains_point(
                    track.curr_center[0],
                    track.curr_center[1],
                    frame_width,
                    frame_height,
                )
            )
            self._queue_samples.append(in_queue)

        return completed

    def flush(self) -> WindowMetrics | None:
        """Emit remaining accumulated samples at end of video stream, if any."""
        if self._frames_sampled == 0 or self._window_start_sec is None:
            return None
        end_sec = max(self._last_timestamp_sec, self._window_start_sec + 1.0 / 30.0)
        metrics = self._build_metrics(end_sec)
        self._window_start_sec = None
        self._frames_sampled = 0
        self._new_counts.clear()
        self._active_vehicle_samples.clear()
        self._active_pcu_samples.clear()
        self._queue_samples.clear()
        return metrics


def metrics_to_observation(
    metrics: WindowMetrics,
    sample_packet: FramePacket,
    session_id: str,
) -> TrafficObservation:
    """Convert WindowMetrics plus FramePacket provenance into a SQLite record."""
    return TrafficObservation(
        source_id=sample_packet.source_id,
        source_type=sample_packet.source_type,
        video_id=sample_packet.video_id,
        session_id=session_id,
        is_live=sample_packet.is_live,
        video_timestamp_sec=metrics.window_start_sec,
        total_vehicles=metrics.newly_counted_vehicles,
        car_count=metrics.car_count,
        two_wheeler_count=metrics.two_wheeler_count,
        bus_count=metrics.bus_count,
        truck_count=metrics.truck_count,
        auto_rickshaw_count=metrics.auto_rickshaw_count,
        pcu_load=metrics.active_pcu_load,
        flow_rate_per_min=metrics.flow_rate_per_min,
        density_score=metrics.density_score,
        queue_estimate=metrics.queue_estimate,
        congestion_level=metrics.congestion_level,
        roi_id=metrics.queue_roi_id or metrics.roi_id,
    )
