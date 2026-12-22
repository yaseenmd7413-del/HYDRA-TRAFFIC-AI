"""Tests for traffic window analytics, ROI density proxies, and queue estimation."""

from __future__ import annotations

import pytest

from src.analytics import (
    CongestionThresholds,
    QueueROI,
    RoadROI,
    TrafficWindowAggregator,
    classify_congestion,
)
from src.detection import Detection, IoUVehicleTracker


def test_stationary_vehicles_across_windows_do_not_inflate_flow_rate() -> None:
    road_roi = RoadROI.from_box("main_road", 0.0, 0.0, 1.0, 1.0)
    queue_roi = QueueROI.from_box("stop_zone", 0.0, 0.5, 1.0, 1.0)
    tracker = IoUVehicleTracker(min_hits=1, road_roi=road_roi)
    aggregator = TrafficWindowAggregator(
        window_duration_sec=10.0,
        road_roi=road_roi,
        queue_roi=queue_roi,
        congestion_thresholds=CongestionThresholds(medium_density=1.5, high_density=3.0),
    )

    car_in_queue = Detection((100, 200, 180, 260), 2, "car", 0.9)
    bus_outside_queue = Detection((250, 50, 340, 120), 5, "bus", 0.9)

    # Window 1 (t=0s..9s): 2 vehicles arrive
    res1 = tracker.update([car_in_queue, bus_outside_queue], 640, 360)
    assert aggregator.record_frame(0.0, res1, 640, 360) is None
    res2 = tracker.update([car_in_queue, bus_outside_queue], 640, 360)
    assert aggregator.record_frame(5.0, res2, 640, 360) is None

    # Window 2 starts at t=10s -> emits Window 1; same 2 vehicles remain stopped
    res3 = tracker.update([car_in_queue, bus_outside_queue], 640, 360)
    win1 = aggregator.record_frame(10.0, res3, 640, 360)
    res4 = tracker.update([car_in_queue, bus_outside_queue], 640, 360)
    assert aggregator.record_frame(15.0, res4, 640, 360) is None
    win2 = aggregator.flush()

    assert win1 is not None and win2 is not None

    # Window 1 counted the 2 new arrivals
    assert win1.newly_counted_vehicles == 2
    assert win1.car_count == 1
    assert win1.bus_count == 1
    assert win1.flow_rate_per_min == pytest.approx(12.0)

    # Window 2 must record 0 new arrivals/flow while still reflecting 2 active vehicles!
    assert win2.newly_counted_vehicles == 0
    assert win2.flow_rate_per_min == 0.0
    assert win2.mean_active_vehicles == pytest.approx(2.0)
    assert win2.active_pcu_load == pytest.approx(4.0)  # 1.0 car + 3.0 bus
    assert win2.density_score == pytest.approx(2.0)
    assert win2.density_metric_type == "image_roi_vehicles_per_norm_area"
    assert win2.queue_estimate == pytest.approx(1.0)
    assert win2.congestion_level == "medium"
    assert win2.auto_rickshaw_count is None


def test_queue_estimate_is_none_without_queue_roi() -> None:
    road_roi = RoadROI.from_box("half_frame", 0.0, 0.5, 1.0, 1.0)
    tracker = IoUVehicleTracker(min_hits=1, road_roi=road_roi)
    aggregator = TrafficWindowAggregator(
        window_duration_sec=10.0,
        road_roi=road_roi,
        queue_roi=None,
    )

    res = tracker.update([Detection((100, 220, 160, 280), 3, "motorcycle", 0.85)], 640, 360)
    aggregator.record_frame(0.0, res, 640, 360)
    metrics = aggregator.flush()

    assert metrics is not None
    assert metrics.queue_estimate is None
    # Active density scales by normalized area (0.5): 1 vehicle / 0.5 = 2.0
    assert metrics.density_score == pytest.approx(2.0)
    assert any("vehicles/km" in item for item in metrics.limitations)


def test_classify_congestion_rules() -> None:
    rules = CongestionThresholds(medium_density=5.0, high_density=12.0)
    assert classify_congestion(4.9, rules) == "low"
    assert classify_congestion(5.0, rules) == "medium"
    assert classify_congestion(12.0, rules) == "high"
