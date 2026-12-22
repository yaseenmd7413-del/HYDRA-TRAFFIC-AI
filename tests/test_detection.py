"""Tests for CPU vehicle detection wrapper and lightweight IoU tracking."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.analytics import CountingLine, RoadROI
from src.detection import (
    Detection,
    IoUVehicleTracker,
    YOLOVehicleDetector,
    compute_iou,
)


def _fake_yolo_result(rows: list[tuple[float, float, float, float, int, float]]) -> list[SimpleNamespace]:
    if not rows:
        return [SimpleNamespace(boxes=None)]

    class _TensorWrap:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _TensorWrap:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    xyxy = np.array([r[:4] for r in rows], dtype=np.float32)
    cls_ids = np.array([r[4] for r in rows], dtype=np.int32)
    confs = np.array([r[5] for r in rows], dtype=np.float32)
    boxes = SimpleNamespace(
        xyxy=_TensorWrap(xyxy),
        cls=_TensorWrap(cls_ids),
        conf=_TensorWrap(confs),
        __len__=lambda _self: len(rows),
    )
    # Use a tiny helper object with __len__ because SimpleNamespace has no len()
    class _Boxes:
        def __init__(self) -> None:
            self.xyxy = _TensorWrap(xyxy)
            self.cls = _TensorWrap(cls_ids)
            self.conf = _TensorWrap(confs)

        def __len__(self) -> int:
            return len(rows)

    del boxes
    return [SimpleNamespace(boxes=_Boxes())]


def test_detector_capabilities_discloses_auto_rickshaw_limitation() -> None:
    detector = YOLOVehicleDetector(model_loader=lambda _p: Mock())
    caps = detector.capabilities()

    assert caps.device == "cpu"
    assert set(caps.supported_classes) == {"car", "motorcycle", "bus", "truck"}
    assert "auto_rickshaw" in caps.unsupported_classes
    assert "auto-rickshaw" in caps.limitations.lower()


def test_detector_runs_cpu_predict_and_filters_vehicle_classes() -> None:
    fake_model = Mock()
    fake_model.predict.return_value = _fake_yolo_result(
        [
            (10.0, 20.0, 50.0, 60.0, 2, 0.91),   # car
            (60.0, 20.0, 80.0, 45.0, 3, 0.85),   # motorcycle
            (100.0, 10.0, 120.0, 40.0, 0, 0.99), # person (ignored)
        ]
    )
    loader = Mock(return_value=fake_model)
    detector = YOLOVehicleDetector(img_size=480, confidence_threshold=0.35, model_loader=loader)

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 2
    assert [d.class_name for d in detections] == ["car", "motorcycle"]
    fake_model.predict.assert_called_once()
    kwargs = fake_model.predict.call_args.kwargs
    assert kwargs["device"] == "cpu"
    assert kwargs["imgsz"] == 480
    assert kwargs["conf"] == 0.35


def test_iou_tracker_persists_id_and_counts_vehicle_only_once() -> None:
    tracker = IoUVehicleTracker(iou_threshold=0.3, max_missed_frames=3, min_hits=2)

    step1 = tracker.update(
        [Detection((100, 100, 160, 150), 2, "car", 0.9)],
        frame_width=640,
        frame_height=360,
    )
    # Not confirmed until min_hits=2
    assert step1.active_tracks == []
    assert step1.newly_counted_tracks == []

    step2 = tracker.update(
        [Detection((105, 100, 165, 150), 2, "car", 0.92)],
        frame_width=640,
        frame_height=360,
    )
    assert len(step2.active_tracks) == 1
    assert len(step2.newly_counted_tracks) == 1
    assigned_id = step2.active_tracks[0].track_id

    # Same car stays inside region on frame 3: remains active, NOT re-counted
    step3 = tracker.update(
        [Detection((108, 100, 168, 150), 2, "car", 0.93)],
        frame_width=640,
        frame_height=360,
    )
    assert len(step3.active_tracks) == 1
    assert step3.active_tracks[0].track_id == assigned_id
    assert step3.newly_counted_tracks == []
    assert tracker.total_counted_vehicles == 1


def test_iou_tracker_survives_brief_occlusion_and_expires_after_max_missed() -> None:
    tracker = IoUVehicleTracker(iou_threshold=0.3, max_missed_frames=2, min_hits=1)

    s1 = tracker.update([Detection((50, 50, 110, 100), 5, "bus", 0.9)], 640, 360)
    tid = s1.active_tracks[0].track_id

    # 2 missed frames (brief occlusion) -> track remains alive, not active in current frame
    s2 = tracker.update([], 640, 360)
    s3 = tracker.update([], 640, 360)
    assert s2.expired_track_ids == []
    assert s3.expired_track_ids == []

    # Vehicle reappears at overlapping position -> keeps same track ID and isn't recounted
    s4 = tracker.update([Detection((52, 50, 112, 100), 5, "bus", 0.88)], 640, 360)
    assert len(s4.active_tracks) == 1
    assert s4.active_tracks[0].track_id == tid
    assert s4.newly_counted_tracks == []

    # Miss 3 consecutive frames (> max_missed_frames=2) -> track expires
    tracker.update([], 640, 360)
    tracker.update([], 640, 360)
    s7 = tracker.update([], 640, 360)
    assert s7.expired_track_ids == [tid]
    assert tracker.active_track_count == 0


def test_iou_tracker_smooths_class_flicker_and_warns() -> None:
    tracker = IoUVehicleTracker(iou_threshold=0.3, max_missed_frames=2, min_hits=1)
    tracker.update([Detection((100, 100, 160, 160), 2, "car", 0.9)], 640, 360)
    tracker.update([Detection((102, 100, 162, 160), 2, "car", 0.9)], 640, 360)
    # Single-frame mislabel as truck should trigger warning but keep majority vote "car"
    s3 = tracker.update([Detection((103, 100, 163, 160), 7, "truck", 0.55)], 640, 360)

    assert s3.id_switch_warnings == 1
    assert s3.active_tracks[0].class_name == "car"


def test_iou_tracker_filters_roi_and_counts_virtual_line_crossing() -> None:
    roi = RoadROI.from_box("road_lane", 0.1, 0.1, 0.9, 0.9)
    line = CountingLine("entry_line", start=(0.0, 0.5), end=(1.0, 0.5))
    tracker = IoUVehicleTracker(
        iou_threshold=0.3,
        max_missed_frames=2,
        min_hits=1,
        road_roi=roi,
        counting_line=line,
    )

    # Outside ROI (center (4, 4) < (10, 10)) -> ignored
    s0 = tracker.update([Detection((0, 0, 8, 8), 2, "car", 0.9)], 100, 100)
    assert s0.active_tracks == []

    # Inside ROI above line (center y=45 < 50) -> active, not crossed yet
    s1 = tracker.update([Detection((40, 30, 60, 60), 2, "car", 0.9)], 100, 100)
    assert len(s1.active_tracks) == 1
    assert s1.newly_counted_tracks == []

    # Moves across y=50 to center y=55 (IoU=0.5) -> counted ONCE on line crossing
    s2 = tracker.update([Detection((40, 40, 60, 70), 2, "car", 0.9)], 100, 100)
    assert len(s2.newly_counted_tracks) == 1

    # Continues moving below line (center y=65) -> never counted again
    s3 = tracker.update([Detection((40, 50, 60, 80), 2, "car", 0.9)], 100, 100)
    assert s3.newly_counted_tracks == []


def test_compute_iou_edge_cases() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
