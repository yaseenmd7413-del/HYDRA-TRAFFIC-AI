"""Lightweight CPU IoU multi-object tracker for HYDRA vehicle counting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import config
from src.analytics.roi import CountingLine, RoadROI
from src.detection.detector import Detection


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _shift_bbox(
    bbox: tuple[float, float, float, float],
    dx: float,
    dy: float,
) -> tuple[float, float, float, float]:
    return (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)


@dataclass(slots=True)
class TrackState:
    """Persistent tracked vehicle state across sequential frames."""

    track_id: int
    bbox: tuple[float, float, float, float]
    class_name: str
    confidence: float
    hits: int = 1
    age: int = 1
    missed_frames: int = 0
    is_confirmed: bool = False
    prev_center: tuple[float, float] | None = None
    curr_center: tuple[float, float] = (0.0, 0.0)
    velocity: tuple[float, float] = (0.0, 0.0)
    class_votes: Counter[str] = field(default_factory=Counter)
    class_switch_count: int = 0

    def __post_init__(self) -> None:
        if not self.class_votes:
            self.class_votes[self.class_name] = 1
        if self.curr_center == (0.0, 0.0):
            self.curr_center = _bbox_center(self.bbox)


@dataclass(frozen=True, slots=True)
class TrackingStepResult:
    """Output produced by IoUVehicleTracker.update for one video frame."""

    active_tracks: list[TrackState]
    newly_counted_tracks: list[TrackState]
    expired_track_ids: list[int]
    id_switch_warnings: int


class IoUVehicleTracker:
    """
    Lightweight CPU IoU + constant-velocity tracker.

    Design & reliability:
    - Assigns persistent track_id values using greedy IoU matching with bounded
      short-term velocity extrapolation during missed detections / brief occlusion.
    - Smooths vehicle class labels by majority vote over track history.
    - Emits newly_counted_tracks AT MOST ONCE per track_id (either on confirmed
      RoadROI entry or virtual CountingLine crossing) so stationary vehicles across
      multiple time windows are never double-counted as new arrivals.

    Known limitations (IoU-only tracking):
    - Does not use visual appearance / ReID embeddings.
    - Heavy occlusion, crossing paths in dense Indian traffic, or large frame
      skipping strides can cause ID switches or fragmented tracks.
    """

    def __init__(
        self,
        iou_threshold: float = config.DEFAULT_TRACKER_IOU_THRESHOLD,
        max_missed_frames: int = config.DEFAULT_TRACKER_MAX_MISSED_FRAMES,
        min_hits: int = config.DEFAULT_TRACKER_MIN_HITS,
        road_roi: RoadROI | None = None,
        counting_line: CountingLine | None = None,
        max_velocity_shift_px: float = 40.0,
    ) -> None:
        if not (0.0 < iou_threshold < 1.0):
            raise ValueError("iou_threshold must be in (0.0, 1.0).")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be >= 0.")
        if min_hits < 1:
            raise ValueError("min_hits must be >= 1.")
        if max_velocity_shift_px < 0.0:
            raise ValueError("max_velocity_shift_px must be >= 0.0.")

        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self.min_hits = int(min_hits)
        self.road_roi = road_roi
        self.counting_line = counting_line
        self.max_velocity_shift_px = float(max_velocity_shift_px)

        self._next_track_id = 1
        self._tracks: dict[int, TrackState] = {}
        self._counted_track_ids: set[int] = set()
        self.total_id_switch_warnings = 0

    @property
    def active_track_count(self) -> int:
        """Number of currently alive (confirmed and unconfirmed) tracks."""
        return len(self._tracks)

    @property
    def total_counted_vehicles(self) -> int:
        """Cumulative unique tracks counted so far across all windows."""
        return len(self._counted_track_ids)

    def _filter_to_roi(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> list[Detection]:
        if self.road_roi is None:
            return detections
        kept: list[Detection] = []
        for det in detections:
            cx, cy = det.center
            if self.road_roi.contains_point(cx, cy, frame_width, frame_height):
                kept.append(det)
        return kept

    def _predict_box(self, track: TrackState) -> tuple[float, float, float, float]:
        vx, vy = track.velocity
        dx = max(-self.max_velocity_shift_px, min(self.max_velocity_shift_px, vx))
        dy = max(-self.max_velocity_shift_px, min(self.max_velocity_shift_px, vy))
        return _shift_bbox(track.bbox, dx, dy)

    def _match_detections(
        self,
        detections: list[Detection],
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        """Greedy IoU assignment prioritizing high IoU and matching class ties."""
        track_ids = list(self._tracks.keys())
        if not track_ids or not detections:
            return [], set(track_ids), set(range(len(detections)))

        candidates: list[tuple[float, int, int]] = []
        for tid in track_ids:
            predicted_box = self._predict_box(self._tracks[tid])
            track_cls = self._tracks[tid].class_name
            for det_idx, det in enumerate(detections):
                iou = compute_iou(predicted_box, det.bbox)
                if iou >= self.iou_threshold:
                    # Small tie-breaker favoring same-class associations
                    score = iou + (0.02 if det.class_name == track_cls else 0.0)
                    candidates.append((score, tid, det_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_pairs: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_dets: set[int] = set()

        for _, tid, det_idx in candidates:
            if tid in used_tracks or det_idx in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(det_idx)
            matched_pairs.append((tid, det_idx))

        unmatched_tracks = set(track_ids) - used_tracks
        unmatched_dets = set(range(len(detections))) - used_dets
        return matched_pairs, unmatched_tracks, unmatched_dets

    def _should_count_arrival(
        self,
        track: TrackState,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        if not track.is_confirmed or track.track_id in self._counted_track_ids:
            return False
        if self.counting_line is None:
            return True
        if track.prev_center is None:
            return False
        return self.counting_line.crossed(
            track.prev_center,
            track.curr_center,
            frame_width,
            frame_height,
        )

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> TrackingStepResult:
        """Update tracker state for one frame and emit unique arrival events."""
        roi_detections = self._filter_to_roi(detections, frame_width, frame_height)
        matched_pairs, unmatched_tracks, unmatched_dets = self._match_detections(roi_detections)

        step_id_switch_warnings = 0

        # 1. Update matched tracks
        for tid, det_idx in matched_pairs:
            track = self._tracks[tid]
            det = roi_detections[det_idx]
            new_center = det.center

            prev_cx, prev_cy = track.curr_center
            raw_vx = new_center[0] - prev_cx
            raw_vy = new_center[1] - prev_cy
            smooth_vx = 0.5 * track.velocity[0] + 0.5 * raw_vx
            smooth_vy = 0.5 * track.velocity[1] + 0.5 * raw_vy

            if det.class_name != track.class_name:
                track.class_switch_count += 1
                step_id_switch_warnings += 1
                self.total_id_switch_warnings += 1

            track.class_votes[det.class_name] += 1
            track.class_name = track.class_votes.most_common(1)[0][0]
            track.prev_center = track.curr_center
            track.curr_center = new_center
            track.velocity = (smooth_vx, smooth_vy)
            track.bbox = det.bbox
            track.confidence = det.confidence
            track.hits += 1
            track.age += 1
            track.missed_frames = 0
            if track.hits >= self.min_hits:
                track.is_confirmed = True

        # 2. Age unmatched tracks (brief occlusion tolerance) and expire stale ones
        expired_ids: list[int] = []
        for tid in unmatched_tracks:
            track = self._tracks[tid]
            track.age += 1
            track.missed_frames += 1
            if track.missed_frames > self.max_missed_frames:
                expired_ids.append(tid)
            else:
                # Coast bounding box slightly using damped velocity during brief occlusion
                predicted = self._predict_box(track)
                track.prev_center = track.curr_center
                track.bbox = predicted
                track.curr_center = _bbox_center(predicted)
                track.velocity = (track.velocity[0] * 0.7, track.velocity[1] * 0.7)

        for tid in expired_ids:
            del self._tracks[tid]

        # 3. Spawn new tracks for unmatched detections inside the ROI
        for det_idx in sorted(unmatched_dets):
            det = roi_detections[det_idx]
            tid = self._next_track_id
            self._next_track_id += 1
            track = TrackState(
                track_id=tid,
                bbox=det.bbox,
                class_name=det.class_name,
                confidence=det.confidence,
                hits=1,
                age=1,
                missed_frames=0,
                is_confirmed=self.min_hits <= 1,
                prev_center=None,
                curr_center=det.center,
            )
            self._tracks[tid] = track

        # 4. Collect confirmed active tracks and unique arrival / line-crossing events
        active_confirmed: list[TrackState] = []
        newly_counted: list[TrackState] = []
        for track in self._tracks.values():
            if track.is_confirmed and track.missed_frames == 0:
                active_confirmed.append(track)
            if self._should_count_arrival(track, frame_width, frame_height):
                self._counted_track_ids.add(track.track_id)
                newly_counted.append(track)

        return TrackingStepResult(
            active_tracks=active_confirmed,
            newly_counted_tracks=newly_counted,
            expired_track_ids=expired_ids,
            id_switch_warnings=step_id_switch_warnings,
        )
