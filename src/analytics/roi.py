"""Configurable road regions (ROIs) and virtual counting lines for HYDRA analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _validate_normalized_point(point: tuple[float, float], label: str) -> None:
    x, y = point
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(
            f"{label} coordinates must be normalized in [0.0, 1.0], got {point}."
        )


def _polygon_area_normalized(points: tuple[tuple[float, float], ...]) -> float:
    """Compute polygon area using the shoelace formula on [0, 1] coordinates."""
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def _point_in_polygon(
    x: float,
    y: float,
    polygon_px: list[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon check inclusive of boundary points."""
    n = len(polygon_px)
    inside = False
    for i in range(n):
        x1, y1 = polygon_px[i]
        x2, y2 = polygon_px[(i + 1) % n]
        # Check if point sits directly on segment (x1,y1)-(x2,y2)
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-6 and (
            min(x1, x2) - 1e-6 <= x <= max(x1, x2) + 1e-6
            and min(y1, y2) - 1e-6 <= y <= max(y1, y2) + 1e-6
        ):
            return True
        if (y1 > y) != (y2 > y):
            intersect_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersect_x:
                inside = not inside
    return inside


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if line segment a1-a2 intersects segment b1-b2."""

    def ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = ccw(b1, b2, a1)
    d2 = ccw(b1, b2, a2)
    d3 = ccw(a1, a2, b1)
    d4 = ccw(a1, a2, b2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    def on_segment(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return (
            min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
            and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
        )

    if abs(d1) <= 1e-6 and on_segment(b1, a1, b2):
        return True
    if abs(d2) <= 1e-6 and on_segment(b1, a2, b2):
        return True
    if abs(d3) <= 1e-6 and on_segment(a1, b1, a2):
        return True
    return bool(abs(d4) <= 1e-6 and on_segment(a1, b2, a2))


@dataclass(frozen=True, slots=True)
class RoadROI:
    """
    Normalized 2D road polygon used for detection filtering and density proxy metrics.

    Note: Normalized area is an image-plane fraction in (0.0, 1.0]. Without camera
    homography calibration and physical road length, density metrics derived from
    this ROI are image-based occupancy/density proxies, NOT vehicles per kilometer.
    """

    roi_id: str
    polygon: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    )

    def __post_init__(self) -> None:
        if not self.roi_id or not self.roi_id.strip():
            raise ValueError("roi_id must be non-empty.")
        if len(self.polygon) < 3:
            raise ValueError("RoadROI polygon must contain at least 3 vertices.")
        for idx, pt in enumerate(self.polygon):
            _validate_normalized_point(pt, f"RoadROI vertex {idx}")
        if self.normalized_area <= 0.0:
            raise ValueError("RoadROI polygon must have positive area.")

    @classmethod
    def from_box(
        cls,
        roi_id: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> RoadROI:
        """Build a rectangular RoadROI from normalized [0, 1] box coordinates."""
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                f"Normalized box must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, got {(x1, y1, x2, y2)}."
            )
        return cls(
            roi_id=roi_id,
            polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        )

    @property
    def normalized_area(self) -> float:
        """Fraction of image frame area covered by this ROI in (0, 1]."""
        return _polygon_area_normalized(self.polygon)

    def to_pixel_polygon(self, frame_width: int, frame_height: int) -> list[tuple[float, float]]:
        """Project normalized vertices onto pixel coordinates for a frame."""
        return [(x * frame_width, y * frame_height) for x, y in self.polygon]

    def contains_point(
        self,
        x: float,
        y: float,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """Return True if pixel point (x, y) lies inside this ROI."""
        poly_px = self.to_pixel_polygon(frame_width, frame_height)
        return _point_in_polygon(x, y, poly_px)


@dataclass(frozen=True, slots=True)
class QueueROI:
    """
    Configurable queue-monitoring region in normalized image coordinates.

    Assumptions & limitations:
    - Counts tracked vehicles whose centers lie inside this region as an
      image-space queue occupancy proxy (in vehicles), NOT physical queue length
      in meters.
    - Perspective foreshortening and partial occlusions in dense Indian traffic
      can undercount distant vehicles in the queue zone.
    """

    roi_id: str
    polygon: tuple[tuple[float, float], ...]
    assumptions: str = (
        "Image-space ROI occupancy proxy only; does not represent physical "
        "queue length in meters without camera homography calibration."
    )

    def __post_init__(self) -> None:
        if not self.roi_id or not self.roi_id.strip():
            raise ValueError("QueueROI roi_id must be non-empty.")
        if len(self.polygon) < 3:
            raise ValueError("QueueROI polygon must contain at least 3 vertices.")
        for idx, pt in enumerate(self.polygon):
            _validate_normalized_point(pt, f"QueueROI vertex {idx}")
        if _polygon_area_normalized(self.polygon) <= 0.0:
            raise ValueError("QueueROI polygon must have positive area.")

    @classmethod
    def from_box(
        cls,
        roi_id: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        assumptions: str | None = None,
    ) -> QueueROI:
        """Build a rectangular QueueROI from normalized [0, 1] box coordinates."""
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                f"Normalized box must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, got {(x1, y1, x2, y2)}."
            )
        kwargs = {
            "roi_id": roi_id,
            "polygon": ((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        }
        if assumptions is not None:
            kwargs["assumptions"] = assumptions
        return cls(**kwargs)

    def contains_point(
        self,
        x: float,
        y: float,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """Return True if pixel point (x, y) lies inside this queue region."""
        poly_px = [(px * frame_width, py * frame_height) for px, py in self.polygon]
        return _point_in_polygon(x, y, poly_px)


@dataclass(frozen=True, slots=True)
class CountingLine:
    """Virtual counting line in normalized [0, 1] coordinates for flow counting."""

    line_id: str
    start: tuple[float, float]
    end: tuple[float, float]

    def __post_init__(self) -> None:
        if not self.line_id or not self.line_id.strip():
            raise ValueError("line_id must be non-empty.")
        _validate_normalized_point(self.start, "CountingLine start")
        _validate_normalized_point(self.end, "CountingLine end")
        if self.start == self.end:
            raise ValueError("CountingLine start and end must be distinct points.")

    def crossed(
        self,
        prev_point: tuple[float, float],
        curr_point: tuple[float, float],
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """Return True if movement prev_point -> curr_point crosses this line."""
        if prev_point == curr_point:
            return False
        line_a = (self.start[0] * frame_width, self.start[1] * frame_height)
        line_b = (self.end[0] * frame_width, self.end[1] * frame_height)
        return _segments_intersect(prev_point, curr_point, line_a, line_b)
