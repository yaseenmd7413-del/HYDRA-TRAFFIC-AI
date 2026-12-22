"""Chronological, leakage-free dataset builder from HYDRA SQLite observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

import config
from src.storage.models import TrafficObservation
from src.storage.repository import TrafficRepository

VALID_CONGESTION_LABELS = frozenset({"low", "medium", "high"})

FEATURE_COLUMNS: tuple[str, ...] = (
    "total_vehicles",
    "car_count",
    "two_wheeler_count",
    "bus_count",
    "truck_count",
    "pcu_load",
    "flow_rate_per_min",
    "density_score",
    "queue_estimate",
    "lag1_flow_rate",
    "lag2_flow_rate",
    "lag1_density_score",
    "lag2_density_score",
    "lag1_pcu_load",
    "rolling3_mean_flow",
    "rolling3_mean_density",
    "flow_delta_1",
    "density_delta_1",
    "video_elapsed_sec",
    "is_live",
    "has_genuine_capture_time",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
)


@dataclass(frozen=True, slots=True)
class PreparedTrafficDataset:
    """Supervised dataset and diagnostics built from SQLite traffic observations."""

    supervised_df: pd.DataFrame
    feature_names: tuple[str, ...]
    latest_features_df: pd.DataFrame | None
    total_observations: int
    sessions_seen: int
    session_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    roi_ids: tuple[str, ...]
    contiguous_segments: int
    gaps_detected: int
    valid_pairs: int


def _extract_capture_time_features(obs: TrafficObservation) -> tuple[float, float, float, float]:
    """
    Extract calendar features ONLY for live captures with genuine wall-clock time.

    For recorded videos (is_live=False), processing_timestamp reflects when the
    file was processed on the laptop, NOT when the road footage was captured, so
    calendar features are honestly represented as NaN.
    """
    if not obs.is_live:
        return (0.0, float("nan"), float("nan"), float("nan"))

    try:
        dt = datetime.fromisoformat(obs.processing_timestamp)
    except ValueError:
        return (0.0, float("nan"), float("nan"), float("nan"))

    hour = float(dt.hour + dt.minute / 60.0)
    dow = float(dt.weekday())
    is_weekend = 1.0 if dt.weekday() >= 5 else 0.0
    return (1.0, hour, dow, is_weekend)


def _split_into_contiguous_segments(
    observations: list[TrafficObservation],
    max_gap_sec: float,
) -> tuple[list[list[TrafficObservation]], int]:
    """Split a single session's sorted observations wherever gaps/non-monotonic steps occur."""
    if not observations:
        return [], 0

    ordered = sorted(observations, key=lambda o: (o.video_timestamp_sec, o.id or 0))
    segments: list[list[TrafficObservation]] = [[ordered[0]]]
    gaps_detected = 0

    for obs in ordered[1:]:
        prev = segments[-1][-1]
        dt = obs.video_timestamp_sec - prev.video_timestamp_sec
        if dt <= 0.0 or dt > max_gap_sec:
            gaps_detected += 1
            segments.append([obs])
        else:
            segments[-1].append(obs)

    return segments, gaps_detected


def _build_causal_row(
    segment: list[TrafficObservation],
    idx: int,
) -> dict[str, object]:
    """Build causal feature dictionary at index idx using ONLY segment[:idx+1]."""
    obs = segment[idx]
    prev1 = segment[idx - 1] if idx >= 1 else None
    prev2 = segment[idx - 2] if idx >= 2 else None

    window_slice = segment[max(0, idx - 2) : idx + 1]
    rolling3_flow = float(np.mean([row.flow_rate_per_min for row in window_slice]))
    rolling3_density = float(np.mean([row.density_score for row in window_slice]))

    lag1_flow = float(prev1.flow_rate_per_min) if prev1 is not None else float("nan")
    lag2_flow = float(prev2.flow_rate_per_min) if prev2 is not None else float("nan")
    lag1_density = float(prev1.density_score) if prev1 is not None else float("nan")
    lag2_density = float(prev2.density_score) if prev2 is not None else float("nan")
    lag1_pcu = float(prev1.pcu_load) if prev1 is not None else float("nan")

    flow_delta_1 = (
        float(obs.flow_rate_per_min - prev1.flow_rate_per_min)
        if prev1 is not None
        else float("nan")
    )
    density_delta_1 = (
        float(obs.density_score - prev1.density_score)
        if prev1 is not None
        else float("nan")
    )

    has_capture_time, hour_of_day, day_of_week, is_weekend = _extract_capture_time_features(obs)

    return {
        "total_vehicles": float(obs.total_vehicles),
        "car_count": float(obs.car_count),
        "two_wheeler_count": float(obs.two_wheeler_count),
        "bus_count": float(obs.bus_count),
        "truck_count": float(obs.truck_count),
        "pcu_load": float(obs.pcu_load),
        "flow_rate_per_min": float(obs.flow_rate_per_min),
        "density_score": float(obs.density_score),
        "queue_estimate": (
            float(obs.queue_estimate) if obs.queue_estimate is not None else float("nan")
        ),
        "lag1_flow_rate": lag1_flow,
        "lag2_flow_rate": lag2_flow,
        "lag1_density_score": lag1_density,
        "lag2_density_score": lag2_density,
        "lag1_pcu_load": lag1_pcu,
        "rolling3_mean_flow": rolling3_flow,
        "rolling3_mean_density": rolling3_density,
        "flow_delta_1": flow_delta_1,
        "density_delta_1": density_delta_1,
        "video_elapsed_sec": float(obs.video_timestamp_sec),
        "is_live": 1.0 if obs.is_live else 0.0,
        "has_genuine_capture_time": has_capture_time,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        # Provenance columns (excluded from model feature matrix)
        "session_id": obs.session_id,
        "source_id": obs.source_id,
        "roi_id": obs.roi_id,
        "video_timestamp_sec": float(obs.video_timestamp_sec),
        "processing_timestamp": obs.processing_timestamp,
        "congestion_level_current": obs.congestion_level,
    }


def build_supervised_dataset(
    repository: TrafficRepository,
    expected_window_sec: float = config.DEFAULT_WINDOW_SECONDS,
    max_gap_multiplier: float = config.DEFAULT_MAX_GAP_MULTIPLIER,
) -> PreparedTrafficDataset:
    """
    Construct chronological (t -> t+1) supervised rows strictly within contiguous sessions.

    Prevents leakage across session boundaries and refuses to bridge missing windows.
    """
    if expected_window_sec <= 0.0:
        raise ValueError("expected_window_sec must be > 0.")
    if max_gap_multiplier < 1.0:
        raise ValueError("max_gap_multiplier must be >= 1.0.")

    max_gap_sec = expected_window_sec * max_gap_multiplier
    sessions = repository.get_sessions()
    all_observations = repository.get_observations()

    by_session: dict[str, list[TrafficObservation]] = {}
    for obs in all_observations:
        by_session.setdefault(obs.session_id, []).append(obs)

    # Order sessions chronologically by started_at; include only sessions with observations.
    ordered_session_ids = [
        sess.session_id
        for sess in sessions
        if sess.status != "superseded" and sess.session_id in by_session
    ]
    seen_set = set(ordered_session_ids)
    for sid in by_session:
        if sid not in seen_set:
            ordered_session_ids.append(sid)

    supervised_rows: list[dict[str, object]] = []
    latest_row: dict[str, object] | None = None
    total_segments = 0
    total_gaps = 0
    used_session_ids: list[str] = []
    source_ids: set[str] = set()
    roi_ids: set[str] = set()

    for sid in ordered_session_ids:
        sess_obs = by_session[sid]
        segments, gaps = _split_into_contiguous_segments(sess_obs, max_gap_sec=max_gap_sec)
        total_gaps += gaps
        total_segments += len(segments)
        if segments:
            used_session_ids.append(sid)

        for seg in segments:
            for idx in range(len(seg)):
                row = _build_causal_row(seg, idx)
                latest_row = row
                if idx + 1 >= len(seg):
                    continue
                next_obs = seg[idx + 1]
                if not np.isfinite(next_obs.flow_rate_per_min):
                    continue
                if next_obs.congestion_level not in VALID_CONGESTION_LABELS:
                    continue

                row_with_target = dict(row)
                row_with_target["target_next_flow_rate"] = float(next_obs.flow_rate_per_min)
                row_with_target["target_next_congestion"] = str(next_obs.congestion_level)
                supervised_rows.append(row_with_target)

                source_ids.add(seg[idx].source_id)
                if seg[idx].roi_id:
                    roi_ids.add(seg[idx].roi_id)

    supervised_df = pd.DataFrame(supervised_rows)
    latest_df = pd.DataFrame([latest_row]) if latest_row is not None else None

    return PreparedTrafficDataset(
        supervised_df=supervised_df,
        feature_names=FEATURE_COLUMNS,
        latest_features_df=latest_df,
        total_observations=len(all_observations),
        sessions_seen=len(used_session_ids),
        session_ids=tuple(used_session_ids),
        source_ids=tuple(sorted(source_ids)),
        roi_ids=tuple(sorted(roi_ids)),
        contiguous_segments=total_segments,
        gaps_detected=total_gaps,
        valid_pairs=len(supervised_rows),
    )
