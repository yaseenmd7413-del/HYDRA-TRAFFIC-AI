"""Isolated Milestone 4.4 dual-timescale traffic prediction experiment.

Keeps prediction updates at 10 seconds while comparing:
- Configuration A (`baseline_10s`): existing 24 causal 10s features
- Configuration B (`dual_10s_30s`): 10s features + causal 30s (3 x 10s) context
- Configuration C (`dual_10s_30s_60s`): 10s features + causal 30s and 60s (6 x 10s) context

Does not alter production pipelines, databases, model artifacts, or safety thresholds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.prediction.dataset import (
    FEATURE_COLUMNS as BASELINE_10S_FEATURES,
)
from src.prediction.dataset import (
    VALID_CONGESTION_LABELS,
    PreparedTrafficDataset,
    _build_causal_row,
    _split_into_contiguous_segments,
)
from src.simulation.evaluation import (
    SplitEvaluationResult,
    _evaluate_train_test_split,
    _within_session_chronological_split,
)
from src.simulation.models import SUMO_SOURCE_TYPE, SimulationProvenanceError
from src.simulation.scenarios import SCENARIO_REGISTRY
from src.simulation.sumo_source import SUMOTrafficSource
from src.simulation.window_experiment import (
    DEFAULT_EXPERIMENT_SEEDS,
    ExperimentObservation,
    ExperimentRepository,
    UncertaintyAndCalibrationMetrics,
    WindowExperimentRunSummary,
    _evaluate_uncertainty_and_calibration,
    run_window_size_experiment,
)

FEATURE_SET_BASELINE_10S = "baseline_10s"
FEATURE_SET_DUAL_30S = "dual_10s_30s"
FEATURE_SET_DUAL_30S_60S = "dual_10s_30s_60s"

CONTEXT_30S_FEATURES: tuple[str, ...] = (
    "ctx30_mean_flow_rate",
    "ctx30_max_flow_rate",
    "ctx30_mean_speed_mps",
    "ctx30_mean_halting",
    "ctx30_mean_density",
    "ctx30_high_congestion_ratio",
    "trend_flow_10s_vs_30s",
    "trend_density_10s_vs_30s",
)

CONTEXT_60S_FEATURES: tuple[str, ...] = (
    "ctx60_mean_flow_rate",
    "ctx60_max_flow_rate",
    "ctx60_mean_speed_mps",
    "ctx60_mean_halting",
    "ctx60_mean_density",
    "ctx60_high_congestion_ratio",
    "trend_flow_10s_vs_60s",
    "trend_flow_30s_vs_60s",
    "trend_density_30s_vs_60s",
)

DUAL_30S_FEATURES: tuple[str, ...] = BASELINE_10S_FEATURES + CONTEXT_30S_FEATURES
DUAL_30S_60S_FEATURES: tuple[str, ...] = DUAL_30S_FEATURES + CONTEXT_60S_FEATURES

DUAL_TIMESCALE_FEATURE_CONFIGS: dict[str, tuple[str, ...]] = {
    FEATURE_SET_BASELINE_10S: BASELINE_10S_FEATURES,
    FEATURE_SET_DUAL_30S: DUAL_30S_FEATURES,
    FEATURE_SET_DUAL_30S_60S: DUAL_30S_60S_FEATURES,
}

PROTECTED_DB_PATHS: tuple[Path, ...] = (
    config.DB_PATH,
    config.SIMULATION_DB_PATH,
    config.SIMULATION_WINDOW_EXP_DB_PATH,
)


def _assert_isolated_experiment_db(
    db_path: str | Path,
    blocked_db_paths: tuple[str | Path, ...] = PROTECTED_DB_PATHS,
) -> Path:
    resolved = Path(db_path).resolve()
    for blocked in blocked_db_paths:
        if resolved == Path(blocked).resolve():
            raise SimulationProvenanceError(
                f"Dual-timescale experiment refuses to access protected database {blocked}."
            )
    return Path(db_path)


class DualTimescaleRepository(ExperimentRepository):
    """Isolated SQLite repository exclusively for Milestone 4.4 dual-timescale runs."""

    def __init__(
        self,
        db_path: str | Path = config.SIMULATION_DUAL_TIMESCALE_DB_PATH,
        blocked_db_paths: tuple[str | Path, ...] = PROTECTED_DB_PATHS,
    ) -> None:
        super().__init__(db_path=db_path, blocked_db_paths=blocked_db_paths)


def _compute_rolling_context(
    segment: list[ExperimentObservation],
    idx: int,
    window_steps: int,
) -> dict[str, float] | None:
    """Compute causal rolling statistics over [idx - window_steps + 1, idx] strictly within segment.

    Returns None during warmup (idx + 1 < window_steps) so partial windows are never
    misrepresented as full 30s or 60s history.
    """
    if idx + 1 < window_steps:
        return None
    window = segment[idx - window_steps + 1 : idx + 1]
    flows = [float(item.flow_rate_per_min) for item in window]
    speeds = [float(item.mean_speed_mps) for item in window]
    haltings = [float(item.halting_vehicles) for item in window]
    densities = [float(item.density_score) for item in window]
    high_ratio = sum(1.0 for item in window if item.congestion_level == "high") / len(window)
    return {
        "mean_flow": float(np.mean(flows)),
        "max_flow": float(np.max(flows)),
        "mean_speed": float(np.mean(speeds)),
        "mean_halting": float(np.mean(haltings)),
        "mean_density": float(np.mean(densities)),
        "high_ratio": float(high_ratio),
    }


def _enrich_dual_timescale_row(
    base_row: dict[str, object],
    segment: list[ExperimentObservation],
    idx: int,
    feature_config: str,
) -> dict[str, object]:
    """Attach strictly causal 30s (3 x 10s) and 60s (6 x 10s) rolling context features."""
    row = dict(base_row)
    if feature_config == FEATURE_SET_BASELINE_10S:
        return row

    obs = segment[idx]
    ctx30 = _compute_rolling_context(segment, idx, window_steps=3)
    if ctx30 is None:
        row.update(
            {
                "ctx30_mean_flow_rate": float("nan"),
                "ctx30_max_flow_rate": float("nan"),
                "ctx30_mean_speed_mps": float("nan"),
                "ctx30_mean_halting": float("nan"),
                "ctx30_mean_density": float("nan"),
                "ctx30_high_congestion_ratio": float("nan"),
                "trend_flow_10s_vs_30s": float("nan"),
                "trend_density_10s_vs_30s": float("nan"),
            }
        )
    else:
        row.update(
            {
                "ctx30_mean_flow_rate": ctx30["mean_flow"],
                "ctx30_max_flow_rate": ctx30["max_flow"],
                "ctx30_mean_speed_mps": ctx30["mean_speed"],
                "ctx30_mean_halting": ctx30["mean_halting"],
                "ctx30_mean_density": ctx30["mean_density"],
                "ctx30_high_congestion_ratio": ctx30["high_ratio"],
                "trend_flow_10s_vs_30s": float(obs.flow_rate_per_min) - ctx30["mean_flow"],
                "trend_density_10s_vs_30s": float(obs.density_score) - ctx30["mean_density"],
            }
        )

    if feature_config == FEATURE_SET_DUAL_30S:
        return row

    ctx60 = _compute_rolling_context(segment, idx, window_steps=6)
    if ctx60 is None or ctx30 is None:
        row.update(
            {
                "ctx60_mean_flow_rate": float("nan"),
                "ctx60_max_flow_rate": float("nan"),
                "ctx60_mean_speed_mps": float("nan"),
                "ctx60_mean_halting": float("nan"),
                "ctx60_mean_density": float("nan"),
                "ctx60_high_congestion_ratio": float("nan"),
                "trend_flow_10s_vs_60s": float("nan"),
                "trend_flow_30s_vs_60s": float("nan"),
                "trend_density_30s_vs_60s": float("nan"),
            }
        )
    else:
        row.update(
            {
                "ctx60_mean_flow_rate": ctx60["mean_flow"],
                "ctx60_max_flow_rate": ctx60["max_flow"],
                "ctx60_mean_speed_mps": ctx60["mean_speed"],
                "ctx60_mean_halting": ctx60["mean_halting"],
                "ctx60_mean_density": ctx60["mean_density"],
                "ctx60_high_congestion_ratio": ctx60["high_ratio"],
                "trend_flow_10s_vs_60s": float(obs.flow_rate_per_min) - ctx60["mean_flow"],
                "trend_flow_30s_vs_60s": ctx30["mean_flow"] - ctx60["mean_flow"],
                "trend_density_30s_vs_60s": ctx30["mean_density"] - ctx60["mean_density"],
            }
        )
    return row


def build_dual_timescale_dataset(
    repository: ExperimentRepository,
    feature_config: str,
    scenario_name: str | None = None,
    expected_window_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
    max_gap_multiplier: float = config.DEFAULT_MAX_GAP_MULTIPLIER,
) -> PreparedTrafficDataset:
    """Construct causal 10s-target datasets with 10s / 30s / 60s historical context.

    Strictly isolates each session_id and splits at missing windows / timestamp gaps
    before computing rolling features or next-window targets.
    """
    if feature_config not in DUAL_TIMESCALE_FEATURE_CONFIGS:
        valid = ", ".join(DUAL_TIMESCALE_FEATURE_CONFIGS)
        raise ValueError(f"Unknown feature_config {feature_config!r}; expected one of: {valid}.")
    if expected_window_sec <= 0.0:
        raise ValueError("expected_window_sec must be > 0.")
    if max_gap_multiplier < 1.0:
        raise ValueError("max_gap_multiplier must be >= 1.0.")

    feature_names = DUAL_TIMESCALE_FEATURE_CONFIGS[feature_config]
    max_gap_sec = expected_window_sec * max_gap_multiplier

    sessions = repository.get_sessions(
        window_size_seconds=expected_window_sec,
        scenario_name=scenario_name,
    )
    all_observations = repository.get_observations(
        window_size_seconds=expected_window_sec,
        scenario_name=scenario_name,
    )
    for obs in all_observations:
        if obs.source_type != SUMO_SOURCE_TYPE or obs.is_live or not obs.is_simulated:
            raise SimulationProvenanceError(
                f"Observation id={obs.id} failed simulated non-live provenance check."
            )
        if abs(obs.window_size_seconds - expected_window_sec) > 1e-6:
            raise SimulationProvenanceError(
                f"Observation id={obs.id} has window_size_seconds={obs.window_size_seconds}, "
                f"expected {expected_window_sec}."
            )

    by_session: dict[str, list[ExperimentObservation]] = {}
    for obs in all_observations:
        by_session.setdefault(obs.session_id, []).append(obs)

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
        segments, gaps = _split_into_contiguous_segments(sess_obs, max_gap_sec=max_gap_sec)  # type: ignore[arg-type]
        total_gaps += gaps
        total_segments += len(segments)
        if segments:
            used_session_ids.append(sid)

        for seg in segments:
            exp_seg: list[ExperimentObservation] = seg  # type: ignore[assignment]
            for idx in range(len(exp_seg)):
                base_row = _build_causal_row(exp_seg, idx)  # type: ignore[arg-type]
                row = _enrich_dual_timescale_row(base_row, exp_seg, idx, feature_config)
                latest_row = row
                if idx + 1 >= len(exp_seg):
                    continue
                next_obs = exp_seg[idx + 1]
                if not np.isfinite(next_obs.flow_rate_per_min):
                    continue
                if next_obs.congestion_level not in VALID_CONGESTION_LABELS:
                    continue

                row_with_target = dict(row)
                row_with_target["target_next_flow_rate"] = float(next_obs.flow_rate_per_min)
                row_with_target["target_next_congestion"] = str(next_obs.congestion_level)
                supervised_rows.append(row_with_target)

                source_ids.add(exp_seg[idx].source_id)
                if exp_seg[idx].roi_id:
                    roi_ids.add(exp_seg[idx].roi_id)

    supervised_df = pd.DataFrame(supervised_rows)
    latest_df = pd.DataFrame([latest_row]) if latest_row is not None else None

    return PreparedTrafficDataset(
        supervised_df=supervised_df,
        feature_names=feature_names,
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


def run_dual_timescale_simulation(
    db_path: str | Path = config.SIMULATION_DUAL_TIMESCALE_DB_PATH,
    scenarios: tuple[str, ...] = tuple(SCENARIO_REGISTRY.keys()),
    seeds: tuple[int, ...] = DEFAULT_EXPERIMENT_SEEDS,
    duration_sec: float = config.DEFAULT_SIMULATION_DURATION_SEC,
    step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
    window_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
    use_gui: bool = False,
    monitored_region_norm_area: float = 1.0,
    clear_existing: bool = True,
    source_factory: Callable[..., SUMOTrafficSource] | None = None,
) -> WindowExperimentRunSummary:
    """Run controlled SUMO 10s simulation sessions into the isolated dual-timescale DB."""
    target_db = _assert_isolated_experiment_db(db_path)
    return run_window_size_experiment(
        db_path=target_db,
        scenarios=scenarios,
        window_sizes=(float(window_sec),),
        seeds=seeds,
        duration_sec=duration_sec,
        step_length_sec=step_length_sec,
        use_gui=use_gui,
        monitored_region_norm_area=monitored_region_norm_area,
        clear_existing=clear_existing,
        source_factory=source_factory,
    )


@dataclass(frozen=True, slots=True)
class DualTimescaleEvalCell:
    """Evaluation output for one (feature_config, scenario_or_combined) pair."""

    feature_config: str
    feature_count: int
    scenario_name: str
    total_observations: int
    sessions_count: int
    contiguous_segments: int
    gaps_detected: int
    split_eval: SplitEvaluationResult
    uncertainty_metrics: UncertaintyAndCalibrationMetrics | None


@dataclass(frozen=True, slots=True)
class DualTimescaleExperimentReport:
    """Complete comparison of baseline 10s vs +30s vs +30s+60s on identical 10s targets."""

    db_path: Path
    window_sec: float
    scenarios: tuple[str, ...]
    feature_configs: tuple[str, ...]
    total_sessions: int
    total_observations: int
    combined_results: dict[str, DualTimescaleEvalCell]
    per_scenario_results: dict[tuple[str, str], DualTimescaleEvalCell]


def _evaluate_dual_cell(
    repo: DualTimescaleRepository,
    feature_config: str,
    scenario_name: str | None,
    expected_window_sec: float,
) -> DualTimescaleEvalCell:
    label = scenario_name if scenario_name is not None else "combined"
    dataset = build_dual_timescale_dataset(
        repository=repo,
        feature_config=feature_config,
        scenario_name=scenario_name,
        expected_window_sec=expected_window_sec,
    )
    if dataset.valid_pairs > 0 and dataset.session_ids:
        train_df, test_df = _within_session_chronological_split(
            dataset.supervised_df,
            dataset.session_ids,
            test_fraction=config.DEFAULT_TEST_FRACTION,
        )
    else:
        train_df = pd.DataFrame()
        test_df = pd.DataFrame()

    split_eval, bundle, metadata = _evaluate_train_test_split(
        f"{feature_config}_{label}",
        dataset,
        train_df,
        test_df,
    )
    uncertainty_metrics = _evaluate_uncertainty_and_calibration(
        split_eval=split_eval,
        bundle=bundle,
        metadata=metadata,
        dataset=dataset,
        train_df=train_df,
        test_df=test_df,
    )
    return DualTimescaleEvalCell(
        feature_config=feature_config,
        feature_count=len(dataset.feature_names),
        scenario_name=label,
        total_observations=dataset.total_observations,
        sessions_count=dataset.sessions_seen,
        contiguous_segments=dataset.contiguous_segments,
        gaps_detected=dataset.gaps_detected,
        split_eval=split_eval,
        uncertainty_metrics=uncertainty_metrics,
    )


def evaluate_dual_timescale_experiment(
    db_path: str | Path = config.SIMULATION_DUAL_TIMESCALE_DB_PATH,
    scenarios: tuple[str, ...] | None = None,
    feature_configs: tuple[str, ...] = (
        FEATURE_SET_BASELINE_10S,
        FEATURE_SET_DUAL_30S,
        FEATURE_SET_DUAL_30S_60S,
    ),
    expected_window_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
) -> DualTimescaleExperimentReport:
    """Evaluate all three feature configurations under identical chronological splits."""
    repo = DualTimescaleRepository(db_path=db_path)
    resolved_scenarios = tuple(scenarios or repo.get_scenarios())

    combined: dict[str, DualTimescaleEvalCell] = {}
    per_scenario: dict[tuple[str, str], DualTimescaleEvalCell] = {}

    for cfg_name in feature_configs:
        combined[cfg_name] = _evaluate_dual_cell(
            repo=repo,
            feature_config=cfg_name,
            scenario_name=None,
            expected_window_sec=expected_window_sec,
        )
        for sc in resolved_scenarios:
            per_scenario[(cfg_name, sc)] = _evaluate_dual_cell(
                repo=repo,
                feature_config=cfg_name,
                scenario_name=sc,
                expected_window_sec=expected_window_sec,
            )

    return DualTimescaleExperimentReport(
        db_path=repo.db_path,
        window_sec=float(expected_window_sec),
        scenarios=resolved_scenarios,
        feature_configs=tuple(feature_configs),
        total_sessions=repo.count_sessions(),
        total_observations=repo.count_observations(),
        combined_results=combined,
        per_scenario_results=per_scenario,
    )


__all__ = [
    "CONTEXT_30S_FEATURES",
    "CONTEXT_60S_FEATURES",
    "DUAL_30S_60S_FEATURES",
    "DUAL_30S_FEATURES",
    "DUAL_TIMESCALE_FEATURE_CONFIGS",
    "FEATURE_SET_BASELINE_10S",
    "FEATURE_SET_DUAL_30S",
    "FEATURE_SET_DUAL_30S_60S",
    "PROTECTED_DB_PATHS",
    "DualTimescaleEvalCell",
    "DualTimescaleExperimentReport",
    "DualTimescaleRepository",
    "build_dual_timescale_dataset",
    "evaluate_dual_timescale_experiment",
    "run_dual_timescale_simulation",
]
