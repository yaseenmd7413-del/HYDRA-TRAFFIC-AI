"""SUMO + TraCI traffic simulation source adapter for HYDRA Stage 1D."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import config
from src.analytics.metrics import CongestionThresholds, classify_congestion
from src.simulation.models import (
    SUMO_SOURCE_TYPE,
    SimulationError,
    SimulationWindowMetrics,
)


class SUMOConnectionError(SimulationError):
    """Raised when Eclipse SUMO binaries or TraCI connection cannot be started."""


@dataclass(frozen=True, slots=True)
class SUMOStepSnapshot:
    """Single simulation-step snapshot extracted from TraCI."""

    sim_time_sec: float
    vehicle_classes: dict[str, str]
    mean_speed_mps: float
    halting_vehicles: int


BinaryResolver = Callable[[str], str]


def _default_traci_client() -> Any:
    import traci

    return traci


def _default_binary_resolver(binary_name: str) -> str:
    import sumolib

    return sumolib.checkBinary(binary_name)


def map_sumo_vehicle_type(
    raw_type_id: str,
    type_map: dict[str, str] | None = None,
) -> str:
    """Map a SUMO vType ID to a standardized HYDRA simulated vehicle class."""
    mapping = type_map or config.SUMO_VEHICLE_TYPE_MAP
    normalized = (raw_type_id or "").strip().lower()
    if normalized in mapping:
        return mapping[normalized]
    for prefix, target_class in mapping.items():
        if normalized.startswith((f"{prefix}_", f"{prefix}-", f"{prefix}.")):
            return target_class
    return "other"


class SUMOWindowAggregator:
    """Aggregates sequential SUMOStepSnapshot frames into non-overlapping fixed windows."""

    def __init__(
        self,
        scenario_name: str,
        step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
        window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
        monitored_edges: tuple[str, ...] | None = None,
        monitored_region_norm_area: float = 1.0,
        pcu_weights: dict[str, float] | None = None,
        congestion_thresholds: CongestionThresholds | None = None,
    ) -> None:
        if step_length_sec <= 0.0:
            raise ValueError("step_length_sec must be > 0.")
        if window_duration_sec < step_length_sec:
            raise ValueError("window_duration_sec must be >= step_length_sec.")
        if not (0.0 < monitored_region_norm_area <= 1.0):
            raise ValueError("monitored_region_norm_area must be in (0.0, 1.0].")

        self.scenario_name = scenario_name
        self.step_length_sec = float(step_length_sec)
        self.window_duration_sec = float(window_duration_sec)
        self.monitored_edges = monitored_edges
        self.monitored_region_norm_area = float(monitored_region_norm_area)
        self.pcu_weights = dict(pcu_weights or config.SIMULATION_PCU_WEIGHTS)
        self.congestion_thresholds = congestion_thresholds or CongestionThresholds()

        self._seen_vehicle_ids: set[str] = set()
        self._window_start_sec: float | None = None
        self._first_step_ts: float | None = None
        self._last_step_ts = 0.0
        self._steps_sampled = 0
        self._new_counts: Counter[str] = Counter()
        self._active_counts: list[int] = []
        self._speed_samples: list[float] = []
        self._halting_samples: list[int] = []
        self._pcu_samples: list[float] = []

    def reset(self) -> None:
        """Reset all accumulators and seen vehicle tracking for a new run."""
        self._seen_vehicle_ids.clear()
        self._window_start_sec = None
        self._first_step_ts = None
        self._last_step_ts = 0.0
        self._reset_window(None, None)

    def _reset_window(self, next_start: float | None, next_first_ts: float | None) -> None:
        self._window_start_sec = next_start
        self._first_step_ts = next_first_ts
        self._steps_sampled = 0
        self._new_counts.clear()
        self._active_counts.clear()
        self._speed_samples.clear()
        self._halting_samples.clear()
        self._pcu_samples.clear()

    def _build_metrics(self, window_start_sec: float, window_end_sec: float) -> SimulationWindowMetrics:
        duration = max(window_end_sec - window_start_sec, self.step_length_sec)
        car_count = self._new_counts["car"]
        two_wheeler_count = self._new_counts["motorcycle"]
        auto_rickshaw_count = self._new_counts["auto_rickshaw"]
        bus_count = self._new_counts["bus"]
        truck_count = self._new_counts["truck"]
        other_count = self._new_counts["other"]
        newly_counted = (
            car_count
            + two_wheeler_count
            + auto_rickshaw_count
            + bus_count
            + truck_count
            + other_count
        )

        flow_rate_per_min = newly_counted * (60.0 / duration)
        mean_active = (
            sum(self._active_counts) / len(self._active_counts) if self._active_counts else 0.0
        )
        peak_active = max(self._active_counts, default=0)
        mean_speed = (
            sum(self._speed_samples) / len(self._speed_samples) if self._speed_samples else 0.0
        )
        mean_halting = (
            sum(self._halting_samples) / len(self._halting_samples)
            if self._halting_samples
            else 0.0
        )
        mean_pcu = sum(self._pcu_samples) / len(self._pcu_samples) if self._pcu_samples else 0.0
        density_score = mean_active / self.monitored_region_norm_area
        congestion_level = classify_congestion(density_score, self.congestion_thresholds)

        region_id = (
            ",".join(self.monitored_edges)
            if self.monitored_edges is not None
            else f"sumo_network:{self.scenario_name}"
        )

        return SimulationWindowMetrics(
            window_start_sec=round(window_start_sec, 6),
            window_end_sec=round(window_end_sec, 6),
            window_duration_sec=round(duration, 6),
            steps_sampled=self._steps_sampled,
            newly_counted_vehicles=newly_counted,
            car_count=car_count,
            two_wheeler_count=two_wheeler_count,
            auto_rickshaw_count=auto_rickshaw_count,
            bus_count=bus_count,
            truck_count=truck_count,
            other_count=other_count,
            flow_rate_per_min=round(flow_rate_per_min, 4),
            mean_active_vehicles=round(mean_active, 4),
            peak_active_vehicles=peak_active,
            mean_speed_mps=round(mean_speed, 4),
            halting_vehicles=round(mean_halting, 4),
            queue_estimate=round(mean_halting, 4),
            pcu_load=round(mean_pcu, 4),
            density_score=round(density_score, 4),
            congestion_level=congestion_level,
            monitored_region_id=region_id,
        )

    def record_step(self, snapshot: SUMOStepSnapshot) -> SimulationWindowMetrics | None:
        """Record one step snapshot; emit SimulationWindowMetrics when the window completes."""
        if self._window_start_sec is None:
            self._window_start_sec = max(0.0, snapshot.sim_time_sec - self.step_length_sec)
            if snapshot.sim_time_sec == 0.0:
                self._window_start_sec = 0.0
            self._first_step_ts = snapshot.sim_time_sec

        completed: SimulationWindowMetrics | None = None
        elapsed = snapshot.sim_time_sec - self._window_start_sec
        rollover_needed = self._steps_sampled > 0 and (
            (self._first_step_ts == self._window_start_sec and elapsed >= self.window_duration_sec)
            or (
                self._first_step_ts != self._window_start_sec
                and elapsed > self.window_duration_sec
            )
        )
        if rollover_needed:
            boundary = self._window_start_sec + self.window_duration_sec
            completed = self._build_metrics(self._window_start_sec, boundary)
            self._reset_window(boundary, snapshot.sim_time_sec)

        self._last_step_ts = snapshot.sim_time_sec
        self._steps_sampled += 1

        for vid, cls_name in snapshot.vehicle_classes.items():
            if vid not in self._seen_vehicle_ids:
                self._seen_vehicle_ids.add(vid)
                self._new_counts[cls_name] += 1

        self._active_counts.append(len(snapshot.vehicle_classes))
        self._speed_samples.append(snapshot.mean_speed_mps)
        self._halting_samples.append(snapshot.halting_vehicles)
        step_pcu = sum(
            self.pcu_weights.get(cls_name, 1.0)
            for cls_name in snapshot.vehicle_classes.values()
        )
        self._pcu_samples.append(step_pcu)
        return completed

    def flush(self) -> SimulationWindowMetrics | None:
        """Emit remaining accumulated steps at simulation end, if any."""
        if self._steps_sampled == 0 or self._window_start_sec is None:
            return None
        end_sec = max(self._last_step_ts, self._window_start_sec + self.step_length_sec)
        metrics = self._build_metrics(self._window_start_sec, end_sec)
        self._reset_window(None, None)
        return metrics


class SUMOTrafficSource:
    """
    Adapter that connects to Eclipse SUMO via Python TraCI and emits aggregated
    10-second simulation traffic metrics.

    Important provenance contract:
    - source_type is always "sumo_simulation"
    - is_live is always False
    - is_simulated is always True
    - Outputs represent simulator state from TraCI, NEVER YOLO camera detections.
    """

    def __init__(
        self,
        sumocfg_path: str | Path,
        source_id: str = "sumo:virtual_junction",
        scenario_name: str = "default_scenario",
        use_gui: bool = False,
        step_length_sec: float = config.DEFAULT_SIMULATION_STEP_SEC,
        window_duration_sec: float = config.DEFAULT_SIMULATION_WINDOW_SEC,
        monitored_edges: tuple[str, ...] | None = None,
        monitored_region_norm_area: float = 1.0,
        vehicle_type_map: dict[str, str] | None = None,
        pcu_weights: dict[str, float] | None = None,
        congestion_thresholds: CongestionThresholds | None = None,
        traci_client: Any | None = None,
        binary_resolver: BinaryResolver | None = None,
        seed: int | None = None,
    ) -> None:
        if not source_id or not source_id.strip():
            raise ValueError("source_id must be non-empty.")
        if not scenario_name or not scenario_name.strip():
            raise ValueError("scenario_name must be non-empty.")
        if step_length_sec <= 0.0:
            raise ValueError("step_length_sec must be > 0.")
        if window_duration_sec < step_length_sec:
            raise ValueError("window_duration_sec must be >= step_length_sec.")
        if not (0.0 < monitored_region_norm_area <= 1.0):
            raise ValueError("monitored_region_norm_area must be in (0.0, 1.0].")

        self.sumocfg_path = Path(sumocfg_path)
        self.source_id = source_id.strip()
        self.scenario_name = scenario_name.strip()
        self.use_gui = bool(use_gui)
        self.step_length_sec = float(step_length_sec)
        self.window_duration_sec = float(window_duration_sec)
        self.monitored_edges = tuple(monitored_edges) if monitored_edges else None
        self.monitored_region_norm_area = float(monitored_region_norm_area)
        self.vehicle_type_map = dict(vehicle_type_map or config.SUMO_VEHICLE_TYPE_MAP)
        self.pcu_weights = dict(pcu_weights or config.SIMULATION_PCU_WEIGHTS)
        self.congestion_thresholds = congestion_thresholds or CongestionThresholds()

        self.seed = seed
        self._traci_client = traci_client
        self._binary_resolver = binary_resolver or _default_binary_resolver
        self._is_opened = False
        self._seen_vehicle_ids: set[str] = set()

    @property
    def source_type(self) -> str:
        """Always returns 'sumo_simulation'."""
        return SUMO_SOURCE_TYPE

    @property
    def is_live(self) -> bool:
        """Always False for virtual SUMO simulations."""
        return False

    @property
    def is_simulated(self) -> bool:
        """Always True for SUMO simulations."""
        return True

    @property
    def is_opened(self) -> bool:
        """Return True while connected to an active SUMO TraCI session."""
        return self._is_opened

    def _get_traci(self) -> Any:
        if self._traci_client is None:
            self._traci_client = _default_traci_client()
        return self._traci_client

    def open(self) -> None:
        """Start SUMO and connect via TraCI."""
        if self._is_opened:
            return
        if not self.sumocfg_path.is_file():
            raise SUMOConnectionError(
                f"SUMO configuration file not found: {self.sumocfg_path}"
            )

        binary_name = "sumo-gui" if self.use_gui else "sumo"
        try:
            binary_path = self._binary_resolver(binary_name)
        except Exception as exc:
            raise SUMOConnectionError(
                f"Could not locate Eclipse SUMO binary {binary_name!r}: {exc}"
            ) from exc

        sumo_cmd = [
            binary_path,
            "-c",
            str(self.sumocfg_path),
            "--step-length",
            str(self.step_length_sec),
            "--no-step-log",
            "true",
        ]
        if self.seed is not None:
            sumo_cmd.extend(["--seed", str(self.seed)])
        traci = self._get_traci()
        try:
            traci.start(sumo_cmd)
        except Exception as exc:
            raise SUMOConnectionError(
                f"Failed to start SUMO via TraCI for {self.sumocfg_path}: {exc}"
            ) from exc

        self._is_opened = True
        self._seen_vehicle_ids.clear()

    def step(self) -> SUMOStepSnapshot | None:
        """Advance simulation by one step and collect active vehicle metrics."""
        if not self._is_opened:
            raise SimulationError("SUMOTrafficSource must be opened before stepping.")

        traci = self._get_traci()
        if int(traci.simulation.getMinExpectedNumber()) <= 0:
            return None

        traci.simulationStep()
        sim_time_sec = float(traci.simulation.getTime())

        if self.monitored_edges is not None:
            seen_order: dict[str, None] = {}
            halting_total = 0
            for edge_id in self.monitored_edges:
                for vid in traci.edge.getLastStepVehicleIDs(edge_id):
                    seen_order[str(vid)] = None
                halting_total += int(traci.edge.getLastStepHaltingNumber(edge_id))
            vehicle_ids = list(seen_order.keys())
        else:
            vehicle_ids = [str(vid) for vid in traci.vehicle.getIDList()]
            halting_total = None

        vehicle_classes: dict[str, str] = {}
        speeds: list[float] = []
        computed_halting = 0

        for vid in vehicle_ids:
            raw_type = str(traci.vehicle.getTypeID(vid))
            mapped_cls = map_sumo_vehicle_type(raw_type, self.vehicle_type_map)
            vehicle_classes[vid] = mapped_cls
            speed = max(0.0, float(traci.vehicle.getSpeed(vid)))
            speeds.append(speed)
            if speed < 0.1:
                computed_halting += 1

        mean_speed = sum(speeds) / len(speeds) if speeds else 0.0
        halting_count = halting_total if halting_total is not None else computed_halting

        return SUMOStepSnapshot(
            sim_time_sec=round(sim_time_sec, 6),
            vehicle_classes=vehicle_classes,
            mean_speed_mps=round(mean_speed, 4),
            halting_vehicles=halting_count,
        )

    def iter_windows(
        self,
        max_sim_time_sec: float | None = None,
        stop_event: threading.Event | None = None,
        on_step: Callable[[float], None] | None = None,
    ) -> Iterator[SimulationWindowMetrics]:
        """Run simulation steps and yield aggregated metrics every window_duration_sec.

        Checks ``stop_event`` on every SUMO simulation step when provided so
        background runs can be cancelled promptly without blocking a full window.
        """
        if max_sim_time_sec is not None and max_sim_time_sec <= 0.0:
            raise ValueError("max_sim_time_sec must be > 0 when provided.")

        if not self._is_opened:
            self.open()

        aggregator = SUMOWindowAggregator(
            scenario_name=self.scenario_name,
            step_length_sec=self.step_length_sec,
            window_duration_sec=self.window_duration_sec,
            monitored_edges=self.monitored_edges,
            monitored_region_norm_area=self.monitored_region_norm_area,
            pcu_weights=self.pcu_weights,
            congestion_thresholds=self.congestion_thresholds,
        )

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                snapshot = self.step()
                if snapshot is None:
                    break
                if on_step is not None:
                    on_step(snapshot.sim_time_sec)
                if max_sim_time_sec is not None and snapshot.sim_time_sec > max_sim_time_sec:
                    break

                completed = aggregator.record_step(snapshot)
                if completed is not None:
                    yield completed
                if stop_event is not None and stop_event.is_set():
                    break

            final_metrics = aggregator.flush()
            if final_metrics is not None:
                yield final_metrics
        finally:
            self._seen_vehicle_ids = set(aggregator._seen_vehicle_ids)
            self.close()

    def close(self) -> None:
        """Close the TraCI connection safely."""
        if not self._is_opened:
            return
        try:
            traci = self._get_traci()
            traci.close()
        finally:
            self._is_opened = False

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
