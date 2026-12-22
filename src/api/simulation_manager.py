"""Background single-run SUMO simulation manager for HYDRA Stage 1E.2."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from src.api.coordination import HeavyJobCoordinator
from src.api.schemas import SimulationJobStatusResponse, SimulationStartRequest
from src.api.service import ApiPathsConfig
from src.simulation.models import (
    SimulationError,
    SimulationProvenanceError,
    utc_now_iso,
)
from src.simulation.runner import window_to_simulated_observation
from src.simulation.scenarios import SCENARIO_REGISTRY, get_scenario_config
from src.simulation.storage import SimulationRepository
from src.simulation.sumo_source import SUMOConnectionError, SUMOTrafficSource

logger = logging.getLogger("hydra.api.simulation")

SimulationJobState = Literal[
    "idle",
    "starting",
    "running",
    "stopping",
    "completed",
    "stopped",
    "failed",
]

_ACTIVE_STATES = frozenset({"starting", "running", "stopping"})


class SimulationConflictError(RuntimeError):
    """Raised when an operation conflicts with the current simulation worker state."""


def _sanitize_error_message(exc: BaseException) -> str:
    """Map exceptions to safe messages without leaking host paths or secrets."""
    if isinstance(exc, SimulationProvenanceError):
        return "Simulation database isolation or provenance validation failed."
    if isinstance(exc, SUMOConnectionError):
        return "Unable to start or maintain the Eclipse SUMO simulation session."
    if isinstance(exc, ValueError):
        return "Invalid simulation configuration parameter."
    return f"Simulation execution failed ({type(exc).__name__})."


def _assert_safe_simulation_db(paths: ApiPathsConfig) -> None:
    """Refuse to write simulation data into real or experiment databases."""
    target = Path(paths.simulation_db_path).resolve()
    protected = (
        ("real_traffic_db", paths.real_db_path),
        ("window_experiment_db", paths.window_exp_db_path),
        ("dual_timescale_db", paths.dual_timescale_db_path),
    )
    for label, blocked_path in protected:
        if target == Path(blocked_path).resolve():
            raise SimulationProvenanceError(
                f"Simulation manager cannot write to protected database ({label})."
            )


def _default_source_factory(
    scenario_name: str,
    seed: int | None,
) -> SUMOTrafficSource:
    cfg = get_scenario_config(scenario_name)
    return SUMOTrafficSource(
        sumocfg_path=cfg.sumocfg_path,
        source_id=cfg.source_id,
        scenario_name=cfg.name,
        use_gui=False,
        monitored_edges=cfg.monitored_edges,
        seed=seed,
    )


class SimulationExecutionManager:
    """Coordinates at most one non-blocking background SUMO simulation worker."""

    def __init__(
        self,
        paths: ApiPathsConfig | None = None,
        source_factory: Callable[..., SUMOTrafficSource] | None = None,
        coordinator: HeavyJobCoordinator | None = None,
    ) -> None:
        self._paths = paths or ApiPathsConfig()
        self._source_factory = source_factory or _default_source_factory
        self._coordinator = coordinator or HeavyJobCoordinator()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

        self._state: SimulationJobState = "idle"
        self._session_id: str | None = None
        self._scenario_name: str | None = None
        self._duration_sec: float | None = None
        self._seed: int | None = None
        self._elapsed_sim_sec: float = 0.0
        self._windows_written: int = 0
        self._started_at: str | None = None
        self._ended_at: str | None = None
        self._error_message: str | None = None

    def get_status(self) -> SimulationJobStatusResponse:
        """Return a thread-safe snapshot of the current or most recent run."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> SimulationJobStatusResponse:
        duration = self._duration_sec or 0.0
        pct = 0.0
        if duration > 0.0:
            pct = round(min(100.0, max(0.0, (self._elapsed_sim_sec / duration) * 100.0)), 1)
        if self._state == "completed":
            pct = 100.0
        return SimulationJobStatusResponse(
            state=self._state,
            active=self._state in _ACTIVE_STATES,
            session_id=self._session_id,
            scenario_name=self._scenario_name,
            duration_sec=self._duration_sec,
            seed=self._seed,
            elapsed_sim_sec=round(self._elapsed_sim_sec, 2),
            windows_written=self._windows_written,
            progress_pct=pct,
            started_at=self._started_at,
            ended_at=self._ended_at,
            error_message=self._error_message,
        )

    def start(self, request: SimulationStartRequest) -> SimulationJobStatusResponse:
        """Validate and launch a background SUMO run; raise 409 conflict if already active."""
        if request.scenario_name not in SCENARIO_REGISTRY:
            raise ValueError(f"Unsupported simulation scenario: {request.scenario_name!r}")

        _assert_safe_simulation_db(self._paths)

        stop_event = threading.Event()
        session_ready = threading.Event()

        with self._lock:
            if self._state in _ACTIVE_STATES:
                raise SimulationConflictError(
                    "A SUMO simulation is already active; stop or wait for it before starting another."
                )
            conflict_owner = self._coordinator.try_acquire("sumo_simulation")
            if conflict_owner is not None:
                raise SimulationConflictError(
                    f"Another resource-intensive HYDRA job ({conflict_owner}) is currently active; "
                    "stop or wait for it before starting a SUMO simulation."
                )
            self._stop_event = stop_event
            self._state = "starting"
            self._session_id = None
            self._scenario_name = request.scenario_name
            self._duration_sec = float(request.duration_sec)
            self._seed = request.seed
            self._elapsed_sim_sec = 0.0
            self._windows_written = 0
            self._started_at = utc_now_iso()
            self._ended_at = None
            self._error_message = None

            worker = threading.Thread(
                target=self._run_worker,
                args=(request, stop_event, session_ready),
                name=f"hydra-sumo-{request.scenario_name}",
                daemon=True,
            )
            self._thread = worker
            try:
                worker.start()
            except Exception:
                self._state = "idle"
                self._stop_event = None
                self._thread = None
                self._coordinator.release("sumo_simulation")
                raise

        # Wait briefly outside lock so session_id or immediate startup failure is visible
        session_ready.wait(timeout=3.0)
        return self.get_status()

    def stop(self) -> SimulationJobStatusResponse:
        """Signal the active SUMO worker to stop on the next simulation step."""
        with self._lock:
            if self._state not in _ACTIVE_STATES or self._stop_event is None:
                raise SimulationConflictError("No active SUMO simulation is currently running.")
            self._stop_event.set()
            self._state = "stopping"
            return self._snapshot_locked()

    def shutdown(self, timeout_sec: float = 5.0) -> None:
        """Stop any running simulation cleanly on application shutdown."""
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
        request: SimulationStartRequest,
        stop_event: threading.Event,
        session_ready: threading.Event,
    ) -> None:
        source: SUMOTrafficSource | None = None
        sim_repo: SimulationRepository | None = None
        session_id: str | None = None

        try:
            _assert_safe_simulation_db(self._paths)
            sim_repo = SimulationRepository(
                db_path=self._paths.simulation_db_path,
                real_db_path=self._paths.real_db_path,
            )
            source = self._source_factory(
                scenario_name=request.scenario_name,
                seed=request.seed,
            )
            session = sim_repo.start_session(
                source_id=source.source_id,
                scenario_name=source.scenario_name,
                config_path=str(source.sumocfg_path),
                step_length_sec=source.step_length_sec,
                window_duration_sec=source.window_duration_sec,
                notes="Started via Interactive Simulation Center.",
            )
            session_id = session.session_id

            with self._lock:
                self._session_id = session_id
                if not stop_event.is_set():
                    self._state = "running"
            session_ready.set()

            def _on_step(sim_time_sec: float) -> None:
                with self._lock:
                    self._elapsed_sim_sec = min(float(sim_time_sec), float(request.duration_sec))

            for metrics in source.iter_windows(
                max_sim_time_sec=float(request.duration_sec),
                stop_event=stop_event,
                on_step=_on_step,
            ):
                obs = window_to_simulated_observation(
                    metrics=metrics,
                    source=source,
                    session_id=session_id,
                )
                sim_repo.insert_observation(obs)
                with self._lock:
                    self._windows_written += 1

            was_stopped = stop_event.is_set()
            with self._lock:
                windows_done = self._windows_written
                elapsed_done = self._elapsed_sim_sec

            if was_stopped:
                # Preserve existing SQLite CHECK constraint ('active', 'completed', 'failed')
                sim_repo.end_session(
                    session_id,
                    status="failed",
                    notes=(
                        f"Stopped by user via Interactive Simulation Center after "
                        f"{windows_done} window(s) at {elapsed_done:.1f}s."
                    ),
                )
                with self._lock:
                    self._state = "stopped"
                    self._ended_at = utc_now_iso()
            else:
                sim_repo.end_session(
                    session_id,
                    status="completed",
                    notes=(
                        f"Completed via Interactive Simulation Center "
                        f"({windows_done} window(s))."
                    ),
                )
                with self._lock:
                    self._state = "completed"
                    self._elapsed_sim_sec = float(request.duration_sec)
                    self._ended_at = utc_now_iso()

        except Exception as exc:
            logger.exception("Interactive SUMO worker failed (%s)", type(exc).__name__)
            safe_msg = _sanitize_error_message(exc)
            if sim_repo is not None and session_id is not None:
                try:
                    sim_repo.end_session(
                        session_id,
                        status="failed",
                        notes=f"SUMO simulation failed ({type(exc).__name__}).",
                    )
                except (sqlite3.Error, SimulationError, OSError):
                    logger.warning("Failed to finalize aborted simulation session %s", session_id)
            with self._lock:
                self._state = "failed"
                self._ended_at = utc_now_iso()
                self._error_message = safe_msg
            session_ready.set()

        finally:
            if source is not None:
                try:
                    source.close()
                except (SimulationError, OSError):
                    logger.warning("Error closing TraCI connection during cleanup")
            with self._lock:
                self._stop_event = None
                self._thread = None
            self._coordinator.release("sumo_simulation")
            session_ready.set()
