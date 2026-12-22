"""Unit, API, isolation, and CPU smoke tests for HYDRA Stage 1F recorded-video integration."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import config
from src.analytics import RoadROI, TrafficWindowAggregator
from src.api import ApiPathsConfig, HeavyJobCoordinator, create_app
from src.api.simulation_manager import SimulationExecutionManager
from src.api.video_manager import (
    InvalidVideoFilenameError,
    VideoDbIsolationError,
    VideoProcessingManager,
    resolve_raw_video_path,
)
from src.detection import (
    Detection,
    IoUVehicleTracker,
    TrafficProcessingPipeline,
    YOLOVehicleDetector,
)
from src.ingestion import SOURCE_TYPE_RECORDED_DATASET, DatasetVideoSource
from src.simulation import SUMOTrafficSource
from src.storage import TrafficRepository


def _create_synthetic_mp4(
    target_path: Path,
    *,
    num_frames: int = 20,
    fps: float = 10.0,
    width: int = 320,
    height: int = 180,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened(), "OpenCV mp4v VideoWriter must open for synthetic MP4 fixtures."
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            x0 = 20 + (idx * 6) % (width - 80)
            cv2.rectangle(frame, (x0, 50), (x0 + 60, 110), (0, 220, 255), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path


def _make_test_paths(tmp_path: Path) -> ApiPathsConfig:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return ApiPathsConfig(
        simulation_db_path=tmp_path / "hydra_simulation.db",
        real_db_path=tmp_path / "hydra_traffic.db",
        window_exp_db_path=tmp_path / "hydra_sim_window_exp.db",
        dual_timescale_db_path=tmp_path / "hydra_dual_timescale.db",
        model_artifact_path=tmp_path / "hydra_predictor.joblib",
        model_metadata_path=tmp_path / "predictor_metadata.json",
        raw_data_dir=raw_dir,
        yolo_weights_path=config.YOLO_WEIGHTS_PATH,
    )


def _mock_detector_factory(
    *,
    detect_gate: threading.Event | None = None,
    first_frame_reached: threading.Event | None = None,
):
    call_counter = {"n": 0}

    def _factory(_weights: Path, _conf: float) -> YOLOVehicleDetector:
        detector = YOLOVehicleDetector(model_loader=lambda _p: Mock())

        def _detect(_frame: np.ndarray) -> list[Detection]:
            idx = call_counter["n"]
            call_counter["n"] += 1
            if first_frame_reached is not None:
                first_frame_reached.set()
            if detect_gate is not None and idx >= 1:
                detect_gate.wait(timeout=10.0)
            x_shift = (idx * 5) % 80
            return [
                Detection((40 + x_shift, 60, 120 + x_shift, 140), 2, "car", 0.91),
                Detection((200 + x_shift, 70, 240 + x_shift, 120), 3, "motorcycle", 0.86),
            ]

        detector.detect = _detect  # type: ignore[method-assign]
        return detector

    return _factory


def _poll_video_until_inactive(
    client: TestClient,
    timeout_sec: float = 10.0,
    poll_interval: float = 0.05,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    last_body: dict[str, object] | None = None
    while time.monotonic() < deadline:
        res = client.get("/api/videos/status")
        assert res.status_code == 200
        body = res.json()
        last_body = body
        if not body["active"]:
            return body
        time.sleep(poll_interval)
    raise AssertionError(
        f"Video processing worker did not finish before timeout. Last status: {last_body}"
    )


def _mock_traci_paused(
    pause_gate: threading.Event,
    paused_reached: threading.Event,
) -> Mock:
    state = {"idx": -1}

    def sim_step() -> None:
        nxt = state["idx"] + 1
        if nxt >= 1:
            paused_reached.set()
            pause_gate.wait(timeout=10.0)
        state["idx"] = nxt

    traci = Mock()
    traci.simulation = SimpleNamespace(
        getTime=lambda: float(state["idx"] + 1),
        getMinExpectedNumber=lambda: 1 if state["idx"] + 1 < 40 else 0,
    )
    traci.simulationStep = Mock(side_effect=sim_step)
    traci.vehicle = SimpleNamespace(
        getIDList=lambda: ["car_0"],
        getTypeID=lambda _v: "car",
        getSpeed=lambda _v: 6.0,
    )
    traci.edge = SimpleNamespace(
        getLastStepVehicleIDs=lambda _e: ["car_0"],
        getLastStepHaltingNumber=lambda _e: 0,
    )
    return traci


def test_list_raw_videos_handles_empty_and_corrupt_files_safely(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    (paths.raw_data_dir / ".gitkeep").write_text("", encoding="utf-8")

    manager = VideoProcessingManager(paths=paths)
    empty_res = manager.list_raw_videos()
    assert empty_res.total_files == 0
    assert empty_res.files == []

    _create_synthetic_mp4(paths.raw_data_dir / "valid_junction.mp4", num_frames=12, fps=10.0)
    (paths.raw_data_dir / "corrupt_clip.mp4").write_bytes(b"not-a-valid-mp4-stream")
    (paths.raw_data_dir / "ignored_notes.txt").write_text("ignore", encoding="utf-8")

    res = manager.list_raw_videos()
    assert res.total_files == 2
    by_name = {item.filename: item for item in res.files}
    assert by_name["valid_junction.mp4"].readable is True
    assert by_name["valid_junction.mp4"].already_processed is False
    assert by_name["valid_junction.mp4"].frame_count == 12
    assert by_name["corrupt_clip.mp4"].readable is False
    assert by_name["corrupt_clip.mp4"].status_note is not None


def test_resolve_raw_video_path_blocks_traversal_and_bad_extensions(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    _create_synthetic_mp4(paths.raw_data_dir / "valid.mp4", num_frames=6)

    for bad_name in ("", "../secret.mp4", "..\\secret.mp4", "sub/valid.mp4", "C:valid.mp4", "clip.avi", "a\x00b.mp4"):
        with pytest.raises(InvalidVideoFilenameError):
            resolve_raw_video_path(paths.raw_data_dir, bad_name)

    resolved = resolve_raw_video_path(paths.raw_data_dir, "valid.mp4")
    assert resolved == (paths.raw_data_dir / "valid.mp4").resolve()


def test_pipeline_supports_stop_event_and_releases_resources(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(tmp_path / "cancel_clip.mp4", num_frames=20, fps=10.0)
    repo = TrafficRepository(db_path=tmp_path / "hydra_traffic.db")

    detector = YOLOVehicleDetector(model_loader=lambda _p: Mock())
    detector.detect = Mock(return_value=[Detection((20, 20, 80, 80), 2, "car", 0.9)])  # type: ignore[method-assign]

    stop_event = threading.Event()
    progress_calls: list[int] = []

    def _on_progress(prog) -> None:
        progress_calls.append(prog.frames_sampled)
        if prog.frames_sampled >= 2:
            stop_event.set()

    road_roi = RoadROI.from_box("road", 0.0, 0.0, 1.0, 1.0)
    pipeline = TrafficProcessingPipeline(
        detector=detector,
        tracker=IoUVehicleTracker(min_hits=1, road_roi=road_roi),
        aggregator=TrafficWindowAggregator(window_duration_sec=10.0, road_roi=road_roi),
        repository=repo,
        frame_stride=2,
    )
    source = DatasetVideoSource(video_path=video_path, target_size=(320, 180))
    result = pipeline.process_source(source, stop_event=stop_event, on_progress=_on_progress)

    assert result.was_stopped is True
    assert result.benchmark.frames_sampled == 2
    assert progress_calls == [1, 2]
    assert source.is_opened is False

    sessions = repo.get_sessions()
    assert len(sessions) == 1
    assert sessions[0].status == "failed"
    assert "stopped by user" in (sessions[0].notes or "").lower()


def test_api_video_endpoints_end_to_end_and_duplicate_protection(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    _create_synthetic_mp4(paths.raw_data_dir / "hyderabad_demo.mp4", num_frames=20, fps=10.0)
    # Create an isolated simulation DB file that must remain untouched.
    sim_conn = paths.simulation_db_path
    assert not sim_conn.exists()

    app = create_app(
        paths=paths,
        video_detector_factory=_mock_detector_factory(),
    )
    with TestClient(app) as client:
        files_res = client.get("/api/videos/files")
        assert files_res.status_code == 200
        assert files_res.json()["total_files"] == 1
        assert files_res.json()["files"][0]["filename"] == "hyderabad_demo.mp4"

        start_res = client.post(
            "/api/videos/process",
            json={
                "filename": "hyderabad_demo.mp4",
                "frame_stride": 2,
                "window_duration_sec": 5.0,
                "confidence_threshold": 0.4,
                "replace_existing": False,
            },
        )
        assert start_res.status_code == 202
        final_status = _poll_video_until_inactive(client)
        assert final_status["state"] == "completed"
        assert final_status["frames_sampled"] == 10
        assert final_status["windows_written"] == 1
        assert final_status["source_type"] == SOURCE_TYPE_RECORDED_DATASET
        assert final_status["is_simulated"] is False
        assert final_status["is_live"] is False
        assert final_status["speed_available"] is False
        assert final_status["auto_rickshaw_supported"] is False
        session_id = str(final_status["session_id"])

        # Duplicate processing blocked without replace_existing=True
        dup_res = client.post(
            "/api/videos/process",
            json={
                "filename": "hyderabad_demo.mp4",
                "frame_stride": 2,
                "window_duration_sec": 5.0,
                "replace_existing": False,
            },
        )
        assert dup_res.status_code == 409

        # Explicit replace_existing=True succeeds and supersedes old session
        replace_res = client.post(
            "/api/videos/process",
            json={
                "filename": "hyderabad_demo.mp4",
                "frame_stride": 2,
                "window_duration_sec": 5.0,
                "replace_existing": True,
            },
        )
        assert replace_res.status_code == 202
        replaced_status = _poll_video_until_inactive(client)
        assert replaced_status["state"] == "completed"
        new_session_id = str(replaced_status["session_id"])
        assert new_session_id != session_id

        sessions_res = client.get("/api/videos/sessions")
        assert sessions_res.status_code == 200
        sess_body = sessions_res.json()
        assert sess_body["total_sessions"] == 2
        statuses = {s["session_id"]: s["status"] for s in sess_body["sessions"]}
        assert statuses[new_session_id] == "completed"
        assert statuses[session_id] == "superseded"

        obs_res = client.get(f"/api/videos/sessions/{new_session_id}/observations")
        assert obs_res.status_code == 200
        obs_body = obs_res.json()
        assert obs_body["speed_available"] is False
        assert obs_body["auto_rickshaw_supported"] is False
        assert obs_body["returned_count"] == 1
        assert obs_body["observations"][0]["auto_rickshaw_count"] is None
        assert obs_body["observations"][0]["is_simulated"] is False
        assert obs_body["observations"][0]["is_live"] is False

        summary_res = client.get("/api/videos/summary")
        assert summary_res.status_code == 200
        sum_body = summary_res.json()
        assert sum_body["has_data"] is True
        assert sum_body["is_simulated"] is False
        assert sum_body["is_live"] is False
        assert sum_body["speed_available"] is False
        assert sum_body["auto_rickshaw_supported"] is False
        assert sum_body["summary"]["vehicle_type_totals"]["auto_rickshaw"] is None
        assert sum_body["summary"]["total_counted_vehicles"] >= 1

        overview_res = client.get("/api/overview")
        assert overview_res.status_code == 200
        ov = overview_res.json()
        assert ov["total_recorded_observations"] == 1
        assert ov["total_simulation_observations"] == 0
        assert not paths.simulation_db_path.exists()

        unknown_obs = client.get("/api/videos/sessions/missing_sess/observations")
        assert unknown_obs.status_code == 404


def test_api_video_path_traversal_and_corrupt_video_rejection(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    (paths.raw_data_dir / "corrupt.mp4").write_bytes(b"corrupted-header")
    app = create_app(paths=paths, video_detector_factory=_mock_detector_factory())

    with TestClient(app) as client:
        for bad_name in ("../escape.mp4", "nested/file.mp4", "not_mp4.avi"):
            r = client.post("/api/videos/process", json={"filename": bad_name})
            assert r.status_code == 400
            assert str(tmp_path) not in r.text

        missing = client.post("/api/videos/process", json={"filename": "absent.mp4"})
        assert missing.status_code == 404

        corrupt = client.post("/api/videos/process", json={"filename": "corrupt.mp4"})
        assert corrupt.status_code == 422
        assert str(tmp_path) not in corrupt.text


def test_api_video_cancellation_and_cross_job_coordination(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    _create_synthetic_mp4(paths.raw_data_dir / "long_clip.mp4", num_frames=16, fps=10.0)

    detect_gate = threading.Event()
    first_frame = threading.Event()
    sim_gate = threading.Event()
    sim_paused = threading.Event()
    sim_cfg = tmp_path / "normal_hour.sumocfg"
    sim_cfg.write_text("<configuration/>", encoding="utf-8")

    def _sim_factory(scenario_name: str, seed: int | None) -> SUMOTrafficSource:
        return SUMOTrafficSource(
            sumocfg_path=sim_cfg,
            source_id=f"sumo:{scenario_name}",
            scenario_name=scenario_name,
            traci_client=_mock_traci_paused(sim_gate, sim_paused),
            binary_resolver=lambda _n: "sumo",
            seed=seed,
        )

    app = create_app(
        paths=paths,
        sim_source_factory=_sim_factory,
        video_detector_factory=_mock_detector_factory(
            detect_gate=detect_gate,
            first_frame_reached=first_frame,
        ),
    )

    with TestClient(app) as client:
        # 1. Start recorded video job and pause inside detection
        res = client.post(
            "/api/videos/process",
            json={"filename": "long_clip.mp4", "frame_stride": 2},
        )
        assert res.status_code == 202
        assert first_frame.wait(timeout=5.0)

        # Concurrent video start AND concurrent SUMO start must both return 409
        dup_video = client.post(
            "/api/videos/process",
            json={"filename": "long_clip.mp4", "frame_stride": 2},
        )
        assert dup_video.status_code == 409

        blocked_sim = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 30},
        )
        assert blocked_sim.status_code == 409

        # Request stop & release gate -> job stops cleanly and releases coordinator
        stop_res = client.post("/api/videos/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["state"] in {"stopping", "stopped"}
        detect_gate.set()

        stopped_status = _poll_video_until_inactive(client)
        assert stopped_status["state"] == "stopped"

        # 2. Now start a SUMO simulation and verify video processing returns 409 while SUMO runs
        sim_start = client.post(
            "/api/simulations/start",
            json={"scenario_name": "normal_hour", "duration_sec": 30},
        )
        assert sim_start.status_code == 202
        assert sim_paused.wait(timeout=5.0)

        blocked_video = client.post(
            "/api/videos/process",
            json={"filename": "long_clip.mp4", "frame_stride": 2, "replace_existing": True},
        )
        assert blocked_video.status_code == 409

        client.post("/api/simulations/stop")
        sim_gate.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not client.get("/api/simulations/status").json()["active"]:
                break
            time.sleep(0.05)


def test_video_manager_refuses_writing_to_protected_databases(tmp_path: Path) -> None:
    paths = _make_test_paths(tmp_path)
    _create_synthetic_mp4(paths.raw_data_dir / "iso.mp4", num_frames=6)

    for protected in (
        paths.simulation_db_path,
        paths.window_exp_db_path,
        paths.dual_timescale_db_path,
    ):
        bad_paths = ApiPathsConfig(
            simulation_db_path=paths.simulation_db_path,
            real_db_path=protected,
            window_exp_db_path=paths.window_exp_db_path,
            dual_timescale_db_path=paths.dual_timescale_db_path,
            raw_data_dir=paths.raw_data_dir,
        )
        coordinator = HeavyJobCoordinator()
        # Keep SimulationExecutionManager reference explicit too
        _ = SimulationExecutionManager(paths=paths, coordinator=coordinator)
        app = create_app(paths=bad_paths, video_detector_factory=_mock_detector_factory())
        with TestClient(app) as client:
            res = client.post("/api/videos/process", json={"filename": "iso.mp4"})
            assert res.status_code == 400
            assert not protected.exists()

    # Direct manager call also enforces VideoDbIsolationError
    direct_bad = ApiPathsConfig(
        simulation_db_path=paths.simulation_db_path,
        real_db_path=paths.simulation_db_path,
        raw_data_dir=paths.raw_data_dir,
    )
    mgr = VideoProcessingManager(paths=direct_bad, detector_factory=_mock_detector_factory())
    from src.api.schemas import VideoProcessStartRequest

    with pytest.raises(VideoDbIsolationError):
        mgr.start(VideoProcessStartRequest(filename="iso.mp4"))


@pytest.mark.skipif(
    not config.YOLO_WEIGHTS_PATH.is_file(),
    reason="Local yolo11n.pt weights not available for CPU YOLO smoke test.",
)
def test_real_yolo_cpu_smoke_on_synthetic_mp4(tmp_path: Path) -> None:
    """Execute genuine YOLOVehicleDetector CPU inference end-to-end on a synthetic MP4."""
    paths = _make_test_paths(tmp_path)
    _create_synthetic_mp4(
        paths.raw_data_dir / "yolo_smoke.mp4",
        num_frames=4,
        fps=10.0,
        width=640,
        height=360,
    )

    # Do NOT pass a mocked video_detector_factory so real YOLO11n CPU weights are loaded.
    app = create_app(paths=paths)
    with TestClient(app) as client:
        res = client.post(
            "/api/videos/process",
            json={
                "filename": "yolo_smoke.mp4",
                "frame_stride": 2,
                "window_duration_sec": 5.0,
                "max_frames": 2,
            },
        )
        assert res.status_code == 202
        final = _poll_video_until_inactive(client, timeout_sec=300.0, poll_interval=0.25)
        assert final["state"] == "completed"
        assert final["frames_sampled"] == 2
        assert final["windows_written"] == 1
        assert final["peak_rss_mb"] > 0.0
        assert final["speed_available"] is False
        assert final["auto_rickshaw_supported"] is False

        summary = client.get("/api/videos/summary").json()
        assert summary["has_data"] is True
        assert summary["summary"]["observation_count"] == 1
        assert summary["summary"]["vehicle_type_totals"]["auto_rickshaw"] is None
        assert not paths.simulation_db_path.exists()
