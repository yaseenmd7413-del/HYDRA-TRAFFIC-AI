"""Tests for interchangeable HYDRA VideoSource modules and failure handling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.ingestion import (
    SOURCE_TYPE_RECORDED_DATASET,
    SOURCE_TYPE_RTSP_LIVE,
    SOURCE_TYPE_WEBCAM_LIVE,
    DatasetVideoSource,
    RTSPCameraSource,
    VideoReadError,
    VideoSource,
    VideoSourceConnectionError,
    WebcamSource,
    compute_video_id,
    create_video_source,
    mask_rtsp_credentials,
)


def _make_fake_capture(
    opened: bool = True,
    fps: float = 25.0,
    reads: list[tuple[bool, np.ndarray | None]] | None = None,
) -> Mock:
    cap = Mock()
    cap.isOpened.return_value = opened
    cap.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else 0.0
    if reads is not None:
        cap.read.side_effect = reads
    else:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cap.read.return_value = (True, frame)
    cap.grab.return_value = True
    return cap


def test_dataset_source_emits_provenance_and_resizes_frames(
    sample_video_path: Path,
) -> None:
    expected_video_id = compute_video_id(sample_video_path)
    source = DatasetVideoSource(
        video_path=sample_video_path,
        source_id="cam_test_dataset",
        target_size=(32, 24),
    )

    packets = []
    with source:
        assert source.is_opened is True
        while (packet := source.read_frame()) is not None:
            packets.append(packet)

    assert source.is_opened is False
    assert len(packets) == 6
    assert all(p.source_id == "cam_test_dataset" for p in packets)
    assert all(p.source_type == SOURCE_TYPE_RECORDED_DATASET for p in packets)
    assert all(p.is_live is False for p in packets)
    assert all(p.video_id == expected_video_id for p in packets)
    assert all(p.frame.shape == (24, 32, 3) for p in packets)
    assert packets[0].frame_index == 0
    assert packets[-1].frame_index == 5
    assert packets[1].video_timestamp_sec > packets[0].video_timestamp_sec
    assert all(bool(p.captured_at_utc) for p in packets)


def test_dataset_source_iter_frames_stride_and_releases_resource(
    sample_video_path: Path,
) -> None:
    source = DatasetVideoSource(video_path=sample_video_path, target_size=(32, 24))
    indices = [packet.frame_index for packet in source.iter_frames(frame_stride=2)]

    assert indices == [0, 2, 4]
    assert source.is_opened is False


def test_dataset_source_missing_file_raises_connection_error(tmp_path: Path) -> None:
    source = DatasetVideoSource(video_path=tmp_path / "does_not_exist.mp4")

    with pytest.raises(VideoSourceConnectionError, match="not found"):
        source.open()


def test_dataset_source_unopenable_file_raises_connection_error(
    sample_video_path: Path,
) -> None:
    bad_cap = _make_fake_capture(opened=False)
    source = DatasetVideoSource(
        video_path=sample_video_path,
        capture_factory=lambda _target: bad_cap,
    )

    with pytest.raises(VideoSourceConnectionError, match="Failed to open"):
        source.open()
    bad_cap.release.assert_called_once()


def test_dataset_source_uses_fallback_fps_when_metadata_zero(
    sample_video_path: Path,
) -> None:
    fake_cap = _make_fake_capture(opened=True, fps=0.0)
    source = DatasetVideoSource(
        video_path=sample_video_path,
        fallback_fps=15.0,
        capture_factory=lambda _target: fake_cap,
    )

    with source:
        first = source.read_frame()
        second = source.read_frame()

    assert first is not None and second is not None
    assert source.fps == 15.0
    assert first.video_timestamp_sec == 0.0
    assert second.video_timestamp_sec == pytest.approx(1.0 / 15.0, rel=1e-4)


def test_create_video_source_switches_cleanly_between_types(
    sample_video_path: Path,
) -> None:
    fake_cap = _make_fake_capture(opened=True)

    dataset_src = create_video_source("dataset", video_path=sample_video_path)
    webcam_src = create_video_source(
        "webcam",
        camera_index=0,
        capture_factory=lambda _idx: fake_cap,
    )
    rtsp_src = create_video_source(
        "rtsp",
        rtsp_url="rtsp://192.168.1.50:554/stream1",
        capture_factory=lambda _url: fake_cap,
    )

    assert isinstance(dataset_src, VideoSource)
    assert isinstance(webcam_src, VideoSource)
    assert isinstance(rtsp_src, VideoSource)
    assert dataset_src.is_live is False
    assert dataset_src.source_type == SOURCE_TYPE_RECORDED_DATASET
    assert webcam_src.is_live is True
    assert webcam_src.source_type == SOURCE_TYPE_WEBCAM_LIVE
    assert rtsp_src.is_live is True
    assert rtsp_src.source_type == SOURCE_TYPE_RTSP_LIVE

    with pytest.raises(ValueError, match="Unknown video source_type"):
        create_video_source("satellite_feed")


def test_webcam_source_reconnects_on_transient_read_failure() -> None:
    frame = np.ones((60, 80, 3), dtype=np.uint8)
    first_cap = _make_fake_capture(opened=True, reads=[(False, None)])
    second_cap = _make_fake_capture(opened=True, reads=[(True, frame)])
    factory = Mock(side_effect=[first_cap, second_cap])

    webcam = WebcamSource(
        camera_index=0,
        target_size=(40, 30),
        reconnect_attempts=1,
        reconnect_delay_sec=0.0,
        max_consecutive_failures=3,
        capture_factory=factory,
    )

    with webcam:
        packet = webcam.read_frame()

    assert packet is not None
    assert packet.is_live is True
    assert packet.video_id is None
    assert packet.frame.shape == (30, 40, 3)
    assert webcam.reconnect_count == 1
    first_cap.release.assert_called()
    second_cap.release.assert_called_once()


def test_webcam_source_raises_after_exhausted_read_failures() -> None:
    failing_cap = _make_fake_capture(opened=True, reads=[(False, None), (False, None)])
    webcam = WebcamSource(
        camera_index=1,
        reconnect_attempts=0,
        reconnect_delay_sec=0.0,
        max_consecutive_failures=2,
        capture_factory=lambda _idx: failing_cap,
    )

    with webcam, pytest.raises(VideoReadError, match="Failed to read frame"):
        webcam.read_frame()

    assert webcam.is_opened is False


def test_rtsp_source_validates_url_and_masks_credentials() -> None:
    with pytest.raises(ValueError, match="rtsp://"):
        RTSPCameraSource(rtsp_url="http://example.com/stream")

    assert (
        mask_rtsp_credentials("rtsp://admin:secret123@10.0.0.25:554/live")
        == "rtsp://***:***@10.0.0.25:554/live"
    )
    rtsp = RTSPCameraSource(rtsp_url="rtsp://admin:secret123@10.0.0.25:554/live")
    assert "secret123" not in repr(rtsp)
    assert "admin" not in rtsp.masked_url


def test_rtsp_source_raises_connection_error_when_unreachable() -> None:
    bad_cap = _make_fake_capture(opened=False)
    factory = Mock(return_value=bad_cap)
    rtsp = RTSPCameraSource(
        rtsp_url="rtsp://user:pass@192.168.1.99:554/cam",
        reconnect_attempts=2,
        reconnect_delay_sec=0.0,
        capture_factory=factory,
    )

    with pytest.raises(VideoSourceConnectionError, match="3 attempt"):
        rtsp.open()

    assert "pass" not in str(rtsp.masked_url)
    assert factory.call_count == 3


def test_context_manager_releases_capture_on_exception(
    sample_video_path: Path,
) -> None:
    fake_cap = _make_fake_capture(opened=True)
    source = DatasetVideoSource(
        video_path=sample_video_path,
        capture_factory=lambda _p: fake_cap,
    )

    with pytest.raises(RuntimeError, match="boom"), source:
        assert source.is_opened is True
        raise RuntimeError("boom")

    assert source.is_opened is False
    fake_cap.release.assert_called_once()
