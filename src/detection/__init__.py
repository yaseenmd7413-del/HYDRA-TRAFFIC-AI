"""CPU vehicle detection, tracking, and processing pipeline for HYDRA."""

from src.detection.detector import (
    Detection,
    DetectorCapabilities,
    YOLOVehicleDetector,
)
from src.detection.pipeline import (
    PipelineBenchmark,
    PipelineProgress,
    PipelineRunResult,
    TrafficProcessingPipeline,
)
from src.detection.tracker import (
    IoUVehicleTracker,
    TrackingStepResult,
    TrackState,
    compute_iou,
)

__all__ = [
    "Detection",
    "DetectorCapabilities",
    "IoUVehicleTracker",
    "PipelineBenchmark",
    "PipelineProgress",
    "PipelineRunResult",
    "TrackState",
    "TrackingStepResult",
    "TrafficProcessingPipeline",
    "YOLOVehicleDetector",
    "compute_iou",
]
