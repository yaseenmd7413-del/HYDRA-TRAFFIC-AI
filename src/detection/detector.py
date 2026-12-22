"""CPU-friendly vehicle detection using Ultralytics YOLO11 Nano."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import config


@dataclass(frozen=True, slots=True)
class Detection:
    """Single detected vehicle bounding box in pixel coordinates."""

    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        """Bounding-box center (cx, cy) in pixels."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        """Bounding-box area in square pixels."""
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True, slots=True)
class DetectorCapabilities:
    """Explicit report of supported classes and known Indian-traffic limitations."""

    model_name: str
    device: str
    img_size: int
    confidence_threshold: float
    supported_classes: tuple[str, ...]
    unsupported_classes: tuple[str, ...]
    limitations: str


ModelLoader = Callable[[str], Any]


def _default_yolo_loader(weights_source: str) -> Any:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config.MODELS_DIR / ".ultralytics"))
    from ultralytics import YOLO

    return YOLO(weights_source)


class YOLOVehicleDetector:
    """
    Lightweight CPU vehicle detector built around Ultralytics YOLO11 Nano.

    Honest limitations:
    - Uses standard COCO pretrained weights by default, which detect `car`,
      `motorcycle`, `bus`, and `truck`.
    - Does NOT include an `auto_rickshaw` class; auto-rickshaws on Indian roads
      may be misclassified or missed until custom fine-tuned weights are used.
    """

    def __init__(
        self,
        weights_path: str | Path = config.YOLO_WEIGHTS_PATH,
        img_size: int = config.DEFAULT_YOLO_IMG_SIZE,
        confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
        class_map: dict[int, str] | None = None,
        unsupported_classes: tuple[str, ...] = config.UNSUPPORTED_INDIAN_CLASSES,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if img_size < 128:
            raise ValueError("img_size must be >= 128 pixels.")
        if not (0.0 < confidence_threshold < 1.0):
            raise ValueError("confidence_threshold must be in (0.0, 1.0).")

        self.weights_path = Path(weights_path)
        self.device = "cpu"
        self.img_size = int(img_size)
        self.confidence_threshold = float(confidence_threshold)
        self.class_map = dict(class_map or config.COCO_VEHICLE_CLASSES)
        self.unsupported_classes = tuple(unsupported_classes)
        self._model_loader: ModelLoader = model_loader or _default_yolo_loader
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying YOLO model has been loaded."""
        return self._model is not None

    def capabilities(self) -> DetectorCapabilities:
        """Return supported/unsupported classes and known model limitations."""
        return DetectorCapabilities(
            model_name=self.weights_path.name,
            device=self.device,
            img_size=self.img_size,
            confidence_threshold=self.confidence_threshold,
            supported_classes=tuple(self.class_map.values()),
            unsupported_classes=self.unsupported_classes,
            limitations=(
                "Pretrained COCO YOLO weights do not contain a separate auto-rickshaw "
                "class. auto_rickshaw_count is reported as None until custom Indian "
                "traffic weights are trained or configured."
            ),
        )

    def load(self) -> None:
        """Load YOLO weights into CPU memory (downloading if weights_path is missing)."""
        if self._model is not None:
            return
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        # Passing the target path under models/ instructs Ultralytics to save there.
        self._model = self._model_loader(str(self.weights_path))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run CPU vehicle inference on one BGR frame and return filtered Detections."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy array.")
        if self._model is None:
            self.load()

        results = self._model.predict(
            source=frame,
            imgsz=self.img_size,
            conf=self.confidence_threshold,
            classes=sorted(self.class_map.keys()),
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = np.asarray(boxes.xyxy.cpu().numpy(), dtype=np.float32)
        cls_arr = np.asarray(boxes.cls.cpu().numpy(), dtype=np.int32)
        conf_arr = np.asarray(boxes.conf.cpu().numpy(), dtype=np.float32)

        detections: list[Detection] = []
        for bbox_vals, cls_id_raw, conf_val in zip(xyxy_arr, cls_arr, conf_arr, strict=True):
            cls_id = int(cls_id_raw)
            class_name = self.class_map.get(cls_id)
            if class_name is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox_vals)
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=float(conf_val),
                )
            )
        return detections
