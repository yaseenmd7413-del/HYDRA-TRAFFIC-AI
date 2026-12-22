"""
Central configuration file for HYDRA TRAFFIC AI.

Stores project folder paths, CPU execution settings, and basic application
defaults so every module reads from one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directory Paths
# ---------------------------------------------------------------------------
# Path to the root project folder (the folder containing this config.py)
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
SRC_DIR = BASE_DIR / "src"

# ---------------------------------------------------------------------------
# Hardware & Execution Settings (CPU-only setup for Windows 11 / Iris Xe)
# ---------------------------------------------------------------------------
DEVICE = "cpu"
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Basic Traffic Monitoring & API Defaults
# ---------------------------------------------------------------------------
PROJECT_NAME = "HYDRA TRAFFIC AI"
APP_VERSION = "0.1.0-stage1f"
DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 360
DEFAULT_CONFIDENCE_THRESHOLD = 0.4

API_HOST = "127.0.0.1"
API_PORT = 8000
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)

# ---------------------------------------------------------------------------
# Stage 1A: Video Ingestion & Local SQLite Storage Settings
# ---------------------------------------------------------------------------
DB_PATH = PROCESSED_DATA_DIR / "hydra_traffic.db"

DEFAULT_SOURCE_TYPE = "dataset"
DEFAULT_FRAME_STRIDE = 1
DEFAULT_FALLBACK_FPS = 30.0
DEFAULT_RECONNECT_ATTEMPTS = 3
DEFAULT_RECONNECT_DELAY_SEC = 1.0
DEFAULT_MAX_CONSECUTIVE_READ_FAILURES = 5

# ---------------------------------------------------------------------------
# Stage 1F: Recorded Traffic Video Integration Settings
# ---------------------------------------------------------------------------
ALLOWED_RECORDED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4",)
DEFAULT_VIDEO_FRAME_STRIDE = 2
MIN_VIDEO_FRAME_STRIDE = 1
MAX_VIDEO_FRAME_STRIDE = 10
MIN_VIDEO_WINDOW_SECONDS = 5.0
MAX_VIDEO_WINDOW_SECONDS = 60.0
MIN_VIDEO_CONFIDENCE_THRESHOLD = 0.1
MAX_VIDEO_CONFIDENCE_THRESHOLD = 0.9
DEFAULT_MAX_VIDEO_FRAMES: int | None = None
MAX_CONFIGURABLE_VIDEO_FRAMES = 100_000

# ---------------------------------------------------------------------------
# Stage 1B: CPU Vehicle Detection, Tracking & Traffic Analytics Settings
# ---------------------------------------------------------------------------
YOLO_MODEL_NAME = "yolo11n.pt"
YOLO_WEIGHTS_PATH = MODELS_DIR / YOLO_MODEL_NAME
DEFAULT_YOLO_IMG_SIZE = 640

# Standard COCO class IDs supported by pretrained YOLO11n.
# NOTE: COCO does NOT contain an auto-rickshaw class.
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
UNSUPPORTED_INDIAN_CLASSES: tuple[str, ...] = ("auto_rickshaw",)

# Approximate Indian IRC-inspired PCU weights for COCO-supported vehicle types.
PCU_WEIGHTS: dict[str, float] = {
    "car": 1.0,
    "motorcycle": 0.5,
    "bus": 3.0,
    "truck": 3.0,
}

DEFAULT_TRACKER_IOU_THRESHOLD = 0.3
DEFAULT_TRACKER_MAX_MISSED_FRAMES = 5
DEFAULT_TRACKER_MIN_HITS = 2
DEFAULT_WINDOW_SECONDS = 10.0

# Rule-based image-ROI density proxy thresholds (active vehicles / normalized ROI area).
CONGESTION_DENSITY_MEDIUM = 8.0
CONGESTION_DENSITY_HIGH = 18.0

# ---------------------------------------------------------------------------
# Stage 1C: Prediction Engine, Retraining & Safe Signal Advisory Settings
# ---------------------------------------------------------------------------
MODEL_ARTIFACT_PATH = MODELS_DIR / "hydra_predictor.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "predictor_metadata.json"

MIN_VALID_PAIRS = 50
MIN_TRAIN_ROWS = 20
MIN_TEST_ROWS = 10
DEFAULT_TEST_FRACTION = 0.2
DEFAULT_MAX_GAP_MULTIPLIER = 1.5

RETRAIN_MIN_NEW_PAIRS = 20
RETRAIN_COOLDOWN_SEC = 300.0

MIN_GREEN_SECONDS = 15
MAX_GREEN_SECONDS = 90
DEFAULT_BASE_GREEN_SECONDS = 30

# ---------------------------------------------------------------------------
# Stage 1D: Virtual Indian Traffic Simulation (Eclipse SUMO + TraCI)
# ---------------------------------------------------------------------------
SIMULATION_DIR = BASE_DIR / "simulation"
SIMULATION_DB_PATH = PROCESSED_DATA_DIR / "hydra_simulation.db"
SIMULATION_WINDOW_EXP_DB_PATH = PROCESSED_DATA_DIR / "hydra_sim_window_exp.db"
SIMULATION_DUAL_TIMESCALE_DB_PATH = PROCESSED_DATA_DIR / "hydra_dual_timescale.db"
SOURCE_TYPE_SUMO_SIMULATION = "sumo_simulation"
EXPERIMENT_WINDOW_SIZES: tuple[float, ...] = (10.0, 30.0, 60.0)

DEFAULT_SIMULATION_STEP_SEC = 1.0
DEFAULT_SIMULATION_WINDOW_SEC = 10.0
DEFAULT_SIMULATION_DURATION_SEC = 900.0
MIN_INTERACTIVE_SIMULATION_DURATION_SEC = 30.0
MAX_INTERACTIVE_SIMULATION_DURATION_SEC = 1800.0
DEFAULT_INTERACTIVE_SIMULATION_DURATION_SEC = 300.0
DEFAULT_MONITORED_APPROACH_EDGES: tuple[str, ...] = (
    "north_in",
    "south_in",
    "east_in",
    "west_in",
)

# Maps SUMO vehicle type prefixes/IDs to standardized HYDRA simulated classes.
SUMO_VEHICLE_TYPE_MAP: dict[str, str] = {
    "car": "car",
    "passenger": "car",
    "motorcycle": "motorcycle",
    "two_wheeler": "motorcycle",
    "moto": "motorcycle",
    "auto_rickshaw": "auto_rickshaw",
    "auto": "auto_rickshaw",
    "three_wheeler": "auto_rickshaw",
    "bus": "bus",
    "truck": "truck",
}

SIMULATION_PCU_WEIGHTS: dict[str, float] = {
    "car": 1.0,
    "motorcycle": 0.5,
    "auto_rickshaw": 1.0,
    "bus": 3.0,
    "truck": 3.0,
}


def ensure_directories() -> None:
    """Create standard project directories if they do not already exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
