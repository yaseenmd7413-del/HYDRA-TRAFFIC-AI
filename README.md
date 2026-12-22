# 🚦 HYDRA – AI-Based Smart Traffic Monitoring and Prediction System

**HYDRA** is an AI-powered smart traffic monitoring prototype designed to analyze road traffic, detect and track vehicles, measure traffic flow, estimate congestion, and explore short-term traffic prediction.

It combines computer vision, machine learning, traffic simulation, and a web-based dashboard to provide insights into traffic conditions.

The project supports two separate data sources:

- **Recorded Traffic Video:** Processes locally stored MP4 road footage using YOLO11n and OpenCV.
- **SUMO Traffic Simulation:** Generates virtual traffic scenarios for testing and experimentation without physical camera hardware.

> **Project status:** Working prototype. Recorded-video processing, vehicle detection, traffic analytics, SUMO simulation, and the interactive dashboard are implemented. Real-world prediction accuracy and live CCTV integration remain future work.

---

## ✨ Key Features

### 1. AI-Based Vehicle Detection
- Uses YOLO11n for object detection.
- Detects cars, motorcycles, buses, and trucks.
- Uses an IoU-based tracking system to maintain vehicle identities across frames.
- Supports vehicle counting and traffic-flow analysis.

### 2. Recorded Traffic Video Processing
- Processes locally stored MP4 traffic videos.
- CPU-based inference using YOLO11n.
- Configurable frame sampling and processing parameters.
- Background video processing with progress monitoring.
- Displays processing FPS and memory usage.
- Supports stopping processing safely.

### 3. Traffic Analytics
- Vehicle counting.
- Vehicle-class distribution.
- Traffic flow measurement.
- Image-region-based density and queue proxies.
- Observation-window-based traffic analysis.

### 4. SUMO Traffic Simulation
- Virtual four-way road intersection.
- Normal, peak, and heavy traffic scenarios.
- Simulates cars, motorcycles, auto-rickshaws, buses, and trucks.
- Collects traffic observations through TraCI.
- Interactive simulation controls.

### 5. Traffic Prediction Engine
- Uses historical traffic observations to prepare prediction datasets.
- Implements Random Forest and baseline comparison.
- Uses chronological training and testing.
- Includes data-quality checks and minimum-data requirements.
- Avoids generating forecasts when sufficient valid data is unavailable.

### 6. Traffic Signal Advisory
- Provides advisory green-time recommendations.
- Uses configurable minimum and maximum green-time limits.
- Includes fallback behavior when predictions are unavailable or uncertain.

**Important:** Signal recommendations are experimental advisory outputs, not automatic control of real traffic signals.

### 7. Interactive Web Dashboard
- Overview dashboard.
- Traffic analytics.
- SUMO simulation center.
- Recorded video processing center.
- Prediction center.
- Data source monitoring.
- FastAPI backend integration.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Object Detection | Ultralytics YOLO11n |
| Vehicle Tracking | IoU-based tracking |
| Machine Learning | Scikit-learn, Random Forest |
| Traffic Simulation | SUMO, TraCI |
| Backend | FastAPI, Uvicorn |
| Frontend | React, TypeScript, Vite |
| Charts | Recharts |
| Database | SQLite |
| Testing | Pytest |
| Code Quality | Ruff |

---

## 🏗️ System Architecture

```text
                 HYDRA TRAFFIC AI
                         |
              +----------+----------+
              |                     |
       Recorded Video          SUMO Simulation
              |                     |
          OpenCV              SUMO + TraCI
              |                     |
          YOLO11n             Traffic Data
              |                     |
       Vehicle Tracking       Simulation Analytics
              |                     |
       Traffic Analytics      Simulation Storage
              |                     |
              +----------+----------+
                         |
                 SQLite Databases
                  (Data Isolation)
                         |
                 FastAPI Backend
                         |
                 React Dashboard
                         |
             Traffic Monitoring & Analysis
                         |
               Prediction / Advisory
```

Recorded-video data and SUMO simulation data are stored separately to prevent mixing real recorded observations with simulated observations.

---

## 📂 Project Structure

```text
HYDRA-TRAFFIC-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   ├── views/
│   │   └── types/
│   ├── package.json
│   └── package-lock.json
│
├── src/
│   ├── ingestion/
│   ├── detection/
│   ├── tracking/
│   ├── analytics/
│   ├── prediction/
│   ├── signal/
│   ├── simulation/
│   ├── storage/
│   └── api/
│
├── tests/
│
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above describes the main project modules; individual files may differ as development evolves.*

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.13
- Node.js and npm
- Git
- SUMO (required for traffic simulation)
- Windows, Linux, or macOS environment
- A CPU capable of running lightweight YOLO inference

An NVIDIA GPU is not required for the current CPU-based implementation.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/HYDRA-TRAFFIC-AI.git
```

```bash
cd HYDRA-TRAFFIC-AI
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Python Virtual Environment

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

### 4. Prepare the YOLO Model

Place the YOLO11n model weights at:

```text
models/yolo11n.pt
```

Ensure the model weights are available locally before running recorded-video detection.

### 5. Install Frontend Dependencies

```powershell
cd frontend
npm install
```

---

## ▶️ Running HYDRA

Open two separate terminals from the project directory.

### Terminal 1 – Start the Backend

```powershell
.\.venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2 – Start the Frontend

```powershell
cd frontend
npm run dev
```

Dashboard:

```text
http://localhost:5173
```

---

## 🎥 Processing Recorded Traffic Videos

1. Open the `data/raw/` directory.
2. Place a traffic video in MP4 format inside the directory.
3. Start the backend and frontend.
4. Open the Recorded Video page.
5. Select the MP4 file.
6. Configure frame stride, observation window, and confidence threshold.
7. Start processing.
8. Monitor progress and inspect the resulting analytics.

The recorded-video pipeline stores its observations separately from SUMO simulation data.

**Note:** Traffic footage must be supplied manually. The application does not automatically download videos.

---

## 🔌 Main API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/health` | Backend and data-source health |
| `GET /api/overview` | Dashboard overview |
| `GET /api/traffic/summary` | Traffic summary |
| `GET /api/simulations/scenarios` | Available simulation scenarios |
| `GET /api/simulations/sessions` | Simulation session history |
| `POST /api/simulations/start` | Start simulation |
| `POST /api/simulations/stop` | Stop simulation |
| `GET /api/simulations/status` | Simulation status |
| `GET /api/videos/files` | List available MP4 files |
| `POST /api/videos/process` | Start video processing |
| `POST /api/videos/stop` | Stop video processing |
| `GET /api/videos/status` | Video processing status |
| `GET /api/videos/sessions` | Recorded-video sessions |
| `GET /api/videos/summary` | Recorded-video analytics |

For complete request and response details, use the interactive FastAPI documentation at `/docs`.

---

## 🧪 Testing

Run the complete Python test suite:

```powershell
python -m pytest -v tests
```

Run Ruff:

```powershell
ruff check config.py src tests
```

Check Python dependencies:

```powershell
python -m pip check
```

Build the frontend:

```powershell
cd frontend
npm run build
```

**Last recorded development validation:**
- 82 Python tests passed.
- Ruff checks passed.
- Python dependency check passed.
- TypeScript compilation passed.
- Vite production build passed.

These results describe the development validation at the time of the last recorded run. Re-run the commands after cloning to verify your environment.

---

## ⚠️ Current Limitations

HYDRA is a working prototype, and several limitations are important:

1. **CPU Performance:** YOLO11n runs on the CPU and may process videos slower than real time.
2. **Auto-Rickshaw Detection:** The standard COCO YOLO11n model does not provide a dedicated auto-rickshaw class.
3. **Physical Vehicle Speed:** Actual speed in m/s or km/h is unavailable without camera calibration and ground-plane measurements.
4. **Density Estimation:** Current density and queue measurements are image-region-based proxies, not calibrated vehicles/km or physical queue lengths.
5. **Prediction Validation:** Real-world traffic forecasting accuracy has not yet been established.
6. **Live CCTV Integration:** Live camera and authorized RTSP integration are not implemented.
7. **Signal Advisory:** Recommendations are experimental and do not replace a complete traffic-signal controller or engineering safety validation.

---

## 🚀 Future Enhancements

- Live CCTV and authorized RTSP camera integration.
- Real-time vehicle detection and tracking.
- Improved Indian road vehicle classification, including auto-rickshaws.
- More extensive real-world traffic datasets.
- Traffic congestion prediction with validated evaluation metrics.
- Camera calibration and physical vehicle speed estimation.
- Interactive video playback with bounding boxes and tracking IDs.
- Improved multi-intersection traffic-signal advisory.
- Larger-scale performance evaluation.

---

## 🎓 Project Information

**Project Name:** HYDRA – AI-Based Smart Traffic Monitoring and Prediction System

**Domain:** Artificial Intelligence, Computer Vision, Machine Learning, Intelligent Transportation Systems

**Project Type:** B.Tech Computer Science and Engineering – Data Science Major Project

**Developer:** Md.Yaseen

---

## 📜 License

This project is intended for educational and research purposes.

If you plan to distribute it publicly, add an appropriate open-source license after reviewing the licenses of its dependencies, model weights, and datasets.

---

**HYDRA – Making Traffic Monitoring Smarter with AI.** 🚦