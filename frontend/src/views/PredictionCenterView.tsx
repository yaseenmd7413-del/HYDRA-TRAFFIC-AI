import { Cpu, Lock, ShieldCheck } from "lucide-react";
import type { HealthResponse, OverviewResponse } from "../types/api";

interface PredictionCenterViewProps {
  health: HealthResponse | null;
  overview: OverviewResponse | null;
}

export function PredictionCenterView({ health, overview }: PredictionCenterViewProps) {
  const modelReady = health?.prediction_artifacts.model_available ?? false;
  const metadataReady = health?.prediction_artifacts.metadata_available ?? false;
  const recordedObs = overview?.total_recorded_observations ?? 0;
  const liveObs = overview?.total_live_observations ?? 0;

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Production Prediction Availability</h2>
            <p className="card-desc">
              Honest readiness gate for Stage 1C forecasting &amp; SignalAdvisor outputs
            </p>
          </div>
          <span className={`pill ${modelReady && metadataReady ? "emerald" : "amber"}`}>
            {modelReady && metadataReady ? "ARTIFACT PRESENT" : "INSUFFICIENT_DATA / NOT TRAINED"}
          </span>
        </div>

        <p style={{ color: "#cbd5e1", marginTop: 0 }}>
          {overview?.prediction_status_note ??
            "Production prediction availability depends on validated real-traffic training artifacts and sufficient consecutive observation pairs (>= 50)."}
        </p>

        <div className="grid-3" style={{ marginTop: 18 }}>
          <div className="card" style={{ background: "#121b2b" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
              <Cpu size={16} color="#06b6d4" />
              <strong>Model Bundle Artifact</strong>
            </div>
            <span className={`pill ${modelReady ? "emerald" : "red"}`}>
              {modelReady ? "Available" : "Not Trained Yet"}
            </span>
            <p className="card-desc" style={{ marginTop: 8 }}>
              Requires chronological CV validation and atomic promotion before serving forecasts.
            </p>
          </div>

          <div className="card" style={{ background: "#121b2b" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
              <Lock size={16} color="#f59e0b" />
              <strong>Real Traffic Observations</strong>
            </div>
            <div className="stat-value tabular-nums" style={{ fontSize: 20 }}>
              {recordedObs + liveObs}
            </div>
            <p className="card-desc" style={{ marginTop: 6 }}>
              Minimum 50 sequential pairs (20+ train, 10+ chronological test) required. Simulation
              runs are never promoted as real-world traffic models.
            </p>
          </div>

          <div className="card" style={{ background: "#121b2b" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
              <ShieldCheck size={16} color="#10b981" />
              <strong>SignalAdvisor Safety Policy</strong>
            </div>
            <span className="pill cyan">Advisory-Only (15s–90s)</span>
            <p className="card-desc" style={{ marginTop: 8 }}>
              Defaults to safe 30s fallback whenever training data is insufficient or prediction
              uncertainty exceeds thresholds. Never controls physical signal hardware.
            </p>
          </div>
        </div>
      </div>
    </>
  );
}
