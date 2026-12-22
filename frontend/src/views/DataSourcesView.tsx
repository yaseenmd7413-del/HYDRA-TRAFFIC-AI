import { Camera, Database, Film, Network } from "lucide-react";
import type { OverviewResponse } from "../types/api";

interface DataSourcesViewProps {
  overview: OverviewResponse;
}

function sourceIcon(key: string) {
  if (key === "sumo_simulation") return <Network size={18} color="#f59e0b" />;
  if (key === "recorded_dataset") return <Film size={18} color="#06b6d4" />;
  return <Camera size={18} color="#10b981" />;
}

export function DataSourcesView({ overview }: DataSourcesViewProps) {
  return (
    <>
      <section className="grid-3" aria-label="Configured traffic data sources">
        {overview.data_sources.map((src) => (
          <div key={src.source_key} className="card">
            <div className="card-header">
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span className="stat-icon">{sourceIcon(src.source_key)}</span>
                <div>
                  <h2 className="card-title">{src.label}</h2>
                  <p className="card-desc mono">{src.source_type}</p>
                </div>
              </div>
              <span className={`pill ${src.available ? "emerald" : "muted"}`}>
                {src.available ? "Available" : "Empty / Pending"}
              </span>
            </div>

            <p style={{ fontSize: 13, color: "#cbd5e1", margin: "0 0 14px" }}>{src.status_note}</p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 8,
                fontSize: 12.5,
                background: "#121b2b",
                padding: 12,
                borderRadius: 10,
                border: "1px solid rgba(148,163,184,0.12)",
              }}
            >
              <div>
                <div style={{ color: "#64748b" }}>Sessions</div>
                <strong className="tabular-nums">{src.session_count}</strong>
              </div>
              <div>
                <div style={{ color: "#64748b" }}>Observations</div>
                <strong className="tabular-nums">{src.observation_count}</strong>
              </div>
              <div>
                <div style={{ color: "#64748b" }}>is_simulated</div>
                <strong className="mono">{String(src.is_simulated)}</strong>
              </div>
              <div>
                <div style={{ color: "#64748b" }}>is_live</div>
                <strong className="mono">{String(src.is_live)}</strong>
              </div>
            </div>
          </div>
        ))}
      </section>

      <div className="card">
        <div className="card-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Database size={17} color="#8b5cf6" />
            <div>
              <h2 className="card-title">Isolated Research Experiment Stores</h2>
              <p className="card-desc">
                Stage 1D Milestone 4.3 &amp; 4.4 SQLite databases remain strictly separated from
                primary dashboard telemetry
              </p>
            </div>
          </div>
          <span className="pill cyan">
            Merged into Main Analytics: {String(overview.experiment_dbs.included_in_main_analytics)}
          </span>
        </div>

        <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 13, color: "#cbd5e1" }}>
          <span className={`pill ${overview.experiment_dbs.window_experiment_available ? "emerald" : "muted"}`}>
            Window-Size Experiment DB:{" "}
            {overview.experiment_dbs.window_experiment_available ? "Populated (Isolated)" : "Absent"}
          </span>
          <span className={`pill ${overview.experiment_dbs.dual_timescale_available ? "emerald" : "muted"}`}>
            Dual-Timescale Experiment DB:{" "}
            {overview.experiment_dbs.dual_timescale_available ? "Populated (Isolated)" : "Absent"}
          </span>
        </div>
      </div>
    </>
  );
}
