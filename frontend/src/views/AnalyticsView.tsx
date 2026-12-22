import { Activity, Car, Gauge, PauseCircle } from "lucide-react";
import {
  CongestionDistributionChart,
  FlowOverTimeChart,
  SpeedAndHaltingChart,
  VehicleTypeDistributionChart,
} from "../components/ChartsPanel";
import { StatCard } from "../components/StatCard";
import { EmptyState, LoadingState } from "../components/States";
import type { SimulationSessionSummary, TrafficSummaryResponse } from "../types/api";

interface AnalyticsViewProps {
  scenarios: string[];
  sessions: SimulationSessionSummary[];
  selectedScenario: string;
  selectedSessionId: string;
  onScenarioChange: (scenario: string) => void;
  onSessionChange: (sessionId: string) => void;
  summary: TrafficSummaryResponse | null;
  loading: boolean;
}

export function AnalyticsView({
  scenarios,
  sessions,
  selectedScenario,
  selectedSessionId,
  onScenarioChange,
  onSessionChange,
  summary,
  loading,
}: AnalyticsViewProps) {
  const filteredSessions = selectedScenario
    ? sessions.filter((s) => s.scenario_name === selectedScenario)
    : sessions;

  const metrics = summary?.summary;

  return (
    <>
      <div className="controls-bar">
        <div className="controls-group">
          <label className="control-label">
            <span>Scenario:</span>
            <select
              className="select-control"
              value={selectedScenario}
              onChange={(e) => onScenarioChange(e.target.value)}
            >
              <option value="">All SUMO Scenarios</option>
              {scenarios.map((sc) => (
                <option key={sc} value={sc}>
                  {sc}
                </option>
              ))}
            </select>
          </label>

          <label className="control-label">
            <span>Session:</span>
            <select
              className="select-control"
              value={selectedSessionId}
              onChange={(e) => onSessionChange(e.target.value)}
            >
              <option value="">All Matching Sessions</option>
              {filteredSessions.map((sess) => (
                <option key={sess.session_id} value={sess.session_id}>
                  {sess.scenario_name} — {sess.session_id} ({sess.observation_count} windows)
                </option>
              ))}
            </select>
          </label>
        </div>

        <span className="pill amber">
          Source: {summary?.source_label ?? "SUMO Virtual Simulation (Non-Live)"}
        </span>
      </div>

      {loading && !summary ? (
        <LoadingState message="Querying filtered simulation analytics..." />
      ) : !summary || !summary.has_data || !metrics ? (
        <EmptyState
          title="No Matching Traffic Observations"
          message="Adjust the scenario or session filter, or populate hydra_simulation.db with SUMO observations."
        />
      ) : (
        <>
          <section className="kpi-grid" aria-label="Filtered traffic metrics">
            <StatCard
              label="Mean Vehicle Flow"
              value={`${metrics.mean_flow_rate_per_min.toFixed(1)} /min`}
              subtitle={`Peak ${metrics.max_flow_rate_per_min.toFixed(1)} veh/min`}
              icon={<Activity size={16} />}
              accent="cyan"
            />
            <StatCard
              label="Mean Active Vehicles"
              value={metrics.mean_active_vehicles.toFixed(2)}
              subtitle={`Mean PCU load ${metrics.mean_pcu_load.toFixed(2)}`}
              icon={<Car size={16} />}
              accent="violet"
            />
            <StatCard
              label="Average Speed"
              value={`${metrics.mean_speed_mps.toFixed(2)} m/s`}
              subtitle={`Min ${metrics.min_speed_mps.toFixed(1)} / Max ${metrics.max_speed_mps.toFixed(1)} m/s`}
              icon={<Gauge size={16} />}
              accent="emerald"
            />
            <StatCard
              label="Mean Halting Proxy"
              value={metrics.mean_halting_vehicles.toFixed(2)}
              subtitle={`Mean density proxy ${metrics.mean_density_score.toFixed(2)}`}
              icon={<PauseCircle size={16} />}
              accent="amber"
            />
          </section>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Vehicle Flow Over Time</h2>
                  <p className="card-desc">
                    10-second flow rate (vehicles/min) and mean active vehicles across{" "}
                    {summary.time_series.length} plotted windows
                  </p>
                </div>
              </div>
              <FlowOverTimeChart data={summary.time_series} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Average Speed &amp; Halting Count</h2>
                  <p className="card-desc">
                    Mean link speed (m/s) vs halting vehicles per window
                  </p>
                </div>
              </div>
              <SpeedAndHaltingChart data={summary.time_series} />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Vehicle Type Distribution</h2>
                  <p className="card-desc">
                    Simulated vehicle counts summed over {metrics.observation_count} windows
                  </p>
                </div>
              </div>
              <VehicleTypeDistributionChart totals={metrics.vehicle_type_totals} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Congestion Level Distribution</h2>
                  <p className="card-desc">Low / Medium / High density proxy classification counts</p>
                </div>
              </div>
              <CongestionDistributionChart counts={metrics.congestion_distribution} />
            </div>
          </div>
        </>
      )}
    </>
  );
}
