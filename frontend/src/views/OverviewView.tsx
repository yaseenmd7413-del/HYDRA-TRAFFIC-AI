import { Activity, Car, Gauge, Layers } from "lucide-react";
import {
  CongestionDistributionChart,
  VehicleTypeDistributionChart,
} from "../components/ChartsPanel";
import { StatCard } from "../components/StatCard";
import { EmptyState } from "../components/States";
import type { OverviewResponse, TrafficSummaryResponse } from "../types/api";

interface OverviewViewProps {
  overview: OverviewResponse;
  summary: TrafficSummaryResponse | null;
}

export function OverviewView({ overview, summary }: OverviewViewProps) {
  const metrics = overview.simulation_overview_metrics;
  const hasSimData = overview.total_simulation_observations > 0 && metrics !== null;

  return (
    <>
      <div className="provenance-banner" role="note">
        <span>
          <strong>Provenance Notice:</strong> Primary dashboard metrics are derived strictly from{" "}
          <span className="mono">SUMO Virtual Simulation (Non-Live)</span>. Recorded video observations:{" "}
          <strong className="tabular-nums">{overview.total_recorded_observations}</strong> | Live
          camera observations:{" "}
          <strong className="tabular-nums">{overview.total_live_observations}</strong>.
        </span>
        <span className="pill amber">Simulated Non-Live Telemetry</span>
      </div>

      <section className="kpi-grid" aria-label="Overview statistics">
        <StatCard
          label="Total Simulated Vehicles"
          value={hasSimData ? metrics.total_counted_vehicles.toLocaleString() : "0"}
          subtitle={
            hasSimData
              ? `Mean flow ${metrics.mean_flow_rate_per_min.toFixed(1)} veh/min`
              : "No simulation observations stored"
          }
          icon={<Car size={16} />}
          accent="cyan"
        />
        <StatCard
          label="Simulation Sessions"
          value={overview.total_simulation_sessions}
          subtitle={`${overview.total_simulation_observations} total 10s windows`}
          icon={<Layers size={16} />}
          accent="violet"
        />
        <StatCard
          label="Mean Intersection Speed"
          value={hasSimData ? `${metrics.mean_speed_mps.toFixed(2)} m/s` : "N/A"}
          subtitle={
            hasSimData
              ? `Range ${metrics.min_speed_mps.toFixed(1)}–${metrics.max_speed_mps.toFixed(1)} m/s`
              : "Awaiting simulation observations"
          }
          icon={<Gauge size={16} />}
          accent="emerald"
        />
        <StatCard
          label="High-Congestion Windows"
          value={hasSimData ? metrics.congestion_distribution.high : "0"}
          subtitle={
            hasSimData
              ? `Low ${metrics.congestion_distribution.low} / Med ${metrics.congestion_distribution.medium}`
              : "No congestion counts yet"
          }
          icon={<Activity size={16} />}
          accent="amber"
        />
      </section>

      {!hasSimData ? (
        <EmptyState
          title="No Simulation Observations Available"
          message="hydra_simulation.db contains no completed simulation observations yet. Run a SUMO scenario first to populate overview charts."
        />
      ) : (
        <>
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Congestion Distribution</h2>
                  <p className="card-desc">
                    Rule-based image/ROI density proxy counts across {metrics.observation_count}{" "}
                    simulated windows
                  </p>
                </div>
                <span className="pill cyan">Simulated</span>
              </div>
              <CongestionDistributionChart counts={metrics.congestion_distribution} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Vehicle Type Totals</h2>
                  <p className="card-desc">
                    Simulated Indian urban traffic mix (including SUMO auto-rickshaws)
                  </p>
                </div>
                <span className="pill amber">SUMO Classes</span>
              </div>
              <VehicleTypeDistributionChart totals={metrics.vehicle_type_totals} />
            </div>
          </div>

          {summary && summary.scenario_breakdown.length > 0 && (
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Scenario Breakdown</h2>
                  <p className="card-desc">
                    Aggregated telemetry grouped by virtual 4-way intersection demand scenario
                  </p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Scenario</th>
                      <th>Sessions</th>
                      <th>Windows</th>
                      <th>Vehicles Counted</th>
                      <th>Mean Flow (veh/min)</th>
                      <th>Mean Speed (m/s)</th>
                      <th>Mean Halting</th>
                      <th>Low / Med / High</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.scenario_breakdown.map((row) => (
                      <tr key={row.scenario_name}>
                        <td className="mono">{row.scenario_name}</td>
                        <td className="tabular-nums">{row.session_count}</td>
                        <td className="tabular-nums">{row.observation_count}</td>
                        <td className="tabular-nums">{row.total_counted_vehicles.toLocaleString()}</td>
                        <td className="tabular-nums">{row.mean_flow_rate_per_min.toFixed(2)}</td>
                        <td className="tabular-nums">{row.mean_speed_mps.toFixed(2)}</td>
                        <td className="tabular-nums">{row.mean_halting_vehicles.toFixed(2)}</td>
                        <td className="tabular-nums">
                          {row.congestion_distribution.low} / {row.congestion_distribution.medium} /{" "}
                          {row.congestion_distribution.high}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}
