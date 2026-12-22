import { useState } from "react";
import { Clock, Eye, Loader2, Play, Square } from "lucide-react";
import { FlowOverTimeChart, SpeedAndHaltingChart } from "../components/ChartsPanel";
import { EmptyState, LoadingState } from "../components/States";
import type {
  SessionObservationsResponse,
  SimulationJobState,
  SimulationJobStatusResponse,
  SimulationScenarioInfo,
  SimulationSessionSummary,
  SimulationStartPayload,
} from "../types/api";

interface SimulationCenterViewProps {
  scenarios: SimulationScenarioInfo[];
  sessions: SimulationSessionSummary[];
  selectedSessionId: string | null;
  onSelectSession: (sessionId: string) => void;
  sessionDetail: SessionObservationsResponse | null;
  loadingDetail: boolean;
  simStatus: SimulationJobStatusResponse | null;
  videoActive?: boolean;
  simSubmitting: boolean;
  simActionError: string | null;
  onStartSimulation: (payload: SimulationStartPayload) => Promise<void>;
  onStopSimulation: () => Promise<void>;
}

const DURATION_PRESETS = [60, 120, 300, 600, 900, 1800];

function statusPillTone(state: SimulationJobState): string {
  if (state === "completed") return "emerald";
  if (state === "running" || state === "starting") return "cyan";
  if (state === "stopping" || state === "stopped") return "amber";
  if (state === "failed") return "red";
  return "muted";
}

export function SimulationCenterView({
  scenarios,
  sessions,
  selectedSessionId,
  onSelectSession,
  sessionDetail,
  loadingDetail,
  simStatus,
  videoActive = false,
  simSubmitting,
  simActionError,
  onStartSimulation,
  onStopSimulation,
}: SimulationCenterViewProps) {
  const [launchScenario, setLaunchScenario] = useState<string>("normal_hour");
  const [durationSec, setDurationSec] = useState<string>("300");
  const [seedText, setSeedText] = useState<string>("");
  const [formError, setFormError] = useState<string | null>(null);

  const active = simStatus?.active ?? false;
  const currentState: SimulationJobState = simStatus?.state ?? "idle";

  const handleLaunchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);

    const parsedDuration = Number(durationSec);
    if (!Number.isFinite(parsedDuration) || parsedDuration < 30 || parsedDuration > 1800) {
      setFormError("Simulation duration must be between 30 and 1800 seconds.");
      return;
    }

    let parsedSeed: number | null = null;
    if (seedText.trim() !== "") {
      const candidate = Number(seedText.trim());
      if (!Number.isInteger(candidate) || candidate < 0 || candidate > 1_000_000) {
        setFormError("Optional seed must be an integer between 0 and 1,000,000.");
        return;
      }
      parsedSeed = candidate;
    }

    await onStartSimulation({
      scenario_name: launchScenario,
      duration_sec: parsedDuration,
      seed: parsedSeed,
    });
  };

  return (
    <>
      <div className="provenance-banner" role="note">
        <span>
          <strong>Interactive Simulation Center (Stage 1E.2):</strong> Launch and monitor headless
          Eclipse SUMO 1.29.0 runs stored cleanly in <span className="mono">hydra_simulation.db</span>.
          Telemetry remains strictly simulated (non-live) with no physical signal control.
        </span>
        <span className="pill amber">Simulated Non-Live Execution</span>
      </div>

      <section className="grid-2" aria-label="SUMO launcher and progress monitor">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Launch Virtual SUMO Simulation</h2>
              <p className="card-desc">
                Headless CPU execution (max 1 active run; isolated from real camera databases)
              </p>
            </div>
            <span className="pill cyan">Headless TraCI</span>
          </div>

          <form onSubmit={(e) => void handleLaunchSubmit(e)}>
            <div className="sim-form-row">
              <label className="sim-field" style={{ flex: "1 1 180px" }}>
                <span>Scenario</span>
                <select
                  className="select-control"
                  value={launchScenario}
                  onChange={(e) => setLaunchScenario(e.target.value)}
                  disabled={active || simSubmitting}
                >
                  {(scenarios.length > 0
                    ? scenarios.map((s) => s.scenario_name)
                    : ["normal_hour", "peak_hour", "heavy_congestion"]
                  ).map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="sim-field" style={{ width: 135 }}>
                <span>Duration (30–1800s)</span>
                <input
                  type="number"
                  className="input-control tabular-nums"
                  min={30}
                  max={1800}
                  step={10}
                  value={durationSec}
                  onChange={(e) => setDurationSec(e.target.value)}
                  disabled={active || simSubmitting}
                />
              </label>

              <label className="sim-field" style={{ width: 135 }}>
                <span>Optional Seed</span>
                <input
                  type="number"
                  className="input-control tabular-nums"
                  placeholder="Default"
                  min={0}
                  max={1000000}
                  step={1}
                  value={seedText}
                  onChange={(e) => setSeedText(e.target.value)}
                  disabled={active || simSubmitting}
                />
              </label>
            </div>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: 10,
                marginTop: 14,
              }}
            >
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {DURATION_PRESETS.map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    className="btn"
                    style={{ padding: "4px 9px", fontSize: 11.5 }}
                    disabled={active || simSubmitting}
                    onClick={() => setDurationSec(String(preset))}
                  >
                    {preset}s
                  </button>
                ))}
              </div>

              <div style={{ display: "flex", gap: 10 }}>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={active || videoActive || simSubmitting}
                >
                  {simSubmitting && !active ? (
                    <Loader2 size={14} className="spin" />
                  ) : (
                    <Play size={14} />
                  )}
                  <span>
                    {videoActive
                      ? "Video Job Busy"
                      : active
                      ? "Simulation Active"
                      : "Start Simulation"}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={!active || currentState === "stopping" || simSubmitting}
                  onClick={() => void onStopSimulation()}
                >
                  <Square size={14} />
                  <span>{currentState === "stopping" ? "Stopping..." : "Stop"}</span>
                </button>
              </div>
            </div>
          </form>

          {videoActive && (
            <div className="sim-alert" role="status">
              Recorded-video CPU processing is currently active. Wait or stop it before starting a
              SUMO simulation.
            </div>
          )}

          {(formError || simActionError) && (
            <div className="sim-alert" role="alert">
              {formError ?? simActionError}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live Simulation Progress</h2>
              <p className="card-desc">
                {simStatus?.session_id
                  ? `Session ${simStatus.session_id} (${simStatus.scenario_name ?? "SUMO"})`
                  : "No interactive simulation triggered during this backend session yet"}
              </p>
            </div>
            <span className={`pill ${statusPillTone(currentState)}`}>
              {active && <Loader2 size={12} className="spin" />}
              <span className="mono">{currentState.toUpperCase()}</span>
            </span>
          </div>

          <div className="progress-track" role="progressbar" aria-valuenow={simStatus?.progress_pct ?? 0} aria-valuemin={0} aria-valuemax={100}>
            <div
              className="progress-fill"
              style={{ width: `${simStatus?.progress_pct ?? 0}%` }}
            />
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
              gap: 10,
              marginTop: 14,
              fontSize: 12.5,
              background: "#121b2b",
              padding: "11px 14px",
              borderRadius: 10,
              border: "1px solid rgba(148,163,184,0.12)",
            }}
          >
            <div>
              <div style={{ color: "#64748b" }}>Simulated Elapsed</div>
              <strong className="tabular-nums mono">
                {(simStatus?.elapsed_sim_sec ?? 0).toFixed(1)}s /{" "}
                {simStatus?.duration_sec ? `${simStatus.duration_sec}s` : "--"}
              </strong>
            </div>
            <div>
              <div style={{ color: "#64748b" }}>Progress</div>
              <strong className="tabular-nums mono">
                {(simStatus?.progress_pct ?? 0).toFixed(1)}%
              </strong>
            </div>
            <div>
              <div style={{ color: "#64748b" }}>10s Windows Saved</div>
              <strong className="tabular-nums mono">{simStatus?.windows_written ?? 0}</strong>
            </div>
          </div>

          {simStatus?.error_message && (
            <div className="sim-alert" role="alert">
              {simStatus.error_message}
            </div>
          )}
        </div>
      </section>

      <section className="grid-3" aria-label="SUMO Scenarios">
        {scenarios.map((sc) => (
          <div key={sc.scenario_name} className="card">
            <div className="card-header" style={{ marginBottom: 8 }}>
              <div>
                <h2 className="card-title mono">{sc.scenario_name}</h2>
                <p className="card-desc">~{sc.target_vehicles_per_hour} veh/h target demand</p>
              </div>
              <span className="pill amber">Simulated</span>
            </div>
            <p style={{ margin: "0 0 12px", fontSize: 12.5, color: "#94a3b8" }}>
              {sc.description}
            </p>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 12,
                color: "#cbd5e1",
                borderTop: "1px solid rgba(148,163,184,0.14)",
                paddingTop: 10,
              }}
            >
              <span>
                Sessions: <strong className="tabular-nums">{sc.session_count}</strong>
              </span>
              <span>
                Observations: <strong className="tabular-nums">{sc.observation_count}</strong>
              </span>
              <span>
                Edges: <strong className="tabular-nums">{sc.monitored_edges.length}</strong>
              </span>
            </div>
          </div>
        ))}
      </section>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Existing Simulation Sessions</h2>
            <p className="card-desc">
              Click any session row to inspect chronological 10s observations and metrics
            </p>
          </div>
          <span className="pill muted">{sessions.length} sessions</span>
        </div>

        {sessions.length === 0 ? (
          <EmptyState
            title="No Simulation Sessions Found"
            message="No stored SUMO sessions exist in hydra_simulation.db yet. Start a scenario above to generate observations."
          />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Session ID</th>
                  <th>Scenario</th>
                  <th>Source Type</th>
                  <th>Status</th>
                  <th>Observations</th>
                  <th>Window</th>
                  <th>Started (UTC)</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {sessions.map((sess) => {
                  const isSelected = sess.session_id === selectedSessionId;
                  return (
                    <tr
                      key={sess.session_id}
                      className={`clickable ${isSelected ? "selected-row" : ""}`}
                      onClick={() => onSelectSession(sess.session_id)}
                    >
                      <td className="mono">{sess.session_id}</td>
                      <td className="mono">{sess.scenario_name}</td>
                      <td>
                        <span className="pill amber">{sess.source_type}</span>
                      </td>
                      <td>
                        <span
                          className={`pill ${
                            sess.status === "completed"
                              ? "emerald"
                              : sess.status === "active"
                                ? "cyan"
                                : "muted"
                          }`}
                        >
                          {sess.status}
                        </span>
                      </td>
                      <td className="tabular-nums">{sess.observation_count}</td>
                      <td className="tabular-nums">{sess.window_duration_sec}s</td>
                      <td className="mono" style={{ fontSize: 12 }}>
                        {sess.started_at.slice(0, 19).replace("T", " ")}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "4px 9px", fontSize: 12 }}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectSession(sess.session_id);
                          }}
                        >
                          <Eye size={13} />
                          <span>View</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selectedSessionId && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                Session Detail: <span className="mono">{selectedSessionId}</span>
              </h2>
              <p className="card-desc">
                {sessionDetail
                  ? `Scenario ${sessionDetail.session.scenario_name} | Provenance: is_simulated=${String(
                      sessionDetail.session.is_simulated
                    )}, is_live=${String(sessionDetail.session.is_live)} | Span: ${
                      sessionDetail.session.min_sim_timestamp_sec ?? 0
                    }s – ${sessionDetail.session.max_sim_timestamp_sec ?? 0}s`
                  : "Loading session details..."}
              </p>
            </div>
            <span className="pill cyan">
              <Clock size={12} />
              {sessionDetail ? `${sessionDetail.returned_count} windows` : "..."}
            </span>
          </div>

          {loadingDetail ? (
            <LoadingState message={`Fetching observations for ${selectedSessionId}...`} />
          ) : !sessionDetail || sessionDetail.observations.length === 0 ? (
            <EmptyState
              title="No Observations in Session"
              message="This session currently has zero committed 10-second windows yet."
            />
          ) : (
            <>
              <div className="grid-2" style={{ marginBottom: 18 }}>
                <FlowOverTimeChart
                  data={sessionDetail.observations.map((o) => ({
                    session_id: o.session_id,
                    scenario_name: sessionDetail.session.scenario_name,
                    sim_timestamp_sec: o.sim_timestamp_sec,
                    flow_rate_per_min: o.flow_rate_per_min,
                    mean_active_vehicles: o.mean_active_vehicles,
                    mean_speed_mps: o.mean_speed_mps,
                    halting_vehicles: o.halting_vehicles,
                    pcu_load: o.pcu_load,
                    density_score: o.density_score,
                    queue_estimate: o.queue_estimate,
                    congestion_level: o.congestion_level,
                  }))}
                />
                <SpeedAndHaltingChart
                  data={sessionDetail.observations.map((o) => ({
                    session_id: o.session_id,
                    scenario_name: sessionDetail.session.scenario_name,
                    sim_timestamp_sec: o.sim_timestamp_sec,
                    flow_rate_per_min: o.flow_rate_per_min,
                    mean_active_vehicles: o.mean_active_vehicles,
                    mean_speed_mps: o.mean_speed_mps,
                    halting_vehicles: o.halting_vehicles,
                    pcu_load: o.pcu_load,
                    density_score: o.density_score,
                    queue_estimate: o.queue_estimate,
                    congestion_level: o.congestion_level,
                  }))}
                />
              </div>

              <div className="table-wrap" style={{ maxHeight: 340, overflowY: "auto" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Sim Time</th>
                      <th>Flow (/min)</th>
                      <th>Active</th>
                      <th>Counted</th>
                      <th>Cars</th>
                      <th>2W</th>
                      <th>Auto</th>
                      <th>Bus/Truck</th>
                      <th>Speed (m/s)</th>
                      <th>Halting</th>
                      <th>Congestion</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessionDetail.observations.map((obs) => (
                      <tr key={obs.id}>
                        <td className="tabular-nums mono">{obs.sim_timestamp_sec}s</td>
                        <td className="tabular-nums">{obs.flow_rate_per_min.toFixed(1)}</td>
                        <td className="tabular-nums">{obs.mean_active_vehicles.toFixed(2)}</td>
                        <td className="tabular-nums">{obs.total_vehicles}</td>
                        <td className="tabular-nums">{obs.car_count}</td>
                        <td className="tabular-nums">{obs.two_wheeler_count}</td>
                        <td className="tabular-nums">{obs.auto_rickshaw_count}</td>
                        <td className="tabular-nums">
                          {obs.bus_count} / {obs.truck_count}
                        </td>
                        <td className="tabular-nums">{obs.mean_speed_mps.toFixed(2)}</td>
                        <td className="tabular-nums">{obs.halting_vehicles.toFixed(2)}</td>
                        <td>
                          <span
                            className={`pill ${
                              obs.congestion_level === "low"
                                ? "emerald"
                                : obs.congestion_level === "medium"
                                  ? "amber"
                                  : "red"
                            }`}
                          >
                            {obs.congestion_level}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </>
  );
}
