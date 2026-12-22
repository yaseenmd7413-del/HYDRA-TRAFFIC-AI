import { useEffect, useState } from "react";
import { AlertTriangle, Car, Cpu, Eye, Film, Gauge, Loader2, Play, Square } from "lucide-react";
import {
  CongestionDistributionChart,
  RecordedFlowChart,
  RecordedVehicleTypeChart,
} from "../components/ChartsPanel";
import { StatCard } from "../components/StatCard";
import { EmptyState, LoadingState } from "../components/States";
import type {
  RawVideoFileInfo,
  RecordedSessionObservationsResponse,
  RecordedSessionSummary,
  RecordedTrafficSummaryResponse,
  VideoJobState,
  VideoJobStatusResponse,
  VideoProcessStartPayload,
} from "../types/api";

interface RecordedVideoViewProps {
  rawFiles: RawVideoFileInfo[];
  videoStatus: VideoJobStatusResponse | null;
  simulationActive: boolean;
  recordedSessions: RecordedSessionSummary[];
  selectedSessionId: string | null;
  onSelectSession: (sessionId: string) => void;
  sessionDetail: RecordedSessionObservationsResponse | null;
  recordedSummary: RecordedTrafficSummaryResponse | null;
  loadingDetail: boolean;
  videoSubmitting: boolean;
  videoActionError: string | null;
  onStartVideo: (payload: VideoProcessStartPayload) => Promise<void>;
  onStopVideo: () => Promise<void>;
}

function statusPillTone(state: VideoJobState): string {
  if (state === "completed") return "emerald";
  if (state === "running" || state === "starting") return "cyan";
  if (state === "stopping" || state === "stopped") return "amber";
  if (state === "failed") return "red";
  return "muted";
}

export function RecordedVideoView({
  rawFiles,
  videoStatus,
  simulationActive,
  recordedSessions,
  selectedSessionId,
  onSelectSession,
  sessionDetail,
  recordedSummary,
  loadingDetail,
  videoSubmitting,
  videoActionError,
  onStartVideo,
  onStopVideo,
}: RecordedVideoViewProps) {
  const [selectedFile, setSelectedFile] = useState<string>("");
  const [frameStride, setFrameStride] = useState<string>("2");
  const [windowSec, setWindowSec] = useState<string>("10");
  const [confidence, setConfidence] = useState<string>("0.4");
  const [maxFramesText, setMaxFramesText] = useState<string>("");
  const [replaceExisting, setReplaceExisting] = useState<boolean>(false);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (rawFiles.length === 0) {
      setSelectedFile("");
      return;
    }
    if (!selectedFile || !rawFiles.some((f) => f.filename === selectedFile)) {
      setSelectedFile(rawFiles[0].filename);
    }
  }, [rawFiles, selectedFile]);

  const active = videoStatus?.active ?? false;
  const currentState: VideoJobState = videoStatus?.state ?? "idle";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);

    if (!selectedFile) {
      setFormError("Place at least one readable .mp4 file into data/raw/ first.");
      return;
    }

    const parsedStride = Number(frameStride);
    if (!Number.isInteger(parsedStride) || parsedStride < 1 || parsedStride > 10) {
      setFormError("Frame stride must be an integer between 1 and 10.");
      return;
    }

    const parsedWindow = Number(windowSec);
    if (!Number.isFinite(parsedWindow) || parsedWindow < 5 || parsedWindow > 60) {
      setFormError("Window duration must be between 5 and 60 seconds.");
      return;
    }

    const parsedConf = Number(confidence);
    if (!Number.isFinite(parsedConf) || parsedConf < 0.1 || parsedConf > 0.9) {
      setFormError("Confidence threshold must be between 0.1 and 0.9.");
      return;
    }

    let parsedMaxFrames: number | null = null;
    if (maxFramesText.trim() !== "") {
      const candidate = Number(maxFramesText.trim());
      if (!Number.isInteger(candidate) || candidate < 1 || candidate > 100000) {
        setFormError("Optional max frames must be an integer between 1 and 100000.");
        return;
      }
      parsedMaxFrames = candidate;
    }

    await onStartVideo({
      filename: selectedFile,
      frame_stride: parsedStride,
      window_duration_sec: parsedWindow,
      confidence_threshold: parsedConf,
      replace_existing: replaceExisting,
      max_frames: parsedMaxFrames,
    });
  };

  const summaryMetrics = recordedSummary?.summary;
  const hasRecordedData = recordedSummary?.has_data ?? false;
  const timeSeries = recordedSummary?.time_series ?? [];

  return (
    <>
      <div className="provenance-banner" role="note">
        <span>
          <strong>Recorded Video Pipeline (Stage 1F):</strong> Processes local MP4 files from{" "}
          <span className="mono">data/raw/</span> on CPU (<span className="mono">yolo11n.pt</span> +{" "}
          <span className="mono">IoUVehicleTracker</span>) into{" "}
          <span className="mono">hydra_traffic.db</span>.{" "}
          <strong>Strict isolation:</strong> separate from SUMO simulation and live cameras.
        </span>
        <span className="pill cyan">Recorded Non-Live Video</span>
      </div>

      <section className="grid-2" aria-label="Recorded video launcher and progress">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Process Recorded MP4 Video</h2>
              <p className="card-desc">
                CPU frame-by-frame execution (640x360; max 1 heavy HYDRA job active)
              </p>
            </div>
            <span className="pill cyan">CPU YOLO11n</span>
          </div>

          <form onSubmit={(e) => void handleSubmit(e)}>
            <div className="sim-form-row">
              <label className="sim-field" style={{ flex: "1 1 220px" }}>
                <span>MP4 File in data/raw/</span>
                <select
                  className="select-control"
                  value={selectedFile}
                  onChange={(e) => setSelectedFile(e.target.value)}
                  disabled={active || videoSubmitting || rawFiles.length === 0}
                >
                  {rawFiles.length === 0 ? (
                    <option value="">No .mp4 files in data/raw/</option>
                  ) : (
                    rawFiles.map((f) => (
                      <option key={f.filename} value={f.filename}>
                        {f.filename} ({f.file_size_mb.toFixed(2)} MB)
                        {f.already_processed ? " [Processed]" : ""}
                      </option>
                    ))
                  )}
                </select>
              </label>

              <label className="sim-field" style={{ width: 110 }}>
                <span>Frame Stride</span>
                <select
                  className="select-control"
                  value={frameStride}
                  onChange={(e) => setFrameStride(e.target.value)}
                  disabled={active || videoSubmitting}
                >
                  <option value="1">1 (All)</option>
                  <option value="2">2 (Default CPU)</option>
                  <option value="3">3 (Faster CPU)</option>
                  <option value="5">5 (Fast Scan)</option>
                  <option value="10">10 (Coarse)</option>
                </select>
              </label>

              <label className="sim-field" style={{ width: 115 }}>
                <span>Window (s)</span>
                <input
                  type="number"
                  className="input-control tabular-nums"
                  min={5}
                  max={60}
                  step={1}
                  value={windowSec}
                  onChange={(e) => setWindowSec(e.target.value)}
                  disabled={active || videoSubmitting}
                />
              </label>

              <label className="sim-field" style={{ width: 115 }}>
                <span>Confidence</span>
                <input
                  type="number"
                  className="input-control tabular-nums"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={confidence}
                  onChange={(e) => setConfidence(e.target.value)}
                  disabled={active || videoSubmitting}
                />
              </label>

              <label className="sim-field" style={{ width: 125 }}>
                <span>Max Samples</span>
                <input
                  type="number"
                  className="input-control tabular-nums"
                  placeholder="Full clip"
                  min={1}
                  max={100000}
                  step={1}
                  value={maxFramesText}
                  onChange={(e) => setMaxFramesText(e.target.value)}
                  disabled={active || videoSubmitting}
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
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  fontSize: 12.5,
                  color: "#cbd5e1",
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={replaceExisting}
                  onChange={(e) => setReplaceExisting(e.target.checked)}
                  disabled={active || videoSubmitting}
                />
                <span>Replace prior observations if re-processing</span>
              </label>

              <div style={{ display: "flex", gap: 10 }}>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={active || simulationActive || videoSubmitting || rawFiles.length === 0}
                >
                  {videoSubmitting && !active ? (
                    <Loader2 size={14} className="spin" />
                  ) : (
                    <Play size={14} />
                  )}
                  <span>
                    {simulationActive
                      ? "SUMO Busy"
                      : active
                      ? "Processing Active"
                      : "Start Processing"}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={!active || currentState === "stopping" || videoSubmitting}
                  onClick={() => void onStopVideo()}
                >
                  <Square size={14} />
                  <span>{currentState === "stopping" ? "Stopping..." : "Stop"}</span>
                </button>
              </div>
            </div>
          </form>

          {simulationActive && (
            <div className="sim-alert" role="status">
              A SUMO simulation is currently active. CPU coordination prevents simultaneous SUMO and
              YOLO runs on this 16 GB laptop.
            </div>
          )}

          {(formError || videoActionError) && (
            <div className="sim-alert" role="alert">
              {formError ?? videoActionError}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">CPU Video Processing Telemetry</h2>
              <p className="card-desc">
                {videoStatus?.filename
                  ? `${videoStatus.filename}${
                      videoStatus.session_id ? ` | ${videoStatus.session_id}` : ""
                    }`
                  : "No recorded-video job triggered during this backend session yet"}
              </p>
            </div>
            <span className={`pill ${statusPillTone(currentState)}`}>
              {active && <Loader2 size={12} className="spin" />}
              <span className="mono">{currentState.toUpperCase()}</span>
            </span>
          </div>

          <div
            className="progress-track"
            role="progressbar"
            aria-valuenow={videoStatus?.progress_pct ?? 0}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              className="progress-fill"
              style={{ width: `${videoStatus?.progress_pct ?? 0}%` }}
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
              <div style={{ color: "#64748b" }}>Sampled Frames</div>
              <strong className="tabular-nums mono">
                {videoStatus?.frames_sampled ?? 0}
                {videoStatus?.estimated_total_samples
                  ? ` / ${videoStatus.estimated_total_samples}`
                  : ""}
              </strong>
            </div>
            <div>
              <div style={{ color: "#64748b" }}>Effective FPS / Inference</div>
              <strong className="tabular-nums mono">
                {(videoStatus?.effective_processing_fps ?? 0).toFixed(2)} fps (
                {(videoStatus?.mean_inference_ms ?? 0).toFixed(0)} ms)
              </strong>
            </div>
            <div>
              <div style={{ color: "#64748b" }}>Peak RAM / Windows</div>
              <strong className="tabular-nums mono">
                {(videoStatus?.peak_rss_mb ?? 0).toFixed(0)} MB / {videoStatus?.windows_written ?? 0}
              </strong>
            </div>
          </div>

          {videoStatus?.error_message && (
            <div className="sim-alert" role="alert">
              {videoStatus.error_message}
            </div>
          )}
        </div>
      </section>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Local MP4 Files (data/raw/)</h2>
            <p className="card-desc">
              Manually curated MP4 recordings ready for offline CPU processing (no auto-downloads or
              uploads)
            </p>
          </div>
          <span className="pill muted">{rawFiles.length} file(s)</span>
        </div>

        {rawFiles.length === 0 ? (
          <EmptyState
            title="No MP4 Files Found in data/raw/"
            message="Place real recorded traffic .mp4 clips manually into data/raw/ and click Refresh. HYDRA never fabricates or auto-downloads traffic videos."
          />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Size</th>
                  <th>Resolution</th>
                  <th>FPS</th>
                  <th>Est. Duration</th>
                  <th>Status</th>
                  <th>Stored</th>
                </tr>
              </thead>
              <tbody>
                {rawFiles.map((f) => (
                  <tr key={f.filename}>
                    <td className="mono">{f.filename}</td>
                    <td className="tabular-nums">{f.file_size_mb.toFixed(2)} MB</td>
                    <td className="tabular-nums">
                      {f.width && f.height ? `${f.width}x${f.height}` : "Unknown"}
                    </td>
                    <td className="tabular-nums">{f.fps !== null ? f.fps.toFixed(1) : "N/A"}</td>
                    <td className="tabular-nums">
                      {f.duration_sec_estimate !== null ? `${f.duration_sec_estimate.toFixed(1)}s` : "N/A"}
                    </td>
                    <td>
                      <span className={`pill ${f.readable ? "emerald" : "red"}`}>
                        {f.readable ? "Readable" : "Unreadable"}
                      </span>
                    </td>
                    <td>
                      <span className={`pill ${f.already_processed ? "cyan" : "muted"}`}>
                        {f.already_processed ? "Processed" : "New"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <section className="kpi-grid" aria-label="Recorded video metrics summary">
        <StatCard
          label="Recorded Vehicles Counted"
          value={hasRecordedData && summaryMetrics ? summaryMetrics.total_counted_vehicles.toLocaleString() : "0"}
          subtitle={
            hasRecordedData && summaryMetrics
              ? `Across ${summaryMetrics.session_count} recorded session(s)`
              : "No recorded observations in hydra_traffic.db"
          }
          icon={<Car size={16} />}
          accent="cyan"
        />
        <StatCard
          label="Mean Recorded Flow"
          value={
            hasRecordedData && summaryMetrics
              ? `${summaryMetrics.mean_flow_rate_per_min.toFixed(1)} veh/min`
              : "N/A"
          }
          subtitle={
            hasRecordedData && summaryMetrics
              ? `Peak ${summaryMetrics.max_flow_rate_per_min.toFixed(1)} veh/min`
              : "Awaiting recorded MP4 processing"
          }
          icon={<Film size={16} />}
          accent="violet"
        />
        <StatCard
          label="Physical Speed (m/s)"
          value="N/A"
          subtitle="Unavailable — uncalibrated monocular video"
          icon={<Gauge size={16} />}
          accent="amber"
        />
        <StatCard
          label="Auto-Rickshaw Detection"
          value="Unsupported"
          subtitle="COCO YOLO11n leaves auto_rickshaw = NULL"
          icon={<AlertTriangle size={16} />}
          accent="amber"
        />
      </section>

      <section className="grid-2" aria-label="Recorded video analytics charts">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recorded Flow &amp; Density Proxy</h2>
              <p className="card-desc">
                Strictly isolated from SUMO simulation telemetry ({recordedSummary?.session_filter ? `session ${recordedSummary.session_filter}` : "all recorded sessions"})
              </p>
            </div>
            <span className="pill cyan">Recorded Video</span>
          </div>
          <RecordedFlowChart data={timeSeries} />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Detected Vehicle Classes (COCO)</h2>
              <p className="card-desc">Cars, motorcycles, buses, trucks only (no auto-rickshaw class)</p>
            </div>
            <span className="pill muted">
              <Cpu size={12} /> YOLO11n
            </span>
          </div>
          <RecordedVehicleTypeChart totals={summaryMetrics?.vehicle_type_totals} />
        </div>
      </section>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Recorded Congestion Distribution</h2>
            <p className="card-desc">
              Rule-based image-ROI density thresholds (not physical road vehicles/km)
            </p>
          </div>
          <span className="pill muted">{summaryMetrics?.observation_count ?? 0} windows</span>
        </div>
        <CongestionDistributionChart counts={summaryMetrics?.congestion_distribution} />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Recorded Processing Sessions (hydra_traffic.db)</h2>
            <p className="card-desc">Select a session to inspect stored window observations</p>
          </div>
          <span className="pill muted">{recordedSessions.length} session(s)</span>
        </div>

        {recordedSessions.length === 0 ? (
          <EmptyState
            title="No Recorded Sessions Stored"
            message="No recorded_dataset sessions exist in hydra_traffic.db yet."
          />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Session ID</th>
                  <th>File</th>
                  <th>Status</th>
                  <th>Windows</th>
                  <th>Vehicles</th>
                  <th>Started (UTC)</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {recordedSessions.map((sess) => {
                  const selected = sess.session_id === selectedSessionId;
                  return (
                    <tr
                      key={sess.session_id}
                      className={selected ? "selected-row" : undefined}
                      onClick={() => onSelectSession(sess.session_id)}
                      style={{ cursor: "pointer" }}
                    >
                      <td className="mono">{sess.session_id}</td>
                      <td className="mono">{sess.filename ?? sess.source_id}</td>
                      <td>
                        <span
                          className={`pill ${
                            sess.status === "completed"
                              ? "emerald"
                              : sess.status === "active"
                              ? "cyan"
                              : "amber"
                          }`}
                        >
                          {sess.status}
                        </span>
                      </td>
                      <td className="tabular-nums">{sess.observation_count}</td>
                      <td className="tabular-nums">{sess.total_counted_vehicles}</td>
                      <td className="mono">{sess.started_at.slice(0, 19).replace("T", " ")}</td>
                      <td>
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "5px 10px", fontSize: 12 }}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectSession(sess.session_id);
                          }}
                        >
                          <Eye size={13} />
                          <span>{selected ? "Inspecting" : "View"}</span>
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
              <h2 className="card-title">Recorded Session Window Observations</h2>
              <p className="card-desc">
                Session <span className="mono">{selectedSessionId}</span> — speed unavailable;{" "}
                auto-rickshaw stored as NULL
              </p>
            </div>
            <span className="pill cyan">
              {sessionDetail?.returned_count ?? 0} / {sessionDetail?.total_observations ?? 0} rows
            </span>
          </div>

          {loadingDetail ? (
            <LoadingState message={`Loading observations for ${selectedSessionId}...`} />
          ) : !sessionDetail || sessionDetail.observations.length === 0 ? (
            <EmptyState
              title="No Window Observations Recorded"
              message="This session contains zero completed observation windows."
            />
          ) : (
            <div className="table-wrap" style={{ maxHeight: 340, overflowY: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Video Time</th>
                    <th>New Vehicles</th>
                    <th>Flow (veh/m)</th>
                    <th>Cars</th>
                    <th>2-Wheelers</th>
                    <th>Buses</th>
                    <th>Trucks</th>
                    <th>Auto-Rickshaw</th>
                    <th>Density Proxy</th>
                    <th>Congestion</th>
                  </tr>
                </thead>
                <tbody>
                  {sessionDetail.observations.map((obs) => (
                    <tr key={obs.id}>
                      <td className="mono tabular-nums">{obs.video_timestamp_sec.toFixed(1)}s</td>
                      <td className="tabular-nums">{obs.total_vehicles}</td>
                      <td className="tabular-nums">{obs.flow_rate_per_min.toFixed(1)}</td>
                      <td className="tabular-nums">{obs.car_count}</td>
                      <td className="tabular-nums">{obs.two_wheeler_count}</td>
                      <td className="tabular-nums">{obs.bus_count}</td>
                      <td className="tabular-nums">{obs.truck_count}</td>
                      <td className="mono">
                        {obs.auto_rickshaw_count === null ? "N/A" : obs.auto_rickshaw_count}
                      </td>
                      <td className="tabular-nums">{obs.density_score.toFixed(2)}</td>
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
          )}
        </div>
      )}
    </>
  );
}
