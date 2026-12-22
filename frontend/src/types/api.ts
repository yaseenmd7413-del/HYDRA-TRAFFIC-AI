export interface DatabaseStatusItem {
  available: boolean;
  readable: boolean;
  session_count: number;
  observation_count: number;
}

export interface RealDatabaseStatusItem {
  available: boolean;
  readable: boolean;
  session_count: number;
  recorded_observation_count: number;
  live_observation_count: number;
}

export interface ExperimentDatabasesStatus {
  window_experiment_available: boolean;
  dual_timescale_available: boolean;
  included_in_main_analytics: boolean;
}

export interface PredictionArtifactsStatus {
  model_available: boolean;
  metadata_available: boolean;
}

export interface HealthResponse {
  app_name: string;
  app_version: string;
  status: string;
  mode: string;
  databases: {
    simulation_db: DatabaseStatusItem;
    real_traffic_db: RealDatabaseStatusItem;
    experiment_dbs: ExperimentDatabasesStatus;
  };
  prediction_artifacts: PredictionArtifactsStatus;
}

export interface DataSourceInfo {
  source_key: "sumo_simulation" | "recorded_dataset" | "live_camera" | string;
  label: string;
  source_type: string;
  available: boolean;
  is_live: boolean;
  is_simulated: boolean;
  session_count: number;
  observation_count: number;
  status_note: string;
}

export interface LatestObservationRef {
  available: boolean;
  source_type: string | null;
  is_live: boolean | null;
  is_simulated: boolean | null;
  session_id: string | null;
  scenario_name: string | null;
  sim_timestamp_sec: number | null;
  video_timestamp_sec: number | null;
  processing_timestamp: string | null;
}

export interface CongestionCounts {
  low: number;
  medium: number;
  high: number;
}

export interface VehicleTypeTotals {
  car: number;
  motorcycle: number;
  auto_rickshaw: number;
  bus: number;
  truck: number;
  other: number;
}

export interface TrafficSummaryMetrics {
  session_count: number;
  observation_count: number;
  total_counted_vehicles: number;
  mean_flow_rate_per_min: number;
  max_flow_rate_per_min: number;
  mean_active_vehicles: number;
  mean_speed_mps: number;
  min_speed_mps: number;
  max_speed_mps: number;
  mean_halting_vehicles: number;
  mean_pcu_load: number;
  mean_density_score: number;
  mean_queue_estimate: number;
  vehicle_type_totals: VehicleTypeTotals;
  congestion_distribution: CongestionCounts;
}

export interface OverviewResponse {
  data_sources: DataSourceInfo[];
  total_simulation_sessions: number;
  total_simulation_observations: number;
  total_recorded_observations: number;
  total_live_observations: number;
  latest_observation: LatestObservationRef;
  available_scenarios: string[];
  data_source_availability: Record<string, boolean>;
  simulation_overview_metrics: TrafficSummaryMetrics | null;
  prediction_artifacts: PredictionArtifactsStatus;
  prediction_status_note: string;
  experiment_dbs: ExperimentDatabasesStatus;
}

export interface SimulationScenarioInfo {
  scenario_name: string;
  description: string;
  target_vehicles_per_hour: number;
  default_duration_sec: number;
  monitored_edges: string[];
  session_count: number;
  observation_count: number;
  is_simulated: boolean;
  is_live: boolean;
}

export interface ScenariosResponse {
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
  scenarios: SimulationScenarioInfo[];
}

export interface SimulationSessionSummary {
  session_id: string;
  source_id: string;
  source_type: string;
  scenario_name: string;
  is_live: boolean;
  is_simulated: boolean;
  step_length_sec: number;
  window_duration_sec: number;
  started_at: string;
  ended_at: string | null;
  status: string;
  notes: string | null;
  observation_count: number;
  min_sim_timestamp_sec: number | null;
  max_sim_timestamp_sec: number | null;
}

export interface SessionsResponse {
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
  total_sessions: number;
  sessions: SimulationSessionSummary[];
}

export interface SimulationObservationItem {
  id: number;
  session_id: string;
  source_id: string;
  source_type: string;
  video_id: string | null;
  is_live: boolean;
  is_simulated: boolean;
  sim_timestamp_sec: number;
  processing_timestamp: string;
  total_vehicles: number;
  car_count: number;
  two_wheeler_count: number;
  auto_rickshaw_count: number;
  bus_count: number;
  truck_count: number;
  other_count: number;
  mean_active_vehicles: number;
  mean_speed_mps: number;
  halting_vehicles: number;
  pcu_load: number;
  flow_rate_per_min: number;
  density_score: number;
  queue_estimate: number;
  congestion_level: string;
  roi_id: string | null;
}

export interface SessionObservationsResponse {
  session: SimulationSessionSummary;
  total_observations: number;
  returned_count: number;
  offset: number;
  limit: number;
  observations: SimulationObservationItem[];
}

export interface TrafficTimeSeriesPoint {
  session_id: string;
  scenario_name: string;
  sim_timestamp_sec: number;
  flow_rate_per_min: number;
  mean_active_vehicles: number;
  mean_speed_mps: number;
  halting_vehicles: number;
  pcu_load: number;
  density_score: number;
  queue_estimate: number;
  congestion_level: string;
}

export interface ScenarioTrafficBreakdown {
  scenario_name: string;
  session_count: number;
  observation_count: number;
  total_counted_vehicles: number;
  mean_flow_rate_per_min: number;
  mean_speed_mps: number;
  mean_halting_vehicles: number;
  congestion_distribution: CongestionCounts;
}

export interface TrafficSummaryResponse {
  source_type: string;
  source_label: string;
  is_simulated: boolean;
  is_live: boolean;
  has_data: boolean;
  scenario_filter: string | null;
  session_filter: string | null;
  summary: TrafficSummaryMetrics;
  scenario_breakdown: ScenarioTrafficBreakdown[];
  time_series: TrafficTimeSeriesPoint[];
}

export type SimulationJobState =
  | "idle"
  | "starting"
  | "running"
  | "stopping"
  | "completed"
  | "stopped"
  | "failed";

export interface SimulationStartPayload {
  scenario_name: string;
  duration_sec: number;
  seed?: number | null;
}

export interface SimulationJobStatusResponse {
  state: SimulationJobState;
  active: boolean;
  session_id: string | null;
  scenario_name: string | null;
  duration_sec: number | null;
  seed: number | null;
  elapsed_sim_sec: number;
  windows_written: number;
  progress_pct: number;
  started_at: string | null;
  ended_at: string | null;
  error_message: string | null;
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
}

export type DashboardSection =
  | "overview"
  | "analytics"
  | "simulations"
  | "videos"
  | "prediction"
  | "sources";

export interface RawVideoFileInfo {
  filename: string;
  file_size_mb: number;
  video_id: string | null;
  fps: number | null;
  frame_count: number | null;
  duration_sec_estimate: number | null;
  width: number | null;
  height: number | null;
  readable: boolean;
  already_processed: boolean;
  status_note: string | null;
}

export interface RawVideoFilesResponse {
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
  allowed_extensions: string[];
  total_files: number;
  files: RawVideoFileInfo[];
}

export interface VideoProcessStartPayload {
  filename: string;
  frame_stride: number;
  window_duration_sec: number;
  confidence_threshold: number;
  replace_existing: boolean;
  max_frames?: number | null;
}

export type VideoJobState =
  | "idle"
  | "starting"
  | "running"
  | "stopping"
  | "completed"
  | "stopped"
  | "failed";

export interface VideoJobStatusResponse {
  state: VideoJobState;
  active: boolean;
  filename: string | null;
  session_id: string | null;
  video_id: string | null;
  frame_stride: number;
  window_duration_sec: number;
  confidence_threshold: number;
  replace_existing: boolean;
  max_frames: number | null;
  frames_sampled: number;
  estimated_total_samples: number | null;
  elapsed_video_sec: number;
  windows_written: number;
  total_counted_vehicles: number;
  progress_pct: number | null;
  effective_processing_fps: number;
  mean_inference_ms: number;
  peak_rss_mb: number;
  started_at: string | null;
  ended_at: string | null;
  error_message: string | null;
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
  speed_available: boolean;
  auto_rickshaw_supported: boolean;
  limitations: string;
}

export interface RecordedSessionSummary {
  session_id: string;
  source_id: string;
  source_type: string;
  video_id: string | null;
  filename: string | null;
  is_live: boolean;
  is_simulated: boolean;
  started_at: string;
  ended_at: string | null;
  status: string;
  notes: string | null;
  observation_count: number;
  total_counted_vehicles: number;
  min_video_timestamp_sec: number | null;
  max_video_timestamp_sec: number | null;
}

export interface RecordedSessionsResponse {
  source_type: string;
  is_simulated: boolean;
  is_live: boolean;
  total_sessions: number;
  sessions: RecordedSessionSummary[];
}

export interface RecordedObservationItem {
  id: number;
  session_id: string;
  source_id: string;
  source_type: string;
  video_id: string | null;
  is_live: boolean;
  is_simulated: boolean;
  video_timestamp_sec: number;
  processing_timestamp: string;
  total_vehicles: number;
  car_count: number;
  two_wheeler_count: number;
  bus_count: number;
  truck_count: number;
  auto_rickshaw_count: number | null;
  pcu_load: number;
  flow_rate_per_min: number;
  density_score: number;
  queue_estimate: number | null;
  congestion_level: string;
  roi_id: string | null;
}

export interface RecordedSessionObservationsResponse {
  session: RecordedSessionSummary;
  total_observations: number;
  returned_count: number;
  offset: number;
  limit: number;
  speed_available: boolean;
  auto_rickshaw_supported: boolean;
  limitations: string;
  observations: RecordedObservationItem[];
}

export interface RecordedVehicleTypeTotals {
  car: number;
  motorcycle: number;
  bus: number;
  truck: number;
  auto_rickshaw: number | null;
}

export interface RecordedTimeSeriesPoint {
  session_id: string;
  video_id: string | null;
  video_timestamp_sec: number;
  flow_rate_per_min: number;
  total_vehicles: number;
  pcu_load: number;
  density_score: number;
  queue_estimate: number | null;
  congestion_level: string;
}

export interface RecordedSummaryMetrics {
  session_count: number;
  observation_count: number;
  total_counted_vehicles: number;
  mean_flow_rate_per_min: number;
  max_flow_rate_per_min: number;
  mean_pcu_load: number;
  mean_density_score: number;
  mean_queue_estimate: number | null;
  vehicle_type_totals: RecordedVehicleTypeTotals;
  congestion_distribution: CongestionCounts;
}

export interface RecordedTrafficSummaryResponse {
  source_type: string;
  source_label: string;
  is_simulated: boolean;
  is_live: boolean;
  has_data: boolean;
  session_filter: string | null;
  speed_available: boolean;
  auto_rickshaw_supported: boolean;
  limitations: string;
  summary: RecordedSummaryMetrics;
  time_series: RecordedTimeSeriesPoint[];
}
