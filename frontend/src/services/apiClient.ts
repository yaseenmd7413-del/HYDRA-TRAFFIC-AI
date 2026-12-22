import type {
  HealthResponse,
  OverviewResponse,
  RawVideoFilesResponse,
  RecordedSessionObservationsResponse,
  RecordedSessionsResponse,
  RecordedTrafficSummaryResponse,
  ScenariosResponse,
  SessionObservationsResponse,
  SessionsResponse,
  SimulationJobStatusResponse,
  SimulationStartPayload,
  TrafficSummaryResponse,
  VideoJobStatusResponse,
  VideoProcessStartPayload,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiClientError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

async function fetchJson<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiClientError(
      "Unable to reach the HYDRA FastAPI backend. Ensure Uvicorn is running on port 8000."
    );
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) {
        detail = body.detail;
      }
    } catch {
      // Ignore parse failures on error responses
    }
    throw new ApiClientError(detail, response.status);
  }

  return (await response.json()) as T;
}

export const hydraApi = {
  getHealth: (signal?: AbortSignal) => fetchJson<HealthResponse>("/api/health", { signal }),

  getOverview: (signal?: AbortSignal) => fetchJson<OverviewResponse>("/api/overview", { signal }),

  getScenarios: (signal?: AbortSignal) =>
    fetchJson<ScenariosResponse>("/api/simulations/scenarios", { signal }),

  getSessions: (scenarioName?: string | null, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    if (scenarioName) {
      params.set("scenario_name", scenarioName);
    }
    const qs = params.toString();
    return fetchJson<SessionsResponse>(`/api/simulations/sessions${qs ? `?${qs}` : ""}`, {
      signal,
    });
  },

  getSimulationStatus: (signal?: AbortSignal) =>
    fetchJson<SimulationJobStatusResponse>("/api/simulations/status", { signal }),

  startSimulation: (payload: SimulationStartPayload, signal?: AbortSignal) =>
    fetchJson<SimulationJobStatusResponse>("/api/simulations/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    }),

  stopSimulation: (signal?: AbortSignal) =>
    fetchJson<SimulationJobStatusResponse>("/api/simulations/stop", {
      method: "POST",
      signal,
    }),

  getSessionObservations: (sessionId: string, limit = 500, signal?: AbortSignal) =>
    fetchJson<SessionObservationsResponse>(
      `/api/simulations/sessions/${encodeURIComponent(sessionId)}/observations?limit=${limit}`,
      { signal }
    ),

  getTrafficSummary: (
    opts?: { scenarioName?: string | null; sessionId?: string | null; limitSeries?: number },
    signal?: AbortSignal
  ) => {
    const params = new URLSearchParams();
    if (opts?.scenarioName) {
      params.set("scenario_name", opts.scenarioName);
    }
    if (opts?.sessionId) {
      params.set("session_id", opts.sessionId);
    }
    if (opts?.limitSeries) {
      params.set("limit_series", String(opts.limitSeries));
    }
    const qs = params.toString();
    return fetchJson<TrafficSummaryResponse>(`/api/traffic/summary${qs ? `?${qs}` : ""}`, {
      signal,
    });
  },

  listVideoFiles: (signal?: AbortSignal) =>
    fetchJson<RawVideoFilesResponse>("/api/videos/files", { signal }),

  getVideoStatus: (signal?: AbortSignal) =>
    fetchJson<VideoJobStatusResponse>("/api/videos/status", { signal }),

  startVideoProcessing: (payload: VideoProcessStartPayload, signal?: AbortSignal) =>
    fetchJson<VideoJobStatusResponse>("/api/videos/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    }),

  stopVideoProcessing: (signal?: AbortSignal) =>
    fetchJson<VideoJobStatusResponse>("/api/videos/stop", {
      method: "POST",
      signal,
    }),

  getRecordedSessions: (limit = 100, signal?: AbortSignal) =>
    fetchJson<RecordedSessionsResponse>(`/api/videos/sessions?limit=${limit}`, { signal }),

  getRecordedSessionObservations: (sessionId: string, limit = 500, signal?: AbortSignal) =>
    fetchJson<RecordedSessionObservationsResponse>(
      `/api/videos/sessions/${encodeURIComponent(sessionId)}/observations?limit=${limit}`,
      { signal }
    ),

  getRecordedSummary: (sessionId?: string | null, limitSeries = 500, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    if (sessionId) {
      params.set("session_id", sessionId);
    }
    params.set("limit_series", String(limitSeries));
    return fetchJson<RecordedTrafficSummaryResponse>(`/api/videos/summary?${params.toString()}`, {
      signal,
    });
  },
};
