import { useCallback, useEffect, useRef, useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { ErrorState, LoadingState } from "./components/States";
import { TopHeader } from "./components/TopHeader";
import { hydraApi } from "./services/apiClient";
import type {
  DashboardSection,
  HealthResponse,
  OverviewResponse,
  RawVideoFileInfo,
  RecordedSessionObservationsResponse,
  RecordedSessionSummary,
  RecordedTrafficSummaryResponse,
  SessionObservationsResponse,
  SimulationJobStatusResponse,
  SimulationScenarioInfo,
  SimulationSessionSummary,
  SimulationStartPayload,
  TrafficSummaryResponse,
  VideoJobStatusResponse,
  VideoProcessStartPayload,
} from "./types/api";
import { AnalyticsView } from "./views/AnalyticsView";
import { DataSourcesView } from "./views/DataSourcesView";
import { OverviewView } from "./views/OverviewView";
import { PredictionCenterView } from "./views/PredictionCenterView";
import { RecordedVideoView } from "./views/RecordedVideoView";
import { SimulationCenterView } from "./views/SimulationCenterView";

export function App() {
  const [section, setSection] = useState<DashboardSection>("overview");
  const [mobileOpen, setMobileOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [scenarios, setScenarios] = useState<SimulationScenarioInfo[]>([]);
  const [sessions, setSessions] = useState<SimulationSessionSummary[]>([]);
  const [summary, setSummary] = useState<TrafficSummaryResponse | null>(null);
  const [simStatus, setSimStatus] = useState<SimulationJobStatusResponse | null>(null);

  const [rawFiles, setRawFiles] = useState<RawVideoFileInfo[]>([]);
  const [videoStatus, setVideoStatus] = useState<VideoJobStatusResponse | null>(null);
  const [recordedSessions, setRecordedSessions] = useState<RecordedSessionSummary[]>([]);
  const [recordedSummary, setRecordedSummary] = useState<RecordedTrafficSummaryResponse | null>(null);
  const [inspectedVideoSessionId, setInspectedVideoSessionId] = useState<string | null>(null);
  const [videoSessionDetail, setVideoSessionDetail] =
    useState<RecordedSessionObservationsResponse | null>(null);
  const [loadingVideoDetail, setLoadingVideoDetail] = useState<boolean>(false);
  const [videoSubmitting, setVideoSubmitting] = useState<boolean>(false);
  const [videoActionError, setVideoActionError] = useState<string | null>(null);

  const [selectedScenario, setSelectedScenario] = useState<string>("");
  const [selectedSessionFilter, setSelectedSessionFilter] = useState<string>("");

  const [inspectedSessionId, setInspectedSessionId] = useState<string | null>(null);
  const [sessionDetail, setSessionDetail] = useState<SessionObservationsResponse | null>(null);

  const [loadingCore, setLoadingCore] = useState<boolean>(true);
  const [loadingSummary, setLoadingSummary] = useState<boolean>(false);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [simSubmitting, setSimSubmitting] = useState<boolean>(false);
  const [simActionError, setSimActionError] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const wasSimActiveRef = useRef<boolean>(false);
  const wasVideoActiveRef = useRef<boolean>(false);

  const loadCoreData = useCallback(async (signal?: AbortSignal) => {
    setLoadingCore(true);
    setErrorMsg(null);
    try {
      const [
        healthRes,
        overviewRes,
        scenariosRes,
        sessionsRes,
        statusRes,
        filesRes,
        videoStatusRes,
        recSessionsRes,
        recSummaryRes,
      ] = await Promise.all([
        hydraApi.getHealth(signal),
        hydraApi.getOverview(signal),
        hydraApi.getScenarios(signal),
        hydraApi.getSessions(null, signal),
        hydraApi.getSimulationStatus(signal),
        hydraApi.listVideoFiles(signal),
        hydraApi.getVideoStatus(signal),
        hydraApi.getRecordedSessions(100, signal),
        hydraApi.getRecordedSummary(null, 500, signal),
      ]);
      setHealth(healthRes);
      setOverview(overviewRes);
      setScenarios(scenariosRes.scenarios);
      setSessions(sessionsRes.sessions);
      setSimStatus(statusRes);
      wasSimActiveRef.current = statusRes.active;
      setRawFiles(filesRes.files);
      setVideoStatus(videoStatusRes);
      wasVideoActiveRef.current = videoStatusRes.active;
      setRecordedSessions(recSessionsRes.sessions);
      setRecordedSummary(recSummaryRes);
      setInspectedSessionId((prev) => {
        if (prev && sessionsRes.sessions.some((s) => s.session_id === prev)) {
          return prev;
        }
        return sessionsRes.sessions[0]?.session_id ?? null;
      });
      setInspectedVideoSessionId((prev) => {
        if (prev && recSessionsRes.sessions.some((s) => s.session_id === prev)) {
          return prev;
        }
        return recSessionsRes.sessions[0]?.session_id ?? null;
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setErrorMsg(err instanceof Error ? err.message : "Failed to load HYDRA dashboard telemetry.");
    } finally {
      setLoadingCore(false);
    }
  }, []);

  const loadSummary = useCallback(
    async (scenarioName: string, sessionId: string, signal?: AbortSignal) => {
      setLoadingSummary(true);
      try {
        const res = await hydraApi.getTrafficSummary(
          {
            scenarioName: scenarioName || null,
            sessionId: sessionId || null,
            limitSeries: 500,
          },
          signal
        );
        setSummary(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setErrorMsg(err instanceof Error ? err.message : "Failed to query traffic summary.");
      } finally {
        setLoadingSummary(false);
      }
    },
    []
  );

  const loadSessionDetail = useCallback(async (sessionId: string, signal?: AbortSignal) => {
    setLoadingDetail(true);
    try {
      const res = await hydraApi.getSessionObservations(sessionId, 500, signal);
      setSessionDetail(res);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to load session observations.");
      }
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  const loadVideoSessionDetail = useCallback(async (sessionId: string, signal?: AbortSignal) => {
    setLoadingVideoDetail(true);
    try {
      const res = await hydraApi.getRecordedSessionObservations(sessionId, 500, signal);
      setVideoSessionDetail(res);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setVideoActionError(
          err instanceof Error ? err.message : "Failed to load recorded session observations."
        );
      }
    } finally {
      setLoadingVideoDetail(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadCoreData(controller.signal);
    return () => controller.abort();
  }, [loadCoreData]);

  useEffect(() => {
    const controller = new AbortController();
    void loadSummary(selectedScenario, selectedSessionFilter, controller.signal);
    return () => controller.abort();
  }, [selectedScenario, selectedSessionFilter, loadSummary]);

  useEffect(() => {
    if (!inspectedSessionId) {
      setSessionDetail(null);
      return;
    }
    const controller = new AbortController();
    void loadSessionDetail(inspectedSessionId, controller.signal);
    return () => controller.abort();
  }, [inspectedSessionId, loadSessionDetail]);

  useEffect(() => {
    if (!inspectedVideoSessionId) {
      setVideoSessionDetail(null);
      return;
    }
    const controller = new AbortController();
    void loadVideoSessionDetail(inspectedVideoSessionId, controller.signal);
    return () => controller.abort();
  }, [inspectedVideoSessionId, loadVideoSessionDetail]);

  // Poll /api/simulations/status while a background SUMO run is active, and auto-refresh all views on completion
  useEffect(() => {
    if (!simStatus?.active) {
      return;
    }
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const next = await hydraApi.getSimulationStatus();
          setSimStatus(next);

          if (next.session_id) {
            setInspectedSessionId((prev) => prev ?? next.session_id);
          }

          if (wasSimActiveRef.current && !next.active) {
            wasSimActiveRef.current = false;
            await loadCoreData();
            await loadSummary(selectedScenario, selectedSessionFilter);
            if (next.session_id) {
              setInspectedSessionId(next.session_id);
              await loadSessionDetail(next.session_id);
            }
          } else {
            wasSimActiveRef.current = next.active;
            if (next.session_id && inspectedSessionId === next.session_id && next.windows_written > 0) {
              const res = await hydraApi.getSessionObservations(next.session_id, 500);
              setSessionDetail(res);
            }
          }
        } catch (err) {
          if (!(err instanceof DOMException && err.name === "AbortError")) {
            setSimActionError(
              err instanceof Error ? err.message : "Failed to poll simulation status."
            );
          }
        }
      })();
    }, 1500);

    return () => window.clearInterval(timer);
  }, [
    simStatus?.active,
    inspectedSessionId,
    loadCoreData,
    loadSessionDetail,
    loadSummary,
    selectedScenario,
    selectedSessionFilter,
  ]);

  // Poll /api/videos/status while recorded-video CPU processing is active
  useEffect(() => {
    if (!videoStatus?.active) {
      return;
    }
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const next = await hydraApi.getVideoStatus();
          setVideoStatus(next);

          if (next.session_id) {
            setInspectedVideoSessionId((prev) => prev ?? next.session_id);
          }

          if (wasVideoActiveRef.current && !next.active) {
            wasVideoActiveRef.current = false;
            await loadCoreData();
            if (next.session_id) {
              setInspectedVideoSessionId(next.session_id);
              await loadVideoSessionDetail(next.session_id);
            }
          } else {
            wasVideoActiveRef.current = next.active;
            if (
              next.session_id &&
              inspectedVideoSessionId === next.session_id &&
              next.windows_written > 0
            ) {
              const res = await hydraApi.getRecordedSessionObservations(next.session_id, 500);
              setVideoSessionDetail(res);
            }
          }
        } catch (err) {
          if (!(err instanceof DOMException && err.name === "AbortError")) {
            setVideoActionError(
              err instanceof Error ? err.message : "Failed to poll video processing status."
            );
          }
        }
      })();
    }, 1500);

    return () => window.clearInterval(timer);
  }, [videoStatus?.active, inspectedVideoSessionId, loadCoreData, loadVideoSessionDetail]);

  const handleRefresh = () => {
    void loadCoreData();
    void loadSummary(selectedScenario, selectedSessionFilter);
    if (inspectedSessionId) {
      void loadSessionDetail(inspectedSessionId);
    }
    if (inspectedVideoSessionId) {
      void loadVideoSessionDetail(inspectedVideoSessionId);
    }
  };

  const handleStartSimulation = async (payload: SimulationStartPayload) => {
    setSimSubmitting(true);
    setSimActionError(null);
    try {
      const started = await hydraApi.startSimulation(payload);
      setSimStatus(started);
      wasSimActiveRef.current = started.active;
      await loadCoreData();
      if (started.session_id) {
        setInspectedSessionId(started.session_id);
      }
      if (!started.active) {
        await loadSummary(selectedScenario, selectedSessionFilter);
      }
    } catch (err) {
      setSimActionError(err instanceof Error ? err.message : "Failed to start simulation.");
    } finally {
      setSimSubmitting(false);
    }
  };

  const handleStopSimulation = async () => {
    setSimSubmitting(true);
    setSimActionError(null);
    try {
      const stopping = await hydraApi.stopSimulation();
      setSimStatus(stopping);
      wasSimActiveRef.current = stopping.active;
    } catch (err) {
      setSimActionError(err instanceof Error ? err.message : "Failed to stop simulation.");
    } finally {
      setSimSubmitting(false);
    }
  };

  const handleStartVideo = async (payload: VideoProcessStartPayload) => {
    setVideoSubmitting(true);
    setVideoActionError(null);
    try {
      const started = await hydraApi.startVideoProcessing(payload);
      setVideoStatus(started);
      wasVideoActiveRef.current = started.active;
      await loadCoreData();
      if (started.session_id) {
        setInspectedVideoSessionId(started.session_id);
      }
    } catch (err) {
      setVideoActionError(
        err instanceof Error ? err.message : "Failed to start recorded-video processing."
      );
    } finally {
      setVideoSubmitting(false);
    }
  };

  const handleStopVideo = async () => {
    setVideoSubmitting(true);
    setVideoActionError(null);
    try {
      const stopping = await hydraApi.stopVideoProcessing();
      setVideoStatus(stopping);
      wasVideoActiveRef.current = stopping.active;
    } catch (err) {
      setVideoActionError(
        err instanceof Error ? err.message : "Failed to stop recorded-video processing."
      );
    } finally {
      setVideoSubmitting(false);
    }
  };

  const handleScenarioFilterChange = (scenario: string) => {
    setSelectedScenario(scenario);
    setSelectedSessionFilter("");
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeSection={section}
        onSelect={setSection}
        health={health}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="main-column">
        <TopHeader
          activeSection={section}
          health={health}
          overview={overview}
          loading={loadingCore || loadingSummary}
          onRefresh={handleRefresh}
          onOpenMobileMenu={() => setMobileOpen((prev) => !prev)}
        />

        <main className="content-body">
          {errorMsg ? (
            <ErrorState message={errorMsg} onRetry={handleRefresh} />
          ) : loadingCore && !overview ? (
            <LoadingState message="Connecting to HYDRA FastAPI backend..." />
          ) : (
            <>
              {section === "overview" && overview && (
                <OverviewView overview={overview} summary={summary} />
              )}
              {section === "analytics" && (
                <AnalyticsView
                  scenarios={scenarios.map((s) => s.scenario_name)}
                  sessions={sessions}
                  selectedScenario={selectedScenario}
                  selectedSessionId={selectedSessionFilter}
                  onScenarioChange={handleScenarioFilterChange}
                  onSessionChange={setSelectedSessionFilter}
                  summary={summary}
                  loading={loadingSummary}
                />
              )}
              {section === "simulations" && (
                <SimulationCenterView
                  scenarios={scenarios}
                  sessions={sessions}
                  selectedSessionId={inspectedSessionId}
                  onSelectSession={setInspectedSessionId}
                  sessionDetail={sessionDetail}
                  loadingDetail={loadingDetail}
                  simStatus={simStatus}
                  videoActive={videoStatus?.active ?? false}
                  simSubmitting={simSubmitting}
                  simActionError={simActionError}
                  onStartSimulation={handleStartSimulation}
                  onStopSimulation={handleStopSimulation}
                />
              )}
              {section === "videos" && (
                <RecordedVideoView
                  rawFiles={rawFiles}
                  videoStatus={videoStatus}
                  simulationActive={simStatus?.active ?? false}
                  recordedSessions={recordedSessions}
                  selectedSessionId={inspectedVideoSessionId}
                  onSelectSession={setInspectedVideoSessionId}
                  sessionDetail={videoSessionDetail}
                  recordedSummary={recordedSummary}
                  loadingDetail={loadingVideoDetail}
                  videoSubmitting={videoSubmitting}
                  videoActionError={videoActionError}
                  onStartVideo={handleStartVideo}
                  onStopVideo={handleStopVideo}
                />
              )}
              {section === "prediction" && (
                <PredictionCenterView health={health} overview={overview} />
              )}
              {section === "sources" && overview && <DataSourcesView overview={overview} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
