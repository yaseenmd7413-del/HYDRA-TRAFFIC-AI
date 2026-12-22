import { Menu, RefreshCw, ShieldAlert } from "lucide-react";
import type { DashboardSection, HealthResponse, OverviewResponse } from "../types/api";

interface TopHeaderProps {
  activeSection: DashboardSection;
  health: HealthResponse | null;
  overview: OverviewResponse | null;
  loading: boolean;
  onRefresh: () => void;
  onOpenMobileMenu: () => void;
}

const SECTION_TITLES: Record<DashboardSection, { title: string; subtitle: string }> = {
  overview: {
    title: "System Overview",
    subtitle: "Virtual traffic monitoring baseline and active telemetry provenance",
  },
  analytics: {
    title: "Traffic Analytics",
    subtitle: "Time-series vehicle flow, speed, halting proxy, and congestion distribution",
  },
  simulations: {
    title: "SUMO Simulation Center",
    subtitle: "Launch and inspect virtual Indian 4-way intersection sessions",
  },
  videos: {
    title: "Recorded Traffic Video",
    subtitle: "CPU YOLO11n detection, IoU tracking & analytics isolated in hydra_traffic.db",
  },
  prediction: {
    title: "Prediction Center",
    subtitle: "Model artifact readiness, data-sufficiency gates, and forecasting status",
  },
  sources: {
    title: "Data Sources & Provenance",
    subtitle: "Explicit separation of simulated, recorded-video, and live-camera pipelines",
  },
};

export function TopHeader({
  activeSection,
  health,
  overview,
  loading,
  onRefresh,
  onOpenMobileMenu,
}: TopHeaderProps) {
  const meta = SECTION_TITLES[activeSection];
  const hasLive = (overview?.total_live_observations ?? 0) > 0;
  const hasSim = (overview?.total_simulation_observations ?? 0) > 0;
  const hasRecorded = (overview?.total_recorded_observations ?? 0) > 0;

  return (
    <header className="top-header">
      <div className="header-left">
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
        >
          <Menu size={18} />
        </button>
        <div>
          <h1 className="header-title">{meta.title}</h1>
          <p className="header-subtitle">{meta.subtitle}</p>
        </div>
      </div>

      <div className="header-right">
        {hasLive ? (
          <span className="pill emerald">LIVE CAMERA ACTIVE</span>
        ) : activeSection === "videos" ? (
          <span className="pill cyan">RECORDED VIDEO PIPELINE (NON-LIVE)</span>
        ) : hasSim ? (
          <span className="pill amber">
            <ShieldAlert size={13} />
            SUMO SIMULATED DATA (NON-LIVE)
          </span>
        ) : hasRecorded ? (
          <span className="pill cyan">RECORDED VIDEO STORED (NON-LIVE)</span>
        ) : (
          <span className="pill muted">NO ACTIVE TELEMETRY</span>
        )}

        <span className={`pill ${health?.status === "ok" ? "cyan" : "red"}`}>
          Backend: {health?.status === "ok" ? "Connected" : "Checking"}
        </span>

        <button
          type="button"
          className="btn"
          onClick={onRefresh}
          disabled={loading}
          aria-label="Refresh telemetry data"
        >
          <RefreshCw size={14} className={loading ? "spin" : ""} />
          <span>{loading ? "Refreshing..." : "Refresh"}</span>
        </button>
      </div>
    </header>
  );
}
