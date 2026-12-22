import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  Film,
  LayoutDashboard,
  Network,
  Radio,
} from "lucide-react";
import type { DashboardSection, HealthResponse } from "../types/api";

interface SidebarProps {
  activeSection: DashboardSection;
  onSelect: (section: DashboardSection) => void;
  health: HealthResponse | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: DashboardSection;
  label: string;
  icon: ReactNode;
}> = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard size={17} /> },
  { id: "analytics", label: "Traffic Analytics", icon: <BarChart3 size={17} /> },
  { id: "simulations", label: "Simulation Center", icon: <Network size={17} /> },
  { id: "videos", label: "Recorded Video", icon: <Film size={17} /> },
  { id: "prediction", label: "Prediction Center", icon: <Cpu size={17} /> },
  { id: "sources", label: "Data Sources", icon: <Database size={17} /> },
];

export function Sidebar({
  activeSection,
  onSelect,
  health,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const simAvailable = health?.databases.simulation_db.readable ?? false;

  return (
    <aside className={`sidebar ${mobileOpen ? "open" : ""}`} aria-label="Main navigation">
      <div>
        <div className="brand-block">
          <div className="brand-mark" aria-hidden="true">
            <Activity size={20} />
          </div>
          <div>
            <div className="brand-title">HYDRA TRAFFIC AI</div>
            <div className="brand-sub">Stage 1F Telemetry Console</div>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-btn ${activeSection === item.id ? "active" : ""}`}
              onClick={() => {
                onSelect(item.id);
                onCloseMobile();
              }}
              aria-current={activeSection === item.id ? "page" : undefined}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>

      <div className="sidebar-footer">
        <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
          <Radio size={14} color={simAvailable ? "#10b981" : "#f59e0b"} />
          <span>
            API Mode: <strong style={{ color: "#e2e8f0" }}>Read-Only</strong>
          </span>
        </div>
        <div>
          Version: <span className="mono">{health?.app_version ?? "0.1.0-stage1f"}</span>
        </div>
        <div>CPU-Only Architecture (No GPU)</div>
      </div>
    </aside>
  );
}
