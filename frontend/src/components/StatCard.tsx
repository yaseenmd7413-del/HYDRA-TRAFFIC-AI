import type { ReactNode } from "react";

interface StatCardProps {
  label: string;
  value: string | number;
  subtitle: string;
  icon: ReactNode;
  accent?: "cyan" | "emerald" | "amber" | "violet";
}

const ICON_COLORS: Record<NonNullable<StatCardProps["accent"]>, string> = {
  cyan: "#06b6d4",
  emerald: "#10b981",
  amber: "#f59e0b",
  violet: "#8b5cf6",
};

export function StatCard({ label, value, subtitle, icon, accent = "cyan" }: StatCardProps) {
  return (
    <div className="card stat-card">
      <div className="stat-top">
        <span>{label}</span>
        <span className="stat-icon" style={{ color: ICON_COLORS[accent] }} aria-hidden="true">
          {icon}
        </span>
      </div>
      <div className="stat-value tabular-nums">{value}</div>
      <div className="stat-sub">{subtitle}</div>
    </div>
  );
}
