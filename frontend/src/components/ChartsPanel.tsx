import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  CongestionCounts,
  RecordedTimeSeriesPoint,
  RecordedVehicleTypeTotals,
  TrafficTimeSeriesPoint,
  VehicleTypeTotals,
} from "../types/api";
import { EmptyState } from "./States";

const TOOLTIP_STYLE = {
  backgroundColor: "#0d1420",
  border: "1px solid rgba(148, 163, 184, 0.25)",
  borderRadius: "8px",
  color: "#f1f5f9",
  fontSize: "12px",
};

export function FlowOverTimeChart({ data }: { data: TrafficTimeSeriesPoint[] }) {
  if (data.length === 0) {
    return (
      <EmptyState
        title="No Flow Observations"
        message="No simulation time-series observations matched the current filter."
      />
    );
  }

  const formatted = data.map((point, index) => ({
    ...point,
    label: `${Math.round(point.sim_timestamp_sec)}s`,
    index: index + 1,
  }));

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={formatted} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
          <defs>
            <linearGradient id="flowGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.35} />
              <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="label" stroke="#64748b" fontSize={11} minTickGap={22} />
          <YAxis stroke="#64748b" fontSize={11} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number, name: string) => [
              name === "flow_rate_per_min" ? `${val.toFixed(1)} veh/min` : `${val.toFixed(1)} veh`,
              name === "flow_rate_per_min" ? "Flow Rate" : "Active Vehicles",
            ]}
          />
          <Legend wrapperStyle={{ fontSize: "12px", color: "#94a3b8" }} />
          <Area
            type="monotone"
            dataKey="flow_rate_per_min"
            name="Flow Rate (veh/min)"
            stroke="#06b6d4"
            strokeWidth={2}
            fill="url(#flowGrad)"
          />
          <Line
            type="monotone"
            dataKey="mean_active_vehicles"
            name="Mean Active Vehicles"
            stroke="#8b5cf6"
            strokeWidth={1.75}
            dot={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function SpeedAndHaltingChart({ data }: { data: TrafficTimeSeriesPoint[] }) {
  if (data.length === 0) {
    return (
      <EmptyState
        title="No Speed or Halting Data"
        message="Run or select a SUMO simulation session with speed metrics to populate this chart."
      />
    );
  }

  const formatted = data.map((point) => ({
    ...point,
    label: `${Math.round(point.sim_timestamp_sec)}s`,
  }));

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={formatted} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="label" stroke="#64748b" fontSize={11} minTickGap={22} />
          <YAxis yAxisId="left" stroke="#10b981" fontSize={11} />
          <YAxis yAxisId="right" orientation="right" stroke="#f59e0b" fontSize={11} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Legend wrapperStyle={{ fontSize: "12px", color: "#94a3b8" }} />
          <Line
            yAxisId="left"
            type="monotone"
            dataKey="mean_speed_mps"
            name="Avg Speed (m/s)"
            stroke="#10b981"
            strokeWidth={2}
            dot={false}
          />
          <Bar
            yAxisId="right"
            dataKey="halting_vehicles"
            name="Mean Halting Vehicles"
            fill="rgba(245, 158, 11, 0.55)"
            radius={[3, 3, 0, 0]}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CongestionDistributionChart({
  counts,
}: {
  counts: CongestionCounts | null | undefined;
}) {
  const total = counts ? counts.low + counts.medium + counts.high : 0;
  if (!counts || total === 0) {
    return (
      <EmptyState
        title="No Congestion Observations"
        message="No congestion classification counts exist for the current selection."
      />
    );
  }

  const data = [
    { level: "Low", count: counts.low, color: "#10b981" },
    { level: "Medium", count: counts.medium, color: "#f59e0b" },
    { level: "High", count: counts.high, color: "#ef4444" },
  ];

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="level" stroke="#94a3b8" fontSize={12} />
          <YAxis stroke="#64748b" fontSize={11} allowDecimals={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [`${val} windows`, "Count"]}
          />
          <Bar dataKey="count" radius={[6, 6, 0, 0]}>
            {data.map((entry) => (
              <Cell key={entry.level} fill={entry.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function VehicleTypeDistributionChart({
  totals,
}: {
  totals: VehicleTypeTotals | null | undefined;
}) {
  const sum = totals
    ? totals.car +
      totals.motorcycle +
      totals.auto_rickshaw +
      totals.bus +
      totals.truck +
      totals.other
    : 0;
  if (!totals || sum === 0) {
    return (
      <EmptyState
        title="No Vehicle Type Counts"
        message="Vehicle classification totals are empty for this selection."
      />
    );
  }

  const data = [
    { category: "Car", count: totals.car, color: "#06b6d4" },
    { category: "Motorcycle", count: totals.motorcycle, color: "#3b82f6" },
    { category: "Auto-Rickshaw", count: totals.auto_rickshaw, color: "#f59e0b" },
    { category: "Bus", count: totals.bus, color: "#10b981" },
    { category: "Truck", count: totals.truck, color: "#8b5cf6" },
    { category: "Other", count: totals.other, color: "#64748b" },
  ];

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="category" stroke="#94a3b8" fontSize={11} />
          <YAxis stroke="#64748b" fontSize={11} allowDecimals={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(val: number) => [`${val} vehicles`, "Simulated Count"]}
          />
          <Bar dataKey="count" radius={[6, 6, 0, 0]}>
            {data.map((entry) => (
              <Cell key={entry.category} fill={entry.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RecordedFlowChart({ data }: { data: RecordedTimeSeriesPoint[] }) {
  if (data.length === 0) {
    return (
      <EmptyState
        title="No Recorded Video Observations"
        message="Process an MP4 file from data/raw/ to view recorded-video flow and density trends."
      />
    );
  }

  const formatted = data.map((point) => ({
    ...point,
    label: `${point.video_timestamp_sec.toFixed(0)}s`,
  }));

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={formatted} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="label" stroke="#64748b" fontSize={11} minTickGap={20} />
          <YAxis yAxisId="left" stroke="#06b6d4" fontSize={11} />
          <YAxis yAxisId="right" orientation="right" stroke="#8b5cf6" fontSize={11} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Legend wrapperStyle={{ fontSize: "12px", color: "#94a3b8" }} />
          <Bar
            yAxisId="left"
            dataKey="flow_rate_per_min"
            name="Flow Rate (veh/min)"
            fill="rgba(6, 182, 212, 0.65)"
            radius={[3, 3, 0, 0]}
          />
          <Line
            yAxisId="right"
            type="monotone"
            dataKey="density_score"
            name="Image ROI Density Proxy"
            stroke="#8b5cf6"
            strokeWidth={2}
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RecordedVehicleTypeChart({
  totals,
}: {
  totals: RecordedVehicleTypeTotals | null | undefined;
}) {
  const sum = totals
    ? totals.car + totals.motorcycle + totals.bus + totals.truck
    : 0;
  if (!totals || sum === 0) {
    return (
      <EmptyState
        title="No Recorded Vehicle Counts"
        message="Recorded-video class counts will appear here once vehicles are counted."
      />
    );
  }

  const data = [
    { category: "Car", count: totals.car, color: "#06b6d4" },
    { category: "Motorcycle", count: totals.motorcycle, color: "#3b82f6" },
    { category: "Bus", count: totals.bus, color: "#10b981" },
    { category: "Truck", count: totals.truck, color: "#8b5cf6" },
  ];

  return (
    <div>
      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
            <XAxis dataKey="category" stroke="#94a3b8" fontSize={11} />
            <YAxis stroke="#64748b" fontSize={11} allowDecimals={false} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              formatter={(val: number) => [`${val} vehicles`, "Recorded Count (COCO)"]}
            />
            <Bar dataKey="count" radius={[6, 6, 0, 0]}>
              {data.map((entry) => (
                <Cell key={entry.category} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div style={{ marginTop: 8, fontSize: 12, color: "#f59e0b" }}>
        Auto-rickshaw: <strong>Unsupported by COCO YOLO11n</strong> (stored as{" "}
        <span className="mono">NULL</span>, not zero).
      </div>
    </div>
  );
}
