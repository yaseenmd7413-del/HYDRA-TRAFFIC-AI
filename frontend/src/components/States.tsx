import { AlertTriangle, Inbox, Loader2 } from "lucide-react";

export function LoadingState({ message = "Loading HYDRA telemetry..." }: { message?: string }) {
  return (
    <div className="state-box" role="status" aria-live="polite">
      <Loader2 size={24} className="spin" color="#06b6d4" />
      <p className="state-title">Loading Data</p>
      <p className="state-msg">{message}</p>
    </div>
  );
}

export function EmptyState({
  title,
  message,
}: {
  title: string;
  message: string;
}) {
  return (
    <div className="state-box">
      <Inbox size={26} color="#64748b" />
      <p className="state-title">{title}</p>
      <p className="state-msg">{message}</p>
    </div>
  );
}

export function ErrorState({
  title = "Backend Connection Error",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="state-box error" role="alert">
      <AlertTriangle size={26} color="#ef4444" />
      <p className="state-title">{title}</p>
      <p className="state-msg">{message}</p>
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          Retry Request
        </button>
      )}
    </div>
  );
}
