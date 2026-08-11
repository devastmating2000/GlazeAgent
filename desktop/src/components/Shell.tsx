/** Window furniture: the title bar, the status bar, and the panel frame. */

import type { ReactNode } from "react";

export function TitleBar({
  project,
  assistant,
  onOpenProject,
}: {
  project: string;
  assistant: string;
  onOpenProject: () => void;
}) {
  const mac = window.glaze?.platform === "darwin";
  return (
    // The drag region is the whole bar; anything interactive opts out with
    // `no-drag`, or the window moves instead of the button being pressed.
    <header className="titlebar drag">
      <div className="titlebar-left" style={{ paddingLeft: mac ? 76 : 12 }}>
        <span className="mark">◆</span>
        <span className="product">{assistant}</span>
      </div>

      <button className="project-chip no-drag" onClick={onOpenProject} title="Open a project folder">
        <span className="chip-icon">▣</span>
        <span className="chip-label">{project || "No project"}</span>
        <span className="chip-hint">⌘O</span>
      </button>

      {!mac && (
        <div className="window-controls no-drag">
          <button onClick={() => window.glaze.minimise()} aria-label="Minimise">─</button>
          <button onClick={() => window.glaze.maximise()} aria-label="Maximise">▢</button>
          <button className="close" onClick={() => window.glaze.close()} aria-label="Close">✕</button>
        </div>
      )}
    </header>
  );
}

export function StatusBar({
  status,
  busy,
  model,
  skills,
  tools,
  error,
  onDismissError,
}: {
  status: string;
  busy: boolean;
  model: string;
  skills: number;
  tools: number;
  error: string | null;
  onDismissError: () => void;
}) {
  return (
    <footer className="statusbar">
      <span className={`dot ${status}`} />
      <span className="status-text">
        {status === "open" ? (busy ? "working" : "ready") : status}
      </span>
      <span className="sep" />
      <span className="muted">{model}</span>
      <span className="sep" />
      <span className="muted">
        {skills} skills · {tools} tools
      </span>
      {error && (
        <button className="status-error" onClick={onDismissError} title="Dismiss">
          {error}
        </button>
      )}
    </footer>
  );
}

export function Panel({
  title,
  actions,
  children,
  className = "",
}: {
  title: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-head">
        <h2>{title}</h2>
        <div className="panel-actions">{actions}</div>
      </div>
      <div className="panel-body">{children}</div>
    </section>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}
