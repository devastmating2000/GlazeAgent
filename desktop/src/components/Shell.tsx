/** Window furniture: the title bar, the status bar, and the panel frame. */

import type { ReactNode } from "react";
import type { GitStatus } from "../api/client";

export function TitleBar({
  project,
  assistant,
  model,
  provider,
  onOpenProject,
  onProjects,
  onModel,
  onSettings,
}: {
  project: string;
  assistant: string;
  model: string;
  provider: string;
  onOpenProject: () => void;
  onProjects: () => void;
  onModel: () => void;
  onSettings: () => void;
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

      <div className="titlebar-centre no-drag">
        <button className="project-chip" onClick={onProjects} title="Projects (⌘P)">
          <span className="chip-icon">▣</span>
          <span className="chip-label">{project || "No project"}</span>
        </button>
        <button className="chip-more" onClick={onOpenProject} title="Open a folder (⌘O)">
          ⌄
        </button>
      </div>

      <div className="titlebar-right no-drag">
        <button className="model-chip" onClick={onModel} title="Change the model (⌘M)">
          <span className="chip-icon">◈</span>
          <span className="chip-label mono">{model || "no model"}</span>
          {provider && <span className="chip-sub">{provider}</span>}
        </button>
        <button className="icon-button" onClick={onSettings} title="Settings (⌘,)">
          ⚙
        </button>

        {!mac && (
          <div className="window-controls">
            <button onClick={() => window.glaze.minimise()} aria-label="Minimise">─</button>
            <button onClick={() => window.glaze.maximise()} aria-label="Maximise">▢</button>
            <button className="close" onClick={() => window.glaze.close()} aria-label="Close">✕</button>
          </div>
        )}
      </div>
    </header>
  );
}

export function StatusBar({
  status,
  busy,
  model,
  skills,
  tools,
  git,
  error,
  onDismissError,
  onOpenChanges,
}: {
  status: string;
  busy: boolean;
  model: string;
  skills: number;
  tools: number;
  git: GitStatus | null;
  error: string | null;
  onDismissError: () => void;
  onOpenChanges: () => void;
}) {
  const dirty = git?.files.length ?? 0;
  return (
    <footer className="statusbar">
      <span className={`dot ${status}`} />
      <span className="status-text">
        {status === "open" ? (busy ? "working" : "ready") : status}
      </span>

      {git?.repository && (
        <>
          <span className="sep" />
          <button className="status-git" onClick={onOpenChanges} title="Show the working tree">
            <span className="glyph">⎇</span>
            {git.branch}
            {dirty > 0 && <span className="badge">{dirty}</span>}
            {Boolean(git.ahead) && <span className="muted"> ↑{git.ahead}</span>}
            {Boolean(git.behind) && <span className="muted"> ↓{git.behind}</span>}
          </button>
        </>
      )}

      <span className="sep" />
      <span className="muted mono">{model}</span>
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
