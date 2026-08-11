/**
 * Projects: what you were working on, and starting something new.
 *
 * The launcher exists because the alternative is a native folder dialog every
 * time you open the app, which forgets everything you have ever done. Recents
 * are ordered by when you last opened them, with pinned folders held at the top
 * — the two orderings people actually use.
 *
 * Creating a project makes a folder, a README, a `.gitignore` and a git
 * repository, and nothing else unless a template is chosen. Scaffolding you
 * then have to delete is worse than an empty directory.
 */

import { useCallback, useEffect, useState } from "react";
import type { ProjectRow } from "../api/client";

type Api = {
  get: <T>(route: string, params?: Record<string, string>) => Promise<T>;
  post: <T>(route: string, body: unknown) => Promise<T>;
};

type Payload = {
  projects: ProjectRow[];
  current: string;
  home: string;
  templates: string[];
};

export function ProjectDialog({
  api,
  onOpen,
  onClose,
  onBrowse,
}: {
  api: Api;
  onOpen: (path: string) => void | Promise<void>;
  onClose: () => void;
  onBrowse: () => void | Promise<void>;
}) {
  const [payload, setPayload] = useState<Payload | null>(null);
  const [creating, setCreating] = useState(false);
  const [filter, setFilter] = useState("");
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      setPayload(await api.get<Payload>("/api/projects"));
    } catch (failure) {
      setError(String(failure));
    }
  }, [api]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const change = async (body: Record<string, unknown>) => {
    try {
      const result = await api.post<{ projects: ProjectRow[] }>("/api/projects", body);
      setPayload((current) => (current ? { ...current, projects: result.projects } : current));
    } catch (failure) {
      setError(String(failure));
    }
  };

  const needle = filter.trim().toLowerCase();
  const rows = (payload?.projects ?? []).filter(
    (project) =>
      !needle ||
      project.name.toLowerCase().includes(needle) ||
      project.path.toLowerCase().includes(needle)
  );

  return (
    <div className="modal-scrim" onClick={onClose}>
      <div className="modal projects" onClick={(event) => event.stopPropagation()}>
        <header className="modal-head">
          <h2>Projects</h2>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>

        <div className="project-toolbar">
          <input
            className="filter"
            placeholder="Filter…"
            autoFocus
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
          <button className="button" onClick={() => void onBrowse()}>
            Open folder…
          </button>
          <button className="button primary" onClick={() => setCreating((on) => !on)}>
            New project
          </button>
        </div>

        {error && <div className="form-error">{error}</div>}

        {creating && payload && (
          <NewProject
            api={api}
            home={payload.home}
            templates={payload.templates}
            onError={setError}
            onCreated={(path) => {
              setCreating(false);
              void onOpen(path);
              onClose();
            }}
          />
        )}

        <ul className="project-list">
          {rows.length === 0 && (
            <li className="rail-empty">
              {payload ? "Nothing here yet — open a folder to begin." : "Loading…"}
            </li>
          )}
          {rows.map((project) => (
            <li
              key={project.path}
              className={`project-card ${project.path === payload?.current ? "current" : ""} ${
                project.exists ? "" : "missing"
              }`}
            >
              <button
                className="project-open"
                disabled={!project.exists}
                onClick={() => {
                  void onOpen(project.path);
                  onClose();
                }}
              >
                <div className="project-title">
                  <span className="project-name">{project.name}</span>
                  {project.branch && <span className="tag branch">{project.branch}</span>}
                  {(project.kinds ?? []).map((kind) => (
                    <span key={kind} className="tag">
                      {kind}
                    </span>
                  ))}
                  {!project.exists && <span className="tag warn">missing</span>}
                </div>
                <div className="project-path mono">{project.path}</div>
              </button>
              <div className="project-actions">
                <button
                  className={project.pinned ? "icon-button pinned" : "icon-button"}
                  title={project.pinned ? "Unpin" : "Pin to the top"}
                  onClick={() =>
                    void change({ action: "pin", path: project.path, pinned: !project.pinned })
                  }
                >
                  ★
                </button>
                <button
                  className="icon-button"
                  title="Remove from this list (the folder is untouched)"
                  onClick={() => void change({ action: "forget", path: project.path })}
                >
                  ✕
                </button>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function NewProject({
  api,
  home,
  templates,
  onCreated,
  onError,
}: {
  api: Api;
  home: string;
  templates: string[];
  onCreated: (path: string) => void;
  onError: (message: string) => void;
}) {
  const [name, setName] = useState("");
  const [parent, setParent] = useState(home);
  const [template, setTemplate] = useState(templates[0] ?? "empty");
  const [git, setGit] = useState(true);
  const [busy, setBusy] = useState(false);

  const create = async () => {
    setBusy(true);
    try {
      const result = await api.post<{ project: ProjectRow }>("/api/projects", {
        action: "create",
        name,
        parent,
        template,
        git,
        open: true,
      });
      onCreated(result.project.path);
    } catch (failure) {
      onError(String(failure));
    } finally {
      setBusy(false);
    }
  };

  const pickParent = async () => {
    const chosen = await window.glaze.openProject();
    if (chosen) setParent(chosen);
  };

  return (
    <div className="new-project">
      <div className="new-row">
        <label className="field grow">
          <span className="field-label">Name</span>
          <input
            autoFocus
            value={name}
            placeholder="my-project"
            spellCheck={false}
            onChange={(event) => setName(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && name.trim()) void create();
            }}
          />
        </label>
        <label className="field">
          <span className="field-label">Template</span>
          <select value={template} onChange={(event) => setTemplate(event.target.value)}>
            {templates.map((entry) => (
              <option key={entry} value={entry}>
                {entry}
              </option>
            ))}
          </select>
        </label>
      </div>

      <label className="field">
        <span className="field-label">Inside</span>
        <div className="path-row">
          <input
            className="mono"
            value={parent}
            spellCheck={false}
            onChange={(event) => setParent(event.target.value)}
          />
          <button className="button subtle" onClick={() => void pickParent()}>
            Browse…
          </button>
        </div>
        <span className="field-help mono">
          {parent.replace(/\/+$/, "")}/{name || "…"}
        </span>
      </label>

      <div className="new-row">
        <label className="field toggle">
          <input type="checkbox" checked={git} onChange={(event) => setGit(event.target.checked)} />
          <span className="field-label">Initialise a git repository</span>
        </label>
        <button
          className="button primary"
          disabled={busy || !name.trim()}
          onClick={() => void create()}
        >
          {busy ? "Creating…" : "Create and open"}
        </button>
      </div>
    </div>
  );
}
