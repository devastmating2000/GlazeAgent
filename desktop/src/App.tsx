/**
 * The window.
 *
 *   ┌────────────────────────────────────────────────────────┐
 *   │ title bar · project · model · settings                 │
 *   ├────────┬───────────────────────────┬───────────────────┤
 *   │ rail   │ chat                      │ activity          │
 *   │ ·      ├───────────────────────────┼───────────────────┤
 *   │ tree   │ code / diff / changes     │ detail            │
 *   ├────────┴───────────────────────────┴───────────────────┤
 *   │ status · branch · model                                │
 *   └────────────────────────────────────────────────────────┘
 *
 * The agent is the centre column and everything else explains it: what it did
 * on the right, what it did it to underneath, where it can reach on the left.
 *
 * This component holds no agent logic. It reads state produced by `useAgent`
 * from the event stream, and the only thing it does on its own is fetch the
 * read-only views — the tree, a file, a diff, the working tree — that make the
 * panels renderable. Everything that *changes* something is a request the agent
 * answers, never a decision taken here.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import type { GitStatus, Handshake } from "./api/client";
import { useAgent, type Activity } from "./state/useAgent";
import { ActivityDetail, ActivityList } from "./components/Activity";
import { ApprovalDialog } from "./components/Approval";
import { Composer, Transcript } from "./components/Chat";
import { CodeView, DiffView, type DiffFile, type FileView } from "./components/Code";
import { Changes, FileTree, Sessions, type TreeNode } from "./components/Explorer";
import { Palette, type Command } from "./components/Palette";
import { ProjectDialog } from "./components/Projects";
import { SettingsDialog } from "./components/Settings";
import { Empty, Panel, StatusBar, TitleBar } from "./components/Shell";

type Boot =
  | { phase: "starting" }
  | { phase: "ready"; handshake: Handshake }
  | { phase: "failed"; message: string };

type Overlay = null | { kind: "settings"; tab?: string } | { kind: "projects" } | { kind: "palette" };

type Bottom = "code" | "diff" | "working";

export function App() {
  const [boot, setBoot] = useState<Boot>({ phase: "starting" });

  useEffect(() => {
    // The agent may already be up before React mounted — ask, then also listen,
    // or a fast start races the listener and the window sits on "starting".
    void window.glaze.handshake().then((existing) => {
      if (existing) setBoot({ phase: "ready", handshake: existing });
    });
    const offReady = window.glaze.onReady((handshake) => setBoot({ phase: "ready", handshake }));
    const offFailed = window.glaze.onFailed(({ message }) =>
      setBoot({ phase: "failed", message })
    );
    const offExit = window.glaze.onExited(({ code }) =>
      setBoot({ phase: "failed", message: `The agent stopped (exit code ${code}).` })
    );
    return () => {
      offReady();
      offFailed();
      offExit();
    };
  }, []);

  if (boot.phase === "failed") return <Failure message={boot.message} />;
  if (boot.phase === "starting") return <Splash />;
  return <Workspace handshake={boot.handshake} />;
}

function Splash() {
  return (
    <div className="boot">
      <div className="mark large">◆</div>
      <p>Starting the agent…</p>
    </div>
  );
}

function Failure({ message }: { message: string }) {
  return (
    <div className="boot failed">
      <div className="mark large">◆</div>
      <h1>The agent did not start</h1>
      <pre className="code">{message}</pre>
      <p className="muted">
        Glaze Desktop runs <code>glaze serve</code> as a child process. Set
        <code> GLAZE_PYTHON</code> if your interpreter is not <code>python3</code>.
      </p>
    </div>
  );
}

function Workspace({ handshake }: { handshake: Handshake }) {
  const agent = useAgent(handshake);
  const { state } = agent;

  const [tree, setTree] = useState<TreeNode[]>([]);
  const [sessions, setSessions] = useState<Awaited<ReturnType<typeof loadSessions>>>([]);
  const [file, setFile] = useState<FileView | null>(null);
  const [highlight, setHighlight] = useState<number | undefined>(undefined);
  const [diff, setDiff] = useState<DiffFile[]>([]);
  const [diffLabel, setDiffLabel] = useState("");
  const [working, setWorking] = useState<DiffFile[]>([]);
  const [git, setGit] = useState<GitStatus | null>(null);
  const [changedFile, setChangedFile] = useState<string | null>(null);
  const [bottom, setBottom] = useState<Bottom>("code");
  const [overlay, setOverlay] = useState<Overlay>(null);

  async function loadSessions() {
    const payload = await agent.api.get<{ sessions: never[] }>("/api/sessions");
    return payload.sessions;
  }

  const refreshTree = useCallback(async () => {
    try {
      const payload = await agent.api.get<{ entries: TreeNode[] }>("/api/tree", { depth: "2" });
      setTree(payload.entries);
    } catch {
      setTree([]);
    }
  }, [agent.api]);

  const refreshGit = useCallback(async () => {
    try {
      setGit(await agent.api.get<GitStatus>("/api/git"));
    } catch {
      setGit(null);
    }
  }, [agent.api]);

  const refreshWorking = useCallback(
    async (path?: string) => {
      try {
        const payload = await agent.api.get<{ files: DiffFile[] }>(
          "/api/git/diff",
          path ? { path } : {}
        );
        setWorking(payload.files);
      } catch {
        setWorking([]);
      }
    },
    [agent.api]
  );

  const refreshChanges = useCallback(async () => {
    try {
      const payload = await agent.api.get<{ changesets: { id: string; label?: string }[] }>(
        "/api/changes"
      );
      const latest = payload.changesets.at(-1);
      if (!latest) return;
      const detail = await agent.api.get<{ files: DiffFile[]; label?: string }>("/api/diff", {
        id: latest.id,
      });
      setDiff(detail.files);
      setDiffLabel(detail.label ?? latest.label ?? "");
      // A change the agent just made is the most interesting thing on screen;
      // switching to it beats making the user notice a badge.
      setBottom("diff");
    } catch {
      /* no changes yet */
    }
  }, [agent.api]);

  useEffect(() => {
    if (state.status !== "open") return;
    void refreshTree();
    void refreshGit();
    void loadSessions().then(setSessions);
  }, [state.status, state.project.path, refreshTree, refreshGit]);

  // Edits land as tool calls; when one finishes, the diff, the tree and the
  // working tree may all be stale. Refreshing on the event rather than on a
  // timer keeps the panels honest without polling a filesystem nobody is
  // looking at.
  useEffect(() => {
    const last = state.activity.at(-1);
    if (!last || last.state === "running") return;
    if (
      last.tool?.startsWith("edit.") ||
      last.tool?.startsWith("filesystem.") ||
      last.tool?.startsWith("git.")
    ) {
      void refreshChanges();
      void refreshTree();
      void refreshGit();
    }
  }, [state.activity, refreshChanges, refreshTree, refreshGit]);

  const openPath = useCallback(
    async (path: string, line?: number) => {
      try {
        const payload = await agent.api.get<FileView>("/api/file", { path });
        setFile(payload);
        setHighlight(line);
        setBottom("code");
      } catch (error) {
        setFile(null);
        console.error(error);
      }
    },
    [agent.api]
  );

  const expand = useCallback(
    async (node: TreeNode) => {
      const payload = await agent.api.get<{ entries: TreeNode[] }>("/api/tree", {
        path: node.path,
        depth: "1",
      });
      return payload.entries;
    },
    [agent.api]
  );

  const openProject = useCallback(
    async (path: string) => {
      await agent.api.post("/api/project", { path });
      setFile(null);
      setDiff([]);
      setWorking([]);
      setChangedFile(null);
      setBottom("code");
    },
    [agent.api]
  );

  const browseForProject = useCallback(async () => {
    const chosen = await window.glaze.openProject();
    if (chosen) await openProject(chosen);
  }, [openProject]);

  const showWorking = useCallback(
    async (path?: string) => {
      setChangedFile(path ?? null);
      await refreshWorking(path);
      setBottom("working");
    },
    [refreshWorking]
  );

  const commands: Command[] = useMemo(
    () => [
      { id: "projects", group: "project", title: "Open project…", hint: "⌘P", run: () => setOverlay({ kind: "projects" }) },
      { id: "folder", group: "project", title: "Open folder…", hint: "⌘O", run: () => void browseForProject() },
      { id: "model", group: "settings", title: "Change model", hint: "⌘M", run: () => setOverlay({ kind: "settings", tab: "model" }) },
      { id: "providers", group: "settings", title: "Configure providers", run: () => setOverlay({ kind: "settings", tab: "providers" }) },
      { id: "settings", group: "settings", title: "Settings", hint: "⌘,", run: () => setOverlay({ kind: "settings" }) },
      { id: "agent-settings", group: "settings", title: "Agent behaviour", run: () => setOverlay({ kind: "settings", tab: "agent" }) },
      { id: "safety", group: "settings", title: "Permissions and safety", run: () => setOverlay({ kind: "settings", tab: "safety" }) },
      { id: "changes", group: "review", title: "Show working tree", run: () => void showWorking() },
      { id: "lastdiff", group: "review", title: "Show the last change set", run: () => void refreshChanges() },
      { id: "session", group: "session", title: "New session", run: () => void newSession() },
      { id: "stop", group: "session", title: "Stop the agent", hint: "Esc", run: () => agent.cancel() },
    ],
    // `newSession` is stable enough for a menu built on demand.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [browseForProject, showWorking, refreshChanges, agent]
  );

  async function newSession() {
    await agent.api.post("/api/session", {});
    agent.reset();
    setSessions(await loadSessions());
  }

  // Shortcuts, all for things you reach for mid-thought.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const meta = event.metaKey || event.ctrlKey;
      if (meta && event.key.toLowerCase() === "o") {
        event.preventDefault();
        void browseForProject();
      } else if (meta && event.key.toLowerCase() === "p") {
        event.preventDefault();
        setOverlay({ kind: "projects" });
      } else if (meta && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOverlay({ kind: "palette" });
      } else if (meta && event.key.toLowerCase() === "m") {
        event.preventDefault();
        setOverlay({ kind: "settings", tab: "model" });
      } else if (meta && event.key === ",") {
        event.preventDefault();
        setOverlay({ kind: "settings" });
      } else if (event.key === "Escape") {
        if (overlay) setOverlay(null);
        else if (state.busy) agent.cancel();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [browseForProject, agent, state.busy, overlay]);

  const selected: Activity | null =
    state.activity.find((entry) => entry.id === state.selectedActivity) ?? null;
  const approval = state.approvals[0] ?? null;

  const bottomTitle =
    bottom === "code"
      ? file
        ? file.name
        : "Code"
      : bottom === "diff"
        ? diffLabel || "Change set"
        : changedFile
          ? `Working tree · ${changedFile}`
          : "Working tree";

  return (
    <div className="app">
      <TitleBar
        assistant={state.assistant}
        project={state.project.name}
        model={state.model}
        provider={state.provider}
        onOpenProject={browseForProject}
        onProjects={() => setOverlay({ kind: "projects" })}
        onModel={() => setOverlay({ kind: "settings", tab: "model" })}
        onSettings={() => setOverlay({ kind: "settings" })}
      />

      {state.protocolMismatch && (
        <div className="banner">
          This build speaks a different protocol version than the agent. Update both.
        </div>
      )}

      <div className="layout">
        <aside className="rail">
          <Sessions
            sessions={sessions}
            current={null}
            onSelect={async (id) => {
              const payload = await agent.api.post<{ messages: never[] }>("/api/session", { id });
              agent.load(
                (payload.messages ?? []).map((message: never, index: number) => ({
                  ...(message as object),
                  id: `h-${index}`,
                })) as never
              );
            }}
            onNew={() => void newSession()}
          />
          <Changes
            git={git}
            selected={changedFile}
            onSelect={(path) => void showWorking(path)}
            onRefresh={() => {
              void refreshGit();
              void refreshWorking(changedFile ?? undefined);
            }}
          />
          <FileTree
            entries={tree}
            selected={file?.path ?? null}
            onOpen={(node) => void openPath(node.path)}
            onExpand={expand}
            onRefresh={() => void refreshTree()}
          />
        </aside>

        <main className="centre">
          <Panel title="Agent" className="chat-panel">
            <Transcript messages={state.messages} busy={state.busy} />
            <Composer busy={state.busy} onSend={agent.send} onCancel={agent.cancel} />
          </Panel>

          <Panel
            title={bottomTitle}
            className="code-panel"
            actions={
              <div className="tabs">
                <button
                  className={bottom === "code" ? "tab active" : "tab"}
                  onClick={() => setBottom("code")}
                >
                  Code
                </button>
                <button
                  className={bottom === "diff" ? "tab active" : "tab"}
                  onClick={() => {
                    setBottom("diff");
                    void refreshChanges();
                  }}
                >
                  Change set{diff.length ? ` (${diff.length})` : ""}
                </button>
                <button
                  className={bottom === "working" ? "tab active" : "tab"}
                  onClick={() => void showWorking()}
                >
                  Working tree{git?.files.length ? ` (${git.files.length})` : ""}
                </button>
              </div>
            }
          >
            {bottom === "code" && <CodeView file={file} highlight={highlight} />}
            {bottom === "diff" && (
              <DiffView files={diff} title={diffLabel} onOpen={(path) => void openPath(path)} />
            )}
            {bottom === "working" && (
              <DiffView
                files={working}
                title={git?.branch}
                onOpen={(path) => void openPath(path)}
              />
            )}
          </Panel>
        </main>

        <aside className="side">
          <Panel title="Activity" className="activity-panel">
            <ActivityList
              entries={state.activity}
              selected={state.selectedActivity}
              onSelect={agent.select}
            />
          </Panel>
          <Panel title="Detail" className="detail-panel">
            {state.activity.length === 0 && !selected ? (
              <Empty>Nothing has run yet.</Empty>
            ) : (
              <ActivityDetail entry={selected} />
            )}
          </Panel>
        </aside>
      </div>

      <StatusBar
        status={state.status}
        busy={state.busy}
        model={state.model}
        skills={state.skills}
        tools={state.tools}
        git={git}
        error={state.error}
        onDismissError={agent.clearError}
        onOpenChanges={() => void showWorking()}
      />

      {approval && (
        <ApprovalDialog
          approval={approval}
          onAnswer={(approved, remember) =>
            agent.answer(approval.request, approved, remember, approval.tool)
          }
        />
      )}

      {overlay?.kind === "settings" && (
        <SettingsDialog
          api={agent.api}
          initialTab={overlay.tab}
          onClose={() => setOverlay(null)}
        />
      )}

      {overlay?.kind === "projects" && (
        <ProjectDialog
          api={agent.api}
          onOpen={(path) => void openProject(path)}
          onBrowse={browseForProject}
          onClose={() => setOverlay(null)}
        />
      )}

      {overlay?.kind === "palette" && (
        <Palette
          api={agent.api}
          commands={commands}
          onOpenFile={(path, line) => void openPath(path, line)}
          onClose={() => setOverlay(null)}
        />
      )}
    </div>
  );
}
