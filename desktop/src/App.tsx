/**
 * The window.
 *
 *   ┌────────────────────────────────────────────────────────┐
 *   │ title bar · project                                    │
 *   ├────────┬───────────────────────────┬───────────────────┤
 *   │ rail   │ chat                      │ activity          │
 *   │ ·      ├───────────────────────────┼───────────────────┤
 *   │ tree   │ code / diff               │ detail            │
 *   ├────────┴───────────────────────────┴───────────────────┤
 *   │ status                                                 │
 *   └────────────────────────────────────────────────────────┘
 *
 * The agent is the centre column and everything else explains it: what it did
 * on the right, what it did it to underneath, where it can reach on the left.
 *
 * This component holds no agent logic. It reads state produced by `useAgent`
 * from the event stream, and the only thing it does on its own is fetch the
 * read-only views — the tree, a file, a diff — that make the panels renderable.
 */

import { useCallback, useEffect, useState } from "react";
import type { Handshake } from "./api/client";
import { useAgent, type Activity } from "./state/useAgent";
import { ActivityDetail, ActivityList } from "./components/Activity";
import { ApprovalDialog } from "./components/Approval";
import { Composer, Transcript } from "./components/Chat";
import { CodeView, DiffView, type DiffFile, type FileView } from "./components/Code";
import { FileTree, Sessions, type TreeNode } from "./components/Explorer";
import { Empty, Panel, StatusBar, TitleBar } from "./components/Shell";

type Boot =
  | { phase: "starting" }
  | { phase: "ready"; handshake: Handshake }
  | { phase: "failed"; message: string };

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
  const [diff, setDiff] = useState<DiffFile[]>([]);
  const [bottom, setBottom] = useState<"code" | "diff">("code");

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

  const refreshChanges = useCallback(async () => {
    try {
      const payload = await agent.api.get<{ changesets: { id: string }[] }>("/api/changes");
      const latest = payload.changesets.at(-1);
      if (!latest) return;
      const detail = await agent.api.get<{ files: DiffFile[] }>("/api/diff", { id: latest.id });
      setDiff(detail.files);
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
    void loadSessions().then(setSessions);
  }, [state.status, state.project.path, refreshTree]);

  // Edits land as tool calls; when one finishes, the diff and the tree may both
  // be stale. Refreshing on the event rather than on a timer keeps the panels
  // honest without polling a filesystem nobody is looking at.
  useEffect(() => {
    const last = state.activity.at(-1);
    if (!last || last.state === "running") return;
    if (last.tool?.startsWith("edit.") || last.tool?.startsWith("filesystem.")) {
      void refreshChanges();
      void refreshTree();
    }
  }, [state.activity, refreshChanges, refreshTree]);

  const openFile = useCallback(
    async (node: TreeNode) => {
      try {
        const payload = await agent.api.get<FileView>("/api/file", { path: node.path });
        setFile(payload);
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

  const chooseProject = useCallback(async () => {
    const chosen = await window.glaze.openProject();
    if (!chosen) return;
    await agent.openProject(chosen);
    setFile(null);
    setDiff([]);
  }, [agent]);

  // ⌘O / Ctrl-O opens a project; Esc stops the agent. Two shortcuts, both for
  // things you reach for mid-thought.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "o") {
        event.preventDefault();
        void chooseProject();
      }
      if (event.key === "Escape" && state.busy) agent.cancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [chooseProject, agent, state.busy]);

  const selected: Activity | null =
    state.activity.find((entry) => entry.id === state.selectedActivity) ?? null;
  const approval = state.approvals[0] ?? null;

  return (
    <div className="app">
      <TitleBar
        assistant={state.assistant}
        project={state.project.name}
        onOpenProject={chooseProject}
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
            onNew={async () => {
              await agent.api.post("/api/session", {});
              agent.reset();
              setSessions(await loadSessions());
            }}
          />
          <FileTree entries={tree} selected={file?.path ?? null} onOpen={openFile} onExpand={expand} />
        </aside>

        <main className="centre">
          <Panel title="Agent" className="chat-panel">
            <Transcript messages={state.messages} busy={state.busy} />
            <Composer busy={state.busy} onSend={agent.send} onCancel={agent.cancel} />
          </Panel>

          <Panel
            title={bottom === "code" ? (file ? file.name : "Code") : "Changes"}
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
                  Diff{diff.length ? ` (${diff.length})` : ""}
                </button>
              </div>
            }
          >
            {bottom === "code" ? <CodeView file={file} /> : <DiffView files={diff} />}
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
        error={state.error}
        onDismissError={agent.clearError}
      />

      {approval && (
        <ApprovalDialog
          approval={approval}
          onAnswer={(approved, remember) =>
            agent.answer(approval.request, approved, remember, approval.tool)
          }
        />
      )}
    </div>
  );
}
