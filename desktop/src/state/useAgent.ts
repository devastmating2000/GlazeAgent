/**
 * All the interface state, in one reducer.
 *
 * The agent streams facts; this turns them into the three things the window
 * renders: a transcript, an activity log, and whatever is currently blocking on
 * a human. Keeping that translation in one place is what stops each panel
 * growing its own idea of what "working" means and then disagreeing.
 *
 * Two decisions worth knowing:
 *
 * - **Tool calls are matched by name across started/finished.** The event bus
 *   does not carry a call id, so a started event opens the most recent unclosed
 *   entry for that tool and a finished event closes it. Wrong only if the same
 *   tool runs twice concurrently, which the executor already serialises for
 *   anything not marked parallel-safe.
 * - **Streamed text appends to the last assistant message.** A token is not a
 *   message; treating each one as its own bubble is how a chat view ends up
 *   with four hundred entries for one answer.
 */

import { useCallback, useEffect, useMemo, useReducer, useRef } from "react";
import { AgentClient, PROTOCOL_VERSION, type Handshake, type ServerEvent } from "../api/client";

export type Message = {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  at: string;
  streaming?: boolean;
  status?: string;
  confidence?: number;
  tools?: string[];
  duration?: number;
};

export type Activity = {
  id: string;
  kind: "tool" | "plan" | "reflection" | "job" | "verdict" | "note";
  title: string;
  detail: string;
  tool?: string;
  state: "running" | "ok" | "error";
  at: string;
  arguments?: Record<string, unknown>;
  output?: string;
  duration?: number;
};

export type Approval = {
  request: string;
  tool: string;
  summary: string;
  risk: string;
  reason: string;
  arguments: Record<string, unknown>;
};

export type Session = {
  id: string;
  title: string;
  project: string;
  turns: number;
  updated_at: string;
};

type State = {
  status: "connecting" | "open" | "closed";
  protocolMismatch: boolean;
  assistant: string;
  model: string;
  provider: string;
  project: { path: string; name: string };
  skills: number;
  tools: number;
  capabilities: Record<string, boolean>;
  busy: boolean;
  messages: Message[];
  activity: Activity[];
  approvals: Approval[];
  selectedActivity: string | null;
  error: string | null;
  /** Bumped on every settings change, so open panels know to re-read. */
  settingsRevision: number;
};

const initial: State = {
  status: "connecting",
  protocolMismatch: false,
  assistant: "Glaze",
  model: "",
  provider: "",
  project: { path: "", name: "" },
  skills: 0,
  tools: 0,
  capabilities: {},
  busy: false,
  messages: [],
  activity: [],
  approvals: [],
  selectedActivity: null,
  error: null,
  settingsRevision: 0,
};

type Action =
  | { kind: "status"; status: State["status"] }
  | { kind: "server"; message: ServerEvent & { id: string; at: string } }
  | { kind: "user"; text: string }
  | { kind: "select"; id: string | null }
  | { kind: "reset" }
  | { kind: "error"; message: string | null }
  | { kind: "load"; messages: Message[] };

const MAX_ACTIVITY = 400;

function summarise(value: unknown, limit = 160): string {
  if (value === null || value === undefined) return "";
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
}

function reduce(state: State, action: Action): State {
  switch (action.kind) {
    case "status":
      return { ...state, status: action.status };

    case "select":
      return { ...state, selectedActivity: action.id };

    case "error":
      return { ...state, error: action.message };

    case "reset":
      return { ...state, messages: [], activity: [], approvals: [], selectedActivity: null };

    case "load":
      return { ...state, messages: action.messages, activity: [], selectedActivity: null };

    case "user":
      return {
        ...state,
        busy: true,
        messages: [
          ...state.messages,
          {
            id: `u-${Date.now()}`,
            role: "user",
            text: action.text,
            at: new Date().toISOString(),
          },
        ],
      };

    case "server":
      return applyServer(state, action.message);
  }
}

function applyServer(state: State, message: ServerEvent & { id: string; at: string }): State {
  switch (message.type) {
    case "hello":
      return {
        ...state,
        protocolMismatch: message.protocol !== PROTOCOL_VERSION,
        assistant: message.assistant,
        model: message.model,
        provider: message.provider ?? "",
        skills: message.skills,
        tools: message.tools,
        capabilities: message.capabilities,
        project: {
          path: message.project,
          name: message.project.split(/[\\/]/).filter(Boolean).pop() ?? message.project,
        },
      };

    case "project":
      return { ...state, project: { path: message.path, name: message.name } };

    case "settings": {
      // Broadcast after any settings write, including one made from another
      // window or by the agent itself. Reading the model from the message
      // rather than re-fetching is what keeps the status bar instant.
      const summary = message.summary ?? {};
      return {
        ...state,
        model: typeof summary.model === "string" ? summary.model : state.model,
        provider: typeof summary.provider === "string" ? summary.provider : state.provider,
        settingsRevision: state.settingsRevision + 1,
      };
    }

    case "run.started":
      return {
        ...state,
        busy: true,
        messages: [
          ...state.messages,
          {
            id: message.run,
            role: "assistant",
            text: "",
            at: message.at,
            streaming: true,
          },
        ],
      };

    case "token": {
      // Append to the open assistant message rather than creating one per token.
      const messages = [...state.messages];
      for (let index = messages.length - 1; index >= 0; index -= 1) {
        if (messages[index].role === "assistant" && messages[index].streaming) {
          messages[index] = { ...messages[index], text: messages[index].text + message.text };
          return { ...state, messages };
        }
      }
      return {
        ...state,
        messages: [
          ...messages,
          { id: message.run, role: "assistant", text: message.text, at: message.at, streaming: true },
        ],
      };
    }

    case "run.finished": {
      const messages = state.messages.map((entry) =>
        entry.streaming
          ? {
              ...entry,
              streaming: false,
              status: message.status,
              confidence: message.confidence,
              tools: message.tools_used,
              duration: message.duration_s,
            }
          : entry
      );
      return { ...state, busy: false, messages };
    }

    case "approval.request":
      return {
        ...state,
        approvals: [
          ...state.approvals,
          {
            request: message.request,
            tool: message.tool,
            summary: message.summary,
            risk: message.risk,
            reason: message.reason,
            arguments: message.arguments,
          },
        ],
      };

    case "error":
      return {
        ...state,
        busy: false,
        error: message.detail ? `${message.message}: ${message.detail}` : message.message,
      };

    case "event":
      return applyEvent(state, message);

    default:
      return state;
  }
}

function applyEvent(
  state: State,
  message: Extract<ServerEvent, { type: "event" }> & { id: string; at: string }
): State {
  const data = message.data ?? {};
  const push = (entry: Activity): State => ({
    ...state,
    activity: [...state.activity, entry].slice(-MAX_ACTIVITY),
    // An approval that was answered elsewhere should stop blocking the UI.
    approvals:
      message.event === "tool.declined" || message.event === "tool.denied"
        ? state.approvals.filter((a) => a.tool !== data.tool)
        : state.approvals,
  });

  switch (message.event) {
    case "tool.started":
      return push({
        id: message.id,
        kind: "tool",
        title: String(data.tool ?? "tool"),
        detail: summarise(data.arguments),
        tool: String(data.tool ?? ""),
        state: "running",
        at: message.at,
        arguments: data.arguments as Record<string, unknown> | undefined,
      });

    case "tool.finished": {
      // Close the most recent open entry for this tool.
      const activity = [...state.activity];
      for (let index = activity.length - 1; index >= 0; index -= 1) {
        if (activity[index].tool === data.tool && activity[index].state === "running") {
          activity[index] = {
            ...activity[index],
            state: data.ok ? "ok" : "error",
            duration: Number(data.duration_s ?? 0),
            output: data.error ? String(data.error) : activity[index].output,
            detail: data.error ? String(data.error) : activity[index].detail,
          };
          return { ...state, activity };
        }
      }
      return push({
        id: message.id,
        kind: "tool",
        title: String(data.tool ?? "tool"),
        detail: data.error ? String(data.error) : "",
        tool: String(data.tool ?? ""),
        state: data.ok ? "ok" : "error",
        at: message.at,
      });
    }

    case "tool.denied":
    case "tool.declined":
      return push({
        id: message.id,
        kind: "tool",
        title: String(data.tool ?? "tool"),
        detail: String(data.reason ?? "not permitted"),
        tool: String(data.tool ?? ""),
        state: "error",
        at: message.at,
      });

    case "agent.plan":
      return push({
        id: message.id,
        kind: "plan",
        title: `Plan · ${data.steps ?? 0} steps`,
        detail: summarise((data.plan as { goal?: string })?.goal ?? ""),
        state: "ok",
        at: message.at,
        output: JSON.stringify(data.plan, null, 2),
      });

    case "agent.reflection":
      return push({
        id: message.id,
        kind: "reflection",
        title: `Reflection · ${data.next_action ?? ""}`,
        detail: String(data.assessment ?? ""),
        state: "ok",
        at: message.at,
      });

    case "agent.verified":
      return push({
        id: message.id,
        kind: "verdict",
        title: data.achieved ? "Verified" : "Not verified",
        detail: String(data.reason ?? ""),
        state: data.achieved ? "ok" : "error",
        at: message.at,
        output: JSON.stringify(data, null, 2),
      });

    case "job.started":
    case "job.finished":
    case "job.failed":
      return push({
        id: message.id,
        kind: "job",
        title: `${String(data.job ?? "job")} · ${message.event.split(".")[1]}`,
        detail: String(data.summary ?? data.error ?? ""),
        state: message.event === "job.failed" ? "error" : message.event === "job.started" ? "running" : "ok",
        at: message.at,
      });

    case "trigger.suggestion":
      return push({
        id: message.id,
        kind: "note",
        title: "Noticed",
        detail: String(data.text ?? ""),
        state: "ok",
        at: message.at,
      });

    default:
      return state;
  }
}

export function useAgent(handshake: Handshake | null) {
  const [state, dispatch] = useReducer(reduce, initial);
  const clientRef = useRef<AgentClient | null>(null);

  useEffect(() => {
    if (!handshake) return;
    const client = new AgentClient(handshake);
    clientRef.current = client;

    const offStatus = client.onStatus((status) => dispatch({ kind: "status", status }));
    const off = client.on((message) => dispatch({ kind: "server", message }));
    client.connect();

    return () => {
      off();
      offStatus();
      client.disconnect();
      clientRef.current = null;
    };
  }, [handshake]);

  const send = useCallback((text: string) => {
    const trimmed = text.trim();
    if (!trimmed || !clientRef.current) return;
    dispatch({ kind: "user", text: trimmed });
    clientRef.current.prompt(trimmed);
  }, []);

  const cancel = useCallback(() => clientRef.current?.cancel(), []);

  const answer = useCallback(
    (request: string, approved: boolean, remember = false, tool?: string) => {
      clientRef.current?.approve(request, approved, { remember, tool });
      dispatch({
        kind: "server",
        message: {
          type: "event",
          event: approved ? "tool.approved" : "tool.declined",
          source: "ui",
          activity: false,
          data: { tool },
          id: `a-${request}`,
          at: new Date().toISOString(),
        } as never,
      });
    },
    []
  );

  const openProject = useCallback(async (path: string) => {
    clientRef.current?.openProject(path);
  }, []);

  const api = useMemo(
    () => ({
      get: <T,>(route: string, params?: Record<string, string>) =>
        clientRef.current!.get<T>(route, params),
      post: <T,>(route: string, body: unknown) => clientRef.current!.post<T>(route, body),
    }),
    []
  );

  return {
    state,
    send,
    cancel,
    answer,
    openProject,
    api,
    select: (id: string | null) => dispatch({ kind: "select", id }),
    reset: () => dispatch({ kind: "reset" }),
    load: (messages: Message[]) => dispatch({ kind: "load", messages }),
    clearError: () => dispatch({ kind: "error", message: null }),
  };
}
