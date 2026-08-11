/**
 * The client half of the Agent API.
 *
 * One WebSocket for the conversation and the event stream, plain fetch for the
 * read-only views. Nothing here interprets what the agent says — it delivers
 * typed messages and reconnects when the socket drops. Deciding what a
 * `tool.started` event means to the interface is the UI's job, and keeping that
 * out of the transport is what makes both testable.
 */

export type Handshake = { url: string; token: string };

export type ServerEvent =
  | { type: "hello"; protocol: number; session: string; project: string; assistant: string;
      model: string; provider: string; skills: number; tools: number;
      capabilities: Record<string, boolean> }
  | { type: "token"; run: string; text: string }
  | { type: "event"; event: string; source: string | null; activity: boolean; data: Record<string, unknown> }
  | { type: "run.started"; run: string; prompt: string }
  | { type: "run.finished"; run: string; status: string; confidence?: number;
      iterations?: number; tools_used?: string[]; duration_s?: number }
  | { type: "approval.request"; request: string; tool: string; summary: string;
      risk: string; reason: string; arguments: Record<string, unknown> }
  | { type: "project"; path: string; name: string }
  | { type: "settings"; scope: string; summary: Record<string, unknown> }
  | { type: "error"; message: string; detail?: string }
  | { type: "pong" };

export type Listener = (message: ServerEvent & { id: string; at: string }) => void;
export type StatusListener = (status: "connecting" | "open" | "closed") => void;

/** The protocol version this build understands. A mismatch is refused loudly. */
export const PROTOCOL_VERSION = 2;

// -- shapes the read routes return ------------------------------------------ //

export type ProviderRow = {
  name: string;
  type: string;
  model: string;
  base_url: string;
  has_key: boolean;
  key_hint: string;
  temperature: number;
  max_tokens: number | null;
  active: boolean;
  fallback: boolean;
  roles: string[];
  models: string[];
};

export type ProviderType = {
  type: string;
  requires_key: boolean;
  default_base_url: string;
  local: boolean;
  models: string[];
};

export type Providers = {
  default: string;
  providers: ProviderRow[];
  fallbacks: string[];
  roles: Record<string, string>;
  types: ProviderType[];
  stream: boolean;
  source: string;
};

/** A JSON-schema fragment, only as much of it as the settings form reads. */
export type FieldSchema = {
  type?: string | string[];
  title?: string;
  description?: string;
  default?: unknown;
  enum?: unknown[];
  anyOf?: FieldSchema[];
  allOf?: FieldSchema[];
  items?: FieldSchema;
  $ref?: string;
  minimum?: number;
  maximum?: number;
  properties?: Record<string, FieldSchema>;
  $defs?: Record<string, FieldSchema>;
};

export type ConfigSection = {
  name: string;
  title: string;
  description: string;
  schema: FieldSchema;
  values: Record<string, unknown>;
};

export type ProjectRow = {
  path: string;
  name: string;
  pinned: boolean;
  opened_at: string;
  opens: number;
  exists: boolean;
  kinds?: string[];
  git?: boolean;
  branch?: string;
};

export type GitFile = {
  path: string;
  name: string;
  status: string;
  staged: boolean;
  unstaged: boolean;
  original: string;
};

export type GitStatus = {
  repository: boolean;
  branch: string;
  ahead?: number;
  behind?: number;
  last_commit?: string;
  files: GitFile[];
  clean: boolean;
  staged?: number;
  untracked?: number;
  log?: { hash: string; author: string; when: string; subject: string }[];
};

export class AgentClient {
  private socket: WebSocket | null = null;
  private listeners = new Set<Listener>();
  private statusListeners = new Set<StatusListener>();
  private closing = false;
  private retry = 0;

  constructor(private readonly handshake: Handshake) {}

  // -- lifecycle ---------------------------------------------------------- //
  connect() {
    this.closing = false;
    this.emitStatus("connecting");

    const url = this.handshake.url.replace(/^http/, "ws");
    const socket = new WebSocket(`${url}/ws?token=${encodeURIComponent(this.handshake.token)}`);
    this.socket = socket;

    socket.onopen = () => {
      this.retry = 0;
      this.emitStatus("open");
    };
    socket.onmessage = (raw) => {
      let parsed: ServerEvent & { id: string; at: string };
      try {
        parsed = JSON.parse(raw.data as string);
      } catch {
        return;
      }
      for (const listener of this.listeners) listener(parsed);
    };
    socket.onclose = () => {
      this.emitStatus("closed");
      if (this.closing) return;
      // The agent is a child process; if it restarts, the UI should recover
      // rather than require the user to notice and reload.
      this.retry = Math.min(this.retry + 1, 6);
      setTimeout(() => this.connect(), 250 * 2 ** this.retry);
    };
    socket.onerror = () => socket.close();
  }

  disconnect() {
    this.closing = true;
    this.socket?.close();
    this.socket = null;
  }

  on(listener: Listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  onStatus(listener: StatusListener) {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  private emitStatus(status: "connecting" | "open" | "closed") {
    for (const listener of this.statusListeners) listener(status);
  }

  // -- sending -------------------------------------------------------------- //
  private send(payload: Record<string, unknown>) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(payload));
  }

  prompt(text: string) {
    this.send({ type: "prompt", text });
  }
  cancel() {
    this.send({ type: "cancel" });
  }
  approve(request: string, approved: boolean, options: { remember?: boolean; tool?: string } = {}) {
    this.send({ type: "approval", request, approved, ...options });
  }
  openProject(path: string) {
    this.send({ type: "open_project", path });
  }

  // -- reads ---------------------------------------------------------------- //
  async get<T>(route: string, params: Record<string, string> = {}): Promise<T> {
    const url = new URL(this.handshake.url + route);
    for (const [key, value] of Object.entries(params)) url.searchParams.set(key, value);
    const response = await fetch(url, {
      headers: { Authorization: `Bearer ${this.handshake.token}` },
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error((body as { error?: string }).error ?? `request failed (${response.status})`);
    }
    return (await response.json()) as T;
  }

  async post<T>(route: string, body: unknown): Promise<T> {
    const response = await fetch(this.handshake.url + route, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.handshake.token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({ error: response.statusText }));
      throw new Error((payload as { error?: string }).error ?? `request failed (${response.status})`);
    }
    return (await response.json()) as T;
  }
}
