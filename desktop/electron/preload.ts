/**
 * The only bridge between the shell and the renderer.
 *
 * Context isolation is on and node integration is off, so the UI has no
 * filesystem, no child processes and no network beyond the Agent API. Every
 * capability it does have is listed here — which is short on purpose, because
 * a preload that exposes `require` has thrown away the sandbox it was written
 * to provide.
 */

import { contextBridge, ipcRenderer } from "electron";

export type Handshake = { url: string; token: string };

const api = {
  /** Where the agent is listening, once it has started. */
  handshake: (): Promise<Handshake | null> => ipcRenderer.invoke("agent:handshake"),
  /** The agent's stderr, for showing a startup failure rather than a spinner. */
  agentLog: (): Promise<string> => ipcRenderer.invoke("agent:log"),

  onReady: (fn: (h: Handshake) => void) => {
    const handler = (_e: unknown, h: Handshake) => fn(h);
    ipcRenderer.on("agent:ready", handler);
    return () => ipcRenderer.off("agent:ready", handler);
  },
  onFailed: (fn: (info: { message: string }) => void) => {
    const handler = (_e: unknown, info: { message: string }) => fn(info);
    ipcRenderer.on("agent:failed", handler);
    return () => ipcRenderer.off("agent:failed", handler);
  },
  onExited: (fn: (info: { code: number | null }) => void) => {
    const handler = (_e: unknown, info: { code: number | null }) => fn(info);
    ipcRenderer.on("agent:exited", handler);
    return () => ipcRenderer.off("agent:exited", handler);
  },

  /** Native folder picker — a text field for a path is not a desktop app. */
  openProject: (): Promise<string | null> => ipcRenderer.invoke("dialog:openProject"),
  reveal: (target: string) => ipcRenderer.invoke("shell:reveal", target),

  minimise: () => ipcRenderer.invoke("window:minimise"),
  maximise: () => ipcRenderer.invoke("window:maximise"),
  close: () => ipcRenderer.invoke("window:close"),
  platform: process.platform,
};

contextBridge.exposeInMainWorld("glaze", api);

declare global {
  interface Window {
    glaze: typeof api;
  }
}
