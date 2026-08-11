/**
 * The desktop shell.
 *
 * This process owns exactly two things: the window, and the agent process it
 * talks to. It contains no agent logic — it spawns `glaze serve`, reads the
 * handshake line, and hands the URL and token to the renderer. Everything the
 * user sees is driven by the Agent API from that point on.
 *
 * Spawning rather than embedding is what keeps the two front ends honest: the
 * desktop app uses the same entry point anyone can run from a terminal, so a
 * capability that works in the UI works in the CLI and vice versa.
 */

import { app, BrowserWindow, dialog, ipcMain, shell } from "electron";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const devServer = process.env.VITE_DEV_SERVER_URL;

type Handshake = { url: string; token: string };

let window: BrowserWindow | null = null;
let agent: ChildProcessWithoutNullStreams | null = null;
let handshake: Handshake | null = null;
/** Stderr from the agent, kept so a startup failure can be shown rather than guessed at. */
const agentLog: string[] = [];

/**
 * Start `glaze serve` and wait for its handshake line.
 *
 * The agent prints `{"url": ..., "token": ...}` as its first line of stdout and
 * nothing else structured, so this resolves on that line rather than on a
 * timer — a fixed sleep is how a slow first import turns into a blank window.
 */
function startAgent(): Promise<Handshake> {
  const command = process.env.GLAZE_PYTHON ?? "python3";
  const args = ["-m", "glaze", "serve", "--port", "0", "--print-handshake"];

  return new Promise((resolve, reject) => {
    let child: ChildProcessWithoutNullStreams;
    try {
      child = spawn(command, args, {
        cwd: process.env.GLAZE_CWD ?? app.getPath("home"),
        env: { ...process.env, PYTHONUNBUFFERED: "1" },
      });
    } catch (error) {
      reject(new Error(`could not launch ${command}: ${String(error)}`));
      return;
    }
    agent = child;

    const settled = { done: false };
    const fail = (message: string) => {
      if (settled.done) return;
      settled.done = true;
      reject(new Error(message));
    };

    createInterface({ input: child.stdout }).on("line", (line) => {
      if (settled.done) return;
      try {
        const parsed = JSON.parse(line) as Handshake;
        if (parsed.url && parsed.token) {
          settled.done = true;
          handshake = parsed;
          resolve(parsed);
        }
      } catch {
        // Not the handshake line. The agent logs to stderr, so anything else on
        // stdout before it is noise from an import and safe to skip.
      }
    });

    child.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString();
      agentLog.push(text);
      if (agentLog.length > 200) agentLog.shift();
    });

    child.on("error", (error) => fail(`could not launch ${command}: ${error.message}`));
    child.on("exit", (code) => {
      agent = null;
      if (!settled.done) {
        fail(
          `the agent exited with code ${code} before it was ready.\n\n` +
            (agentLog.slice(-12).join("") || "It produced no output.") +
            `\n\nIs Glaze installed for ${command}?  pip install -e .`
        );
      } else if (window && !window.isDestroyed()) {
        window.webContents.send("agent:exited", { code });
      }
    });
  });
}

function createWindow() {
  window = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1000,
    minHeight: 640,
    show: false,
    backgroundColor: "#0d0f12",
    // Frameless with a custom title bar: a native chrome bar on top of a dense
    // three-pane layout is the thing that makes an Electron app read as a web
    // page in a box.
    titleBarStyle: process.platform === "darwin" ? "hiddenInset" : "hidden",
    trafficLightPosition: { x: 14, y: 16 },
    ...(process.platform !== "darwin" ? { frame: false } : {}),
    webPreferences: {
      preload: path.join(here, "preload.mjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  window.once("ready-to-show", () => window?.show());

  // Anything trying to navigate the shell itself is a bug or an attack; links
  // open in the user's browser, and the window stays on the app.
  window.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url);
    return { action: "deny" };
  });
  window.webContents.on("will-navigate", (event, url) => {
    if (url !== window?.webContents.getURL()) {
      event.preventDefault();
      void shell.openExternal(url);
    }
  });

  if (devServer) {
    void window.loadURL(devServer);
  } else {
    void window.loadFile(path.join(here, "..", "dist", "index.html"));
  }
}

app.whenReady().then(async () => {
  ipcMain.handle("agent:handshake", () => handshake);
  ipcMain.handle("agent:log", () => agentLog.join(""));

  ipcMain.handle("dialog:openProject", async () => {
    const result = await dialog.showOpenDialog(window!, {
      title: "Open project",
      properties: ["openDirectory", "createDirectory"],
      buttonLabel: "Open",
    });
    return result.canceled ? null : result.filePaths[0];
  });

  ipcMain.handle("window:minimise", () => window?.minimize());
  ipcMain.handle("window:maximise", () =>
    window?.isMaximized() ? window.unmaximize() : window?.maximize()
  );
  ipcMain.handle("window:close", () => window?.close());
  ipcMain.handle("shell:reveal", (_event, target: string) => shell.showItemInFolder(target));

  createWindow();

  try {
    const ready = await startAgent();
    window?.webContents.send("agent:ready", ready);
  } catch (error) {
    window?.webContents.send("agent:failed", { message: (error as Error).message });
  }

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

/** Never leave the agent running after the window is gone. */
function stopAgent() {
  if (!agent) return;
  agent.kill("SIGTERM");
  const child = agent;
  setTimeout(() => child.killed || child.kill("SIGKILL"), 3000);
  agent = null;
}

app.on("window-all-closed", () => {
  stopAgent();
  if (process.platform !== "darwin") app.quit();
});
app.on("before-quit", stopAgent);
process.on("exit", stopAgent);
