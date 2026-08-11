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

import { app, BrowserWindow, dialog, ipcMain, net, protocol, shell } from "electron";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const devServer = process.env.VITE_DEV_SERVER_URL;

/** Where the built renderer lives, next to this file's own output directory. */
const RENDERER = path.join(here, "..", "dist");

/**
 * The scheme the built interface is served from.
 *
 * Not `file://`, and the reason is worth writing down because the symptom is a
 * black window with nothing in the console you would think to open. A `file://`
 * page has the origin `null`, and Chromium refuses to fetch ES modules across a
 * null origin — "Cross origin requests are only supported for protocol schemes:
 * chrome, chrome-extension, ..., http, https". Vite emits exactly one ES module
 * as the entry point, so the whole application silently fails to load and you
 * are left looking at `backgroundColor`.
 *
 * Registering a scheme of our own fixes it at the root rather than working
 * around it: the page gets a real, stable origin, modules load, `'self'` in the
 * Content-Security-Policy means something, and nothing has to be served over a
 * local HTTP port that other processes could reach.
 */
const SCHEME = "glaze";

protocol.registerSchemesAsPrivileged([
  {
    scheme: SCHEME,
    privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true },
  },
]);

// The renderer talks to exactly one thing: the agent, on loopback. On a machine
// with a proxy configured — a corporate network, a debugging proxy, a sandbox —
// Chromium will happily send that connection to the proxy, which cannot reach
// 127.0.0.1 and fails the TLS handshake. The window then sits there
// "connecting" forever with nothing in it. Loopback is never something to
// proxy, so say so.
app.commandLine.appendSwitch("proxy-bypass-list", "<local>;127.0.0.1;localhost;[::1]");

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

/**
 * Serve the built interface from ``glaze://app/…``.
 *
 * Every request is resolved inside :data:`RENDERER` and refused if it lands
 * outside — a renderer bug should not be able to read the user's home directory
 * through its own asset loader.
 */
function serveRenderer() {
  protocol.handle(SCHEME, async (request) => {
    const { pathname } = new URL(request.url);
    const relative = decodeURIComponent(pathname).replace(/^\/+/, "") || "index.html";
    const target = path.join(RENDERER, relative);

    if (!target.startsWith(RENDERER + path.sep) && target !== RENDERER) {
      return new Response("forbidden", { status: 403 });
    }
    if (!fs.existsSync(target)) {
      return new Response(`not found: ${relative}`, { status: 404 });
    }
    return net.fetch(pathToFileURL(target).toString());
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
      preload: path.join(here, "preload.cjs"),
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

  // A window that fails to load its own interface shows a black rectangle and
  // says nothing, which is the hardest kind of bug to report. These three make
  // it announce itself instead.
  window.webContents.on("did-fail-load", (_event, code, description, url) => {
    const message = `The interface did not load.\n\n${description} (${code})\n${url}`;
    process.stderr.write(`${message}\n`);
    window?.webContents.executeJavaScript(
      `document.body.innerHTML = ${JSON.stringify(
        `<pre style="color:#f2777a;font:13px monospace;padding:24px;white-space:pre-wrap">${message}</pre>`
      )}`
    );
  });
  window.webContents.on("render-process-gone", (_event, details) => {
    process.stderr.write(`The interface crashed: ${details.reason}\n`);
  });
  window.webContents.on("console-message", (_event, level, message, line, source) => {
    // Renderer errors are invisible unless devtools are open; a black window is
    // usually one of these and nobody thinks to look.
    if (level >= 2) process.stderr.write(`renderer: ${message} (${source}:${line})\n`);
  });

  if (devServer) {
    void window.loadURL(devServer);
  } else {
    void window.loadURL(`${SCHEME}://app/index.html`);
  }

  if (process.env.GLAZE_DEVTOOLS) window.webContents.openDevTools({ mode: "detach" });
}

app.whenReady().then(async () => {
  serveRenderer();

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
