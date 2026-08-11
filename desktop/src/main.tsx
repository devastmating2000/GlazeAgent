/**
 * The renderer entry point.
 *
 * The error boundary is not ceremony. A React app that throws during its first
 * render unmounts the whole tree, and what the user sees is the window's
 * background colour — a black rectangle with no message, no console, and no way
 * to tell it apart from "the app did not load at all". Catching it and printing
 * the error is the difference between a bug report and a shrug.
 */

import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

class Boundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    // Goes to the main process too, which writes it to the terminal the shell
    // was started from — the only place someone looking at a broken window can
    // read it without opening devtools.
    console.error("Glaze Desktop failed to render", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="boot failed">
        <div className="mark large">◆</div>
        <h1>The interface hit an error</h1>
        <pre className="code">
          {this.state.error.message}
          {"\n\n"}
          {this.state.error.stack}
        </pre>
        <p className="muted">
          The agent itself is unaffected — <code>glaze chat</code> still works in a terminal.
        </p>
      </div>
    );
  }
}

/**
 * The bridge the preload script installs.
 *
 * If it is missing, every call into it throws and the window goes blank. Saying
 * so plainly beats a TypeError about `handshake` of undefined.
 */
function Missing() {
  return (
    <div className="boot failed">
      <div className="mark large">◆</div>
      <h1>This page is not running inside Glaze Desktop</h1>
      <p className="muted">
        The preload bridge is not present, so there is no agent to talk to. Start the app with
        <code> ./glaze-desktop.sh</code> or <code>glaze-desktop.cmd</code> rather than opening
        the built page directly.
      </p>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Boundary>{window.glaze ? <App /> : <Missing />}</Boundary>
  </React.StrictMode>
);
