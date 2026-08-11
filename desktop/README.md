# Glaze Desktop

The same agent as the CLI, in a window. `glaze chat` and Glaze Desktop are two
front ends over one runtime — neither is a reimplementation of the other, and a
capability added to the agent appears in both without either being touched.

```
Desktop UI (React + Electron)
        ↓  JSON over WebSocket + HTTP  ── the only boundary
Agent API            glaze/server/
        ↓
Agent runtime        glaze/runtime, glaze/agent
        ↓
Planner / model      glaze/planner, glaze/llm
        ↓
Tools → Skills       glaze/tools, glaze/skills
        ↓
Computer / files / shell
```

The UI holds no agent logic. It renders a stream of facts and sends five verbs
back — prompt, cancel, approve, open project, ping. Anything it needs to know is
in `glaze/server/protocol.py`, and nothing else crosses the line.

## Running it

The shell spawns `glaze serve` itself, so the agent must be importable by the
interpreter it launches.

```bash
pip install -e .          # from the repository root
cd desktop
npm install
npm start                 # build, then open the window
```

Development, with hot reload on the renderer:

```bash
npm run dev
```

| variable | what it does |
| --- | --- |
| `GLAZE_PYTHON` | interpreter to run the agent with (default `python3`) |
| `GLAZE_CWD` | working directory for the agent process (default your home) |

## Running the agent separately

The desktop app is not privileged. Anything it can do, a terminal can:

```bash
glaze serve --port 8765
# → Agent API on http://127.0.0.1:8765
#   token: ...
```

Loopback only, and every request needs the token minted at startup. That is not
ceremony: the process on the other end can run shell commands, and an
unauthenticated local port that does that is a hole.

## The window

```
┌────────────────────────────────────────────────────────┐
│ title bar · project                                    │
├────────┬───────────────────────────┬───────────────────┤
│ rail   │ chat                      │ activity          │
│ ·      ├───────────────────────────┼───────────────────┤
│ tree   │ code / diff               │ detail            │
├────────┴───────────────────────────┴───────────────────┤
│ status                                                 │
└────────────────────────────────────────────────────────┘
```

- **Chat** streams tokens as they are produced and shows when the agent is
  working rather than only when it has finished.
- **Activity** lists every tool call, plan, reflection and background job as it
  happens, with the failing ones marked. Selecting one shows its arguments and
  its output in **Detail**.
- **Code / Diff** shows a file, or the change set the agent just applied — a
  real unified diff produced by the same code that wrote the files.
- **Approvals** interrupt as a modal. Deny is focused by default, so a stray
  Enter is the safe answer, and "always allow" is offered only below high risk.
- **⌘O / Ctrl-O** opens a project; **Esc** stops the agent.

## Why Electron and not a browser tab

The renderer never sees Node: context isolation on, node integration off, and a
preload that exposes eleven functions. What that buys over a web page is the
part that makes it feel like a tool — a native folder picker, a frameless
window with its own title bar, a child process it owns and cleans up, and no
address bar suggesting the agent is a website.
