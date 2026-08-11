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

Settings, projects and diffs go over HTTP rather than the socket, on purpose:
they are requests that can fail and need an answer, which is what a request is
for. The *result* is then broadcast as a `settings` message, so a second window
— or a `glaze` command in a terminal — never shows a stale model.

## Running it

From the repository root:

```
glaze-desktop.cmd            Windows
./glaze-desktop.sh           macOS and Linux
./glaze-desktop.sh ~/code/x  open a project on the way in
```

That is the short path and it handles the thing that otherwise bites: the shell
spawns `glaze serve` as a child process, and that child needs an interpreter
which can import `glaze`. Activating a virtual environment in your shell does
not help — Electron inherits environment variables, not activations. The
launcher passes the interpreter it used through `GLAZE_PYTHON`.

By hand, if you prefer:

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

Those two are read by the shell, not by the agent, so they are excluded from the
`GLAZE_*` config-override mechanism — otherwise setting `GLAZE_PYTHON` would be
read as a configuration key called `python` and refuse to start.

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
│ title bar · project ▾              model ◈ · settings ⚙│
├────────┬───────────────────────────┬───────────────────┤
│ session│ chat                      │ activity          │
│ changes├───────────────────────────┼───────────────────┤
│ tree   │ code · change set · tree  │ detail            │
├────────┴───────────────────────────┴───────────────────┤
│ status · branch ⎇ 3 · model                            │
└────────────────────────────────────────────────────────┘
```

- **Chat** streams tokens as they are produced and shows when the agent is
  working rather than only when it has finished.
- **Activity** lists every tool call, plan, reflection and background job as it
  happens, with the failing ones marked. Selecting one shows its arguments and
  its output in **Detail**.
- **Code** shows a file, with the line jumped to when you arrive from a search
  result.
- **Change set** is what the agent's last edit did — a real unified diff produced
  by the same code that wrote the files, unified or side by side.
- **Working tree** is what version control sees: every file that differs from
  HEAD, whoever changed it. Change sets show one edit; this shows where the
  project actually stands.
- **Changes** in the rail lists those files; clicking one narrows the diff to it.
- **Approvals** interrupt as a modal. Deny is focused by default, so a stray
  Enter is the safe answer, and "always allow" is offered only below high risk.

### Keys

| key | what it does |
| --- | --- |
| `⌘K` / `Ctrl-K` | command palette — commands, filenames, and `>` to search inside files |
| `⌘P` / `Ctrl-P` | projects: recents, pinned, and new |
| `⌘O` / `Ctrl-O` | open a folder |
| `⌘M` / `Ctrl-M` | change the model |
| `⌘,` / `Ctrl-,` | settings |
| `Esc` | close what is open, or stop the agent |

## Projects

`⌘P` opens the launcher: folders you have opened, most recent first, with pinned
ones held at the top. **New project** makes a directory, a README, a
`.gitignore` and a git repository, plus a template if you pick one — Python,
Node or C++. It refuses to write into a folder that already has anything in it.

The list lives in `<data_dir>/desktop/projects.json` and is the desktop's own
state. Removing an entry forgets the folder; it never deletes anything.

## Settings, models and providers

`⌘M` is the model; `⌘,` is everything else.

- **Model** lists every configured provider. Selecting one switches the agent
  immediately — the provider is rebuilt from configuration on the next request,
  not at the next restart. The model name is free text with the known ones
  offered, because a provider ships a new model more often than this ships a
  release. **Test** sends one trivial prompt and reports what came back, which
  is the only honest way to tell a wrong key from a sleeping server.
- **Roles** point parts of the agent at different models — a cheap one to
  summarise, a strong one to plan. **Fallbacks** are tried in order when the
  first one fails.
- **Providers** is the editor: type, model, endpoint, key. Keys are written to
  your config file and never sent back to the interface; the form shows the last
  four characters so a wrong key is distinguishable from a missing one. Leaving
  the field blank keeps the stored one.
- **Everything else** — agent behaviour, safety and permissions, memory,
  proactivity, voice, vision, logging — is a form generated from the config
  schema. Titles, help text, bounds and defaults come from
  `glaze/config/schema.py`, so the window cannot drift from what the file
  accepts. Changes are validated before anything is applied, applied to the
  running agent where that is possible, and the form says so when a restart is
  needed instead.

Saving writes the config file the settings came from, or creates the standard
one (`~/.config/glaze/config.yaml`) when you have never had one. The footer
shows which.

## Two things that must not be "simplified"

Both were bugs, both showed the same symptom — a black window — and neither
names itself in any log you would think to open.

**The interface is served from `glaze://app`, not `file://`.** A `file://`
document has the origin `null`, and Chromium refuses to fetch ES modules across
a null origin. Vite emits exactly one ES module as the entry point, so the whole
application fails to load and you are left looking at `backgroundColor`.
`main.ts` registers a privileged scheme and serves `dist/` through it, which
also gives the page a real origin for CSP to mean anything. Switching back to
`loadFile` reintroduces the black window.

**The preload is built as CommonJS, named `.cjs`.** Electron loads preload
scripts before the module system exists, so they cannot be ES modules. This
package is `"type": "module"`, which makes a plain `.js` file ESM — hence the
explicit `format: "cjs"` and `preload.cjs` in `vite.config.ts`. Without it the
bundle is CommonJS content in an `.mjs` file, every window starts with "require
is not defined in ES module scope", `window.glaze` never exists, and nothing
works.

Because the page has a real origin, every request to the agent is cross-origin:
the server answers `OPTIONS` preflights and echoes the allowed origin, and it
refuses any other origin outright. See `ALLOWED_ORIGINS` in
`glaze/server/transport.py` — it has to agree with `SCHEME` in `main.ts`.

## Why Electron and not a browser tab

The renderer never sees Node: context isolation on, node integration off, and a
preload that exposes eleven functions. What that buys over a web page is the
part that makes it feel like a tool — a native folder picker, a frameless
window with its own title bar, a child process it owns and cleans up, and no
address bar suggesting the agent is a website.

## The Agent API

The whole boundary, for anything that wants to drive the agent — a second
window, a script, an editor plugin. Every route needs `Authorization: Bearer
<token>` except `/api/health`, and the server refuses to bind off loopback.

| route | what it does |
| --- | --- |
| `GET /api/health` | is the agent up (no token) |
| `GET /api/state` | assistant, provider, model, project, counts |
| `GET /api/tree` | directory listing, `?path=`, `?depth=` |
| `GET /api/file` | one file as text, `?path=` |
| `GET /api/search` | filenames and lines, `?q=`, `?kind=all\|files\|content` |
| `GET /api/changes` · `GET /api/diff?id=` | change sets the edit skill applied |
| `GET /api/git` · `GET /api/git/diff` | branch, working-tree status, diffs |
| `GET /api/tools` · `GET /api/skills` | the catalogue |
| `GET /api/sessions` · `GET\|POST /api/session` | conversations |
| `GET /api/projects` · `POST /api/projects` | recents; create, pin, forget |
| `POST /api/project` | move the agent to a folder |
| `GET /api/config` · `POST /api/config` | sections with their schema; patch and save |
| `GET /api/providers` · `POST /api/providers` | select, set model, save, remove, roles, fallbacks, test |
| `GET /api/suggestions` | what the trigger engine is proposing |
| `WS /ws` | the conversation and the event stream |

Reads are a projection of state the agent already owns — nothing is cached, so
two sources of truth can never disagree. Every path parameter is resolved and
checked against the project root before anything is read; `..` is a 403, not a
file. Anything that changes the *machine* goes through the agent's tools, with
its permissions and its approvals: the UI has no privileged path to the
filesystem or the shell.
