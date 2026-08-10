# Writing a skill

A skill is a folder of related tools plus the metadata a user needs to decide
whether to trust it. Skills are the unit of distribution *and* the unit of
permission: enabling one grants its declared capabilities, disabling one removes
all of its tools atomically.

**Adding a skill never requires touching the core.**

## The smallest useful skill

Drop this at `~/.local/share/glaze/skills/coffee/skill.py`:

```python
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext
from pydantic import Field


class BrewTool(Tool):
    name = "brew"
    description = "Start the coffee machine. Returns when brewing begins."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.MEDIUM
    examples = ("make me a coffee", "start a double espresso")

    class Args(ToolArgs):
        strength: int = Field(default=2, ge=1, le=3, description="1 mild … 3 strong")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        host = ctx.setting("host", "coffee.local")
        await ctx.http.post(f"http://{host}/brew", json={"strength": args.strength})
        return f"Brewing at strength {args.strength}."


class CoffeeSkill(Skill):
    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="coffee",
            description="Control the office coffee machine.",
            version="1.0.0",
            permissions=frozenset({Permission.NETWORK}),
            examples=("make me a coffee",),
        )

    def build_tools(self):
        return [BrewTool()]


SKILL = CoffeeSkill()
```

```bash
glaze skills            # coffee   ok   1
glaze run "make me a strong coffee"
```

## Writing the description

The `description` is the only thing the model sees. It is a prompt, not
documentation:

- **Say when to use it**, not just what it does. *"Current date and time. Use
  this before any reasoning about 'today' or deadlines — never guess the date."*
- **Say what it costs.** *"Costs a model call — prefer `browser.fetch` when you
  need the raw text."*
- **Give examples.** `examples = ("how's the weather?", "do I need a jacket?")`
  are appended to the catalogue entry and measurably improve tool selection.

Keep the first sentence tight: several places show only the headline.

## Arguments

Argument models are Pydantic, and `extra="forbid"` is deliberate. When a model
hallucinates a parameter you want a precise error fed back as an observation
("unexpected argument `recursive`") rather than a silently ignored intent.

```python
class Args(ToolArgs):
    path: str = Field(description="Absolute or ~-relative path.")
    max_lines: int | None = Field(default=None, ge=1, description="Stop after N lines.")
    mode: Literal["fast", "thorough"] = "fast"
```

Field descriptions become part of the JSON schema. Nested models are inlined
automatically, because several function-calling APIs reject `$ref`.

## The decorator style

For simple tools, derive the schema from the signature:

```python
from glaze.tools.base import tool
from glaze.core.types import Permission, RiskLevel

@tool(description="Count lines in a file.",
      permissions={Permission.FILESYSTEM_READ},
      risk=RiskLevel.SAFE)
async def count_lines(path: str, encoding: str = "utf-8") -> int:
    from pathlib import Path
    return len(Path(path).expanduser().read_text(encoding).splitlines())
```

A parameter named `ctx` receives the `ToolContext` and is hidden from the model.
Sync functions run in a worker thread automatically.

Register with `SimpleSkill`, which needs no subclass:

```python
from glaze.skills.base import SimpleSkill, SkillManifest

SKILL = SimpleSkill(
    SkillManifest(name="lines", description="Line counting."),
    [count_lines()],
)
```

## Declaring risk and permissions

These are what stand between the model and the machine. Be honest.

| risk | meaning | example |
| --- | --- | --- |
| `SAFE` | read-only, no side effects | get the time |
| `LOW` | trivially reversible | write a scratch file |
| `MEDIUM` | meaningful side effects | move files, open an app |
| `HIGH` | hard to reverse or externally visible | delete files, send email |
| `CRITICAL` | potentially destructive | format a disk |

The safety policy may *escalate* risk from the arguments — a `MEDIUM`
`shell.run` becomes `CRITICAL` when the command is `rm -rf /` — but it never
de-escalates. Under-declaring is a real hole.

Also set `parallel_safe = False` for anything touching shared state: the mouse,
the keyboard, the clipboard, a file being appended to.

## Lifecycle and configuration

```python
class WeatherSkill(Skill):
    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)          # populates self.settings
        self._http = ctx.http             # shared pooled client
        if not self.settings.get("api_key"):
            self.mark_unavailable("no API key configured")

    async def teardown(self) -> None:
        ...                               # release sockets, processes

    async def health(self) -> tuple[bool, str]:
        return True, "using open-meteo"   # shown by `glaze doctor`
```

Settings come from your config:

```yaml
skills:
  settings:
    coffee:
      host: kitchen-machine.local
```

`mark_unavailable` is the right call for missing credentials: the skill still
loads, `glaze doctor` explains what is missing, and each tool can raise its own
actionable error. Raising `SkillLoadError` from `setup` refuses to load at all.

Skills receive configuration, events, HTTP, the LLM and memory. They do **not**
receive the tool executor or the safety policy — a skill cannot invoke other
tools or widen its own permissions.

## Optional dependencies

**Never import a heavy package at module scope.** A skill that imports
`pyautogui` at the top breaks on every headless machine.

```python
from glaze.core.optional import require, have

async def execute(self, args, ctx):
    gui = require("pyautogui", feature="desktop control", extra="desktop")
    ...
```

`require` raises `DependencyMissing` with an actionable `pip install` hint,
which the executor turns into an observation the model can act on. Declare the
packages in the manifest so `glaze skills <name>` can show them:

```python
requires=("pyautogui", "pygetwindow"),
extra="desktop",
```

## Returning results

Return anything JSON-able; dicts and lists are serialised for the model. Two
conventions pay off:

- include a `summary` string — the offline provider and several UI surfaces use
  it directly;
- raise `ToolExecutionError` with a message that says how to fix the problem.
  *"{path} is a directory — use filesystem.list_directory"* saves a turn;
  *"error"* wastes one.

For artifacts (screenshots, downloads), return a `ToolResult` so file paths
reach the UI:

```python
return ToolResult.success(self.qualified_name, payload, artifacts=[str(path)])
```

## Testing

```python
async def test_brew():
    from glaze.core.http import FakeHttpClient

    http = FakeHttpClient().route("POST /brew", {"ok": True})
    skill = CoffeeSkill()
    await skill.setup(SkillContext(settings={"host": "test"}, http=http))
    tool = skill.tools[0]

    result = await tool.execute(tool.Args(strength=3), ToolContext(http=http))
    assert "strength 3" in result
```

Tools are plain objects — no registry, executor or app needed.

## Hot reload

```yaml
skills:
  hot_reload: true
```

Glaze watches `skills.paths` and reloads changed files without a restart. Useful
while iterating; leave it off in normal use.

## Distributing a skill

Publish a package exposing an entry point:

```toml
[project.entry-points."glaze.skills"]
coffee = "glaze_coffee:SKILL"
```

Installing the package makes the skill available. Users control it exactly like
a built-in:

```yaml
skills:
  enabled: ["*"]
  disabled: ["coffee"]
```

## Checklist

- [ ] description written for the model, with `examples`
- [ ] risk declared honestly; `parallel_safe = False` if it touches shared state
- [ ] permissions declared on tools *and* the manifest
- [ ] heavy imports inside tool bodies
- [ ] errors say how to fix the problem
- [ ] `health()` explains any degraded state
- [ ] `teardown()` releases resources
