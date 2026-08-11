"""Docker: see what is running, read logs, start and stop containers.

Inspection is separated from control, as everywhere else in Glaze: listing
containers needs only ``system.info``, while starting, stopping and removing
need ``process.control`` and are confirmed first — stopping the wrong container
takes a service down.

``docker exec`` deliberately requires ``shell.exec`` as well: it is arbitrary
command execution, merely inside a container.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Go-template that emits one JSON object per line, so output parses exactly.
_PS_FORMAT = "{{json .}}"


async def _docker(*args: str, timeout: float = 60.0) -> Any:
    if not shutil.which("docker"):
        raise ToolExecutionError(
            "docker is not installed or not on PATH. See https://docs.docker.com/get-docker/"
        )
    result = await run(["docker", *args], timeout=timeout)
    if not result.ok:
        detail = result.stderr.strip() or result.stdout.strip()
        if "permission denied" in detail.lower():
            raise ToolExecutionError(
                "the docker daemon refused the connection (permission denied). "
                "Add your user to the `docker` group, or start Docker Desktop."
            )
        if "cannot connect" in detail.lower() or "daemon" in detail.lower():
            raise ToolExecutionError("the docker daemon is not running")
        raise ToolExecutionError(f"docker: {detail[:400]}")
    return result


def _parse_lines(stdout: str) -> list[dict[str, Any]]:
    entries = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


class DockerPsTool(Tool):
    name = "containers"
    description = "List containers with their image, status and published ports."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "docker")
    examples = ("what containers are running?", "is postgres up?")

    class Args(ToolArgs):
        all: bool = Field(default=False, description="Include stopped containers.")
        filter: str | None = Field(default=None, description="Only names containing this.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["ps", "--format", _PS_FORMAT]
        if args.all:
            command.append("--all")
        result = await _docker(*command)

        containers = []
        for entry in _parse_lines(result.stdout):
            name = entry.get("Names", "")
            if args.filter and args.filter.lower() not in name.lower():
                continue
            containers.append(
                {
                    "name": name,
                    "id": entry.get("ID", "")[:12],
                    "image": entry.get("Image"),
                    "status": entry.get("Status"),
                    "state": entry.get("State"),
                    "ports": entry.get("Ports", ""),
                }
            )
        return {
            "count": len(containers),
            "containers": containers,
            "summary": "\n".join(
                f"{c['name']:<24} {c['image']:<28} {c['status']}" for c in containers[:30]
            )
            or ("No containers." if args.all else "No running containers."),
        }


class DockerImagesTool(Tool):
    name = "images"
    description = "List local images with their size and age."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "docker")

    class Args(ToolArgs):
        filter: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        result = await _docker("images", "--format", _PS_FORMAT)
        images = []
        for entry in _parse_lines(result.stdout):
            repository = entry.get("Repository", "")
            if args.filter and args.filter.lower() not in repository.lower():
                continue
            images.append(
                {
                    "repository": repository,
                    "tag": entry.get("Tag"),
                    "id": entry.get("ID", "")[:12],
                    "size": entry.get("Size"),
                    "created": entry.get("CreatedSince"),
                }
            )
        return {
            "count": len(images),
            "images": images,
            "summary": "\n".join(
                f"{i['repository']}:{i['tag']:<16} {i['size']:>10}  {i['created']}"
                for i in images[:30]
            )
            or "No images.",
        }


class DockerLogsTool(Tool):
    name = "logs"
    description = "Read a container's recent log output — the first place to look when something is broken."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "docker")
    examples = ("why did the api container crash?",)

    class Args(ToolArgs):
        container: str = Field(description="Container name or id.")
        lines: int = Field(default=100, ge=1, le=2000)
        since: str | None = Field(default=None, description="e.g. '10m', '1h'.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["logs", "--tail", str(args.lines)]
        if args.since:
            command += ["--since", args.since]
        command.append(args.container)
        result = await _docker(*command, timeout=90)
        # Docker writes container stderr to our stderr; both are wanted here.
        body = (result.stdout + result.stderr).strip()
        return {
            "container": args.container,
            "lines": len(body.splitlines()),
            "logs": body[:20000],
            "summary": "\n".join(body.splitlines()[-40:]) or "(no output)",
        }


class DockerInspectTool(Tool):
    name = "inspect"
    description = "Full configuration and state of a container or image."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "docker")

    class Args(ToolArgs):
        target: str = Field(description="Container or image name/id.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        result = await _docker("inspect", args.target)
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ToolExecutionError("could not parse docker inspect output") from exc
        if not data:
            raise ToolExecutionError(f"nothing found named {args.target!r}")

        entry = data[0]
        state = entry.get("State", {})
        config = entry.get("Config", {})
        return {
            "name": entry.get("Name", "").lstrip("/"),
            "image": config.get("Image"),
            "status": state.get("Status"),
            "started_at": state.get("StartedAt"),
            "restart_count": entry.get("RestartCount"),
            "env": config.get("Env", [])[:40],
            "mounts": [m.get("Destination") for m in entry.get("Mounts", [])],
            "summary": f"{entry.get('Name', '').lstrip('/')}: {state.get('Status')} "
            f"(image {config.get('Image')})",
        }


class DockerStatsTool(Tool):
    name = "stats"
    description = "Live CPU, memory and network usage per running container."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "docker")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        result = await _docker("stats", "--no-stream", "--format", _PS_FORMAT, timeout=60)
        rows = [
            {
                "name": e.get("Name"),
                "cpu": e.get("CPUPerc"),
                "memory": e.get("MemUsage"),
                "memory_percent": e.get("MemPerc"),
                "network": e.get("NetIO"),
            }
            for e in _parse_lines(result.stdout)
        ]
        return {
            "count": len(rows),
            "stats": rows,
            "summary": "\n".join(
                f"{r['name']:<24} cpu {r['cpu']:<8} mem {r['memory']}" for r in rows
            )
            or "No running containers.",
        }


class DockerControlTool(Tool):
    name = "control"
    description = (
        "Start, stop or restart a container. Stopping the wrong one takes a "
        "service down, so this is confirmed first."
    )
    permissions = frozenset({Permission.PROCESS_CONTROL})
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 180.0
    tags = ("development", "docker")

    class Args(ToolArgs):
        container: str
        action: Literal["start", "stop", "restart", "pause", "unpause"]

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        result = await _docker(args.action, args.container, timeout=180)
        return {
            "container": args.container,
            "action": args.action,
            "summary": f"{args.action.title()}ed {args.container}.",
            "output": result.stdout.strip(),
        }


class DockerExecTool(Tool):
    name = "exec"
    description = (
        "Run a command inside a running container. This is arbitrary code "
        "execution, so it needs shell permission as well as docker access."
    )
    permissions = frozenset({Permission.SHELL_EXEC, Permission.PROCESS_CONTROL})
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 120.0
    tags = ("development", "docker")

    class Args(ToolArgs):
        container: str
        command: str = Field(description="Command line to run inside the container.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import shlex

        try:
            parts = shlex.split(args.command)
        except ValueError as exc:
            raise ToolExecutionError(f"could not parse the command: {exc}") from exc
        if not parts:
            raise ToolExecutionError("empty command")

        result = await run(["docker", "exec", args.container, *parts], timeout=120)
        return {
            "container": args.container,
            "command": args.command,
            "exit_code": result.exit_code,
            "stdout": result.stdout[:20000],
            "stderr": result.stderr[:4000],
        }


class DockerSkill(Skill):
    """Containers: inspect, diagnose, control."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="docker",
            description="List containers and images, read logs, inspect state and "
            "start/stop containers.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.SYSTEM_INFO, Permission.PROCESS_CONTROL, Permission.SHELL_EXEC}
            ),
            examples=(
                "what containers are running?",
                "show me the logs for the api container",
                "restart postgres",
            ),
            tags=("development", "docker"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            DockerPsTool(),
            DockerImagesTool(),
            DockerLogsTool(),
            DockerInspectTool(),
            DockerStatsTool(),
            DockerControlTool(),
            DockerExecTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        if not shutil.which("docker"):
            return False, "docker is not installed"
        result = await run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=15)
        if result.ok:
            return True, f"docker daemon {result.stdout.strip()}"
        return False, "docker is installed but the daemon is not reachable"


SKILL = DockerSkill()

__all__ = ["SKILL", "DockerSkill"]
