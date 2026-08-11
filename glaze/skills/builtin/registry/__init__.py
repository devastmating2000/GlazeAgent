"""The Windows registry.

Loaded everywhere, useful only on Windows: the tools report that plainly rather
than disappearing from the catalogue, because "I can't do that on Linux" is a
better answer than a tool that silently does not exist.

Reads and writes are separate permissions, and writes are CRITICAL. That is not
caution theatre — a wrong value under ``HKLM\\SYSTEM`` can stop a machine
booting, and unlike a file there is no copy of the old value unless something
takes one first. Every write here snapshots the previous value into the rollback
journal, so ``undo.revert`` can put it back.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Short names the model (and users) actually say, mapped to the real hives.
HIVES = {
    "HKCU": "HKEY_CURRENT_USER",
    "HKLM": "HKEY_LOCAL_MACHINE",
    "HKCR": "HKEY_CLASSES_ROOT",
    "HKU": "HKEY_USERS",
    "HKCC": "HKEY_CURRENT_CONFIG",
}

#: Paths where a wrong write breaks the machine rather than an application.
_DANGEROUS = (
    r"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Services",
    r"HKEY_LOCAL_MACHINE\SYSTEM\Setup",
    r"HKEY_LOCAL_MACHINE\SAM",
    r"HKEY_LOCAL_MACHINE\SECURITY",
)


def _winreg() -> Any:
    if platform_name() != "windows":
        raise ToolExecutionError(
            "the registry only exists on Windows — this machine is running "
            f"{platform_name()}"
        )
    try:
        import winreg
    except ImportError as exc:  # pragma: no cover - Windows only
        raise ToolExecutionError("winreg is unavailable in this interpreter") from exc
    return winreg


def _split(path: str) -> tuple[Any, str]:
    """``HKCU\\Software\\X`` → (open hive handle, ``Software\\X``)."""
    winreg = _winreg()
    cleaned = path.replace("/", "\\").strip("\\")
    head, _, tail = cleaned.partition("\\")
    hive_name = HIVES.get(head.upper(), head.upper())
    handle = getattr(winreg, hive_name, None)
    if handle is None:
        raise ToolExecutionError(
            f"unknown registry hive {head!r} — expected one of {', '.join(HIVES)}"
        )
    return handle, tail


def _full_path(path: str) -> str:
    head, _, tail = path.replace("/", "\\").strip("\\").partition("\\")
    return f"{HIVES.get(head.upper(), head.upper())}\\{tail}"


class _RegistryTool(Tool):
    tags = ("registry", "windows", "system")
    parallel_safe = True

    async def health(self) -> tuple[bool, str]:
        if platform_name() != "windows":
            return False, "registry tools only work on Windows"
        return True, ""


class ReadValueTool(_RegistryTool):
    name = "read"
    description = "Read one registry value, with its type."
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.REGISTRY_READ})
    examples = ("what's the Windows product name?",)

    class Args(ToolArgs):
        path: str = Field(description=r"Key path, e.g. HKCU\Software\Microsoft\Windows.")
        name: str = Field(default="", description="Value name; empty reads the default value.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        winreg = _winreg()
        hive, subkey = _split(args.path)

        def _read() -> tuple[Any, int]:
            with winreg.OpenKey(hive, subkey) as key:
                return winreg.QueryValueEx(key, args.name)

        try:
            value, kind = await to_thread(_read)
        except FileNotFoundError as exc:
            raise ToolExecutionError(
                f"no value {args.name or '(default)'!r} under {_full_path(args.path)}"
            ) from exc
        except PermissionError as exc:
            raise ToolExecutionError(
                f"not permitted to read {_full_path(args.path)} — this key needs administrator rights"
            ) from exc
        return {
            "path": _full_path(args.path),
            "name": args.name or "(default)",
            "type": _type_name(kind),
            "value": value if isinstance(value, (str, int)) else str(value),
            "summary": f"{args.name or '(default)'} = {value}",
        }


class ListKeyTool(_RegistryTool):
    name = "list"
    description = "List the sub-keys and values directly under a registry key."
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.REGISTRY_READ})
    examples = ("what's under HKCU\\Software?",)

    class Args(ToolArgs):
        path: str
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        winreg = _winreg()
        hive, subkey = _split(args.path)

        def _enumerate() -> tuple[list[str], list[dict[str, Any]]]:
            subkeys: list[str] = []
            values: list[dict[str, Any]] = []
            with winreg.OpenKey(hive, subkey) as key:
                count_keys, count_values, _ = winreg.QueryInfoKey(key)
                for index in range(min(count_keys, args.limit)):
                    subkeys.append(winreg.EnumKey(key, index))
                for index in range(min(count_values, args.limit)):
                    name, value, kind = winreg.EnumValue(key, index)
                    values.append(
                        {
                            "name": name or "(default)",
                            "type": _type_name(kind),
                            "value": value if isinstance(value, (str, int)) else str(value),
                        }
                    )
            return subkeys, values

        try:
            subkeys, values = await to_thread(_enumerate)
        except FileNotFoundError as exc:
            raise ToolExecutionError(f"no registry key at {_full_path(args.path)}") from exc

        return {
            "path": _full_path(args.path),
            "subkeys": subkeys,
            "values": values,
            "summary": "\n".join(
                [f"[{name}]" for name in subkeys]
                + [f"{v['name']} ({v['type']}) = {v['value']}" for v in values]
            )
            or "(empty key)",
        }


class SearchRegistryTool(_RegistryTool):
    name = "search"
    description = (
        "Search key and value names beneath a starting key. Depth-limited, "
        "because the registry is large enough to search forever."
    )
    risk = RiskLevel.LOW
    permissions = frozenset({Permission.REGISTRY_READ})
    timeout = 120.0

    class Args(ToolArgs):
        path: str
        query: str
        max_depth: int = Field(default=3, ge=1, le=8)
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        winreg = _winreg()
        hive, subkey = _split(args.path)
        needle = args.query.lower()

        def _walk() -> list[dict[str, Any]]:
            hits: list[dict[str, Any]] = []
            stack = [(subkey, 0)]
            while stack and len(hits) < args.limit:
                current, depth = stack.pop()
                try:
                    with winreg.OpenKey(hive, current) as key:
                        count_keys, count_values, _ = winreg.QueryInfoKey(key)
                        for index in range(count_values):
                            name, value, _kind = winreg.EnumValue(key, index)
                            haystack = f"{name} {value}".lower()
                            if needle in haystack:
                                hits.append(
                                    {"key": current, "name": name, "value": str(value)[:200]}
                                )
                        if depth < args.max_depth:
                            for index in range(count_keys):
                                child = winreg.EnumKey(key, index)
                                if needle in child.lower():
                                    hits.append({"key": f"{current}\\{child}", "name": "", "value": ""})
                                stack.append((f"{current}\\{child}", depth + 1))
                except OSError:
                    continue  # unreadable keys are normal; skip rather than fail
            return hits

        hits = await to_thread(_walk)
        return {
            "query": args.query,
            "count": len(hits),
            "matches": hits,
            "summary": "\n".join(
                f"{hit['key']}\\{hit['name']}" + (f" = {hit['value']}" if hit["value"] else "")
                for hit in hits
            )
            or f"Nothing under {_full_path(args.path)} mentions {args.query!r}.",
        }


class WriteValueTool(_RegistryTool):
    name = "write"
    description = (
        "Set a registry value, creating the key if needed. The previous value is "
        "recorded first so undo.revert can restore it."
    )
    risk = RiskLevel.CRITICAL
    parallel_safe = False
    permissions = frozenset({Permission.REGISTRY_READ, Permission.REGISTRY_WRITE})

    class Args(ToolArgs):
        path: str
        name: str
        value: str
        type: str = Field(default="REG_SZ", pattern="^(REG_SZ|REG_DWORD|REG_EXPAND_SZ)$")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        winreg = _winreg()
        full = _full_path(args.path)
        if any(full.upper().startswith(danger.upper()) for danger in _DANGEROUS):
            raise ToolExecutionError(
                f"refusing to write under {full} — a wrong value there can stop the "
                "machine booting. Edit it by hand if you are certain."
            )
        hive, subkey = _split(args.path)
        kind = getattr(winreg, args.type)
        value: Any = int(args.value) if args.type == "REG_DWORD" else args.value

        def _previous() -> Any:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    return winreg.QueryValueEx(key, args.name)[0]
            except OSError:
                return None

        def _write() -> None:
            with winreg.CreateKey(hive, subkey) as key:
                winreg.SetValueEx(key, args.name, 0, kind, value)

        old = await to_thread(_previous)
        try:
            await to_thread(_write)
        except PermissionError as exc:
            raise ToolExecutionError(
                f"not permitted to write {full} — this key needs administrator rights"
            ) from exc

        if ctx.journal is not None:
            async def _restore() -> None:
                if old is None:
                    await to_thread(_delete_value, winreg, hive, subkey, args.name)
                else:
                    def _put() -> None:
                        with winreg.CreateKey(hive, subkey) as key:
                            winreg.SetValueEx(key, args.name, 0, kind, old)

                    await to_thread(_put)

            ctx.journal.record(
                f"set {full}\\{args.name} (was {old!r})", _restore, tool=self.qualified_name
            )
        return f"Set {full}\\{args.name} = {value}."


class DeleteValueTool(_RegistryTool):
    name = "delete"
    description = "Delete a registry value. The old value is recorded so it can be restored."
    risk = RiskLevel.CRITICAL
    parallel_safe = False
    permissions = frozenset({Permission.REGISTRY_READ, Permission.REGISTRY_WRITE})

    class Args(ToolArgs):
        path: str
        name: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        winreg = _winreg()
        full = _full_path(args.path)
        if any(full.upper().startswith(danger.upper()) for danger in _DANGEROUS):
            raise ToolExecutionError(f"refusing to delete values under {full}")
        hive, subkey = _split(args.path)

        def _read_then_delete() -> tuple[Any, int]:
            with winreg.OpenKey(hive, subkey, 0, winreg.KEY_ALL_ACCESS) as key:
                previous = winreg.QueryValueEx(key, args.name)
                winreg.DeleteValue(key, args.name)
                return previous

        try:
            old, kind = await to_thread(_read_then_delete)
        except FileNotFoundError as exc:
            raise ToolExecutionError(f"no value {args.name!r} under {full}") from exc

        if ctx.journal is not None:
            async def _restore() -> None:
                def _put() -> None:
                    with winreg.CreateKey(hive, subkey) as key:
                        winreg.SetValueEx(key, args.name, 0, kind, old)

                await to_thread(_put)

            ctx.journal.record(
                f"deleted {full}\\{args.name}", _restore, tool=self.qualified_name
            )
        return f"Deleted {full}\\{args.name} (was {old!r})."


def _delete_value(winreg: Any, hive: Any, subkey: str, name: str) -> None:
    with winreg.OpenKey(hive, subkey, 0, winreg.KEY_ALL_ACCESS) as key:
        winreg.DeleteValue(key, name)


def _type_name(kind: int) -> str:
    try:
        import winreg
    except ImportError:  # pragma: no cover - non-Windows
        return str(kind)
    for attribute in dir(winreg):
        if attribute.startswith("REG_") and getattr(winreg, attribute) == kind:
            return attribute
    return str(kind)


class RegistrySkill(Skill):
    """Read and (carefully) write the Windows registry."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="registry",
            description="Read, search and edit the Windows registry.",
            version="1.0.0",
            permissions=frozenset({Permission.REGISTRY_READ, Permission.REGISTRY_WRITE}),
            examples=(
                "what's in HKCU\\Software\\Microsoft?",
                "find registry entries mentioning Steam",
            ),
            tags=("windows", "system", "registry"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ReadValueTool(),
            ListKeyTool(),
            SearchRegistryTool(),
            WriteValueTool(),
            DeleteValueTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        if platform_name() != "windows":
            return False, f"not applicable on {platform_name()}"
        return True, "registry available"


SKILL = RegistrySkill()

__all__ = ["HIVES", "SKILL", "RegistrySkill"]
