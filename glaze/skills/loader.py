"""Skill discovery, loading and hot reload.

Three sources, in order:

1. **built-in** — packages under :mod:`glaze.skills.builtin`;
2. **user directories** — every folder in ``skills.paths`` containing a
   ``skill.py`` or ``__init__.py`` that exposes ``SKILL`` or a :class:`Skill`
   subclass;
3. **entry points** — third-party distributions publishing to the
   ``glaze.skills`` group.

A skill that fails to import, set up, or whose optional dependencies are missing
is logged and skipped.  One broken plugin must never stop the assistant from
starting.
"""

from __future__ import annotations

import asyncio
import fnmatch
import importlib
import importlib.util
import inspect
import pkgutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from glaze.config.schema import SkillsConfig
from glaze.core.errors import SkillLoadError
from glaze.observability.logging import get_logger
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.registry import ToolRegistry

_log = get_logger("skills.loader")

BUILTIN_PACKAGE = "glaze.skills.builtin"
ENTRY_POINT_GROUP = "glaze.skills"


@dataclass(slots=True)
class LoadedSkill:
    """A skill that made it into the registry."""

    skill: Skill
    manifest: SkillManifest
    tool_names: list[str] = field(default_factory=list)
    module: str = ""
    source: str = "builtin"

    @property
    def name(self) -> str:
        return self.manifest.name


@dataclass(slots=True)
class SkillLoadFailure:
    name: str
    error: str
    source: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "error": self.error, "source": self.source}


class SkillLoader:
    """Discovers skills, wires their tools into a :class:`ToolRegistry`."""

    def __init__(
        self,
        registry: ToolRegistry,
        config: SkillsConfig | None = None,
        *,
        context_factory: Any = None,
    ) -> None:
        self.registry = registry
        self.config = config or SkillsConfig()
        self._context_factory = context_factory or (lambda name, settings: SkillContext(settings=settings))
        self.loaded: dict[str, LoadedSkill] = {}
        self.failures: list[SkillLoadFailure] = []
        #: Module name → source file, for skills loaded from a path.
        #: ``importlib.reload`` cannot re-find those, so reload re-executes the file.
        self._module_paths: dict[str, Path] = {}

    # -- discovery --------------------------------------------------------- #
    def discover(self) -> list[tuple[str, Any, str]]:
        """Return ``(module_name, skill_object_or_class, source)`` triples."""
        found: list[tuple[str, Any, str]] = []
        if self.config.autoload_builtin:
            found.extend(self._discover_builtin())
        found.extend(self._discover_directories(self.config.paths))
        found.extend(self._discover_entry_points())
        return found

    def _discover_builtin(self) -> list[tuple[str, Any, str]]:
        results: list[tuple[str, Any, str]] = []
        try:
            package = importlib.import_module(BUILTIN_PACKAGE)
        except ImportError as exc:  # pragma: no cover - packaging error
            _log.error("cannot import builtin skills", extra={"error": str(exc)})
            return results
        for info in pkgutil.iter_modules(package.__path__):
            module_name = f"{BUILTIN_PACKAGE}.{info.name}"
            candidate = self._import_skill(module_name)
            if candidate is not None:
                results.append((module_name, candidate, "builtin"))
        return results

    def _discover_directories(self, paths: Iterable[Path]) -> list[tuple[str, Any, str]]:
        results: list[tuple[str, Any, str]] = []
        for raw in paths:
            root = Path(raw).expanduser()
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                module_path: Path | None = None
                if entry.is_dir():
                    for candidate in ("skill.py", "__init__.py"):
                        if (entry / candidate).is_file():
                            module_path = entry / candidate
                            break
                elif entry.suffix == ".py" and not entry.name.startswith("_"):
                    module_path = entry
                if module_path is None:
                    continue
                module_name = f"glaze_skill_{entry.stem.replace('-', '_')}"
                obj = self._import_path(module_name, module_path)
                if obj is not None and (
                    isinstance(obj, Skill)
                    or (isinstance(obj, type) and issubclass(obj, Skill))
                ):
                    results.append((module_name, obj, str(entry)))
        return results

    def _discover_entry_points(self) -> list[tuple[str, Any, str]]:
        results: list[tuple[str, Any, str]] = []
        try:
            from importlib.metadata import entry_points

            for entry in entry_points(group=ENTRY_POINT_GROUP):
                try:
                    loaded = entry.load()
                except Exception as exc:  # noqa: BLE001
                    self.failures.append(SkillLoadFailure(entry.name, str(exc), "entry_point"))
                    continue
                results.append((entry.name, loaded, "entry_point"))
        except Exception as exc:  # noqa: BLE001 # pragma: no cover
            _log.debug("entry point discovery skipped", extra={"error": str(exc)})
        return results

    def _import_skill(self, module_name: str) -> Any:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - a bad skill must not stop startup
            self.failures.append(SkillLoadFailure(module_name, str(exc), module_name))
            # Not "module": logging reserves that attribute on LogRecord, and
            # colliding with it raises — turning a skill import failure into a
            # crash at exactly the moment resilience matters most.
            _log.warning(
                "skill import failed", extra={"skill_module": module_name, "error": str(exc)}
            )
            return None
        return _extract_skill(module)

    def _import_path(self, module_name: str, path: Path) -> Any:
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise SkillLoadError(f"cannot build import spec for {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001
            self.failures.append(SkillLoadFailure(path.stem, str(exc), str(path)))
            _log.warning("skill import failed", extra={"path": str(path), "error": str(exc)})
            return None
        self._module_paths[module_name] = path
        return _extract_skill(module)

    # -- loading ----------------------------------------------------------- #
    def is_enabled(self, name: str) -> bool:
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in self.config.disabled):
            return False
        enabled = self.config.enabled or ["*"]
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in enabled)

    async def load_all(self) -> list[LoadedSkill]:
        """Discover, set up and register every enabled skill."""
        self.failures = [f for f in self.failures if f.source == "entry_point"]
        for module_name, candidate, source in self.discover():
            try:
                skill = candidate() if isinstance(candidate, type) else candidate
            except Exception as exc:  # noqa: BLE001
                self.failures.append(SkillLoadFailure(module_name, str(exc), source))
                continue
            await self._load_one(skill, module_name, source)

        _log.info(
            "skills loaded",
            extra={
                "count": len(self.loaded),
                "tools": len(self.registry),
                "failed": len(self.failures),
            },
        )
        return list(self.loaded.values())

    async def _load_one(self, skill: Skill, module_name: str, source: str) -> LoadedSkill | None:
        try:
            manifest = skill.manifest
        except Exception as exc:  # noqa: BLE001
            self.failures.append(SkillLoadFailure(module_name, f"bad manifest: {exc}", source))
            return None

        if not self.is_enabled(manifest.name):
            _log.debug("skill disabled by config", extra={"skill": manifest.name})
            return None
        if manifest.name in self.loaded:
            _log.debug("skill already loaded", extra={"skill": manifest.name})
            return self.loaded[manifest.name]

        settings = dict(self.config.settings.get(manifest.name, {}))
        context = self._context_factory(manifest.name, settings)
        try:
            await skill.setup(context)
            tools = skill.tools
        except SkillLoadError as exc:
            self.failures.append(SkillLoadFailure(manifest.name, exc.message, source))
            _log.warning("skill setup refused", extra={"skill": manifest.name, "error": exc.message})
            return None
        except Exception as exc:  # noqa: BLE001
            self.failures.append(SkillLoadFailure(manifest.name, str(exc), source))
            _log.warning("skill setup failed", extra={"skill": manifest.name, "error": str(exc)})
            return None

        registered: list[str] = []
        for tool in tools:
            try:
                self.registry.register(tool, skill=manifest.name, replace=True)
                registered.append(tool.qualified_name)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "tool registration failed",
                    extra={"skill": manifest.name, "tool": tool.name, "error": str(exc)},
                )

        loaded = LoadedSkill(
            skill=skill,
            manifest=manifest,
            tool_names=registered,
            module=module_name,
            source=source,
        )
        self.loaded[manifest.name] = loaded
        _log.debug(
            "skill loaded",
            extra={"skill": manifest.name, "tools": len(registered), "source": source},
        )
        return loaded

    # -- unload / reload --------------------------------------------------- #
    async def unload(self, name: str) -> bool:
        """Remove a skill and all of its tools."""
        loaded = self.loaded.pop(name, None)
        if loaded is None:
            return False
        try:
            await loaded.skill.teardown()
        except Exception as exc:  # noqa: BLE001
            _log.warning("skill teardown failed", extra={"skill": name, "error": str(exc)})
        self.registry.unregister_skill(name)
        return True

    async def reload(self, name: str) -> LoadedSkill | None:
        """Hot-reload a skill: unload it, re-import its module, load it again."""
        loaded = self.loaded.get(name)
        if loaded is None:
            return None
        module_name, source = loaded.module, loaded.source
        await self.unload(name)

        file_path = self._module_paths.get(module_name)
        if file_path is not None:
            # Loaded from a path: re-execute the file. `importlib.reload` walks
            # the meta path finders, which cannot locate a module created with
            # `spec_from_file_location`.
            sys.modules.pop(module_name, None)
            candidate = self._import_path(module_name, file_path)
            if candidate is None:
                return None
        else:
            module = sys.modules.get(module_name)
            try:
                module = (
                    importlib.reload(module)
                    if module is not None
                    else importlib.import_module(module_name)
                )
            except Exception as exc:  # noqa: BLE001
                self.failures.append(SkillLoadFailure(name, f"reload failed: {exc}", source))
                _log.warning("skill reload failed", extra={"skill": name, "error": str(exc)})
                return None
            candidate = _extract_skill(module)
            if candidate is None:
                return None

        skill = candidate() if isinstance(candidate, type) else candidate
        return await self._load_one(skill, module_name, source)

    async def unload_all(self) -> None:
        for name in list(self.loaded):
            await self.unload(name)

    # -- introspection ----------------------------------------------------- #
    def manifests(self) -> list[SkillManifest]:
        return sorted((entry.manifest for entry in self.loaded.values()), key=lambda m: m.name)

    def get(self, name: str) -> LoadedSkill | None:
        return self.loaded.get(name)

    async def health_report(self) -> list[dict[str, Any]]:
        report: list[dict[str, Any]] = []
        for loaded in self.loaded.values():
            try:
                ok, message = await loaded.skill.health()
            except Exception as exc:  # noqa: BLE001
                ok, message = False, str(exc)
            report.append(
                {
                    "skill": loaded.name,
                    "ok": ok,
                    "detail": message,
                    "tools": len(loaded.tool_names),
                    "source": loaded.source,
                }
            )
        report.extend({"skill": f.name, "ok": False, "detail": f.error, "tools": 0, "source": f.source} for f in self.failures)
        return sorted(report, key=lambda r: r["skill"])

    # -- hot reload watcher ------------------------------------------------ #
    async def watch(self, interval: float = 2.0) -> None:
        """Poll skill directories and reload changed files.

        Polling (rather than inotify/watchdog) keeps this dependency-free and
        cross-platform; at a 2s interval over a handful of files the cost is
        negligible compared with an idle audio thread.
        """
        stamps: dict[str, float] = {}

        def _snapshot() -> dict[str, float]:
            current: dict[str, float] = {}
            for raw in self.config.paths:
                root = Path(raw).expanduser()
                if not root.is_dir():
                    continue
                for file in root.rglob("*.py"):
                    try:
                        current[str(file)] = file.stat().st_mtime
                    except OSError:
                        continue
            return current

        stamps = await asyncio.to_thread(_snapshot)
        while True:
            await asyncio.sleep(interval)
            current = await asyncio.to_thread(_snapshot)
            changed = {
                path for path, mtime in current.items() if stamps.get(path) != mtime
            } | (set(stamps) - set(current))
            if not changed:
                continue
            stamps = current
            _log.info("skill change detected", extra={"files": sorted(changed)[:5]})
            for name in list(self.loaded):
                loaded = self.loaded[name]
                if loaded.source != "builtin" and any(
                    loaded.source in path or path.startswith(loaded.source) for path in changed
                ):
                    await self.reload(name)


def _extract_skill(module: Any) -> Any:
    """Find the skill exported by ``module``.

    Accepts (in order) a ``SKILL`` attribute, a ``skill`` attribute, a
    ``get_skill()`` factory, or exactly one :class:`Skill` subclass defined in
    the module.
    """
    for attribute in ("SKILL", "skill"):
        candidate = getattr(module, attribute, None)
        if isinstance(candidate, Skill) or (
            isinstance(candidate, type) and issubclass(candidate, Skill)
        ):
            return candidate

    factory = getattr(module, "get_skill", None)
    if callable(factory):
        try:
            return factory()
        except Exception:  # noqa: BLE001
            return None

    classes = [
        obj
        for _name, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, Skill) and obj.__module__ == module.__name__ and not inspect.isabstract(obj)
    ]
    return classes[0] if len(classes) == 1 else None


__all__ = ["ENTRY_POINT_GROUP", "LoadedSkill", "SkillLoadFailure", "SkillLoader"]
