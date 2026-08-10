"""Glaze — a modular, voice-first AI desktop agent.

Glaze is organised as a small, dependency-light core surrounded by pluggable
layers.  Nothing in :mod:`glaze.core` knows about a specific LLM vendor, audio
backend or operating system API; those live behind protocols in
:mod:`glaze.llm`, :mod:`glaze.voice`, :mod:`glaze.tools` and :mod:`glaze.skills`.

Typical embedding use::

    import asyncio
    from glaze import GlazeApp, load_config

    async def main() -> None:
        app = await GlazeApp.create(load_config())
        async with app:
            print(await app.ask("what time is it?"))

    asyncio.run(main())
"""

from __future__ import annotations

from glaze.version import __version__, version_info

__all__ = ["GlazeApp", "__version__", "load_config", "version_info"]


def __getattr__(name: str):  # pragma: no cover - thin lazy-import shim
    """Lazily expose the heavy entry points so ``import glaze`` stays cheap."""
    if name == "GlazeApp":
        from glaze.runtime.app import GlazeApp

        return GlazeApp
    if name == "load_config":
        from glaze.config.loader import load_config

        return load_config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
