"""Provider registry and factory.

New backends register themselves with the :func:`register_provider` decorator
and become usable from configuration immediately — no core edits.  Third-party
packages can extend Glaze the same way through the ``glaze.llm_providers``
entry-point group.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from glaze.config.schema import ProviderConfig
from glaze.core.errors import ProviderNotFound
from glaze.llm.base import LLMProvider
from glaze.observability.logging import get_logger

_log = get_logger("llm.registry")

_REGISTRY: dict[str, type[LLMProvider]] = {}
_ENTRY_POINTS_LOADED = False


def register_provider(name: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
    """Class decorator registering an adapter under ``name``."""

    def decorator(cls: type[LLMProvider]) -> type[LLMProvider]:
        key = name.strip().lower()
        if key in _REGISTRY and _REGISTRY[key] is not cls:
            _log.debug("overriding llm provider", extra={"provider": key})
        cls.type_name = key
        _REGISTRY[key] = cls
        return cls

    return decorator


def available_providers() -> list[str]:
    _load_entry_points()
    return sorted(_REGISTRY)


def get_provider_class(type_name: str) -> type[LLMProvider]:
    _load_entry_points()
    key = (type_name or "").strip().lower()
    if key not in _REGISTRY:
        raise ProviderNotFound(
            f"unknown LLM provider type {type_name!r}",
            details={"available": sorted(_REGISTRY)},
        )
    return _REGISTRY[key]


def create_provider(
    name: str,
    config: ProviderConfig,
    *,
    http_client: Any = None,
) -> LLMProvider:
    """Instantiate the adapter described by ``config``.

    ``http_client`` is injected rather than constructed so tests can substitute
    :class:`~glaze.core.http.FakeHttpClient` and the whole provider suite can be
    exercised without a network.
    """
    cls = get_provider_class(config.type)
    return cls(
        name=name,
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        top_p=config.top_p,
        timeout=config.timeout,
        headers=dict(config.headers),
        extra=dict(config.extra),
        supports_tools=config.supports_tools,
        supports_vision=config.supports_vision,
        max_context=config.max_context,
        http_client=http_client,
    )


def _load_entry_points() -> None:
    """Discover third-party providers exposed via entry points (once)."""
    global _ENTRY_POINTS_LOADED  # noqa: PLW0603 - module-level cache
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    try:
        from importlib.metadata import entry_points

        for entry in entry_points(group="glaze.llm_providers"):
            try:
                loaded = entry.load()
            except Exception as exc:  # noqa: BLE001 - a bad plugin must not break startup
                _log.warning(
                    "failed to load llm provider entry point",
                    extra={"entry_point": entry.name, "error": str(exc)},
                )
                continue
            if isinstance(loaded, type) and issubclass(loaded, LLMProvider):
                register_provider(entry.name)(loaded)
    except Exception as exc:  # noqa: BLE001 # pragma: no cover
        _log.debug("entry point discovery skipped", extra={"error": str(exc)})


__all__ = [
    "available_providers",
    "create_provider",
    "get_provider_class",
    "register_provider",
]
