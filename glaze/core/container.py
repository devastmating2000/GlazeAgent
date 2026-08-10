"""A tiny dependency-injection container.

Glaze wires its subsystems through constructor injection rather than module
globals or singletons.  That keeps every component testable in isolation (swap
the LLM router for a fake, the clock for a stub) and makes the composition root
— :class:`glaze.runtime.app.GlazeApp` — the only place that knows the real
implementations.

The container supports:

* registration by **type** (``container.register(LLMRouter, factory)``) or by
  **string key** (``container.register("llm.router", factory)``);
* singletons (default) and per-resolve transients;
* lazy factories that may themselves take the container;
* child scopes that inherit parent registrations (used per agent run).
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from typing import Any, TypeVar, cast, get_type_hints

from glaze.core.errors import ConfigError

T = TypeVar("T")

Key = type | str
Factory = Callable[..., Any]


class _Registration:
    __slots__ = ("factory", "instance", "singleton", "takes_container")

    def __init__(self, factory: Factory, singleton: bool) -> None:
        self.factory = factory
        self.singleton = singleton
        self.instance: Any = None
        try:
            params = inspect.signature(factory).parameters
        except (TypeError, ValueError):  # builtins / C callables
            params = {}
        self.takes_container = "container" in params


class Container:
    """Service locator used only at composition time, never inside business logic."""

    def __init__(self, parent: Container | None = None) -> None:
        self._registry: dict[Key, _Registration] = {}
        self._parent = parent
        self._lock = threading.RLock()

    # -- registration ------------------------------------------------------ #
    def register(
        self,
        key: Key,
        factory: Factory,
        *,
        singleton: bool = True,
    ) -> Container:
        """Register ``factory`` under ``key``.

        The factory is called lazily on first resolve.  If it declares a
        ``container`` parameter, the container is passed so it can resolve its
        own dependencies.
        """
        with self._lock:
            self._registry[key] = _Registration(factory, singleton)
        return self

    def register_instance(self, key: Key, instance: Any) -> Container:
        """Register an already-constructed object."""
        reg = _Registration(lambda: instance, singleton=True)
        reg.instance = instance
        with self._lock:
            self._registry[key] = reg
        return self

    def register_type(self, cls: type[T], *, singleton: bool = True, **kwargs: Any) -> Container:
        """Register ``cls`` keyed by itself, auto-wiring annotated constructor args."""

        def factory(container: Container) -> T:
            return container.build(cls, **kwargs)

        return self.register(cls, factory, singleton=singleton)

    # -- resolution -------------------------------------------------------- #
    def has(self, key: Key) -> bool:
        if key in self._registry:
            return True
        return self._parent.has(key) if self._parent else False

    def resolve(self, key: type[T] | str) -> T:
        """Return the instance registered under ``key``.

        Raises :class:`ConfigError` when nothing is registered — an explicit
        wiring bug, surfaced at startup rather than as an ``AttributeError``
        halfway through a task.
        """
        reg = self._registry.get(cast(Key, key))
        if reg is None:
            if self._parent is not None:
                return self._parent.resolve(key)
            name = key if isinstance(key, str) else getattr(key, "__name__", str(key))
            raise ConfigError(f"no registration for {name!r}", details={"key": str(key)})

        if reg.singleton and reg.instance is not None:
            return cast(T, reg.instance)

        with self._lock:
            if reg.singleton and reg.instance is not None:  # double-checked
                return cast(T, reg.instance)
            value = reg.factory(self) if reg.takes_container else reg.factory()
            if reg.singleton:
                reg.instance = value
        return cast(T, value)

    def try_resolve(self, key: type[T] | str, default: T | None = None) -> T | None:
        """Resolve ``key`` or return ``default`` when unregistered."""
        try:
            return self.resolve(key)
        except ConfigError:
            return default

    def build(self, cls: type[T], **overrides: Any) -> T:
        """Instantiate ``cls``, resolving annotated constructor parameters.

        Parameters explicitly supplied in ``overrides`` win; parameters with
        defaults are left alone when they cannot be resolved.
        """
        hints = _safe_hints(cls.__init__)
        signature = inspect.signature(cls.__init__)
        kwargs: dict[str, Any] = {}
        for name, param in signature.parameters.items():
            if name in ("self", "args", "kwargs"):
                continue
            if name in overrides:
                kwargs[name] = overrides[name]
                continue
            annotation = hints.get(name, param.annotation)
            key = self._key_for(annotation, name)
            if key is not None:
                kwargs[name] = self.resolve(key)
            elif param.default is inspect.Parameter.empty:
                raise ConfigError(
                    f"cannot auto-wire {cls.__name__}.{name}: nothing registered for "
                    f"{annotation if annotation is not inspect.Parameter.empty else name!r}"
                )
        return cls(**kwargs)

    def _key_for(self, annotation: Any, name: str) -> Key | None:
        """Find the registration matching a parameter's annotation or name.

        Handles three cases, in order: a real type object; a **string**
        annotation (the norm in this codebase, which uses
        ``from __future__ import annotations``), matched against registered type
        names; and finally the bare parameter name as a string key.
        """
        if annotation is not inspect.Parameter.empty and annotation is not None:
            if isinstance(annotation, type) and self.has(annotation):
                return annotation
            if isinstance(annotation, str):
                matched = self._find_type_by_name(annotation)
                if matched is not None:
                    return matched
        if self.has(name):
            return name
        return None

    def _find_type_by_name(self, type_name: str) -> type | None:
        """Match a string annotation to a registered type by its ``__name__``."""
        cleaned = type_name.strip().strip("'\"").split("[", 1)[0].rsplit(".", 1)[-1]
        for key in self._registry:
            if isinstance(key, type) and key.__name__ == cleaned:
                return key
        if self._parent is not None:
            return self._parent._find_type_by_name(type_name)
        return None

    # -- scoping ----------------------------------------------------------- #
    def child(self) -> Container:
        """Create a scope that inherits, but cannot mutate, this container."""
        return Container(parent=self)

    def keys(self) -> list[str]:
        own = [k if isinstance(k, str) else getattr(k, "__name__", str(k)) for k in self._registry]
        inherited = self._parent.keys() if self._parent else []
        return sorted(set(own) | set(inherited))

    def __contains__(self, key: Key) -> bool:  # pragma: no cover - trivial
        return self.has(key)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Container services={len(self._registry)} parent={self._parent is not None}>"


def inject(container: Container, func: Callable[..., T]) -> Callable[..., T]:
    """Wrap ``func`` so that annotated parameters are resolved from ``container``.

    Explicit call-site arguments always take precedence, which keeps injected
    functions trivially testable.
    """
    signature = inspect.signature(func)
    hints = _safe_hints(func)

    def wrapper(*args: Any, **kwargs: Any) -> T:
        bound_names = set(kwargs)
        for index, name in enumerate(signature.parameters):
            if index < len(args):
                bound_names.add(name)
        for name, param in signature.parameters.items():
            if name in bound_names or param.default is not inspect.Parameter.empty:
                continue
            key = container._key_for(hints.get(name, param.annotation), name)  # noqa: SLF001
            if key is not None:
                kwargs[name] = container.resolve(key)
        return func(*args, **kwargs)

    wrapper.__name__ = getattr(func, "__name__", "injected")
    wrapper.__doc__ = func.__doc__
    return wrapper


def _safe_hints(func: Callable[..., Any]) -> dict[str, Any]:
    """Resolve type hints, tolerating unresolvable forward references.

    ``get_type_hints`` raises for annotations naming types that are not visible
    from the function's module (locally-defined classes, TYPE_CHECKING imports).
    Falling back to the raw string annotations keeps auto-wiring working —
    :meth:`Container._key_for` matches those by type name.
    """
    try:
        return get_type_hints(func)
    except Exception:  # noqa: BLE001 - forward refs we cannot evaluate
        return dict(getattr(func, "__annotations__", {}) or {})


__all__ = ["Container", "inject"]
