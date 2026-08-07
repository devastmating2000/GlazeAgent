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
    __slots__ = ("factory", "singleton", "instance", "takes_container")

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

    def __init__(self, parent: "Container | None" = None) -> None:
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
    ) -> "Container":
        """Register ``factory`` under ``key``.

        The factory is called lazily on first resolve.  If it declares a
        ``container`` parameter, the container is passed so it can resolve its
        own dependencies.
        """
        with self._lock:
            self._registry[key] = _Registration(factory, singleton)
        return self

    def register_instance(self, key: Key, instance: Any) -> "Container":
        """Register an already-constructed object."""
        reg = _Registration(lambda: instance, singleton=True)
        reg.instance = instance
        with self._lock:
            self._registry[key] = reg
        return self

    def register_type(self, cls: type[T], *, singleton: bool = True, **kwargs: Any) -> "Container":
        """Register ``cls`` keyed by itself, auto-wiring annotated constructor args."""

        def factory(container: "Container") -> T:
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
        try:
            hints = get_type_hints(cls.__init__)
        except Exception:  # noqa: BLE001 - forward refs we cannot evaluate
            hints = {}
        signature = inspect.signature(cls.__init__)
        kwargs: dict[str, Any] = {}
        for name, param in signature.parameters.items():
            if name in ("self", "args", "kwargs"):
                continue
            if name in overrides:
                kwargs[name] = overrides[name]
                continue
            annotation = hints.get(name)
            if annotation is not None and self.has(annotation):
                kwargs[name] = self.resolve(annotation)
            elif self.has(name):
                kwargs[name] = self.resolve(name)
            elif param.default is inspect.Parameter.empty:
                raise ConfigError(
                    f"cannot auto-wire {cls.__name__}.{name}: nothing registered for "
                    f"{annotation or name!r}"
                )
        return cls(**kwargs)

    # -- scoping ----------------------------------------------------------- #
    def child(self) -> "Container":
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
    try:
        hints = get_type_hints(func)
    except Exception:  # noqa: BLE001
        hints = {}

    def wrapper(*args: Any, **kwargs: Any) -> T:
        bound_names = set(kwargs)
        for index, name in enumerate(signature.parameters):
            if index < len(args):
                bound_names.add(name)
        for name, param in signature.parameters.items():
            if name in bound_names or param.default is not inspect.Parameter.empty:
                continue
            annotation = hints.get(name)
            if annotation is not None and container.has(annotation):
                kwargs[name] = container.resolve(annotation)
        return func(*args, **kwargs)

    wrapper.__name__ = getattr(func, "__name__", "injected")
    wrapper.__doc__ = func.__doc__
    return wrapper


__all__ = ["Container", "inject"]
