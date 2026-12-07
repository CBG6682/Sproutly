"""Thread-safe plugin registry for backbones, tasks, clusterers, and exporters."""

from __future__ import annotations

from threading import RLock
from typing import Any, Callable


class Registry:
    """Centralized group-scoped component registry with decorator support."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def register(
        self,
        group: str,
        name: str,
        obj: Any | None = None,
        *,
        overwrite: bool = False,
    ) -> Any:
        """Register a class or callable under (group, name), or return a decorator."""
        if not group or not name:
            raise ValueError("Registry group and name must be non-empty strings.")

        def _decorator(target: Any) -> Any:
            with self._lock:
                bucket = self._items.setdefault(group, {})
                if name in bucket and not overwrite:
                    raise ValueError(
                        f"Duplicate registration for '{name}' in registry group '{group}'."
                    )
                bucket[name] = target
            return target

        if obj is not None:
            return _decorator(obj)
        return _decorator

    def get(self, group: str, name: str) -> Any:
        """Retrieve a registered object by (group, name), raising KeyError if missing."""
        with self._lock:
            if group not in self._items:
                available_groups = sorted(self._items.keys())
                raise KeyError(
                    f"Unknown registry group '{group}'. Available groups: {available_groups}."
                )
            bucket = self._items[group]
            if name not in bucket:
                available_names = sorted(bucket.keys())
                raise KeyError(
                    f"Component '{name}' is not registered in group '{group}'. "
                    f"Available components: {available_names}."
                )
            return bucket[name]

    def has(self, group: str, name: str) -> bool:
        """Return True if (group, name) is registered."""
        with self._lock:
            return group in self._items and name in self._items[group]

    def list_names(self, group: str) -> list[str]:
        """Return sorted component names registered under group."""
        with self._lock:
            if group not in self._items:
                return []
            return sorted(self._items[group].keys())

    def list_groups(self) -> list[str]:
        """Return sorted registered group names."""
        with self._lock:
            return sorted(self._items.keys())

    def unregister(self, group: str, name: str) -> None:
        """Remove a component from a group if present."""
        with self._lock:
            if group not in self._items or name not in self._items[group]:
                raise KeyError(f"Cannot unregister '{name}' from group '{group}': not found.")
            del self._items[group][name]


REGISTRY = Registry()


def register_component(group: str, name: str, *, overwrite: bool = False) -> Callable[[Any], Any]:
    """Convenience decorator registering into the global REGISTRY."""
    return REGISTRY.register(group, name, overwrite=overwrite)
