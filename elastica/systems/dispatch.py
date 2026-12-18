"""Select system-specific methods when simulation extensions are finalized.

skim0119: this mimicks overloading behavior, although it have some potential issues downstream.
"""

from functools import partial, wraps
from inspect import signature
from types import MethodType
from typing import Any, Callable


def _targets(arguments: dict[str, Any]) -> tuple[Any, ...]:
    if "system_one" in arguments:
        return arguments["system_one"], arguments["system_two"]
    target = arguments["system"]
    if isinstance(target, dict):
        return tuple(target.values())
    if isinstance(target, (tuple, list)):
        return tuple(target)
    return (target,)


def operator(method: Callable[..., None]) -> Any:
    """Register implementations by ordered system types with @method.for_system."""
    implementations: dict[tuple[type, ...], Callable[..., None]] = {}
    parameters = signature(method)

    def resolve(*targets: object) -> Callable[..., None]:
        matches = [
            types
            for types in implementations
            if len(types) == len(targets)
            and all(isinstance(obj, cls) for obj, cls in zip(targets, types))
        ]
        # A specialization must be at least as specific in every argument.
        for types in matches:
            if all(
                all(issubclass(a, b) for a, b in zip(types, other)) for other in matches
            ):
                return implementations[types]
        names = ", ".join(type(obj).__name__ for obj in targets)
        if matches:
            raise TypeError(
                f"{method.__qualname__} has ambiguous registrations for {names}"
            )
        raise TypeError(f"{method.__qualname__} does not support {names}")

    @wraps(method)
    def dispatch(*args: Any, **kwargs: Any) -> None:
        arguments = parameters.bind(*args, **kwargs).arguments
        resolve(*_targets(arguments))(*args, **kwargs)

    def for_system(*types: type) -> Callable[..., Any]:
        if not types or not all(isinstance(cls, type) for cls in types):
            raise TypeError("for_system requires one or more system classes")

        def register(implementation: Callable[..., None]) -> Any:
            implementations[types] = implementation
            return dispatch

        return register

    dispatch.for_system = for_system  # type: ignore[attr-defined]
    dispatch.resolve = resolve  # type: ignore[attr-defined]
    return dispatch


def _bind_operator(method: Callable[..., None], **kwargs: Any) -> Callable[..., None]:
    """Resolve once, preserving the extension's original keyword arguments."""
    if isinstance(method, MethodType) and hasattr(method, "resolve"):
        method = MethodType(method.resolve(*_targets(kwargs)), method.__self__)
    return partial(method, **kwargs)
