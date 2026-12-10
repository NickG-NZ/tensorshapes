"""Stand-ins for packages that are not installed in the analyzer's interpreter.

When the analyzed file imports a package that is missing (often an optional extra), the import is retried with a
placeholder module, so the rest of the file still loads and functions that never touch the package keep their
shapes. Using a placeholder in a way that needs a real value raises ``MissingDependency``, which the analyzer
reports as a skip rather than a shape error.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class MissingDependency(Exception):
    def __init__(self, package: str) -> None:
        super().__init__(f"uses {package}, which is not installed in {sys.executable}")
        self.package = package


class Placeholder:
    """Any attribute, call or arithmetic gives another placeholder; anything needing a real value raises."""

    def __init__(self, package: str, path: str) -> None:
        object.__setattr__(self, "_package", package)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return Placeholder(self._package, f"{self._path}.{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Placeholder:
        return Placeholder(self._package, f"{self._path}()")

    def __mro_entries__(self, bases: tuple) -> tuple:
        return (_placeholder_base(self._package, self._path),)

    @property
    def package(self) -> str:
        return self._package

    @property
    def path(self) -> str:
        return self._path

    def __repr__(self) -> str:
        return f"<{self._path} (not installed)>"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        package = next((a._package for a in [*args, *(kwargs or {}).values()] if isinstance(a, Placeholder)), "?")
        raise MissingDependency(package)

    def _needs_value(self, *_: Any) -> Any:
        raise MissingDependency(self._package)

    __bool__ = __int__ = __float__ = __index__ = __len__ = __iter__ = _needs_value
    __getitem__ = __setitem__ = __contains__ = _needs_value

    def _same(self, *_: Any) -> Placeholder:
        return self

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _same
    __floordiv__ = __rfloordiv__ = __matmul__ = __rmatmul__ = __neg__ = __pow__ = _same


def _placeholder_base(package: str, path: str) -> type:
    """A real class for ``class Policy(lerobot.Policy)``; its inherited behaviour is unknown, so it raises."""

    def unknown(self: Any, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise MissingDependency(package)

    return type(path.rsplit(".", 1)[-1], (), {"__getattr__": unknown, "__init__": lambda self, *a, **k: None})


class PlaceholderModule(types.ModuleType):
    def __init__(self, name: str, package: str) -> None:
        super().__init__(name)
        self.__path__: list[str] = []  # a package, so submodule imports work too
        self._package = package

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return Placeholder(self._package, f"{self.__name__}.{name}")


class PlaceholderFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self) -> None:
        self.packages: set[str] = set()

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname.split(".")[0] in self.packages:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        return PlaceholderModule(spec.name, spec.name.split(".")[0])

    def exec_module(self, module: types.ModuleType) -> None:
        pass


@contextmanager
def placeholder_imports() -> Iterator[PlaceholderFinder]:
    """Serve placeholders for packages added to ``finder.packages``; remove them all afterwards."""
    finder = PlaceholderFinder()
    sys.meta_path.append(finder)
    try:
        yield finder
    finally:
        sys.meta_path.remove(finder)
        for name in [n for n in sys.modules if n.split(".")[0] in finder.packages]:
            del sys.modules[name]


def missing_package(error: BaseException) -> str | None:
    """The top-level package a ``ModuleNotFoundError`` is about, if it is really absent (not a broken install)."""
    if not isinstance(error, ModuleNotFoundError) or not error.name:
        return None
    top_level = error.name.split(".")[0]
    try:
        found = importlib.util.find_spec(top_level)
    except (ImportError, ValueError):
        found = None
    return top_level if found is None or isinstance(found.loader, PlaceholderFinder) else None
