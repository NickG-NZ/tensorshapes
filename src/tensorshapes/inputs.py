"""Synthesize symbolic inputs for a function from its annotations, defaults and usage.

Supported parameter forms:
- jaxtyping arrays, e.g. ``x: Float[Tensor, "batch seq dim"]``, and ``Annotated[Tensor, "batch seq dim"]``
- plain ``Tensor`` or unannotated parameters: a guessed rank (see ``ranks.py``) with dims named ``x0, x1, ...``
- ints (annotated, or with an integer default >= 2) become named symbolic sizes; so do tuples of them
- dataclasses (e.g. model configs) are built field by field; other classes by synthesizing their constructor
- floats and bools without defaults get 1.0 and False; anything else with a default uses the default
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import inspect
import textwrap
import types
import typing
from collections.abc import Callable
from typing import Any

import sympy
import torch

from tensorshapes.missing import Placeholder
from tensorshapes.symbols import SymbolTable
from tensorshapes.usage import default_rank_options, dtype_guesses, rank_options

_DTYPE_PREFERENCE = ("float32", "int64", "bool", "complex64")
MAX_CONSTRUCTION_DEPTH = 3

FunctionNodeLookup = Callable[[Callable], ast.FunctionDef | ast.AsyncFunctionDef | None]


class UnsupportedInput(Exception):
    """A parameter we cannot synthesize a value for."""


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    dim_tokens: tuple[str, ...]
    dtype: torch.dtype


@dataclasses.dataclass
class BuildContext:
    """State shared by every builder involved in one call of an entry point."""

    symbols: SymbolTable
    function_node: FunctionNodeLookup
    rank_choice: dict[str, int] = dataclasses.field(default_factory=dict)  # guessed tensor key -> option index
    guessed_ranks: dict[str, int] = dataclasses.field(default_factory=dict)  # parameter name -> rank used
    rank_option_counts: dict[str, int] = dataclasses.field(default_factory=dict)  # key -> options worth trying
    include_optional_tensors: bool = False  # pass tensors for `x: Tensor | None = None` instead of None
    optional_tensors: list[str] = dataclasses.field(default_factory=list)


class InputBuilder:
    """Builds argument values for one function; dims with the same name share one symbol."""

    def __init__(self, context: BuildContext, scope: str, depth: int = 0) -> None:
        self.context = context
        self.symbols = context.symbols
        self.scope = scope
        self.depth = depth
        self.dims: dict[str, int | torch.SymInt] = {}
        self.named_symbols: list[sympy.Symbol] = []  # symbols named by the code (not guessed)
        self._ranks: dict[str, list[int]] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        self._anonymous = 0

    # ---- signatures ----------------------------------------------------------------------------------

    def call_arguments(self, function: Callable, skip_first: bool) -> tuple[list[Any], dict[str, Any]]:
        signature = inspect.signature(function)
        annotations = resolve_annotations(function)
        node = self.context.function_node(function)
        self._ranks = rank_options(node)
        self._dtypes = dtype_guesses(node)
        positional: list[Any] = []
        keywords: dict[str, Any] = {}
        parameters = list(signature.parameters.values())
        if skip_first:
            parameters = parameters[1:]
        for parameter in parameters:
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            value = self.value_for(parameter.name, annotations.get(parameter.name), parameter.default)
            if parameter.kind == parameter.KEYWORD_ONLY:
                keywords[parameter.name] = value
            else:
                positional.append(value)
        return positional, keywords

    def value_for(self, name: str, annotation: Any, default: Any, key_prefix: str | None = None) -> Any:
        has_default = default is not inspect.Parameter.empty
        key = f"{key_prefix or self.scope}:{name}"
        spec = tensor_spec(annotation)
        if spec is not None:
            return self.tensor(spec)
        if _is_tensor_type(annotation) or (annotation is None and not has_default):
            return default if has_default else self.guessed_tensor(name, key)
        optional = _optional_tensor(annotation) if has_default and default is None else None
        if optional is not None:
            self.context.optional_tensors.append(name)
            if not self.context.include_optional_tensors:
                return None
            spec = tensor_spec(optional)
            return self.tensor(spec) if spec is not None else self.guessed_tensor(name, key)
        dataclass_type = _dataclass_type(annotation) or _dataclass_type(type(default))
        if dataclass_type is not None:
            try:
                return self.dataclass_instance(dataclass_type, name, key)
            except UnsupportedInput:
                if has_default:
                    return default
                raise
        if annotation is int or _is_sizeish_default(default):
            if has_default and not _is_sizeish_default(default):
                return default
            return self._symint(key, name, default if has_default else None)
        sizes = self._size_sequence(name, key, annotation, default)
        if sizes is not None:
            return sizes
        if has_default:
            return default
        if annotation is float:
            return 1.0
        if annotation is bool:
            return False
        if _allows_none(annotation):
            return None
        if _accepts(annotation, torch.device):
            return default if has_default and default is not None else torch.device("cpu")
        if _accepts(annotation, torch.dtype):
            return default if has_default and default is not None else torch.float32
        if isinstance(annotation, type) and (reason := _not_synthesized(annotation)):
            raise UnsupportedInput(f"'{name}' is {reason}")
        if _is_constructible_class(annotation):
            return self.instance_of(annotation)
        if isinstance(annotation, Placeholder):
            raise UnsupportedInput(f"'{name}' is a {annotation.path}, and {annotation.package} is not installed")
        described = getattr(annotation, "__name__", None) or str(annotation)
        raise UnsupportedInput(f"cannot synthesize '{name}' ({described})")

    def dataclass_instance(self, cls: type, name: str, key: str) -> Any:
        hints = resolve_annotations(cls)
        values = {}
        for field in dataclasses.fields(cls):
            if not field.init:
                continue
            default = field.default
            if default is dataclasses.MISSING and field.default_factory is not dataclasses.MISSING:
                default = field.default_factory()
            if default is dataclasses.MISSING:
                default = inspect.Parameter.empty
            values[field.name] = self.value_for(f"{name}.{field.name}", hints.get(field.name), default, key)
        return cls(**values)

    def instance_of(self, cls: type) -> Any:
        """Build an object by synthesizing its constructor's arguments."""
        if self.depth >= MAX_CONSTRUCTION_DEPTH:
            raise UnsupportedInput(f"cannot construct {cls.__name__}: nested too deeply")
        if inspect.isabstract(cls) or getattr(cls, "_is_protocol", False):
            raise UnsupportedInput(f"{cls.__name__} is abstract; its concrete subclasses are analyzed instead")
        init = cls.__init__
        if init is object.__init__:
            return cls()
        builder = InputBuilder(self.context, f"{cls.__name__}.__init__", self.depth + 1)
        try:
            args, kwargs = builder.call_arguments(inspect.unwrap(init), skip_first=True)
        except UnsupportedInput as unsupported:
            raise UnsupportedInput(f"cannot construct {cls.__name__}: {unsupported}") from None
        return cls(*args, **kwargs)

    # ---- tensors -------------------------------------------------------------------------------------

    def tensor(self, spec: TensorSpec) -> torch.Tensor:
        return torch.empty(self.sizes(spec.dim_tokens), dtype=spec.dtype)

    def guessed_tensor(self, name: str, key: str) -> torch.Tensor:
        options = self._ranks.get(name) or default_rank_options()
        rank = options[min(self.context.rank_choice.get(key, 0), len(options) - 1)]
        self.context.guessed_ranks[name] = rank
        self.context.rank_option_counts[key] = len(options)
        sizes = [self._symint(f"{key}#{i}", f"{name}{i}", None, guessed=True) for i in range(rank)]
        return torch.empty(sizes, dtype=self._dtypes.get(name, torch.float32))

    def sizes(self, tokens: tuple[str, ...]) -> list[int | torch.SymInt]:
        return [self._dim(token) for token in tokens]

    def known_sizes(self, tokens: tuple[str, ...]) -> list[int | torch.SymInt | None]:
        """Sizes for a return annotation: names not seen in the inputs are wildcards (None)."""
        result: list[int | torch.SymInt | None] = []
        for token in tokens:
            name = _dim_name(token)
            if name is None or name.isdigit() or "=" in name:
                result.append(self._dim(token))
            else:
                result.append(self.dims.get(name))
        return result

    def _dim(self, token: str) -> int | torch.SymInt:
        name = _dim_name(token)
        if name is None:
            self._anonymous += 1
            return self._symint(f"{self.scope}:_{self._anonymous}", "_", None, annotation_dim=True)
        if name.isdigit():
            return int(name)
        if "=" in name:
            return int(name.split("=", 1)[1])
        if name not in self.dims:
            if name.isidentifier() or name.startswith("*") or name == "...":
                # A variadic `*ticks` (or `...`) stands for one dim here, shown without the star.
                shown = "batch_dims" if name == "..." else name.lstrip("*")
                self.dims[name] = self._symint(f"{self.scope}:{name}", shown, None, annotation_dim=True)
            else:
                self.dims[name] = self._expression_dim(name)
        return self.dims[name]

    def _expression_dim(self, expression: str) -> int | torch.SymInt:
        tree = ast.parse(expression, mode="eval")
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        scope = {name: self._dim(name) for name in names}
        return eval(compile(tree, "<dim>", "eval"), {"__builtins__": {}}, scope)

    def _size_sequence(self, name: str, key: str, annotation: Any, default: Any) -> tuple | list | None:
        """Tuples/lists of sizes, e.g. ``hidden: tuple[int, ...] = (128, 128)`` -> (hidden[0], hidden[1])."""
        if isinstance(default, (tuple, list)) and default and all(_is_sizeish_default(v) for v in default):
            hints, kind = list(default), type(default)
        elif typing.get_origin(annotation) in (tuple, list) and default is inspect.Parameter.empty:
            args = typing.get_args(annotation)
            if not args or not all(a is int or a is Ellipsis for a in args):
                return None
            count = 2 if Ellipsis in args or typing.get_origin(annotation) is list else len(args)
            hints, kind = [None] * count, typing.get_origin(annotation)
        else:
            return None
        values = [self._symint(f"{key}[{i}]", f"{name}[{i}]", hint) for i, hint in enumerate(hints)]
        return kind(values)

    def _symint(
        self, key: str, name: str, preferred: int | None, *, annotation_dim: bool = False, guessed: bool = False
    ) -> torch.SymInt:
        value = self.symbols.symint(key, name, preferred_hint=preferred, annotation_dim=annotation_dim, guessed=guessed)
        if not guessed:
            self.named_symbols.append(value.node.expr)
        return value


# ---- source lookup -----------------------------------------------------------------------------------


def function_node_lookup(path: str, tree: ast.Module) -> FunctionNodeLookup:
    """Find a function's AST: in the analyzed (possibly unsaved) source, else from its file on disk."""
    in_file = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            in_file[first_line] = node

    def lookup(function: Callable) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        code = getattr(inspect.unwrap(function), "__code__", None)
        if code is None:
            return None
        if code.co_filename == path:
            return in_file.get(code.co_firstlineno)
        try:
            parsed = ast.parse(textwrap.dedent(inspect.getsource(function)))
        except (OSError, TypeError, SyntaxError):
            return None
        node = parsed.body[0] if parsed.body else None
        return node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

    return lookup


# ---- annotation helpers ------------------------------------------------------------------------------


def resolve_annotations(obj: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(obj, include_extras=True)
    except Exception:
        pass
    raw = getattr(obj, "__annotations__", {}) or {}
    module_globals = getattr(inspect.getmodule(obj), "__dict__", {})
    resolved = {}
    for name, annotation in raw.items():
        if isinstance(annotation, str):
            try:
                annotation = eval(annotation, module_globals)
            except Exception:
                continue
        resolved[name] = annotation
    return resolved


def tensor_spec(annotation: Any) -> TensorSpec | None:
    if annotation is None:
        return None
    dim_str = getattr(annotation, "dim_str", None)
    if isinstance(dim_str, str) and hasattr(annotation, "dtypes"):  # jaxtyping
        return TensorSpec(tuple(dim_str.split()), _jaxtyping_dtype(annotation.dtypes))
    if typing.get_origin(annotation) is typing.Annotated:
        base, *metadata = typing.get_args(annotation)
        if _is_tensor_type(base):
            for item in metadata:
                if isinstance(item, str):
                    return TensorSpec(tuple(item.split()), torch.float32)
    return None


def _jaxtyping_dtype(dtypes: Any) -> torch.dtype:
    names = [dtypes] if isinstance(dtypes, str) else list(dtypes or [])
    for preferred in _DTYPE_PREFERENCE:
        if preferred in names:
            return getattr(torch, preferred)
    for name in names:
        dtype = getattr(torch, str(name), None)
        if isinstance(dtype, torch.dtype):
            return dtype
    return torch.float32


def _dim_name(token: str) -> str | None:
    name = token.lstrip("#")
    if name in ("_", "?", "*_"):
        return None
    return name


def _is_tensor_type(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, torch.Tensor)


def _is_sizeish_default(default: Any) -> bool:
    return type(default) is int and default >= 2


def _dataclass_type(annotation: Any) -> type | None:
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return annotation
    return None


def _optional_tensor(annotation: Any) -> Any:
    """The tensor type in ``Tensor | None`` (or a jaxtyping equivalent), else None."""
    members = [a for a in typing.get_args(annotation) if a is not type(None)]
    optional = type(None) in typing.get_args(annotation) and len(members) == 1
    if optional and (_is_tensor_type(members[0]) or tensor_spec(members[0]) is not None):
        return members[0]
    return None


def _allows_none(annotation: Any) -> bool:
    return type(None) in typing.get_args(annotation)


def _accepts(annotation: Any, cls: type) -> bool:
    """``annotation`` is ``cls`` or a union that includes it (``torch.device | str``)."""
    if annotation is cls:
        return True
    return typing.get_origin(annotation) in (typing.Union, types.UnionType) and cls in typing.get_args(annotation)


def _not_synthesized(cls: type) -> str | None:
    """Why values of this type are not made up for analysis (they are not about tensor shapes)."""
    if cls.__module__ == "argparse" and cls.__name__ == "Namespace":
        return "parsed command-line arguments"
    if cls.__module__ == "numpy" and cls.__name__ == "ndarray":
        return "a numpy array (only torch tensors are analyzed)"
    return None


def _is_constructible_class(annotation: Any) -> bool:
    return (
        isinstance(annotation, type)
        and annotation.__module__ not in (builtins.__name__, "typing", "pathlib", "collections")
        and not issubclass(annotation, torch.Tensor)
    )
