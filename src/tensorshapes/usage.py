"""Guess the rank and dtype of tensor parameters that have no shape annotation, from how a function uses them.

Strong evidence pins the rank exactly (``B, T, D = x.shape``, ``x.ndim == 5``, ``x.permute(0, 2, 1)``,
``x.shape == (n, 3)``); weak evidence gives a lower bound (``x.shape[2]``, ``x.transpose(1, 2)``,
``x[:, :, 0]``). The analyzer tries the returned ranks in order until the function runs.

Dtypes default to float32; masks (``torch.where(m, ...)``, ``m & n``, ``~m``, ``x[m]``) are bool, and names like
``tokens`` or ``*_ids`` are int64.
"""

from __future__ import annotations

import ast
import re

import torch

MAX_RANK = 5
_DIM_METHODS = {
    "transpose", "flatten", "unflatten", "mean", "sum", "prod", "max", "min", "amax", "amin", "argmax", "argmin",
    "softmax", "log_softmax", "cumsum", "cumprod", "unbind", "squeeze", "chunk", "split", "select", "narrow",
    "movedim", "norm", "std", "var", "logsumexp", "all", "any", "size", "flip", "roll", "gather", "index_select",
}  # fmt: skip


def rank_options(function: ast.FunctionDef | ast.AsyncFunctionDef | None) -> dict[str, list[int]]:
    """Candidate ranks for each parameter, most likely first. Parameters without evidence are absent."""
    if function is None:
        return {}
    parameters = {a.arg for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]}
    exact: dict[str, int] = {}
    lower: dict[str, int] = {}

    def at_least(name: str | None, rank: int) -> None:
        if name in parameters:
            lower[name] = max(lower.get(name, 1), rank)

    def pin(name: str | None, rank: int) -> None:
        if name in parameters and 1 <= rank <= 8:
            exact.setdefault(name, rank)

    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            elements = node.targets[0].elts
            if not any(isinstance(e, ast.Starred) for e in elements):
                pin(_shape_owner(node.value), len(elements))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = node.left, node.comparators[0]
            for a, b in ((left, right), (right, left)):
                rank = _int_constant(b)
                if rank is not None:
                    pin(_ndim_owner(a), rank)
                if isinstance(b, ast.Tuple) and not any(isinstance(e, ast.Starred) for e in b.elts):
                    pin(_shape_owner(a), len(b.elts))
        elif isinstance(node, ast.Subscript):
            owner = _shape_owner(node.value)
            index = _int_constant(node.slice)
            if owner and index is not None:
                at_least(owner, index + 1 if index >= 0 else -index)
            elif isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple):
                indices = [e for e in node.slice.elts if not _is_none_or_ellipsis(e)]
                at_least(node.value.id, len(indices))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = _name(node.func.value)
            if node.func.attr == "permute":
                pin(owner, len(node.args))
            elif node.func.attr in _DIM_METHODS:
                dims = [_int_constant(a) for a in node.args] + [
                    _int_constant(k.value) for k in node.keywords if k.arg in ("dim", "dim0", "dim1", "start_dim")
                ]
                if node.func.attr in ("chunk", "split", "narrow", "select", "gather", "index_select", "roll"):
                    dims = dims[1:2] + dims[len(node.args) :]  # first positional argument is not a dim
                for dim in dims:
                    if dim is not None:
                        at_least(owner, dim + 1 if dim >= 0 else -dim)
                if node.func.attr in _REDUCTIONS:
                    reduced = _int_tuple(node.args[0]) if node.args else None
                    if reduced:  # `x.mean((-2, -1))` pools some dims and keeps at least one
                        at_least(owner, len(reduced) + 1)
                        for dim in reduced:
                            at_least(owner, dim + 1 if dim >= 0 else -dim)

    options: dict[str, list[int]] = {}
    for name in parameters:
        if name in exact:
            options[name] = [exact[name]]
        elif name in lower:
            start = max(2, lower[name])
            options[name] = list(range(start, MAX_RANK + 1)) or [lower[name]]
    return options


_REDUCTIONS = {"mean", "sum", "prod", "amax", "amin", "std", "var", "logsumexp", "norm", "flip"}


def _int_tuple(node: ast.AST) -> list[int] | None:
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    values = [_int_constant(e) for e in node.elts]
    return None if any(v is None for v in values) else values  # type: ignore[return-value]


def default_rank_options() -> list[int]:
    return [2, 3, 1, 4, 5]


def _name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _shape_owner(node: ast.AST) -> str | None:
    """``x`` for ``x.shape`` or ``x.size()``."""
    if isinstance(node, ast.Attribute) and node.attr == "shape":
        return _name(node.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size":
        return _name(node.func.value) if not node.args else None
    return None


def _ndim_owner(node: ast.AST) -> str | None:
    """``x`` for ``x.ndim``, ``x.dim()`` or ``len(x.shape)``."""
    if isinstance(node, ast.Attribute) and node.attr == "ndim":
        return _name(node.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("dim", "ndimension"):
        return _name(node.func.value)
    if isinstance(node, ast.Call) and _name(node.func) == "len" and node.args:
        return _shape_owner(node.args[0])
    return None


def _int_constant(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _int_constant(node.operand)
        return -value if value is not None else None
    return None


def _is_none_or_ellipsis(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value is None or node.value is Ellipsis)


_INDEX_NAME = re.compile(r"(^|_)(ids?|idx|index|indices|tokens?|labels?|targets?|actions?_idx)$")
_MASK_NAME = re.compile(r"(^|_)(mask|masks|done|dones|valid|alive|terminated|truncated)$")
_MASK_METHODS = {"any", "all", "logical_not", "logical_and", "logical_or"}


def dtype_guesses(function: ast.FunctionDef | ast.AsyncFunctionDef | None) -> dict[str, torch.dtype]:
    """Dtypes for parameters whose usage or name says they are not float tensors."""
    if function is None:
        return {}
    parameters = [a.arg for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]]
    guesses: dict[str, torch.dtype] = {}
    for name in parameters:
        if _MASK_NAME.search(name):
            guesses[name] = torch.bool
        elif _INDEX_NAME.search(name):
            guesses[name] = torch.int64
    masks: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and _call_name(node.func) == "where" and node.args:
            masks.update(_names(node.args[0]))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            masks.update(_names(node.left) | _names(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            masks.update(_names(node.operand))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _MASK_METHODS and isinstance(node.func.value, ast.Name):
                masks.add(node.func.value.id)
            elif node.func.attr in ("masked_fill", "masked_fill_", "masked_select") and node.args:
                masks.update(_names(node.args[0]))
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Name):
            masks.add(node.slice.id)
    for name in parameters:
        if name in masks:
            guesses[name] = torch.bool
    return guesses


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else None


def _names(node: ast.AST) -> set[str]:
    """Bare names in an expression (not attribute owners or call targets)."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare)):
        return set()  # a comparison makes its own mask; don't blame its operands
    return set()
