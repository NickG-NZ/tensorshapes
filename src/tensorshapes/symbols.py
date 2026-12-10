"""Named symbolic dimensions on top of PyTorch's ShapeEnv.

Every symbolic dimension is a *backed* SymInt: it carries a concrete "hint" value that PyTorch uses whenever
code branches on a shape. Hints are keyed by a stable string (e.g. ``"Block.forward:T"``) so an analysis can
be re-run with adjusted hints when an equality check fails (see ``propose_hint_fix``).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

UNKNOWN_DIM = "?"
MAX_EQUALITIES_TO_SOLVE = 4
_RAW_SYMBOL_PATTERN = re.compile(r"\b([su]\d+)\b")


@dataclass
class SymbolInfo:
    key: str
    name: str
    is_annotation_dim: bool
    guessed: bool


@dataclass(frozen=True)
class HintFix:
    """Either merge two sizes (``same``) or give one size a new hint (``value``)."""

    key: str
    same_as: str | None = None
    value: int | None = None


@dataclass
class HintStore:
    """Hint values that persist across analysis attempts (and across runs on the same file).

    Sizes found to be equal are merged (union-find) and share one hint, so fixing one equality can never
    undo another.
    """

    values: dict[str, int] = field(default_factory=dict)
    parents: dict[str, str] = field(default_factory=dict)
    _pool: Iterator[int] = field(default_factory=lambda: (16 * (2 * k + 3) for k in itertools.count()))

    def root(self, key: str) -> str:
        while self.parents.get(key, key) != key:
            key = self.parents[key]
        return key

    def get(self, key: str, preferred: int | None) -> int:
        key = self.root(key)
        if key not in self.values:
            if preferred is not None and preferred >= 2:
                self.values[key] = preferred
            else:
                used = set(self.values.values())
                self.values[key] = next(v for v in self._pool if v not in used)
        return self.values[key]

    def apply(self, fix: HintFix) -> None:
        root = self.root(fix.key)
        if fix.same_as is not None:
            target = self.root(fix.same_as)
            if target != root:
                self.parents[root] = target
        elif fix.value is not None:
            self.values[root] = fix.value


class SymbolTable:
    """Owns the ShapeEnv and FakeTensorMode for one file analysis, and the names of its symbols."""

    def __init__(self, hints: HintStore) -> None:
        self.hints = hints
        self.env = ShapeEnv(duck_shape=False)
        self.fake_mode = FakeTensorMode(shape_env=self.env, allow_non_fake_inputs=True)
        # Every op here sees new symbolic shapes, so the dispatch cache never hits; filling it doubles the cost.
        self.fake_mode.cache_enabled = False
        self.symbols: dict[sympy.Symbol, SymbolInfo] = {}
        self.failed_equalities: list[sympy.Basic] = []
        self._install_equality_log()

    def _install_equality_log(self) -> None:
        original = self.env.evaluate_expr

        def logged_evaluate_expr(orig_expr, *args, **kwargs):
            result = original(orig_expr, *args, **kwargs)
            if (isinstance(orig_expr, sympy.Eq) and result is sympy.false) or (
                isinstance(orig_expr, sympy.Ne) and result is sympy.true
            ):
                self.failed_equalities.append(sympy.Eq(orig_expr.lhs, orig_expr.rhs, evaluate=False))
            return result

        self.env.evaluate_expr = logged_evaluate_expr

    def symint(
        self, key: str, name: str, *, preferred_hint: int | None = None, annotation_dim: bool = False, guessed=False
    ):
        hint = self.hints.get(key, preferred_hint)
        source = ConstantSource(f"{key}#{len(self.symbols)}")
        symbol = self.env.create_symbol(hint, source, dynamic_dim=DimDynamic.DYNAMIC)
        self.symbols[symbol] = SymbolInfo(key, name, annotation_dim, guessed)
        return self.env.create_symintnode(symbol, hint=hint, source=source)

    # ---- display -------------------------------------------------------------------------------------

    def resolve(self, value: int | torch.SymInt) -> sympy.Expr:
        if isinstance(value, int):
            return sympy.Integer(value)
        return self.env.simplify(value.node.expr)

    def format_dim(self, value: int | torch.SymInt, aliases: dict[sympy.Symbol, str] | None = None) -> str:
        return self.format_dim_expr(self.resolve(value), aliases)

    def display_name(self, symbol: sympy.Symbol, aliases: dict[sympy.Symbol, str] | None = None) -> str:
        if aliases and symbol in aliases:
            return aliases[symbol]
        info = self.symbols.get(symbol)
        return info.name if info else UNKNOWN_DIM

    def rename_raw_symbols(self, text: str, aliases: dict[sympy.Symbol, str] | None = None) -> str:
        by_raw_name = {str(s): s for s in self.symbols}

        def replace(match: re.Match[str]) -> str:
            symbol = by_raw_name.get(match.group(1))
            if symbol is None:
                return UNKNOWN_DIM if match.group(1).startswith("u") else match.group(1)
            return self.format_dim_expr(self.env.simplify(symbol), aliases)

        return _RAW_SYMBOL_PATTERN.sub(replace, text)

    def format_dim_expr(self, expr: sympy.Expr, aliases: dict[sympy.Symbol, str] | None = None) -> str:
        if expr.is_Integer:
            return str(int(expr))
        renames = {s: sympy.Symbol(self.display_name(s, aliases)) for s in expr.free_symbols}
        return _print_size(expr.xreplace(renames))

    def local_aliases(self, own_symbols: list[sympy.Symbol]) -> dict[sympy.Symbol, str]:
        """Names to show for symbols that were unified with others.

        A unified group is shown by the best name in it: a function's own annotation names first, then any
        named size, then guessed dims (``x0``); ties go to the symbol created first.
        """
        own = set(own_symbols)
        best: dict[sympy.Symbol, tuple[tuple[int, int], str]] = {}
        for order, (symbol, info) in enumerate(self.symbols.items()):
            resolved = self.env.simplify(symbol)
            if not isinstance(resolved, sympy.Symbol):
                continue
            rank = (0 if symbol in own else 2 if info.guessed else 1, order)
            if resolved not in best or rank < best[resolved][0]:
                best[resolved] = (rank, info.name)
        return {symbol: name for symbol, (_, name) in best.items()}

    # ---- hint solving --------------------------------------------------------------------------------

    def propose_hint_fix(self, since: int) -> HintFix | None:
        """Find new hints that make the most recent failed equality hold, if one can be satisfied."""
        # Only the last few checks can explain the failure; older ones were answered "no" and execution went on.
        recent = list(dict.fromkeys(reversed(self.failed_equalities[since:])))[:MAX_EQUALITIES_TO_SOLVE]
        for equality in recent:
            fix = self._solve(equality)
            if fix is not None:
                return fix
        return None

    def _solve(self, equality: sympy.Eq) -> HintFix | None:
        backed = getattr(self.env, "backed_var_to_val", None) or self.env.var_to_val  # renamed in torch 2.10
        hints = {s: sympy.Integer(backed[s]) for s in equality.free_symbols if s in backed}
        if len(hints) != len(equality.free_symbols):
            return None  # involves data-dependent (unbacked) sizes
        order = {symbol: index for index, symbol in enumerate(self.symbols)}
        ours = sorted(
            (s for s in equality.free_symbols if s in self.symbols),
            # Guessed dims are the freest, then dims named in annotations, then sizes passed as ints.
            key=lambda s: (not self.symbols[s].guessed, not self.symbols[s].is_annotation_dim, -order[s]),
        )
        difference = equality.lhs - equality.rhs
        if len(ours) == len(hints) == 2:
            first, second = ours
            if sympy.expand(difference - (first - second)) == 0 or sympy.expand(difference + (first - second)) == 0:
                return HintFix(self.symbols[first].key, same_as=self.symbols[second].key)  # plain `a == b`
        for symbol in ours:
            others = {s: v for s, v in hints.items() if s != symbol}
            for candidate in self._candidates(equality, symbol, others):
                if candidate < 2 or candidate == hints[symbol]:
                    continue
                if equality.xreplace({**others, symbol: sympy.Integer(candidate)}) is sympy.true:
                    return HintFix(self.symbols[symbol].key, value=candidate)
        return None

    @staticmethod
    def _candidates(equality: sympy.Eq, symbol: sympy.Symbol, others: dict) -> Iterator[int]:
        try:
            substituted = (equality.lhs - equality.rhs).xreplace(others)
            for solution in sympy.solve(substituted, symbol):
                if solution.is_Integer:
                    yield int(solution)
        except Exception:
            pass
        # Prefer values unlikely to collide with literals in the code or with other symbols' hints: a
        # collision makes PyTorch treat the two as equal and merge them.
        taken = {int(v) for v in others.values()}
        yield from (v for v in range(5, 1025) if v not in taken)
        yield from (2, 3, 4)
        yield from taken


_ATOM, _POWER, _MUL, _DIV, _ADD = 5, 4, 3, 2, 1


def _format_expr(expr: sympy.Basic) -> tuple[str, int]:
    """Format a size expression the way Python code would write it, with minimal parentheses."""
    name = type(expr).__name__
    if expr.is_Integer:
        return str(int(expr)), (_ATOM if expr >= 0 else _ADD)
    if expr.is_Symbol:
        return expr.name, _ATOM
    if expr.is_Add:
        terms = expr.as_ordered_terms()
        text = _wrap(terms[0], _ADD)
        for term in terms[1:]:
            if term.could_extract_minus_sign():
                text += " - " + _wrap(-term, _ADD + 1)
            else:
                text += " + " + _wrap(term, _ADD)
        return text, _ADD
    if expr.is_Mul:
        coefficient, rest = expr.as_coeff_Mul()
        factors = [_wrap(f, _MUL) for f in rest.as_ordered_factors()]
        if coefficient == -1:
            return "-" + "*".join(factors), _ADD
        if coefficient != 1:
            factors.insert(0, _wrap(coefficient, _MUL))
        return "*".join(factors), _MUL
    if expr.is_Pow:
        return f"{_wrap(expr.base, _POWER + 1)}**{_wrap(expr.exp, _POWER + 1)}", _POWER
    if name in ("FloorDiv", "Mod", "PythonMod", "CleanDiv", "IntTrueDiv"):
        operator = {"FloorDiv": "//", "CleanDiv": "//", "IntTrueDiv": "/"}.get(name, " % ")
        base, divisor = expr.args
        return f"{_wrap(base, _MUL)}{operator}{_wrap(divisor, _ATOM)}", _DIV
    return str(expr), _ATOM


def _wrap(expr: sympy.Basic, minimum: int) -> str:
    text, precedence = _format_expr(expr)
    return f"({text})" if precedence < minimum else text


def _print_size(expr: sympy.Expr) -> str:
    text = _format_expr(expr)[0]
    if expr.is_Add:
        try:
            factored = _format_expr(sympy.factor(expr))[0]
        except Exception:
            factored = text
        if len(factored) < len(text):
            text = factored
    return text
