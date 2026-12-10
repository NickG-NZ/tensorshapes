"""Analyze one Python source file: run its functions on symbolic fake tensors and report tensor shapes."""

from __future__ import annotations
import __future__

import ast
import importlib
import inspect
import itertools
import os
import sys
import time
import types
from collections import defaultdict
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from typing import Any

import sympy
import torch
from torch._dispatch.python import enable_python_dispatcher

from tensorshapes.branches import BranchAssumptions, assumed_branches
from tensorshapes.inputs import (
    BuildContext,
    InputBuilder,
    UnsupportedInput,
    function_node_lookup,
    resolve_annotations,
    tensor_spec,
)
from tensorshapes.missing import MissingDependency, missing_package, placeholder_imports
from tensorshapes.patches import symbolic_friendly_torch, symbolic_len
from tensorshapes.recorder import AnalysisTimeout, Observed, Recorder, SequenceValue, SizeValue, TensorValue
from tensorshapes.report import AnalysisResult, ColumnMapper, Diagnostic, FunctionReport, ShapeHint
from tensorshapes.symbols import HintFix, HintStore, SymbolTable

MAX_ATTEMPTS = 24
MAX_SHAPES_SHOWN = 3


@dataclass(frozen=True)
class EntryPoint:
    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    owner: ast.ClassDef | None


@dataclass
class EntryRun:
    recorder: Recorder
    builder: InputBuilder
    context: BuildContext
    result: Any = None
    error: BaseException | None = None
    unsupported: str = ""
    aliases: dict = field(default_factory=dict)


@dataclass
class Labels:
    """Formatted observations, deduplicated in first-seen order."""

    items: dict[str, str] = field(default_factory=dict)  # label -> detail

    def add(self, label: str, detail: str) -> None:
        self.items.setdefault(label, detail)

    def label(self) -> str:
        labels = list(self.items)
        shown = " | ".join(labels[:MAX_SHAPES_SHOWN])
        return shown + (" | …" if len(labels) > MAX_SHAPES_SHOWN else "")

    def detail(self) -> str:
        return "\n".join(self.items.values())


class Observations:
    """Labels per key, kept separately for each entry point that produced them.

    A function's own analysis (its annotated inputs) is preferred over what callers passed in; observations
    from callers are used for code that was not analyzed on its own (e.g. skipped or nested functions).
    """

    def __init__(self) -> None:
        self.by_key: dict[Any, dict[str, Labels]] = defaultdict(dict)

    def add(self, key: Any, entry: str, label: str, detail: str) -> None:
        self.by_key[key].setdefault(entry, Labels()).add(label, detail)

    def pick(self, key: Any, owner: str | None) -> Labels | None:
        per_entry = self.by_key.get(key)
        if not per_entry:
            return None
        if owner in per_entry:
            return per_entry[owner]
        merged = Labels()
        for labels in per_entry.values():
            for label, detail in labels.items.items():
                merged.add(label, detail)
        return merged

    def keys(self):
        return self.by_key.keys()


def analyze_file(
    path: str,
    source: str | None = None,
    hints: HintStore | None = None,
    time_budget_per_function: float = 5.0,
) -> AnalysisResult:
    path = os.path.abspath(path)
    if source is None:
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
    return FileAnalysis(path, source, hints or HintStore(), time_budget_per_function).run()


class FileAnalysis:
    def __init__(self, path: str, source: str, hints: HintStore, time_budget: float) -> None:
        self.path = path
        self.source = source
        self.time_budget = time_budget
        self.symbols = SymbolTable(hints)
        self.columns = ColumnMapper(source)
        self.before_line = Observations()  # (line, name)
        self.assigned_on_line = Observations()  # (line, name)
        self.parameters = Observations()  # (first line, function name, parameter)
        self.expressions = Observations()  # (line, col, end line, end col)
        self.owners: dict[int, str] = {}  # line -> qualname of the entry point whose body holds it
        self.diagnostics: list[Diagnostic] = []
        self.functions: list[FunctionReport] = []

    def run(self) -> AnalysisResult:
        started = time.monotonic()
        try:
            tree = ast.parse(self.source, self.path)
        except SyntaxError as error:
            line = (error.lineno or 1) - 1
            self.diagnostics.append(Diagnostic((line, 0, line, 0), "info", f"tensor-shapes: {error.msg}"))
            return self._result(None, started)
        module = _prepare_module(self.path)
        module.__dict__["len"] = symbolic_len
        self.function_nodes = function_node_lookup(self.path, tree)
        with ExitStack() as stack:
            stack.enter_context(_redirect_stdout_to_stderr())
            stack.enter_context(symbolic_friendly_torch())
            stack.enter_context(self.symbols.fake_mode)
            # Routes composite ops (e.g. matmul) through Python decompositions that keep sizes symbolic, as
            # torch.compile does; without it older torch versions turn symbolic sizes into concrete ones.
            stack.enter_context(enable_python_dispatcher())
            self.placeholders = stack.enter_context(placeholder_imports())
            self._execute_module(tree, module)
            for entry in [] if _is_test_file(self.path) else _entry_points(tree):
                self._analyze_entry(entry, module)
        return self._result(tree, started)

    # ---- module execution ----------------------------------------------------------------------------

    def _execute_module(self, tree: ast.Module, module: types.ModuleType) -> None:
        flags = _future_flags(tree)
        recorder = Recorder(self.path, deadline=time.monotonic() + self.time_budget * 2)
        with recorder.active(), assumed_branches(BranchAssumptions()):
            for statement in tree.body:
                if _skip_top_level(statement):
                    continue
                code = compile(ast.Module([statement], []), self.path, "exec", flags=flags, dont_inherit=True)
                for _ in range(MAX_MISSING_PACKAGES):
                    try:
                        exec(code, module.__dict__)
                    except BaseException as error:
                        if isinstance(error, KeyboardInterrupt):
                            raise
                        if self._use_placeholder(error, statement):
                            continue  # retry the statement with a stand-in for the missing package
                        if not isinstance(error, MissingDependency):  # the import already has a hint
                            self._report_error(error, statement, "module-level code", severity="info")
                    break
        self._absorb(recorder, "<module>", {})

    def _use_placeholder(self, error: BaseException, statement: ast.AST) -> bool:
        """For an import of a package that is not installed: say so once, and stand in for it."""
        package = missing_package(error)
        if package is None or package in self.placeholders.packages:
            return False
        self.placeholders.packages.add(package)
        span = self._range_of(statement)
        message = (
            f"tensor-shapes: {package} is not installed in {sys.executable}, so code that uses it gets no shapes. "
            "Install it there, or point tensorShapes.pythonPath at an environment that has it."
        )
        self.diagnostics.append(Diagnostic((span[0], span[1], span[0], span[1] + 6), "hint", message))
        return True

    # ---- entry points --------------------------------------------------------------------------------

    def _analyze_entry(self, entry: EntryPoint, module: types.ModuleType) -> None:
        report = FunctionReport(entry.qualname, entry.node.lineno - 1, "ok", "")
        self.functions.append(report)
        deadline = time.monotonic() + self.time_budget
        branches = BranchAssumptions()
        run = self._run_entry(entry, module, branches, deadline, rank_choice={}, include_optional=False)
        first_failure: EntryRun | None = None
        tried = [run.context.rank_choice]
        while run.error is not None and time.monotonic() < deadline:
            # Inputs we invented may be what failed: try passing the optional tensors, or other ranks.
            first_failure = first_failure or run
            context = run.context
            if context.optional_tensors and not context.include_optional_tensors:
                variant = (context.rank_choice, True)
            elif (choice := _next_rank_choice(context.rank_option_counts, tried)) is not None:
                tried.append(choice)
                variant = (choice, context.include_optional_tensors)
            else:
                break
            run = self._run_entry(
                entry, module, branches, deadline, rank_choice=variant[0], include_optional=variant[1]
            )
        if run.unsupported:
            if isinstance(run.error, MissingDependency):
                self._absorb(run.recorder, entry.qualname, run.aliases)
            report.status, report.message = "skipped", run.unsupported
            self._name_diagnostic(entry, f"tensor-shapes skipped {entry.qualname}: {run.unsupported}")
            return
        if run.error is not None and first_failure is not None:
            run = first_failure
        self._absorb(run.recorder, entry.qualname, run.aliases)
        assumptions = _describe_assumptions(run.context)
        if run.error is None:
            report.message = f"{assumptions}; annotate for exact names" if assumptions else ""
            self._check_return(entry, module, run.builder, run.result, run.aliases)
            self._run_with_optional_tensors(entry, module, run, deadline)
        elif run.context.guessed_ranks and _raised_by_user_code(run.error):
            # The function's own input checks rejected shapes we made up: a gap in our guess, not a bug.
            report.status = "unresolved"
            line = _raise_line(run.error, self.path)
            where = f" on line {line}" if line else ""
            unannotated = ", ".join(run.context.guessed_ranks)
            report.message = (
                f"could not guess inputs that pass the check{where} ({_short_message(run.error)}); "
                f"annotate {unannotated} with shapes"
            )
            self._name_diagnostic(entry, f"tensor-shapes ({entry.qualname}): {report.message}")
        else:
            report.status = "error"
            # With invented inputs a failure may be our guess, not the code: don't raise a warning for it.
            context = f"{entry.qualname} with {assumptions}" if assumptions else entry.qualname
            severity = "info" if assumptions else "warning"
            report.message = self._report_error(run.error, entry.node, context, severity=severity, aliases=run.aliases)

    def _run_with_optional_tensors(self, entry: EntryPoint, module: types.ModuleType, run: EntryRun, deadline: float):
        """Also show the branches that use `x: Tensor | None = None` when a tensor is passed."""
        context = run.context
        if not context.optional_tensors or context.include_optional_tensors or time.monotonic() >= deadline:
            return
        with_optional = self._run_entry(
            entry, module, BranchAssumptions(), deadline, rank_choice=context.rank_choice, include_optional=True
        )
        if with_optional.error is None and not with_optional.unsupported:
            self._absorb(with_optional.recorder, entry.qualname, with_optional.aliases)

    def _run_entry(
        self,
        entry: EntryPoint,
        module: types.ModuleType,
        branches: BranchAssumptions,
        deadline: float,
        *,
        rank_choice: dict[str, int],
        include_optional: bool,
    ) -> EntryRun:
        """Call an entry point; re-run with adjusted hints or branch assumptions while that might help."""
        applied: set[HintFix] = set()
        for attempt in range(MAX_ATTEMPTS):
            context = BuildContext(
                self.symbols, self.function_nodes, rank_choice=rank_choice, include_optional_tensors=include_optional
            )
            builder = InputBuilder(context, entry.qualname)
            recorder = Recorder(self.path, deadline=deadline)
            mark = len(self.symbols.failed_equalities)
            run = EntryRun(recorder, builder, context)
            branches.start_run()
            try:
                with recorder.active(), assumed_branches(branches):
                    run.result = _call_entry(entry, module, builder)
            except UnsupportedInput as unsupported:
                run.unsupported = str(unsupported)
                return run
            except BaseException as error:
                if isinstance(error, KeyboardInterrupt):
                    raise
                if self._use_placeholder(error, entry.node):
                    continue
                if isinstance(error, MissingDependency) or (reason := _not_a_shape_problem(error)):
                    run.error = error
                    run.unsupported = str(error) if isinstance(error, MissingDependency) else reason
                    run.aliases = self.symbols.local_aliases(builder.named_symbols)
                    return run
                retry = attempt < MAX_ATTEMPTS - 1 and not isinstance(error, AnalysisTimeout)
                fix = self.symbols.propose_hint_fix(mark) if retry else None
                if fix is not None and fix not in applied:  # a repeated fix means the hints are cycling
                    applied.add(fix)
                    self.symbols.hints.apply(fix)
                    continue
                if retry and _raised_by_user_code(error) and branches.flip_latest():
                    continue
                run.error = error
            run.aliases = self.symbols.local_aliases(builder.named_symbols)
            return run
        raise AssertionError("unreachable")

    def _check_return(
        self, entry: EntryPoint, module: types.ModuleType, builder: InputBuilder, result: Any, aliases
    ) -> None:
        function = _resolve_function(entry, module)
        spec = tensor_spec(resolve_annotations(function).get("return")) if function else None
        if spec is None or not isinstance(result, torch.Tensor) or entry.node.returns is None:
            return
        if any(token.startswith("*") or token == "..." for token in spec.dim_tokens):
            return
        expected = builder.known_sizes(spec.dim_tokens)
        actual = list(result.shape)
        mismatch = len(expected) != len(actual)
        if not mismatch:
            for want, got in zip(expected, actual, strict=True):
                if want is not None and sympy.simplify(self.symbols.resolve(got) - self.symbols.resolve(want)):
                    mismatch = True
        if mismatch:
            shown_expected = ", ".join("_" if d is None else self.symbols.format_dim(d, aliases) for d in expected)
            shown_actual, _ = _format_tensor(TensorValue(tuple(actual), result.dtype), self.symbols, aliases)
            message = f"{entry.qualname} returns {shown_actual} but is annotated ({shown_expected})"
            self.diagnostics.append(Diagnostic(self._range_of(entry.node.returns), "warning", message))

    # ---- observations --------------------------------------------------------------------------------

    def _absorb(self, recorder: Recorder, entry: str, aliases: dict) -> None:
        targets = (
            (recorder.before_line, self.before_line),
            (recorder.assigned_on_line, self.assigned_on_line),
            (recorder.parameters, self.parameters),
            (recorder.expressions, self.expressions),
        )
        for observed_by_key, observations in targets:
            for key, observed_values in observed_by_key.items():
                for observed in observed_values:
                    observations.add(key, entry, *_format(observed, self.symbols, aliases))

    def _result(self, tree: ast.Module | None, started: float) -> AnalysisResult:
        hints = self._hints(tree) if tree is not None else []
        return AnalysisResult(hints, self.diagnostics, self.functions, time.monotonic() - started)

    def _hints(self, tree: ast.Module) -> list[ShapeHint]:
        hints: list[ShapeHint] = []
        header_spans = _statement_header_spans(tree)
        for entry in _entry_points(tree):
            for line in range(entry.node.lineno, entry.node.end_lineno + 1):
                self.owners[line] = entry.qualname
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                labels = self._name_labels(node, header_spans)
                if labels:
                    is_store = isinstance(node.ctx, ast.Store)
                    hints.append(self._hint(node, "assign" if is_store else "name", labels, inlay=is_store))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                arguments = node.args
                for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
                    key = (first_line, node.name, argument.arg)
                    labels = self.parameters.pick(key, self.owners.get(node.lineno))
                    if labels and labels.label() != f"= {argument.arg}":
                        hints.append(self._hint(argument, "parameter", labels, inlay=True, name_only=True))
        for key in self.expressions.by_key:
            line, col, end_line, end_col = key
            labels = self.expressions.pick(key, self.owners.get(line))
            span = (
                line - 1,
                self.columns.utf16(line, col),
                end_line - 1,
                self.columns.utf16(end_line, end_col),
            )
            hints.append(ShapeHint(span, "expression", labels.label(), labels.detail(), inlay=False))
        return hints

    def _name_labels(self, node: ast.Name, header_spans: dict[int, tuple[int, int]]) -> Labels | None:
        owner = self.owners.get(node.lineno)
        if isinstance(node.ctx, ast.Store):
            first, last = header_spans.get(node.lineno, (node.lineno, node.lineno))
            merged = Labels()
            for line in range(first, last + 1):
                labels = self.assigned_on_line.pick((line, node.id), owner)
                for label, detail in (labels.items if labels else {}).items():
                    merged.add(label, detail)
            return merged if merged.items else self.before_line.pick((node.lineno, node.id), owner)
        labels = self.before_line.pick((node.lineno, node.id), owner)
        if labels is None and node.lineno in header_spans:
            labels = self.before_line.pick((header_spans[node.lineno][0], node.id), owner)
        return labels

    def _hint(self, node: ast.AST, kind: str, labels: Labels, *, inlay: bool, name_only: bool = False) -> ShapeHint:
        span = self._range_of(node)
        if name_only:  # ast.arg spans include the annotation; hover/inlay should sit on the name
            span = (span[0], span[1], span[0], span[1] + len(node.arg))
        return ShapeHint(span, kind, labels.label(), labels.detail(), inlay)

    def _range_of(self, node: ast.AST) -> tuple[int, int, int, int]:
        return (
            node.lineno - 1,
            self.columns.utf16(node.lineno, node.col_offset),
            node.end_lineno - 1,
            self.columns.utf16(node.end_lineno, node.end_col_offset),
        )

    # ---- diagnostics ---------------------------------------------------------------------------------

    def _report_error(
        self, error: BaseException, fallback: ast.AST, context: str, *, severity: str = "warning", aliases=None
    ) -> str:
        message = self.symbols.rename_raw_symbols(_short_message(error), aliases)
        span = self._error_span(error) or self._range_of(fallback)
        if isinstance(fallback, (ast.FunctionDef, ast.AsyncFunctionDef)) and span == self._range_of(fallback):
            span = self._def_name_range(fallback)
        self.diagnostics.append(Diagnostic(span, severity, f"tensor-shapes ({context}): {message}"))
        return message

    def _error_span(self, error: BaseException) -> tuple[int, int, int, int] | None:
        deepest = None
        for frame, lasti in _traceback_frames(error.__traceback__):
            if frame.f_code.co_filename == self.path:
                deepest = (frame.f_code, lasti)
        if deepest is None:
            return None
        code, lasti = deepest
        positions = list(code.co_positions())
        if not 0 <= lasti // 2 < len(positions):
            return None
        line, end_line, col, end_col = positions[lasti // 2]
        if None in (line, end_line, col, end_col):
            return None
        return (line - 1, self.columns.utf16(line, col), end_line - 1, self.columns.utf16(end_line, end_col))

    def _name_diagnostic(self, entry: EntryPoint, message: str) -> None:
        self.diagnostics.append(Diagnostic(self._def_name_range(entry.node), "hint", message))

    def _def_name_range(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int, int, int]:
        line_text = self.source.splitlines()[node.lineno - 1]
        start = line_text.find(node.name, max(0, line_text.find("def ")))
        start = max(start, 0)
        return (node.lineno - 1, start, node.lineno - 1, start + len(node.name))


# ---- helpers -----------------------------------------------------------------------------------------


def _format(observed: Observed, symbols: SymbolTable, aliases: dict) -> tuple[str, str]:
    if isinstance(observed, SizeValue):
        size = symbols.format_dim(observed.value, aliases)
        return f"= {size}", f"int = {size}"
    if isinstance(observed, TensorValue):
        return _format_tensor(observed, symbols, aliases)
    formatted = [_format_tensor(item, symbols, aliases) for item in observed.items]
    labels = [label for label, _ in formatted]
    kind = "tuple" if observed.is_tuple else "list"
    if len(set(labels)) == 1:
        label = f"{labels[0]} ×{len(labels)}"
        return label, f"{kind} of {len(labels)} × {formatted[0][1]}"
    open_, close = ("(", ")") if isinstance(observed, SequenceValue) and observed.is_tuple else ("[", "]")
    return open_ + ", ".join(labels) + close, f"{kind}: " + ", ".join(detail for _, detail in formatted)


def _format_tensor(value: TensorValue, symbols: SymbolTable, aliases: dict) -> tuple[str, str]:
    dims = ", ".join(symbols.format_dim(d, aliases) for d in value.shape)
    label = f"({dims})"
    return label, f"Tensor{label} {str(value.dtype).removeprefix('torch.')}"


def _prepare_module(path: str) -> types.ModuleType:
    name, package, root = _module_identity(path)
    importlib.invalidate_caches()  # files created since the last analysis must be importable
    if root not in sys.path:
        sys.path.insert(0, root)
    _purge_user_modules(root)
    _purge_shadowing_package(name.split(".")[0], root)
    if package:
        # Import the parent package first: its __init__ may import this module, which must not find the
        # analyzed module half-executed.
        with suppress(BaseException):
            importlib.import_module(package)
    existing = sys.modules.get(name)
    if existing is not None and not _is_under(getattr(existing, "__file__", None), root):
        name = "__tensorshapes_target__"
    module = types.ModuleType(name)
    module.__file__ = path
    module.__package__ = package
    sys.modules[name] = module
    return module


def _module_identity(path: str) -> tuple[str, str, str]:
    directory, filename = os.path.split(path)
    stem = os.path.splitext(filename)[0]
    parts = [] if stem == "__init__" else [stem]
    while os.path.exists(os.path.join(directory, "__init__.py")):
        parts.insert(0, os.path.basename(directory))
        directory = os.path.dirname(directory)
    name = ".".join(parts) or stem
    package = name if stem == "__init__" else name.rpartition(".")[0]
    return name, package, directory


def _purge_user_modules(root: str) -> None:
    for name, module in list(sys.modules.items()):
        if _is_under(getattr(module, "__file__", None), root):
            del sys.modules[name]


def _purge_shadowing_package(top_level: str, root: str) -> None:
    """Drop same-named modules imported from elsewhere (e.g. another project analyzed by this process)."""
    if not os.path.exists(os.path.join(root, top_level)):
        return
    for name, module in list(sys.modules.items()):
        if (name == top_level or name.startswith(top_level + ".")) and not _is_under(
            getattr(module, "__file__", None), root
        ):
            del sys.modules[name]


def _is_under(file: str | None, root: str) -> bool:
    if not file:
        return False
    file = os.path.abspath(file)
    parts = file.split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return False
    return file.startswith(root.rstrip(os.sep) + os.sep)


def _raised_by_user_code(error: BaseException) -> bool:
    """True for a ``raise`` in the user's code (e.g. input validation), not an error inside torch."""
    frames = list(_traceback_frames(error.__traceback__))
    if not frames:
        return False
    innermost = frames[-1][0].f_code.co_filename
    return not innermost.startswith((os.path.dirname(torch.__file__), os.path.dirname(__file__)))


def _not_a_shape_problem(error: BaseException) -> str | None:
    """Failures from what the function does besides tensor math, which fake tensors cannot stand in for."""
    if isinstance(error, OSError):
        return f"reads or writes files ({_short_message(error)})"
    message = str(error)
    if ".numpy() is not supported for tensor subclasses" in message or "Cannot access data pointer" in message:
        return "needs tensor values (converts to numpy or reads data)"
    if "_apply(): Couldn't swap" in message:
        return "moves parameters between devices"
    if "not linked with support for cuda" in message or "Torch not compiled with CUDA" in message:
        return "needs a CUDA device"
    return None


def _raise_line(error: BaseException, path: str) -> int | None:
    """1-based line of the innermost frame in the analyzed file."""
    line = None
    for frame, _ in _traceback_frames(error.__traceback__):
        if frame.f_code.co_filename == path:
            line = frame.f_lineno
    return line


def _is_test_file(path: str) -> bool:
    """Tests run real side effects (files, subprocesses) and take fixtures; they are not analyzed."""
    name = os.path.basename(path)
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


MAX_RANK_VARIANTS = 24
MAX_MISSING_PACKAGES = 8  # retries of one statement, each standing in for one more missing package


def _next_rank_choice(option_counts: dict[str, int], tried: list[dict[str, int]]) -> dict[str, int] | None:
    """The most likely untried combination of guessed ranks: fewest steps away from each parameter's first guess."""
    keys = sorted(option_counts)
    if not keys or len(tried) >= MAX_RANK_VARIANTS:
        return None
    seen = {tuple(choice.get(k, 0) for k in keys) for choice in tried}
    ranges = [range(min(option_counts[k], 4)) for k in keys]
    for combo in sorted(itertools.product(*ranges), key=lambda c: (sum(c), max(c), c)):
        if combo not in seen:
            return dict(zip(keys, combo, strict=True))
    return None


def _describe_assumptions(context: BuildContext) -> str:
    parts = [f"{name}: rank {rank}" for name, rank in context.guessed_ranks.items()]
    if parts:
        parts[0] = "guessed " + parts[0]
    if context.include_optional_tensors and context.optional_tensors:
        parts.append("given " + ", ".join(context.optional_tensors))
    return ", ".join(parts)


def _future_flags(tree: ast.Module) -> int:
    flags = 0
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "__future__":
            for alias in statement.names:
                feature = getattr(__future__, alias.name, None)
                if feature is not None:
                    flags |= feature.compiler_flag
    return flags


def _skip_top_level(statement: ast.stmt) -> bool:
    if isinstance(statement, (ast.For, ast.AsyncFor, ast.While, ast.Expr)):
        return True
    if isinstance(statement, ast.If):
        test = ast.unparse(statement.test)
        return "__name__" in test
    return False


def _entry_points(tree: ast.Module) -> list[EntryPoint]:
    script_entries = _script_entry_names(tree)
    entries = []
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if statement.name not in script_entries and not statement.name.startswith("test_"):
                entries.append(EntryPoint(statement.name, statement, None))
        elif isinstance(statement, ast.ClassDef):
            for member in statement.body:
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if member.name.startswith("__") and member.name != "__call__":
                    continue
                if any(_decorator_name(d) in ("property", "setter", "deleter") for d in member.decorator_list):
                    continue
                entries.append(EntryPoint(f"{statement.name}.{member.name}", member, statement))
    return entries


def _script_entry_names(tree: ast.Module) -> set[str]:
    """Functions a script runs as its program (``main`` and anything called from ``__main__`` code)."""
    names = {"main"}
    for statement in tree.body:
        if _skip_top_level(statement):
            for node in ast.walk(statement):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    names.add(node.func.id)
    return names


def _decorator_name(decorator: ast.expr) -> str:
    if isinstance(decorator, ast.Name):
        return decorator.id
    if isinstance(decorator, ast.Attribute):
        return decorator.attr
    return ""


def _resolve_function(entry: EntryPoint, module: types.ModuleType) -> Any:
    if entry.owner is None:
        function = module.__dict__.get(entry.node.name)
    else:
        cls = module.__dict__.get(entry.owner.name)
        function = inspect.getattr_static(cls, entry.node.name, None) if cls else None
        if isinstance(function, (staticmethod, classmethod)):
            function = function.__func__
    return inspect.unwrap(function) if callable(function) else None


def _call_entry(entry: EntryPoint, module: types.ModuleType, builder: InputBuilder) -> Any:
    function = _resolve_function(entry, module)
    if function is None or not hasattr(function, "__code__"):
        raise UnsupportedInput("not a plain Python function at runtime")
    if entry.owner is None:
        args, kwargs = builder.call_arguments(function, skip_first=False)
        return function(*args, **kwargs)
    cls = module.__dict__[entry.owner.name]
    raw = inspect.getattr_static(cls, entry.node.name)
    if isinstance(raw, staticmethod):
        args, kwargs = builder.call_arguments(function, skip_first=False)
        return function(*args, **kwargs)
    if isinstance(raw, classmethod):
        args, kwargs = builder.call_arguments(function, skip_first=True)
        return function(cls, *args, **kwargs)
    instance = builder.instance_of(cls)
    args, kwargs = builder.call_arguments(function, skip_first=True)
    return function(instance, *args, **kwargs)


def _statement_header_spans(tree: ast.Module) -> dict[int, tuple[int, int]]:
    """Map each line to the line span of the innermost statement header that contains it."""
    spans: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
            last = max(node.lineno, body[0].lineno - 1)
        else:
            last = node.end_lineno or node.lineno
        for line in range(node.lineno, last + 1):
            current = spans.get(line)
            if current is None or (last - node.lineno) < (current[1] - current[0]):
                spans[line] = (node.lineno, last)
    return spans


def _traceback_frames(tb):
    while tb is not None:
        yield tb.tb_frame, tb.tb_lasti
        tb = tb.tb_next


def _short_message(error: BaseException) -> str:
    text = str(error).strip() or type(error).__name__
    lines = [line for line in text.splitlines() if line.strip()]
    kept = []
    for line in lines:
        if line.startswith(("For more information", "Caused by", "User Stack", "Potential framework")):
            break
        kept.append(line.strip())
        if len(kept) == 2:
            break
    message = " ".join(kept)
    if len(message) > 300:
        message = message[:297] + "..."
    return f"{type(error).__name__}: {message}"


class _redirect_stdout_to_stderr:
    def __enter__(self):
        self._previous = sys.stdout
        sys.stdout = sys.stderr

    def __exit__(self, *exc):
        sys.stdout = self._previous
