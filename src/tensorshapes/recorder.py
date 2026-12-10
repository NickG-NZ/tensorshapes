"""Record the shapes of tensors flowing through one source file while its code runs on fake tensors.

Three sources of observations, all keyed by source positions in the analyzed file:
- line events: tensor-valued locals before each line runs, and which line (re)assigned them
- a TorchFunctionMode: the result of every torch op, attributed to the call expression in the file
- returns: results of calls into the file's own functions and modules, attributed to the call site
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import CodeType, FrameType
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

Span = tuple[int, int, int, int]  # (line, byte_col, end_line, end_byte_col), lines 1-based
MAX_SEQUENCE_LENGTH = 16


@dataclass(frozen=True)
class TensorValue:
    shape: tuple[int | torch.SymInt, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class SequenceValue:
    items: tuple[TensorValue, ...]
    is_tuple: bool


@dataclass(frozen=True)
class SizeValue:
    """A symbolic integer, e.g. ``T`` from ``B, T, D = x.shape``. Plain ints are not recorded."""

    value: torch.SymInt


Observed = TensorValue | SequenceValue | SizeValue


def observe(value: Any) -> Observed | None:
    if isinstance(value, torch.SymInt):
        return SizeValue(value)
    if isinstance(value, torch.Tensor):
        return TensorValue(tuple(value.shape), value.dtype)
    if isinstance(value, (tuple, list)) and 0 < len(value) <= MAX_SEQUENCE_LENGTH:
        items = [observe(item) for item in value]
        if all(isinstance(item, TensorValue) for item in items):
            return SequenceValue(tuple(items), isinstance(value, tuple))
    return None


class AnalysisTimeout(Exception):
    pass


class Recorder:
    def __init__(self, filename: str, deadline: float | None = None) -> None:
        self.filename = filename
        self.deadline = deadline
        self.before_line: dict[tuple[int, str], list[Observed]] = defaultdict(list)
        self.assigned_on_line: dict[tuple[int, str], list[Observed]] = defaultdict(list)
        self.parameters: dict[tuple[int, str, str], list[Observed]] = defaultdict(list)
        self.expressions: dict[Span, list[Observed]] = defaultdict(list)
        self._frame_state: dict[int, tuple[int, dict[str, tuple[int, Observed]]]] = {}
        self._positions: dict[CodeType, list] = {}

    # ---- activation ----------------------------------------------------------------------------------

    @contextmanager
    def active(self) -> Iterator[None]:
        previous_trace = sys.gettrace()
        hook = torch.nn.modules.module.register_module_forward_hook(self._module_forward_hook)
        sys.settrace(self._global_trace)
        try:
            with _OpRecorderMode(self), _alarm_at(self.deadline):
                yield
        finally:
            sys.settrace(previous_trace)
            hook.remove()
            self._frame_state.clear()

    def is_own_code(self, code: CodeType) -> bool:
        return code.co_filename == self.filename

    # ---- line tracing --------------------------------------------------------------------------------

    def _global_trace(self, frame: FrameType, event: str, arg: Any):
        if self.is_own_code(frame.f_code):
            return self._local_trace
        return None

    def _local_trace(self, frame: FrameType, event: str, arg: Any):
        if event not in ("line", "return"):
            return self._local_trace
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise AnalysisTimeout("analysis time budget exceeded")
        snapshot = _tensor_locals(frame)
        state = self._frame_state.get(id(frame))
        if state is None:
            self._record_parameters(frame, snapshot)
        else:
            previous_line, previous_snapshot = state
            for name, (identity, value) in snapshot.items():
                old = previous_snapshot.get(name)
                if old is None or old[0] != identity:
                    self.assigned_on_line[(previous_line, name)].append(value)
        if event == "line":
            for name, (_, value) in snapshot.items():
                self.before_line[(frame.f_lineno, name)].append(value)
            self._frame_state[id(frame)] = (frame.f_lineno, snapshot)
        else:
            self._frame_state.pop(id(frame), None)
            caller = frame.f_back
            if caller is not None and self.is_own_code(caller.f_code):
                self._record_expression(caller, arg)
        return self._local_trace

    def _record_parameters(self, frame: FrameType, snapshot: dict[str, tuple[int, Observed]]) -> None:
        code = frame.f_code
        count = code.co_argcount + code.co_kwonlyargcount
        for name in code.co_varnames[:count]:
            if name in snapshot:
                self.parameters[(code.co_firstlineno, code.co_name, name)].append(snapshot[name][1])

    # ---- expression results --------------------------------------------------------------------------

    def record_result(self, value: Any) -> None:
        """Record an op or module result at the user's expression that called it directly.

        Results produced inside library code (the conv inside ``nn.Sequential``, ``F.conv2d`` inside
        ``nn.Conv2d``) are not attributed to the user's call, which would show them as alternative shapes.
        """
        frame = sys._getframe(2)
        while frame is not None and _is_dispatch_plumbing(frame.f_code.co_filename):
            frame = frame.f_back
        if frame is not None and self.is_own_code(frame.f_code):
            self._record_expression(frame, value)

    def _record_expression(self, frame: FrameType, value: Any) -> None:
        observed = observe(value)
        if observed is None:
            return
        span = self._span(frame)
        if span is not None:
            self.expressions[span].append(observed)

    def _span(self, frame: FrameType) -> Span | None:
        code = frame.f_code
        positions = self._positions.get(code)
        if positions is None:
            positions = self._positions[code] = list(code.co_positions())
        index = frame.f_lasti // 2
        if not 0 <= index < len(positions):
            return None
        line, end_line, col, end_col = positions[index]
        if None in (line, end_line, col, end_col):
            return None
        return (line, col, end_line, end_col)

    def _module_forward_hook(self, module: torch.nn.Module, inputs: Any, output: Any) -> None:
        self.record_result(output)


_TORCH_DIR = os.path.dirname(torch.__file__)
_OWN_DIR = os.path.dirname(__file__)
_PLUMBING = {
    os.path.join(_TORCH_DIR, *parts)
    for parts in (
        ("overrides.py",),
        ("_tensor.py",),
        ("_compile.py",),
        ("_jit_internal.py",),
        ("nn", "modules", "module.py"),
        ("utils", "_device.py"),
        ("utils", "_contextlib.py"),
    )
}


def _is_dispatch_plumbing(filename: str) -> bool:
    """Frames between a call in user code and the op/module it called (dispatch, wrappers, our patches)."""
    return filename in _PLUMBING or filename.startswith(_OWN_DIR)


@contextmanager
def _alarm_at(deadline: float | None) -> Iterator[None]:
    """Interrupt long-running library code too (the line tracer only sees the analyzed file's own code)."""
    usable = (
        deadline is not None and hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    )
    if not usable:
        yield
        return

    def interrupt(signum, frame):
        raise AnalysisTimeout("analysis time budget exceeded")

    previous = signal.signal(signal.SIGALRM, interrupt)
    # Keep firing after the deadline: library code may catch (and swallow) the first interruption.
    signal.setitimer(signal.ITIMER_REAL, max(deadline - time.monotonic(), 0.001), 0.05)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _OpRecorderMode(TorchFunctionMode):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__()
        self.recorder = recorder

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.recorder.record_result(result)
        return result


def _tensor_locals(frame: FrameType) -> dict[str, tuple[int, Observed]]:
    snapshot = {}
    for name, value in frame.f_locals.items():
        observed = observe(value)
        if observed is not None:
            snapshot[name] = (id(value), observed)
    return snapshot
