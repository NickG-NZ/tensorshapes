"""Analysis results, in editor coordinates (0-based lines, UTF-16 columns)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

Range = tuple[int, int, int, int]  # start line, start col, end line, end col


@dataclass
class ShapeHint:
    range: Range
    kind: str  # "assign" | "name" | "parameter" | "expression"
    label: str  # e.g. "(B, T, 3*D)"
    detail: str  # e.g. "Tensor(B, T, 3*D) float32"
    inlay: bool


@dataclass
class Diagnostic:
    range: Range
    severity: str  # "error" | "warning" | "info" | "hint"
    message: str


@dataclass
class FunctionReport:
    name: str
    line: int
    status: str  # "ok" | "error" | "skipped"
    message: str


@dataclass
class AnalysisResult:
    hints: list[ShapeHint]
    diagnostics: list[Diagnostic]
    functions: list[FunctionReport]
    elapsed: float

    def to_json(self) -> dict:
        return asdict(self)


class ColumnMapper:
    """Converts Python's UTF-8 byte columns into the UTF-16 columns editors use."""

    def __init__(self, source: str) -> None:
        self.lines = [line.encode("utf-8") for line in source.splitlines()]

    def utf16(self, line: int, byte_col: int) -> int:
        if not 1 <= line <= len(self.lines):
            return byte_col
        prefix = self.lines[line - 1][:byte_col].decode("utf-8", errors="ignore")
        return len(prefix.encode("utf-16-le")) // 2
