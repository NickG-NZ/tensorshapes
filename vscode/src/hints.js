// Pure functions over analysis results (no VS Code dependency).
// Ranges are [startLine, startCol, endLine, endCol], 0-based lines, UTF-16 columns.
"use strict";

/** Results stay usable while the user edits: a hint is trusted only if its lines are unchanged. */
class FileShapes {
  constructor(result, analyzedLines) {
    this.result = result;
    this.analyzedLines = analyzedLines;
  }

  isCurrent(range, currentLines) {
    for (let line = range[0]; line <= range[2]; line++) {
      if (currentLines[line] !== this.analyzedLines[line]) return false;
    }
    return true;
  }

  /** The innermost hint covering a position, so hovering `x` in `x.view(...)` shows x, and `.view` the result. */
  hoverAt(line, character, currentLines) {
    let best = null;
    for (const hint of this.result.hints) {
      if (!contains(hint.range, line, character) || !this.isCurrent(hint.range, currentLines)) continue;
      if (!best || size(hint.range) < size(best.range)) best = hint;
    }
    return best;
  }

  inlayHints(startLine, endLine, currentLines, { assignments = true, parameters = false } = {}) {
    const seen = new Set();
    const shown = [];
    for (const hint of this.result.hints) {
      if (!hint.inlay) continue;
      if (hint.kind === "assign" && !assignments) continue;
      if (hint.kind === "parameter" && !parameters) continue;
      const [line, , , endCol] = hint.range;
      if (line < startLine || line > endLine || !this.isCurrent(hint.range, currentLines)) continue;
      const name = currentLines[line].slice(hint.range[1], endCol);
      if (hint.label === `= ${name}`) continue; // `T = T` adds nothing
      const key = `${line}:${endCol}`;
      if (seen.has(key)) continue;
      seen.add(key);
      shown.push({ line, character: endCol, label: inlayLabel(hint) });
    }
    return shown;
  }

  diagnostics() {
    return this.result.diagnostics;
  }
}

function inlayLabel(hint) {
  return hint.label.startsWith("= ") ? ` ${hint.label}` : `: ${hint.label}`;
}

function hoverMarkdown(hint) {
  const lines = hint.detail.split("\n").map((detail) => (detail.startsWith("int") ? detail : `torch.${detail}`));
  return "```python\n" + lines.join("\n") + "\n```";
}

function contains([startLine, startCol, endLine, endCol], line, character) {
  if (line < startLine || line > endLine) return false;
  if (line === startLine && character < startCol) return false;
  if (line === endLine && character > endCol) return false;
  return true;
}

function size([startLine, startCol, endLine, endCol]) {
  return (endLine - startLine) * 100000 + (endCol - startCol);
}

function summarize(result) {
  const counts = { ok: 0, error: 0, skipped: 0 };
  for (const fn of result.functions) counts[fn.status] = (counts[fn.status] || 0) + 1;
  const total = result.functions.length;
  return { counts, total, text: `${counts.ok}/${total}` };
}

module.exports = { FileShapes, hoverMarkdown, summarize };
