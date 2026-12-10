// End-to-end: the real Python analyzer behind the extension's client and hint logic.
// Set TENSORSHAPES_PYTHON to an interpreter with torch (defaults to the repo's .venv).
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { AnalyzerClient } = require("../src/analyzerClient");
const { FileShapes, hoverMarkdown } = require("../src/hints");

const repo = path.join(__dirname, "..", "..");
const python = process.env.TENSORSHAPES_PYTHON || path.join(repo, ".venv", "bin", "python");
const example = path.join(repo, "examples", "transformer.py");

function client() {
  return new AnalyzerClient({
    python,
    pythonPackageDir: path.join(repo, "src"),
    cwd: repo,
    timeoutMs: 120000,
    log: () => {},
  });
}

test("hover, inlay hints and diagnostics for the example model", async () => {
  const analyzer = client();
  try {
    const source = fs.readFileSync(example, "utf8");
    const lines = source.split("\n");
    const file = new FileShapes(await analyzer.analyze(example, source), lines);

    const qLine = lines.findIndex((l) => l.includes("q = q.view"));
    const hover = file.hoverAt(qLine, lines[qLine].indexOf("q ="), lines);
    assert.equal(hover.label, "(B, n_heads, T, D//n_heads)");
    assert.match(hoverMarkdown(hover), /torch\.Tensor\(B, n_heads, T, D\/\/n_heads\) float32/);

    // Hovering the method name shows the result of that call, not the variable.
    const viewHover = file.hoverAt(qLine, lines[qLine].indexOf("view"), lines);
    assert.equal(viewHover.label, "(B, T, n_heads, D//n_heads)");

    const inlays = file.inlayHints(qLine, qLine, lines);
    assert.deepEqual(inlays.map((h) => h.label), [": (B, n_heads, T, D//n_heads)"]);

    const warnings = file.diagnostics().filter((d) => d.severity === "warning");
    assert.equal(warnings.length, 1);
    assert.match(warnings[0].message, /\[B, 128\] X \[256, 10\]/);

    // Edited lines stop showing stale results; untouched lines keep them.
    const edited = [...lines];
    edited[qLine] = edited[qLine].replace("transpose(1, 2)", "transpose(1, 3)");
    assert.equal(file.hoverAt(qLine, lines[qLine].indexOf("q ="), edited), null);
    assert.ok(file.hoverAt(qLine + 1, lines[qLine + 1].indexOf("k ="), edited));
  } finally {
    analyzer.stop();
  }
});

test("unsaved source is analyzed instead of the file on disk", async () => {
  const analyzer = client();
  try {
    const source = "import torch\n\ndef f(n: int):\n    y = torch.ones(n, 5)\n    return y\n";
    const result = await analyzer.analyze(path.join(repo, "examples", "unsaved.py"), source);
    const lines = source.split("\n");
    const hint = new FileShapes(result, lines).hoverAt(3, 4, lines);
    assert.equal(hint.label, "(n, 5)");
  } finally {
    analyzer.stop();
  }
});
