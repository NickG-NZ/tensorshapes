"use strict";

const fs = require("node:fs");
const path = require("node:path");
const vscode = require("vscode");
const { AnalyzerClient } = require("./analyzerClient");
const { FileShapes, hoverMarkdown, summarize } = require("./hints");

const SEVERITY = {
  error: vscode.DiagnosticSeverity.Error,
  warning: vscode.DiagnosticSeverity.Warning,
  info: vscode.DiagnosticSeverity.Information,
  hint: vscode.DiagnosticSeverity.Hint,
};

/** @param {vscode.ExtensionContext} context */
function activate(context) {
  const output = vscode.window.createOutputChannel("Tensor Shapes", { log: true });
  const diagnostics = vscode.languages.createDiagnosticCollection("tensor-shapes");
  const inlayChanged = new vscode.EventEmitter();
  const status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 90);
  status.command = "tensorShapes.showOutput";
  const shapes = new Map(); // uri -> FileShapes
  const scheduled = new Map(); // uri -> timeout
  const state = new Map(); // uri -> {running, again}
  const clients = new Map(); // python path -> AnalyzerClient

  const settings = () => vscode.workspace.getConfiguration("tensorShapes");
  const pythonPackageDir = bundledPythonDir(context.extensionPath);

  async function clientFor(document) {
    const python = await pythonPath(document.uri);
    let client = clients.get(python);
    if (!client) {
      const folder = vscode.workspace.getWorkspaceFolder(document.uri);
      client = new AnalyzerClient({
        python,
        pythonPackageDir,
        cwd: folder ? folder.uri.fsPath : path.dirname(document.uri.fsPath),
        timeoutMs: settings().get("timeoutSeconds", 60) * 1000,
        log: (line) => output.info(line),
      });
      clients.set(python, client);
    }
    return client;
  }

  function wanted(document) {
    return document.languageId === "python" && document.uri.scheme === "file" && /\btorch\b/.test(document.getText());
  }

  function schedule(document, delayMs) {
    if (!wanted(document)) return;
    const key = document.uri.toString();
    clearTimeout(scheduled.get(key));
    scheduled.set(key, setTimeout(() => analyze(document), delayMs));
  }

  async function analyze(document) {
    const key = document.uri.toString();
    const current = state.get(key) || { running: false, again: false };
    state.set(key, current);
    if (current.running) {
      current.again = true;
      return;
    }
    current.running = true;
    updateStatus();
    const text = document.getText();
    try {
      const client = await clientFor(document);
      const result = await client.analyze(document.uri.fsPath, text);
      shapes.set(key, new FileShapes(result, text.split(/\r?\n/)));
      publishDiagnostics(document.uri, result);
      inlayChanged.fire();
      output.info(`${path.basename(document.uri.fsPath)}: ${summarize(result).text} functions in ${result.elapsed.toFixed(2)}s`);
    } catch (error) {
      output.error(`${path.basename(document.uri.fsPath)}: ${error.message}`);
    } finally {
      current.running = false;
      updateStatus();
      if (current.again) {
        current.again = false;
        analyze(document);
      }
    }
  }

  function publishDiagnostics(uri, result) {
    if (!settings().get("diagnostics", true)) {
      diagnostics.delete(uri);
      return;
    }
    diagnostics.set(
      uri,
      result.diagnostics.map((d) => {
        const diagnostic = new vscode.Diagnostic(toRange(d.range), d.message, SEVERITY[d.severity]);
        diagnostic.source = "tensor-shapes";
        return diagnostic;
      }),
    );
  }

  function updateStatus() {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document.languageId !== "python" || !wanted(editor.document)) {
      status.hide();
      return;
    }
    const key = editor.document.uri.toString();
    const running = state.get(key)?.running;
    const file = shapes.get(key);
    if (running) {
      status.text = "$(sync~spin) Shapes";
    } else if (file) {
      const { counts, text } = summarize(file.result);
      status.text = `$(symbol-array) Shapes ${text}`;
      status.tooltip = file.result.functions
        .map((fn) => `${fn.status === "ok" ? "✓" : fn.status === "error" ? "✗" : "–"} ${fn.name}${fn.message ? `: ${fn.message}` : ""}`)
        .join("\n");
      status.backgroundColor = counts.error ? new vscode.ThemeColor("statusBarItem.warningBackground") : undefined;
    } else {
      status.text = "$(symbol-array) Shapes";
    }
    status.show();
  }

  const linesOf = (document) => document.getText().split(/\r?\n/);

  context.subscriptions.push(
    output,
    diagnostics,
    status,
    inlayChanged,
    vscode.languages.registerHoverProvider("python", {
      provideHover(document, position) {
        const file = shapes.get(document.uri.toString());
        const hint = file?.hoverAt(position.line, position.character, linesOf(document));
        if (!hint) return undefined;
        return new vscode.Hover(new vscode.MarkdownString(hoverMarkdown(hint)), toRange(hint.range));
      },
    }),
    vscode.languages.registerInlayHintsProvider("python", {
      onDidChangeInlayHints: inlayChanged.event,
      provideInlayHints(document, range) {
        const file = shapes.get(document.uri.toString());
        if (!file) return [];
        const options = {
          assignments: settings().get("inlayHints.assignments", true),
          parameters: settings().get("inlayHints.parameters", false),
        };
        return file.inlayHints(range.start.line, range.end.line, linesOf(document), options).map((h) => {
          const hint = new vscode.InlayHint(new vscode.Position(h.line, h.character), h.label, vscode.InlayHintKind.Type);
          hint.paddingLeft = false;
          return hint;
        });
      },
    }),
    vscode.workspace.onDidOpenTextDocument((document) => schedule(document, 0)),
    vscode.workspace.onDidSaveTextDocument((document) => schedule(document, 0)),
    vscode.workspace.onDidChangeTextDocument((event) => {
      if (settings().get("trigger") === "onType" && event.contentChanges.length) {
        schedule(event.document, settings().get("debounceMs", 800));
      }
    }),
    vscode.workspace.onDidCloseTextDocument((document) => {
      shapes.delete(document.uri.toString());
      diagnostics.delete(document.uri);
    }),
    vscode.window.onDidChangeActiveTextEditor((editor) => {
      if (editor && !shapes.has(editor.document.uri.toString())) schedule(editor.document, 0);
      updateStatus();
    }),
    vscode.workspace.onDidChangeConfiguration((event) => {
      if (event.affectsConfiguration("tensorShapes.pythonPath") || event.affectsConfiguration("python")) restart();
      inlayChanged.fire();
    }),
    vscode.commands.registerCommand("tensorShapes.analyze", () => {
      const editor = vscode.window.activeTextEditor;
      if (editor) analyze(editor.document);
    }),
    vscode.commands.registerCommand("tensorShapes.restart", restart),
    vscode.commands.registerCommand("tensorShapes.showOutput", () => output.show()),
    { dispose: () => clients.forEach((client) => client.stop()) },
  );

  function restart() {
    clients.forEach((client) => client.stop());
    clients.clear();
    vscode.workspace.textDocuments.forEach((document) => schedule(document, 0));
  }

  vscode.workspace.textDocuments.forEach((document) => schedule(document, 0));
  updateStatus();
}

function toRange([startLine, startCol, endLine, endCol]) {
  return new vscode.Range(startLine, startCol, endLine, endCol);
}

function bundledPythonDir(extensionPath) {
  const bundled = path.join(extensionPath, "python");
  if (fs.existsSync(path.join(bundled, "tensorshapes"))) return bundled;
  return path.join(extensionPath, "..", "src"); // running from the source checkout
}

async function pythonPath(resource) {
  const configured = vscode.workspace.getConfiguration("tensorShapes", resource).get("pythonPath");
  if (configured) return configured;
  const pythonExtension = vscode.extensions.getExtension("ms-python.python");
  if (pythonExtension) {
    try {
      if (!pythonExtension.isActive) await pythonExtension.activate();
      const environments = pythonExtension.exports?.environments;
      const active = environments?.getActiveEnvironmentPath(resource);
      if (active) {
        const resolved = await environments.resolveEnvironment(active);
        const executable = resolved?.executable?.uri?.fsPath || active.path;
        if (executable) return executable;
      }
    } catch {
      // fall through to settings
    }
  }
  const fallback = vscode.workspace.getConfiguration("python", resource).get("defaultInterpreterPath");
  return fallback || (process.platform === "win32" ? "python" : "python3");
}

function deactivate() {}

module.exports = { activate, deactivate };
