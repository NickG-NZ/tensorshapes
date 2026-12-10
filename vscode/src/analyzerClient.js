// Talks to `python -m tensorshapes --server` over JSON lines. Has no VS Code dependency so it can be tested
// with plain node.
"use strict";

const { spawn } = require("node:child_process");
const readline = require("node:readline");

class AnalyzerClient {
  /**
   * @param {{python: string, pythonPackageDir: string, cwd?: string, timeoutMs: number, log: (line: string) => void}} options
   */
  constructor(options) {
    this.options = options;
    this.process = null;
    this.ready = null;
    this.nextId = 1;
    this.pending = new Map(); // id -> {resolve, reject, timer}
  }

  start() {
    if (this.process) return this.ready;
    const { python, pythonPackageDir, cwd, log } = this.options;
    const separator = process.platform === "win32" ? ";" : ":";
    const env = {
      ...process.env,
      PYTHONPATH: [pythonPackageDir, process.env.PYTHONPATH].filter(Boolean).join(separator),
      PYTHONUNBUFFERED: "1",
    };
    log(`starting ${python} -m tensorshapes --server`);
    const child = spawn(python, ["-m", "tensorshapes", "--server"], { cwd, env, stdio: ["pipe", "pipe", "pipe"] });
    this.process = child;
    this.ready = new Promise((resolve, reject) => {
      const lines = readline.createInterface({ input: child.stdout });
      lines.on("line", (line) => {
        let message;
        try {
          message = JSON.parse(line);
        } catch {
          log(`unexpected output: ${line}`);
          return;
        }
        if (message.ready) {
          resolve();
          return;
        }
        const request = this.pending.get(message.id);
        if (!request) return;
        this.pending.delete(message.id);
        clearTimeout(request.timer);
        if (message.error) request.reject(new Error(message.error));
        else request.resolve(message.result);
      });
      child.once("error", (error) => {
        log(`failed to start analyzer: ${error.message}`);
        reject(error);
      });
      child.once("exit", (code, signal) => {
        log(`analyzer exited (${signal || code})`);
        reject(new Error(`analyzer exited before it was ready (${signal || code})`));
        this._failAll(new Error(`analyzer exited (${signal || code})`));
        if (this.process === child) this.process = null;
      });
    });
    readline.createInterface({ input: child.stderr }).on("line", (line) => log(line));
    return this.ready;
  }

  /** Analyze a file; `source` is the (possibly unsaved) text to analyze in place of the file on disk. */
  async analyze(path, source) {
    await this.start();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`analysis timed out after ${this.options.timeoutMs} ms; restarting analyzer`));
        this.stop();
      }, this.options.timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.process.stdin.write(JSON.stringify({ id, path, source }) + "\n");
    });
  }

  stop() {
    const child = this.process;
    this.process = null;
    this.ready = null;
    this._failAll(new Error("analyzer stopped"));
    if (child) child.kill();
  }

  _failAll(error) {
    for (const [id, request] of this.pending) {
      clearTimeout(request.timer);
      request.reject(error);
      this.pending.delete(id);
    }
  }
}

module.exports = { AnalyzerClient };
