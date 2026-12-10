"""JSON-lines server for editors: one request per line on stdin, one response per line on stdout.

Request:  {"id": 1, "path": "/abs/file.py", "source": "...optional unsaved text..."}
Response: {"id": 1, "result": {...AnalysisResult...}}  or  {"id": 1, "error": "message"}

Anything the analyzed code prints (including from C extensions) goes to stderr, so it cannot corrupt the
protocol. Learned hints are cached per file so re-analysis after an edit needs fewer retries.
"""

from __future__ import annotations

import json
import os
import sys
import traceback


def serve() -> int:
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    from tensorshapes.analyzer import analyze_file
    from tensorshapes.symbols import HintStore

    hint_stores: dict[str, HintStore] = {}
    _send(protocol, {"ready": True})
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            path = os.path.abspath(request["path"])
            hints = hint_stores.setdefault(path, HintStore())
            result = analyze_file(path, request.get("source"), hints)
            _send(protocol, {"id": request_id, "result": result.to_json()})
        except Exception as error:
            traceback.print_exc()
            _send(protocol, {"id": request_id, "error": f"{type(error).__name__}: {error}"})
    return 0


def _send(protocol, message: dict) -> None:
    protocol.write(json.dumps(message) + "\n")
    protocol.flush()
