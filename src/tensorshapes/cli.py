"""Command line: annotate a file's source with inferred shapes, print JSON, or serve editor requests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tensorshapes", description=__doc__)
    parser.add_argument("file", nargs="?", help="Python file to analyze")
    parser.add_argument("--json", action="store_true", help="print the raw analysis as JSON")
    parser.add_argument("--server", action="store_true", help="serve JSON-lines requests on stdin")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    if args.server:
        from tensorshapes.server import serve

        return serve()
    if not args.file:
        parser.error("a file is required unless --server is given")

    from tensorshapes.analyzer import analyze_file

    result = analyze_file(args.file)
    if args.json:
        print(json.dumps(result.to_json(), indent=1))
    else:
        print(render(args.file, result))
    return 0


def render(path: str, result) -> str:
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    notes: dict[int, list[str]] = defaultdict(list)
    for hint in sorted(result.hints, key=lambda h: h.range):
        if hint.inlay:
            line, start, _, end = hint.range
            name = lines[line][start:end]
            note = f"{name}: {hint.label}"
            if note not in notes[line]:
                notes[line].append(note)
    width = min(max((len(line) for line in lines), default=0), 88)
    output = []
    for number, text in enumerate(lines):
        if notes[number]:
            output.append(f"{text:<{width}}  # " + "; ".join(notes[number]))
        else:
            output.append(text)
    output.append("")
    for diagnostic in result.diagnostics:
        line = diagnostic.range[0] + 1
        output.append(f"{os.path.basename(path)}:{line}: {diagnostic.severity}: {diagnostic.message}")
    for function in result.functions:
        suffix = f" — {function.message}" if function.message else ""
        output.append(f"[{function.status:>7}] {function.name}{suffix}")
    output.append(f"analyzed in {result.elapsed:.2f}s")
    return "\n".join(output)


if __name__ == "__main__":
    sys.exit(main())
