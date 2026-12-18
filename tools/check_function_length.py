#!/usr/bin/env python3
"""Fail on functions with a body of more than 40 lines of code.

The count takes the lines from the first to the last statement of the body,
without the docstring and without blank lines. A nested function counts in
its parent and on its own.

Usage: ``python tools/check_function_length.py [PATH::QUALNAME]... FILE...``.
Each ``PATH::QUALNAME`` argument names an allowed exception. An exception for a
function that is short enough is stale and fails too. The exit code is 1 when
a finding exists.
"""

# %% imports ---------------------------------------------------------------------------
import ast
import sys
from pathlib import Path

# %% global variables ------------------------------------------------------------------
MAX_LINES = 40


# %% private functions -----------------------------------------------------------------
def _lengths(path: str) -> dict[str, int]:
    """Return the body length of each function in a file by qualified name."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    lengths = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(
                child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
            ):
                visit(child, prefix)
                continue
            name = f"{prefix}{child.name}"
            visit(child, f"{name}.")
            if isinstance(child, ast.ClassDef):
                continue
            body = child.body[ast.get_docstring(child) is not None :]
            span = lines[body[0].lineno - 1 : body[-1].end_lineno] if body else []
            lengths[f"{path}::{name}"] = sum(bool(line.strip()) for line in span)

    visit(ast.parse("\n".join(lines)), "")
    return lengths


def _findings(arguments: list[str]) -> list[str]:
    """Return a message for each long function and each stale exception."""
    allowed = {argument for argument in arguments if "::" in argument}
    paths = [argument for argument in arguments if "::" not in argument]
    lengths = {
        name: length for path in paths for name, length in _lengths(path).items()
    }
    stale = {name for name in allowed if name.split("::")[0] in paths}
    return [
        f"{name}: {length} lines (max {MAX_LINES})"
        for name, length in lengths.items()
        if length > MAX_LINES and name not in allowed
    ] + [
        f"{name}: stale exception"
        for name in sorted(stale)
        if lengths.get(name, 0) <= MAX_LINES
    ]


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    findings = _findings(sys.argv[1:])
    print("\n".join(findings), end="\n" if findings else "")
    sys.exit(bool(findings))
