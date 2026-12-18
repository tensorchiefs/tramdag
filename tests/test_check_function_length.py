"""The function length hook: long bodies, exceptions and stale exceptions."""

# %% imports ---------------------------------------------------------------------------
import subprocess
import sys
from pathlib import Path

import pytest

# %% global variables ------------------------------------------------------------------
SCRIPT = Path(__file__).parents[1] / "tools" / "check_function_length.py"


# %% private functions -----------------------------------------------------------------
def _run(tmp_path: Path, body_lines: int, *allowed: str) -> str:
    """Run the hook on one function with a long docstring and return its output."""
    body = "".join(f"    x{i} = {i}\n\n" for i in range(body_lines))
    docstring = '    """Doc.\n' + "    text\n" * 50 + '    """\n'
    path = tmp_path / "module.py"
    path.write_text(f"def f(\n    a,\n):\n{docstring}{body}")
    run = subprocess.run(
        [sys.executable, SCRIPT, *(f"{path}::{name}" for name in allowed), path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (run.returncode == 1) == bool(run.stdout)
    return run.stdout.replace(str(path), "module.py")


# %% public functions ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("body_lines", "allowed", "output"),
    [
        (40, (), ""),
        (41, (), "module.py::f: 41 lines (max 40)\n"),
        (41, ("f",), ""),
        (40, ("f",), "module.py::f: stale exception\n"),
        (40, ("g",), "module.py::g: stale exception\n"),
    ],
)
def test_counts_code_lines_without_docstring_and_blank_lines(
    tmp_path, body_lines, allowed, output
):
    assert _run(tmp_path, body_lines, *allowed) == output
