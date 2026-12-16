"""Make `python -m pytest` from this checkout import THIS checkout's code.

The shared virtualenv carries an editable install whose path points at the
main checkout's src/, so from a git worktree the tests would otherwise run
against the main checkout instead of the work being tested. Prepending this
file's own src/ is a no-op in the main checkout (same directory the .pth
names) and correct in every worktree.
"""
import sys
from pathlib import Path

_src = str(Path(__file__).resolve().parent / "src")
if sys.path and sys.path[0] != _src:
    sys.path.insert(0, _src)
