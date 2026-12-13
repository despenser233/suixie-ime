"""Shared path setup for tests run from any working directory."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IME_PYTHON = ROOT / 'suixie-ime' / 'python'


def setup(ime_python=None):
    """Ensure repo root and IME python directory are on sys.path."""
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    base = Path(ime_python).resolve() if ime_python else DEFAULT_IME_PYTHON
    base_str = str(base)
    if base_str not in sys.path:
        sys.path.insert(0, base_str)
    return base
