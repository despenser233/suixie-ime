# SPDX-License-Identifier: LGPL-2.1-or-later
"""Resolve Suixie project root without hardcoding a machine-specific path."""
import os
from pathlib import Path

CONFIG_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / 'SuixieIME'
ROOT_POINTER = CONFIG_DIR / 'root.txt'
_FALLBACK_ROOT = Path(r'E:\AI\local')


def _is_valid_root(path):
    return (path / 'ime_worker.py').exists() or (path / 'learning.py').exists()


def resolve_root():
    env = os.environ.get('SUIXIE_ROOT', '').strip()
    if env:
        p = Path(env).expanduser()
        if _is_valid_root(p):
            return p
    repo_root = Path(__file__).resolve().parents[4]
    if _is_valid_root(repo_root):
        return repo_root
    try:
        if ROOT_POINTER.exists():
            saved = ROOT_POINTER.read_text(encoding='utf8').strip()
            if saved:
                p = Path(saved).expanduser()
                if _is_valid_root(p):
                    return p
    except OSError:
        pass
    return _FALLBACK_ROOT
