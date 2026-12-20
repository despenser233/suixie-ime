# SPDX-License-Identifier: LGPL-2.1-or-later
"""Prebuild the Rime and char-pinyin caches for the installed Suixie plugin.

Run with PIME's 32-bit Python after syncing the plugin (setup.ps1 does this).
Getting the one-off Rime deployment and 28 MB dictionary cache build out of
the way here means a logon prewarm only has to spawn the backend and create
a session, which takes well under the TSF client's 2-second activation
timeout.  If a later change invalidates the caches again, the logon prewarm
still absorbs the rebuild without PIME's 15-second hang watchdog killing the
backend (prewarm requests do not carry seqNum).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

PIME = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "PIME" / "python"
if str(PIME) not in sys.path:
    sys.path.insert(0, str(PIME))

from input_methods.suixie import rerank, rime_engine  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    engine = rime_engine.Engine()
    try:
        # Select the schema and load its tables now; otherwise this cost moves
        # to the first real keystroke after logon.
        engine.step(ord("n"))
    finally:
        engine.close()
    t1 = time.perf_counter()
    table = rerank._char_pinyins()
    t2 = time.perf_counter()
    print(f"rime={t1 - t0:.2f}s char_pinyins={t2 - t1:.2f}s entries={len(table)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
