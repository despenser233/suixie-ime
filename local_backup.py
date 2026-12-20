# -*- coding: utf-8 -*-
"""Compact daily local backup for Suixie IME critical user data.

Stores verified daily snapshots under %LOCALAPPDATA%\\SuixieIME\\backups\\daily\\YYYY-MM-DD\\
(outside the repo, PIME install dir, and test temp roots).
Rotation is strictly PER FILE: each file keeps its own latest 7 valid daily versions, so a
corrupt/missing file on subsequent days NEVER evicts the last valid copy of that file.
Validates JSON / JSONL parseability, weight matrix schema, non-empty size, and SHA-256
before publishing.
"""
import datetime
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

DEFAULT_FILES = ("shadow_events.jsonl", "ranker_weights.json", "personal_vocab.json")
MAX_DAILY_KEEP = 7


def default_backup_root() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "SuixieIME" / "backups" / "daily"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _validate_weights(obj: dict):
    """Validate 24d (or matching) MLP weight dict structure so corrupt JSON is rejected."""
    W1 = obj.get("mlp_W1")
    b1 = obj.get("mlp_b1")
    w2 = obj.get("mlp_w2")
    b2 = obj.get("mlp_b2")
    if not isinstance(W1, list) or not W1 or not isinstance(W1[0], list) or not W1[0]:
        return False, "bad_mlp_W1"
    hidden = len(W1[0])
    if not all(isinstance(row, list) and len(row) == hidden for row in W1):
        return False, "ragged_mlp_W1"
    if not isinstance(b1, list) or len(b1) != hidden:
        return False, "bad_mlp_b1"
    if not isinstance(w2, list) or len(w2) != hidden:
        return False, "bad_mlp_w2"
    if not isinstance(b2, (int, float)):
        return False, "bad_mlp_b2"
    return True, "ok"


def _validate_file(name: str, data: bytes):
    """Return (ok, meta_dict) verifying non-empty & parseable content."""
    if not data or len(data) < 2:
        return False, {"reason": "empty"}
    try:
        if name.endswith(".jsonl"):
            lines = [ln for ln in data.decode("utf-8").splitlines() if ln.strip()]
            if not lines:
                return False, {"reason": "no_lines"}
            for ln in lines:
                obj = json.loads(ln)
                if not isinstance(obj, dict):
                    return False, {"reason": "bad_line_type"}
            return True, {"lines": len(lines), "bytes": len(data), "sha256": _sha256_bytes(data)}
        obj = json.loads(data.decode("utf-8"))
        if not isinstance(obj, dict) or not obj:
            return False, {"reason": "empty_json_object"}
        if name == "ranker_weights.json":
            ok, reason = _validate_weights(obj)
            if not ok:
                return False, {"reason": reason}
        return True, {"bytes": len(data), "sha256": _sha256_bytes(data)}
    except Exception as exc:
        return False, {"reason": f"parse_error:{type(exc).__name__}"}


def _is_day_dir(p: Path) -> bool:
    return p.is_dir() and len(p.name) == 10 and p.name[4] == "-" and p.name[7] == "-"


def _load_manifest(day_dir: Path) -> dict:
    mp = day_dir / "manifest.json"
    if not mp.exists():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_manifest(day_dir: Path, manifest: dict):
    mp = day_dir / "manifest.json"
    if not manifest:
        mp.unlink(missing_ok=True)
        return
    tmp_m = day_dir / ".manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_m, mp)


def _prune_per_file(root: Path, name: str, keep: int):
    """Keep strictly the latest `keep` VALID daily backups of `name`, leaving other files intact."""
    if keep <= 0 or not root.exists():
        return
    valid_days = []
    for d in sorted(p for p in root.iterdir() if _is_day_dir(p)):
        fp = d / name
        if fp.exists() and fp.is_file():
            valid_days.append(d)
    while len(valid_days) > keep:
        oldest = valid_days.pop(0)
        (oldest / name).unlink(missing_ok=True)
        m = _load_manifest(oldest)
        if name in m:
            m.pop(name, None)
            _save_manifest(oldest, m)
        # Clean up directory ONLY when no backup files remain inside it
        remaining = [p for p in oldest.iterdir() if p.name != "manifest.json"]
        if not remaining:
            shutil.rmtree(oldest, ignore_errors=True)


def backup_now(src_dir: Path, backup_root: Path = None, files=DEFAULT_FILES,
               day_str: str = None, keep: int = MAX_DAILY_KEEP, force: bool = False) -> dict:
    """Create/refresh today's verified backup and rotate strictly per file."""
    src_dir = Path(src_dir)
    root = Path(backup_root) if backup_root is not None else default_backup_root()
    day = day_str or datetime.date.today().strftime("%Y-%m-%d")
    day_dir = root / day

    results = {}
    old_manifest = _load_manifest(day_dir) if day_dir.exists() else {}
    new_manifest = dict(old_manifest)
    wrote_any = False

    for name in files:
        sp = src_dir / name
        if not sp.exists():
            results[name] = "missing_skipped"
            continue
        try:
            data = sp.read_bytes()
        except OSError:
            results[name] = "read_error"
            continue
        ok, meta = _validate_file(name, data)
        if not ok:
            results[name] = f"rejected:{meta['reason']}"
            continue
        if not force and old_manifest.get(name, {}).get("sha256") == meta["sha256"]:
            dst = day_dir / name
            if dst.exists():
                results[name] = "unchanged"
                continue
        day_dir.mkdir(parents=True, exist_ok=True)
        dst = day_dir / name
        tmp = day_dir / f".{name}.tmp"
        try:
            tmp.write_bytes(data)
            if _sha256_bytes(tmp.read_bytes()) != meta["sha256"]:
                tmp.unlink(missing_ok=True)
                results[name] = "rejected:verify_mismatch"
                continue
            os.replace(tmp, dst)
        except OSError:
            tmp.unlink(missing_ok=True)
            results[name] = "write_error"
            continue
        new_manifest[name] = meta
        wrote_any = True
        results[name] = "backed_up"
        # Prune ONLY this file's older versions, and ONLY after the new valid copy succeeded
        _prune_per_file(root, name, keep)

    if wrote_any or (day_dir.exists() and new_manifest != old_manifest):
        day_dir.mkdir(parents=True, exist_ok=True)
        _save_manifest(day_dir, new_manifest)

    return {"day": day, "dir": str(day_dir), "results": results}


class DailyBackupScheduler:
    """Lightweight daemon scheduler: checks once at startup and periodically across midnight.

    - Skips a day once ALL present valid files have been successfully backed up today.
    - Retries failed/rejected files on the next check interval.
    - Never blocks keystrokes.
    """

    def __init__(self, src_dir: Path, backup_root: Path = None, files=DEFAULT_FILES,
                 keep: int = MAX_DAILY_KEEP, interval_sec: float = 3600.0, clock=None):
        self.src_dir = Path(src_dir)
        self.backup_root = Path(backup_root) if backup_root is not None else default_backup_root()
        self.files = tuple(files)
        self.keep = keep
        self.interval_sec = max(0.05, float(interval_sec))
        self.clock = clock or datetime.date.today
        self._lock = threading.Lock()
        self._done_day = None
        self._stop = threading.Event()
        self._thread = None

    def run_once(self) -> dict:
        today = self.clock().strftime("%Y-%m-%d")
        with self._lock:
            if self._done_day == today:
                return {"day": today, "skipped": True, "results": {}}
        res = backup_now(self.src_dir, self.backup_root, files=self.files, day_str=today, keep=self.keep)
        # Mark day complete only when no file failed/rejected
        all_ok = all(v in ("backed_up", "unchanged", "missing_skipped") for v in res["results"].values())
        any_present = any(v in ("backed_up", "unchanged") for v in res["results"].values())
        if all_ok and any_present:
            with self._lock:
                self._done_day = today
        return res

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="suixie-daily-backup", daemon=True)
            self._thread.start()

    def _loop(self):
        try:
            self.run_once()
        except Exception:
            pass
        while not self._stop.wait(self.interval_sec):
            try:
                self.run_once()
            except Exception:
                pass

    def stop(self):
        self._stop.set()


def clear_all_backups(backup_root: Path = None) -> int:
    """Explicitly remove all daily backups (used when user requests full private-data wipe)."""
    root = Path(backup_root) if backup_root is not None else default_backup_root()
    if not root.exists():
        return 0
    removed = 0
    for p in list(root.iterdir()):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    return removed


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    res = backup_now(src)
    print(json.dumps(res, ensure_ascii=False, indent=2))
