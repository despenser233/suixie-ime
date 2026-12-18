"""Unified local personal vocabulary & memory store (personal_vocab.json).

Consolidates 6 scattered legacy files into ONE plaintext JSON file:
  - counts            (formerly phrase_counts.json / .dpapi)
  - code_prefs        (formerly code_prefs.json / .dpapi)
  - user_words        (formerly user_words.json)
  - en_words          (formerly user_en_words.txt)
  - phrases           (formerly my_phrases.json)
  - phrase_candidates (formerly phrase_candidates.json)

Provides thread-safe atomic read/modify/write, automatic one-shot lossless migration
from any existing legacy files, and one-call clearing.
"""
import json
import os
import threading
from pathlib import Path
from . import private_store
from .paths import resolve_root

ROOT = resolve_root()
FILE = ROOT / 'personal_vocab.json'
VERSION = 1

_LOCK = threading.RLock()


def _empty_store():
    return {
        'version': VERSION,
        'counts': {},
        'code_prefs': {},
        'user_words': {},
        'en_words': [],
        'phrases': {},
        'phrase_candidates': {},
    }


def legacy_paths(root=None):
    base = Path(root) if root is not None else FILE.parent
    return {
        'counts': base / 'phrase_counts.json',
        'counts_dpapi': base / 'phrase_counts.dpapi',
        'code_prefs': base / 'code_prefs.json',
        'code_prefs_dpapi': base / 'code_prefs.dpapi',
        'user_words': base / 'user_words.json',
        'en_words': base / 'user_en_words.txt',
        'phrases': base / 'my_phrases.json',
        'phrase_candidates': base / 'phrase_candidates.json',
    }


def _normalize(data):
    out = _empty_store()
    if not isinstance(data, dict):
        return out
    if isinstance(data.get('counts'), dict):
        out['counts'] = {
            k: v for k, v in data['counts'].items()
            if isinstance(k, str) and type(v) is int and 0 < v <= 1000000
        }
    if isinstance(data.get('code_prefs'), dict):
        out['code_prefs'] = {
            k: v for k, v in data['code_prefs'].items()
            if isinstance(k, str) and '\t' in k and type(v) is int and 2 <= v <= 1000
        }
    if isinstance(data.get('user_words'), dict):
        uw = {}
        for w, info in data['user_words'].items():
            if isinstance(w, str) and isinstance(info, dict):
                codes = [c for c in info.get('codes', ()) if isinstance(c, str) and c]
                hits = info.get('hits', 2)
                if codes and isinstance(hits, int) and hits >= 1:
                    uw[w] = {'codes': codes[:6], 'hits': min(1000, hits)}
        out['user_words'] = uw
    if isinstance(data.get('en_words'), list):
        seen = set()
        en_list = []
        for w in data['en_words']:
            if isinstance(w, str):
                s = w.strip()
                if s and s.isascii() and s.lower() not in seen:
                    seen.add(s.lower())
                    en_list.append(s)
        out['en_words'] = en_list
    if isinstance(data.get('phrases'), dict):
        out['phrases'] = {
            k: v for k, v in data['phrases'].items()
            if isinstance(k, str) and 2 <= len(k) <= 64 and type(v) is int and v >= 0
        }
    if isinstance(data.get('phrase_candidates'), dict):
        out['phrase_candidates'] = {
            k: v for k, v in data['phrase_candidates'].items()
            if isinstance(k, str) and 2 <= len(k) <= 32 and type(v) is int and v > 0
        }
    return out


def _read_legacy_dict(path):
    try:
        if not path.exists():
            return {}
        raw = private_store.read(path)
        data = json.loads(raw or '{}')
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf8')
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        except OSError:
            pass


def migrate_legacy(path=None, remove_legacy=True):
    """Merge any existing legacy files into personal_vocab.json and optionally clean them up."""
    target = Path(path) if path is not None else FILE
    with _LOCK:
        leg = legacy_paths(target.parent)
        present = [p for p in leg.values() if p.exists()]
        if not present:
            return False

        if target.exists():
            try:
                base = _normalize(json.loads(target.read_text(encoding='utf8')))
            except (OSError, ValueError):
                base = _empty_store()
        else:
            base = _empty_store()

        # 1. counts
        for key in ('counts', 'counts_dpapi'):
            for k, v in _read_legacy_dict(leg[key]).items():
                if isinstance(k, str) and type(v) is int and 0 < v <= 1000000:
                    base['counts'][k] = min(max(base['counts'].get(k, 0), v), 1000000)

        # 2. code_prefs
        for key in ('code_prefs', 'code_prefs_dpapi'):
            for k, v in _read_legacy_dict(leg[key]).items():
                if isinstance(k, str) and '\t' in k and type(v) is int and 2 <= v <= 1000:
                    base['code_prefs'][k] = max(base['code_prefs'].get(k, 0), v)

        # 3. user_words
        for w, info in _read_legacy_dict(leg['user_words']).items():
            if isinstance(w, str) and isinstance(info, dict):
                codes = [c for c in info.get('codes', ()) if isinstance(c, str) and c]
                hits = info.get('hits', 2)
                if codes and isinstance(hits, int) and hits >= 1:
                    prev = base['user_words'].get(w)
                    if prev is None:
                        base['user_words'][w] = {'codes': codes[:6], 'hits': min(1000, hits)}
                    else:
                        merged_codes = list(dict.fromkeys(prev['codes'] + codes))[:6]
                        base['user_words'][w] = {'codes': merged_codes, 'hits': max(prev['hits'], min(1000, hits))}

        # 4. en_words
        if leg['en_words'].exists():
            try:
                seen = {w.lower() for w in base['en_words']}
                for line in leg['en_words'].read_text(encoding='utf-8-sig').splitlines():
                    s = line.strip()
                    if s and not s.startswith('#') and s.isascii() and s.lower() not in seen:
                        seen.add(s.lower())
                        base['en_words'].append(s)
            except OSError:
                pass

        # 5. phrases & phrase_candidates
        for k, v in _read_legacy_dict(leg['phrases']).items():
            if isinstance(k, str) and 2 <= len(k) <= 64 and type(v) is int and v >= 0:
                base['phrases'][k] = max(base['phrases'].get(k, 0), v)
        for k, v in _read_legacy_dict(leg['phrase_candidates']).items():
            if isinstance(k, str) and 2 <= len(k) <= 32 and type(v) is int and v > 0:
                if k not in base['phrases']:
                    base['phrase_candidates'][k] = max(base['phrase_candidates'].get(k, 0), v)

        _write_atomic(target, _normalize(base))
        if remove_legacy:
            for p in present:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        return True


def load(path=None, auto_migrate=True):
    target = Path(path) if path is not None else FILE
    with _LOCK:
        if auto_migrate and not target.exists():
            migrate_legacy(target, remove_legacy=True)
        if not target.exists():
            return _empty_store()
        try:
            raw = target.read_text(encoding='utf8')
            return _normalize(json.loads(raw or '{}'))
        except (OSError, ValueError):
            return _empty_store()


def save(data, path=None):
    target = Path(path) if path is not None else FILE
    with _LOCK:
        _write_atomic(target, _normalize(data))


def update(updater, path=None):
    """Thread-safe atomic read-modify-write on personal_vocab.json."""
    target = Path(path) if path is not None else FILE
    with _LOCK:
        data = load(target, auto_migrate=True)
        res = updater(data)
        if res is not False:
            _write_atomic(target, _normalize(data))
        return data


def get_section(name, path=None):
    return load(path=path)[name]


def set_section(name, value, path=None):
    def _up(data):
        data[name] = value
    return update(_up, path=path)


def clear_all(path=None):
    target = Path(path) if path is not None else FILE
    with _LOCK:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        for p in legacy_paths(target.parent).values():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
