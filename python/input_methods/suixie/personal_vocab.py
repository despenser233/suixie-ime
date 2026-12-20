"""Local vocabulary with a single word table, public counts and code preferences.

Version 2 persists personal_words only for lexical data. The four old sections
are transaction-local projections for importers and existing source adapters.

Safety guarantees (aligned with Codex P0 review):
  1. Cross-process exclusive file locking (msvcrt.locking on Windows / fcntl on POSIX)
     combined with in-process RLock protects the entire read-modify-write, migration,
     and clear critical sections across 32-bit PIME ime.py, 64-bit ime_worker.py,
     and 64-bit suixie.pyw.
  2. Fail-closed migration: distinguishes missing file vs valid empty dict vs read/
     decrypt/JSON parse error. Any failure aborts immediately and NEVER deletes or
     overwrites source or target files.
  3. Post-write readback verification confirms every migrated section persisted intact
     before archiving (default) or removing legacy files.
"""
from contextlib import contextmanager
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from . import private_store
from .paths import resolve_root

ROOT = resolve_root()
FILE = ROOT / 'personal_vocab.json'
VERSION = 2
_VIEWS = ('user_words', 'en_words', 'phrases', 'phrase_candidates')

_LOCK = threading.RLock()
_TLS = threading.local()
_LAST_MIGRATION_ERROR = None


def last_migration_error():
    return _LAST_MIGRATION_ERROR


@contextmanager
def _cross_process_lock(target, timeout=5.0):
    """Reentrant in-process + exclusive cross-process lock on <target>.lock."""
    target = Path(target)
    depth = getattr(_TLS, 'lock_depth', 0)
    with _LOCK:
        if depth > 0:
            _TLS.lock_depth = depth + 1
            try:
                yield
            finally:
                _TLS.lock_depth = depth
            return

        lock_path = target.with_suffix('.lock')
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = None
        locked = False
        try:
            fh = open(lock_path, 'a+b')
            # Ensure lock file has at least 1 byte for msvcrt.locking
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b'\x00')
                fh.flush()
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fh.seek(0)
                    if sys.platform == 'win32':
                        import msvcrt
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'Timed out waiting for cross-process lock: {lock_path}')
                    time.sleep(0.005)
            _TLS.lock_depth = 1
            yield
        finally:
            _TLS.lock_depth = 0
            if fh is not None:
                if locked:
                    try:
                        fh.seek(0)
                        if sys.platform == 'win32':
                            import msvcrt
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                try:
                    fh.close()
                except OSError:
                    pass


def _empty_store():
    return {
        'version': VERSION,
        'counts': {},
        'code_prefs': {},
        'user_words': {},
        'en_words': [],
        'phrases': {},
        'phrase_candidates': {},
        'personal_words': {},
    }


def _pw_key(word):
    return word.lower() if (word.isascii() and any(ch.isalpha() for ch in word)) else word


def build_personal_words(store):
    """Build normalized `personal_words` dict from legacy sections WITHOUT summing across sources.

    Preserves canonical casing, per-source counts, enabled state, codes, and existing `manual` flags.
    """
    existing = store.get('personal_words') if isinstance(store.get('personal_words'), dict) else {}
    manual_flags = {
        k: bool(v.get('manual', False))
        for k, v in existing.items()
        if isinstance(k, str) and isinstance(v, dict)
    }
    pw = {}

    def _entry(word):
        k = _pw_key(word)
        ent = pw.get(k)
        if ent is None:
            ent = {
                'word': word,
                'codes': [],
                'sources': {},
                'manual': manual_flags.get(k, False),
            }
            pw[k] = ent
        return ent

    for w, info in (store.get('user_words') or {}).items():
        if isinstance(w, str) and isinstance(info, dict):
            codes = [c for c in info.get('codes', ()) if isinstance(c, str) and c][:6]
            hits = info.get('hits', 0)
            if codes and type(hits) is int and hits >= 1:
                ent = _entry(w)
                ent['word'] = w
                ent['codes'] = list(dict.fromkeys(ent['codes'] + codes))[:6]
                ent['sources']['user_word'] = {
                    'enabled': True,
                    'hits': min(1000, hits),
                    'codes': codes,
                }

    for w in (store.get('en_words') or ()):
        if isinstance(w, str) and w.strip():
            s = w.strip()
            ent = _entry(s)
            # Prefer canonical mixed/proper casing from en_words when user_word didn't set one.
            if 'user_word' not in ent['sources'] or (any(ch.isupper() for ch in s) and ent['word'].islower()):
                ent['word'] = s
            ent['sources']['en_dict'] = {'enabled': True}

    for w, hits in (store.get('phrases') or {}).items():
        if isinstance(w, str) and type(hits) is int and hits >= 0:
            ent = _entry(w)
            p = ent['sources'].get('phrase')
            if p is None:
                p = {'enabled': True, 'hits': 0, 'variants': {}}
                ent['sources']['phrase'] = p
            p['variants'][w] = hits
            p['hits'] = max(p['hits'], hits)

    for w, hits in (store.get('phrase_candidates') or {}).items():
        if isinstance(w, str) and type(hits) is int and hits > 0:
            ent = _entry(w)
            # Only exclude the exact variant if already promoted to phrases.
            p_vars = (ent['sources'].get('phrase') or {}).get('variants') or {}
            if w not in p_vars:
                pc = ent['sources'].get('phrase_candidate')
                if pc is None:
                    pc = {'enabled': False, 'hits': 0, 'variants': {}}
                    ent['sources']['phrase_candidate'] = pc
                pc['variants'][w] = hits
                pc['hits'] = max(pc['hits'], hits)

    # A manual entry survives removal of its last automatically learned source.
    for key, ent in existing.items():
        if manual_flags.get(key) and key not in pw:
            pw[key] = dict(ent, sources={})
    # Dict order carries the English frequency ranking across reloads.
    ordered = {_pw_key(w.strip()): pw[_pw_key(w.strip())]
               for w in store.get('en_words', ()) if _pw_key(w.strip()) in pw}
    ordered.update(pw)
    return ordered


def active_words(store):
    """One display form and one strength per word, even with overlapping evidence."""
    for ent in store['personal_words'].values():
        sources = ent['sources']
        active = [v for name, v in sources.items()
                  if name != 'phrase_candidate' and v.get('enabled', True)]
        if active or ent.get('manual'):
            yield ent, max((s.get('hits', 0) for s in active), default=0)


def english_terms(store):
    return [e['word'] for e, _ in active_words(store)
            if e['word'].isascii() and e['word'][0].isalpha()]


def learn_coded_word(store, word, codes):
    """Promote a confirmed combination once, keeping existing spellings and evidence."""
    words = store['user_words']
    previous = words.get(word, {})
    pending = store['phrase_candidates'].pop(word, 0)
    hits = max(previous.get('hits', 0), pending, store['phrases'].get(word, 0))
    words[word] = {
        'codes': list(dict.fromkeys([*codes, *previous.get('codes', ())]))[:6],
        'hits': min(1000, max(2, hits + 1)),
    }


def source_views_from_personal_words(personal_words):
    """Project `personal_words` back into isolated per-source compatibility views."""
    uw = {}
    en_list = []
    en_seen = set()
    phrases = {}
    cands = {}
    for _, ent in (personal_words or {}).items():
        if not isinstance(ent, dict):
            continue
        word = ent.get('word')
        sources = ent.get('sources')
        if not isinstance(word, str) or not word or not isinstance(sources, dict):
            continue
        u = sources.get('user_word')
        if isinstance(u, dict) and u.get('enabled', True):
            codes = [c for c in (u.get('codes') or ent.get('codes') or ()) if isinstance(c, str) and c][:6]
            hits = u.get('hits', 0)
            if codes and type(hits) is int and hits >= 1:
                uw[word] = {'codes': codes, 'hits': min(1000, hits)}
        e = sources.get('en_dict')
        if isinstance(e, dict) and e.get('enabled', True) and word.isascii():
            wl = word.lower()
            if wl not in en_seen:
                en_seen.add(wl)
                en_list.append(word)
        p = sources.get('phrase')
        if isinstance(p, dict) and p.get('enabled', True):
            p_vars = p.get('variants')
            if isinstance(p_vars, dict) and p_vars:
                for vw, vh in p_vars.items():
                    if isinstance(vw, str) and type(vh) is int and vh >= 0:
                        phrases[vw] = vh
            else:
                ph = p.get('hits', 0)
                if type(ph) is int and ph >= 0:
                    phrases[word] = ph
        pc = sources.get('phrase_candidate')
        if isinstance(pc, dict):
            pc_vars = pc.get('variants')
            if isinstance(pc_vars, dict) and pc_vars:
                for vw, vh in pc_vars.items():
                    if isinstance(vw, str) and type(vh) is int and vh > 0 and vw not in phrases:
                        cands[vw] = vh
            elif word not in phrases:
                pch = pc.get('hits', 0)
                if type(pch) is int and pch > 0:
                    cands[word] = pch
    return {
        'user_words': uw,
        'en_words': en_list,
        'phrases': phrases,
        'phrase_candidates': cands,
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
    out['version'] = data.get('version', VERSION)
    if 'personal_words' in data and not any(k in data for k in _VIEWS):
        # Version 2 stores only the canonical entries. Older callers receive
        # disposable views inside the locked transaction.
        data = {**data, **source_views_from_personal_words(data['personal_words'])}
    if isinstance(data.get('counts'), dict):
        out['counts'] = {
            k: v for k, v in data['counts'].items()
            if isinstance(k, str) and type(v) is int and 0 < v <= 1000000
        }
    if isinstance(data.get('code_prefs'), dict):
        out['code_prefs'] = {
            k: v for k, v in data['code_prefs'].items()
            if isinstance(k, str) and '\t' in k and type(v) is int and 1 <= v <= 1000
        }
    # Promote legacy explicit_code_prefs (hits == 1 -> 2) before dropping the deprecated field.
    if isinstance(data.get('explicit_code_prefs'), dict):
        for k, ts in data['explicit_code_prefs'].items():
            if (isinstance(k, str) and '\t' in k
                    and isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts >= 0
                    and out['code_prefs'].get(k) == 1):
                out['code_prefs'][k] = 2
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
    if isinstance(data.get('personal_words'), dict):
        out['personal_words'] = data['personal_words']
    out['personal_words'] = build_personal_words(out)
    out.update(source_views_from_personal_words(out['personal_words']))
    return out


def _read_dict_strict(path):
    """Strictly read a JSON or DPAPI dict file.

    Returns:
      - None if file does not exist
      - dict if file exists and parses cleanly (empty file -> {})
    Raises:
      - OSError / ValueError on I/O, DPAPI decrypt, UTF-8 decode, or JSON parse error.
    """
    if not path.exists():
        return None
    if path.suffix.lower() == '.dpapi':
        raw = private_store.read(path)
        if raw is None:
            raise ValueError(f'Failed to decrypt legacy file: {path}')
    else:
        raw = path.read_text(encoding='utf8')
    text = raw.strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object in {path}')
    return data


def _validate_section_types(parsed, path):
    """Strictly validate top-level section types on an existing store before any write."""
    if not isinstance(parsed, dict):
        raise ValueError(f'Target store is not a JSON object: {path}')
    if parsed.get('version', 1) not in (1, VERSION):
        raise ValueError(f'Unsupported personal vocabulary version: {path}')
    dict_sections = ('counts', 'code_prefs', 'user_words', 'phrases', 'phrase_candidates')
    for key in dict_sections:
        if key in parsed and not isinstance(parsed[key], dict):
            raise ValueError(f'Invalid type for section {key!r} in {path}: expected dict')
    if 'en_words' in parsed and not isinstance(parsed['en_words'], list):
        raise ValueError(f"Invalid type for section 'en_words' in {path}: expected list")
    if 'personal_words' in parsed and not isinstance(parsed['personal_words'], dict):
        raise ValueError(f"Invalid type for section 'personal_words' in {path}: expected dict")


def _read_target_strict(target):
    """Strictly read existing personal_vocab.json; raise if file exists and is corrupt."""
    if not target.exists():
        return _empty_store()
    raw = target.read_text(encoding='utf8')
    if not raw.strip():
        raise ValueError(f'Target store is empty/truncated: {target}')
    parsed = json.loads(raw)
    _validate_section_types(parsed, target)
    if parsed.get('version') == VERSION:
        if 'personal_words' not in parsed or any(k in parsed for k in _VIEWS):
            raise ValueError(f'Incomplete or ambiguous personal vocabulary: {target}')
        for key, entry in parsed['personal_words'].items():
            if (not isinstance(entry, dict) or not isinstance(entry.get('word'), str)
                    or not entry['word'] or _pw_key(entry['word']) != key
                    or not isinstance(entry.get('sources'), dict)):
                raise ValueError(f'Invalid personal word in {target}')
        result = _normalize(parsed)
        if result['personal_words'] != parsed['personal_words']:
            raise ValueError(f'Lossy personal vocabulary conversion: {target}')
        return result
    return _normalize(parsed)


def _load_for_write_strict(target):
    """Strict loader for write paths (update/set_section/save) inside cross-process lock.

    - If target exists: strictly read & validate section types (never overwrite corrupt target).
    - Else if any legacy file exists: strictly migrate first (never shadow corrupt legacy with a new file).
    - Only when neither target nor legacy files exist: initialize an empty store.
    """
    if target.exists():
        return _read_target_strict(target)
    leg = legacy_paths(target.parent)
    if any(p.exists() for p in leg.values()):
        migrate_legacy(target, remove_legacy=False, archive_legacy=True, strict=True)
        return _read_target_strict(target)
    return _empty_store()


def _write_atomic(path, payload):
    if payload['version'] == VERSION:
        payload = {k: v for k, v in payload.items() if k not in _VIEWS}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        except OSError:
            pass


def migrate_legacy(path=None, remove_legacy=False, archive_legacy=True, strict=True):
    """Fail-closed migration from legacy files into personal_vocab.json.

    - Strictly reads existing target (if any) and EVERY present legacy file BEFORE writing.
    - On any read/decrypt/JSON error: raises (if strict=True) or returns False (if strict=False)
      and leaves ALL source and target files untouched.
    - After atomic write, reads back personal_vocab.json and verifies all sections match
      before archiving (default) or deleting legacy files.
    """
    global _LAST_MIGRATION_ERROR
    target = Path(path) if path is not None else FILE
    with _cross_process_lock(target):
        leg = legacy_paths(target.parent)
        present = [p for p in leg.values() if p.exists()]
        if not present:
            return False

        try:
            base = _read_target_strict(target)

            # 1. Read & validate ALL legacy sources in memory first (zero mutations yet)
            counts_sources = [_read_dict_strict(leg['counts']), _read_dict_strict(leg['counts_dpapi'])]
            code_sources = [_read_dict_strict(leg['code_prefs']), _read_dict_strict(leg['code_prefs_dpapi'])]
            uw_source = _read_dict_strict(leg['user_words'])
            phrases_source = _read_dict_strict(leg['phrases'])
            cand_source = _read_dict_strict(leg['phrase_candidates'])
            en_lines = None
            if leg['en_words'].exists():
                en_lines = leg['en_words'].read_text(encoding='utf-8-sig').splitlines()

            # 2. Merge in memory
            for src in counts_sources:
                if src is None:
                    continue
                for k, v in src.items():
                    if isinstance(k, str) and type(v) is int and 0 < v <= 1000000:
                        base['counts'][k] = min(max(base['counts'].get(k, 0), v), 1000000)

            for src in code_sources:
                if src is None:
                    continue
                for k, v in src.items():
                    if isinstance(k, str) and '\t' in k and type(v) is int and 2 <= v <= 1000:
                        base['code_prefs'][k] = max(base['code_prefs'].get(k, 0), v)

            if uw_source is not None:
                for w, info in uw_source.items():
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

            if en_lines is not None:
                seen = {w.lower() for w in base['en_words']}
                for line in en_lines:
                    s = line.strip()
                    if s and not s.startswith('#') and s.isascii() and s.lower() not in seen:
                        seen.add(s.lower())
                        base['en_words'].append(s)

            if phrases_source is not None:
                for k, v in phrases_source.items():
                    if isinstance(k, str) and 2 <= len(k) <= 64 and type(v) is int and v >= 0:
                        base['phrases'][k] = max(base['phrases'].get(k, 0), v)
            if cand_source is not None:
                for k, v in cand_source.items():
                    if isinstance(k, str) and 2 <= len(k) <= 32 and type(v) is int and v > 0:
                        if k not in base['phrases']:
                            base['phrase_candidates'][k] = max(base['phrase_candidates'].get(k, 0), v)

            expected = _normalize(base)
            _write_atomic(target, expected)

            # 3. Post-write readback verification before touching any legacy source file
            verified = _read_target_strict(target)
            if verified != expected:
                raise ValueError('Post-write readback verification mismatch on personal_vocab.json')

            # 4. Archive (default) or remove legacy files ONLY after verified write
            if remove_legacy:
                for p in present:
                    p.unlink(missing_ok=True)
            elif archive_legacy:
                backup_dir = target.parent / 'legacy_vocab_backup'
                backup_dir.mkdir(parents=True, exist_ok=True)
                for p in present:
                    dst = backup_dir / p.name
                    if dst.exists():
                        dst = backup_dir / f'{p.stem}.{int(time.time())}{p.suffix}'
                    shutil.move(str(p), str(dst))

            _LAST_MIGRATION_ERROR = None
            return True
        except (OSError, ValueError, UnicodeError) as exc:
            _LAST_MIGRATION_ERROR = str(exc)
            if strict:
                raise
            return False


def load(path=None, auto_migrate=True):
    target = Path(path) if path is not None else FILE
    with _cross_process_lock(target):
        if auto_migrate and not target.exists():
            migrate_legacy(target, remove_legacy=False, archive_legacy=True, strict=False)
        if not target.exists():
            return _empty_store()
        try:
            return _read_target_strict(target)
        except (OSError, ValueError):
            return _empty_store()


def save(data, path=None):
    target = Path(path) if path is not None else FILE
    _validate_section_types(data, target)
    with _cross_process_lock(target):
        # Guard against overwriting a corrupt existing target or shadowing corrupt legacy files
        _load_for_write_strict(target)
        _write_atomic(target, _normalize(data))


def update(updater, path=None, *, upgrade=False):
    """Cross-process & thread-safe atomic read-modify-write on personal_vocab.json (fail-closed)."""
    target = Path(path) if path is not None else FILE
    with _cross_process_lock(target):
        data = _load_for_write_strict(target)
        # Only the upgraded PIME writer switches an existing v1 store. A GUI
        # or worker started before the backend rollout must not strand v1 PIME.
        if upgrade and data['version'] == 1:
            backup = target.parent / 'legacy_vocab_backup' / 'personal_vocab.v1.json'
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copyfile(target, backup)
            data['version'] = VERSION
        original = json.dumps(data['personal_words'], ensure_ascii=False)
        res = updater(data)
        if res is not False:
            _validate_section_types(data, target)
            if json.dumps(data['personal_words'], ensure_ascii=False) != original:
                data.update(source_views_from_personal_words(data['personal_words']))
            data = _normalize(data)
            _write_atomic(target, data)
        return data


def get_section(name, path=None):
    return load(path=path)[name]


def set_section(name, value, path=None):
    def _up(data):
        data[name] = value
    return update(_up, path=path)


def clear_all(path=None):
    target = Path(path) if path is not None else FILE
    errors = []
    with _cross_process_lock(target):
        try:
            target.unlink(missing_ok=True)
        except OSError as exc:
            errors.append(f'{target.name}: {exc}')
        for p in legacy_paths(target.parent).values():
            try:
                p.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(f'{p.name}: {exc}')
        backup_dir = target.parent / 'legacy_vocab_backup'
        if backup_dir.exists():
            try:
                shutil.rmtree(backup_dir)
            except OSError as exc:
                errors.append(f'{backup_dir.name}: {exc}')
    if errors:
        raise OSError('Failed to clear some personal vocab files: ' + '; '.join(errors))
