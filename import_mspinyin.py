"""Import personal Chinese vocabulary from Microsoft Pinyin (ChsPinyinIH.dat / custom .txt) into Suixie IME."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
_IME_PY = ROOT / 'suixie-ime' / 'python'
if str(_IME_PY) not in sys.path:
    sys.path.insert(0, str(_IME_PY))

from input_methods.suixie import habits, private_store, rerank, rime_engine

_IH_MAGIC = b'\x55\xaa\x88\x80'
_IH_SKIP_BYTES = 0x1000
_SENSITIVE = re.compile(r'密码|验证|校验|银行|支付|账号|口令|密钥|转账|医疗|身份证|信用卡|安全码|动态码')
_PURE_ZH = re.compile(r'^[\u4e00-\u9fff]{2,8}$')
_PURE_PY = re.compile(r'^[a-z]{2,48}$')


def default_ih_path():
    appdata = os.environ.get('APPDATA')
    if not appdata:
        return None
    p = Path(appdata) / 'Microsoft' / 'InputMethod' / 'Chs' / 'ChsPinyinIH.dat'
    return p if p.exists() else None


def _dict_path():
    return ROOT / 'suixie-ime' / 'python' / 'input_methods' / 'suixie' / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml'


def _load_rime_known_words(dict_path=None):
    dp = Path(dict_path) if dict_path is not None else _dict_path()
    known = set()
    if dp.exists():
        with dp.open(encoding='utf8') as f:
            for line in f:
                w, sep, _ = line.partition('\t')
                if sep and 2 <= len(w) <= 8:
                    known.add(w)
    return known


def extract_from_ih(path, valid_chars=None):
    """Extract null-terminated UTF-16LE Chinese words (2-8 chars) from Microsoft Pinyin ChsPinyinIH.dat."""
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_bytes()
    if len(raw) < 16 or raw[:4] != _IH_MAGIC:
        raise ValueError(f'Not a valid Microsoft Pinyin ChsPinyinIH.dat file: {p.name}')
    chars = valid_chars if valid_chars is not None else set(rerank._char_pinyins().keys())
    body = raw[_IH_SKIP_BYTES:] if len(raw) > _IH_SKIP_BYTES else raw
    decoded = body.decode('utf-16le', errors='ignore')
    seen = set()
    out = []
    for word in decoded.split('\x00'):
        if not _PURE_ZH.fullmatch(word):
            continue
        if word in seen or _SENSITIVE.search(word):
            continue
        if chars and not all(c in chars for c in word):
            continue
        seen.add(word)
        out.append(word)
    return out


def extract_from_text(path, valid_chars=None):
    """Extract (word, optional_code) pairs from a UTF-8 plaintext word list (.txt)."""
    p = Path(path)
    if not p.exists():
        return []
    chars = valid_chars if valid_chars is not None else set(rerank._char_pinyins().keys())
    seen = set()
    out = []
    for raw_line in p.read_text(encoding='utf-8-sig').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        word = parts[0].strip()
        code = parts[1].strip().lower().replace(' ', '') if len(parts) >= 2 else ''
        if not _PURE_ZH.fullmatch(word) or _SENSITIVE.search(word):
            continue
        if chars and not all(c in chars for c in word):
            continue
        if code and not _PURE_PY.fullmatch(code):
            code = ''
        key = (word, code)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def word_to_code(word, char_pinyins=None):
    """Build primary full-pinyin code (no spaces) for a Chinese word using Rime single-char readings."""
    table = char_pinyins if char_pinyins is not None else rerank._char_pinyins()
    syls = []
    for ch in word:
        pys = table.get(ch)
        if not pys:
            return ''
        syls.append(pys[0])
    code = ''.join(syls)
    return code if _PURE_PY.fullmatch(code) else ''


def import_phrase_path(rime_user_dir=None):
    base = Path(rime_user_dir) if rime_user_dir is not None else rime_engine.default_user_dir()
    return base / 'mspinyin_import.txt'


def custom_phrase_path(rime_user_dir=None):
    base = Path(rime_user_dir) if rime_user_dir is not None else rime_engine.default_user_dir()
    return base / 'custom_phrase.txt'


def _read_existing_phrases(path):
    entries = {}
    if not path.exists():
        return entries
    for lineno, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        parts = s.split('\t')
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f'Malformed line {lineno} in {path.name}')
        if len(parts) >= 3 and not parts[2].isdigit():
            raise ValueError(f'Invalid weight at line {lineno} in {path.name}')
        weight = int(parts[2]) if len(parts) >= 3 else 1
        entries[(parts[0], parts[1])] = max(weight, entries.get((parts[0], parts[1]), 0))
    return entries


def _write_phrases_atomic(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = '# Rime mspinyin_import (UTF-8, imported from Microsoft Pinyin / user list)\n# format: word<TAB>pinyin<TAB>weight\n'
    lines = [f'{word}\t{code}\t{weight}\n' for (word, code), weight in entries.items()]
    content = header + ''.join(lines)
    tmp_path = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    try:
        tmp_path.write_text(content, encoding='utf8')
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def import_ms_pinyin(ih_path=None, text_paths=None, rime_user_dir=None,
                     habits_file=None, dict_path=None, seed_freq=False,
                     max_freq_seed=1000, dry_run=False):
    """Import OOV personal words into Rime mspinyin_import.txt and optionally seed known-word counts."""
    char_py = rerank._char_pinyins()
    valid_chars = set(char_py.keys())
    known = _load_rime_known_words(dict_path)

    src_ih = Path(ih_path) if ih_path is not None else (None if text_paths else default_ih_path())
    word_pairs = []  # list of (word, explicit_code)
    seen_words = set()
    if src_ih is not None and src_ih.exists():
        for w in extract_from_ih(src_ih, valid_chars=valid_chars):
            if w not in seen_words:
                seen_words.add(w)
                word_pairs.append((w, ''))
    for tp in (text_paths or ()):
        for w, code in extract_from_text(tp, valid_chars=valid_chars):
            if (w, code) not in seen_words:
                seen_words.add((w, code))
                word_pairs.append((w, code))

    imp_file = import_phrase_path(rime_user_dir)
    existing = _read_existing_phrases(imp_file)
    oov_added = 0
    in_dict_words = []

    for w, explicit_code in word_pairs:
        if w in known and not explicit_code:
            in_dict_words.append(w)
            continue
        code = explicit_code or word_to_code(w, char_py)
        if not code:
            continue
        if (w, code) not in existing:
            existing[(w, code)] = 1
            oov_added += 1

    freq_seeded = 0
    habits_payload = None
    target_file = None
    if seed_freq and in_dict_words and max_freq_seed > 0:
        vocab = habits.vocabulary()
        target_file = Path(habits_file) if habits_file is not None else habits.FILE
        src_file = target_file if target_file.exists() else (
            habits.active_file() if habits_file is None else None
        )
        if src_file is not None and src_file.exists():
            raw = private_store.read(src_file)
            data = json.loads(raw) if raw.strip() else {}
            if not isinstance(data, dict):
                raise ValueError(f'Invalid JSON object in {src_file.name}')
        else:
            data = {}
        eligible_keys = []
        seen_keys = set()
        for w in in_dict_words:
            if not (2 <= len(w) <= 4):
                continue
            k = vocab.get(w)
            if k is not None and k not in seen_keys:
                seen_keys.add(k)
                eligible_keys.append(k)
        for k in eligible_keys[:max_freq_seed]:
            if data.get(k, 0) < 2:
                data[k] = 2
                freq_seeded += 1
        if freq_seeded > 0:
            habits_payload = json.dumps(data, sort_keys=True, separators=(',', ':'))

    if not dry_run:
        wrote_imp = False
        if oov_added > 0:
            _write_phrases_atomic(imp_file, existing)
            wrote_imp = True
        if habits_payload is not None:
            try:
                private_store.write(target_file, habits_payload)
            except OSError as exc:
                if wrote_imp:
                    raise OSError(f'Wrote {imp_file.name}, but failed writing {target_file.name}: {exc}') from exc
                raise

    return {
        'source_ih': str(src_ih) if src_ih else None,
        'extracted_total': len(word_pairs),
        'in_dict_total': len(in_dict_words),
        'oov_added': oov_added,
        'oov_total': len(existing),
        'freq_seeded': freq_seeded,
        'import_phrase_path': str(imp_file),
        'custom_phrase_path': str(imp_file),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Import Microsoft Pinyin personal words into Suixie IME.')
    ap.add_argument('--ih', help='Path to ChsPinyinIH.dat (auto-detected if omitted)')
    ap.add_argument('--txt', action='append', default=[], help='Additional UTF-8 word list .txt')
    ap.add_argument('--seed-freq', action='store_true', help='Also seed in-dict word counts to 2 (off by default)')
    ap.add_argument('--dry-run', action='store_true', help='Preview counts without writing files')
    args = ap.parse_args()
    res = import_ms_pinyin(ih_path=args.ih, text_paths=args.txt, seed_freq=args.seed_freq, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
