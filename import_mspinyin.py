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
        eligible_words = []
        seen_words = set()
        for w in in_dict_words:
            if not (2 <= len(w) <= 4):
                continue
            if w in vocab and w not in seen_words:
                seen_words.add(w)
                eligible_words.append(w)
        for w in eligible_words[:max_freq_seed]:
            hid = vocab[w]
            cur = max(data.get(w, 0), data.get(hid, 0))
            if hid in data:
                data[w] = max(cur, 2)
                del data[hid]
                if cur < 2:
                    freq_seeded += 1
            elif cur < 2:
                data[w] = 2
                freq_seeded += 1
        if freq_seeded > 0:
            habits_payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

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


def _read_json_counts(path):
    p = Path(path)
    if not p.exists():
        return {}
    raw = private_store.read(p)
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'{p.name} 格式不是 JSON 对象')
    out = {}
    for k, v in data.items():
        if isinstance(v, (int, float)):
            out[str(k)] = int(v)
    return out


def collect_vocab_sections(
    rime_user_dir=None,
    habits_file=None,
    code_prefs_file=None,
    my_phrases_file=None,
    candidates_file=None,
    en_user_file=None,
):
    """Collect read-only summaries and display lines for all personal vocabularies."""
    from input_methods.suixie import en_dict, personal_vocab

    imp_file = import_phrase_path(rime_user_dir)
    cust_file = custom_phrase_path(rime_user_dir)
    use_unified = (
        habits_file is None and code_prefs_file is None
        and my_phrases_file is None and candidates_file is None and en_user_file is None
    )
    if use_unified:
        pv_data = personal_vocab.load()
        pv_file = personal_vocab.FILE
    else:
        pv_data = None
        pv_file = None
    hab_file = Path(habits_file) if habits_file is not None else (pv_file or habits.active_file())
    cp_file = Path(code_prefs_file) if code_prefs_file is not None else (pv_file or habits.active_code_file())
    mp_file = Path(my_phrases_file) if my_phrases_file is not None else (pv_file or (ROOT / 'my_phrases.json'))
    cand_file = Path(candidates_file) if candidates_file is not None else (pv_file or (ROOT / 'phrase_candidates.json'))
    en_file = Path(en_user_file) if en_user_file is not None else (pv_file or en_dict.USER_DICT_FILE)

    sections = []

    def _load_rime_table(key, title, path, desc):
        lines = []
        err = None
        count = 0
        try:
            entries = _read_existing_phrases(path)
            count = len(entries)
            for (word, code), weight in entries.items():
                lines.append(f'{word}\t{code}' if weight == 1 else f'{word}\t{code}\t{weight}')
        except (OSError, ValueError) as exc:
            err = str(exc)
        sections.append({'key': key, 'title': title, 'path': path, 'description': desc, 'lines': lines, 'count': count, 'error': err})

    _load_rime_table('imported', '导入词库', imp_file, '由微软拼音或 TXT 导入的词库外新词（mspinyin_import.txt），不影响手工短语。')
    _load_rime_table('custom', '手工短语', cust_file, '手工维护的 Rime 固定短语（custom_phrase.txt），优先级高于普通词库。')

    hab_lines = []
    hab_err = None
    hab_count = 0
    try:
        pc = pv_data['counts'] if use_unified else _read_json_counts(hab_file)
        cp = pv_data['code_prefs'] if use_unified else _read_json_counts(cp_file)
        hab_count = len(pc) + len(cp)
        rev_vocab = {hid: word for word, hid in habits.vocabulary().items()}
        for key, cnt in sorted(pc.items(), key=lambda kv: (-kv[1], kv[0])):
            label = rev_vocab.get(key)
            if label is None and len(key) == 24 and all(c in '0123456789abcdef' for c in key):
                label = f'已归档词条 [{key[:8]}]'
            hab_lines.append(f'{label or key}\t({cnt} 次)')
        if cp:
            if hab_lines:
                hab_lines.append('')
            hab_lines.append(f'# 编码偏好（{len(cp)} 条）')
            for key, cnt in sorted(cp.items(), key=lambda kv: (-kv[1], kv[0])):
                if '\t' in key:
                    code, word = key.split('\t', 1)
                    hab_lines.append(f'{word} [{code}]\t({cnt} 次)')
                else:
                    hab_lines.append(f'{key}\t({cnt} 次)')
    except (OSError, ValueError) as exc:
        hab_err = str(exc)
    sections.append({
        'key': 'habits',
        'title': '个人词频与编码偏好',
        'path': hab_file,
        'description': '统一存于 personal_vocab.json 的个人词频与同码偏好。',
        'lines': hab_lines,
        'count': hab_count,
        'error': hab_err,
    })

    if use_unified:
        lines = []
        pending = []
        for entry, hits in sorted(personal_vocab.active_words(pv_data),
                                  key=lambda pair: (-pair[1], pair[0]['word'])):
            codes = ', '.join(entry['codes'])
            label = entry['word'] + (f' [{codes}]' if codes else '')
            detail = '手动' if entry.get('manual') else '已收录'
            if hits:
                detail += f' · {hits} 次'
            lines.append(f'{label}\t({detail})')
        for entry in pv_data['personal_words'].values():
            sources = entry['sources']
            if not entry.get('manual') and set(sources) == {'phrase_candidate'}:
                hits = sources['phrase_candidate']['hits']
                pending.append(f"{entry['word']}\t({hits} 次 · 待收录)")
        sections.append({
            'key': 'personal_words', 'title': '个人词条', 'path': pv_file,
            'description': f'中文新词、常用短语和英文词统一管理。已收录 {len(lines)} 条，待收录 {len(pending)} 条。',
            'lines': lines + pending, 'count': len(lines) + len(pending), 'error': None,
        })
        return sections

    auto_lines = []
    auto_err = None
    auto_count = 0
    try:
        mp = pv_data['phrases'] if use_unified else _read_json_counts(mp_file)
        cand = pv_data['phrase_candidates'] if use_unified else _read_json_counts(cand_file)
        auto_count = len(mp) + len(cand)
        for phrase, cnt in sorted(mp.items(), key=lambda kv: (-kv[1], kv[0])):
            auto_lines.append(f'{phrase}\t({cnt} 次 · 已生效)')
        if cand:
            if auto_lines:
                auto_lines.append('')
            auto_lines.append(f'# 候选短语（{len(cand)} 条）')
            for phrase, cnt in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0])):
                auto_lines.append(f'{phrase}\t({cnt} 次 · 候选)')
    except (OSError, ValueError) as exc:
        auto_err = str(exc)
    sections.append({
        'key': 'auto_phrases',
        'title': '自动短语',
        'path': mp_file,
        'description': '统一存于 personal_vocab.json 的高频自动短语与候选词。',
        'lines': auto_lines,
        'count': auto_count,
        'error': auto_err,
    })

    en_lines = []
    en_err = None
    en_count = 0
    try:
        if use_unified:
            en_lines = list(pv_data['en_words'])
            en_count = len(en_lines)
        elif en_file.exists():
            for line in en_file.read_text(encoding='utf-8-sig').splitlines():
                s = line.strip()
                if s and not s.startswith('#'):
                    en_lines.append(s)
            en_count = len(en_lines)
    except (OSError, ValueError) as exc:
        en_err = str(exc)
    sections.append({
        'key': 'en_user',
        'title': '英文词库',
        'path': en_file,
        'description': '统一存于 personal_vocab.json 的个人英文词汇与专有名词。',
        'lines': en_lines,
        'count': en_count,
        'error': en_err,
    })

    return sections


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
