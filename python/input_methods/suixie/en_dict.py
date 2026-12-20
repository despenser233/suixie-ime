# SPDX-License-Identifier: LGPL-2.1-or-later
"""Lightweight built-in English prefix dictionary and English-context detector."""
from bisect import bisect_left
from collections import Counter
from pathlib import Path
import re
from . import personal_vocab
from .paths import resolve_root

_DICT_FILE = Path(__file__).parent / 'en_words.txt'
USER_DICT_FILE = resolve_root() / 'user_en_words.txt'
_DEFAULT_USER_DICT_FILE = USER_DICT_FILE
_ENTRIES = None
_LOWER_KEYS = None
_STATIC_COMMON_LOWER = None
_STATIC_PROPER_MAP = None
_USER_STAMP = -1
_USER_ENTRIES = []
_USER_KEYS = []
_TRAILING_EN = re.compile(r'([A-Za-z]+)$')
_TERM_RE = re.compile(r'(?<![A-Za-z0-9_./:-])[A-Za-z][A-Za-z0-9._-]{2,23}(?![A-Za-z0-9_])')
_SENSITIVE_EN = re.compile(r'password|secret|token|apikey|api_key|passcode|cookie|bearer|private', re.I)


def _load():
    global _ENTRIES, _LOWER_KEYS, _STATIC_COMMON_LOWER, _STATIC_PROPER_MAP
    if _ENTRIES is not None:
        return _ENTRIES, _LOWER_KEYS
    entries = []
    common_lower = set()
    proper_map = {}
    if _DICT_FILE.exists():
        with _DICT_FILE.open(encoding='utf8') as f:
            for rank, line in enumerate(f):
                w = line.strip()
                if w:
                    low = w.lower()
                    entries.append((low, rank, w))
                    if any(c.isupper() for c in w):
                        proper_map.setdefault(low, w)
                    else:
                        common_lower.add(low)
    entries.sort(key=lambda x: (x[0], x[1]))
    _ENTRIES = entries
    _LOWER_KEYS = [e[0] for e in entries]
    _STATIC_COMMON_LOWER = common_lower
    _STATIC_PROPER_MAP = proper_map
    return _ENTRIES, _LOWER_KEYS


def _use_unified_en():
    return USER_DICT_FILE == _DEFAULT_USER_DICT_FILE


def _load_user():
    global _USER_STAMP, _USER_ENTRIES, _USER_KEYS
    if _use_unified_en():
        if not personal_vocab.FILE.exists() and USER_DICT_FILE.exists():
            personal_vocab.migrate_legacy()
        src = personal_vocab.FILE
    else:
        src = USER_DICT_FILE
    try:
        stamp = src.stat().st_mtime_ns
    except OSError:
        if _USER_STAMP != -1:
            _USER_STAMP = -1
            _USER_ENTRIES = []
            _USER_KEYS = []
        return _USER_ENTRIES, _USER_KEYS
    if stamp == _USER_STAMP:
        return _USER_ENTRIES, _USER_KEYS
    entries = []
    if _use_unified_en():
        for rank, w in enumerate(personal_vocab.english_terms(personal_vocab.load())):
            if w and w.isascii():
                entries.append((w.lower(), rank, w))
    else:
        try:
            with USER_DICT_FILE.open(encoding='utf-8-sig') as f:
                for rank, line in enumerate(f):
                    w = line.strip()
                    if w and w.isascii():
                        entries.append((w.lower(), rank, w))
        except OSError:
            return _USER_ENTRIES, _USER_KEYS
    entries.sort(key=lambda x: (x[0], x[1]))
    _USER_STAMP = stamp
    _USER_ENTRIES = entries
    _USER_KEYS = [e[0] for e in entries]
    return _USER_ENTRIES, _USER_KEYS


def promote_from_text(text, min_hits=2, max_words=2000):
    """Extract high-frequency new/proper English/model terms (>= min_hits) and persist them."""
    global _USER_STAMP, _USER_ENTRIES, _USER_KEYS
    if not text or not text.strip():
        try:
            if _use_unified_en():
                if personal_vocab.FILE.exists():
                    personal_vocab.set_section('en_words', [])
                USER_DICT_FILE.unlink(missing_ok=True)
            else:
                USER_DICT_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        _USER_STAMP = -1
        _USER_ENTRIES = []
        _USER_KEYS = []
        return []
    _load()
    total_counts = Counter()
    case_counts = {}
    for raw in _TERM_RE.findall(text):
        w = raw.strip('._-')
        if len(w) < 3 or len(w) > 24 or not w[0].isalpha():
            continue
        if _SENSITIVE_EN.search(w):
            continue
        alpha_n = sum(1 for c in w if c.isalpha())
        if alpha_n < 2:
            continue
        low = w.lower()
        # Do not promote ordinary lowercase English words already in the built-in dict (e.g. the, there),
        # so they never crowd out Chinese abbreviated pinyin in pure Chinese context.
        if low in _STATIC_COMMON_LOWER and low not in _STATIC_PROPER_MAP:
            continue
        total_counts[low] += 1
        cc = case_counts.setdefault(low, Counter())
        cc[w] += 1
    promoted = []
    for low, cnt in total_counts.most_common():
        if cnt < min_hits:
            break
        # Preserve canonical casing for built-in proper nouns (e.g. Qwen, LoRA, GPT)
        best = _STATIC_PROPER_MAP.get(low) or case_counts[low].most_common(1)[0][0]
        promoted.append(best)
        if len(promoted) >= max_words:
            break
    try:
        if _use_unified_en():
            if promoted or personal_vocab.FILE.exists():
                personal_vocab.set_section('en_words', promoted)
            USER_DICT_FILE.unlink(missing_ok=True)
            if not promoted:
                _USER_STAMP = -1
                _USER_ENTRIES = []
                _USER_KEYS = []
        elif promoted:
            tmp = USER_DICT_FILE.with_name(USER_DICT_FILE.name + '.tmp')
            tmp.write_text(''.join(w + '\n' for w in promoted), encoding='utf8')
            tmp.replace(USER_DICT_FILE)
        else:
            USER_DICT_FILE.unlink(missing_ok=True)
            _USER_STAMP = -1
            _USER_ENTRIES = []
            _USER_KEYS = []
    except (OSError, ValueError):
        pass
    return promoted


def adapt_case(word, prefix):
    """Adapt an English candidate's casing to match the user's typed prefix."""
    if not word or not prefix:
        return word
    lead = len(word) - len(word.lstrip())
    space = word[:lead]
    body = word[lead:]
    if not body or not body.isascii():
        return word
    if prefix.isupper() and len(prefix) >= 2:
        return space + body.upper()
    if prefix[0].isupper() and prefix[1:].islower():
        # Preserve canonical mixed-case proper nouns (e.g. GitHub, TypeScript, PyTorch)
        if any(c.isupper() for c in body[1:]):
            return space + body
        return space + body[0].upper() + body[1:]
    if any(c.isupper() for c in prefix):
        # Mixed-case prefix like iO -> iOS, gitH -> GitHub
        if body.lower().startswith(prefix.lower()):
            if any(c.isupper() for c in body):
                return space + body
            return space + prefix + body[len(prefix):]
    return word


def lookup(prefix, limit=8, match_case=True, use_user=True):
    """Return up to `limit` frequency-ranked English completions for `prefix` (user-promoted terms first)."""
    if not prefix or not prefix.isascii() or not prefix.isalpha():
        return []
    entries, keys = _load()
    u_entries, u_keys = _load_user() if use_user else ([], [])
    low = prefix.lower()
    has_upper = any(c.isupper() for c in prefix)
    merged = []
    if u_entries:
        ulo = bisect_left(u_keys, low)
        uhi = bisect_left(u_keys, low + '{')
        for e in u_entries[ulo:uhi]:
            merged.append((0, e[0], e[1], e[2]))
    lo = bisect_left(keys, low)
    hi = bisect_left(keys, low + '{')
    for e in entries[lo:hi]:
        merged.append((1, e[0], e[1], e[2]))
    if not merged:
        return []
    matches = sorted(
        merged,
        key=lambda x: (
            0 if (has_upper and x[3].startswith(prefix)) else 1,
            0 if x[1] == low else 1,
            x[0],
            x[2],
        ),
    )
    out = []
    seen = set()
    for _, _, _, display in matches:
        w = adapt_case(display, prefix) if match_case else display
        if w not in seen:
            seen.add(w)
            out.append(w)
            if len(out) >= limit:
                break
    return out


def lookup_proper(prefix, limit=1, use_user=True):
    """Return canonical proper nouns/acronyms or user-promoted non-common terms matching `prefix`."""
    if not prefix or len(prefix) < 3 or not prefix.isascii() or not prefix.isalpha():
        return []
    entries, keys = _load()
    u_entries, u_keys = _load_user() if use_user else ([], [])
    low = prefix.lower()
    matches = []
    if u_entries:
        ulo = bisect_left(u_keys, low)
        uhi = bisect_left(u_keys, low + '{')
        for e in u_entries[ulo:uhi]:
            # Defense-in-depth: skip ordinary lowercase words even if present in an older user_en_words.txt
            if e[0] in _STATIC_COMMON_LOWER and e[0] not in _STATIC_PROPER_MAP:
                continue
            matches.append((0, e[0], e[1], _STATIC_PROPER_MAP.get(e[0], e[2])))
    lo = bisect_left(keys, low)
    hi = bisect_left(keys, low + '{')
    for e in entries[lo:hi]:
        if any(c.isupper() for c in e[2]):
            matches.append((1, e[0], e[1], e[2]))
    if not matches:
        return []
    matches.sort(key=lambda x: (0 if x[1] == low else 1, x[0], x[2]))
    out = []
    seen = set()
    for _, _, _, display in matches:
        kl = display.lower()
        if kl not in seen:
            seen.add(kl)
            out.append(display)
            if len(out) >= limit:
                break
    return out


def is_english_context(context):
    """Return True when the trailing text before cursor is genuine English prose
    (not an isolated English technical term embedded in a Chinese sentence).
    """
    if not context:
        return False
    tail = context.rstrip(" \t\r\n,.!?;:([{'\"-")
    if not tail:
        return False
    m = _TRAILING_EN.search(tail)
    if not m:
        return False
    token = m.group(1)
    # Find the last CJK character in the recent context window.
    last_cjk = -1
    for i in range(len(tail) - 1, -1, -1):
        if '\u4e00' <= tail[i] <= '\u9fff':
            last_cjk = i
            break
    if last_cjk == -1:
        # Pure non-CJK context (e.g. "I want to ", "Hello, ", "I ")
        return len(token) >= 2 or token in ('I', 'a', 'A')
    # After CJK text: a single isolated term (e.g. "这个 API ", "用 Python ") stays Chinese-first;
    # 2+ consecutive English words (e.g. "用 GitHub Actions ", "写 Python code ") switch to English-first.
    after_cjk = tail[last_cjk + 1:]
    en_words = re.findall(r'[A-Za-z]+', after_cjk)
    return len(en_words) >= 2
