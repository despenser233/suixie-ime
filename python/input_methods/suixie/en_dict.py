# SPDX-License-Identifier: LGPL-2.1-or-later
"""Lightweight built-in English prefix dictionary and English-context detector."""
from bisect import bisect_left
from pathlib import Path
import re

_DICT_FILE = Path(__file__).parent / 'en_words.txt'
_ENTRIES = None
_LOWER_KEYS = None
_TRAILING_EN = re.compile(r'([A-Za-z]+)$')


def _load():
    global _ENTRIES, _LOWER_KEYS
    if _ENTRIES is not None:
        return _ENTRIES, _LOWER_KEYS
    entries = []
    if _DICT_FILE.exists():
        with _DICT_FILE.open(encoding='utf8') as f:
            for rank, line in enumerate(f):
                w = line.strip()
                if w:
                    entries.append((w.lower(), rank, w))
    entries.sort(key=lambda x: (x[0], x[1]))
    _ENTRIES = entries
    _LOWER_KEYS = [e[0] for e in entries]
    return _ENTRIES, _LOWER_KEYS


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


def lookup(prefix, limit=8, match_case=True):
    """Return up to `limit` frequency-ranked English completions for `prefix`."""
    if not prefix or not prefix.isascii() or not prefix.isalpha():
        return []
    entries, keys = _load()
    low = prefix.lower()
    lo = bisect_left(keys, low)
    hi = bisect_left(keys, low + '{')
    if lo >= hi:
        return []
    has_upper = any(c.isupper() for c in prefix)
    matches = sorted(
        entries[lo:hi],
        key=lambda x: (
            0 if (has_upper and x[2].startswith(prefix)) else 1,
            0 if x[0] == low else 1,
            x[1],
        ),
    )
    out = []
    seen = set()
    for _, _, display in matches:
        w = adapt_case(display, prefix) if match_case else display
        if w not in seen:
            seen.add(w)
            out.append(w)
            if len(out) >= limit:
                break
    return out


def lookup_proper(prefix, limit=3):
    """Return canonical proper nouns/acronyms (entries containing uppercase letters) matching `prefix`."""
    if not prefix or len(prefix) < 3 or not prefix.isascii() or not prefix.isalpha():
        return []
    entries, keys = _load()
    low = prefix.lower()
    lo = bisect_left(keys, low)
    hi = bisect_left(keys, low + '{')
    if lo >= hi:
        return []
    matches = [e for e in entries[lo:hi] if any(c.isupper() for c in e[2])]
    if not matches:
        return []
    matches.sort(key=lambda x: (0 if x[0] == low else 1, x[1]))
    return [m[2] for m in matches[:limit]]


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
