"""Lightweight Suixie-owned dynamic new-word recall (replaces Rime userdb).

Design goals:
  - Rime userdb is disabled so Rime stays a pure static dictionary without corrupting
    existing word frequencies (e.g. 'd -> 打' overriding '的').
  - This module ONLY handles dynamic new-word creation & recall (names, slang, domain terms)
    for 2-6 char Chinese words via both full-pinyin and initial-abbrev codes.
  - Supports instant promotion for Rime partial-selection compositions (e.g. typing 'hajimi'
    and picking 哈+基+米 in one composition), and 2-hit promotion for consecutive short-gap
    segment inputs.
  - Dynamic codes are a view of the common personal vocabulary.
"""
import json
import os
import time
from pathlib import Path
from . import habits, personal_vocab, rerank

FILE = personal_vocab.FILE
MAX_WORDS = 1024
SEG_GAP_SEC = 4.0


def _is_zh_word(word, min_len=2, max_len=6):
    return isinstance(word, str) and min_len <= len(word) <= max_len and all('\u4e00' <= c <= '\u9fff' for c in word)


def _align_readings(word, raw_code, char_py):
    """Align raw_code against each char's valid pinyin readings (full syllable or initial) for polyphone disambiguation."""
    n = len(word)
    per_char = [char_py.get(ch, ()) for ch in word]
    if any(not rs for rs in per_char):
        return None
    memo = {}

    def dfs(i, pos):
        if i == n:
            return () if pos == len(raw_code) else None
        key = (i, pos)
        if key in memo:
            return memo[key]
        # Prefer full syllable match over 1-letter initial match
        for syl in per_char[i]:
            if raw_code.startswith(syl, pos):
                rest = dfs(i + 1, pos + len(syl))
                if rest is not None:
                    memo[key] = (syl,) + rest
                    return memo[key]
        for syl in per_char[i]:
            if pos < len(raw_code) and raw_code[pos] == syl[0]:
                rest = dfs(i + 1, pos + 1)
                if rest is not None:
                    memo[key] = (syl,) + rest
                    return memo[key]
        memo[key] = None
        return None

    return dfs(0, 0)


def derive_codes(word, raw_code=''):
    """Derive full-pinyin and pure-initial abbrev codes for a 2-6 char Chinese word."""
    codes = []
    norm_raw = (raw_code or '').lower().replace(' ', '').replace("'", '')
    if norm_raw and norm_raw.isascii() and norm_raw.isalpha() and 2 <= len(norm_raw) <= 24:
        codes.append(norm_raw)
    char_py = rerank._char_pinyins()
    aligned = _align_readings(word, norm_raw, char_py) if norm_raw else None
    if aligned is not None:
        fp = ''.join(aligned)
        ap = ''.join(s[0] for s in aligned)
        if fp not in codes:
            codes.append(fp)
        if ap not in codes:
            codes.append(ap)
        return codes
    if norm_raw:
        # Unable to disambiguate polyphones against raw_code; keep user's actual code without fabricating wrong readings.
        return codes
    full_parts = []
    abbr_parts = []
    for ch in word:
        syls = char_py.get(ch)
        if not syls:
            return codes
        py = syls[0]
        full_parts.append(py)
        abbr_parts.append(py[0])
    fp = ''.join(full_parts)
    ap = ''.join(abbr_parts)
    if fp not in codes:
        codes.append(fp)
    if ap not in codes:
        codes.append(ap)
    return codes


class UserWordStore:
    """In-memory + plaintext JSON store for user-coined Chinese words."""

    def __init__(self, path=None):
        self._unified = (path is None)
        self.path = personal_vocab.FILE if self._unified else Path(path)
        self.words = {}  # word -> {'codes': [...], 'hits': int}
        self._dirty_words = set()  # words added/updated locally since last save/clear
        self._seg_buf = []  # recent (word, raw_code, ts) for consecutive segment coining
        self._pending = {}  # candidate word -> hits before promotion
        self._loaded = False
        self._store = None

    def load(self):
        self._loaded = True
        self._store = None
        self.words = {}
        self._dirty_words.clear()
        try:
            if self._unified:
                self._store = personal_vocab.load()
                data = self._store['user_words']
            else:
                if not self.path.exists():
                    return
                data = json.loads(self.path.read_text(encoding='utf8'))
            if isinstance(data, dict):
                for w, info in data.items():
                    if not _is_zh_word(w) or not isinstance(info, dict):
                        continue
                    codes = [c for c in info.get('codes', ()) if isinstance(c, str) and c.isascii() and c.isalpha() and 2 <= len(c) <= 24]
                    hits = int(info.get('hits', 2)) if isinstance(info.get('hits', 2), int) else 2
                    if codes and hits >= 1:
                        self.words[w] = {'codes': codes[:6], 'hits': min(1000, hits)}
        except (OSError, ValueError):
            pass

    def save(self):
        try:
            if self._unified:
                dirty = set(self._dirty_words)
                if not dirty:
                    return
                snapshot = {
                    w: {'codes': list(self.words[w]['codes']), 'hits': int(self.words[w]['hits'])}
                    for w in dirty if w in self.words
                }
                def _merge(store):
                    uw = store.setdefault('user_words', {})
                    changed = False
                    for w, info in snapshot.items():
                        if not _is_zh_word(w) or not isinstance(info, dict):
                            continue
                        codes = [c for c in info.get('codes', ()) if isinstance(c, str) and c.isascii() and c.isalpha() and 2 <= len(c) <= 24]
                        hits = int(info.get('hits', 2)) if isinstance(info.get('hits', 2), int) else 2
                        if not codes or hits < 1:
                            continue
                        prev = uw.get(w)
                        if prev is None:
                            uw[w] = {'codes': codes[:6], 'hits': min(1000, hits)}
                            changed = True
                        else:
                            prev_codes = [c for c in prev.get('codes', ()) if isinstance(c, str) and c]
                            merged_codes = list(dict.fromkeys(prev_codes + codes))[:6]
                            prev_hits = int(prev.get('hits', 1)) if isinstance(prev.get('hits', 1), int) else 1
                            merged_hits = min(1000, max(prev_hits, hits))
                            if merged_codes != prev_codes or merged_hits != prev_hits:
                                uw[w] = {'codes': merged_codes, 'hits': merged_hits}
                                changed = True
                    while len(uw) > MAX_WORDS:
                        victim = min(uw.items(), key=lambda kv: kv[1].get('hits', 0))[0]
                        del uw[victim]
                        changed = True
                    return changed
                res = personal_vocab.update(_merge)
                self._store = res
                self._dirty_words.difference_update(dirty)
                # Refresh local cache from merged disk state without resurrecting cleared words.
                if isinstance(res.get('user_words'), dict):
                    self.words = {
                        w: {'codes': list(info['codes']), 'hits': int(info['hits'])}
                        for w, info in res['user_words'].items()
                        if _is_zh_word(w) and isinstance(info, dict) and info.get('codes')
                    }
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.words, ensure_ascii=False, sort_keys=True, separators=(',', ':')), encoding='utf8')
            os.replace(tmp, self.path)
        except (OSError, ValueError):
            pass

    def clear(self):
        self._store = None
        self.words.clear()
        self._dirty_words.clear()
        self._seg_buf.clear()
        self._pending.clear()
        self._loaded = False
        try:
            if self._unified:
                if personal_vocab.FILE.exists():
                    personal_vocab.set_section('user_words', {})
            else:
                self.path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def reset_buffer(self):
        self._seg_buf.clear()

    def sync_to_memory(self, memory):
        if not self._loaded:
            self.load()
        if memory is None:
            return
        memory.clear_user_words()
        if self._unified and self._store is not None:
            memory.index_personal_words(self._store)
        for w, info in self.words.items():
            memory.register_user_word(w, info['codes'], hits=info['hits'])

    def _promote(self, word, raw_code, memory=None, min_hits=2):
        codes = derive_codes(word, raw_code=raw_code)
        if not codes:
            return False
        rec = self.words.get(word)
        if rec is None:
            if len(self.words) >= MAX_WORDS:
                # Drop lowest-hit oldest entry
                victim = min(self.words.items(), key=lambda kv: kv[1]['hits'])[0]
                del self.words[victim]
            self.words[word] = {'codes': codes[:6], 'hits': max(min_hits, 2)}
        else:
            for c in codes:
                if c not in rec['codes'] and len(rec['codes']) < 6:
                    rec['codes'].append(c)
            rec['hits'] = min(1000, rec['hits'] + 1)
        if memory is not None:
            memory.register_user_word(word, self.words[word]['codes'], hits=self.words[word]['hits'])
        self._dirty_words.add(word)
        self.save()
        return True

    def record_partial_commit(self, word, raw_code='', memory=None):
        """Immediately learn a 2-6 char Chinese word coined via Rime partial selection."""
        if not _is_zh_word(word):
            self.reset_buffer()
            return False
        if not self._loaded:
            self.load()
        self.reset_buffer()
        return self._promote(word, raw_code=raw_code, memory=memory, min_hits=2)

    def record_segment(self, word, raw_code='', now=None, memory=None, known_vocab=None):
        """Observe a committed Chinese segment; promote 2-6 char OOV compounds after 2 confirmations."""
        if not word or not all('\u4e00' <= c <= '\u9fff' for c in word):
            self.reset_buffer()
            return None
        if not self._loaded:
            self.load()
        now = time.monotonic() if now is None else now
        if self._seg_buf and (now - self._seg_buf[-1][2]) > SEG_GAP_SEC:
            self._seg_buf.clear()
        norm_raw = (raw_code or '').lower().replace(' ', '').replace("'", '')
        self._seg_buf.append((word, norm_raw, now))
        if len(self._seg_buf) > 4:
            self._seg_buf.pop(0)

        promoted = None
        n = len(self._seg_buf)
        for start in range(max(0, n - 4), n - 1):
            cand = ''.join(seg[0] for seg in self._seg_buf[start:n])
            if not _is_zh_word(cand):
                continue
            if known_vocab is not None and cand in known_vocab:
                continue
            joined_code = ''.join(seg[1] for seg in self._seg_buf[start:n])
            if cand in self.words:
                self._promote(cand, joined_code, memory=memory)
                promoted = cand
                break
            cnt = self._pending.get(cand, 0) + 1
            if len(self._pending) >= 512 and cand not in self._pending:
                self._pending.pop(next(iter(self._pending)))
            self._pending[cand] = cnt
            if cnt >= 2:
                self._pending.pop(cand, None)
                self._promote(cand, joined_code, memory=memory)
                promoted = cand
                break
        return promoted
