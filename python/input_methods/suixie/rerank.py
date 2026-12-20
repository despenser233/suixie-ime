"""Fast P0 candidate reranking, intent weighting, and bounded real-time personal memory."""
from collections import OrderedDict
from functools import lru_cache
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from . import en_dict

ENABLED = True
DYNAMIC_ENABLED = True
TWO_STAGE_ENABLED = False
LOW_CONFIDENCE_THRESHOLD = 0.10

# Base P0-1 weights: AI 40%, Rime rank 20%, Pinyin match 20%, Personal 10%, Recency 5%, Length 5%.
BASE_WEIGHTS = (0.40, 0.20, 0.20, 0.10, 0.05, 0.05)

# High-frequency two-character fallbacks when Rime returns empty for a single consonant.
SINGLE_INITIAL_CHARS = {
    'b': ('不', '把'), 'c': ('才', '从'), 'd': ('的', '大'), 'f': ('发', '分'),
    'g': ('个', '给'), 'h': ('和', '好'), 'j': ('就', '经'), 'k': ('可', '看'),
    'l': ('了', '来'), 'm': ('没', '吗'), 'n': ('你', '那'), 'p': ('怕', '排'),
    'q': ('去', '请'), 'r': ('人', '如'), 's': ('是', '说'), 't': ('他', '太'),
    'w': ('我', '为'), 'x': ('想', '下'), 'y': ('一', '有'), 'z': ('在', '这'),
}
SINGLE_INITIAL_CHAR = {k: v[0] for k, v in SINGLE_INITIAL_CHARS.items()}


class PersonalMemory:
    """Bounded in-memory frequency + recency + short-context table. Zero disk I/O on key path."""

    def __init__(self, max_entries=2048, max_ctx=3072, tau=300.0):
        self.max_entries = max_entries
        self.max_ctx = max_ctx
        self.tau = tau
        self.entries = OrderedDict()   # (code, word) -> [hits, last_ts]
        self.ctx_entries = OrderedDict()  # (ctx_tail, code, word) -> [hits, last_ts]
        self.word_contexts = {}        # (code, word) -> {2-char tail or '': hits}
        self.by_code = {}              # code -> set(word)
        self.abbrev_words = {}         # 2-4 char pure-initial abbrev -> set(word)
        self.user_words_by_code = {}   # code (full/abbr) -> {word: hits}
        self.personal_by_initial = {}
        self.personal_english = {}
        self.staged_word = None

    def clear(self):
        self.entries.clear()
        self.ctx_entries.clear()
        self.word_contexts.clear()
        self.by_code.clear()
        self.abbrev_words.clear()
        self.clear_user_words()

    def clear_user_words(self):
        self.user_words_by_code.clear()
        self.personal_by_initial.clear()
        self.personal_english.clear()
        self.staged_word = None

    def index_personal_words(self, store):
        """Index active Chinese words by initial for full/abbreviated/mixed input."""
        from .personal_vocab import active_words
        self.personal_by_initial.clear()
        self.personal_english.clear()
        for entry, hits in active_words(store):
            word = entry['word']
            if word.isascii():
                self.personal_english[word.lower()] = hits
            elif 2 <= len(word) <= 12:
                for initial in {p[0] for p in _char_pinyins().get(word[0], ()) if p}:
                    self.personal_by_initial.setdefault(initial, {})[word] = max(2, hits)

    def _personal_hits(self, code, word):
        if word.isascii() and word.lower().startswith(code):
            return self.personal_english.get(word.lower(), 0)
        if self.staged_word and word == self.staged_word[0] and code in self.staged_word[1]:
            return max(2, self.user_words_by_code.get(code, {}).get(word, 0))
        hits = self.user_words_by_code.get(code, {}).get(word, 0)
        other = self.personal_by_initial.get(code[:1], {}).get(word, 0)
        if other > hits and len(code) >= len(word):
            from .user_words import _align_readings
            if _align_readings(word, code, _char_pinyins()):
                return other
        return hits

    def register_user_word(self, word, codes, hits=2):
        for c in (codes or ()):
            ck = (c or '').lower()
            if ck:
                self.user_words_by_code.setdefault(ck, {})[word] = max(2, int(hits))

    def _index_abbrevs(self, word):
        for ab in _word_abbrevs(word):
            self.abbrev_words.setdefault(ab, set()).add(word)

    def _drop_from_indexes(self, old_key):
        if old_key[0]:
            self.word_contexts.pop(old_key, None)
            bucket = self.by_code.get(old_key[0])
            if bucket is not None:
                bucket.discard(old_key[1])
                if not bucket:
                    del self.by_code[old_key[0]]
        else:
            for ab in _word_abbrevs(old_key[1]):
                bucket = self.abbrev_words.get(ab)
                if bucket is not None:
                    bucket.discard(old_key[1])
                    if not bucket:
                        del self.abbrev_words[ab]

    def _bump(self, table, key, limit, now, delta=1):
        delta = max(1, int(delta))
        rec = table.get(key)
        if rec is None:
            if len(table) >= limit:
                old_key, _ = table.popitem(last=False)
                if table is self.entries:
                    self._drop_from_indexes(old_key)
            table[key] = [min(1000, delta), now]
            if table is self.entries and key[0]:
                self.by_code.setdefault(key[0], set()).add(key[1])
        else:
            rec[0] = min(1000, rec[0] + delta)
            rec[1] = now
            table.move_to_end(key)

    def recall(self, code, min_hits=2, limit=3):
        """Return frequently selected words/chars for exact code or backfilled 2-4 char initials."""
        code = (code or '').lower()
        found = {}
        bucket = self.by_code.get(code)
        if bucket:
            for w in bucket:
                rec = self.entries.get((code, w))
                if rec is not None and rec[0] >= min_hits:
                    found[w] = (rec[0], rec[1] if rec[1] is not None else -1.0)
        if 2 <= len(code) <= 4:
            ab_bucket = self.abbrev_words.get(code)
            if ab_bucket:
                for w in ab_bucket:
                    grec = self.entries.get(('', w))
                    if grec is not None and grec[0] >= min_hits:
                        ts = grec[1] if grec[1] is not None else -1.0
                        prev = found.get(w)
                        if prev is None or (grec[0], ts) > prev:
                            found[w] = (grec[0], ts)
        personal = dict.fromkeys(self.user_words_by_code.get(code, ()))
        if len(code) >= 2:
            personal.update(dict.fromkeys(self.personal_by_initial.get(code[:1], ())))
        if self.staged_word and code in self.staged_word[1]:
            personal[self.staged_word[0]] = None
        for w in personal:
            uhits = self._personal_hits(code, w)
            if uhits and (uhits, 0.0) > found.get(w, (0, 0.0)):
                found[w] = (uhits, 0.0)
        if not found:
            return []
        ranked = sorted(found.items(), key=lambda x: (-x[1][0], -x[1][1]))
        return [w for w, _ in ranked[:limit]]

    def _evict_if_full(self):
        if len(self.entries) >= self.max_entries:
            old_key, _ = self.entries.popitem(last=False)
            self._drop_from_indexes(old_key)

    def restore_counts(self, pairs, now=None):
        """Restore public phrase counts (without context) under code='' without fabricating recent timestamps."""
        if not pairs:
            return
        # Keep highest-count entries; insert ascending so OrderedDict evicts lowest first.
        selected = sorted(
            ((w.lstrip(), min(1000, int(c))) for w, c in pairs if w and int(c) > 0),
            key=lambda x: -x[1],
        )[:self.max_entries]
        for word, hits in reversed(selected):
            key = ('', word)
            if key not in self.entries:
                self._evict_if_full()
            prev = self.entries.get(key)
            if prev is None or prev[0] < hits:
                self.entries[key] = [hits, prev[1] if (prev is not None and prev[1] is not None) else now]
            if hits >= 2:
                self._index_abbrevs(word)
            self.entries.move_to_end(key)

    def restore_code_counts(self, pairs):
        """Restore long-term (code, word) frequencies without fabricating recent timestamps."""
        if not pairs:
            return
        selected = sorted(
            (
                (str(code).lower(), w.lstrip(), min(1000, int(c)))
                for code, w, c in pairs
                if code and w and w.lstrip() and int(c) >= 2
            ),
            key=lambda x: -x[2],
        )[:self.max_entries]
        for code, word, hits in reversed(selected):
            key = (code, word)
            if key not in self.entries:
                self._evict_if_full()
            prev = self.entries.get(key)
            if prev is None or prev[0] < hits:
                self.entries[key] = [hits, prev[1] if prev is not None else None]
            self.by_code.setdefault(code, set()).add(word)
            self.entries.move_to_end(key)

    def _unbump(self, table, key, delta=1):
        delta = max(1, int(delta))
        rec = table.get(key)
        if rec is None:
            return
        if rec[0] <= delta:
            del table[key]
            if table is self.entries:
                self._drop_from_indexes(key)
        else:
            rec[0] -= delta
            rec[1] = None

    def record(self, code, word, context='', now=None, delta=1):
        if not word:
            return
        now = time.monotonic() if now is None else now
        code = (code or '').lower()
        key_word = word.lstrip()
        if code:
            self._bump(self.entries, (code, key_word), self.max_entries, now, delta=delta)
            tail_key = context[-2:] if (context and len(context) >= 2) else ''
            ctxs = self.word_contexts.setdefault((code, key_word), {})
            if tail_key in ctxs or len(ctxs) < 4:
                ctxs[tail_key] = ctxs.get(tail_key, 0) + 1
        if 2 <= len(key_word) <= 4 and all('\u4e00' <= c <= '\u9fff' for c in key_word):
            self._bump(self.entries, ('', key_word), self.max_entries, now)
            self._index_abbrevs(key_word)
        if context and len(context) >= 2:
            for n in (2, 4, 6):
                if len(context) >= n:
                    self._bump(self.ctx_entries, (context[-n:], code, key_word), self.max_ctx, now)

    def unrecord(self, code, word, context='', delta=1):
        """Undo one accidental selection's personal boosts without applying global negative penalty."""
        if not word:
            return
        code = (code or '').lower()
        key_word = word.lstrip()
        if code:
            self._unbump(self.entries, (code, key_word), delta=delta)
            ctxs = self.word_contexts.get((code, key_word))
            if ctxs is not None:
                tail_key = context[-2:] if (context and len(context) >= 2) else ''
                if tail_key in ctxs:
                    if ctxs[tail_key] <= 1:
                        del ctxs[tail_key]
                    else:
                        ctxs[tail_key] -= 1
                if not ctxs:
                    self.word_contexts.pop((code, key_word), None)
        if 2 <= len(key_word) <= 4 and all('\u4e00' <= c <= '\u9fff' for c in key_word):
            self._unbump(self.entries, ('', key_word))
        if context and len(context) >= 2:
            for n in (2, 4, 6):
                if len(context) >= n:
                    self._unbump(self.ctx_entries, (context[-n:], code, key_word))

    def context_match(self, code, word, context=''):
        """Return longest-suffix context match strength in [0.0, 1.0], or 0.0 if unmatched."""
        if not context or len(context) < 2 or not word:
            return 0.0
        key_word = word.lstrip()
        code = (code or '').lower()
        for n in (6, 4, 2):
            if len(context) >= n:
                crec = self.ctx_entries.get((context[-n:], code, key_word))
                if crec is not None:
                    ctx_scale = 1.0 if n >= 4 else 0.85
                    return min(1.0, (math.log1p(float(crec[0])) / math.log1p(3.0)) * ctx_scale)
        return 0.0

    def score(self, code, word, context='', now=None, use_ctx=True):
        """Return (personal_freq_score, recency_score) both in [0.0, 1.0]."""
        key_word = word.lstrip()
        code = (code or '').lower()
        now = time.monotonic() if now is None else now
        hits = 0.0
        ctx_hits = 0.0
        ctx_len = 0
        best_recency = 0.0
        rec = self.entries.get((code, key_word)) if code else None
        code_hits = float(rec[0]) if rec is not None else 0.0
        if rec is not None and rec[1] is not None:
            best_recency = math.exp(-max(0.0, now - rec[1]) / self.tau)
        grec = self.entries.get(('', key_word))
        global_hits = float(grec[0]) if grec is not None else 0.0
        if grec is not None and grec[1] is not None:
            best_recency = max(best_recency, 0.5 * math.exp(-max(0.0, now - grec[1]) / self.tau))
        uw_hits = float(self._personal_hits(code, key_word)) if code else 0.0
        hits = max(code_hits, global_hits, uw_hits)
        if use_ctx and context and len(context) >= 2:
            # Longest-match-only backoff (6 -> 4 -> 2) so one selection never scores three times.
            for n in (6, 4, 2):
                if len(context) >= n:
                    crec = self.ctx_entries.get((context[-n:], code, key_word))
                    if crec is not None:
                        ctx_hits = float(crec[0])
                        ctx_len = n
                        if crec[1] is not None:
                            best_recency = max(best_recency, math.exp(-max(0.0, now - crec[1]) / self.tau))
                        break
        if hits <= 0.0 and ctx_hits <= 0.0:
            return 0.0, 0.0
        base_freq = min(1.0, math.log1p(hits) / math.log1p(12.0))
        ctx_scale = 1.0 if ctx_len >= 4 else 0.80
        ctx_freq = min(1.0, (math.log1p(ctx_hits) / math.log1p(3.0)) * ctx_scale)
        # Prevent single-context corrections from spilling over into unseen different contexts.
        if context and len(context) >= 2 and ctx_hits <= 0.0 and code:
            ctxs = self.word_contexts.get((code, key_word))
            if ctxs and len(ctxs) == 1 and '' not in ctxs:
                base_freq *= 0.30
                best_recency *= 0.15
        # Context-matched selection dominates global frequency; fallback cleanly to code/global freq.
        freq_score = min(1.0, max(0.70 * base_freq, 0.35 * base_freq + 0.85 * ctx_freq))
        return freq_score, best_recency


_CHAR_PINYIN_CACHE_VERSION = 1
_CHAR_PINYIN_CACHE_MAX_BYTES = 2 * 1024 * 1024


def _char_pinyin_cache_path():
    env_dir = os.environ.get('SUIXIE_CACHE_DIR')
    if env_dir:
        base = Path(env_dir)
    else:
        local_app = os.environ.get('LOCALAPPDATA')
        base = (Path(local_app) if local_app else Path(tempfile.gettempdir())) / 'SuixieIME' / 'cache'
    return base / f'char_pinyins_v{_CHAR_PINYIN_CACHE_VERSION}.json'


def _load_char_pinyins_cache(dict_path, st):
    cache_path = _char_pinyin_cache_path()
    try:
        cst = cache_path.stat()
        if cst.st_size <= 0 or cst.st_size > _CHAR_PINYIN_CACHE_MAX_BYTES:
            return None
        data = json.loads(cache_path.read_text(encoding='utf8'))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if (data.get('v') != _CHAR_PINYIN_CACHE_VERSION
            or data.get('dict_path') != str(dict_path)
            or data.get('dict_size') != st.st_size
            or data.get('dict_mtime_ns') != st.st_mtime_ns):
        return None
    entries = data.get('entries')
    if not isinstance(entries, dict) or not entries:
        return None
    out = {}
    for k, v in entries.items():
        if not (isinstance(k, str) and len(k) == 1 and '\u4e00' <= k <= '\u9fff'):
            return None
        if not isinstance(v, list) or not v:
            return None
        if not all(isinstance(s, str) and s and 'a' <= s[0] <= 'z' for s in v):
            return None
        out[k] = tuple(v)
    return out


def _save_char_pinyins_cache(dict_path, st, table):
    cache_path = _char_pinyin_cache_path()
    tmp_path = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'v': _CHAR_PINYIN_CACHE_VERSION,
            'dict_path': str(dict_path),
            'dict_size': st.st_size,
            'dict_mtime_ns': st.st_mtime_ns,
            'entries': {k: list(v) for k, v in table.items()},
        }
        tmp_path = cache_path.parent / f'.{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp'
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
        os.replace(tmp_path, cache_path)
        tmp_path = None
    except OSError:
        pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


@lru_cache(maxsize=1)
def _char_pinyins():
    """Load single-character pinyin readings from the bundled Rime dictionary (with validated cache)."""
    dict_path = Path(__file__).resolve().parent / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml'
    st = None
    if dict_path.exists():
        try:
            st = dict_path.stat()
            cached = _load_char_pinyins_cache(dict_path, st)
            if cached is not None:
                return cached
        except OSError:
            st = None
    table = {}
    if dict_path.exists():
        with dict_path.open(encoding='utf8') as f:
            for line in f:
                if len(line) < 3 or line[1] != '\t':
                    continue
                key = line[0]
                if not ('\u4e00' <= key <= '\u9fff'):
                    continue
                syl = line[2:].split('\t', 1)[0].strip().lower().replace('ve', 'ue')
                if syl and 'a' <= syl[0] <= 'z':
                    entries = table.setdefault(key, [])
                    if syl not in entries:
                        entries.append(syl)
    result = {k: tuple(v) for k, v in table.items()}
    if st is not None and result:
        _save_char_pinyins_cache(dict_path, st, result)
    return result


@lru_cache(maxsize=4096)
def _word_abbrevs(word):
    """Return up to 4 initial-letter abbreviation codes (len 2-4) for a Chinese word."""
    if not word or not (2 <= len(word) <= 4) or not all('\u4e00' <= c <= '\u9fff' for c in word):
        return ()
    table = _char_pinyins()
    initials = []
    for ch in word:
        pys = table.get(ch)
        if not pys:
            return ()
        firsts = tuple(dict.fromkeys(p[0] for p in pys if p and 'a' <= p[0] <= 'z'))
        if not firsts:
            return ()
        initials.append(firsts)
    out = []
    for comb in product(*initials):
        out.append(''.join(comb))
        if len(out) >= 4:
            break
    return tuple(out)


@lru_cache(maxsize=4096)
def _chinese_pinyin_score(key, code):
    """Compute real pinyin coverage score in [0.0, 1.0] for full, abbreviated, or mixed input."""
    table = _char_pinyins()
    pinyins = [table.get(ch) for ch in key]
    if any(p is None for p in pinyins):
        return None
    k = len(key)
    L = len(code)
    memo = {}

    def search(i, pos):
        if i == k or pos == L:
            return pos, i, 0.0
        state = (i, pos)
        cached = memo.get(state)
        if cached is not None:
            return cached
        best = (pos, i, 0.0)
        ch_code = code[pos]
        for syl in pinyins[i]:
            if syl[0] != ch_code:
                continue
            slen = len(syl)
            candidates = []
            if code.startswith(syl, pos):
                candidates.append((pos + slen, 1.0))
            if slen > 2 and syl[:2] in ('zh', 'ch', 'sh') and code.startswith(syl[:2], pos):
                candidates.append((pos + 2, 0.80))
            if slen > 1:
                candidates.append((pos + 1, 0.72))
            rem = L - pos
            if 1 < rem < slen and syl.startswith(code[pos:]):
                candidates.append((L, 0.72 + 0.25 * (rem / slen)))
            for npos, q in candidates:
                epos, echars, equal = search(i + 1, npos)
                cand = (epos, echars, equal + q)
                if cand[0] > best[0] or (cand[0] == best[0] and cand[2] > best[2]):
                    best = cand
        memo[state] = best
        return best

    best_pos, matched_chars, sum_qual = search(0, 0)
    if best_pos == 0 or matched_chars == 0:
        return 0.0
    code_cov = best_pos / L
    word_cov = matched_chars / k
    qual = sum_qual / matched_chars
    exact = 1.0 if (best_pos == L and matched_chars == k) else 0.0
    return code_cov * (0.60 * qual + 0.25 * word_cov + 0.15 * exact)


def _intent_weights(code, syllable, rime_page, items):
    """P0-2: Dynamically adjust feature weights by input intent."""
    w_ai, w_rime, w_py, w_pers, w_rec, w_len = BASE_WEIGHTS
    has_ascii = any((it[0] if isinstance(it, list) else it).lstrip().isascii() for it in items)
    if len(code) == 1:
        # Single initial letter favors AI context.
        return (0.55, 0.15, 0.10, 0.10, 0.05, 0.05)
    if not rime_page and has_ascii:
        # Explicit English prefix favors AI/English match.
        return (0.50, 0.05, 0.25, 0.10, 0.05, 0.05)
    if syllable:
        # Complete single syllable: protect Rime rank while keeping longer AI phrases competitive.
        # The best native character is already pinned above the ranked pool.
        return (0.45, 0.20, 0.15, 0.10, 0.05, 0.05)
    if any(c in 'aeiouv' for c in code):
        # Full or mixed pinyin: emphasize pinyin coverage and Rime segmentation.
        return (0.35, 0.25, 0.22, 0.08, 0.05, 0.05)
    if 2 <= len(code) <= 4:
        # 2-4 letter pure-consonant abbreviated pinyin: keep AI 40% while raising personal frequency weight.
        return (0.40, 0.20, 0.15, 0.15, 0.06, 0.04)
    # Longer abbreviated pinyin: base weights.
    return (w_ai, w_rime, w_py, w_pers, w_rec, w_len)


def _pinyin_match(word, code, rime_rank, syllable, is_ai):
    key = word.lstrip()
    code = (code or '').lower().replace('ü', 'v').replace('ve', 'ue')
    if key.isascii():
        low = key.lower()
        if not code:
            return 0.5
        if low == code:
            return 1.0
        if low.startswith(code):
            return 0.55 + 0.35 * (len(code) / len(low))
        return 0.35
    if not code:
        return 0.75 if is_ai else 0.5
    if key and all('\u4e00' <= c <= '\u9fff' for c in key):
        cov = _chinese_pinyin_score(key, code)
        if cov is not None:
            return cov
    if rime_rank is not None:
        return 1.0 if rime_rank == 0 else 0.85
    if syllable and len(key) > 1:
        return 0.65
    return 0.75 if is_ai else 0.5


def _length_score(word, code, syllable):
    key = word.lstrip()
    n = len(key)
    if key.isascii():
        return 0.85 if n >= len(code) else 0.5
    if syllable:
        return 0.9 if n in (1, 2, 3) else 0.65
    if len(code) >= 2:
        return 1.0 if 2 <= n <= 4 else (0.75 if n <= 6 else 0.5)
    return 0.8 if 1 <= n <= 3 else 0.5


def _is_matched_ai(word, code, rime_set, is_syllable, has_rime):
    """Return True if an AI candidate genuinely matches the spelling code."""
    key = word.lstrip()
    if not key:
        return False
    if key.isascii():
        # Protect complete Chinese syllables (e.g. de, wo) from ASCII prefix noise inflating confidence.
        if is_syllable and has_rime:
            return False
        if not code:
            return True
        low = key.lower()
        return low == code or low.startswith(code)
    if not code:
        return True
    if all('\u4e00' <= c <= '\u9fff' for c in key):
        cov = _chinese_pinyin_score(key, code)
        if cov is not None:
            return cov > 0.0
    return key in rime_set


def _ai_confidence(matched_probs):
    """Compute AI confidence in [0.0, 1.0] from matched probability distribution, top-2 gap, and raw prob."""
    if not matched_probs:
        return 0.0
    probs = sorted((float(p) for p in matched_probs if p > 0.0), reverse=True)
    if not probs:
        return 0.0
    p1 = probs[0]
    total_p = sum(probs)
    raw_conf = max(0.0, min(1.0, (math.log10(max(1e-6, p1)) + 4.0) / 3.2))
    mass_conf = max(0.0, min(1.0, (math.log10(max(1e-6, total_p)) + 3.8) / 3.0))
    if len(probs) >= 2:
        p2 = probs[1]
        rel_gap = (p1 - p2) / max(p1, 1e-12)
        top1_share = p1 / max(total_p, 1e-12)
        q_list = [p / total_p for p in probs]
        entropy = -sum(q * math.log(q) for q in q_list)
        sharpness = 1.0 - min(1.0, entropy / math.log(len(q_list)))
        dist_conf = 0.50 * rel_gap + 0.30 * sharpness + 0.20 * top1_share
    else:
        dist_conf = 0.75
    conf = raw_conf * (0.55 + 0.45 * dist_conf) + 0.10 * mass_conf * (0.50 + 0.50 * dist_conf)
    return max(0.0, min(1.0, conf))


def _dynamic_weights(base_weights, ai_conf):
    """P1-1: Dynamically adjust AI weight by confidence while preserving total weight sum."""
    w_ai, w_rime, w_py, w_pers, w_rec, w_len = base_weights
    t = max(0.0, min(1.0, (ai_conf - LOW_CONFIDENCE_THRESHOLD) / (1.0 - LOW_CONFIDENCE_THRESHOLD)))
    scale = 0.55 + 0.80 * t
    new_ai = max(0.15, min(0.65, w_ai * scale))
    delta = new_ai - w_ai
    if delta < 0.0:
        w_rime += (-delta) * 0.70
        w_py += (-delta) * 0.30
        w_ai = new_ai
    elif delta > 0.0:
        take_rime = min(delta * 0.70, max(0.0, w_rime - 0.05))
        take_py = min(delta - take_rime, max(0.0, w_py - 0.08))
        w_rime -= take_rime
        w_py -= take_py
        w_ai += take_rime + take_py
    return (w_ai, w_rime, w_py, w_pers, w_rec, w_len)


@lru_cache(maxsize=1)
def _valid_syllables():
    syls = set()
    for rs in _char_pinyins().values():
        syls.update(rs)
    return syls


def is_rime_unsegmented(preedit):
    """Return True when Rime's preedit contains a 2+ letter chunk that is not a valid pinyin syllable."""
    if not preedit:
        return False
    syls = _valid_syllables()
    for seg in preedit.lower().replace("'", ' ').replace('ü', 'v').replace('ve', 'ue').split():
        if len(seg) >= 2 and seg.isascii() and seg.isalpha() and seg not in syls:
            return True
    return False


def _ai_confidence_simple(matched_probs):
    """Simplified 2-feature confidence (top1 prob + top1/top2 gap) for ablation comparison."""
    if not matched_probs:
        return 0.0
    probs = sorted((float(p) for p in matched_probs if p > 0.0), reverse=True)
    if not probs:
        return 0.0
    p1 = probs[0]
    raw_conf = max(0.0, min(1.0, (math.log10(max(1e-6, p1)) + 4.0) / 3.2))
    gap = (p1 - probs[1]) / max(p1, 1e-12) if len(probs) >= 2 else 0.75
    return max(0.0, min(1.0, raw_conf * (0.60 + 0.40 * gap)))


def rerank(items, rime_page, code='', syllable=False, count=5, context='',
           memory=None, learning_on=False, now=None, dynamic=None, preedit='',
           rules=None, stats=None):
    """Merge and rerank Rime page and AI cached items without dropping missing-prob Rime candidates."""
    if not items and not rime_page and len(code or '') < 2:
        return []
    r_cfg = rules or {}
    use_low_conf = r_cfg.get('low_conf_fallback', True)
    use_top5_guard = r_cfg.get('rime_top5_guard', True)
    use_proper = r_cfg.get('proper_insert', True)
    use_ctx_bonus = r_cfg.get('ctx_bonus', True)
    use_ctx_base = r_cfg.get('ctx_base', True)
    use_simple_conf = r_cfg.get('simple_conf', False)
    def _bump_stat(k):
        if stats is not None:
            stats[k] = stats.get(k, 0) + 1
    dynamic_on = DYNAMIC_ENABLED if dynamic is None else bool(dynamic)
    norm_code = (code or '').lower().replace('ü', 'v').replace('ve', 'ue')
    eng_ctx = en_dict.is_english_context(context)
    unsegmented = is_rime_unsegmented(preedit)
    is_syllable = bool(
        syllable or (rime_page and len(rime_page[0]) == 1 and norm_code in _char_pinyins().get(rime_page[0], ()))
    )
    dict_words = []
    proper_words = []
    use_user = bool(learning_on)
    if norm_code.isascii() and norm_code.isalpha() and len(norm_code) >= 2:
        if not rime_page or eng_ctx or unsegmented:
            dict_words = en_dict.lookup(norm_code, limit=count, match_case=False, use_user=use_user)
        if use_proper and len(norm_code) >= 3 and not is_syllable:
            proper_words = en_dict.lookup_proper(norm_code, limit=1, use_user=use_user)
            if proper_words:
                _bump_stat('proper_insert')
    eng_boost = eng_ctx or (unsegmented and bool(dict_words))
    recalled = memory.recall(code, min_hits=2, limit=3) if (learning_on and memory is not None and code) else []
    pinned = rime_page[:1] if (not eng_boost and is_syllable and rime_page and len(rime_page[0]) == 1) else []
    pinned_set = set(pinned)

    # Filter low-probability (<0.01%) suggestions when Rime already has Chinese candidates.
    filtered_ai = [
        it for it in (items or [])
        if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float))
        and it[0] not in pinned_set
        and (it[1] >= 0.0001 or ((not rime_page or eng_boost) and it[0].lstrip().isascii()))
    ]
    has_mem_hit = bool(
        recalled or (learning_on and memory is not None and any(memory.score(code, w, context, now)[0] > 0.0 for w in rime_page))
    )
    if not filtered_ai:
        if not has_mem_hit and not dict_words and not proper_words:
            return list(rime_page)[:count] if rime_page else []

    english = bool(filtered_ai) and all(it[0].lstrip().isascii() for it in filtered_ai)
    # Never drop a non-empty Chinese Rime page merely because AI returned ASCII-only
    # candidates; require empty Rime page, genuine English context, or unsegmented ASCII.
    english_only = (
        english and not is_syllable and norm_code not in ('de', 'wo')
        and (not rime_page or eng_ctx or (len(norm_code) >= 2 and unsegmented))
    )

    ai_conf = None
    if dynamic_on and filtered_ai and rime_page and not english_only:
        rime_set = {w.lstrip() for w in rime_page}
        matched_probs = [
            it[1] for it in filtered_ai
            if _is_matched_ai(it[0], norm_code, rime_set, is_syllable, bool(rime_page))
        ]
        ai_conf = _ai_confidence_simple(matched_probs) if use_simple_conf else _ai_confidence(matched_probs)
        if use_low_conf and ai_conf < LOW_CONFIDENCE_THRESHOLD:
            _bump_stat('low_conf_fallback')
            # Low-confidence AI falls back to Rime (still honoring personal memory, English context, or proper nouns).
            if not has_mem_hit and not (eng_boost and dict_words) and not proper_words:
                return list(rime_page)[:count]
            filtered_ai = []

    single_defaults = ()
    if len(norm_code) == 1 and not english_only:
        single_defaults = SINGLE_INITIAL_CHARS.get(norm_code, ())

    if not rime_page or english_only:
        # Pure AI/English candidates when Rime has no candidates.
        pool = []
        seen = set()
        seen_lower = set()
        for seq, it in enumerate(filtered_ai):
            k = it[0].lstrip()
            if k not in seen:
                seen.add(k)
                seen_lower.add(k.lower())
                pool.append((it[0], it[1], None, seq))
        for w in dict_words:
            if w.lower() not in seen_lower:
                seen.add(w)
                seen_lower.add(w.lower())
                pool.append((w, None, None, len(pool)))
        for ch in single_defaults:
            if ch not in seen:
                seen.add(ch)
                pool.append((ch, None, None, len(pool)))
        if learning_on and memory is not None:
            for w in recalled:
                k = w.lstrip()
                if k not in seen:
                    seen.add(k)
                    pool.append((w, None, None, len(pool)))
        if not single_defaults and (not learning_on or memory is None):
            return [[w, p] if p is not None else w for w, p, _, _ in pool[:count]]
    else:
        pool_map = {}
        order = []
        for rank, w in enumerate(rime_page):
            if w in pinned_set:
                continue
            k = w.lstrip()
            if k not in pool_map:
                pool_map[k] = [w, None, rank, len(order)]
                order.append(k)
        for it in filtered_ai:
            w, p = it[0], it[1]
            k = w.lstrip()
            existing = pool_map.get(k)
            if existing is not None:
                existing[0] = w
                existing[1] = p
            else:
                pool_map[k] = [w, p, None, len(order)]
                order.append(k)
        if dict_words:
            ascii_lower = {k.lower() for k in pool_map if k.isascii()}
            for w in dict_words:
                if w.lower() not in ascii_lower and w not in pool_map:
                    ascii_lower.add(w.lower())
                    pool_map[w] = [w, None, None, len(order)]
                    order.append(w)
        for w in recalled:
            if w in pinned_set:
                continue
            k = w.lstrip()
            if k not in pool_map:
                pool_map[k] = [w, None, None, len(order)]
                order.append(k)
        for ch in single_defaults:
            if ch not in pinned_set and ch not in pool_map:
                pool_map[ch] = [ch, None, None, len(order)]
                order.append(ch)
        pool = [pool_map[k] for k in order]

    weights = _intent_weights(code, is_syllable, rime_page, filtered_ai)
    if dynamic_on and ai_conf is not None and filtered_ai:
        weights = _dynamic_weights(weights, ai_conf)
    w_ai, w_rime, w_py, w_pers, w_rec, w_len = weights
    rime_n = max(1, len(rime_page))
    scored = []
    for w, ai_prob, rime_rank, seq in pool:
        score = (w_py * _pinyin_match(w, code, rime_rank, is_syllable, ai_prob is not None)
                 + w_len * _length_score(w, code, is_syllable))
        used_single_prior = False
        single_prior = 0.0
        if single_defaults and w.lstrip() in single_defaults:
            if rime_rank is not None:
                single_prior = (0.68 if w.lstrip() == '的' else 0.58) if w.lstrip() == single_defaults[0] else 0.54
            else:
                single_prior = (0.79 if w.lstrip() == '的' else 0.66) if w.lstrip() == single_defaults[0] else 0.62
        if ai_prob is not None:
            ai_norm = max(0.20, min(1.0, 1.0 + math.log10(max(1e-5, ai_prob)) / 5.0))
            if single_prior > ai_norm:
                ai_norm = single_prior
                used_single_prior = True
            ai_scale = 0.30 if ((is_syllable or len(norm_code) == 1) and rime_page and w.lstrip().isascii() and ai_prob < 0.20 and not eng_boost) else 1.0
            score += w_ai * ai_scale * ai_norm
        elif single_prior > 0.0:
            used_single_prior = True
            score += w_ai * single_prior
        if eng_boost and w.lstrip().isascii():
            wl = w.lstrip().lower()
            if wl == norm_code:
                score += 0.36
            elif wl.startswith(norm_code):
                score += 0.24
        if rime_rank is not None:
            rime_norm = (rime_n - rime_rank) / rime_n
            score += w_rime * rime_norm
        if learning_on and memory is not None:
            pers_s, rec_s = memory.score(code, w, context, now, use_ctx=use_ctx_base)
            if pers_s > 0.0:
                score += w_pers * pers_s + w_rec * rec_s
                if rime_rank is None and ai_prob is None:
                    # Recalled personal candidate (from page 2+): give moderate frequency boost so repeated hits surface on page 1.
                    score += 0.14 * pers_s
                if use_ctx_bonus and context and len(context) >= 2:
                    ctx_s = memory.context_match(code, w, context)
                    if ctx_s > 0.0:
                        _bump_stat('ctx_bonus')
                        score += 0.14 * ctx_s
        scored.append((-round(score, 9), seq, w, ai_prob))

    scored.sort(key=lambda x: (x[0], x[1]))
    out = list(pinned)
    for _, _, w, ai_prob in scored:
        out.append([w, ai_prob] if ai_prob is not None else w)
        if len(out) >= count:
            break
    if (use_top5_guard and 2 <= len(norm_code) <= 4 and not is_syllable and not any(c in 'aeiouv' for c in norm_code)
            and rime_page and not english_only and count >= 5 and ai_conf is not None and ai_conf < 0.35):
        r0 = rime_page[0].lstrip()
        top5_words = [x[0].lstrip() if isinstance(x, list) else x.lstrip() for x in out[:5]]
        if r0 not in top5_words:
            _bump_stat('rime_top5_guard')
            r0_entry = next(
                ([w, ai_prob] if ai_prob is not None else w for _, _, w, ai_prob in scored if w.lstrip() == r0),
                rime_page[0],
            )
            out = [x for x in out if (x[0].lstrip() if isinstance(x, list) else x.lstrip()) != r0]
            out.insert(min(4, len(out)), r0_entry)
            out = out[:count]
    if proper_words and count >= 2:
        existing_lower = {(x[0] if isinstance(x, list) else x).lstrip().lower() for x in out}
        insert_pos = 0 if (not rime_page or eng_boost) else 1
        for pw in proper_words:
            if pw.lower() not in existing_lower:
                existing_lower.add(pw.lower())
                out.insert(min(insert_pos, len(out)), pw)
                insert_pos += 1
        out = out[:count]
    return out
