"""In-memory shadow evaluator (v3) — strictly read-only on live IME ranking.

Parallel shadow comparison on live typing (ZERO mutation to displayed candidates):
  - Orig        : current production rerank.py order
  - M2          : online Linear-Delta (20d, has_mem disabled)
  - Linear(24d) : offline-trained 24-dim Raw Union linear ranker (loaded from ranker_weights.json)
  - MLP(24->H->1): offline-trained 24-dim Raw Union tiny MLP (loaded from ranker_weights.json)

Performance design:
  - Builds Raw Union once and extracts candidate signals/memory scores once per page,
    sharing them across M2, Linear(24d), and MLP(24->H->1).
  - Uses FP32 batched scoring and reuses identical live and shadow pages.
  - Gracefully degrades to Orig + M2 only when ranker_weights.json is absent.
  - Persists aggregate stats to shadow_stats.json and plaintext commit events to shadow_events.jsonl
    (per user preference), synced with the learning toggle and clear-learning-data action.
"""
import json
import math
from operator import mul
import os
import time
import uuid
from pathlib import Path
from . import en_dict, habits, rerank, idle_ranker
from .idle_ranker import IdleTrainer

STATS_FILE = habits.FILE.parent / 'shadow_stats.json'
EVENTS_FILE = habits.FILE.parent / 'shadow_events.jsonl'
WEIGHTS_FILE = habits.FILE.parent / 'ranker_weights.json'
FEAT_CACHE_FILE = habits.FILE.parent / 'ranker_feat_cache.npz'
SCHEMA_VERSION = 6
FEAT_DIM = 20
RAW_FEAT_DIM = 25
FEATURE_SCHEMA = 'raw25_v6_exact_match'

BASE_GAP = 0.12
DELTA_CLAMP = 0.35
MAX_STEP_DIFF = 0.15
POS_WEIGHT = 0.25
UNDO_WEIGHT = 1.5
LR = 0.12
L2 = 0.02
SCALE_T = 4.0
FLUSH_EVERY = 20


def _empty_scenario():
    return {
        'n': 0, 'orig': 0,
        'm2': 0, 'rescue': 0, 'hurt': 0,
        'lin_n': 0, 'lin': 0, 'lin_rescue': 0, 'lin_hurt': 0,
        'mlp_n': 0, 'mlp': 0, 'mlp_rescue': 0, 'mlp_hurt': 0,
    }


def _empty_counters():
    return {
        'total_commits': 0,
        'default_accept': 0,
        'active_pick_2_5': 0,
        'undo_reselect': 0,
        'unknown': 0,
        'live_top1': 0,
        'orig_top1': 0,
        'm2_top1': 0,
        'm2_rescue': 0,
        'm2_hurt': 0,
        'union_recall': 0,
        'lin_loaded_commits': 0,
        'lin_top1': 0,
        'lin_top5': 0,
        'lin_rescue': 0,
        'lin_hurt': 0,
        'mlp_loaded_commits': 0,
        'mlp_top1': 0,
        'mlp_top5': 0,
        'mlp_rescue': 0,
        'mlp_hurt': 0,
        'in_page_non_top1': 0,
        'absent_earlier_pages': 0,
        'same_code_paging_absent': 0,
        'same_code_refresh_absent': 0,
        'retyped_after_absent': 0,
        'paging_commits': 0,
        'extra_keys_sum': 0,
        'by_scenario': {
            'single_init': _empty_scenario(),
            'abbrev': _empty_scenario(),
            'mixed_py': _empty_scenario(),
            'full_zh': _empty_scenario(),
            'eng': _empty_scenario(),
            'unknown_sc': _empty_scenario(),
        },
    }


def _classify_scenario(raw_code, norm_code, syllable, eng_mode, eng_ctx):
    if eng_mode or eng_ctx:
        return 'eng'
    if not norm_code:
        return 'unknown_sc'
    if len(norm_code) == 1:
        return 'single_init'
    parts = [p for p in (raw_code or '').lower().replace("'", ' ').split() if p.isalpha()]
    if len(parts) >= 2:
        lens = [len(p) for p in parts]
        if all(L == 1 for L in lens):
            return 'abbrev'
        if any(L == 1 for L in lens) and any(L >= 2 for L in lens):
            return 'mixed_py'
        return 'full_zh'
    if syllable:
        return 'full_zh'
    if 2 <= len(norm_code) <= 6 and norm_code.isalpha():
        return 'abbrev'
    return 'unknown_sc'


def _is_extended_full_abbrev(page, target, last_code, last_parts):
    """Return True only when an earlier page was a verified full-initial abbrev for target
    (segment count == char count, every segment is a 1-letter valid initial of that char)
    and last_code is an extension of that abbrev.
    """
    if len(target) < 2 or not all('\u4e00' <= ch <= '\u9fff' for ch in target):
        return False
    parts = page.get('parts') or []
    if len(parts) != len(target) or not all(len(p) == 1 for p in parts):
        return False
    pcode = page.get('code') or ''
    if len(last_code) <= len(pcode):
        return False
    if len(last_parts) == len(target):
        if not all(lp.startswith(pp) for lp, pp in zip(last_parts, parts)):
            return False
    elif not last_code.startswith(pcode):
        return False
    char_py = rerank._char_pinyins()
    for ch, seg in zip(target, parts):
        syls = char_py.get(ch)
        if not syls or not any(s[0] == seg for s in syls):
            return False
    return True


def aggregate_single_initial_ai(ai_items, norm_code):
    """For single-initial input (len==1), aggregate shared first-char AI probability mass
    for any single Chinese char missing from ai_items (e.g. '了一点'+'了吧' -> '了')."""
    if len(norm_code or '') != 1 or not ai_items:
        return ai_items
    present = set()
    mass = {}
    for it in ai_items:
        if not (isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float))):
            continue
        w = (it[0] or '').lstrip()
        p = float(it[1])
        if not w or p <= 0.0:
            continue
        present.add(w)
        ch = w[0]
        if '\u4e00' <= ch <= '\u9fff':
            mass[ch] = mass.get(ch, 0.0) + p
    added = [[ch, mp] for ch, mp in mass.items() if ch not in present and mp >= 0.0001]
    if not added:
        return ai_items
    out = list(ai_items) + added
    out.sort(key=lambda x: -float(x[1]) if (isinstance(x, (list, tuple)) and len(x) >= 2 and isinstance(x[1], (int, float))) else 0.0)
    return out


def build_raw_union(ai_items, rime_page, code, syllable, context, memory, learning_on, preedit, count=5):
    """Build the pre-scoring raw candidate union matching rerank.py source eligibility."""
    norm_code = (code or '').lower().replace('ü', 'v').replace('ve', 'ue')
    ai_items = aggregate_single_initial_ai(ai_items, norm_code)
    eng_ctx = en_dict.is_english_context(context)
    unsegmented = rerank.is_rime_unsegmented(preedit or code)
    is_syllable = bool(
        syllable or (rime_page and len(rime_page[0]) == 1 and norm_code in rerank._char_pinyins().get(rime_page[0], ()))
    )
    dict_words = []
    proper_words = []
    use_user = bool(learning_on)
    if norm_code.isascii() and norm_code.isalpha() and len(norm_code) >= 2:
        if not rime_page or eng_ctx or unsegmented:
            dict_words = en_dict.lookup(norm_code, limit=count, match_case=False, use_user=use_user)
        if len(norm_code) >= 3 and not is_syllable:
            proper_words = en_dict.lookup_proper(norm_code, limit=1, use_user=use_user)
    eng_boost = eng_ctx or (unsegmented and bool(dict_words))
    recalled = memory.recall(code, min_hits=2, limit=3) if (learning_on and memory is not None and code) else []

    filtered_ai = [
        it for it in (ai_items or [])
        if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float))
        and (it[1] >= 0.0001 or ((not rime_page or eng_boost) and it[0].lstrip().isascii()))
    ]
    single_defaults = rerank.SINGLE_INITIAL_CHARS.get(norm_code, ()) if len(norm_code) == 1 else ()

    cands = []
    seen = set()
    seen_ascii_lower = set()

    def _add(w, dedup_ascii=False):
        k = (w or '').lstrip()
        if not k or k in seen:
            return
        if dedup_ascii and k.isascii() and k.lower() in seen_ascii_lower:
            return
        seen.add(k)
        if k.isascii():
            seen_ascii_lower.add(k.lower())
        cands.append(k)

    for w in (rime_page or ()):
        _add(w)
    for it in filtered_ai:
        _add(it[0])
    for w in dict_words:
        _add(w, dedup_ascii=True)
    for w in proper_words:
        _add(w, dedup_ascii=True)
    for w in recalled:
        _add(w)
    for ch in single_defaults:
        _add(ch)

    meta = {
        'norm_code': norm_code,
        'eng_ctx': eng_ctx,
        'unsegmented': unsegmented,
        'is_syllable': is_syllable,
        'dict_set': {w.lower() for w in dict_words},
        'proper_set': {w.lower() for w in proper_words},
    }
    return cands, meta


def candidate_match_features(word, raw_code, norm_code, char_pinyins=None):
    """Return `(exact_match, completion_ratio, extra_syllables)` for a candidate vs input code.

    Respects explicit apostrophe separators, full syllables, legal initials (incl. zh/ch/sh),
    polyphones, and v/ü->u normalization. Unmatchable candidates return `(0.0, -1.0, -1.0)`.
    """
    w = (word or '').lstrip()
    nc = (norm_code or '').lower().replace('ü', 'u').replace('v', 'u')
    if not w or not nc:
        return 0.0, -1.0, -1.0
    if w.isascii() and any(ch.isalpha() for ch in w):
        wl = w.lower()
        if wl == nc:
            return 1.0, 0.0, 0.0
        if wl.startswith(nc):
            return 0.0, (len(wl) - len(nc)) / float(len(wl)), 0.0
        return 0.0, -1.0, -1.0
    if not all('\u4e00' <= ch <= '\u9fff' for ch in w):
        return 0.0, -1.0, -1.0
    table = char_pinyins if char_pinyins is not None else rerank._char_pinyins()
    char_pys = []
    for ch in w:
        pys = table.get(ch)
        if not pys:
            return 0.0, -1.0, -1.0
        norm_pys = tuple(dict.fromkeys(p.lower().replace('ü', 'u').replace('v', 'u') for p in pys if p))
        if not norm_pys:
            return 0.0, -1.0, -1.0
        char_pys.append(norm_pys)
    raw = (raw_code or '').lower().replace('ü', 'u').replace('v', 'u')
    # Only explicit apostrophes impose hard segment boundaries; Rime spaces are advisory.
    groups = [g for g in raw.replace(' ', '').split("'") if g]
    if not groups:
        groups = [nc]
    typed_len = sum(len(g) for g in groups)
    if typed_len <= 0:
        return 0.0, -1.0, -1.0
    n_chars = len(char_pys)
    # Precompute minimum syllable length for remaining-letter estimates.
    min_py_len = [min(len(p) for p in pys) for pys in char_pys]
    suf_min = [0] * (n_chars + 1)
    for i in range(n_chars - 1, -1, -1):
        suf_min[i] = suf_min[i + 1] + min_py_len[i]

    best = None  # tuple (is_not_exact, missing_letters, extra_syllables)

    def _dfs(gi, pos, ci):
        nonlocal best
        if best == (0, 0, 0):
            return
        if gi == len(groups):
            extra = n_chars - ci
            miss = suf_min[ci]
            cand = (0 if extra == 0 else 1, miss, extra)
            if best is None or cand < best:
                best = cand
            return
        if ci >= n_chars:
            return
        g = groups[gi]
        is_last_group = (gi == len(groups) - 1)
        pys = char_pys[ci]
        # Legal complete-match tokens for char ci: full syllable, 1st letter, or zh/ch/sh.
        seen_tok = set()
        for py in pys:
            for tok in (py, py[0], py[:2] if py.startswith(('zh', 'ch', 'sh')) else ''):
                if not tok or tok in seen_tok:
                    continue
                seen_tok.add(tok)
                if g.startswith(tok, pos):
                    npos = pos + len(tok)
                    if npos == len(g):
                        _dfs(gi + 1, 0, ci + 1)
                    else:
                        _dfs(gi, npos, ci + 1)
        # Allow incomplete syllable prefix only at the very end of the last group.
        if is_last_group:
            rem = g[pos:]
            if rem:
                best_miss = None
                for py in pys:
                    if py.startswith(rem) and len(rem) < len(py):
                        m = len(py) - len(rem)
                        if best_miss is None or m < best_miss:
                            best_miss = m
                if best_miss is not None:
                    extra = n_chars - (ci + 1)
                    miss = best_miss + suf_min[ci + 1]
                    cand = (1, miss, extra)
                    if best is None or cand < best:
                        best = cand

    _dfs(0, 0, 0)
    if best is None:
        return 0.0, -1.0, -1.0
    is_not_exact, miss, extra = best
    if is_not_exact == 0:
        return 1.0, 0.0, 0.0
    comp = miss / float(typed_len + miss) if (typed_len + miss) > 0 else 0.0
    return 0.0, comp, float(extra)


def extract_shared_features(displayed_words, union_cands, ai_items, rime_page, raw_code, norm_code,
                            syllable, context, memory, now, meta, learning_on=True):
    """Single-pass shared feature extraction for both M2 (20d on displayed) and Linear/MLP (25d on union)."""
    ai_items = aggregate_single_initial_ai(ai_items, norm_code)
    ai_map = {}
    ai_rank = {}
    for idx, it in enumerate(ai_items or ()):
        w = (it[0] if isinstance(it, (list, tuple)) else it).lstrip()
        p = float(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 and isinstance(it[1], (int, float)) else 0.0
        if w and w not in ai_map:
            ai_map[w] = p
            ai_rank[w] = idx
    rime_rank = {}
    for idx, w in enumerate(rime_page or ()):
        wl = w.lstrip()
        if wl and wl not in rime_rank:
            rime_rank[wl] = idx

    is_syl_b = meta['is_syllable']
    eng_ctx_b = meta['eng_ctx']
    unseg_b = meta['unsegmented']
    dict_set = meta['dict_set']
    proper_set = meta['proper_set']

    is_single = 1.0 if len(norm_code) == 1 else 0.0
    is_abbrev = 1.0 if (2 <= len(norm_code) <= 4 and not is_syl_b and norm_code.isalpha()) else 0.0
    eng_ctx = 1.0 if eng_ctx_b else 0.0
    unseg = 1.0 if unseg_b else 0.0
    top_ai_p = max(ai_map.values()) if ai_map else 0.0
    low_ai = 1.0 if (0.0 < top_ai_p < 0.15) else 0.0
    code_len_norm = min(len(norm_code), 10) / 10.0
    is_syl_f = 1.0 if is_syl_b else 0.0
    n_syl = len((raw_code or '').replace("'", ' ').split()) if raw_code else 1

    # Cache per-word signals once across displayed_words and union_cands
    sig_cache = {}

    def _get_sig(w):
        sig = sig_cache.get(w)
        if sig is not None:
            return sig
        has_ai = 1.0 if w in ai_map else 0.0
        ai_p = ai_map.get(w, 0.0)
        ai_log = (1.0 - math.log(max(ai_p, 1e-4)) / math.log(1e-4)) if has_ai else 0.0
        ai_rinv = (1.0 / (ai_rank[w] + 1.0)) if has_ai else 0.0
        has_rime = 1.0 if w in rime_rank else 0.0
        rr = rime_rank.get(w, -1)
        rime_rinv = (1.0 / (rr + 1.0)) if has_rime else 0.0
        rime_top1 = 1.0 if rr == 0 else 0.0
        is_ascii = 1.0 if (w.isascii() and any(ch.isalpha() for ch in w)) else 0.0
        if memory is not None and learning_on:
            pf, pr = memory.score(norm_code, w, context=context, now=now)
            cm = memory.context_match(norm_code, w, context=context)
        else:
            pf, pr, cm = 0.0, 0.0, 0.0
        wlen = min(len(w), 6) / 6.0
        sig = (has_ai, ai_log, ai_rinv, has_rime, rime_rinv, rime_top1, is_ascii, pf, pr, cm, wlen)
        sig_cache[w] = sig
        return sig

    # 1. 20-dim M2 features for displayed_words
    base_scores = []
    m2_feats = []
    for idx, w in enumerate(displayed_words):
        base_scores.append(1.0 - BASE_GAP * idx)
        has_ai, ai_log, ai_rinv, has_rime, rime_rinv, rime_top1, is_ascii, pf, pr, cm, wlen = _get_sig(w)
        m2_feats.append([
            has_ai, ai_log, ai_rinv,
            has_rime, rime_rinv, rime_top1,
            is_ascii, pf, pr, cm, wlen, 0.0,  # has_mem disabled
            is_single * ai_log,
            is_single * rime_top1,
            is_single * pf,
            eng_ctx * is_ascii,
            eng_ctx * ai_log,
            is_abbrev * pf,
            low_ai * rime_top1,
            low_ai * pf,
        ])

    # 2. 24-dim Raw Union features for Linear(24d) & MLP(24->H->1) (pruned redundant manual interactions)
    single_defs = rerank.SINGLE_INITIAL_CHARS.get(norm_code, ()) if len(norm_code) == 1 else ()
    u_feats = []
    for w in union_cands:
        has_ai, ai_log, ai_rinv, has_rime, rime_rinv, rime_top1, is_ascii, pf, pr, cm, wlen = _get_sig(w)
        zh_len = sum(1 for ch in w if '\u4e00' <= ch <= '\u9fff')
        full_match = 1.0 if (is_ascii > 0.5 or n_syl <= 1 or zh_len >= n_syl) else 0.0
        wl = w.lower()
        in_dict = 1.0 if (wl in dict_set or wl in proper_set) else 0.0
        is_prop = 1.0 if (wl in proper_set) else 0.0
        s_def = (1.0 if w == single_defs[0] else (0.5 if len(single_defs) > 1 and w == single_defs[1] else 0.0)) if single_defs else 0.0
        s_char = 1.0 if (len(w) == 1 and zh_len == 1) else 0.0
        u_feats.append([
            has_ai, ai_log, ai_rinv,
            has_rime, rime_rinv, rime_top1,
            is_ascii, pf, pr, cm, wlen, full_match,
            is_single, is_abbrev, eng_ctx, low_ai,
            is_syl_f, code_len_norm,
            in_dict, is_prop,
            unseg * is_ascii, unseg * in_dict,
            s_def, s_char,
            candidate_match_features(w, raw_code, norm_code)[0],
        ])

    return base_scores, m2_feats, u_feats


def extract_features(cands, ai_items, rime_page, code, syllable, context, memory, now, learning_on=True):
    """Backward-compatible 20-dim M2 feature extractor."""
    norm_code = (code or '').lower().replace(' ', '').replace("'", '')
    meta = {
        'norm_code': norm_code,
        'eng_ctx': en_dict.is_english_context(context),
        'unsegmented': False,
        'is_syllable': bool(syllable),
        'dict_set': set(),
        'proper_set': set(),
    }
    words = [w.lstrip() for w in cands]
    base_scores, m2_feats, _ = extract_shared_features(
        words, (), ai_items, rime_page, code, norm_code, syllable, context, memory, now, meta, learning_on=learning_on
    )
    return base_scores, m2_feats, meta['eng_ctx']


def rank_top_k(cands, scores, k=5):
    """Rank candidates by descending score with Orig-independent lexicographic tie-breaking."""
    if not cands:
        return []
    indexed = [(-round(float(sc), 9), w) for w, sc in zip(cands, scores)]
    indexed.sort()
    return [x[1] for x in indexed[:k]]


class OfflineRankerBundle:
    """FP32 rankers loaded from ranker_weights.json."""

    def __init__(self, weights_path=None):
        self.path = Path(weights_path) if weights_path is not None else WEIGHTS_FILE
        self.dim = RAW_FEAT_DIM
        self.clear_loaded()

    @property
    def loaded(self):
        if self._pending_load and idle_ranker.np is not None:
            self.maybe_reload()
        return self.linear_w is not None

    def maybe_reload(self):
        np = idle_ranker.np
        self._pending_load = np is None
        if self._pending_load:
            return False
        try:
            st = self.path.stat()
        except OSError:
            if self.loaded:
                self.clear_loaded()
            return False
        if st.st_mtime_ns == self.mtime_ns and self.loaded:
            return True
        try:
            data = json.loads(self.path.read_text(encoding='utf8'))
            if not isinstance(data, dict) or data.get('dim') != RAW_FEAT_DIM or data.get('feature_schema') != FEATURE_SCHEMA:
                self.clear_loaded()
                return False
            lw = data.get('linear_w')
            W1 = data.get('mlp_W1')
            b1 = data.get('mlp_b1')
            w2 = data.get('mlp_w2')
            b2 = data.get('mlp_b2', 0.0)
            if not (isinstance(lw, list) and len(lw) == RAW_FEAT_DIM):
                self.clear_loaded()
                return False
            if not (isinstance(W1, list) and len(W1) == RAW_FEAT_DIM and isinstance(b1, list) and isinstance(w2, list)):
                self.clear_loaded()
                return False
            h_dim = len(b1)
            if h_dim <= 0 or len(w2) != h_dim or any(len(r) != h_dim for r in W1):
                self.clear_loaded()
                return False
            arrays = [np.asarray(value, dtype=np.float32) for value in (lw, W1, b1, w2, b2)]
            shapes = [(self.dim,), (self.dim, h_dim), (h_dim,), (h_dim,), ()]
            if any(a.shape != shape or not np.isfinite(a).all() for a, shape in zip(arrays, shapes)):
                self.clear_loaded()
                return False
            self.linear_w, self.mlp_W1, self.mlp_b1, self.mlp_w2, self.mlp_b2 = arrays
            self._page = None
            self.mtime_ns = st.st_mtime_ns
            return True
        except (OSError, ValueError, TypeError, OverflowError):
            self.clear_loaded()
            return False

    def clear_loaded(self):
        self._pending_load = False
        self._page = None
        self.mtime_ns = 0
        self.linear_w = self.mlp_W1 = self.mlp_b1 = self.mlp_w2 = self.mlp_b2 = None

    def score_linear(self, rows):
        if not self.loaded:
            return None
        np = idle_ranker.np
        x = np.asarray(rows, dtype=np.float32)
        return (x @ self.linear_w).tolist() if len(x) else []

    def score_mlp(self, rows):
        if not self.loaded:
            return None
        # A whole page is cheaper to batch than to score individual cache misses.
        key = tuple(map(tuple, rows))
        if not key:
            return []
        if self._page is not None and key == self._page[0]:
            return self._page[1].copy()
        np = idle_ranker.np
        x = np.asarray(key, dtype=np.float32)
        hidden = np.tanh(x @ self.mlp_W1 + self.mlp_b1)
        scores = (hidden @ self.mlp_w2 + self.mlp_b2).tolist()
        self._page = (key, scores)
        return scores.copy()


class ShadowM2:
    """Online Linear-Delta with total-margin logistic update + per-step pairwise diff clamp."""

    def __init__(self, weights=None):
        if isinstance(weights, list) and len(weights) == FEAT_DIM:
            self.w = [float(x) for x in weights]
        else:
            self.w = [0.0] * FEAT_DIM

    def delta(self, phi):
        s = sum(map(mul, self.w, phi))
        if s > DELTA_CLAMP:
            return DELTA_CLAMP
        if s < -DELTA_CLAMP:
            return -DELTA_CLAMP
        return s

    def best_index(self, base_scores, feats):
        if not base_scores:
            return -1
        best_i = 0
        best_s = base_scores[0] + self.delta(feats[0])
        for i in range(1, len(base_scores)):
            s = base_scores[i] + self.delta(feats[i])
            if s > best_s:
                best_s = s
                best_i = i
        return best_i

    def update(self, phi_pos, phi_neg, weight, base_pos, base_neg):
        diff = [p - n for p, n in zip(phi_pos, phi_neg)]
        margin = (base_pos + self.delta(phi_pos)) - (base_neg + self.delta(phi_neg))
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin * SCALE_T))))
        step = LR * weight * sig
        grads = []
        for i in range(FEAT_DIM):
            g = step * diff[i] - LR * L2 * self.w[i]
            if g > 0.08:
                g = 0.08
            elif g < -0.08:
                g = -0.08
            grads.append(g)
        induced = sum(g * d for g, d in zip(grads, diff))
        if induced > MAX_STEP_DIFF and induced > 1e-9:
            ratio = MAX_STEP_DIFF / induced
            grads = [g * ratio for g in grads]
        for i in range(FEAT_DIM):
            self.w[i] += grads[i]


ONLINE = IdleTrainer(WEIGHTS_FILE, FEATURE_SCHEMA, settings=WEIGHTS_FILE.parent / 'settings.json',
                     factory=OfflineRankerBundle)


class ShadowEvaluator:
    """In-memory shadow evaluator attached to SuixieTextService."""

    def __init__(self, stats_path=None, events_path=None, weights_path=None, eval_benchmarks=False):
        base = habits.FILE.parent
        self.eval_benchmarks = bool(eval_benchmarks)
        self.stats_path = Path(stats_path) if stats_path is not None else (
            STATS_FILE if base == STATS_FILE.parent else base / 'shadow_stats.json'
        )
        self.events_path = Path(events_path) if events_path is not None else (
            self.stats_path.with_name('shadow_events.jsonl') if stats_path is not None else (
                EVENTS_FILE if base == EVENTS_FILE.parent else base / 'shadow_events.jsonl'
            )
        )
        self.weights_path = Path(weights_path) if weights_path is not None else (
            self.stats_path.with_name('ranker_weights.json') if stats_path is not None else (
                WEIGHTS_FILE if base == WEIGHTS_FILE.parent else base / 'ranker_weights.json'
            )
        )
        self.feat_cache_path = (
            self.stats_path.with_name('ranker_feat_cache.npz') if stats_path is not None else (
                FEAT_CACHE_FILE if base == FEAT_CACHE_FILE.parent else base / 'ranker_feat_cache.npz'
            )
        )
        self.online = ONLINE if (stats_path is None and weights_path is None and self.weights_path == WEIGHTS_FILE) else None
        self.online_revision = 0
        self.enabled = False
        self.model = ShadowM2()
        self.offline = OfflineRankerBundle(weights_path=self.weights_path)
        self.stats = _empty_counters()
        self._ver = 0
        self._comp_pages = []
        self._last_commit = None
        self._pending_events = []
        self._dirty_commits = 0
        self._loaded = False

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        if not enabled:
            if self.online and self.enabled:
                self.online.cancel()
            self.enabled = False
            self.abort_composition()
            self._last_commit = None
            return
        self.enabled = True
        if not self._loaded:
            self._load()
        self.offline.maybe_reload()

    def _load(self):
        self._loaded = True
        try:
            if not self.stats_path.exists():
                return
            data = json.loads(self.stats_path.read_text(encoding='utf8'))
            if isinstance(data, dict) and data.get('version') == SCHEMA_VERSION:
                w = data.get('m2_weights')
                if isinstance(w, list) and len(w) == FEAT_DIM:
                    self.model = ShadowM2(w)
                st = data.get('stats')
                if isinstance(st, dict):
                    merged = _empty_counters()
                    for k in merged:
                        if k == 'by_scenario' and isinstance(st.get(k), dict):
                            for sc in merged[k]:
                                if isinstance(st[k].get(sc), dict):
                                    for sk in merged[k][sc]:
                                        v = st[k][sc].get(sk)
                                        if isinstance(v, int):
                                            merged[k][sc][sk] = v
                        elif isinstance(st.get(k), int):
                            merged[k] = st[k]
                    self.stats = merged
        except (OSError, ValueError):
            pass

    def flush(self):
        if not self.enabled:
            return
        if self._pending_events:
            try:
                self.events_path.parent.mkdir(parents=True, exist_ok=True)
                with self.events_path.open('a', encoding='utf8') as f:
                    for ev in self._pending_events:
                        f.write(json.dumps(ev, ensure_ascii=False, separators=(',', ':')) + '\n')
                self._pending_events.clear()
            except OSError:
                pass
        if self._dirty_commits <= 0:
            return
        payload = {
            'version': SCHEMA_VERSION,
            'offline_loaded': bool(self.offline.loaded),
            'stats': self.stats,
            'm2_weights': [round(x, 6) for x in self.model.w],
        }
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
            os.replace(tmp, self.stats_path)
            self._dirty_commits = 0
        except OSError:
            pass

    def clear_all(self):
        if self.online:
            self.online.cancel()
        self.abort_composition()
        self._last_commit = None
        self._pending_events.clear()
        self.model = ShadowM2()
        self.offline.clear_loaded()
        self.stats = _empty_counters()
        self._dirty_commits = 0
        self._loaded = False
        for p in (self.stats_path, self.events_path, self.weights_path, self.feat_cache_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def abort_composition(self):
        self._comp_pages.clear()

    def drop_undo_window(self):
        self._last_commit = None

    def record_page(self, code, displayed_words, ai_items, rime_page, syllable,
                    context, memory, now, eng_mode=False, is_paging=False, precomputed=None):
        """Freeze visible page state and shared 25d Raw Union features.

        In production (`eval_benchmarks=False`), skips M2, Linear, and redundant
        rerank.rerank() baseline calls, and reuses `precomputed` MLP results
        from `ime.py` whenever the code matches.
        """
        if not self.enabled or not code or not displayed_words:
            return
        norm_code = code.lower().replace(' ', '').replace("'", '')
        if not norm_code:
            return
        words = [w.lstrip() for w in displayed_words if w]
        if not words:
            return

        has_off = self.offline.loaded
        reused = False
        u_cands = []
        u_feats = ()
        mlp_scores = None
        meta = None
        if (
            precomputed is not None
            and not eng_mode
            and not is_paging
            and precomputed.get('raw_code') == code
            and precomputed.get('norm_code') == norm_code
            and precomputed.get('u_cands')
            and precomputed.get('u_feats')
        ):
            u_cands = precomputed['u_cands']
            u_feats = precomputed['u_feats']
            mlp_scores = precomputed.get('mlp_scores')
            meta = precomputed.get('meta')
            reused = True
            has_off = True
        elif has_off and not eng_mode:
            u_cands, meta = build_raw_union(
                ai_items, rime_page, norm_code, syllable, context, memory, True, code, count=len(words)
            )
        if meta is None:
            meta = {
                'norm_code': norm_code,
                'eng_ctx': en_dict.is_english_context(context),
                'unsegmented': False,
                'is_syllable': bool(syllable),
                'dict_set': set(),
                'proper_set': set(),
            }

        if self.eval_benchmarks:
            if not reused and has_off and u_cands:
                base_scores, m2_feats, u_feats = extract_shared_features(
                    words, u_cands, ai_items, rime_page, code, norm_code, syllable, context, memory, now, meta, learning_on=True
                )
            else:
                base_scores, m2_feats, _ = extract_shared_features(
                    words, (), ai_items, rime_page, code, norm_code, syllable, context, memory, now, meta, learning_on=True
                )
            m2_idx = self.model.best_index(base_scores, m2_feats)
        else:
            base_scores = ()
            m2_feats = ()
            m2_idx = -1
            if not reused and has_off and u_cands:
                _, _, u_feats = extract_shared_features(
                    (), u_cands, ai_items, rime_page, code, norm_code, syllable, context, memory, now, meta, learning_on=True
                )

        lin_top5 = []
        mlp_top5 = []
        if has_off and u_cands:
            if self.eval_benchmarks:
                lin_scores = self.offline.score_linear(u_feats)
                if lin_scores is not None:
                    lin_top5 = rank_top_k(u_cands, lin_scores, k=5)
            if mlp_scores is None:
                mlp_scores = self.offline.score_mlp(u_feats)
            if mlp_scores is not None:
                mlp_top5 = rank_top_k(u_cands, mlp_scores, k=5)

        # Only re-run legacy rerank.py as an independent baseline when eval_benchmarks=True.
        rule_top1 = None
        if self.eval_benchmarks:
            rule_top1 = words[0] if words else ''
            if not eng_mode and not is_paging and (rime_page or ai_items):
                try:
                    rule_out = rerank.rerank(
                        ai_items, rime_page, code=norm_code, syllable=syllable, count=len(words),
                        context=context, memory=memory, learning_on=True, now=now, dynamic=True, preedit=code,
                    )
                    if rule_out:
                        first_r = rule_out[0]
                        rule_top1 = (first_r[0] if isinstance(first_r, list) else first_r).lstrip()
                except Exception:
                    pass

        self._ver += 1
        parts = [p for p in (code or '').lower().replace("'", ' ').split() if p.isalpha()]
        snap = {
            'ver': self._ver,
            'raw_code': code,
            'code': norm_code,
            'parts': parts,
            'ctx_tail': (context or '')[-16:],
            'scenario': _classify_scenario(code, norm_code, syllable, eng_mode, meta['eng_ctx']),
            'is_paging': bool(is_paging),
            'ai_arrived': bool(ai_items),
            'is_syllable': bool(meta['is_syllable']),
            'unsegmented': bool(meta['unsegmented']),
            'eng_ctx': bool(meta['eng_ctx']),
            'base_scores': base_scores,
            'feats': m2_feats,
            'online_rows': u_feats if not eng_mode else (),
            'm2_top1_idx': m2_idx,
            'offline_active': bool(has_off and u_cands),
            'bench_active': bool(self.eval_benchmarks),
            'u_cands': u_cands,
            'rule_top1': rule_top1,
            'lin_top5': lin_top5,
            'mlp_top5': mlp_top5,
            '_words': words,
        }
        if len(self._comp_pages) >= 32:
            self._comp_pages.pop(0)
        self._comp_pages.append(snap)

    def _rollback_last_commit(self):
        prev = self._last_commit
        if prev is None:
            return
        self.model.w = list(prev['prev_w'])
        for k, delta in prev['stat_deltas'].items():
            self.stats[k] = max(0, self.stats[k] - delta)
        sc = prev['scenario']
        for k, delta in prev['sc_deltas'].items():
            self.stats['by_scenario'][sc][k] = max(0, self.stats['by_scenario'][sc][k] - delta)

    def record_commit(self, committed_word, chosen_idx, commit_code, is_default_accept, is_undo=False, pick_tier=None):
        """Evaluate all 4 shadow rankers on commit, update M2, and record plaintext event."""
        pages = self._comp_pages
        self._comp_pages = []
        if not self.enabled or not committed_word or not pages:
            self._last_commit = None
            return

        target = committed_word.lstrip()
        norm_code = (commit_code or '').lower().replace(' ', '').replace("'", '')
        last_page = pages[-1]
        words = last_page['_words']

        if not (0 <= chosen_idx < len(words) and words[chosen_idx] == target):
            if target in words:
                chosen_idx = words.index(target)
            else:
                self.stats['unknown'] += 1
                self._dirty_commits += 1
                self._last_commit = None
                if self._dirty_commits >= FLUSH_EVERY:
                    self.flush()
                return

        paging_steps = sum(1 for p in pages if p['is_paging'])
        last_code = last_page['code']
        last_parts = last_page.get('parts') or []
        same_code_paging_absent = False
        same_code_refresh_absent = False
        for i, p in enumerate(pages[:-1]):
            if p['code'] == last_code and target not in p['_words']:
                if any(q['code'] == last_code and q['is_paging'] for q in pages[i + 1:]):
                    same_code_paging_absent = True
                else:
                    same_code_refresh_absent = True
        retyped_after_absent = any(
            target not in p['_words'] and _is_extended_full_abbrev(p, target, last_code, last_parts)
            for p in pages[:-1]
        )
        absent_earlier = same_code_paging_absent or retyped_after_absent
        extra_keys = paging_steps + (1 if chosen_idx > 0 else 0)

        rolled_back_wrong_idx = None
        replaces_event_id = None
        if is_undo and self._last_commit is not None and self._last_commit['code'] == norm_code:
            wrong_word = self._last_commit.get('_word')
            replaces_event_id = self._last_commit.get('event_id')
            self._rollback_last_commit()
            if wrong_word and wrong_word in words and wrong_word != target:
                rolled_back_wrong_idx = words.index(wrong_word)

        is_en_target = target.isascii() and any(ch.isalpha() for ch in target)

        def _match(w):
            return w.lower() == target.lower() if is_en_target else w == target

        bench_active = bool(last_page.get('bench_active'))
        live_hit = (chosen_idx == 0)
        rule_top1 = last_page.get('rule_top1')
        orig_hit = _match(rule_top1) if (bench_active and rule_top1) else False
        m2_hit = (last_page['m2_top1_idx'] == chosen_idx) if bench_active else False
        m2_rescue = bench_active and (not orig_hit) and m2_hit
        m2_hurt = bench_active and orig_hit and (not m2_hit)
        sc = last_page['scenario']

        off_active = bool(last_page.get('offline_active'))
        u_cands = last_page.get('u_cands') or []
        lin_top5 = last_page.get('lin_top5') or []
        mlp_top5 = last_page.get('mlp_top5') or []

        in_union = any(_match(w) for w in u_cands) if off_active else False
        lin_active = off_active and bench_active
        lin_t1 = bool(lin_top5 and _match(lin_top5[0])) if lin_active else False
        lin_t5 = any(_match(w) for w in lin_top5) if lin_active else False
        lin_rescue = lin_active and (not orig_hit) and lin_t1
        lin_hurt = lin_active and orig_hit and (not lin_t1)

        mlp_t1 = bool(mlp_top5 and _match(mlp_top5[0])) if off_active else False
        mlp_t5 = any(_match(w) for w in mlp_top5) if off_active else False
        mlp_rescue = (off_active and bench_active and (not orig_hit) and mlp_t1)
        mlp_hurt = (off_active and bench_active and orig_hit and (not mlp_t1))

        stat_deltas = {
            'total_commits': 1,
            'live_top1': int(live_hit),
            'orig_top1': int(orig_hit),
            'm2_top1': int(m2_hit),
            'm2_rescue': int(m2_rescue),
            'm2_hurt': int(m2_hurt),
            'union_recall': int(in_union),
            'lin_loaded_commits': int(lin_active),
            'lin_top1': int(lin_t1),
            'lin_top5': int(lin_t5),
            'lin_rescue': int(lin_rescue),
            'lin_hurt': int(lin_hurt),
            'mlp_loaded_commits': int(off_active),
            'mlp_top1': int(mlp_t1),
            'mlp_top5': int(mlp_t5),
            'mlp_rescue': int(mlp_rescue),
            'mlp_hurt': int(mlp_hurt),
            'in_page_non_top1': int(chosen_idx > 0),
            'absent_earlier_pages': int(absent_earlier),
            'same_code_paging_absent': int(same_code_paging_absent),
            'same_code_refresh_absent': int(same_code_refresh_absent),
            'retyped_after_absent': int(retyped_after_absent),
            'paging_commits': int(paging_steps > 0),
            'extra_keys_sum': extra_keys,
        }
        if pick_tier in ('top1', 'home_other', 'paged'):
            tier = pick_tier
        else:
            tier = 'top1' if is_default_accept else 'home_other'
        legacy_default_accept = bool(is_default_accept)
        if is_undo:
            stat_deltas['undo_reselect'] = 1
        elif tier == 'top1':
            stat_deltas['default_accept'] = 1
        else:
            stat_deltas['active_pick_2_5'] = 1

        sc_deltas = {
            'n': 1,
            'orig': int(orig_hit),
            'm2': int(m2_hit),
            'rescue': int(m2_rescue),
            'hurt': int(m2_hurt),
            'lin_n': int(lin_active),
            'lin': int(lin_t1),
            'lin_rescue': int(lin_rescue),
            'lin_hurt': int(lin_hurt),
            'mlp_n': int(off_active),
            'mlp': int(mlp_t1),
            'mlp_rescue': int(mlp_rescue),
            'mlp_hurt': int(mlp_hurt),
        }

        for k, d in stat_deltas.items():
            self.stats[k] += d
        for k, d in sc_deltas.items():
            self.stats['by_scenario'][sc][k] += d

        prev_w = list(self.model.w)
        if bench_active:
            feats = last_page['feats']
            bscores = last_page['base_scores']
            if is_undo and rolled_back_wrong_idx is not None:
                self.model.update(feats[chosen_idx], feats[rolled_back_wrong_idx],
                                  UNDO_WEIGHT, bscores[chosen_idx], bscores[rolled_back_wrong_idx])
            elif chosen_idx > 0:
                neg_idx = last_page['m2_top1_idx'] if last_page['m2_top1_idx'] != chosen_idx else 0
                w = UNDO_WEIGHT if is_undo else 1.0
                self.model.update(feats[chosen_idx], feats[neg_idx], w, bscores[chosen_idx], bscores[neg_idx])
            elif len(words) >= 2:
                runner = 1 if last_page['m2_top1_idx'] == 0 else last_page['m2_top1_idx']
                self.model.update(feats[0], feats[runner], POS_WEIGHT, bscores[0], bscores[runner])

        # Read-only candidate feature snapshot for future offline ablation (never used by live 25d ranker)
        raw_code_snap = last_page['raw_code']
        match_cache = {}

        def _match_snap(w):
            if w not in match_cache:
                ex, comp, extra = candidate_match_features(w, raw_code_snap, last_code)
                match_cache[w] = [int(ex > 0.5), round(float(comp), 4), int(extra) if extra >= 0 else -1]
            return match_cache[w]

        feat_snap = {
            'schema': 'match_v1',
            'target': _match_snap(target),
            'live_top1': _match_snap(words[0]) if words else None,
            'displayed': [_match_snap(w) for w in words],
            'ai_arrived': bool(last_page.get('ai_arrived')),
            'is_syllable': bool(last_page.get('is_syllable')),
            'unsegmented': bool(last_page.get('unsegmented')),
            'eng_ctx': bool(last_page.get('eng_ctx')),
        }

        # Record plaintext commit event with unique event_id and undo linkage for clean replay/training
        event_id = uuid.uuid4().hex[:16]
        m2_top1_w = (words[last_page['m2_top1_idx']] if 0 <= last_page['m2_top1_idx'] < len(words) else '') if bench_active else None
        self._pending_events.append({
            'event_id': event_id,
            'replaces_event_id': replaces_event_id,
            'ts': int(time.time()),
            'code': last_page['raw_code'],
            'norm_code': last_code,
            'scenario': sc,
            'ctx_tail': last_page['ctx_tail'],
            'target': target,
            'chosen_idx': chosen_idx,
            'is_undo': bool(is_undo),
            'is_paging': bool(paging_steps > 0),
            'pick_tier': tier,
            'legacy_default_accept': legacy_default_accept,
            'live_top1': words[0] if words else '',
            'orig_top1': rule_top1 if bench_active else None,
            'm2_top1': m2_top1_w,
            'lin_top1': (lin_top5[0] if lin_top5 else '') if bench_active else None,
            'mlp_top1': mlp_top5[0] if mlp_top5 else ('' if off_active else None),
            'displayed': words,
            'union_cands': u_cands[:12],
            'feat_snap': feat_snap,
        })

        self._last_commit = {
            'event_id': event_id,
            'code': norm_code,
            '_word': target,
            'prev_w': prev_w,
            'scenario': sc,
            'stat_deltas': stat_deltas,
            'sc_deltas': sc_deltas,
        }
        rows = last_page.get('online_rows')
        if self.online and rows and norm_code == last_code:
            index = next((i for i, word in enumerate(u_cands) if _match(word)), None)
            self.online.enqueue(event_id, replaces_event_id, rows, index, is_default_accept, pick_tier=tier)
        self._dirty_commits += 1
        if self._dirty_commits >= FLUSH_EVERY:
            self.flush()
