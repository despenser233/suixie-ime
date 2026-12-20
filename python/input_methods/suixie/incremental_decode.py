"""First-token AI guidance and segmented incremental prediction for long-code accuracy.

Shared by:
  - 64-bit ime_worker.py (online AI-guided / incremental KV-cached decoding)
  - 32-bit PIME ime.py (cache-backed prefix reuse, backspace rollback, selection freeze)
  - Offline benchmark replay (A-F controlled comparisons with DeepSeek/Codex)

All temporary hypotheses stay isolated from formal user context, learning, and personal vocab.
"""
from collections import OrderedDict
import math
import time
from . import rerank

DEFAULT_BEAM_WIDTH = 4
ALLOWED_BEAM_WIDTHS = (2, 4, 8)
MAX_PREFIX_CACHE = 128
FIRST_TOKEN_MIN_LEN = 6
DIRECT_MIN_SYLLABLES = 4
OPEN_BONUS_WEIGHT = 1.0
NEW_CAND_MARGIN = 0.5
# Opening made only of complete pinyin syllables (e.g. 'zhao yi', 'sheng') must be very confident to
# override the full-pinyin candidates; openings containing bare initials (abbr / mixed) keep floor 0.
DIRECT_FULL_MIN_PROB = 0.05
DIRECT_MIX_MIN_PROB = 0.0
_VOWELS = frozenset('aeiouv')


def preedit_syllable_ends(preedit, max_len):
    """Return sorted syllable end offsets in `preedit` (ignoring spaces/apostrophes), <= max_len."""
    return [pos for pos, _ in preedit_syllable_boundaries(preedit, max_len)]


def preedit_syllable_boundaries(preedit, max_len):
    """Return `[(end_offset, seg_count), ...]` for syllable boundaries in `preedit`, <= max_len."""
    if not preedit:
        return []
    cleaned = str(preedit).replace("'", ' ')
    out = []
    pos = 0
    count = 0
    for seg in cleaned.split():
        seg_len = len(seg)
        if seg_len <= 0:
            continue
        pos += seg_len
        count += 1
        if 2 <= pos <= max_len:
            out.append((pos, count))
    return out


def _prefix_has_initial(segs, seg_count):
    """True if the first `seg_count` preedit segments contain a bare initial (no vowel)."""
    return any(not (set(s) & _VOWELS) for s in segs[:seg_count])


def _opening_floor(segs, seg_count):
    return DIRECT_MIX_MIN_PROB if _prefix_has_initial(segs, seg_count) else DIRECT_FULL_MIN_PROB


def _matches_opening_segments(word, segments, char_pinyins):
    """Match each character to its Rime syllable or abbreviated initial."""
    if len(word) != len(segments):
        return False
    for char, segment in zip(word, segments):
        readings = char_pinyins.get(char, ())
        if segment not in readings and not (
            len(segment) == 1 and any(reading.startswith(segment) for reading in readings)
        ):
            return False
    return True


def preedit_syllable_count(preedit):
    """Count effective Rime preedit syllables (spaces/apostrophes ignored; bare initials count as 1)."""
    if not preedit:
        return 0
    cleaned = str(preedit).replace("'", ' ')
    return sum(1 for seg in cleaned.split() if seg)


def is_direct_first_token_code(code, preedit=''):
    """Return True if Rime preedit has >= DIRECT_MIN_SYLLABLES (4) effective syllables."""
    norm = normalize_code(code)
    if not norm or not preedit:
        return False
    return preedit_syllable_count(preedit) >= DIRECT_MIN_SYLLABLES


def first_token_pick(code, ft_candidates, preedit=''):
    """Pick the highest-probability opening multi-char candidate for codes with >= 4 syllables.

    Requires reliable Rime `preedit` segmentation (no guessing length when `preedit` is empty):
      - preedit_syllable_count(preedit) >= DIRECT_MIN_SYLLABLES (4)
      - 2 <= len(text) and 2 <= consumed_len < len(code)
      - the word matches each Rime syllable or initial through consumed_len
      - either code[:consumed_len] is vowel-less (pure initials) or consumed_len >= 4
      - returns highest ai_prob (ties preserve original order), or None
    """
    norm = normalize_code(code)
    if not is_direct_first_token_code(norm, preedit):
        return None
    bounds = dict(preedit_syllable_boundaries(preedit, len(norm) - 1))
    if not bounds:
        return None
    segs = str(preedit).replace("'", ' ').split()
    char_pinyins = rerank._char_pinyins()
    eligible = (
        x for x in (ft_candidates or ())
        if isinstance(x, dict)
        and x.get('ai_prob') is not None
        and len((x.get('text') or '').lstrip()) >= 2
        and 2 <= int(x.get('consumed_len', 0)) < len(norm)
        and int(x.get('consumed_len', 0)) in bounds
        and (int(x.get('consumed_len', 0)) >= 4 or not (set(norm[:int(x.get('consumed_len', 0))]) & _VOWELS))
        and float(x['ai_prob']) >= _opening_floor(segs, bounds[int(x.get('consumed_len', 0))])
        and _matches_opening_segments(
            (x.get('text') or '').lstrip(), segs[:bounds[int(x.get('consumed_len', 0))]], char_pinyins
        )
    )
    return max(eligible, key=lambda x: float(x['ai_prob']), default=None)


def apply_first_token_direct(code, base_words, ft_candidates, count=5, preedit=''):
    """Promote first_token_pick() winner to slot 0, preserving remaining base order (deduped).

    Returns `(merged_list, picked_item_or_None)`.
    """
    pick = first_token_pick(code, ft_candidates, preedit=preedit)
    if pick is None:
        return list(base_words or ())[:count], None
    pick_w = (pick.get('text') or '').lstrip()
    pick_ap = pick.get('ai_prob')
    # Never push a lower-probability opening pick above an existing AI full-match candidate.
    if pick_ap is not None and base_words:
        pick_p = float(pick_ap)
        for bw in base_words:
            if isinstance(bw, (list, tuple)) and len(bw) >= 2 and isinstance(bw[1], (int, float)):
                if float(bw[1]) > pick_p:
                    return list(base_words)[:count], None
    out = [[pick_w, float(pick_ap)] if pick_ap is not None else pick_w]
    seen = {pick_w}
    for bw in (base_words or ()):
        w = (bw[0] if isinstance(bw, (list, tuple)) else bw).lstrip()
        if not w or w in seen:
            continue
        seen.add(w)
        out.append(bw)
        if len(out) >= count:
            break
    return out, pick


class DirectAbbrIndex:
    """O(1) opening-word index for instant `first_token_direct` lookup across full, abbr, and mixed pinyin.

    - `by_abbr`: pure-initial abbreviations (2-8 chars) for vowel-less prefixes.
    - `by_opening`: full + mixed pinyin opening keys (2-4 chars) for syllable-boundary lookup.
    """

    def __init__(self, index=None, char_pinyins=None, max_word_len=8, max_opening_word_len=4):
        self.max_word_len = max(2, int(max_word_len))
        self.max_opening_word_len = max(2, int(max_opening_word_len))
        self.by_abbr = {}
        self.by_opening = {}
        self.char_pinyins = {}
        if index is not None:
            self.build(index, char_pinyins=char_pinyins)

    def build(self, index, char_pinyins=None):
        self.by_abbr = {}
        self.by_opening = {}
        self.char_pinyins = {}
        words = getattr(index, 'words', None)
        if not isinstance(words, dict):
            return
        table = char_pinyins if char_pinyins is not None else rerank._char_pinyins()
        self.char_pinyins = table
        by_abbr = {}
        by_opening = {}
        max_op_len = self.max_opening_word_len
        for tid, raw_w in words.items():
            if not isinstance(raw_w, str):
                continue
            w = raw_w.lstrip()
            lw = len(w)
            if not (2 <= lw <= self.max_word_len):
                continue
            if not all('\u4e00' <= c <= '\u9fff' for c in w):
                continue
            char_opts = []
            char_inits = []
            ok = True
            for ch in w:
                pys = table.get(ch)
                if not pys:
                    ok = False
                    break
                inits = {p[0] for p in pys if p}
                char_inits.append(inits)
                if lw <= max_op_len:
                    # Prefer primary/unique syllables + initials (bounded for polyphones)
                    opts = set(inits)
                    for p in pys:
                        if p:
                            opts.add(p)
                            if len(opts) >= 4:
                                break
                    char_opts.append(opts)
            if not ok:
                continue
            # 1) Pure-initial abbreviations (2-8 chars)
            abbrs = {''}
            for s in char_inits:
                nxt = set()
                for prefix in abbrs:
                    for ch_i in s:
                        nxt.add(prefix + ch_i)
                        if len(nxt) >= 16:
                            break
                    if len(nxt) >= 16:
                        break
                abbrs = nxt
            for ab in abbrs:
                by_abbr.setdefault(ab, []).append((tid, w))
            # 2) Full + mixed openings (2-4 chars, bounded to keep index compact & startup fast)
            if lw <= max_op_len and char_opts:
                openings = {''}
                for opts in char_opts:
                    nxt = set()
                    for prefix in openings:
                        for tok in opts:
                            nxt.add(prefix + tok)
                            if len(nxt) >= 16:
                                break
                        if len(nxt) >= 16:
                            break
                    openings = nxt
                for key in openings:
                    if key not in abbrs:
                        by_opening.setdefault(key, []).append((tid, w))
        self.by_abbr = by_abbr
        self.by_opening = by_opening

    def pick(self, code, distribution, min_code_len=DIRECT_MIN_SYLLABLES, preedit=''):
        """Return `(picked_candidate_or_None, fallback_count)` in O(len_prefixes) time."""
        norm = normalize_code(code)
        if not is_direct_first_token_code(norm, preedit):
            return None, 0
        if distribution is None:
            return None, 1
        weights, total = distribution
        tot = float(total)
        if tot <= 0.0:
            return None, 1
        best_word = None
        best_p_raw = 0.0
        best_len = 0
        by_abbr = self.by_abbr
        by_opening = self.by_opening
        bounds = preedit_syllable_boundaries(preedit, len(norm) - 1)
        segs = str(preedit).replace("'", ' ').split()
        for l, seg_count in bounds:
            sub = norm[:l]
            is_abbr_prefix = not (set(sub) & _VOWELS)
            if not is_abbr_prefix and l < 4:
                continue
            min_raw = _opening_floor(segs, seg_count) * tot
            segments = segs[:seg_count]
            if is_abbr_prefix and l <= self.max_word_len:
                bucket = by_abbr.get(sub)
                if bucket:
                    for tid, w in bucket:
                        p_raw = float(weights[tid])
                        if (p_raw > best_p_raw and p_raw >= min_raw
                                and _matches_opening_segments(w, segments, self.char_pinyins)):
                            best_p_raw = p_raw
                            best_word = w
                            best_len = l
            op_bucket = by_opening.get(sub)
            if op_bucket:
                for tid, w in op_bucket:
                    p_raw = float(weights[tid])
                    if (p_raw > best_p_raw and p_raw >= min_raw
                            and _matches_opening_segments(w, segments, self.char_pinyins)):
                        best_p_raw = p_raw
                        best_word = w
                        best_len = l
        if best_word is None:
            return None, 0
        p = best_p_raw / tot
        return make_candidate(
            text=best_word,
            consumed_len=best_len,
            total_code_len=len(norm),
            source='ai_1tok_direct',
            combo_score=math.log(max(p, 1e-12)),
            ai_prob=p,
            rime_rank=None,
        ), 0


def _ai_log_norm(prob):
    """Map probability p in (0, 1] onto [0, 1] matching shadow_eval.ai_log."""
    if prob is None or prob <= 0.0:
        return 0.0
    return max(0.0, 1.0 - math.log(max(float(prob), 1e-4)) / math.log(1e-4))


def rank_with_first_token(
    base_items,
    inc_cands,
    mode='B',
    count=5,
    open_bonus_weight=OPEN_BONUS_WEIGHT,
    new_cand_margin=NEW_CAND_MARGIN,
    total_code_len=0,
    partial_bonus_scale=1.0,
    max_top2_gap=None,
):
    """Shared unlocked ranking entry point for A/B/C first-token experiments & online ime.py.

    Modes:
      - 'A': Original base candidates and base_score ordering only (no first-token signal).
      - 'B': Base pool UNION pinyin-matching first-token candidates (deduped), jointly scored
             BEFORE top-`count` truncation; NO source is locked to slot 0.
      - 'C': EXACT same candidate pool as A (no new candidates added); adds non-duplicated
             opening first-token evidence onto base_score and re-ranks.

    Round-2 optional gating params (default no-op):
      - `partial_bonus_scale`: multiplier applied to `open_bonus` for partial-cover candidates
        (not `full_cover`). Full-cover candidates always keep scale 1.0.
      - `max_top2_gap`: when set (float), only intervene if `base_top1 - base_top2 <= max_top2_gap`.
        Uses only online-visible base scores (no target label).

    Formula:
      log_norm(p) = max(0, 1 - log(max(p, 1e-4)) / log(1e-4))
      existing_bonus = open_bonus_weight * scale * max(0, log_norm(open_p) - log_norm(existing_ai_p))
      new_cand (B only): base_score = max_base_score - new_cand_margin,
                         open_bonus = open_bonus_weight * scale * log_norm(open_p)
      final_score = base_score + open_bonus
    """
    rank_mode = (mode or 'A').upper()
    norm_base = []
    seen = set()
    for idx, item in enumerate(base_items or ()):
        if isinstance(item, dict):
            w = (item.get('text') or '').lstrip()
            b_sc = float(item.get('base_score', 1.0 - 0.1 * idx))
            src = item.get('source', 'base')
            c_len = int(item.get('consumed_len', total_code_len))
            fc = bool(item.get('full_cover', total_code_len > 0 and c_len == total_code_len))
            ap = item.get('ai_prob')
            rr = item.get('rime_rank')
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            w = (item[0] or '').lstrip()
            b_sc = float(item[1]) if isinstance(item[1], (int, float)) else (1.0 - 0.1 * idx)
            src = 'base_ai'
            c_len = total_code_len
            fc = bool(total_code_len > 0)
            ap = float(item[1]) if isinstance(item[1], (int, float)) else None
            rr = None
        else:
            w = (str(item) if item is not None else '').lstrip()
            b_sc = 1.0 - 0.1 * idx
            src = 'base'
            c_len = total_code_len
            fc = bool(total_code_len > 0)
            ap = None
            rr = None
        if not w or w in seen:
            continue
        seen.add(w)
        norm_base.append({
            'text': w,
            'source': src,
            'consumed_len': c_len,
            'full_cover': fc,
            'ai_prob': float(ap) if ap is not None else None,
            'rime_rank': rr,
            'base_score': b_sc,
            'open_bonus': 0.0,
            'final_score': b_sc,
            '_orig_idx': idx,
        })

    if rank_mode == 'A' or not inc_cands:
        norm_base.sort(key=lambda x: (-x['final_score'], x['_orig_idx']))
        return norm_base[:count]

    if max_top2_gap is not None and len(norm_base) >= 2:
        sorted_base = sorted(norm_base, key=lambda x: (-x['base_score'], x['_orig_idx']))
        if (sorted_base[0]['base_score'] - sorted_base[1]['base_score']) > float(max_top2_gap):
            return sorted_base[:count]

    # Index opening candidates by text (keep highest ai_prob per text)
    open_exact = {}
    open_list = []
    for ic in (inc_cands or ()):
        if not isinstance(ic, dict):
            continue
        iw = (ic.get('text') or '').lstrip()
        ip = ic.get('ai_prob')
        if not iw or ip is None or float(ip) <= 0.0:
            continue
        ip = float(ip)
        prev = open_exact.get(iw)
        if prev is None or ip > prev['ai_prob']:
            open_exact[iw] = ic
        open_list.append((iw, ip, int(ic.get('consumed_len', 0)), ic))

    def _match_open(text):
        exact = open_exact.get(text)
        if exact is not None:
            return float(exact['ai_prob']), int(exact.get('consumed_len', 0)), exact
        best = None
        for iw, ip, cl, ic in open_list:
            if text.startswith(iw):
                if best is None or ip > best[0]:
                    best = (ip, cl, ic)
        return best if best is not None else (0.0, 0, None)

    pool = []
    base_max = max((b['base_score'] for b in norm_base), default=0.0)

    p_scale = float(partial_bonus_scale)
    for b in norm_base:
        open_p, open_cl, _ic = _match_open(b['text'])
        if open_p > 0.0:
            # Non-duplicated opening evidence only; scale partials independently
            excess = max(0.0, _ai_log_norm(open_p) - _ai_log_norm(b['ai_prob']))
            scale = 1.0 if b['full_cover'] else p_scale
            bonus = open_bonus_weight * scale * excess
        else:
            bonus = 0.0
        b['open_bonus'] = bonus
        b['final_score'] = b['base_score'] + bonus
        if open_cl > 0 and not b['consumed_len']:
            b['consumed_len'] = open_cl
        pool.append(b)

    if rank_mode == 'B':
        ref_base = (base_max - new_cand_margin) if norm_base else 0.0
        next_idx = len(norm_base)
        for iw, ic in open_exact.items():
            if iw in seen:
                continue
            seen.add(iw)
            ip = float(ic['ai_prob'])
            c_len = int(ic.get('consumed_len', 0))
            is_fc = bool(ic.get('full_cover', total_code_len > 0 and c_len == total_code_len))
            scale = 1.0 if is_fc else p_scale
            bonus = open_bonus_weight * scale * _ai_log_norm(ip)
            pool.append({
                'text': iw,
                'source': ic.get('source', 'ai_1tok'),
                'consumed_len': c_len,
                'full_cover': is_fc,
                'ai_prob': ip,
                'rime_rank': None,
                'base_score': ref_base,
                'open_bonus': bonus,
                'final_score': ref_base + bonus,
                '_orig_idx': next_idx,
            })
            next_idx += 1

    pool.sort(key=lambda x: (-x['final_score'], x['_orig_idx']))
    return pool[:count]


def _select_with_length_quota(scored_hits, limit):
    """Pick up to `limit` (word, consumed_len, score) items while reserving slots per consumed length.

    Round-robins across distinct consumed lengths ordered by each bucket's best score,
    preventing long matches from crowding out shorter valid prefixes.
    """
    if not scored_hits or limit <= 0:
        return []
    by_len = {}
    for w, c_len, sc in scored_hits:
        by_len.setdefault(c_len, []).append((w, c_len, sc))
    for lst in by_len.values():
        lst.sort(key=lambda x: (-x[2], -len(x[0]), x[0]))
    ordered_lens = sorted(by_len.keys(), key=lambda l: (-by_len[l][0][2], -l))
    out = []
    pos = {l: 0 for l in ordered_lens}
    while len(out) < limit:
        progressed = False
        for l in ordered_lens:
            idx = pos[l]
            lst = by_len[l]
            if idx < len(lst):
                out.append(lst[idx])
                pos[l] = idx + 1
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
    out.sort(key=lambda x: (-x[2], -x[1], -len(x[0]), x[0]))
    return out


def normalize_code(code):
    return (code or '').lower().replace(' ', '').replace("'", '').replace('ü', 'v').replace('ve', 'ue')


_WORD_PREFIX_CACHE = {}


def match_word_prefixes(word, norm_code, char_pinyins=None, mode=2):
    """Return sorted distinct consumed lengths L >= 1 where Chinese `word` matches `norm_code[:L]`."""
    if not word or not norm_code:
        return []
    use_cache = char_pinyins is None
    if use_cache:
        cache_key = (word, norm_code, mode)
        cached = _WORD_PREFIX_CACHE.get(cache_key)
        if cached is not None:
            return cached
    if not all('\u4e00' <= ch <= '\u9fff' for ch in word):
        return []
    table = char_pinyins if char_pinyins is not None else rerank._char_pinyins()
    per_char = [table.get(ch, ()) for ch in word]
    if any(not rs for rs in per_char):
        return []

    n = len(word)
    code_len = len(norm_code)
    results = set()
    memo = set()

    def dfs(i, pos):
        if pos > code_len:
            return
        if i == n:
            if pos > 0:
                results.add(pos)
            return
        state = (i, pos)
        if state in memo:
            return
        memo.add(state)
        for syl in per_char[i]:
            if norm_code.startswith(syl, pos):
                dfs(i + 1, pos + len(syl))
            if mode and pos < code_len and norm_code[pos] == syl[0]:
                dfs(i + 1, pos + 1)
                if len(syl) >= 2 and syl[:2] in ('zh', 'ch', 'sh') and norm_code.startswith(syl[:2], pos):
                    dfs(i + 1, pos + 2)

    dfs(0, 0)
    out = sorted(results)
    if use_cache:
        if len(_WORD_PREFIX_CACHE) >= 32768:
            _WORD_PREFIX_CACHE.clear()
        _WORD_PREFIX_CACHE[cache_key] = out
    return out


def make_candidate(
    text,
    consumed_len,
    total_code_len,
    source,
    combo_score=0.0,
    ai_prob=None,
    rime_rank=None,
    ready_ms=0.0,
    is_completion=False,
):
    """Build a standardized candidate record aligned across online & offline replay."""
    c_len = max(0, int(consumed_len))
    t_len = max(0, int(total_code_len))
    return {
        'text': text,
        'consumed_len': c_len,
        'full_cover': bool(t_len > 0 and c_len == t_len and not is_completion),
        'source': source,
        'combo_score': float(combo_score),
        'ai_prob': float(ai_prob) if ai_prob is not None else None,
        'rime_rank': int(rime_rank) if rime_rank is not None else None,
        'ready_ms': float(ready_ms),
        'is_partial': bool(0 < c_len < t_len and not is_completion),
        'is_completion': bool(is_completion),
    }


def score_first_token_prefixes(
    norm_code,
    distribution,
    index,
    char_pinyins=None,
    mode=2,
    top_m=24,
    min_code_len=FIRST_TOKEN_MIN_LEN,
):
    """Score opening Chinese words/tokens from formal-context next-token distribution.

    Filters ALL words in the first-letter bucket by pinyin match FIRST (no premature
    probability truncation before pinyin check), then ranks legal matches by full-vocab
    normalized probability with per-length quota reservation.
    Returns `(items, fallback_count)`.
    """
    if not norm_code or len(norm_code) < min_code_len:
        return [], 0
    if distribution is None or index is None:
        return [], 1
    weights, total = distribution
    tot = float(total)
    if tot <= 0.0:
        return [], 1

    table = char_pinyins if char_pinyins is not None else rerank._char_pinyins()
    first_ch = norm_code[0]
    ids = index.groups.get(first_ch) if hasattr(index, 'groups') else None
    if ids is None or not len(ids):
        return [], 0

    best_by_word = {}
    for tid in ids:
        p_raw = float(weights[tid])
        if p_raw <= 0.0:
            continue
        w = index.words[tid].lstrip()
        if not w or not all('\u4e00' <= c <= '\u9fff' for c in w):
            continue
        prev = best_by_word.get(w)
        if prev is not None and p_raw <= prev:
            continue
        lens = match_word_prefixes(w, norm_code, char_pinyins=table, mode=mode)
        if not lens:
            continue
        best_by_word[w] = (p_raw, lens)

    if not best_by_word:
        return [], 0

    scored_hits = []
    for w, (p_raw, lens) in best_by_word.items():
        p = p_raw / tot
        logp = math.log(max(p, 1e-12))
        for l in lens:
            scored_hits.append((w, l, logp))

    selected = _select_with_length_quota(scored_hits, top_m)
    out = []
    for w, l, logp in selected:
        p = best_by_word[w][0] / tot
        out.append(make_candidate(
            text=w,
            consumed_len=l,
            total_code_len=len(norm_code),
            source='ai_1tok',
            combo_score=logp,
            ai_prob=p,
            rime_rank=None,
        ))
    return out, 0


class PrefixCache:
    """Bounded LRU cache for incremental segmentation bound to (context, model, kv_ver, code)."""

    def __init__(self, max_entries=MAX_PREFIX_CACHE):
        self.max_entries = max(8, int(max_entries))
        self._entries = OrderedDict()

    def make_key(self, context, norm_code, model_key='', first_token_guide=False, segment_predict=False, beam_width=DEFAULT_BEAM_WIDTH):
        return (
            str(model_key or ''),
            str(context or ''),
            str(norm_code or ''),
            bool(first_token_guide),
            bool(segment_predict),
            int(beam_width),
        )

    def get(self, key):
        val = self._entries.get(key)
        if val is not None:
            self._entries.move_to_end(key)
        return val

    def put(self, key, value):
        if key in self._entries:
            self._entries[key] = value
            self._entries.move_to_end(key)
            return
        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        self._entries[key] = value

    def longest_prefix(self, context, norm_code, model_key='', first_token_guide=False, segment_predict=False, beam_width=DEFAULT_BEAM_WIDTH):
        for end in range(len(norm_code) - 1, 0, -1):
            k = self.make_key(context, norm_code[:end], model_key, first_token_guide, segment_predict, beam_width)
            val = self.get(k)
            if val is not None:
                return end, val
        return 0, None

    def invalidate_context(self, context=None):
        if context is None:
            self._entries.clear()
            return
        stale = [k for k in self._entries if k[1] == context]
        for k in stale:
            del self._entries[k]


class SegmentedDecoder:
    """Beam-based segmented incremental decoder with prefix cache & backspace reuse."""

    def __init__(self, char_pinyins=None, cache=None):
        self._char_pinyins = char_pinyins
        self.cache = cache if cache is not None else PrefixCache()
        self._vocab_bucket_key = None
        self._vocab_buckets = {}

    def _table(self):
        return self._char_pinyins if self._char_pinyins is not None else rerank._char_pinyins()

    def _get_buckets(self, vocab_words):
        if not vocab_words:
            return {}
        v_len = len(vocab_words) if hasattr(vocab_words, '__len__') else -1
        key = (id(vocab_words), v_len)
        if key == self._vocab_bucket_key and self._vocab_buckets:
            return self._vocab_buckets
        table = self._table()
        buckets = {}
        seen = set()
        raw_iter = vocab_words.values() if isinstance(vocab_words, dict) else vocab_words
        for item in raw_iter:
            if not isinstance(item, str):
                continue
            w = item.lstrip()
            if not w or w in seen or not all('\u4e00' <= c <= '\u9fff' for c in w):
                continue
            seen.add(w)
            ps = table.get(w[0])
            if not ps:
                continue
            first_chars = {p[0] for p in ps if p}
            for fc in first_chars:
                buckets.setdefault(fc, []).append(w)
        self._vocab_bucket_key = key
        self._vocab_buckets = buckets
        return buckets

    def _dict_segments(self, rem_code, vocab_words, mode=2, limit=12, opening_dist=None, word_to_id=None, freq_map=None):
        """Filter ALL legal pinyin matches in the first-letter bucket, score by ctx prob/freq, keep length quotas."""
        if not rem_code or not vocab_words:
            return []
        table = self._table()
        buckets = self._get_buckets(vocab_words)
        cands = buckets.get(rem_code[0], ())
        if not cands:
            return []
        weights = None
        tot = 0.0
        if opening_dist is not None and word_to_id:
            weights, total = opening_dist
            tot = float(total)
            if tot <= 0.0:
                weights = None
        scored_hits = []
        for w in cands:
            lens = match_word_prefixes(w, rem_code, char_pinyins=table, mode=mode)
            if not lens:
                continue
            sc = 0.0
            if weights is not None:
                tid = word_to_id.get(w)
                if tid is not None:
                    p_raw = float(weights[tid])
                    if p_raw > 0.0:
                        sc = math.log(max(p_raw / tot, 1e-12))
                    else:
                        sc = -20.0
                else:
                    sc = -20.0
            elif freq_map:
                f = float(freq_map.get(w, 0.0))
                if f > 0.0:
                    sc = math.log1p(f)
            for l in lens:
                scored_hits.append((w, l, sc))
        if not scored_hits:
            return []
        selected = _select_with_length_quota(scored_hits, limit)
        return [(w, l) for w, l, _sc in selected]

    def decode(
        self,
        code,
        context='',
        rime_page=(),
        ai_items=(),
        distribution=None,
        index=None,
        vocab_words=(),
        first_token_guide=False,
        segment_predict=False,
        beam_width=DEFAULT_BEAM_WIDTH,
        mode=2,
        model_key='',
        bigram_fn=None,
        segment_scorer=None,
        freq_map=None,
        min_code_len=FIRST_TOKEN_MIN_LEN,
        cancel=None,
    ):
        """Run incremental segmented decoding; returns dict with candidates, paths, fallback_count, cache_hit."""
        t0 = time.perf_counter()
        norm_code = normalize_code(code)
        if not norm_code:
            return {'candidates': [], 'paths': [], 'fallback_count': 0, 'cache_hit': False, 'ready_ms': 0.0}

        bw = beam_width if beam_width in ALLOWED_BEAM_WIDTHS else DEFAULT_BEAM_WIDTH
        cache_key = self.cache.make_key(context, norm_code, model_key, first_token_guide, segment_predict, bw)
        cached = self.cache.get(cache_key)
        if cached is not None:
            out = dict(cached)
            out['cache_hit'] = True
            out['ready_ms'] = (time.perf_counter() - t0) * 1000.0
            return out

        table = self._table()
        fallback_count = 0
        rime_rank = {w.lstrip(): i for i, w in enumerate(rime_page or ()) if w and w.lstrip()}
        ai_map = {}
        for it in (ai_items or ()):
            if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float)):
                w = it[0].lstrip()
                if w and w not in ai_map:
                    ai_map[w] = float(it[1])

        # Opening candidates (before pruning)
        opening_cands = {}

        def _push_open(text, c_len, source, score, ai_p=None):
            prev = opening_cands.get((text, c_len))
            if prev is None or score > prev['combo_score']:
                opening_cands[(text, c_len)] = {
                    'text': text,
                    'consumed_len': c_len,
                    'source': source,
                    'combo_score': score,
                    'ai_prob': ai_p,
                    'rime_rank': rime_rank.get(text),
                }

        for r_idx, rw in enumerate(rime_page or ()):
            w = (rw or '').lstrip()
            lens = match_word_prefixes(w, norm_code, char_pinyins=table, mode=mode)
            if lens:
                _push_open(w, lens[-1], 'rime', 1.0 / (r_idx + 1.0), ai_map.get(w))

        if first_token_guide:
            guided, fb = score_first_token_prefixes(
                norm_code, distribution, index, char_pinyins=table, mode=mode, min_code_len=min_code_len
            )
            fallback_count += fb
            for g in guided:
                _push_open(g['text'], g['consumed_len'], 'ai_1tok', g['combo_score'], g['ai_prob'])

        word_to_id = None
        if index is not None and isinstance(getattr(index, 'words', None), dict):
            word_to_id = getattr(self, '_w2id_cache', None)
            if word_to_id is None or getattr(self, '_w2id_src', None) != (id(index.words), len(index.words)):
                word_to_id = {}
                for tid, raw_w in index.words.items():
                    if isinstance(raw_w, str):
                        cw = raw_w.lstrip()
                        if cw and cw not in word_to_id:
                            word_to_id[cw] = tid
                self._w2id_cache = word_to_id
                self._w2id_src = (id(index.words), len(index.words))

        if segment_predict and vocab_words:
            # Use formal-context opening distribution ONLY on step 0 (c_len == 0).
            open_dist = distribution if (first_token_guide and len(norm_code) >= min_code_len) else None
            for w, l in self._dict_segments(
                norm_code, vocab_words, mode=mode, limit=bw * 4,
                opening_dist=open_dist, word_to_id=word_to_id, freq_map=freq_map,
            ):
                base = 0.25 * len(w) + (0.15 if l >= len(w) * 2 else 0.0)
                if freq_map:
                    base += 0.05 * math.log1p(max(0.0, float(freq_map.get(w, 0.0))))
                _push_open(w, l, 'seg_dict', base, ai_map.get(w))

        # Seed beam: check longest prefix cache for surviving paths first
        paths = []
        p_end, p_cached = self.cache.longest_prefix(context, norm_code, model_key, first_token_guide, segment_predict, bw)
        if p_cached is not None and p_cached.get('paths'):
            for p in p_cached['paths']:
                if p['consumed_len'] <= len(norm_code):
                    paths.append(dict(p))

        for oc in opening_cands.values():
            paths.append({
                'text': oc['text'],
                'last_word': oc['text'],
                'consumed_len': oc['consumed_len'],
                'combo_score': oc['combo_score'],
                'source': oc['source'],
                'ai_prob': oc['ai_prob'],
                'rime_rank': oc['rime_rank'],
            })

        # Deduplicate & keep top beam
        def _prune(raw_paths):
            best = {}
            for p in raw_paths:
                key = (p['text'], p['consumed_len'])
                if key not in best or p['combo_score'] > best[key]['combo_score']:
                    best[key] = p
            ranked = sorted(
                best.values(),
                key=lambda x: (x['consumed_len'] == len(norm_code), x['combo_score'], x['consumed_len']),
                reverse=True,
            )
            return ranked[:bw]

        paths = _prune(paths)

        # Incremental segment extension when segment_predict is enabled
        if segment_predict:
            for _step in range(4):
                if cancel is not None and cancel.is_set():
                    break
                next_paths = list(paths)
                progressed = False
                for p in paths:
                    c_len = p['consumed_len']
                    if c_len >= len(norm_code):
                        continue
                    rem = norm_code[c_len:]
                    # Never reuse opening distribution on subsequent steps (c_len > 0).
                    ext_words = self._dict_segments(
                        rem, vocab_words, mode=mode, limit=bw * 2,
                        opening_dist=None, word_to_id=None, freq_map=freq_map,
                    )
                    if not ext_words:
                        continue
                    ai_ext = {}
                    if segment_scorer is not None:
                        try:
                            ai_ext = segment_scorer(context + p['text'], [w for w, _ in ext_words]) or {}
                        except Exception:
                            ai_ext = {}
                    for nw, nl in ext_words:
                        bg = float(bigram_fn(p['last_word'], nw)) if bigram_fn is not None else 0.0
                        ai_p = ai_ext.get(nw)
                        ai_bonus = math.log(max(ai_p, 1e-6)) * 0.25 if ai_p else 0.0
                        step_score = 0.25 * len(nw) + bg + ai_bonus
                        src = 'seg_ai' if ai_p else 'seg_combo'
                        next_paths.append({
                            'text': p['text'] + nw,
                            'last_word': nw,
                            'consumed_len': c_len + nl,
                            'combo_score': p['combo_score'] + step_score,
                            'source': src,
                            'ai_prob': ai_p,
                            'rime_rank': rime_rank.get(p['text'] + nw),
                        })
                        progressed = True
                if not progressed:
                    break
                paths = _prune(next_paths)

        ready_ms = (time.perf_counter() - t0) * 1000.0
        candidates = [
            make_candidate(
                text=p['text'],
                consumed_len=p['consumed_len'],
                total_code_len=len(norm_code),
                source=p['source'],
                combo_score=p['combo_score'],
                ai_prob=p['ai_prob'],
                rime_rank=p['rime_rank'],
                ready_ms=ready_ms,
            )
            for p in paths
        ]
        result = {
            'candidates': candidates,
            'paths': paths,
            'fallback_count': fallback_count,
            'cache_hit': False,
            'ready_ms': ready_ms,
        }
        self.cache.put(cache_key, result)
        return result


def replay_candidates(
    code,
    context='',
    rime_page=(),
    ai_items=(),
    memory=None,
    learning_on=False,
    first_token_guide=False,
    segment_predict=False,
    beam_width=DEFAULT_BEAM_WIDTH,
    mode=2,
    distribution=None,
    index=None,
    vocab_words=(),
    bigram_fn=None,
    segment_scorer=None,
    freq_map=None,
    min_code_len=FIRST_TOKEN_MIN_LEN,
    decoder=None,
):
    """Offline replay API for A-F benchmark comparisons (does not mutate memory or learning)."""
    dec = decoder if decoder is not None else SegmentedDecoder()
    norm_code = normalize_code(code)
    if not first_token_guide and not segment_predict:
        t0 = time.perf_counter()
        cands = []
        seen = set()
        for idx, rw in enumerate(rime_page or ()):
            w = (rw or '').lstrip()
            if w and w not in seen:
                seen.add(w)
                cands.append(make_candidate(w, len(norm_code), len(norm_code), 'rime', 1.0 / (idx + 1.0), rime_rank=idx))
        for it in (ai_items or ()):
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                w = it[0].lstrip()
                if w and w not in seen:
                    seen.add(w)
                    cands.append(make_candidate(w, len(norm_code), len(norm_code), 'ai', float(it[1]), ai_prob=float(it[1])))
        return {'candidates': cands, 'paths': [], 'fallback_count': 0, 'cache_hit': False, 'ready_ms': (time.perf_counter() - t0) * 1000.0}

    return dec.decode(
        code=norm_code,
        context=context,
        rime_page=rime_page,
        ai_items=ai_items,
        distribution=distribution,
        index=index,
        vocab_words=vocab_words,
        first_token_guide=first_token_guide,
        segment_predict=segment_predict,
        beam_width=beam_width,
        mode=mode,
        bigram_fn=bigram_fn,
        segment_scorer=segment_scorer,
        freq_map=freq_map,
        min_code_len=min_code_len,
    )
