"""In-memory shadow evaluator for Route C (M2) — strictly read-only on live IME ranking.

Design invariants (aligned with Codex review):
  1. NEVER mutates live candidate order returned to TSF.
  2. Freezes pre-learning candidate features and page version at display time.
  3. Tracks intra-composition page snapshots ONLY in volatile RAM so that on final commit
     we can look back to see whether the committed word was absent on earlier pages,
     requiring extra typing / paging, then immediately discards all candidate text.
  4. Persists ONLY aggregate numeric counters and the 20 float weights of shadow M2 to
     shadow_stats.json — NEVER persists context text, candidate words, hashes, or vectors.
  5. Properly rolls back prior positive feedback on same-code undo-reselect, ignores
     unaligned / intent-changed sequences as 'unknown', and hooks into the learning
     toggle and clear-learning-data actions.
"""
import json
import math
import os
from pathlib import Path
from . import en_dict, habits

STATS_FILE = habits.FILE.parent / 'shadow_stats.json'
FEAT_DIM = 20
BASE_GAP = 0.12
DELTA_CLAMP = 0.35
MAX_STEP_DIFF = 0.15
POS_WEIGHT = 0.25
UNDO_WEIGHT = 1.5
LR = 0.12
L2 = 0.02
SCALE_T = 4.0
FLUSH_EVERY = 20


def _empty_counters():
    return {
        'total_commits': 0,
        'default_accept': 0,
        'active_pick_2_5': 0,
        'undo_reselect': 0,
        'unknown': 0,
        'orig_top1': 0,
        'm2_top1': 0,
        'm2_rescue': 0,
        'm2_hurt': 0,
        'in_page_non_top1': 0,
        'absent_earlier_pages': 0,
        'same_code_paging_absent': 0,
        'retyped_after_absent': 0,
        'paging_commits': 0,
        'extra_keys_sum': 0,
        'by_scenario': {
            'single_init': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
            'abbrev': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
            'mixed_py': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
            'full_zh': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
            'eng': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
            'unknown_sc': {'n': 0, 'orig': 0, 'm2': 0, 'rescue': 0, 'hurt': 0},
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


def extract_features(cands, ai_items, rime_page, code, syllable, context, memory, now, learning_on=True):
    """Build frozen 20-dim pre-learning features for visible candidates.

    Note: index 11 (binary has_mem) is intentionally zeroed based on offline attribution
    showing it was the primary driver of stale-memory r->w flips while continuous
    pers_f / pers_r already capture memory strength.
    """
    ai_map = {}
    ai_rank_map = {}
    for idx, it in enumerate(ai_items or ()):
        w = (it[0] if isinstance(it, (list, tuple)) else it).lstrip()
        p = float(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 and isinstance(it[1], (int, float)) else 0.0
        if w and w not in ai_map:
            ai_map[w] = p
            ai_rank_map[w] = idx
    rime_rank_map = {}
    for idx, w in enumerate(rime_page or ()):
        wl = w.lstrip()
        if wl and wl not in rime_rank_map:
            rime_rank_map[wl] = idx

    norm_code = (code or '').lower()
    is_single_init = 1.0 if len(norm_code) == 1 else 0.0
    is_abbrev = 1.0 if (2 <= len(norm_code) <= 4 and not syllable and norm_code.isalpha()) else 0.0
    eng_ctx = 1.0 if en_dict.is_english_context(context) else 0.0
    top_ai_p = max(ai_map.values()) if ai_map else 0.0
    low_ai_conf = 1.0 if (0.0 < top_ai_p < 0.15) else 0.0

    feats = []
    base_scores = []
    for idx, raw_w in enumerate(cands):
        w = raw_w.lstrip()
        base_scores.append(1.0 - BASE_GAP * idx)
        has_ai = 1.0 if w in ai_map else 0.0
        ai_p = ai_map.get(w, 0.0)
        ai_log_norm = (1.0 - math.log(max(ai_p, 1e-4)) / math.log(1e-4)) if has_ai else 0.0
        ai_r_inv = (1.0 / (ai_rank_map[w] + 1.0)) if has_ai else 0.0

        has_rime = 1.0 if w in rime_rank_map else 0.0
        rime_r = rime_rank_map.get(w, -1)
        rime_r_inv = (1.0 / (rime_r + 1.0)) if has_rime else 0.0
        rime_top1 = 1.0 if rime_r == 0 else 0.0

        is_ascii = 1.0 if (w.isascii() and any(ch.isalpha() for ch in w)) else 0.0
        if memory is not None and learning_on:
            pers_f, pers_r = memory.score(norm_code, w, context=context, now=now)
            ctx_m = memory.context_match(norm_code, w, context=context)
        else:
            pers_f, pers_r, ctx_m = 0.0, 0.0, 0.0
        wlen_norm = min(len(w), 6) / 6.0
        has_mem = 0.0  # intentionally disabled per offline feature attribution

        feats.append([
            has_ai, ai_log_norm, ai_r_inv,
            has_rime, rime_r_inv, rime_top1,
            is_ascii, pers_f, pers_r, ctx_m, wlen_norm, has_mem,
            is_single_init * ai_log_norm,
            is_single_init * rime_top1,
            is_single_init * pers_f,
            eng_ctx * is_ascii,
            eng_ctx * ai_log_norm,
            is_abbrev * pers_f,
            low_ai_conf * rime_top1,
            low_ai_conf * pers_f,
        ])
    return base_scores, feats, bool(eng_ctx)


class ShadowM2:
    """Online Linear-Delta with total-margin logistic update + per-step pairwise diff clamp."""

    def __init__(self, weights=None):
        if isinstance(weights, list) and len(weights) == FEAT_DIM:
            self.w = [float(x) for x in weights]
        else:
            self.w = [0.0] * FEAT_DIM

    def delta(self, phi):
        s = sum(wi * xi for wi, xi in zip(self.w, phi))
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


class ShadowEvaluator:
    """In-memory shadow evaluator attached to SuixieTextService."""

    def __init__(self, stats_path=None):
        self.stats_path = Path(stats_path) if stats_path is not None else STATS_FILE
        self.enabled = False
        self.model = ShadowM2()
        self.stats = _empty_counters()
        self._ver = 0
        self._comp_pages = []  # volatile RAM only; cleared on commit/cancel/disable
        self._last_commit = None  # volatile RAM only; for undo-reselect rollback
        self._dirty_commits = 0
        self._loaded = False

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        if not enabled:
            self.enabled = False
            self.abort_composition()
            self._last_commit = None
            return
        self.enabled = True
        if not self._loaded:
            self._load()

    def _load(self):
        self._loaded = True
        try:
            if not self.stats_path.exists():
                return
            data = json.loads(self.stats_path.read_text(encoding='utf8'))
            if isinstance(data, dict):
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
        if not self.enabled or self._dirty_commits <= 0:
            return
        payload = {
            'version': 1,
            'stats': self.stats,
            'm2_weights': [round(x, 6) for x in self.model.w],
        }
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=True, separators=(',', ':')), encoding='utf8')
            os.replace(tmp, self.stats_path)
            self._dirty_commits = 0
        except OSError:
            pass

    def clear_all(self):
        self.abort_composition()
        self._last_commit = None
        self.model = ShadowM2()
        self.stats = _empty_counters()
        self._dirty_commits = 0
        self._loaded = False
        try:
            self.stats_path.unlink(missing_ok=True)
        except OSError:
            pass

    def abort_composition(self):
        self._comp_pages.clear()

    def drop_undo_window(self):
        self._last_commit = None

    def record_page(self, code, displayed_words, ai_items, rime_page, syllable,
                    context, memory, now, eng_mode=False, is_paging=False):
        """Freeze visible page state and pre-learning features in volatile RAM."""
        if not self.enabled or not code or not displayed_words:
            return
        norm_code = code.lower().replace(' ', '').replace("'", '')
        if not norm_code:
            return
        words = [w.lstrip() for w in displayed_words if w]
        if not words:
            return
        base_scores, feats, eng_ctx = extract_features(
            words, ai_items, rime_page, norm_code, syllable, context, memory, now, learning_on=True
        )
        m2_idx = self.model.best_index(base_scores, feats)
        self._ver += 1
        snap = {
            'ver': self._ver,
            'code': norm_code,
            'scenario': _classify_scenario(code, norm_code, syllable, eng_mode, eng_ctx),
            'is_paging': bool(is_paging),
            'ai_arrived': bool(ai_items),
            'base_scores': base_scores,
            'feats': feats,
            'm2_top1_idx': m2_idx,
            '_words': words,  # volatile RAM only; wiped immediately on commit/abort
        }
        # Cap intra-composition history to prevent unbounded memory on weird long sequences
        if len(self._comp_pages) >= 32:
            self._comp_pages.pop(0)
        self._comp_pages.append(snap)

    def _rollback_last_commit(self):
        prev = self._last_commit
        if prev is None:
            return
        self.model.w = list(prev['prev_w'])
        # Revert numeric counters from the prior accidental commit
        for k, delta in prev['stat_deltas'].items():
            self.stats[k] = max(0, self.stats[k] - delta)
        sc = prev['scenario']
        for k, delta in prev['sc_deltas'].items():
            self.stats['by_scenario'][sc][k] = max(0, self.stats['by_scenario'][sc][k] - delta)

    def record_commit(self, committed_word, chosen_idx, commit_code, is_default_accept, is_undo=False):
        """Evaluate frozen page on commit, update shadow M2, and immediately discard candidate text."""
        pages = self._comp_pages
        self._comp_pages = []
        if not self.enabled or not committed_word or not pages:
            self._last_commit = None
            return

        target = committed_word.lstrip()
        norm_code = (commit_code or '').lower().replace(' ', '').replace("'", '')
        last_page = pages[-1]
        words = last_page['_words']

        # Align chosen index strictly to what the user saw on the final visible page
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

        # Intra-composition lookback: distinguish normal progressive typing (z -> zg -> zgg -> zggn -> zggnh)
        # from true absence (same-code paging miss, or full-initial abbrev already reached before extra letters).
        paging_steps = sum(1 for p in pages if p['is_paging'])
        last_code = last_page['code']
        zh_len = sum(1 for ch in target if '\u4e00' <= ch <= '\u9fff')
        same_code_absent = any(p['code'] == last_code and target not in p['_words'] for p in pages[:-1])
        retyped_after_absent = bool(
            zh_len >= 2 and any(
                len(p['code']) >= zh_len and len(last_code) > len(p['code']) and target not in p['_words']
                for p in pages[:-1]
            )
        )
        absent_earlier = same_code_absent or retyped_after_absent
        # Extra keys counts paging presses + non-top1 selection only (not progressive typing letters).
        extra_keys = paging_steps + (1 if chosen_idx > 0 else 0)

        # Roll back prior positive feedback if this is a same-code undo-reselect
        rolled_back_wrong_idx = None
        if is_undo and self._last_commit is not None and self._last_commit['code'] == norm_code:
            wrong_word = self._last_commit.get('_word')
            self._rollback_last_commit()
            if wrong_word and wrong_word in words and wrong_word != target:
                rolled_back_wrong_idx = words.index(wrong_word)

        orig_hit = (chosen_idx == 0)
        m2_hit = (last_page['m2_top1_idx'] == chosen_idx)
        rescue = (not orig_hit) and m2_hit
        hurt = orig_hit and (not m2_hit)
        sc = last_page['scenario']

        stat_deltas = {
            'total_commits': 1,
            'orig_top1': int(orig_hit),
            'm2_top1': int(m2_hit),
            'm2_rescue': int(rescue),
            'm2_hurt': int(hurt),
            'in_page_non_top1': int(chosen_idx > 0),
            'absent_earlier_pages': int(absent_earlier),
            'same_code_paging_absent': int(same_code_absent),
            'retyped_after_absent': int(retyped_after_absent),
            'paging_commits': int(paging_steps > 0),
            'extra_keys_sum': extra_keys,
        }
        if is_undo:
            stat_deltas['undo_reselect'] = 1
        elif is_default_accept and chosen_idx == 0:
            stat_deltas['default_accept'] = 1
        elif chosen_idx > 0:
            stat_deltas['active_pick_2_5'] = 1
        else:
            stat_deltas['default_accept'] = 1

        sc_deltas = {
            'n': 1,
            'orig': int(orig_hit),
            'm2': int(m2_hit),
            'rescue': int(rescue),
            'hurt': int(hurt),
        }

        for k, d in stat_deltas.items():
            self.stats[k] += d
        for k, d in sc_deltas.items():
            self.stats['by_scenario'][sc][k] += d

        prev_w = list(self.model.w)
        feats = last_page['feats']
        bscores = last_page['base_scores']

        # Update shadow M2 using ONLY frozen pre-learning features of visible candidates
        if is_undo and rolled_back_wrong_idx is not None:
            self.model.update(feats[chosen_idx], feats[rolled_back_wrong_idx],
                              UNDO_WEIGHT, bscores[chosen_idx], bscores[rolled_back_wrong_idx])
        elif chosen_idx > 0:
            neg_idx = last_page['m2_top1_idx'] if last_page['m2_top1_idx'] != chosen_idx else 0
            w = UNDO_WEIGHT if is_undo else 1.0
            self.model.update(feats[chosen_idx], feats[neg_idx], w, bscores[chosen_idx], bscores[neg_idx])
        elif len(words) >= 2:
            # Default accept of top-1: weak positive reinforcement against runner-up
            runner = 1 if last_page['m2_top1_idx'] == 0 else last_page['m2_top1_idx']
            self.model.update(feats[0], feats[runner], POS_WEIGHT, bscores[0], bscores[runner])

        self._last_commit = {
            'code': norm_code,
            '_word': target,  # volatile RAM only; cleared on next non-undo key / disable / deactivate
            'prev_w': prev_w,
            'scenario': sc,
            'stat_deltas': stat_deltas,
            'sc_deltas': sc_deltas,
        }
        self._dirty_commits += 1
        if self._dirty_commits >= FLUSH_EVERY:
            self.flush()
