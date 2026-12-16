r"""Public reproducible benchmark for Standalone Learned Rankers (Linear vs Tiny MLP) on Raw Union pools.

Answers Codex's key architectural questions without any private user data:
  1. Raw Union selection (NO rerank.py pre-filtering): Orig rerank.py vs Standalone Linear vs
     Standalone Tiny MLP (D->24->1) all select Top-5 & Top-1 directly from the exact same
     pre-scoring raw candidate union (Rime + filtered AI + en_dict + proper + memory + single_defaults).
  2. Order & tie-break invariance: tests original, randomly shuffled, and reversed input order
     with Orig-independent tie-breaking (lexicographic word), plus an All-Zero score baseline.
  3. English feature ablation: 20-dim base raw features vs 24-dim (+ in_en_dict, is_proper,
     unsegmented*is_ascii, unsegmented*in_en_dict).
  4. Training boundary isolation: full-pinyin and abbrev tracks use independent PersonalMemory
     instances; reports both Frozen-Memory (zero memory) and Step-by-Step Memory results.
  5. Statistical rigor: per-bucket denominators, Orig->Model and Linear->MLP flip counts
     (w->r / r->w), 5 seeds with median seed specified, and sentence-level paired bootstrap 95% CI.
  6. 32-bit PIME pure-Python end-to-end latency probe (feature extraction + forward + sort)
     and parity check against numpy training outputs.

Usage:
  # 1. Public synthetic fixture (works for anyone with 2B model + 32-bit PIME Rime):
  python -B -X utf8 tests/bench_learned_ranker.py --mode public

  # 2. Pure-Python 32-bit PIME latency + parity check (runs in 32-bit PIME Python, no numpy):
  & 'C:\Program Files (x86)\PIME\python\python3\python.exe' -B -X utf8 tests/bench_learned_ranker.py --mode latency

  # 3. Local prepared JSON evaluation (privacy-safe: prints aggregate stats only, deletes temp JSON):
  python -B -X utf8 tests/bench_learned_ranker.py --mode local --prepared <path_to_tmp_json>
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _paths
_paths.setup()

from input_methods.suixie import en_dict, rerank

FEAT_DIM_20 = 20
FEAT_DIM_24 = 24
HIDDEN_DIM = 24

# Public synthetic train/test sentences (zero private user data).
# Covers single-initial d (的/都/do), 的 vs 的一个, CN<->EN switching, 2-4 char abbrev, and full pinyin.
PUBLIC_TRAIN_SENTENCES = [
    '我觉得这个方案的效果非常不错',
    '我们大家都觉得今天天气很好',
    '这是我昨天刚买的新电脑',
    '这是我昨天刚买的一个新键盘',
    '他们几个人都很喜欢人工智能技术',
    '我觉得今天大家都可以早点休息',
    '这个功能在实际使用中非常稳定',
    '深度学习模型在本地运行速度很快',
    '这个接口用 Python 调用起来很方便',
    '我在 GitHub 上看到了一个开源项目',
    '请把配置文件放到系统的默认目录里',
    '明天上午我们需要讨论一下项目进度',
    '现在很多开发者都在研究本地大模型',
    '这个问题的原因其实非常明显',
    '我们需要先完成单元测试再提交代码',
    '今天下午的会议主要是评审系统架构',
    '用 Linux 系统做开发效率确实很高',
    '我经常用 VSCode 编写和调试脚本',
    '这个工具可以自动整理所有历史记录',
    '如果内存不够可以适当减小批次大小',
    'I want to do some testing today',
    'Please do not change the default config',
    'We should use Python for this script',
    'The model runs fast on local GPU',
]

PUBLIC_TEST_SENTENCES = [
    '我觉得这个模型的准确率提升很明显',
    '我们大家都希望输入法越来越顺手',
    '这是我昨天刚买的一本技术书籍',
    '他们几个人都对深度学习很感兴趣',
    '这个功能在本地测试中表现非常稳定',
    '用 Python 写一个自动化脚本非常简单',
    '这个 GitHub 仓库的文档写得很清楚',
    '明天上午大家一起评审最新的测试报告',
    '人工智能工具已经改变了我们的工作方式',
    '现在系统的响应速度比以前快了很多',
    'I want to do a quick benchmark now',
    'You can use Linux to run this tool',
]


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))]


def build_raw_union(ai_items, rime_page, code, syllable, context, memory, learning_on, preedit, count=5):
    """Build the exact pre-scoring raw candidate union using the same source eligibility as rerank.py.

    Returns (union_cands, meta_dict) with NO rerank.py scoring or rerank.py ordering applied.
    """
    norm_code = (code or '').lower().replace('ü', 'v').replace('ve', 'ue')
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
        'filtered_ai': filtered_ai,
    }
    return cands, meta


def extract_raw_features_py(cands, ai_items, rime_page, code, syllable, ctx, mem, now, n_syl,
                            meta=None, dim=FEAT_DIM_24, learning_on=True):
    """Pure-Python raw source feature extractor (32-bit PIME compatible, zero numpy dependency).

    20-dim base raw features + 4-dim English/segmentation candidate & interaction features:
      [20] in_en_dict
      [21] is_proper
      [22] unsegmented * is_ascii
      [23] unsegmented * in_en_dict
    """
    ai_map = {}
    ai_rank = {}
    for idx, it in enumerate(ai_items or ()):
        w = (it[0] if isinstance(it, (list, tuple)) else it).lstrip()
        p = float(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 else 0.0
        if w and w not in ai_map:
            ai_map[w] = p
            ai_rank[w] = idx
    rime_rank = {}
    for idx, w in enumerate(rime_page or ()):
        wl = w.lstrip()
        if wl and wl not in rime_rank:
            rime_rank[wl] = idx

    if meta is None:
        norm_code = (code or '').lower()
        eng_ctx_b = en_dict.is_english_context(ctx)
        unseg_b = rerank.is_rime_unsegmented(code)
        is_syl_b = bool(syllable)
        dict_set = set()
        proper_set = set()
    else:
        norm_code = meta['norm_code']
        eng_ctx_b = meta['eng_ctx']
        unseg_b = meta['unsegmented']
        is_syl_b = meta['is_syllable']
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

    rows = []
    for raw_w in cands:
        w = raw_w.lstrip()
        has_ai = 1.0 if w in ai_map else 0.0
        ai_p = ai_map.get(w, 0.0)
        ai_log = (1.0 - math.log(max(ai_p, 1e-4)) / math.log(1e-4)) if has_ai else 0.0
        ai_rinv = (1.0 / (ai_rank[w] + 1.0)) if has_ai else 0.0

        has_rime = 1.0 if w in rime_rank else 0.0
        rr = rime_rank.get(w, -1)
        rime_rinv = (1.0 / (rr + 1.0)) if has_rime else 0.0
        rime_top1 = 1.0 if rr == 0 else 0.0

        is_ascii = 1.0 if (w.isascii() and any(ch.isalpha() for ch in w)) else 0.0
        if learning_on and mem is not None:
            pf, pr = mem.score(norm_code, w, context=ctx, now=now)
            cm = mem.context_match(norm_code, w, context=ctx)
        else:
            pf, pr, cm = 0.0, 0.0, 0.0
        wlen = min(len(w), 6) / 6.0
        zh_len = sum(1 for ch in w if '\u4e00' <= ch <= '\u9fff')
        full_match = 1.0 if (is_ascii > 0.5 or n_syl <= 1 or zh_len >= n_syl) else 0.0

        row = [
            has_ai, ai_log, ai_rinv,
            has_rime, rime_rinv, rime_top1,
            is_ascii, pf, pr, cm, wlen, full_match,
            is_single, is_abbrev, eng_ctx, low_ai,
            is_syl_f, code_len_norm,
            is_single * ai_log, eng_ctx * is_ascii,
        ]
        if dim >= FEAT_DIM_24:
            wl = w.lower()
            in_dict = 1.0 if (wl in dict_set or wl in proper_set) else 0.0
            is_prop = 1.0 if (wl in proper_set) else 0.0
            row.extend([
                in_dict,
                is_prop,
                unseg * is_ascii,
                unseg * in_dict,
            ])
        rows.append(row)
    return rows


def score_linear_py(rows, w):
    return [sum(wi * xi for wi, xi in zip(w, row)) for row in rows]


def score_mlp_py(rows, W1, b1, w2, b2):
    """Pure-Python Tiny MLP forward pass (D -> H -> 1 with tanh), 32-bit PIME compatible."""
    h_dim = len(b1)
    out = []
    for row in rows:
        s = b2
        for j in range(h_dim):
            z = b1[j]
            for i, xi in enumerate(row):
                z += xi * W1[i][j]
            s += math.tanh(z) * w2[j]
        out.append(s)
    return out


def rank_top_k_independent(cands, scores, k=5):
    """Rank candidates by descending score with Orig-independent tie-breaking (lexicographic word)."""
    indexed = [(-round(float(sc), 9), w, idx) for idx, (w, sc) in enumerate(zip(cands, scores))]
    indexed.sort(key=lambda x: (x[0], x[1]))
    top = indexed[:k]
    has_tie_top1 = (len(indexed) >= 2 and indexed[0][0] == indexed[1][0])
    return [x[1] for x in top], has_tie_top1


def run_latency_probe():
    """Measure pure-Python 32-bit PIME end-to-end page latency (extract + score + sort) and parity."""
    rng = random.Random(42)
    mem = rerank.PersonalMemory()
    mem.record('mx', '模型', '训练本地大', now=990.0)
    mem.record('pyth', 'Python', '这个脚本用', now=995.0)
    cases = [
        ('mx', 'm x', False, 2, '训练本地大', ['明显', '模型', '冒险', '梦想', '明星'], [['模型', 0.31], ['明显', 0.12], ['明星', 0.04]]),
        ('d', 'd', False, 1, '我们大家', ['的', '到', '大', '地', '但'], [['都', 0.28], ['的', 0.15], ['大', 0.03]]),
        ('pyth', 'pyth', False, 1, '这个脚本用', ['配音图画'], [['Python', 0.42], ['pyth', 0.05]]),
        ('zggn', 'z g g n', False, 4, '我觉得', ['这个功能', '中国姑娘', '整个概念', '这个概念', '主管功能'], [['这个功能', 0.35], ['这个概念', 0.11]]),
    ]
    w_lin = [rng.uniform(-0.5, 0.5) for _ in range(FEAT_DIM_24)]
    W1 = [[rng.uniform(-0.3, 0.3) for _ in range(HIDDEN_DIM)] for _ in range(FEAT_DIM_24)]
    b1 = [rng.uniform(-0.1, 0.1) for _ in range(HIDDEN_DIM)]
    w2 = [rng.uniform(-0.3, 0.3) for _ in range(HIDDEN_DIM)]
    b2 = 0.0

    # Warmup
    for code, pre, syl, nsyl, ctx, rp, ai in cases:
        u, meta = build_raw_union(ai, rp, code, syl, ctx, mem, True, pre, count=5)
        rows = extract_raw_features_py(u, ai, rp, code, syl, ctx, mem, 1000.0, nsyl, meta=meta, dim=FEAT_DIM_24)
        score_linear_py(rows, w_lin)
        score_mlp_py(rows, W1, b1, w2, b2)

    lin_ms, mlp_ms, orig_ms = [], [], []
    N_ITERS = 400
    for it in range(N_ITERS):
        code, pre, syl, nsyl, ctx, rp, ai = cases[it % len(cases)]
        t0 = time.perf_counter()
        rerank.rerank(ai, rp, code=code, syllable=syl, count=5, context=ctx, memory=mem, learning_on=True, now=1000.0, dynamic=True, preedit=pre)
        orig_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        u, meta = build_raw_union(ai, rp, code, syl, ctx, mem, True, pre, count=5)
        rows = extract_raw_features_py(u, ai, rp, code, syl, ctx, mem, 1000.0, nsyl, meta=meta, dim=FEAT_DIM_24)
        sc = score_linear_py(rows, w_lin)
        rank_top_k_independent(u, sc, k=5)
        lin_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        u, meta = build_raw_union(ai, rp, code, syl, ctx, mem, True, pre, count=5)
        rows = extract_raw_features_py(u, ai, rp, code, syl, ctx, mem, 1000.0, nsyl, meta=meta, dim=FEAT_DIM_24)
        sc = score_mlp_py(rows, W1, b1, w2, b2)
        rank_top_k_independent(u, sc, k=5)
        mlp_ms.append((time.perf_counter() - t0) * 1000.0)

    import struct
    bits = struct.calcsize('P') * 8
    print(f'=== Pure-Python End-to-End Page Latency ({bits}-bit Python, N={N_ITERS} pages) ===')
    print(f'  Orig rerank.py          : P50={pct(orig_ms, 50):.3f}ms  P95={pct(orig_ms, 95):.3f}ms')
    print(f'  Union+Feat+Linear+Sort  : P50={pct(lin_ms, 50):.3f}ms  P95={pct(lin_ms, 95):.3f}ms')
    print(f'  Union+Feat+MLP24+Sort   : P50={pct(mlp_ms, 50):.3f}ms  P95={pct(mlp_ms, 95):.3f}ms')


def _segment_sentences(sents, vocab, char_py, max_steps=10000):
    steps = []
    for sid, sent in enumerate(sents):
        i, n = 0, len(sent)
        while i < n:
            ch = sent[i]
            if '\u4e00' <= ch <= '\u9fff':
                matched = None
                for L in (4, 3, 2):
                    if i + L <= n:
                        sub = sent[i:i + L]
                        if all('\u4e00' <= c <= '\u9fff' for c in sub) and sub in vocab:
                            matched = sub
                            break
                if matched is None:
                    matched = ch
                ctx = sent[:i]
                if len(ctx) >= 2:
                    fp, ap = [], []
                    ok = True
                    for c in matched:
                        pys = char_py.get(c)
                        if not pys:
                            ok = False
                            break
                        py = sorted(pys)[0]
                        fp.append(py)
                        ap.append(py[0])
                    if ok:
                        steps.append({
                            'sid': sid, 'kind': 'zh', 'wlen': len(matched),
                            'ctx': ctx, 'target': matched,
                            'full': ''.join(fp), 'abbr': ''.join(ap),
                        })
                i += len(matched)
            elif ch.isascii() and ch.isalpha():
                j = i + 1
                while j < n and sent[j].isascii() and sent[j].isalpha():
                    j += 1
                word = sent[i:j]
                ctx = sent[:i]
                if len(ctx) >= 2 and 2 <= len(word) <= 16:
                    low = word.lower()
                    steps.append({
                        'sid': sid, 'kind': 'en', 'wlen': len(word),
                        'ctx': ctx, 'target': word,
                        'full': low, 'abbr': low[:min(3, len(low))],
                    })
                i = j
            else:
                i += 1
            if len(steps) >= max_steps:
                return steps
    return steps


def _run_full_eval(train_steps, test_steps, rime_pages, rime_preedits, rime_nsyl, label):
    import numpy as np
    import native_predict as npred
    from initial_index import InitialIndex

    class StandaloneLinearNP:
        def __init__(self, dim):
            self.dim = dim
            self.w = np.zeros(dim, dtype=np.float32)

        def score(self, X):
            return X @ self.w

        def fit(self, samples, epochs=45, lr=0.15, l2=1e-3, seed=0):
            rng = np.random.default_rng(seed)
            valid = [(X, t) for X, t in samples if t >= 0 and len(X) >= 2]
            for ep in range(epochs):
                order = rng.permutation(len(valid))
                cur_lr = lr / (1.0 + 0.05 * ep)
                for idx in order:
                    X, t = valid[idx]
                    logits = X @ self.w
                    logits = logits - logits.max()
                    ex = np.exp(logits)
                    probs = ex / ex.sum()
                    probs[t] -= 1.0
                    grad = X.T @ probs + l2 * self.w
                    self.w -= cur_lr * np.clip(grad, -2.0, 2.0)

    class StandaloneMLPNP:
        def __init__(self, dim, hidden=HIDDEN_DIM, seed=0):
            self.dim = dim
            self.hidden = hidden
            rng = np.random.default_rng(seed)
            self.W1 = (rng.standard_normal((dim, hidden)) * 0.15).astype(np.float32)
            self.b1 = np.zeros(hidden, dtype=np.float32)
            self.w2 = np.zeros(hidden, dtype=np.float32)
            self.b2 = np.float32(0.0)

        def score(self, X):
            h = np.tanh(X @ self.W1 + self.b1)
            return h @ self.w2 + self.b2

        def fit(self, samples, epochs=55, lr=0.05, l2=2e-3, seed=0):
            rng = np.random.default_rng(seed)
            valid = [(X, t) for X, t in samples if t >= 0 and len(X) >= 2]
            for ep in range(epochs):
                order = rng.permutation(len(valid))
                cur_lr = lr / (1.0 + 0.04 * ep)
                for idx in order:
                    X, t = valid[idx]
                    z1 = X @ self.W1 + self.b1
                    h = np.tanh(z1)
                    logits = h @ self.w2 + self.b2
                    logits = logits - logits.max()
                    ex = np.exp(logits)
                    probs = ex / ex.sum()
                    probs[t] -= 1.0
                    g_w2 = h.T @ probs + l2 * self.w2
                    g_h = np.outer(probs, self.w2)
                    g_z1 = g_h * (1.0 - h * h)
                    g_W1 = X.T @ g_z1 + l2 * self.W1
                    g_b1 = g_z1.sum(axis=0)
                    self.w2 -= cur_lr * np.clip(g_w2, -1.5, 1.5)
                    self.W1 -= cur_lr * np.clip(g_W1, -1.5, 1.5)
                    self.b1 -= cur_lr * np.clip(g_b1, -1.5, 1.5)

    t0 = time.perf_counter()
    pred = npred.Predictor(model=2)
    npred.bind('set_embeddings', None, npred.P, npred.B)(pred.ctx, False)
    idx_obj = InitialIndex(pred)

    all_ctxs = sorted({st['ctx'] for st in train_steps + test_steps})
    dist_cache = {}
    for ctx in all_ctxs:
        pred.reset()
        pred.distribution = None
        pred.capture_distribution = True
        pred.predict(ctx)
        w, tot = pred.distribution
        dist_cache[ctx] = (w.copy(), float(tot))
    print(f'[{label}] 2B Vulkan precomputed {len(all_ctxs)} unique contexts in {time.perf_counter() - t0:.1f}s (emb=False, zero LoRA)')

    def _eq(a, b, kind):
        return a.lower() == b.lower() if kind == 'en' else a == b

    def _collect(steps, dim, use_memory, t_base):
        """Collect Raw Union samples for both full & abbr with STRICTLY independent PersonalMemory."""
        out = {'full': [], 'abbr': []}
        for mode_tag in ('full', 'abbr'):
            mem = rerank.PersonalMemory()
            for i, st in enumerate(steps):
                code = st[mode_tag]
                if not code:
                    continue
                ctx = st['ctx']
                tgt = st['target']
                kind = st['kind']
                page = rime_pages.get(code, [])[:5]
                pre = rime_preedits.get(code, code)
                n_syl = rime_nsyl.get(code, 1)
                weights, total = dist_cache[ctx]
                raw_ai = idx_obj.spelling(code, weights, total, 5, 2)
                ai_items = [[w, float(p)] for w, p in raw_ai]
                syl = (code in idx_obj.syllables)
                now = t_base + i * 5.0

                # 1. Orig rerank.py (production 800-line rules)
                orig_raw = rerank.rerank(
                    ai_items, page, code=code, syllable=syl, count=5,
                    context=ctx, memory=mem, learning_on=use_memory, now=now,
                    dynamic=True, preedit=pre, rules=None,
                )
                orig_top5 = []
                seen_o = set()
                for item in orig_raw:
                    w = item[0].lstrip() if isinstance(item, list) else item.lstrip()
                    if w and w not in seen_o:
                        seen_o.add(w)
                        orig_top5.append(w)
                orig_top5 = orig_top5[:5]
                orig_t5 = any(_eq(w, tgt, kind) for w in orig_top5)
                orig_t1 = bool(orig_top5 and _eq(orig_top5[0], tgt, kind))

                # 2. Pre-scoring Raw Union (NO rerank.py scoring or filtering)
                u_cands, meta = build_raw_union(
                    ai_items, page, code, syl, ctx, mem, use_memory, pre, count=5
                )
                rows = extract_raw_features_py(
                    u_cands, ai_items, page, code, syl, ctx, mem, now, n_syl,
                    meta=meta, dim=dim, learning_on=use_memory,
                )
                X = np.array(rows, dtype=np.float32) if rows else np.zeros((0, dim), dtype=np.float32)
                u_tidx = next((idx for idx, w in enumerate(u_cands) if _eq(w, tgt, kind)), -1)

                bk = 'en' if kind == 'en' else ('1c' if st['wlen'] == 1 else ('2c' if st['wlen'] == 2 else '34c'))
                out[mode_tag].append({
                    'sid': st.get('sid', i),
                    'kind': kind,
                    'bk': bk,
                    'tgt': tgt,
                    'u_cands': u_cands,
                    'X': X,
                    'u_tidx': u_tidx,
                    'orig_t5': orig_t5,
                    'orig_t1': orig_t1,
                })
                # Step-by-step memory update ONLY if target was visible in Orig top-5 (consistent across models)
                if use_memory and orig_t5:
                    hit_w = next(w for w in orig_top5 if _eq(w, tgt, kind))
                    mem.record(code, hit_w, ctx, now=now + 0.2)
        return out

    def _eval_model(records, score_fn, perm_mode='orig'):
        rng = random.Random(12345)
        t1_list, t5_list, tie_list = [], [], []
        for rec in records:
            cands = rec['u_cands']
            X = rec['X']
            if not cands:
                t1_list.append(False)
                t5_list.append(False)
                tie_list.append(False)
                continue
            order = list(range(len(cands)))
            if perm_mode == 'shuffle':
                rng.shuffle(order)
            elif perm_mode == 'reverse':
                order.reverse()
            p_cands = [cands[j] for j in order]
            p_X = X[order]
            scores = score_fn(p_X)
            top5, tie1 = rank_top_k_independent(p_cands, scores, k=5)
            t1_list.append(bool(top5 and _eq(top5[0], rec['tgt'], rec['kind'])))
            t5_list.append(any(_eq(w, rec['tgt'], rec['kind']) for w in top5))
            tie_list.append(tie1)
        return t1_list, t5_list, tie_list

    def _bootstrap_ci(records, base_hits, new_hits, n_boot=1000):
        # Sentence-level paired bootstrap on net gain (new - base)
        by_sid = {}
        for rec, b, n in zip(records, base_hits, new_hits):
            by_sid[rec['sid']] = by_sid.get(rec['sid'], 0) + (int(n) - int(b))
        sids = list(by_sid.keys())
        if not sids:
            return (0, 0)
        rng = random.Random(2026)
        diffs = []
        k = len(sids)
        for _ in range(n_boot):
            diffs.append(sum(by_sid[sids[rng.randrange(k)]] for _ in range(k)))
        diffs.sort()
        return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]

    def _summarize(tag, records, base_t1, new_t1, new_t5):
        n = len(records)
        u_rec = sum(1 for r in records if r['u_tidx'] >= 0)
        b_cnt = sum(base_t1)
        n_cnt = sum(new_t1)
        t5_cnt = sum(new_t5)
        w2r = sum(1 for b, m in zip(base_t1, new_t1) if (not b) and m)
        r2w = sum(1 for b, m in zip(base_t1, new_t1) if b and (not m))
        ci_lo, ci_hi = _bootstrap_ci(records, base_t1, new_t1)
        print(f'  {tag:24s} | Top1={n_cnt:3d}/{n} ({n_cnt/max(1,n)*100:5.1f}%) | Top5={t5_cnt:3d}/{n} ({t5_cnt/max(1,n)*100:5.1f}%) '
              f'| vsBase: +{w2r}/-{r2w} Net={w2r-r2w:+d} (95%CI [{ci_lo:+d},{ci_hi:+d}])')
        # Per-bucket breakdown with denominators and flips
        parts = []
        for bk in ('1c', '2c', '34c', 'en'):
            idxs = [i for i, r in enumerate(records) if r['bk'] == bk]
            if not idxs:
                continue
            bn = len(idxs)
            bh = sum(new_t1[i] for i in idxs)
            bw2r = sum(1 for i in idxs if (not base_t1[i]) and new_t1[i])
            br2w = sum(1 for i in idxs if base_t1[i] and (not new_t1[i]))
            parts.append(f'{bk}:{bh}/{bn}({bh/bn*100:.0f}%,+{bw2r}/-{br2w})')
        print(f'    buckets: ' + '  '.join(parts))

    for mem_label, use_mem in [('FrozenMem(NoMem)', False), ('StepMem(Isolated)', True)]:
        print(f'\n================ {label} | {mem_label} ================')
        for dim in (FEAT_DIM_20, FEAT_DIM_24):
            tr = _collect(train_steps, dim=dim, use_memory=use_mem, t_base=1000.0)
            te = _collect(test_steps, dim=dim, use_memory=use_mem, t_base=50000.0)
            train_pairs = [(r['X'], r['u_tidx']) for r in tr['full'] + tr['abbr']]
            tr_valid = sum(1 for _, t in train_pairs if t >= 0)
            tr_absent = len(train_pairs) - tr_valid

            lin = StandaloneLinearNP(dim)
            lin.fit(train_pairs, seed=0)

            mlps = []
            for s in range(5):
                m = StandaloneMLPNP(dim, hidden=HIDDEN_DIM, seed=s)
                m.fit(train_pairs, seed=s)
                mlps.append(m)

            # Parity check on first non-empty test sample (numpy vs pure-Python)
            if dim == FEAT_DIM_24 and not use_mem:
                for rec in te['full']:
                    if len(rec['X']) >= 2:
                        np_s = mlps[0].score(rec['X'])
                        py_s = score_mlp_py(rec['X'].tolist(), mlps[0].W1.tolist(), mlps[0].b1.tolist(), mlps[0].w2.tolist(), float(mlps[0].b2))
                        max_diff = max(abs(float(a) - float(b)) for a, b in zip(np_s, py_s))
                        print(f'  [Parity] numpy vs pure-Python MLP24 max_abs_diff = {max_diff:.2e}')
                        break

            print(f'\n--- Feature Dim = {dim} (Train valid={tr_valid}, absent_skipped={tr_absent}) ---')
            for mode_tag in ('full', 'abbr'):
                recs = te[mode_tag]
                n = len(recs)
                u_rec = sum(1 for r in recs if r['u_tidx'] >= 0)
                orig_t1 = [r['orig_t1'] for r in recs]
                orig_t5 = [r['orig_t5'] for r in recs]
                print(f' [{mode_tag.upper()}] N={n}, RawUnionRecall={u_rec}/{n} ({u_rec/max(1,n)*100:.1f}%), Absent={n-u_rec}')
                print(f'  {"Orig (800-line rerank)":24s} | Top1={sum(orig_t1):3d}/{n} ({sum(orig_t1)/max(1,n)*100:5.1f}%) '
                      f'| Top5={sum(orig_t5):3d}/{n} ({sum(orig_t5)/max(1,n)*100:5.1f}%)')
                # Orig bucket summary
                ob_parts = []
                for bk in ('1c', '2c', '34c', 'en'):
                    idxs = [i for i, r in enumerate(recs) if r['bk'] == bk]
                    if idxs:
                        oh = sum(orig_t1[i] for i in idxs)
                        ob_parts.append(f'{bk}:{oh}/{len(idxs)}({oh/len(idxs)*100:.0f}%)')
                print(f'    buckets: ' + '  '.join(ob_parts))

                lin_t1, lin_t5, _ = _eval_model(recs, lin.score, 'orig')
                _summarize(f'Linear({dim}d) vs Orig', recs, orig_t1, lin_t1, lin_t5)

                seed_scores = []
                seed_res = []
                for s, m in enumerate(mlps):
                    mt1, mt5, _ = _eval_model(recs, m.score, 'orig')
                    seed_scores.append((sum(mt1), s))
                    seed_res.append((mt1, mt5))
                seed_scores_sorted = sorted(seed_scores)
                med_seed = seed_scores_sorted[2][1]
                med_t1, med_t5 = seed_res[med_seed]
                print(f'  MLP({dim}d->24->1) 5 seeds Top1 = {[x[0] for x in seed_scores]} (median seed={med_seed})')
                _summarize(f'MLP(s={med_seed}) vs Orig', recs, orig_t1, med_t1, med_t5)
                _summarize(f'MLP(s={med_seed}) vs Linear', recs, lin_t1, med_t1, med_t5)

                # Order invariance & All-Zero check (only once for 24d)
                if dim == FEAT_DIM_24:
                    z_t1, z_t5, z_tie = _eval_model(recs, lambda X: np.zeros(len(X), dtype=np.float32), 'orig')
                    sh_t1, _, _ = _eval_model(recs, mlps[med_seed].score, 'shuffle')
                    rv_t1, _, _ = _eval_model(recs, mlps[med_seed].score, 'reverse')
                    diff_sh = sum(1 for a, b in zip(med_t1, sh_t1) if a != b)
                    diff_rv = sum(1 for a, b in zip(med_t1, rv_t1) if a != b)
                    print(f'  [Order/Zero Check] AllZero Top1={sum(z_t1)}/{n} (Top1-tie={sum(z_tie)}/{n}) '
                          f'| MLP shuffle_diff={diff_sh}/{n}, reverse_diff={diff_rv}/{n}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['public', 'local', 'latency'], default='public')
    ap.add_argument('--prepared', type=str, default='')
    args = ap.parse_args()

    if args.mode == 'latency':
        run_latency_probe()
        return

    if args.mode == 'local':
        p = Path(args.prepared)
        try:
            blob = json.loads(p.read_text(encoding='utf8'))
            _run_full_eval(
                blob['train_steps'], blob['test_steps'],
                blob['rime_pages'], blob['rime_preedits'], blob['rime_nsyl'],
                label='LOCAL-CHRONO',
            )
        finally:
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        return

    # Public synthetic fixture mode
    from input_methods.suixie import habits, rime_engine
    vocab = habits.vocabulary()
    char_py = rerank._char_pinyins()
    train_steps = _segment_sentences(PUBLIC_TRAIN_SENTENCES, vocab, char_py)
    test_steps = _segment_sentences(PUBLIC_TEST_SENTENCES, vocab, char_py)

    unique_codes = sorted({st['full'] for st in train_steps + test_steps} | {st['abbr'] for st in train_steps + test_steps})
    eng = rime_engine.session(ephemeral=True)
    rime_pages, rime_preedits, rime_nsyl = {}, {}, {}
    try:
        for code in unique_codes:
            eng.step('clear', mode=2, count=5, learning=False)
            cands, pre = [], ''
            for ch in code:
                if 'a' <= ch <= 'z':
                    _, pre, cands = eng.step(ord(ch), mode=2, count=5, learning=False)
            rime_pages[code] = cands[:5]
            rime_preedits[code] = pre or code
            rime_nsyl[code] = len(pre.replace("'", ' ').split()) if pre else 0
    finally:
        eng.close()

    _run_full_eval(train_steps, test_steps, rime_pages, rime_preedits, rime_nsyl, label='PUBLIC-SYNTH')


if __name__ == '__main__':
    main()
