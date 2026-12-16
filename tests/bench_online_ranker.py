"""Phase 1 offline benchmark: Rule baseline vs Online Linear-Delta vs Online MLP-Delta.

Implements Codex & Antigravity's evaluation protocol:
  1. Separates candidate-pool recall from ranking accuracy (Top-1, Top-5, ExtraKeys/100, P50/P95 ms).
  2. Freezes pre-learning candidate features before any memory/model update (no data leakage).
  3. Includes explicit page×candidate interaction features so page-constant flags do not cancel out
     in linear pairwise differences.
  4. Compares:
     - Rule Baseline (current rerank.py)
     - Base + Linear-Delta (zero-init, L2 anchored, clamped delta)
     - Base + MLP-Delta (20->16->1, small random hidden + zero-init output, 5 seeds)
     - Rule-Stripped (ctx_bonus/low_conf/top5_guard OFF) + Linear-Delta / MLP-Delta
  5. Evaluates across:
     - Suite A: 63-case paired ablation set (chronological predict-then-learn)
     - Suite B: 108-case AI-competing context stress set
     - Suite C: 80-step mixed chronological stream (with noise/misclicks + regression guards)
"""
import math
import random
import statistics
import time

import _paths
_paths.setup()
from input_methods.suixie import en_dict, rerank
import bench_rerank_ablation as bra
import test_context_correction as tcc

FEAT_DIM = 20
DELTA_CLAMP = 0.35


def _extract_page_candidates(ai_items, rime_page, code, syllable, context, memory, learning_on, now, preedit, rules=None):
    """Run rerank.rerank to get candidate list and base ordering, plus frozen per-candidate features."""
    # Get ordered candidates from rerank.py (uses exact production candidate pool & base order)
    raw_out = rerank.rerank(
        ai_items, rime_page, code=code, syllable=syllable, count=8,
        context=context, memory=memory, learning_on=learning_on, now=now,
        dynamic=True, preedit=preedit, rules=rules,
    )
    cands = []
    seen = set()
    for item in raw_out:
        w = item[0].lstrip() if isinstance(item, list) else item.lstrip()
        if w and w not in seen:
            seen.add(w)
            cands.append(w)

    # Also ensure any remaining Rime/AI candidates up to 8 are visible for fair recall accounting
    ai_map = {}
    ai_rank_map = {}
    for idx, it in enumerate(ai_items or ()):
        w = (it[0] if isinstance(it, (list, tuple)) else it).lstrip()
        p = float(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 else 0.0
        if w and w not in ai_map:
            ai_map[w] = p
            ai_rank_map[w] = idx
    rime_rank_map = {}
    for idx, w in enumerate(rime_page or ()):
        wl = w.lstrip()
        if wl and wl not in rime_rank_map:
            rime_rank_map[wl] = idx

    # Page-level context flags (frozen pre-update)
    norm_code = (code or '').lower()
    is_single_init = 1.0 if len(norm_code) == 1 else 0.0
    is_abbrev = 1.0 if (2 <= len(norm_code) <= 4 and not syllable and norm_code.isalpha()) else 0.0
    eng_ctx = 1.0 if en_dict.is_english_context(context) else 0.0
    top_ai_p = max(ai_map.values()) if ai_map else 0.0
    low_ai_conf = 1.0 if (0.0 < top_ai_p < 0.15) else 0.0

    # Base score: monotonic surrogate of current rerank.py rank (top=1.0, decays smoothly by rank)
    n = max(len(cands), 1)
    feats = []
    base_scores = []
    for idx, w in enumerate(cands):
        # Smoothly decreasing base score preserving exact rerank.py order
        base_s = 1.0 - 0.12 * idx
        base_scores.append(base_s)

        has_ai = 1.0 if w in ai_map else 0.0
        ai_p = ai_map.get(w, 0.0)
        ai_log_norm = (1.0 - math.log(max(ai_p, 1e-4)) / math.log(1e-4)) if has_ai else 0.0
        ai_r_inv = (1.0 / (ai_rank_map[w] + 1.0)) if has_ai else 0.0

        has_rime = 1.0 if w in rime_rank_map else 0.0
        rime_r = rime_rank_map.get(w, -1)
        rime_r_inv = (1.0 / (rime_r + 1.0)) if has_rime else 0.0
        rime_top1 = 1.0 if rime_r == 0 else 0.0

        is_ascii = 1.0 if (w.isascii() and any(c.isalpha() for c in w)) else 0.0

        if memory is not None and learning_on:
            pers_f, pers_r = memory.score(norm_code, w, context=context, now=now)
            ctx_m = memory.context_match(norm_code, w, context=context)
        else:
            pers_f, pers_r, ctx_m = 0.0, 0.0, 0.0

        wlen_norm = min(len(w), 6) / 6.0

        phi = [
            has_ai,
            ai_p,
            ai_log_norm,
            ai_r_inv,
            has_rime,
            rime_r_inv,
            rime_top1,
            is_ascii,
            pers_f,
            pers_r,
            ctx_m,
            wlen_norm,
            # Page x Candidate interaction terms (do NOT cancel out in pairwise diff!)
            is_single_init * ai_p,
            is_single_init * rime_top1,
            is_single_init * is_ascii,
            eng_ctx * is_ascii,
            is_abbrev * pers_f,
            is_abbrev * ctx_m,
            is_abbrev * rime_top1,
            low_ai_conf * rime_top1,
        ]
        feats.append(phi)

    return cands, base_scores, feats


class OnlineLinearDelta:
    """Zero-initialized linear pairwise delta ranker with L2 anchor and step/score clamp."""

    def __init__(self, dim=FEAT_DIM, lr=0.12, l2=0.02, max_delta=DELTA_CLAMP):
        self.w = [0.0] * dim
        self.lr = lr
        self.l2 = l2
        self.max_delta = max_delta

    def delta(self, phi):
        s = sum(wi * xi for wi, xi in zip(self.w, phi))
        if s > self.max_delta:
            return self.max_delta
        if s < -self.max_delta:
            return -self.max_delta
        return s

    def score_page(self, base_scores, feats):
        return [b + self.delta(phi) for b, phi in zip(base_scores, feats)]

    def update(self, phi_pos, phi_neg, weight=1.0):
        diff = [p - n for p, n in zip(phi_pos, phi_neg)]
        margin = sum(wi * di for wi, di in zip(self.w, diff))
        # Pairwise logistic gradient: -sigmoid(-margin) * diff + l2 * w
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin))))
        step = self.lr * weight * sig
        for i in range(len(self.w)):
            g = step * diff[i] - self.lr * self.l2 * self.w[i]
            # Clamp per-step weight change for anti-drift stability
            if g > 0.08:
                g = 0.08
            elif g < -0.08:
                g = -0.08
            self.w[i] += g


class OnlineMLPDelta:
    """Tiny 2-layer MLP (20->16->1): small random hidden init, zero-init output layer."""

    def __init__(self, dim=FEAT_DIM, hidden=16, lr=0.08, l2=0.015, max_delta=DELTA_CLAMP, seed=0):
        rng = random.Random(seed)
        self.dim = dim
        self.hidden = hidden
        self.lr = lr
        self.l2 = l2
        self.max_delta = max_delta
        # Small random hidden weights, zero-initialized output weights (starts identical to base!)
        self.w1 = [[rng.gauss(0.0, 0.08) for _ in range(dim)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w1_0 = [row[:] for row in self.w1]
        self.w2 = [0.0] * hidden

    def _forward_with_cache(self, phi):
        h = []
        for j in range(self.hidden):
            row = self.w1[j]
            z = self.b1[j] + sum(row[i] * phi[i] for i in range(self.dim))
            h.append(math.tanh(z))
        out = sum(self.w2[j] * h[j] for j in range(self.hidden))
        return out, h

    def delta(self, phi):
        out, _ = self._forward_with_cache(phi)
        if out > self.max_delta:
            return self.max_delta
        if out < -self.max_delta:
            return -self.max_delta
        return out

    def score_page(self, base_scores, feats):
        return [b + self.delta(phi) for b, phi in zip(base_scores, feats)]

    def update(self, phi_pos, phi_neg, weight=1.0):
        s_pos, h_pos = self._forward_with_cache(phi_pos)
        s_neg, h_neg = self._forward_with_cache(phi_neg)
        margin = s_pos - s_neg
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin))))
        coef = self.lr * weight * sig

        # Snapshot old w2 for backprop into hidden layer
        old_w2 = self.w2[:]
        for j in range(self.hidden):
            dw2 = coef * (h_pos[j] - h_neg[j]) - self.lr * self.l2 * self.w2[j]
            dw2 = max(-0.06, min(0.06, dw2))
            self.w2[j] += dw2

            dh_pos = old_w2[j] * (1.0 - h_pos[j] * h_pos[j])
            dh_neg = old_w2[j] * (1.0 - h_neg[j] * h_neg[j])
            db1 = coef * (dh_pos - dh_neg) - self.lr * self.l2 * self.b1[j]
            self.b1[j] += max(-0.04, min(0.04, db1))

            row = self.w1[j]
            row0 = self.w1_0[j]
            for i in range(self.dim):
                dw1 = coef * (dh_pos * phi_pos[i] - dh_neg * phi_neg[i]) - self.lr * self.l2 * (row[i] - row0[i])
                row[i] += max(-0.04, min(0.04, dw1))


def _build_stress_108():
    """Build 108 AI-competing context stress cases (8 ambiguous pairs + unilateral x AI levels)."""
    cases = []
    mem_ctx = rerank.PersonalMemory()
    t = 1000.0
    for code, page, (a1, a2, wa), (b1, b2, wb) in tcc.AMBIGUOUS_PAIRS:
        mem_ctx.record(code, page[0], a1, now=t)
        mem_ctx.unrecord(code, page[0], a1)
        mem_ctx.record(code, wa, a1, now=t + 0.5)
        mem_ctx.record(code, wb, b1, now=t + 2.0)
        t += 15.0

    # 8 pairs x 2 contexts x 6 AI competition profiles = 96 cases
    for code, page, (a1, a2, wa), (b1, b2, wb) in tcc.AMBIGUOUS_PAIRS:
        pre = ' '.join(code)
        for comp_p in (0.10, 0.20, 0.30):
            # AI favors opposite word (wb when context is A, wa when context is B)
            cases.append(('stress_opp', code, [[wb, comp_p], [wa, 0.02]], page, False, a2, mem_ctx, True, t, pre, wa))
            cases.append(('stress_opp', code, [[wa, comp_p], [wb, 0.02]], page, False, b2, mem_ctx, True, t, pre, wb))
            # AI favors 3rd distractor
            dist = page[2]
            cases.append(('stress_dist', code, [[dist, comp_p]], page, False, a2, mem_ctx, True, t, pre, wa))
            cases.append(('stress_dist', code, [[dist, comp_p]], page, False, b2, mem_ctx, True, t, pre, wb))

    # 12 unilateral 3x correction cases under competing AI
    mem_uni = rerank.PersonalMemory()
    t_u = 3000.0
    for _ in range(3):
        mem_uni.record('mx', '模型', '这个问题很', now=t_u)
        mem_uni.unrecord('mx', '模型', '这个问题很')
        mem_uni.record('mx', '明显', '这个问题很', now=t_u + 0.5)
        t_u += 10.0
    uni_page = ['模型', '明显', '面向', '描写', '民心']
    for comp_p in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55):
        cases.append(('stress_uni_seen', 'mx', [['模型', comp_p], ['明显', 0.02]], uni_page, False, '你看这个问题很', mem_uni, True, t_u, 'm x', '明显'))
        cases.append(('stress_uni_unseen', 'mx', [['明显', min(comp_p, 0.20)], ['模型', 0.05]], uni_page, False, '最近在研究人工智能', mem_uni, True, t_u, 'm x', '模型'))

    assert len(cases) == 108, len(cases)
    return cases


def _build_chronological_stream():
    """Build 80-step chronological predict-then-learn stream with realistic mixed scenarios & 2.5% noise (2/80)."""
    stream = []
    # Mix of recurring patterns where current rules occasionally make suboptimal Top-1 choices
    # (e.g. user prefers specific English proper noun, prefers Rime over weak competing AI,
    #  context-specific abbrev, single-initial 'd' -> '的' vs '都', etc.)
    t = 5000.0
    patterns = [
        # (grp, code, ai_items, rime_page, syl, ctx, target, is_undo_if_wrong)
        ('d_de', 'd', [['打', 0.048], ['打的', 0.015], ['的', 0.005]], ['的', '到', '大', '地', '但'], False, '这是我', '的', True),
        ('d_de', 'd', [['都', 0.22], ['的', 0.01], ['对', 0.08]], ['的', '到', '大', '地', '但'], False, '我觉得这个', '的', True),
        ('d_du', 'd', [['都', 0.42], ['的', 0.01]], ['的', '到', '大', '地', '但'], False, '我们大家', '都', False),
        ('d_en', 'd', [[' do', 0.04]], ['的', '到', '大', '地', '但'], False, 'I want to ', 'do', False),
        ('low_ai_rime', 'wjd', [['文具店', 0.06], ['文件袋', 0.03]], ['我觉得', '文具店', '文件袋', '未决定', '我家都'], False, '其实', '我觉得', True),
        ('low_ai_rime', 'sm', [['说明', 0.07], ['生命', 0.03]], ['什么', '说明', '生命', '上面', '扫码'], False, '这是', '什么', True),
        ('low_ai_rime', 'ky', [['开源', 0.08], ['考验', 0.02]], ['可以', '开源', '考验', '科研', '可用'], False, '现在', '可以', True),
        ('ctx_mx_a', 'mx', [['明显', 0.18], ['模型', 0.04]], ['明显', '模型', '冒险', '梦想', '明星'], False, '训练本地大', '模型', True),
        ('ctx_mx_b', 'mx', [['模型', 0.18], ['明显', 0.04]], ['明显', '模型', '冒险', '梦想', '明星'], False, '这个问题很', '明显', True),
        ('ctx_sj_a', 'sj', [['时间', 0.16], ['数据', 0.04]], ['时间', '数据', '设计', '世界', '手机'], False, '排查底层库', '数据', True),
        ('ctx_sj_b', 'sj', [['数据', 0.16], ['时间', 0.04]], ['时间', '数据', '设计', '世界', '手机'], False, '安排今天的', '时间', True),
        ('en_switch', 'de', [['the', 0.04], ['的', 0.05]], ['的', '得', '地'], True, '这个 API ', '的', False),
        ('en_switch', 'go', [['go', 0.30]], ['过', '国', '果'], False, 'I want to ', 'go', False),
        ('proper_en', 'qwen', [['Qwen', 0.12]], ['请问', '全文', '趣味', '气温', '权威'], False, '本地运行', 'Qwen', False),
        ('proper_zh', 'qwen', [], ['请问', '全文', '趣味', '气温', '权威'], False, '你好我想', '请问', False),
        ('daily_zh', 'shi', [['是', 0.18], ['事', 0.05]], ['是', '时', '事', '实', '市'], True, '我觉得', '是', False),
    ]
    # 5 epochs x 16 patterns = 80 chronological steps
    for epoch in range(5):
        for idx, (grp, code, ai_items, rime_page, syl, ctx, target, is_undo) in enumerate(patterns):
            pre = ' '.join(code) if not syl and len(code) > 1 and grp not in ('proper_en', 'proper_zh', 'en_switch') else code
            # Inject 1 misclick noise event per epoch on epoch 2 (step 32-47) to test anti-drift
            noisy = (epoch == 2 and idx in (0, 7))
            stream.append((grp, code, ai_items, rime_page, syl, ctx, target, is_undo, t, pre, noisy))
            t += 12.0
    return stream


def _eval_static_suite(cases, model_factory, rules=None, learn_online=False, pos_weight=0.0):
    """Evaluate a model on a suite of (grp, code, ai, rime, syl, ctx, mem, learn, now, pre, tgt)."""
    model = model_factory() if model_factory is not None else None
    in_pool = t1 = t5 = 0
    extra_keys = 0
    total_chars = 0
    latencies = []
    preds = []

    for grp, code, ai_items, rime_page, syl, ctx, mem, learn, now, pre, target in cases:
        t0 = time.perf_counter()
        cands, base_scores, feats = _extract_page_candidates(
            ai_items, rime_page, code, syl, ctx, mem, learn, now, pre, rules=rules
        )
        if model is not None and cands:
            scores = model.score_page(base_scores, feats)
            order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
            ranked = [cands[i] for i in order]
        else:
            ranked = cands
        latencies.append((time.perf_counter() - t0) * 1000.0)

        preds.append((grp, code, target, ranked))
        total_chars += max(len(target), 1)
        if target in ranked:
            in_pool += 1
            rank = ranked.index(target)
            if rank == 0:
                t1 += 1
            if rank < 5:
                t5 += 1
                if rank > 0:
                    extra_keys += 1
            else:
                extra_keys += 2
            if learn_online and model is not None:
                if rank > 0:
                    pos_idx = cands.index(target)
                    neg_idx = cands.index(ranked[0])
                    model.update(feats[pos_idx], feats[neg_idx], weight=1.0)
                elif pos_weight > 0.0 and len(ranked) >= 2:
                    pos_idx = cands.index(ranked[0])
                    neg_idx = cands.index(ranked[1])
                    model.update(feats[pos_idx], feats[neg_idx], weight=pos_weight)
        else:
            extra_keys += 2

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    ek100 = 100.0 * extra_keys / max(total_chars, 1)
    return {
        'n': len(cases),
        'in_pool': in_pool,
        't1': t1,
        't5': t5,
        'ek100': ek100,
        'p50': p50,
        'p95': p95,
        'preds': preds,
    }


def _eval_chronological_stream(stream, model_factory, rules=None, pos_weight=0.0):
    """Predict-then-learn chronological replay with fresh PersonalMemory + online ranker."""
    mem = rerank.PersonalMemory()
    model = model_factory() if model_factory is not None else None
    in_pool = t1 = t5 = 0
    extra_keys = 0
    total_chars = 0
    latencies = []
    preds = []

    for grp, code, ai_items, rime_page, syl, ctx, target, is_undo, now, pre, noisy in stream:
        # 1. Predict using FROZEN pre-learning memory & model
        t0 = time.perf_counter()
        cands, base_scores, feats = _extract_page_candidates(
            ai_items, rime_page, code, syl, ctx, mem, True, now, pre, rules=rules
        )
        if model is not None and cands:
            scores = model.score_page(base_scores, feats)
            order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
            ranked = [cands[i] for i in order]
        else:
            ranked = cands
        latencies.append((time.perf_counter() - t0) * 1000.0)

        preds.append((grp, code, target, ranked))
        total_chars += max(len(target), 1)

        # Evaluate against true target (even on noisy step we measure true intent!)
        if target in ranked:
            in_pool += 1
            rank = ranked.index(target)
            if rank == 0:
                t1 += 1
            if rank < 5:
                t5 += 1
                if rank > 0:
                    extra_keys += 1
            else:
                extra_keys += 2
        else:
            extra_keys += 2

        # 2. Simulate user feedback & update (frozen feats!)
        chosen = target
        if noisy and len(ranked) >= 2:
            # Simulate a 1-time accidental misclick on a wrong candidate
            chosen = ranked[1] if ranked[0] == target else ranked[0]

        if chosen in ranked:
            chosen_rank = ranked.index(chosen)
            if chosen_rank > 0:
                if model is not None:
                    pos_idx = cands.index(chosen)
                    neg_idx = cands.index(ranked[0])
                    w = 1.5 if is_undo else 1.0
                    model.update(feats[pos_idx], feats[neg_idx], weight=w)
                if is_undo:
                    mem.record(code, ranked[0], ctx, now=now)
                    mem.unrecord(code, ranked[0], ctx)
            elif pos_weight > 0.0 and model is not None and len(ranked) >= 2:
                pos_idx = cands.index(ranked[0])
                neg_idx = cands.index(ranked[1])
                model.update(feats[pos_idx], feats[neg_idx], weight=pos_weight)
            mem.record(code, chosen, ctx, now=now + 0.2)

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    ek100 = 100.0 * extra_keys / max(total_chars, 1)
    return {
        'n': len(stream),
        'in_pool': in_pool,
        't1': t1,
        't5': t5,
        'ek100': ek100,
        'p50': p50,
        'p95': p95,
        'preds': preds,
    }


def _diff_vs_base(base_preds, cand_preds):
    b = c = 0
    regressions = []
    for (grp, code, tgt, bw), (_, _, _, cw) in zip(base_preds, cand_preds):
        b_ok = bool(bw) and bw[0] == tgt
        c_ok = bool(cw) and cw[0] == tgt
        if not b_ok and c_ok:
            b += 1
        elif b_ok and not c_ok:
            c += 1
            regressions.append(f"{grp}:{code}({tgt}->{cw[0] if cw else ''})")
    return b, c, regressions


def _print_table(title, rows, base_preds):
    print(f"\n=== {title} ===")
    hdr = f"{'Model':<34} | {'Pool':>5} | {'Top1':>9} | {'Top5':>7} | {'w->r':>4} | {'r->w':>4} | {'Net':>4} | {'EK/100':>6} | {'P50ms':>6} | {'P95ms':>6}"
    print(hdr)
    print('-' * len(hdr))
    for name, res in rows:
        b, c, regs = _diff_vs_base(base_preds, res['preds'])
        n = res['n']
        print(
            f"{name:<34} | {res['in_pool']:>3}/{n:<1} | "
            f"{res['t1']:>3}/{n:<3} ({res['t1']/n:>4.0%}) | "
            f"{res['t5']:>3}/{n:<3} | {b:>4} | {c:>4} | {b-c:>+4} | "
            f"{res['ek100']:>6.2f} | {res['p50']:>6.3f} | {res['p95']:>6.3f}"
        )
        if regs:
            print(f"   r->w ({len(regs)}): {', '.join(regs[:4])}")


def main():
    stripped_rules = {'ctx_bonus': False, 'low_conf_fallback': False, 'rime_top5_guard': False}
    seeds = [0, 1, 2, 3, 4]

    # --- Suite A: 63-case paired ablation (predict-then-learn) ---
    cases_63 = bra._build_cases()
    base_63 = _eval_static_suite(cases_63, None, rules=None, learn_online=False)
    lin_63 = _eval_static_suite(cases_63, OnlineLinearDelta, rules=None, learn_online=True)
    lin_pn_63 = _eval_static_suite(cases_63, OnlineLinearDelta, rules=None, learn_online=True, pos_weight=0.25)
    mlp_63_runs = [_eval_static_suite(cases_63, lambda s=s: OnlineMLPDelta(seed=s), rules=None, learn_online=True, pos_weight=0.25) for s in seeds]
    strip_63 = _eval_static_suite(cases_63, None, rules=stripped_rules, learn_online=False)
    strip_lin_63 = _eval_static_suite(cases_63, OnlineLinearDelta, rules=stripped_rules, learn_online=True, pos_weight=0.25)
    strip_mlp_63_runs = [_eval_static_suite(cases_63, lambda s=s: OnlineMLPDelta(seed=s), rules=stripped_rules, learn_online=True, pos_weight=0.25) for s in seeds]

    # Pick median seed for table display, print seed range
    mlp_63_runs.sort(key=lambda r: r['t1'])
    strip_mlp_63_runs.sort(key=lambda r: r['t1'])
    _print_table(
        f"Suite A: 63-case Paired Set (MLP 5-seed T1={ [r['t1'] for r in mlp_63_runs] }, stripped={ [r['t1'] for r in strip_mlp_63_runs] })",
        [
            ('Rule Baseline (rerank.py)', base_63),
            ('Base + Linear (mistake-only)', lin_63),
            ('Base + Linear (pos+neg)', lin_pn_63),
            ('Base + MLP (pos+neg, med)', mlp_63_runs[2]),
            ('Rule-Stripped (no online)', strip_63),
            ('Rule-Stripped + Linear (pos+neg)', strip_lin_63),
            ('Rule-Stripped + MLP (pos+neg, med)', strip_mlp_63_runs[2]),
        ],
        base_63['preds'],
    )

    # --- Suite B: 108-case AI-competing context stress ---
    cases_108 = _build_stress_108()
    base_108 = _eval_static_suite(cases_108, None, rules=None, learn_online=False)
    lin_108 = _eval_static_suite(cases_108, OnlineLinearDelta, rules=None, learn_online=True)
    lin_pn_108 = _eval_static_suite(cases_108, OnlineLinearDelta, rules=None, learn_online=True, pos_weight=0.25)
    mlp_108_runs = [_eval_static_suite(cases_108, lambda s=s: OnlineMLPDelta(seed=s), rules=None, learn_online=True, pos_weight=0.25) for s in seeds]
    strip_108 = _eval_static_suite(cases_108, None, rules=stripped_rules, learn_online=False)
    strip_lin_108 = _eval_static_suite(cases_108, OnlineLinearDelta, rules=stripped_rules, learn_online=True, pos_weight=0.25)
    strip_mlp_108_runs = [_eval_static_suite(cases_108, lambda s=s: OnlineMLPDelta(seed=s), rules=stripped_rules, learn_online=True, pos_weight=0.25) for s in seeds]

    mlp_108_runs.sort(key=lambda r: r['t1'])
    strip_mlp_108_runs.sort(key=lambda r: r['t1'])
    _print_table(
        f"Suite B: 108-case AI-Competing Stress (MLP 5-seed T1={ [r['t1'] for r in mlp_108_runs] }, stripped={ [r['t1'] for r in strip_mlp_108_runs] })",
        [
            ('Rule Baseline (rerank.py)', base_108),
            ('Base + Linear (mistake-only)', lin_108),
            ('Base + Linear (pos+neg)', lin_pn_108),
            ('Base + MLP (pos+neg, med)', mlp_108_runs[2]),
            ('Rule-Stripped (no online)', strip_108),
            ('Rule-Stripped + Linear (pos+neg)', strip_lin_108),
            ('Rule-Stripped + MLP (pos+neg, med)', strip_mlp_108_runs[2]),
        ],
        base_108['preds'],
    )

    # --- Suite C: 80-step Chronological Stream (predict-then-learn + misclick noise) ---
    stream_80 = _build_chronological_stream()
    base_80 = _eval_chronological_stream(stream_80, None, rules=None)
    lin_80 = _eval_chronological_stream(stream_80, OnlineLinearDelta, rules=None)
    lin_pn_80 = _eval_chronological_stream(stream_80, OnlineLinearDelta, rules=None, pos_weight=0.25)
    mlp_80_runs = [_eval_chronological_stream(stream_80, lambda s=s: OnlineMLPDelta(seed=s), rules=None, pos_weight=0.25) for s in seeds]
    strip_80 = _eval_chronological_stream(stream_80, None, rules=stripped_rules)
    strip_lin_80 = _eval_chronological_stream(stream_80, OnlineLinearDelta, rules=stripped_rules, pos_weight=0.25)
    strip_mlp_80_runs = [_eval_chronological_stream(stream_80, lambda s=s: OnlineMLPDelta(seed=s), rules=stripped_rules, pos_weight=0.25) for s in seeds]

    mlp_80_runs.sort(key=lambda r: r['t1'])
    strip_mlp_80_runs.sort(key=lambda r: r['t1'])
    _print_table(
        f"Suite C: 80-step Chronological Stream w/ Noise (MLP 5-seed T1={ [r['t1'] for r in mlp_80_runs] }, stripped={ [r['t1'] for r in strip_mlp_80_runs] })",
        [
            ('Rule Baseline (rerank.py)', base_80),
            ('Base + Linear (mistake-only)', lin_80),
            ('Base + Linear (pos+neg)', lin_pn_80),
            ('Base + MLP (pos+neg, med)', mlp_80_runs[2]),
            ('Rule-Stripped (no online)', strip_80),
            ('Rule-Stripped + Linear (pos+neg)', strip_lin_80),
            ('Rule-Stripped + MLP (pos+neg, med)', strip_mlp_80_runs[2]),
        ],
        base_80['preds'],
    )


if __name__ == '__main__':
    main()
