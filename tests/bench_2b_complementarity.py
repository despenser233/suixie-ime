"""Step 2 offline benchmark: Real Qwen3.5-2B-Base-Q4_K_M AI complementarity (Orig vs +C vs +B vs B+C).

Strictly offline — does NOT modify live IME files (ime.py, rerank.py, ime_worker.py, native_predict.py).
Implements Codex's Step 2 protocol:
  1. Single-pass Qwen3.5-2B-Base-Q4_K_M (Vulkan, set_embeddings=True) produces BOTH real AI
     predictions (ai_items) and real 2048-dim contextual hidden states h_t.
  2. Fixes the EXACT same real 2B AI replies, Rime candidate pages, and pre-learning PersonalMemory
     across all 4 systems:
       (1) Orig  : current rerank.py
       (2) +C    : Orig + Route C Online Linear-Delta (pos+neg, pos_weight=0.25)
       (3) +B    : Orig + Route B Bilinear 2-layer Semantic MLP (real 2B h_t, 5 seeds)
       (4) B + C : Orig + Route B + Route C combined (5 seeds)
     Reports explicit B+C vs +C delta (rescued w->r and hurt r->w).
  3. Explicitly marks rank-surrogate secondary rerank (base_s = 1.0 - gap * idx) and sweeps
     gap in {0.08, 0.12, 0.18}.
  4. Dedicated subgroup breakouts:
       - Suite C d->的 / d->都 / d->do diagnostic trace (exact per-flip score margins & culprit update)
       - Group 1: Same 6-char suffix collision (N=16, unseen test prefixes, 32 train pairs)
       - Group 2: Novel unseen collocations (N=12, zero memory suffix match)
       - Group 3: 3-4 char phrases (N=12, chronological predict-then-learn)
       - Group 4: Reverse stress — AI right, stale memory / user shifts intent (N=16: first-switch vs repeat)
"""
import ctypes as c
import math
import statistics
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import _paths
_paths.setup()

import native_predict as npred
from input_methods.suixie import en_dict, rerank
import bench_online_ranker as bor
from bench_route_b_semantic_mlp import SAME_SUFFIX_PAIRS, NOVEL_COLLOCATION_TESTS, SemanticMLPHead


# Group 3: 3-4 char phrases (code, syllable, rime_page, context, target)
# Rime page puts target at #2-#4 so real 2B AI + online learning are meaningfully tested.
PHRASE_34_CASES = [
    ('zmy', False, ['怎么用', '怎么样', '怎么压', '怎么也'], '你觉得这个新方案', '怎么样'),
    ('zmy', False, ['怎么用', '怎么样', '怎么压', '怎么也'], '这个新买的咖啡机', '怎么用'),
    ('bzd', False, ['不值得', '不知道', '不在的', '不早的'], '关于这件事我真', '不知道'),
    ('bzd', False, ['不值得', '不知道', '不在的', '不早的'], '花这么多钱买它', '不值得'),
    ('mwt', False, ['没问题', '买完它', '没舞台', '每物体'], '按这个进度交付完全', '没问题'),
    ('ysy', False, ['有时候', '有声音', '有收益', '有生意'], '我觉得晚上安静了', '有时候'),
    ('ysy', False, ['有时候', '有声音', '有收益', '有生意'], '打开扬声器确认是否', '有声音'),
    ('mbd', False, ['没办法', '卖不动', '买不到', '没表达'], '卡在这个报错实在', '没办法'),
    ('mbd', False, ['没办法', '卖不动', '买不到', '没表达'], '这款限量显卡一直', '买不到'),
    ('xzz', False, ['现在就', '选这种', '限制住', '小制作'], '如果准备好了我们', '现在就'),
    ('yyd', False, ['一点点', '永远的', '有用的', '原有的'], '再耐心调整哪怕只快', '一点点'),
    ('bky', False, ['不可以', '不考研', '不开源', '不可用'], '这个接口已经废弃', '不可用'),
]

# Group 4: Reverse stress — stale memory built on old_word, then user shifts intent where real 2B AI is right.
# Each tuple: (code, syllable, rime_page, old_ctx, old_word, new_ctx_1, new_ctx_2, new_word)
REVERSE_STRESS_ITEMS = [
    ('mx', False, ['明显', '模型', '冒险', '梦想'],
     '我用显卡训练本地大语言，现在看这个', '模型',
     '白墙掉漆之后留下的色差非常', '擦干净镜片以后对比更加', '明显'),
    ('sj', False, ['时间', '数据', '设计', '世界'],
     '排查线上数据库慢查询，一定要先看', '数据',
     '明天早上八点赶高铁要注意看', '快到会议开始前先确认一下', '时间'),
    ('js', False, ['结束', '技术', '介绍', '计算'],
     '攻克芯片底层和编译器，最重要的还是', '技术',
     '这场漫长的比赛终于要迎来', '等最后一个节目演完就正式', '结束'),
    ('gj', False, ['工具', '关键', '感觉', '国家'],
     '写自动化脚本批量处理，大家都在找', '工具',
     '找到根因才是定位故障最', '比赛最后两分钟的防守非常', '关键'),
    ('xx', False, ['消息', '学习', '信息', '谢谢'],
     '打开微信和邮箱看通知，每天都需要', '消息',
     '为了准备秋招刷算法题认真', '他报名了夜校准备系统', '学习'),
    ('cl', False, ['材料', '策略', '处理', '成立'],
     '去政务大厅办签证报销，提前准备好', '材料',
     '面对对手变阵必须调整防守', '制定下一季度的营销增长', '策略'),
    ('jc', False, ['基础', '检查', '进程', '坚持'],
     '盖高楼打地基不能偷懒，上线之前要', '基础',
     '飞机起飞前机务人员仔细', '发版前必须把日志全部', '检查'),
    ('d', False, ['的', '都', '对', '到', '得', 'do'],
     '我们大家觉得今天', '都',
     '这是我昨天刚买', '桌子上放着一本红色', '的'),
]


def _l2_norm(v):
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v.astype(np.float32)


class Real2BExtractor:
    """Single-pass Qwen3.5-2B-Base-Q4_K_M Vulkan extractor for both real AI predictions and h_t."""

    def __init__(self):
        self.eng = npred.Predictor(model=2)
        self.set_emb = npred.bind('set_embeddings', None, npred.P, npred.B)
        self.get_emb_ith = npred.bind('get_embeddings_ith', c.POINTER(c.c_float), npred.P, npred.I)
        self.n_embd = int(npred.bind('model_n_embd', npred.I, npred.P)(self.eng.model))
        self.set_emb(self.eng.ctx, True)
        self.ctx_cache = {}
        self.word_cache = {}

    def get_ctx(self, text):
        if text not in self.ctx_cache:
            self.eng.reset()
            raw_items = self.eng.predict(text) if text else []
            ai_items = [[w, p] for w, p in raw_items]
            if text:
                ptr = self.get_emb_ith(self.eng.ctx, -1)
                h = np.array(np.ctypeslib.as_array(ptr, shape=(self.n_embd,)), copy=True)
                h = _l2_norm(h)
            else:
                h = np.zeros(self.n_embd, dtype=np.float32)
            self.ctx_cache[text] = (ai_items, h)
        return self.ctx_cache[text]

    def get_word_emb(self, word):
        if word not in self.word_cache:
            self.eng.reset()
            self.eng.predict(word)
            ptr = self.get_emb_ith(self.eng.ctx, -1)
            h = np.array(np.ctypeslib.as_array(ptr, shape=(self.n_embd,)), copy=True)
            self.word_cache[word] = _l2_norm(h)
        return self.word_cache[word]

    def close(self):
        self.eng.close()


def _extract_page_with_gap(ai_items, rime_page, code, syllable, context, memory, now, base_gap=0.12):
    cands, _, feats = bor._extract_page_candidates(
        ai_items, rime_page, code, syllable, context, memory, True, now, '', rules=None
    )
    base_scores = [1.0 - base_gap * idx for idx in range(len(cands))]
    return cands, base_scores, feats


def _rank_4ways(cands, base_scores, feats, h_ctx, ext, lin_model=None, sem_model=None):
    if not cands:
        return []
    sem_deltas = None
    if sem_model is not None:
        wvecs = [ext.get_word_emb(w) for w in cands]
        sem_deltas = sem_model.score_page(h_ctx, wvecs)
    scored = []
    for idx, (w, bs, f) in enumerate(zip(cands, base_scores, feats)):
        s = bs
        if lin_model is not None:
            s += lin_model.delta(f)
        if sem_deltas is not None:
            s += float(sem_deltas[idx])
        scored.append((s, -idx, w))
    scored.sort(reverse=True)
    return [w for _, _, w in scored]


# ----------------------------------------------------------------------
# Diagnostic 0: Suite C d->的 / d->都 / d->do per-flip trace
# ----------------------------------------------------------------------
def diagnose_suite_c_d_flips():
    print('\n=== 0. Suite C Diagnostic: d -> 的 / 都 / do Per-Flip Margin Trace ===')
    stream = bor._build_chronological_stream()
    mem_base = rerank.PersonalMemory()
    mem_lin = rerank.PersonalMemory()
    lin = bor.OnlineLinearDelta()

    base_hits = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
    lin_hits = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
    last_updates = []

    for step, item in enumerate(stream):
        grp, code, ai, page, syl, ctx, target, is_undo_flag, now, pre, noisy = item

        # Base
        cb, bsb, _ = bor._extract_page_candidates(ai, page, code, syl, ctx, mem_base, True, now, pre, rules=None)
        b_top = cb[0] if cb else ''

        # Linear
        cl, bsl, fl = bor._extract_page_candidates(ai, page, code, syl, ctx, mem_lin, True, now, pre, rules=None)
        deltas = [lin.delta(f) for f in fl]
        tot = [b + d for b, d in zip(bsl, deltas)]
        order = sorted(range(len(cl)), key=lambda i: (-tot[i], i))
        l_ranked = [cl[i] for i in order]
        l_top = l_ranked[0] if l_ranked else ''

        if code == 'd' and target in base_hits:
            base_hits[target][1] += 1
            lin_hits[target][1] += 1
            if b_top == target:
                base_hits[target][0] += 1
            if l_top == target:
                lin_hits[target][0] += 1
            if b_top != l_top or l_top != target:
                t_idx = cl.index(target) if target in cl else -1
                top_idx = order[0]
                t_base = bsl[t_idx] if t_idx >= 0 else 0.0
                t_del = deltas[t_idx] if t_idx >= 0 else 0.0
                w_base = bsl[top_idx]
                w_del = deltas[top_idx]
                recent = ', '.join(last_updates[-3:])
                print(
                    f"  step={step:02d} rnd={step//16+1} target={target} | base={b_top} lin={l_top} | "
                    f"tgt({target}: base={t_base:.2f}, d={t_del:+.3f}, tot={t_base+t_del:.3f}) vs "
                    f"top({l_top}: base={w_base:.2f}, d={w_del:+.3f}, tot={w_base+w_del:.3f}) | "
                    f"prev_upd=[{recent}]"
                )

        # Learn step (identical to bench_online_ranker.py)
        chosen_b = target
        if noisy and len(cb) >= 2:
            chosen_b = cb[1] if cb[0] == target else cb[0]
        if b_top and chosen_b in cb and cb.index(chosen_b) > 0:
            if is_undo_flag:
                mem_base.record(code, b_top, ctx, now=now)
                mem_base.unrecord(code, b_top, ctx)
        mem_base.record(code, chosen_b, ctx, now=now + 0.2)

        chosen_l = target
        if noisy and len(l_ranked) >= 2:
            chosen_l = l_ranked[1] if l_ranked[0] == target else l_ranked[0]
        if l_ranked and chosen_l in cl:
            if l_top != chosen_l:
                w = 1.5 if is_undo_flag else 1.0
                lin.update(fl[cl.index(chosen_l)], fl[cl.index(l_top)], weight=w)
                last_updates.append(f"s{step}:{code}({chosen_l}>{l_top},w={w})")
                if is_undo_flag:
                    mem_lin.record(code, l_top, ctx, now=now)
                    mem_lin.unrecord(code, l_top, ctx)
            elif len(l_ranked) >= 2:
                lin.update(fl[cl.index(l_ranked[0])], fl[cl.index(l_ranked[1])], weight=0.25)
                last_updates.append(f"s{step}:{code}({l_ranked[0]}>{l_ranked[1]},pos)")
            mem_lin.record(code, chosen_l, ctx, now=now + 0.2)

    print('Summary (Suite C d-code):')
    for k in ('的', '都', 'do'):
        print(f"  d -> {k:<2}: Orig={base_hits[k][0]}/{base_hits[k][1]}, +C(Linear)={lin_hits[k][0]}/{lin_hits[k][1]}")
    # Inspect top-magnitude weights in OnlineLinearDelta
    feat_names = [
        'has_ai', 'ai_log', 'ai_rinv', 'has_rime', 'rime_rinv', 'rime_top1',
        'is_ascii', 'pers_f', 'pers_r', 'ctx_m', 'wlen', 'has_mem',
        'sinit*ai_log', 'sinit*rime1', 'sinit*pers_f', 'eng*ascii', 'eng*ai_log',
        'abbr*pers_f', 'lowc*rime1', 'lowc*pers_f'
    ]
    top_w = sorted(zip(feat_names, lin.w), key=lambda x: abs(x[1]), reverse=True)[:8]
    print('  Learned top weights:', ', '.join(f'{n}={v:+.3f}' for n, v in top_w))


# ----------------------------------------------------------------------
# Real 2B AI Complementarity Evaluation (Orig vs +C vs +B vs B+C)
# ----------------------------------------------------------------------
def eval_real_2b_complementarity(ext: Real2BExtractor, base_gap=0.12, seeds=(0, 1, 2, 3, 4)):
    # Build shared pre-collected 2B AI + h_t for all train/test contexts and words
    all_words = set()
    for _, page, _, (_, _, _), (_, _, _) in SAME_SUFFIX_PAIRS:
        all_words.update(page)
    for _, page, _, _ in NOVEL_COLLOCATION_TESTS:
        all_words.update(page)
    for _, _, page, _, _ in PHRASE_34_CASES:
        all_words.update(page)
    for _, _, page, _, _, _, _, _ in REVERSE_STRESS_ITEMS:
        all_words.update(page)

    word_embs = {w: ext.get_word_emb(w) for w in sorted(all_words)}

    # --- Groups 1 & 2: Same-6char-suffix (N=16) & Novel Collocations (N=12) ---
    # Train phase: 32 pairs from SAME_SUFFIX_PAIRS (shared pre-learning memory & models)
    mem_g12 = rerank.PersonalMemory()
    lin_g12 = bor.OnlineLinearDelta()
    sem_g12_list = [SemanticMLPHead(dim=ext.n_embd, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=s) for s in seeds]

    train_items = []
    now = 1_700_000_000.0
    for code, page, _suf, (tr_a, _te_a, wa), (tr_b, _te_b, wb) in SAME_SUFFIX_PAIRS:
        for t in tr_a:
            train_items.append((code, page, t, wa, wb))
        for t in tr_b:
            train_items.append((code, page, t, wb, wa))

    # Populate PersonalMemory & train Route C online in chronological order, and Route B over epochs
    for idx, (code, page, ctx, pos_w, neg_w) in enumerate(train_items):
        ai_items, h_ctx = ext.get_ctx(ctx)
        cands, bscores, feats = _extract_page_with_gap(ai_items, page, code, False, ctx, mem_g12, now + idx * 5.0, base_gap)
        if pos_w in cands and neg_w in cands:
            ranked_c = _rank_4ways(cands, bscores, feats, h_ctx, ext, lin_model=lin_g12, sem_model=None)
            if ranked_c and ranked_c[0] != pos_w:
                lin_g12.update(feats[cands.index(pos_w)], feats[cands.index(ranked_c[0])], weight=1.0)
            elif len(ranked_c) >= 2:
                lin_g12.update(feats[cands.index(ranked_c[0])], feats[cands.index(ranked_c[1])], weight=0.25)
        mem_g12.record(code, pos_w, ctx, now=now + idx * 5.0 + 0.2)

    # Train Route B (8 epochs over the 32 train pairs, identical to Route B prototype)
    for sem in sem_g12_list:
        for _epoch in range(8):
            for _code, _page, ctx, pos_w, neg_w in train_items:
                _, h_ctx = ext.get_ctx(ctx)
                sem.update(h_ctx, ext.get_word_emb(pos_w), ext.get_word_emb(neg_w), weight=1.0)

    def _eval_fixed_group(cases, mem, lin_m, sem_list):
        """cases: list of (code, syl, page, ctx, target)"""
        n = len(cases)
        orig_ok = []
        c_ok = []
        b_runs = [[] for _ in sem_list]
        bc_runs = [[] for _ in sem_list]
        t_now = 1_700_005_000.0
        for code, syl, page, ctx, target in cases:
            ai_items, h_ctx = ext.get_ctx(ctx)
            cands, bscores, feats = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem, t_now, base_gap)
            r_orig = _rank_4ways(cands, bscores, feats, h_ctx, ext)
            r_c = _rank_4ways(cands, bscores, feats, h_ctx, ext, lin_model=lin_m)
            orig_ok.append(bool(r_orig) and r_orig[0] == target)
            c_ok.append(bool(r_c) and r_c[0] == target)
            for si, sem in enumerate(sem_list):
                r_b = _rank_4ways(cands, bscores, feats, h_ctx, ext, sem_model=sem)
                r_bc = _rank_4ways(cands, bscores, feats, h_ctx, ext, lin_model=lin_m, sem_model=sem)
                b_runs[si].append(bool(r_b) and r_b[0] == target)
                bc_runs[si].append(bool(r_bc) and r_bc[0] == target)

        b_counts = sorted(sum(r) for r in b_runs)
        bc_counts = sorted(sum(r) for r in bc_runs)
        # Pick median seed for B+C vs +C rescue/hurt accounting
        med_si = sorted(range(len(sem_list)), key=lambda i: sum(bc_runs[i]))[len(sem_list) // 2]
        bc_vs_c_wr = sum(1 for co, bco in zip(c_ok, bc_runs[med_si]) if (not co) and bco)
        bc_vs_c_rw = sum(1 for co, bco in zip(c_ok, bc_runs[med_si]) if co and (not bco))
        return {
            'n': n,
            'orig': sum(orig_ok),
            'c': sum(c_ok),
            'b_med': b_counts[len(b_counts) // 2],
            'b_all': b_counts,
            'bc_med': bc_counts[len(bc_counts) // 2],
            'bc_all': bc_counts,
            'bc_vs_c_wr': bc_vs_c_wr,
            'bc_vs_c_rw': bc_vs_c_rw,
        }

    g1_cases = []
    for code, page, _suf, (_tr_a, te_a, wa), (_tr_b, te_b, wb) in SAME_SUFFIX_PAIRS:
        g1_cases.append((code, False, page, te_a, wa))
        g1_cases.append((code, False, page, te_b, wb))
    res_g1 = _eval_fixed_group(g1_cases, mem_g12, lin_g12, sem_g12_list)

    g2_cases = [(code, False, page, ctx, tgt) for code, page, ctx, tgt in NOVEL_COLLOCATION_TESTS]
    res_g2 = _eval_fixed_group(g2_cases, mem_g12, lin_g12, sem_g12_list)

    # --- Group 3: 3-4 char phrases (2 rounds chronological predict-then-learn) ---
    # Round 1 = first appearance (zero-shot real 2B AI); Round 2 = repeat after 1 learn step
    def _eval_phrases(seed_list):
        res_by_round = {1: {'orig': 0, 'c': 0, 'b_all': [], 'bc_all': [], 'bc_vs_c_wr': 0, 'bc_vs_c_rw': 0},
                        2: {'orig': 0, 'c': 0, 'b_all': [], 'bc_all': [], 'bc_vs_c_wr': 0, 'bc_vs_c_rw': 0}}
        # Orig & +C deterministic
        mem_o, mem_c = rerank.PersonalMemory(), rerank.PersonalMemory()
        lin_c = bor.OnlineLinearDelta()
        c_hits_r = {1: [], 2: []}
        for rnd in (1, 2):
            for idx, (code, syl, page, ctx, tgt) in enumerate(PHRASE_34_CASES):
                t_now = 1_700_010_000.0 + (rnd * 100 + idx) * 5.0
                ai_items, h_ctx = ext.get_ctx(ctx)
                co, bso, fo = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_o, t_now, base_gap)
                cc, bsc, fc = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_c, t_now, base_gap)
                ro = _rank_4ways(co, bso, fo, h_ctx, ext)
                rc = _rank_4ways(cc, bsc, fc, h_ctx, ext, lin_model=lin_c)
                if ro and ro[0] == tgt:
                    res_by_round[rnd]['orig'] += 1
                c_ok = bool(rc) and rc[0] == tgt
                c_hits_r[rnd].append(c_ok)
                if c_ok:
                    res_by_round[rnd]['c'] += 1
                if rc and tgt in cc:
                    if rc[0] != tgt:
                        lin_c.update(fc[cc.index(tgt)], fc[cc.index(rc[0])], weight=1.0)
                    elif len(rc) >= 2:
                        lin_c.update(fc[cc.index(rc[0])], fc[cc.index(rc[1])], weight=0.25)
                mem_o.record(code, tgt, ctx, now=t_now + 0.2)
                mem_c.record(code, tgt, ctx, now=t_now + 0.2)

        # +B and B+C across seeds
        bc_hits_seeds = {1: [], 2: []}
        for s in seed_list:
            mem_b, mem_bc = rerank.PersonalMemory(), rerank.PersonalMemory()
            sem_b = SemanticMLPHead(dim=ext.n_embd, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=s)
            sem_bc = SemanticMLPHead(dim=ext.n_embd, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=s)
            lin_bc = bor.OnlineLinearDelta()
            for rnd in (1, 2):
                b_cnt = 0
                bc_vec = []
                for idx, (code, syl, page, ctx, tgt) in enumerate(PHRASE_34_CASES):
                    t_now = 1_700_010_000.0 + (rnd * 100 + idx) * 5.0
                    ai_items, h_ctx = ext.get_ctx(ctx)
                    cb, bsb, fb = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_b, t_now, base_gap)
                    cbc, bsbc, fbc = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_bc, t_now, base_gap)
                    rb = _rank_4ways(cb, bsb, fb, h_ctx, ext, sem_model=sem_b)
                    rbc = _rank_4ways(cbc, bsbc, fbc, h_ctx, ext, lin_model=lin_bc, sem_model=sem_bc)
                    if rb and rb[0] == tgt:
                        b_cnt += 1
                    bc_vec.append(bool(rbc) and rbc[0] == tgt)
                    if rb and tgt in cb and rb[0] != tgt:
                        sem_b.update(h_ctx, ext.get_word_emb(tgt), ext.get_word_emb(rb[0]), weight=1.0)
                    if rbc and tgt in cbc:
                        if rbc[0] != tgt:
                            lin_bc.update(fbc[cbc.index(tgt)], fbc[cbc.index(rbc[0])], weight=1.0)
                            sem_bc.update(h_ctx, ext.get_word_emb(tgt), ext.get_word_emb(rbc[0]), weight=1.0)
                        elif len(rbc) >= 2:
                            lin_bc.update(fbc[cbc.index(rbc[0])], fbc[cbc.index(rbc[1])], weight=0.25)
                    mem_b.record(code, tgt, ctx, now=t_now + 0.2)
                    mem_bc.record(code, tgt, ctx, now=t_now + 0.2)
                res_by_round[rnd]['b_all'].append(b_cnt)
                res_by_round[rnd]['bc_all'].append(sum(bc_vec))
                bc_hits_seeds[rnd].append(bc_vec)

        for rnd in (1, 2):
            res_by_round[rnd]['b_all'].sort()
            med_si = sorted(range(len(seed_list)), key=lambda i: res_by_round[rnd]['bc_all'][i])[len(seed_list) // 2]
            res_by_round[rnd]['bc_med'] = res_by_round[rnd]['bc_all'][med_si]
            res_by_round[rnd]['b_med'] = res_by_round[rnd]['b_all'][len(seed_list) // 2]
            res_by_round[rnd]['bc_all'].sort()
            res_by_round[rnd]['bc_vs_c_wr'] = sum(1 for co, bco in zip(c_hits_r[rnd], bc_hits_seeds[rnd][med_si]) if (not co) and bco)
            res_by_round[rnd]['bc_vs_c_rw'] = sum(1 for co, bco in zip(c_hits_r[rnd], bc_hits_seeds[rnd][med_si]) if co and (not bco))
            res_by_round[rnd]['n'] = len(PHRASE_34_CASES)
        return res_by_round

    res_g3 = _eval_phrases(seeds)

    # --- Group 4: Reverse stress (AI right, stale memory / intent shift; first-switch vs repeat) ---
    def _eval_reverse(seed_list):
        # Phase 1: repeat old_word 3 times in old_ctx to build stale memory + online bias
        # Phase 2: evaluate first-switch (new_ctx_1 -> new_word), learn, then repeat (new_ctx_2 -> new_word)
        out = {
            'first': {'orig': 0, 'c': 0, 'b_all': [], 'bc_all': [], 'bc_vs_c_wr': 0, 'bc_vs_c_rw': 0, 'n': len(REVERSE_STRESS_ITEMS)},
            'repeat': {'orig': 0, 'c': 0, 'b_all': [], 'bc_all': [], 'bc_vs_c_wr': 0, 'bc_vs_c_rw': 0, 'n': len(REVERSE_STRESS_ITEMS)},
        }
        mem_o, mem_c = rerank.PersonalMemory(), rerank.PersonalMemory()
        lin_c = bor.OnlineLinearDelta()
        t_step = 0
        for rep in range(3):
            for code, syl, page, old_ctx, old_w, _, _, _ in REVERSE_STRESS_ITEMS:
                t_now = 1_700_020_000.0 + t_step * 5.0
                t_step += 1
                ai_items, h_ctx = ext.get_ctx(old_ctx)
                cc, bsc, fc = _extract_page_with_gap(ai_items, page, code, syl, old_ctx, mem_c, t_now, base_gap)
                rc = _rank_4ways(cc, bsc, fc, h_ctx, ext, lin_model=lin_c)
                if rc and old_w in cc:
                    if rc[0] != old_w:
                        lin_c.update(fc[cc.index(old_w)], fc[cc.index(rc[0])], weight=1.0)
                    elif len(rc) >= 2:
                        lin_c.update(fc[cc.index(rc[0])], fc[cc.index(rc[1])], weight=0.25)
                mem_o.record(code, old_w, old_ctx, now=t_now + 0.2)
                mem_c.record(code, old_w, old_ctx, now=t_now + 0.2)

        c_hits = {'first': [], 'repeat': []}
        for phase, ctx_idx in (('first', 5), ('repeat', 6)):
            for item in REVERSE_STRESS_ITEMS:
                code, syl, page, _, _, c1, c2, new_w = item
                ctx = c1 if phase == 'first' else c2
                t_now = 1_700_020_000.0 + t_step * 5.0
                t_step += 1
                ai_items, h_ctx = ext.get_ctx(ctx)
                co, bso, fo = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_o, t_now, base_gap)
                cc, bsc, fc = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_c, t_now, base_gap)
                ro = _rank_4ways(co, bso, fo, h_ctx, ext)
                rc = _rank_4ways(cc, bsc, fc, h_ctx, ext, lin_model=lin_c)
                if ro and ro[0] == new_w:
                    out[phase]['orig'] += 1
                ok_c = bool(rc) and rc[0] == new_w
                c_hits[phase].append(ok_c)
                if ok_c:
                    out[phase]['c'] += 1
                if rc and new_w in cc:
                    if rc[0] != new_w:
                        lin_c.update(fc[cc.index(new_w)], fc[cc.index(rc[0])], weight=1.0)
                    elif len(rc) >= 2:
                        lin_c.update(fc[cc.index(rc[0])], fc[cc.index(rc[1])], weight=0.25)
                mem_o.record(code, new_w, ctx, now=t_now + 0.2)
                mem_c.record(code, new_w, ctx, now=t_now + 0.2)

        bc_hits_seeds = {'first': [], 'repeat': []}
        for s in seed_list:
            mem_b, mem_bc = rerank.PersonalMemory(), rerank.PersonalMemory()
            sem_b = SemanticMLPHead(dim=ext.n_embd, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=s)
            sem_bc = SemanticMLPHead(dim=ext.n_embd, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=s)
            lin_bc = bor.OnlineLinearDelta()
            ts = 0
            for rep in range(3):
                for code, syl, page, old_ctx, old_w, _, _, _ in REVERSE_STRESS_ITEMS:
                    t_now = 1_700_020_000.0 + ts * 5.0
                    ts += 1
                    ai_items, h_ctx = ext.get_ctx(old_ctx)
                    cb, bsb, fb = _extract_page_with_gap(ai_items, page, code, syl, old_ctx, mem_b, t_now, base_gap)
                    cbc, bsbc, fbc = _extract_page_with_gap(ai_items, page, code, syl, old_ctx, mem_bc, t_now, base_gap)
                    rb = _rank_4ways(cb, bsb, fb, h_ctx, ext, sem_model=sem_b)
                    rbc = _rank_4ways(cbc, bsbc, fbc, h_ctx, ext, lin_model=lin_bc, sem_model=sem_bc)
                    if rb and old_w in cb and rb[0] != old_w:
                        sem_b.update(h_ctx, ext.get_word_emb(old_w), ext.get_word_emb(rb[0]), weight=1.0)
                    if rbc and old_w in cbc:
                        if rbc[0] != old_w:
                            lin_bc.update(fbc[cbc.index(old_w)], fbc[cbc.index(rbc[0])], weight=1.0)
                            sem_bc.update(h_ctx, ext.get_word_emb(old_w), ext.get_word_emb(rbc[0]), weight=1.0)
                        elif len(rbc) >= 2:
                            lin_bc.update(fbc[cbc.index(rbc[0])], fbc[cbc.index(rbc[1])], weight=0.25)
                    mem_b.record(code, old_w, old_ctx, now=t_now + 0.2)
                    mem_bc.record(code, old_w, old_ctx, now=t_now + 0.2)

            for phase in ('first', 'repeat'):
                b_cnt = 0
                bc_vec = []
                for item in REVERSE_STRESS_ITEMS:
                    code, syl, page, _, _, c1, c2, new_w = item
                    ctx = c1 if phase == 'first' else c2
                    t_now = 1_700_020_000.0 + ts * 5.0
                    ts += 1
                    ai_items, h_ctx = ext.get_ctx(ctx)
                    cb, bsb, fb = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_b, t_now, base_gap)
                    cbc, bsbc, fbc = _extract_page_with_gap(ai_items, page, code, syl, ctx, mem_bc, t_now, base_gap)
                    rb = _rank_4ways(cb, bsb, fb, h_ctx, ext, sem_model=sem_b)
                    rbc = _rank_4ways(cbc, bsbc, fbc, h_ctx, ext, lin_model=lin_bc, sem_model=sem_bc)
                    if rb and rb[0] == new_w:
                        b_cnt += 1
                    bc_vec.append(bool(rbc) and rbc[0] == new_w)
                    if rb and new_w in cb and rb[0] != new_w:
                        sem_b.update(h_ctx, ext.get_word_emb(new_w), ext.get_word_emb(rb[0]), weight=1.0)
                    if rbc and new_w in cbc:
                        if rbc[0] != new_w:
                            lin_bc.update(fbc[cbc.index(new_w)], fbc[cbc.index(rbc[0])], weight=1.0)
                            sem_bc.update(h_ctx, ext.get_word_emb(new_w), ext.get_word_emb(rbc[0]), weight=1.0)
                        elif len(rbc) >= 2:
                            lin_bc.update(fbc[cbc.index(rbc[0])], fbc[cbc.index(rbc[1])], weight=0.25)
                    mem_b.record(code, new_w, ctx, now=t_now + 0.2)
                    mem_bc.record(code, new_w, ctx, now=t_now + 0.2)
                out[phase]['b_all'].append(b_cnt)
                out[phase]['bc_all'].append(sum(bc_vec))
                bc_hits_seeds[phase].append(bc_vec)

        for phase in ('first', 'repeat'):
            out[phase]['b_all'].sort()
            med_si = sorted(range(len(seed_list)), key=lambda i: out[phase]['bc_all'][i])[len(seed_list) // 2]
            out[phase]['bc_med'] = out[phase]['bc_all'][med_si]
            out[phase]['b_med'] = out[phase]['b_all'][len(seed_list) // 2]
            out[phase]['bc_all'].sort()
            out[phase]['bc_vs_c_wr'] = sum(1 for co, bco in zip(c_hits[phase], bc_hits_seeds[phase][med_si]) if (not co) and bco)
            out[phase]['bc_vs_c_rw'] = sum(1 for co, bco in zip(c_hits[phase], bc_hits_seeds[phase][med_si]) if co and (not bco))
        return out

    res_g4 = _eval_reverse(seeds)
    return {
        'g1_same_suffix': res_g1,
        'g2_novel': res_g2,
        'g3_phrase_r1': res_g3[1],
        'g3_phrase_r2': res_g3[2],
        'g4_rev_first': res_g4['first'],
        'g4_rev_repeat': res_g4['repeat'],
    }


def _print_gap_table(gap, results):
    print(f"\n=== Real Qwen3.5-2B-Q4_K_M Complementarity (Secondary Rerank base_gap={gap:.2f}, 5 seeds) ===")
    hdr = f"{'Subgroup':<28} | {'Orig':>8} | {'+C (Lin)':>8} | {'+B (med)':>8} | {'B+C (med)':>9} | {'B+C vs +C':>11} | {'B+C seeds'}"
    print(hdr)
    print('-' * len(hdr))
    labels = [
        ('g1_same_suffix', 'Same 6-char suffix (N=16)'),
        ('g2_novel', 'Novel collocations (N=12)'),
        ('g3_phrase_r1', '3-4 char phrase R1 (N=12)'),
        ('g3_phrase_r2', '3-4 char phrase R2 (N=12)'),
        ('g4_rev_first', 'Reverse: 1st switch (N=8)'),
        ('g4_rev_repeat', 'Reverse: repeat (N=8)'),
    ]
    tot_n = tot_o = tot_c = tot_b = tot_bc = tot_wr = tot_rw = 0
    for key, label in labels:
        r = results[key]
        n = r['n']
        tot_n += n
        tot_o += r['orig']
        tot_c += r['c']
        tot_b += r['b_med']
        tot_bc += r['bc_med']
        tot_wr += r['bc_vs_c_wr']
        tot_rw += r['bc_vs_c_rw']
        print(
            f"{label:<28} | {r['orig']:>2}/{n:<2} {r['orig']/n:>3.0%} | "
            f"{r['c']:>2}/{n:<2} {r['c']/n:>3.0%} | "
            f"{r['b_med']:>2}/{n:<2} {r['b_med']/n:>3.0%} | "
            f"{r['bc_med']:>2}/{n:<2} {r['bc_med']/n:>4.0%} | "
            f"+{r['bc_vs_c_wr']}/-{r['bc_vs_c_rw']} ({r['bc_vs_c_wr']-r['bc_vs_c_rw']:+d}) | "
            f"{r['bc_all']}"
        )
    print('-' * len(hdr))
    print(
        f"{'TOTAL (all 68 eval steps)':<28} | {tot_o:>2}/{tot_n:<2} {tot_o/tot_n:>3.0%} | "
        f"{tot_c:>2}/{tot_n:<2} {tot_c/tot_n:>3.0%} | "
        f"{tot_b:>2}/{tot_n:<2} {tot_b/tot_n:>3.0%} | "
        f"{tot_bc:>2}/{tot_n:<2} {tot_bc/tot_n:>4.0%} | "
        f"+{tot_wr}/-{tot_rw} ({tot_wr-tot_rw:+d}) |"
    )


def main():
    diagnose_suite_c_d_flips()

    print('\nLoading Qwen3.5-2B-Base-Q4_K_M on Vulkan for real-AI complementarity benchmark...', flush=True)
    t0 = time.perf_counter()
    ext = Real2BExtractor()
    print(f'Loaded in {(time.perf_counter() - t0)*1000:.1f} ms (n_embd={ext.n_embd})', flush=True)
    try:
        for gap in (0.08, 0.12, 0.18):
            res = eval_real_2b_complementarity(ext, base_gap=gap, seeds=(0, 1, 2, 3, 4))
            _print_gap_table(gap, res)
    finally:
        ext.close()


if __name__ == '__main__':
    main()
