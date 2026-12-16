"""Offline Route C production-baseline benchmark (Codex follow-up verification).

Strictly offline — does NOT modify any live IME file (ime.py, rerank.py, ime_worker.py, native_predict.py).

Implements Codex's 3 follow-up checks:
  1. Production baseline isolation (set_embeddings=False):
     - Runs Qwen3.5-2B-Base-Q4_K_M with set_embeddings(False) to freeze production AI replies.
     - Separately compares set_embeddings(False) vs set_embeddings(True) to measure how many
       Orig Top-1 decisions change solely from toggling the embeddings switch.
     - Computes exact per-step w->r (rescued) and r->w (hurt) of +C vs Orig with flip lists,
       reporting base_gap=0.12 and base_gap=0.18 separately.
  2. Real 2B (embeddings=False) 'd -> 的 / 都 / do' alternating stress + Suite C comparison
     of 4 general update rules (NO character-specific special cases):
     - M0: Original OnlineLinearDelta (delta-only margin)
     - M1: Total-Margin ((base_pos + delta_pos) - (base_neg + delta_neg))
     - M2: Total-Margin + per-step pairwise diff clamp (limits single-update delta shift)
     - M3: Total-Margin + continuous AI-lead & no-ctx-match damping (never makes AI un-overridable)
  3. Real 32-bit Rime candidate pages (NO synthetic target injection) for:
     - Group 3A: 4-char idioms/compounds (abbrev, N=8)
     - Group 3B: True 3-4 word phrases (abbrev, N=8 — exposes real Rime recall gap!)
     - Group 3C: True 3-4 word phrases (full pinyin, N=8)
     Each evaluated on First appearance / New context / Exact repeat, reporting pre-rerank Pool Recall.
"""
import ctypes as c
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import _paths
_paths.setup()

import native_predict as npred
from input_methods.suixie import rerank
import bench_online_ranker as bor
from bench_route_b_semantic_mlp import SAME_SUFFIX_PAIRS, NOVEL_COLLOCATION_TESTS
from bench_2b_complementarity import PHRASE_34_CASES, REVERSE_STRESS_ITEMS


# Real 32-bit Rime Top-8 candidate pages queried via Engine(ephemeral=True, mode=2, count=8, learning=False)
REAL_RIME_PAGES = {
    'd': ['的', '到', '大', '地', '但', '得', '对', '多'],
    # 4-char idioms / compounds (abbrev)
    'rgzn': ['人工智能', '弱冠之年', '如果在', '日工资', '认购证', '妊高症', '冉堌镇', '任固镇'],
    'jqxx': ['加强学习', '机器学习', '剑气箫心', '金桥学校', '交强险', '进取心', '精确性', '加强型'],
    'sdxx': ['收短消息', '深度学习', '上的学校', '深度信息', '实地学习', '试点先行', '试点学校', '适度休息'],
    'bksy': ['不可思议', '不可失也', '博客首页', '不可商用', '不可胜言', '不可胜原', '不可食用', '不可胜用'],
    'yjld': ['一举两得', '已经来到', '演技了得', '研究力度', '已接来电', '引进力度', '饮酒论道', '应机立断'],
    'sbgb': ['事半功倍', '事倍功半', '事半功百', '数百个', '十八个', '说不过', '双孢菇', '三百个'],
    'sssd': ['随时随地', '瞬时速度', '生死事大', '守死善道', '洒水扫地', '上升速度', '上市速度', '尚蜀山道'],
    'hwyw': ['毫无疑问', '毫无意外', '化为异物', '花尾鹰螉', '话务员', '画外音', '红五月', '黄尾屿'],
    # True 3-4 word phrases (abbrev)
    'wjdbc': ['我觉得不错', '五角对臂虫', '我谨代表', '外交代表', '我觉得吧', '我觉得把', '我九点半', '我觉得'],
    'jtwmq': ['今天我们却', '进退无门', '今天我们', '据台湾', '交通网', '交通委', '集体舞', '局团委'],
    'nzdsm': ['你知道什么', '能做到什么', '能做点什么', '你在等什么', '你在读书吗', '那只大手', '你早点说', '你长得帅'],
    'xzmyd': ['现在没有的', '现在没有', '想怎么样', '瞎子摸鱼', '西直门', '徐志摩', '学子们', '旋转门'],
    'bzdzy': ['不知道资源', '标准电阻', '备战打仗', '抱着肚子', '本站地址', '边张搭子', '标准地址', '标准动作'],
    'zggnh': ['这个功能或', '这个功能', '这个概念', '中国姑娘', '这个怪你', '在各个', '做广告', '在改革'],
    'mtswk': ['每天孙悟空', '明天上午', '美腿丝袜', '妙探神威', '每天上', '马蹄声', '没听说', '马桶塞'],
    'wjxq': ['望江校区', '温江校区', '我就想起', '我就想', '无极限', '五角星', '王稼祥', '外交学'],
    # True 3-4 word phrases (full pinyin)
    'wojuedebucuo': ['我觉得不错', '我觉得', '我觉', '我绝', '莴苣', '卧具', '蜗居', '我局'],
    'jintianwomenqu': ['今天我们去', '今天我们', '今天', '金田', '浸提', '近体', '进', '今'],
    'nizhidaoshenme': ['你知道什么', '你知道', '你只', '你知', '拟制', '溺职', '你', '尼'],
    'xianzaimeiyoude': ['现在没有的', '现在没有', '现在', '先在', '陷在', '贤哉', '先', '现'],
    'buzhidaozenmeyang': ['不知道怎么样', '不知道怎么', '不知道', '不知', '布置', '不止', '不只', '不值'],
    'zhegegongnenghen': ['这个功能很', '这个功能', '这个', '这歌', '这', '着', '者', '折'],
    'mingtianshangwukai': ['明天上午开', '明天上午', '明天', '命题', '明体', '明', '名', '命'],
    'wojiuxiangqu': ['我就想去', '我就想', '我就像', '我就洗', '我就', '我', '握', '窝'],
}


class OnlineLinearGeneral:
    """General pairwise linear delta ranker supporting M0/M1/M2/M3 update rules (NO char special cases)."""

    def __init__(self, mode='M0', dim=bor.FEAT_DIM, lr=0.12, l2=0.02,
                 max_delta=bor.DELTA_CLAMP, max_step_diff=0.15, ai_lead_alpha=1.5):
        self.mode = mode
        self.w = [0.0] * dim
        self.lr = lr
        self.l2 = l2
        self.max_delta = max_delta
        self.max_step_diff = max_step_diff
        self.ai_lead_alpha = ai_lead_alpha

    def delta(self, phi):
        s = sum(wi * xi for wi, xi in zip(self.w, phi))
        if s > self.max_delta:
            return self.max_delta
        if s < -self.max_delta:
            return -self.max_delta
        return s

    def score_page(self, base_scores, feats):
        return [b + self.delta(phi) for b, phi in zip(base_scores, feats)]

    def update(self, phi_pos, phi_neg, weight=1.0, base_pos=0.0, base_neg=0.0):
        diff = [p - n for p, n in zip(phi_pos, phi_neg)]
        if self.mode == 'M0':
            margin = sum(wi * di for wi, di in zip(self.w, diff))
        else:
            # M1/M2/M3: use final total-score margin (base + clamped delta)
            margin = (base_pos + self.delta(phi_pos)) - (base_neg + self.delta(phi_neg))

        # Scale margin into logistic sensitivity (temperature=0.25 so +0.12 base lead already dampens pos updates)
        scale_t = 1.0 if self.mode == 'M0' else 4.0
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin * scale_t))))

        eff_w = weight
        if self.mode == 'M3':
            # Continuous damping when competing candidate has strong AI lead and pos has no exact ctx match
            # Feature indices from bench_online_ranker.py: ai_log_norm=1, ctx_m=9
            ai_lead = max(0.0, phi_neg[1] - phi_pos[1])
            ctx_m_pos = phi_pos[9]
            if ai_lead > 0.0 and ctx_m_pos <= 0.0:
                eff_w = weight / (1.0 + self.ai_lead_alpha * ai_lead)

        step = self.lr * eff_w * sig
        grads = []
        for i in range(len(self.w)):
            g = step * diff[i] - self.lr * self.l2 * self.w[i]
            if g > 0.08:
                g = 0.08
            elif g < -0.08:
                g = -0.08
            grads.append(g)

        if self.mode == 'M2':
            # Clamp the induced change on THIS page's pairwise delta difference: sum(g_i * diff_i) <= max_step_diff
            induced = sum(g * d for g, d in zip(grads, diff))
            if induced > self.max_step_diff and induced > 1e-9:
                ratio = self.max_step_diff / induced
                grads = [g * ratio for g in grads]

        for i in range(len(self.w)):
            self.w[i] += grads[i]


class Prod2BExtractor:
    """2B Vulkan extractor that keeps production embeddings=False isolated from embeddings=True."""

    def __init__(self):
        self.eng = npred.Predictor(model=2)
        self.set_emb = npred.bind('set_embeddings', None, npred.P, npred.B)
        self.prod_cache = {}
        self.dual_cache = {}

    def prefetch_prod(self, texts):
        self.set_emb(self.eng.ctx, False)
        for t in texts:
            if t not in self.prod_cache:
                self.eng.reset()
                raw = self.eng.predict(t) if t else []
                self.prod_cache[t] = [[w, p] for w, p in raw]

    def prefetch_dual(self, texts):
        self.set_emb(self.eng.ctx, True)
        for t in texts:
            if t not in self.dual_cache:
                self.eng.reset()
                raw = self.eng.predict(t) if t else []
                self.dual_cache[t] = [[w, p] for w, p in raw]

    def close(self):
        self.eng.close()


def _extract_page(ai_items, page, code, syl, ctx, mem, now, base_gap=0.12, pre=''):
    cands, _, feats = bor._extract_page_candidates(ai_items, page, code, syl, ctx, mem, True, now, pre, rules=None)
    bscores = [1.0 - base_gap * i for i in range(len(cands))]
    return cands, bscores, feats


def _rank(cands, bscores, feats, model=None):
    if not cands:
        return []
    if model is None:
        return list(cands)
    sc = model.score_page(bscores, feats)
    order = sorted(range(len(cands)), key=lambda i: (-sc[i], i))
    return [cands[i] for i in order]


# ----------------------------------------------------------------------
# Part 1: Production baseline (embeddings=False) 68-step + False vs True diff
# ----------------------------------------------------------------------
def run_part1_prod_68(ext: Prod2BExtractor):
    print('\n======================================================================')
    print('PART 1: Production Baseline (embeddings=False) 68-Step Exact w->r / r->w')
    print('======================================================================')

    # Collect all contexts needed for the 68-step suite + training
    all_ctxs = set()
    for _code, _page, _suf, (tr_a, te_a, _wa), (tr_b, te_b, _wb) in SAME_SUFFIX_PAIRS:
        all_ctxs.update(tr_a)
        all_ctxs.update(tr_b)
        all_ctxs.add(te_a)
        all_ctxs.add(te_b)
    for _code, _page, ctx, _tgt in NOVEL_COLLOCATION_TESTS:
        all_ctxs.add(ctx)
    for _code, _syl, _page, ctx, _tgt in PHRASE_34_CASES:
        all_ctxs.add(ctx)
    for _code, _syl, _page, oc, _ow, c1, c2, _nw in REVERSE_STRESS_ITEMS:
        all_ctxs.update([oc, c1, c2])

    ext.prefetch_prod(sorted(all_ctxs))
    ext.prefetch_dual(sorted(all_ctxs))

    def _run_68(ai_map, mode=None, base_gap=0.12):
        """Returns list of (subgroup, code, ctx, target, top1, hit_bool) for all 68 steps."""
        records = []

        # G1 & G2
        mem = rerank.PersonalMemory()
        lin = OnlineLinearGeneral(mode=mode) if mode else None
        train_items = []
        for code, page, _suf, (tr_a, _te_a, wa), (tr_b, _te_b, wb) in SAME_SUFFIX_PAIRS:
            for t in tr_a:
                train_items.append((code, page, t, wa))
            for t in tr_b:
                train_items.append((code, page, t, wb))
        now = 1_700_000_000.0
        for idx, (code, page, ctx, pos_w) in enumerate(train_items):
            cands, bs, feats = _extract_page(ai_map[ctx], page, code, False, ctx, mem, now + idx * 5.0, base_gap)
            rk = _rank(cands, bs, feats, lin)
            if lin is not None and rk and pos_w in cands:
                if rk[0] != pos_w:
                    pi, ni = cands.index(pos_w), cands.index(rk[0])
                    lin.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                elif len(rk) >= 2:
                    pi, ni = cands.index(rk[0]), cands.index(rk[1])
                    lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
            mem.record(code, pos_w, ctx, now=now + idx * 5.0 + 0.2)

        t_eval = 1_700_005_000.0
        for code, page, _suf, (_tr_a, te_a, wa), (_tr_b, te_b, wb) in SAME_SUFFIX_PAIRS:
            for te, w in ((te_a, wa), (te_b, wb)):
                cands, bs, feats = _extract_page(ai_map[te], page, code, False, te, mem, t_eval, base_gap)
                rk = _rank(cands, bs, feats, lin)
                top = rk[0] if rk else ''
                records.append(('g1_suffix', code, te, w, top, top == w))

        for code, page, ctx, tgt in NOVEL_COLLOCATION_TESTS:
            cands, bs, feats = _extract_page(ai_map[ctx], page, code, False, ctx, mem, t_eval, base_gap)
            rk = _rank(cands, bs, feats, lin)
            top = rk[0] if rk else ''
            records.append(('g2_novel', code, ctx, tgt, top, top == tgt))

        # G3 (3-char phrases R1 & R2)
        mem3 = rerank.PersonalMemory()
        lin3 = OnlineLinearGeneral(mode=mode) if mode else None
        for rnd in (1, 2):
            for idx, (code, syl, page, ctx, tgt) in enumerate(PHRASE_34_CASES):
                t_now = 1_700_010_000.0 + (rnd * 100 + idx) * 5.0
                cands, bs, feats = _extract_page(ai_map[ctx], page, code, syl, ctx, mem3, t_now, base_gap)
                rk = _rank(cands, bs, feats, lin3)
                top = rk[0] if rk else ''
                records.append((f'g3_r{rnd}', code, ctx, tgt, top, top == tgt))
                if lin3 is not None and rk and tgt in cands:
                    if rk[0] != tgt:
                        pi, ni = cands.index(tgt), cands.index(rk[0])
                        lin3.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin3.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                mem3.record(code, tgt, ctx, now=t_now + 0.2)

        # G4 (Reverse stress)
        mem4 = rerank.PersonalMemory()
        lin4 = OnlineLinearGeneral(mode=mode) if mode else None
        ts = 0
        for _rep in range(3):
            for code, syl, page, oc, ow, _, _, _ in REVERSE_STRESS_ITEMS:
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                cands, bs, feats = _extract_page(ai_map[oc], page, code, syl, oc, mem4, t_now, base_gap)
                rk = _rank(cands, bs, feats, lin4)
                if lin4 is not None and rk and ow in cands:
                    if rk[0] != ow:
                        pi, ni = cands.index(ow), cands.index(rk[0])
                        lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                mem4.record(code, ow, oc, now=t_now + 0.2)

        for phase in ('first', 'repeat'):
            for code, syl, page, _, _, c1, c2, nw in REVERSE_STRESS_ITEMS:
                ctx = c1 if phase == 'first' else c2
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                cands, bs, feats = _extract_page(ai_map[ctx], page, code, syl, ctx, mem4, t_now, base_gap)
                rk = _rank(cands, bs, feats, lin4)
                top = rk[0] if rk else ''
                records.append((f'g4_{phase}', code, ctx, nw, top, top == nw))
                if lin4 is not None and rk and nw in cands:
                    if rk[0] != nw:
                        pi, ni = cands.index(nw), cands.index(rk[0])
                        lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                mem4.record(code, nw, ctx, now=t_now + 0.2)

        return records

    # 1a. Switch effect: embeddings=False vs embeddings=True on Orig
    orig_prod = _run_68(ext.prod_cache, mode=None, base_gap=0.12)
    orig_dual = _run_68(ext.dual_cache, mode=None, base_gap=0.12)
    sw_diff = [(a, b) for a, b in zip(orig_prod, orig_dual) if a[4] != b[4]]
    sw_wr = sum(1 for a, b in zip(orig_prod, orig_dual) if (not a[5]) and b[5])
    sw_rw = sum(1 for a, b in zip(orig_prod, orig_dual) if a[5] and (not b[5]))
    print(f"\n[Switch Impact: Orig(emb=False) vs Orig(emb=True)] "
          f"False={sum(r[5] for r in orig_prod)}/68, True={sum(r[5] for r in orig_dual)}/68 | "
          f"top1_changed={len(sw_diff)}, w->r={sw_wr}, r->w={sw_rw}")
    for a, b in sw_diff:
        print(f"   switch_flip: {a[0]}:{a[1]} tgt={a[3]} | False={a[4]}({a[5]}) vs True={b[4]}({b[5]})")

    # 1b. Pure production baseline (emb=False), separately for base_gap=0.12 and base_gap=0.18
    for gap in (0.12, 0.18):
        base = _run_68(ext.prod_cache, mode=None, base_gap=gap)
        print(f"\n--- Pure Production (emb=False), base_gap={gap:.2f} (Orig = {sum(r[5] for r in base)}/68) ---")
        print(f"{'Model':<26} | {'Top1':>9} | {'w->r':>4} | {'r->w':>4} | {'Net':>4} | Flips")
        print('-' * 95)
        for mode, label in [('M0', '+C M0 (delta-margin)'), ('M1', '+C M1 (total-margin)'),
                            ('M2', '+C M2 (tot+diff-clamp)'), ('M3', '+C M3 (tot+ai-decay)')]:
            cur = _run_68(ext.prod_cache, mode=mode, base_gap=gap)
            wr = [f"{b[0]}:{b[1]}({b[4]}->{c[4]})" for b, c in zip(base, cur) if (not b[5]) and c[5]]
            rw = [f"{b[0]}:{b[1]}({b[4]}->{c[4]})" for b, c in zip(base, cur) if b[5] and (not c[5])]
            t1 = sum(r[5] for r in cur)
            flips_s = f"WR=[{', '.join(wr)}] RW=[{', '.join(rw)}]"
            print(f"{label:<26} | {t1:>2}/68 {t1/68:>3.0%} | {len(wr):>4} | {len(rw):>4} | {len(wr)-len(rw):>+4} | {flips_s}")


# ----------------------------------------------------------------------
# Part 2: Real 2B (emb=False) 'd -> 的 / 都 / do' Stress + Suite C (80 steps)
# ----------------------------------------------------------------------
def run_part2_d_stress_and_suite_c(ext: Prod2BExtractor):
    print('\n======================================================================')
    print('PART 2: Real 2B (emb=False) d->的/都/do Alternating Stress & Suite C')
    print('======================================================================')

    # 8 realistic 'd' contexts including high-conf AI counterexamples where user wants the opposite word!
    d_patterns = [
        # (tag, ctx, target, is_undo)
        ('de_norm1', '我觉得这个', '的', True),
        ('du_norm1', '我们大家', '都', False),
        ('do_en1',   'I want to ', 'do', False),
        ('de_norm2', '这是我昨天刚买', '的', True),
        ('du_norm2', '他们几个人', '都', False),
        ('do_en2',   'What should we ', 'do', False),
        # Counterexamples (alternating corrections against strong AI priors):
        ('de_adv',   '我们大家一起买', '的', True),
        ('du_adv',   '我觉得今天大家', '都', True),
    ]
    ext.prefetch_prod([p[1] for p in d_patterns])

    print('\n[Real 2B (emb=False) Top-5 AI predictions for d-stress contexts]')
    for tag, ctx, tgt, _ in d_patterns:
        ai_top = [(w, round(p, 3)) for w, p in ext.prod_cache[ctx][:5]]
        print(f"  {tag:<9} tgt={tgt:<2} | ctx={ctx!r:<18} | AI={ai_top}")

    # 5 rounds x 8 patterns = 40 chronological steps
    d_page = REAL_RIME_PAGES['d']
    print('\n[Real 2B (emb=False) 40-step d-stress: Orig vs M0/M1/M2/M3 (base_gap=0.12)]')
    print(f"{'Model':<26} | {'Total':>8} | {'w->r':>4} | {'r->w':>4} | {'d->的':>6} | {'d->都':>6} | {'d->do':>6}")
    print('-' * 82)

    base_hits_all = []
    for mode, label in [(None, 'Orig (rerank.py)'), ('M0', '+C M0 (delta-margin)'),
                        ('M1', '+C M1 (total-margin)'), ('M2', '+C M2 (tot+diff-clamp)'),
                        ('M3', '+C M3 (tot+ai-decay)')]:
        mem = rerank.PersonalMemory()
        lin = OnlineLinearGeneral(mode=mode) if mode else None
        hits = []
        by_tgt = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
        step = 0
        for rnd in range(5):
            for tag, ctx, tgt, is_undo in d_patterns:
                now = 1_700_030_000.0 + step * 5.0
                step += 1
                ai = ext.prod_cache[ctx]
                cands, bs, feats = _extract_page(ai, d_page, 'd', False, ctx, mem, now, base_gap=0.12)
                rk = _rank(cands, bs, feats, lin)
                ok = bool(rk) and rk[0] == tgt
                hits.append(ok)
                by_tgt[tgt][1] += 1
                if ok:
                    by_tgt[tgt][0] += 1

                if rk and tgt in cands:
                    if rk[0] != tgt:
                        if lin is not None:
                            pi, ni = cands.index(tgt), cands.index(rk[0])
                            w = 1.5 if is_undo else 1.0
                            lin.update(feats[pi], feats[ni], weight=w, base_pos=bs[pi], base_neg=bs[ni])
                        if is_undo:
                            mem.record('d', rk[0], ctx, now=now)
                            mem.unrecord('d', rk[0], ctx)
                    elif lin is not None and len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                mem.record('d', tgt, ctx, now=now + 0.2)

        if mode is None:
            base_hits_all = hits
        wr = sum(1 for b, c in zip(base_hits_all, hits) if (not b) and c)
        rw = sum(1 for b, c in zip(base_hits_all, hits) if b and (not c))
        print(
            f"{label:<26} | {sum(hits):>2}/40 {sum(hits)/40:>2.0%} | {wr:>4} | {rw:>4} | "
            f"{by_tgt['的'][0]:>2}/{by_tgt['的'][1]:<2}  | "
            f"{by_tgt['都'][0]:>2}/{by_tgt['都'][1]:<2}  | "
            f"{by_tgt['do'][0]:>2}/{by_tgt['do'][1]:<2}"
        )

    # Also re-run Suite C (80 steps) across Orig / M0 / M1 / M2 / M3
    print('\n[Suite C (80 steps, pos_weight=0.25): Orig vs M0/M1/M2/M3]')
    print(f"{'Model':<26} | {'Total':>8} | {'w->r':>4} | {'r->w':>4} | {'d->的':>6} | {'d->都':>6} | {'d->do':>6}")
    print('-' * 82)
    stream = bor._build_chronological_stream()
    sc_base = []
    for mode, label in [(None, 'Orig (rerank.py)'), ('M0', '+C M0 (delta-margin)'),
                        ('M1', '+C M1 (total-margin)'), ('M2', '+C M2 (tot+diff-clamp)'),
                        ('M3', '+C M3 (tot+ai-decay)')]:
        mem = rerank.PersonalMemory()
        lin = OnlineLinearGeneral(mode=mode) if mode else None
        hits = []
        by_d = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
        for grp, code, ai, page, syl, ctx, tgt, is_undo, now, pre, noisy in stream:
            cands, bs, feats = bor._extract_page_candidates(ai, page, code, syl, ctx, mem, True, now, pre, rules=None)
            rk = _rank(cands, bs, feats, lin)
            ok = bool(rk) and rk[0] == tgt
            hits.append(ok)
            if code == 'd' and tgt in by_d:
                by_d[tgt][1] += 1
                if ok:
                    by_d[tgt][0] += 1
            chosen = tgt
            if noisy and len(rk) >= 2:
                chosen = rk[1] if rk[0] == tgt else rk[0]
            if rk and chosen in cands:
                if rk[0] != chosen:
                    if lin is not None:
                        pi, ni = cands.index(chosen), cands.index(rk[0])
                        w = 1.5 if is_undo else 1.0
                        lin.update(feats[pi], feats[ni], weight=w, base_pos=bs[pi], base_neg=bs[ni])
                    if is_undo:
                        mem.record(code, rk[0], ctx, now=now)
                        mem.unrecord(code, rk[0], ctx)
                elif lin is not None and len(rk) >= 2:
                    pi, ni = cands.index(rk[0]), cands.index(rk[1])
                    lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
            mem.record(code, chosen, ctx, now=now + 0.2)
        if mode is None:
            sc_base = hits
        wr = sum(1 for b, c in zip(sc_base, hits) if (not b) and c)
        rw = sum(1 for b, c in zip(sc_base, hits) if b and (not c))
        print(
            f"{label:<26} | {sum(hits):>2}/80 {sum(hits)/80:>2.0%} | {wr:>4} | {rw:>4} | "
            f"{by_d['的'][0]:>2}/{by_d['的'][1]:<2}  | "
            f"{by_d['都'][0]:>2}/{by_d['都'][1]:<2}  | "
            f"{by_d['do'][0]:>2}/{by_d['do'][1]:<2}"
        )


# ----------------------------------------------------------------------
# Part 3: Real 32-bit Rime Pages — 4-char Idioms vs True 3-4 Word Phrases
# ----------------------------------------------------------------------
def run_part3_real_rime_phrases(ext: Prod2BExtractor):
    print('\n======================================================================')
    print('PART 3: Real 32-bit Rime Pages — 4-Char Idioms vs True 3-4 Word Phrases')
    print('======================================================================')

    # (code, syl, target, ctx_first, ctx_new)
    group_3a_idioms = [
        ('rgzn', False, '人工智能', '未来十年最重要的赛道是', '这家研究院深耕多年专注于'),
        ('jqxx', False, '机器学习', '这门课重点讲统计推断和', '我们用传统算法做特征工程和'),
        ('sdxx', False, '深度学习', '买了新显卡主要是为了跑', '基于神经网络框架做视觉和'),
        ('bksy', False, '不可商用', '这份开源协议明确写了个人免费', '请注意这批素材仅限学习交流'),
        ('yjld', False, '研究力度', '公司决定继续加大在底层芯片的', '今年预算重点倾斜在前沿技术'),
        ('sbgb', False, '事倍功半', '如果方向选错了光靠熬夜只会', '工具没配好就硬写脚本往往会'),
        ('sssd', False, '瞬时速度', '物理题要求算出小球落地时的', '雷达测出赛车过弯那一刻的'),
        ('hwyw', False, '毫无意外', '实力差距这么大最终结果果然', '这支冠军队伍再次晋级简直'),
    ]

    group_3b_phrase_abbr = [
        ('wjdbc', False, '我觉得不错', '看完你发过来的原型图', '试了一下这个新输入法'),
        ('jtwmq', False, '今天我们去', '天气放晴了刚好周末', '下班早的话安排一下'),
        ('nzdsm', False, '能做到什么', '我想看看这块显卡到底', '你先测一下这套方案'),
        ('xzmyd', False, '现在没有的', '把以后需要的功能和', '对照清单补齐那些'),
        ('bzdzy', False, '不知道怎样', '面对这个报错日志我真', '换了新版本之后完全'),
        ('zggnh', False, '这个功能很', '实际用下来我发现', '用户反馈最多的是'),
        ('mtswk', False, '明天上午开', '会议室已经订好了', '关于评审会改到'),
        ('wjxq',  False, '我就想去',   '放假了憋在家里太闷', '趁着打折机票便宜'),
    ]

    group_3c_phrase_full = [
        ('wojuedebucuo',      False, '我觉得不错',   '看完你发过来的原型图', '试了一下这个新输入法'),
        ('jintianwomenqu',    False, '今天我们去',   '天气放晴了刚好周末',   '下班早的话安排一下'),
        ('nizhidaoshenme',    False, '你知道什么',   '关于这个项目的内情',   '先跟我说说目前'),
        ('xianzaimeiyoude',   False, '现在没有的',   '把以后需要的功能和',   '对照清单补齐那些'),
        ('buzhidaozenmeyang', False, '不知道怎么样', '换了新架构之后效果',   '还没跑完压测实在'),
        ('zhegegongnenghen',  False, '这个功能很',   '实际用下来我发现',     '用户反馈最多的是'),
        ('mingtianshangwukai',False, '明天上午开',   '会议室已经订好了',     '关于评审会改到'),
        ('wojiuxiangqu',      False, '我就想去',     '放假了憋在家里太闷',   '趁着打折机票便宜'),
    ]

    all_c = set()
    for grp in (group_3a_idioms, group_3b_phrase_abbr, group_3c_phrase_full):
        for _code, _syl, _tgt, c1, c2 in grp:
            all_c.add(c1)
            all_c.add(c2)
    ext.prefetch_prod(sorted(all_c))

    for gname, items in [
        ('Group 3A: 4-Char Compounds (abbrev, real Rime)', group_3a_idioms),
        ('Group 3B: True 3-4 Word Phrases (abbrev, real Rime)', group_3b_phrase_abbr),
        ('Group 3C: True 3-4 Word Phrases (full pinyin, real Rime)', group_3c_phrase_full),
    ]:
        print(f'\n--- {gname} (N={len(items)}) ---')
        # Check pre-rerank Pool Recall on First appearance (Rime Top-8 union 2B AI)
        rime_in = 0
        pool_in = 0
        missing = []
        for code, syl, tgt, c1, _c2 in items:
            page = REAL_RIME_PAGES[code]
            ai = ext.prod_cache[c1]
            cands, _, _ = _extract_page(ai, page, code, syl, c1, rerank.PersonalMemory(), 1_700_040_000.0)
            if tgt in page:
                rime_in += 1
            if tgt in cands:
                pool_in += 1
            else:
                missing.append(f'{code}->{tgt}')
        print(f'  Pre-rerank Recall: Rime_Top8={rime_in}/{len(items)}, Final_Pool(Rime+2B_AI)={pool_in}/{len(items)}'
              + (f' | Missing: {", ".join(missing)}' if missing else ''))

        print(f"  {'Model':<24} | {'First':>8} | {'NewCtx':>8} | {'Repeat':>8}")
        print('  ' + '-' * 58)
        for mode, label in [(None, 'Orig (rerank.py)'), ('M0', '+C M0 (delta-margin)'),
                            ('M1', '+C M1 (total-margin)'), ('M2', '+C M2 (tot+diff-clamp)')]:
            mem = rerank.PersonalMemory()
            lin = OnlineLinearGeneral(mode=mode) if mode else None
            stage_hits = {'first': 0, 'new_ctx': 0, 'repeat': 0}
            ts = 0
            # Stage 1: First (ctx_first) -> learn
            # Stage 2: New context (ctx_new) -> learn
            # Stage 3: Exact repeat (ctx_first) -> eval
            for stage, ctx_idx in (('first', 3), ('new_ctx', 4), ('repeat', 3)):
                for item in items:
                    code, syl, tgt, c1, c2 = item
                    ctx = c1 if ctx_idx == 3 else c2
                    page = REAL_RIME_PAGES[code]
                    ai = ext.prod_cache[ctx]
                    now = 1_700_040_000.0 + ts * 5.0
                    ts += 1
                    cands, bs, feats = _extract_page(ai, page, code, syl, ctx, mem, now, base_gap=0.12)
                    rk = _rank(cands, bs, feats, lin)
                    if rk and rk[0] == tgt:
                        stage_hits[stage] += 1
                    if stage != 'repeat':
                        if lin is not None and rk and tgt in cands:
                            if rk[0] != tgt:
                                pi, ni = cands.index(tgt), cands.index(rk[0])
                                lin.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                            elif len(rk) >= 2:
                                pi, ni = cands.index(rk[0]), cands.index(rk[1])
                                lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                        if tgt in cands:
                            mem.record(code, tgt, ctx, now=now + 0.2)
            n = len(items)
            print(f"  {label:<24} | {stage_hits['first']:>2}/{n:<2} {stage_hits['first']/n:>3.0%} | "
                  f"{stage_hits['new_ctx']:>2}/{n:<2} {stage_hits['new_ctx']/n:>3.0%} | "
                  f"{stage_hits['repeat']:>2}/{n:<2} {stage_hits['repeat']/n:>3.0%}")


def main():
    print('Loading Qwen3.5-2B-Base-Q4_K_M on Vulkan...', flush=True)
    t0 = time.perf_counter()
    ext = Prod2BExtractor()
    print(f'Loaded in {(time.perf_counter() - t0)*1000:.1f} ms', flush=True)
    try:
        run_part1_prod_68(ext)
        run_part2_d_stress_and_suite_c(ext)
        run_part3_real_rime_phrases(ext)
    finally:
        ext.close()


if __name__ == '__main__':
    main()
