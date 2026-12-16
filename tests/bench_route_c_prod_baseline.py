"""Offline Route C production-baseline benchmark aligned with ime_worker.py (InitialIndex.spelling).

Strictly offline — does NOT modify any live IME file (ime.py, rerank.py, ime_worker.py, native_predict.py).

Implements Codex's exact verification protocol:
  0. Worker parity check:
     - Uses Predictor(model=2) with set_embeddings(False) + capture_distribution=True + InitialIndex.spelling()
       and syllable = (code in index.syllables), matching ime_worker.py.
     - Automatically verifies exact parity (words, probs, syllable flag) against ime_worker.WorkerSession
       across multiple codes on the same context.
  1. 68-step production baseline (emb=False) with real InitialIndex.spelling():
     - Evaluates BOTH visible page size count=5 (real IME default) and count=8.
     - Reports exact per-step w->r, r->w, Net, and flip lists separately for base_gap=0.12 and 0.18.
  2. Real 2B (emb=False) 'd -> 的 / 都 / do' 40-step alternating stress + 20-seed (800-step) shuffled stress:
     - Compares Orig vs M0 / M1 / M2 / M3.
     - Traces the exact remaining failure of 'd -> 的' (in-pool status, AI reply, winner, scores).
  3. Real 32-bit Rime candidate pages — strictly paired 3A / 3B / 3C (8/8 identical targets & contexts for 3B & 3C):
     - Reports per-stage pre-rerank Pool Recall (First / NewCtx / Repeat).
     - Prints exact M2 vs Orig flip details (including any r->w flips on 3A repeat / 3B new_ctx).
"""
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import _paths
_paths.setup()

import native_predict as npred
from initial_index import InitialIndex
import ime_worker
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
    # True 3-4 word phrases (abbrev) — strictly paired with full pinyin below
    'wjdbc':  ['我觉得不错', '五角对臂虫', '我谨代表', '外交代表', '我觉得吧', '我觉得把', '我九点半', '我觉得'],
    'jtwmq':  ['今天我们却', '进退无门', '今天我们', '据台湾', '交通网', '交通委', '集体舞', '局团委'],
    'nzdsm':  ['你知道什么', '能做到什么', '能做点什么', '你在等什么', '你在读书吗', '那只大手', '你早点说', '你长得帅'],
    'xzmyd':  ['现在没有的', '现在没有', '想怎么样', '瞎子摸鱼', '西直门', '徐志摩', '学子们', '旋转门'],
    'bzdzmy': ['不知道怎么一', '不知道怎么', '标准电阻', '备战打仗', '抱着肚子', '本站地址', '边张搭子', '标准地址'],
    'zggnh':  ['这个功能或', '这个功能', '这个概念', '中国姑娘', '这个怪你', '在各个', '做广告', '在改革'],
    'mtswk':  ['每天孙悟空', '明天上午', '美腿丝袜', '妙探神威', '每天上', '马蹄声', '没听说', '马桶塞'],
    'wjxq':   ['望江校区', '温江校区', '我就想起', '我就想', '无极限', '五角星', '王稼祥', '外交学'],
    # True 3-4 word phrases (full pinyin)
    'wojuedebucuo':       ['我觉得不错', '我觉得', '我觉', '我绝', '莴苣', '卧具', '蜗居', '我局'],
    'jintianwomenqu':     ['今天我们去', '今天我们', '今天', '金田', '浸提', '近体', '进', '今'],
    'nizhidaoshenme':     ['你知道什么', '你知道', '你只', '你知', '拟制', '溺职', '你', '尼'],
    'xianzaimeiyoude':    ['现在没有的', '现在没有', '现在', '先在', '陷在', '贤哉', '先', '现'],
    'buzhidaozenmeyang':  ['不知道怎么样', '不知道怎么', '不知道', '不知', '布置', '不止', '不只', '不值'],
    'zhegegongnenghen':   ['这个功能很', '这个功能', '这个', '这歌', '这', '着', '者', '折'],
    'mingtianshangwukai': ['明天上午开', '明天上午', '明天', '命题', '明体', '明', '名', '命'],
    'wojiuxiangqu':       ['我就想去', '我就想', '我就像', '我就洗', '我就', '我', '握', '窝'],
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
            margin = (base_pos + self.delta(phi_pos)) - (base_neg + self.delta(phi_neg))

        scale_t = 1.0 if self.mode == 'M0' else 4.0
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin * scale_t))))

        eff_w = weight
        if self.mode == 'M3':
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
            induced = sum(g * d for g, d in zip(grads, diff))
            if induced > self.max_step_diff and induced > 1e-9:
                ratio = self.max_step_diff / induced
                grads = [g * ratio for g in grads]

        for i in range(len(self.w)):
            self.w[i] += grads[i]


class WorkerAligned2BExtractor:
    """Production-aligned (emb=False) 2B Vulkan extractor using InitialIndex.spelling()."""

    def __init__(self):
        self.eng = npred.Predictor(model=2)
        self.set_emb = npred.bind('set_embeddings', None, npred.P, npred.B)
        self.set_emb(self.eng.ctx, False)
        self.index = InitialIndex(self.eng)
        self.dist_cache = {}
        self.spelling_cache = {}

    def _get_dist(self, ctx):
        if ctx not in self.dist_cache:
            self.eng.reset()
            self.eng.distribution = None
            self.eng.capture_distribution = True
            self.eng.predict(ctx)
            weights, total = self.eng.distribution
            self.dist_cache[ctx] = (weights.copy(), float(total))
        return self.dist_cache[ctx]

    def get_spelling(self, ctx, code, count=8, mode=2):
        key = (ctx, code, count, mode)
        if key not in self.spelling_cache:
            if ctx:
                weights, total = self._get_dist(ctx)
                raw = self.index.spelling(code, weights, total, count, mode)
                items = [[w, float(p)] for w, p in raw]
            else:
                items = []
            syl = (code in self.index.syllables)
            self.spelling_cache[key] = (items, syl)
        return self.spelling_cache[key]

    def verify_worker_parity(self):
        """Verify exact parity with ime_worker.WorkerSession across multiple codes on the same context."""
        def _dummy_opts():
            return {'model': 2, 'lora': 0, 'learning': 0, 'count': 8, 'short': 0, 'personal': 0}

        sess = ime_worker.WorkerSession(self.eng, self.index, _dummy_opts())
        ctx = '看完你发过来的原型图'
        codes = ['d', 'mx', 'sj', 'wjdbc', 'wojuedebucuo']
        # Prime worker cached distribution for ctx via handle(initials=True, prefetch=True)
        sess.handle_request({'context': ctx, 'initials': True, 'prefetch': True}, read_opts=_dummy_opts)
        checked = 0
        for code in codes:
            w_rep = sess.handle_request(
                {'context': ctx, 'spelling': code, 'count': 8, 'mode': 2, 'mixed': True, 'learning': False},
                read_opts=_dummy_opts,
            )
            w_items = [[w, float(p)] for w, p in w_rep['items']]
            w_syl = bool(w_rep['syllable'])
            b_items, b_syl = self.get_spelling(ctx, code, count=8, mode=2)
            assert w_syl == b_syl, f'Syllable mismatch for {code}: worker={w_syl} bench={b_syl}'
            assert [x[0] for x in w_items] == [x[0] for x in b_items], (
                f'Word mismatch for {code}: worker={w_items} bench={b_items}'
            )
            for (_, p1), (_, p2) in zip(w_items, b_items):
                assert abs(p1 - p2) < 1e-6, f'Prob mismatch for {code}: {p1} vs {p2}'
            checked += 1
        print(f'[Worker Parity Check] PASS ({checked}/{len(codes)} codes on fixed context match WorkerSession 100%)')

    def close(self):
        self.eng.close()


def _extract_page_visible(ai_items, page, code, syl, ctx, mem, now, base_gap=0.12, count=8, pre=''):
    """Extract candidates restricted to actual visible page size `count`."""
    vis_rime = list(page[:count])
    raw_out = rerank.rerank(
        ai_items, vis_rime, code=code, syllable=syl, count=count,
        context=ctx, memory=mem, learning_on=True, now=now,
        dynamic=True, preedit=pre, rules=None,
    )
    cands = []
    seen = set()
    for item in raw_out:
        w = item[0].lstrip() if isinstance(item, list) else item.lstrip()
        if w and w not in seen:
            seen.add(w)
            cands.append(w)
    cands = cands[:count]

    # Build frozen 20-dim features identically to bench_online_ranker.py
    ai_map = {}
    ai_rank_map = {}
    for idx, it in enumerate(ai_items or ()):
        w = (it[0] if isinstance(it, (list, tuple)) else it).lstrip()
        p = float(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 else 0.0
        if w and w not in ai_map:
            ai_map[w] = p
            ai_rank_map[w] = idx
    rime_rank_map = {}
    for idx, w in enumerate(vis_rime):
        wl = w.lstrip()
        if wl and wl not in rime_rank_map:
            rime_rank_map[wl] = idx

    from input_methods.suixie import en_dict
    norm_code = (code or '').lower()
    is_single_init = 1.0 if len(norm_code) == 1 else 0.0
    is_abbrev = 1.0 if (2 <= len(norm_code) <= 4 and not syl and norm_code.isalpha()) else 0.0
    eng_ctx = 1.0 if en_dict.is_english_context(ctx) else 0.0
    top_ai_p = max(ai_map.values()) if ai_map else 0.0
    low_ai_conf = 1.0 if (0.0 < top_ai_p < 0.15) else 0.0

    feats = []
    bscores = []
    for idx, w in enumerate(cands):
        bscores.append(1.0 - base_gap * idx)
        has_ai = 1.0 if w in ai_map else 0.0
        ai_p = ai_map.get(w, 0.0)
        ai_log_norm = (1.0 - math.log(max(ai_p, 1e-4)) / math.log(1e-4)) if has_ai else 0.0
        ai_r_inv = (1.0 / (ai_rank_map[w] + 1.0)) if has_ai else 0.0
        has_rime = 1.0 if w in rime_rank_map else 0.0
        rime_r = rime_rank_map.get(w, -1)
        rime_r_inv = (1.0 / (rime_r + 1.0)) if has_rime else 0.0
        rime_top1 = 1.0 if rime_r == 0 else 0.0
        is_ascii = 1.0 if (w.isascii() and any(ch.isalpha() for ch in w)) else 0.0
        pers_f, pers_r = mem.score(norm_code, w, context=ctx, now=now)
        ctx_m = mem.context_match(norm_code, w, context=ctx)
        wlen_norm = min(len(w), 6) / 6.0
        has_mem = 1.0 if (pers_f > 0.0 or pers_r > 0.0) else 0.0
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
# Part 1: 68-step Production Baseline (InitialIndex.spelling, count=5 & 8)
# ----------------------------------------------------------------------
def run_part1_68_aligned(ext: WorkerAligned2BExtractor):
    print('\n===========================================================================')
    print('PART 1: 68-Step Production Baseline (InitialIndex.spelling, emb=False)')
    print('===========================================================================')

    def _run_68(mode=None, base_gap=0.12, count=8):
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
            ai, syl = ext.get_spelling(ctx, code, count=count, mode=2)
            cands, bs, feats = _extract_page_visible(ai, page, code, syl, ctx, mem, now + idx * 5.0, base_gap, count)
            rk = _rank(cands, bs, feats, lin)
            if rk and pos_w in cands:
                if lin is not None:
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
                ai, syl = ext.get_spelling(te, code, count=count, mode=2)
                cands, bs, feats = _extract_page_visible(ai, page, code, syl, te, mem, t_eval, base_gap, count)
                rk = _rank(cands, bs, feats, lin)
                top = rk[0] if rk else ''
                records.append(('g1_suffix', code, w, top, top == w, w in cands))

        for code, page, ctx, tgt in NOVEL_COLLOCATION_TESTS:
            ai, syl = ext.get_spelling(ctx, code, count=count, mode=2)
            cands, bs, feats = _extract_page_visible(ai, page, code, syl, ctx, mem, t_eval, base_gap, count)
            rk = _rank(cands, bs, feats, lin)
            top = rk[0] if rk else ''
            records.append(('g2_novel', code, tgt, top, top == tgt, tgt in cands))

        # G3
        mem3 = rerank.PersonalMemory()
        lin3 = OnlineLinearGeneral(mode=mode) if mode else None
        for rnd in (1, 2):
            for idx, (code, _syl, page, ctx, tgt) in enumerate(PHRASE_34_CASES):
                t_now = 1_700_010_000.0 + (rnd * 100 + idx) * 5.0
                ai, syl = ext.get_spelling(ctx, code, count=count, mode=2)
                cands, bs, feats = _extract_page_visible(ai, page, code, syl, ctx, mem3, t_now, base_gap, count)
                rk = _rank(cands, bs, feats, lin3)
                top = rk[0] if rk else ''
                records.append((f'g3_r{rnd}', code, tgt, top, top == tgt, tgt in cands))
                if rk and tgt in cands:
                    if lin3 is not None:
                        if rk[0] != tgt:
                            pi, ni = cands.index(tgt), cands.index(rk[0])
                            lin3.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                        elif len(rk) >= 2:
                            pi, ni = cands.index(rk[0]), cands.index(rk[1])
                            lin3.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem3.record(code, tgt, ctx, now=t_now + 0.2)

        # G4
        mem4 = rerank.PersonalMemory()
        lin4 = OnlineLinearGeneral(mode=mode) if mode else None
        ts = 0
        for _rep in range(3):
            for code, _syl, page, oc, ow, _, _, _ in REVERSE_STRESS_ITEMS:
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                ai, syl = ext.get_spelling(oc, code, count=count, mode=2)
                cands, bs, feats = _extract_page_visible(ai, page, code, syl, oc, mem4, t_now, base_gap, count)
                rk = _rank(cands, bs, feats, lin4)
                if rk and ow in cands:
                    if lin4 is not None:
                        if rk[0] != ow:
                            pi, ni = cands.index(ow), cands.index(rk[0])
                            lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                        elif len(rk) >= 2:
                            pi, ni = cands.index(rk[0]), cands.index(rk[1])
                            lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem4.record(code, ow, oc, now=t_now + 0.2)

        for phase in ('first', 'repeat'):
            for code, _syl, page, _, _, c1, c2, nw in REVERSE_STRESS_ITEMS:
                ctx = c1 if phase == 'first' else c2
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                ai, syl = ext.get_spelling(ctx, code, count=count, mode=2)
                cands, bs, feats = _extract_page_visible(ai, page, code, syl, ctx, mem4, t_now, base_gap, count)
                rk = _rank(cands, bs, feats, lin4)
                top = rk[0] if rk else ''
                records.append((f'g4_{phase}', code, nw, top, top == nw, nw in cands))
                if rk and nw in cands:
                    if lin4 is not None:
                        if rk[0] != nw:
                            pi, ni = cands.index(nw), cands.index(rk[0])
                            lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                        elif len(rk) >= 2:
                            pi, ni = cands.index(rk[0]), cands.index(rk[1])
                            lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem4.record(code, nw, ctx, now=t_now + 0.2)
        return records

    for count in (5, 8):
        for gap in (0.12, 0.18):
            base = _run_68(mode=None, base_gap=gap, count=count)
            in_pool = sum(r[5] for r in base)
            print(f"\n--- Visible count={count}, base_gap={gap:.2f} (Pool={in_pool}/68, Orig={sum(r[4] for r in base)}/68) ---")
            print(f"{'Model':<24} | {'Top1':>9} | {'w->r':>4} | {'r->w':>4} | {'Net':>4} | Flips")
            print('-' * 98)
            for mode, label in [('M0', '+C M0 (delta-margin)'), ('M1', '+C M1 (total-margin)'),
                                ('M2', '+C M2 (tot+diff-clamp)'), ('M3', '+C M3 (tot+ai-decay)')]:
                cur = _run_68(mode=mode, base_gap=gap, count=count)
                wr = [f"{b[0]}:{b[1]}({b[3]}->{c[3]})" for b, c in zip(base, cur) if (not b[4]) and c[4]]
                rw = [f"{b[0]}:{b[1]}({b[3]}->{c[3]})" for b, c in zip(base, cur) if b[4] and (not c[4])]
                t1 = sum(r[4] for r in cur)
                print(f"{label:<24} | {t1:>2}/68 {t1/68:>3.0%} | {len(wr):>4} | {len(rw):>4} | {len(wr)-len(rw):>+4} | "
                      f"WR={wr} RW={rw}")


# ----------------------------------------------------------------------
# Part 2: Real 2B (InitialIndex.spelling) 'd' 40-step + 20-seed 800-step + '的' failure trace
# ----------------------------------------------------------------------
def run_part2_d_aligned(ext: WorkerAligned2BExtractor):
    print('\n===========================================================================')
    print('PART 2: Real 2B (InitialIndex.spelling) d->的/都/do + 20-Seed 800-Step')
    print('===========================================================================')

    d_patterns = [
        ('de_norm1', '我觉得这个', '的', True),
        ('du_norm1', '我们大家', '都', False),
        ('do_en1',   'I want to ', 'do', False),
        ('de_norm2', '这是我昨天刚买', '的', True),
        ('du_norm2', '他们几个人', '都', False),
        ('do_en2',   'What should we ', 'do', False),
        ('de_adv',   '我们大家一起买', '的', True),
        ('du_adv',   '我觉得今天大家', '都', True),
    ]
    d_page = REAL_RIME_PAGES['d']

    print('\n[Real 2B InitialIndex.spelling("d") Top-5 AI predictions]')
    for tag, ctx, tgt, _ in d_patterns:
        items, syl = ext.get_spelling(ctx, 'd', count=8, mode=2)
        print(f"  {tag:<9} tgt={tgt:<2} | ctx={ctx!r:<18} | AI_d={[(w, round(p, 4)) for w, p in items[:5]]}")

    def _run_d_stream(seq, mode=None, count=8, trace_de_fail=False):
        mem = rerank.PersonalMemory()
        lin = OnlineLinearGeneral(mode=mode) if mode else None
        hits = []
        by_tgt = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
        for step, (tag, ctx, tgt, is_undo) in enumerate(seq):
            now = 1_700_030_000.0 + step * 5.0
            ai, syl = ext.get_spelling(ctx, 'd', count=count, mode=2)
            cands, bs, feats = _extract_page_visible(ai, d_page, 'd', syl, ctx, mem, now, base_gap=0.12, count=count)
            rk = _rank(cands, bs, feats, lin)
            ok = bool(rk) and rk[0] == tgt
            hits.append(ok)
            by_tgt[tgt][1] += 1
            if ok:
                by_tgt[tgt][0] += 1
            if trace_de_fail and tgt == '的' and not ok:
                print(f"  [TRACE d->的 FAIL] step={step:02d} tag={tag} ctx={ctx!r} | in_pool={tgt in cands} | "
                      f"cands={cands} | rk={rk[:4]} | AI_d={[(w, round(p, 4)) for w, p in ai[:4]]}")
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
        return hits, by_tgt

    fixed_seq = d_patterns * 5
    for count in (5, 8):
        print(f"\n[Fixed 40-step d-stress, visible count={count}]")
        print(f"{'Model':<24} | {'Total':>8} | {'w->r':>4} | {'r->w':>4} | {'d->的':>6} | {'d->都':>6} | {'d->do':>6}")
        print('-' * 78)
        base_h, _ = _run_d_stream(fixed_seq, mode=None, count=count, trace_de_fail=(count == 8))
        for mode, label in [(None, 'Orig (rerank.py)'), ('M0', '+C M0 (delta-margin)'),
                            ('M1', '+C M1 (total-margin)'), ('M2', '+C M2 (tot+diff-clamp)'),
                            ('M3', '+C M3 (tot+ai-decay)')]:
            h, bt = _run_d_stream(fixed_seq, mode=mode, count=count, trace_de_fail=(count == 8 and mode == 'M2'))
            wr = sum(1 for b, c in zip(base_h, h) if (not b) and c)
            rw = sum(1 for b, c in zip(base_h, h) if b and (not c))
            print(f"{label:<24} | {sum(h):>2}/40 {sum(h)/40:>2.0%} | {wr:>4} | {rw:>4} | "
                  f"{bt['的'][0]:>2}/{bt['的'][1]:<2}  | {bt['都'][0]:>2}/{bt['都'][1]:<2}  | {bt['do'][0]:>2}/{bt['do'][1]:<2}")

    # 20-seed shuffled 800-step check (visible count=8 and count=5)
    for count in (5, 8):
        print(f"\n[20-Seed Shuffled 800-step d-stress, visible count={count}]")
        print(f"{'Model':<24} | {'Total':>9} | {'w->r':>4} | {'r->w':>4} | {'d->的':>7} | {'d->都':>7} | {'d->do':>7}")
        print('-' * 82)
        seqs = []
        for s in range(20):
            rng = random.Random(s)
            seq = []
            for _ in range(5):
                seq.extend(rng.sample(d_patterns, len(d_patterns)))
            seqs.append(seq)
        base_all = []
        for seq in seqs:
            bh, _ = _run_d_stream(seq, mode=None, count=count)
            base_all.extend(bh)
        for mode, label in [(None, 'Orig (rerank.py)'), ('M0', '+C M0'), ('M1', '+C M1'), ('M2', '+C M2'), ('M3', '+C M3')]:
            tot_h = []
            bt_sum = {'的': [0, 0], '都': [0, 0], 'do': [0, 0]}
            for seq in seqs:
                h, bt = _run_d_stream(seq, mode=mode, count=count)
                tot_h.extend(h)
                for k in bt_sum:
                    bt_sum[k][0] += bt[k][0]
                    bt_sum[k][1] += bt[k][1]
            wr = sum(1 for b, c in zip(base_all, tot_h) if (not b) and c)
            rw = sum(1 for b, c in zip(base_all, tot_h) if b and (not c))
            print(f"{label:<24} | {sum(tot_h):>3}/800 {sum(tot_h)/800:>2.0%} | {wr:>4} | {rw:>4} | "
                  f"{bt_sum['的'][0]:>3}/{bt_sum['的'][1]:<3} | {bt_sum['都'][0]:>3}/{bt_sum['都'][1]:<3} | "
                  f"{bt_sum['do'][0]:>3}/{bt_sum['do'][1]:<3}")


# ----------------------------------------------------------------------
# Part 3: Strictly Paired 3A / 3B / 3C (Real 32-bit Rime + InitialIndex.spelling)
# ----------------------------------------------------------------------
def run_part3_paired_phrases(ext: WorkerAligned2BExtractor):
    print('\n===========================================================================')
    print('PART 3: Strictly Paired Real-Rime Phrases (InitialIndex.spelling, count=8)')
    print('===========================================================================')

    group_3a = [
        ('rgzn', '人工智能', '未来十年最重要的赛道是', '这家研究院深耕多年专注于'),
        ('jqxx', '机器学习', '这门课重点讲统计推断和', '我们用传统算法做特征工程和'),
        ('sdxx', '深度学习', '买了新显卡主要是为了跑', '基于神经网络框架做视觉和'),
        ('bksy', '不可商用', '这份开源协议明确写了个人免费', '请注意这批素材仅限学习交流'),
        ('yjld', '研究力度', '公司决定继续加大在底层芯片的', '今年预算重点倾斜在前沿技术'),
        ('sbgb', '事倍功半', '如果方向选错了光靠熬夜只会', '工具没配好就硬写脚本往往会'),
        ('sssd', '瞬时速度', '物理题要求算出小球落地时的', '雷达测出赛车过弯那一刻的'),
        ('hwyw', '毫无意外', '实力差距这么大最终结果果然', '这支冠军队伍再次晋级简直'),
    ]

    # 100% strictly paired targets and contexts between 3B (abbrev) and 3C (full pinyin)
    paired_3bc = [
        ('wjdbc',  'wojuedebucuo',       '我觉得不错',   '看完你发过来的原型图', '试了一下这个新输入法'),
        ('jtwmq',  'jintianwomenqu',     '今天我们去',   '天气放晴了刚好周末',   '下班早的话安排一下'),
        ('nzdsm',  'nizhidaoshenme',     '你知道什么',   '关于这个项目的内情',   '先跟我说说目前'),
        ('xzmyd',  'xianzaimeiyoude',    '现在没有的',   '把以后需要的功能和',   '对照清单补齐那些'),
        ('bzdzmy', 'buzhidaozenmeyang',  '不知道怎么样', '换了新架构之后效果',   '还没跑完压测实在'),
        ('zggnh',  'zhegegongnenghen',   '这个功能很',   '实际用下来我发现',     '用户反馈最多的是'),
        ('mtswk',  'mingtianshangwukai', '明天上午开',   '会议室已经订好了',     '关于评审会改到'),
        ('wjxq',   'wojiuxiangqu',       '我就想去',     '放假了憋在家里太闷',   '趁着打折机票便宜'),
    ]
    group_3b = [(ab, tgt, c1, c2) for ab, _fp, tgt, c1, c2 in paired_3bc]
    group_3c = [(fp, tgt, c1, c2) for _ab, fp, tgt, c1, c2 in paired_3bc]

    for gname, items in [
        ('Group 3A: 4-Char Compounds (abbrev, real Rime)', group_3a),
        ('Group 3B: True 3-4 Word Phrases (abbrev, real Rime)', group_3b),
        ('Group 3C: True 3-4 Word Phrases (full pinyin, real Rime)', group_3c),
    ]:
        print(f'\n--- {gname} (N={len(items)}) ---')
        stage_runs = {}
        for mode, label in [(None, 'Orig (rerank.py)'), ('M1', '+C M1 (total-margin)'), ('M2', '+C M2 (tot+diff-clamp)')]:
            mem = rerank.PersonalMemory()
            lin = OnlineLinearGeneral(mode=mode) if mode else None
            stage_res = {'first': [], 'new_ctx': [], 'repeat': []}
            ts = 0
            for stage, ctx_idx in (('first', 2), ('new_ctx', 3), ('repeat', 2)):
                for code, tgt, c1, c2 in items:
                    ctx = c1 if ctx_idx == 2 else c2
                    page = REAL_RIME_PAGES[code]
                    ai, syl = ext.get_spelling(ctx, code, count=8, mode=2)
                    now = 1_700_040_000.0 + ts * 5.0
                    ts += 1
                    cands, bs, feats = _extract_page_visible(ai, page, code, syl, ctx, mem, now, base_gap=0.12, count=8)
                    rk = _rank(cands, bs, feats, lin)
                    top = rk[0] if rk else ''
                    in_pool = (tgt in cands)
                    stage_res[stage].append((code, tgt, top, top == tgt, in_pool))
                    if stage != 'repeat' and in_pool:
                        if lin is not None and rk:
                            if rk[0] != tgt:
                                pi, ni = cands.index(tgt), cands.index(rk[0])
                                lin.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                            elif len(rk) >= 2:
                                pi, ni = cands.index(rk[0]), cands.index(rk[1])
                                lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                        mem.record(code, tgt, ctx, now=now + 0.2)
            stage_runs[mode] = (label, stage_res)

        # Print per-stage Pool Recall (from Orig)
        orig_res = stage_runs[None][1]
        rec_s = ', '.join(f"{st}={sum(r[4] for r in orig_res[st])}/{len(items)}" for st in ('first', 'new_ctx', 'repeat'))
        print(f'  Per-stage Pool Recall (in visible Top-8): {rec_s}')
        print(f"  {'Model':<24} | {'First':>8} | {'NewCtx':>8} | {'Repeat':>8}")
        print('  ' + '-' * 58)
        for mode in (None, 'M1', 'M2'):
            label, sr = stage_runs[mode]
            f1 = sum(r[3] for r in sr['first'])
            f2 = sum(r[3] for r in sr['new_ctx'])
            f3 = sum(r[3] for r in sr['repeat'])
            n = len(items)
            print(f"  {label:<24} | {f1:>2}/{n:<2} {f1/n:>3.0%} | {f2:>2}/{n:<2} {f2/n:>3.0%} | {f3:>2}/{n:<2} {f3/n:>3.0%}")

        # Print exact M2 vs Orig flip details per stage
        m2_res = stage_runs['M2'][1]
        for st in ('first', 'new_ctx', 'repeat'):
            wr = [f"{a[0]}({a[2]}->{b[2]})" for a, b in zip(orig_res[st], m2_res[st]) if (not a[3]) and b[3]]
            rw = [f"{a[0]}({a[2]}->{b[2]})" for a, b in zip(orig_res[st], m2_res[st]) if a[3] and (not b[3])]
            if wr or rw:
                print(f"  [M2 vs Orig {st}] WR={wr} RW={rw}")


def main():
    print('Loading Qwen3.5-2B-Base-Q4_K_M + InitialIndex on Vulkan (emb=False)...', flush=True)
    t0 = time.perf_counter()
    ext = WorkerAligned2BExtractor()
    print(f'Loaded in {(time.perf_counter() - t0)*1000:.1f} ms', flush=True)
    try:
        ext.verify_worker_parity()
        run_part1_68_aligned(ext)
        run_part2_d_aligned(ext)
        run_part3_paired_phrases(ext)
    finally:
        ext.close()


if __name__ == '__main__':
    main()
