"""Offline experiment:
  1. Decouple internal AI spelling fetch count (ai_fetch in {5, 8, 16, 24}) from visible page count=5.
     Measures source recall, post-rerank visible Top-5 recall, Top-1 accuracy, and spelling latency
     across:
       - Real 2B 'd -> 的 / 都 / do' 40-step stress + paired ('的' vs '的一个') on same context
       - Other single initials (w/s/z/b/j) + English context regressions
       - 68-step production baseline
  2. Feature contribution decomposition & single-feature ablation for M2 on the 68-step benchmark.
"""
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import _paths
_paths.setup()

from input_methods.suixie import rerank
import bench_route_c_prod_baseline as brc

FEAT_NAMES = [
    'has_ai', 'ai_log', 'ai_rinv', 'has_rime', 'rime_rinv', 'rime_top1',
    'is_ascii', 'pers_f', 'pers_r', 'ctx_m', 'wlen', 'has_mem',
    'sinit*ai_log', 'sinit*rime1', 'sinit*pers_f', 'eng*ascii', 'eng*ai_log',
    'abbr*pers_f', 'lowc*rime1', 'lowc*pers_f',
]


def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))]


def run_ai_fetch_decouple(ext: brc.WorkerAligned2BExtractor):
    print('\n===========================================================================')
    print('EXP 1: Decouple Internal AI Fetch (5 / 8 / 16 / 24) vs Visible Page Count=5')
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
    d_page = brc.REAL_RIME_PAGES['d']

    # Extra single-initial + English + paired ('的' vs '的一个') checks
    extra_checks = [
        ('pair_de',    'd', d_page, '这是我昨天刚买', '的'),
        ('pair_dyg',   'd', d_page, '这是我昨天刚买', '的一个'),
        ('en_w',       'w', ['我', '为', '无', '问', '完'], 'I think ', 'we'),
        ('en_s',       's', ['是', '上', '时', '说', '生'], 'You ', 'should'),
        ('zh_w',       'w', ['我', '为', '无', '问', '完'], '今天下午', '我'),
        ('zh_s',       's', ['是', '上', '时', '说', '生'], '我觉得这', '是'),
        ('zh_z',       'z', ['在', '这', '中', '着', '做'], '我们现', '在'),
        ('zh_b',       'b', ['不', '把', '被', '比', '本'], '我觉得这', '不'),
        ('zh_j',       'j', ['就', '将', '经', '进', '见'], '如果好了我们', '就'),
    ]

    print('\n[1A. Real 2B d-stress (40 steps, fixed order, Orig rerank.py, visible count=5)]')
    print(f"{'ai_fetch':>8} | {'SrcRec(都)':>10} | {'Vis5(都)':>9} | {'Top1(都)':>9} | {'Top1(的)':>9} | {'Top1(do)':>9} | {'Total':>8} | {'Spell P95(ms)':>13}")
    print('-' * 94)

    for ai_fetch in (5, 8, 16, 24):
        mem = rerank.PersonalMemory()
        src_du = vis_du = t1_du = t1_de = t1_do = tot = 0
        lat_ms = []
        step = 0
        for rnd in range(5):
            for tag, ctx, tgt, is_undo in d_patterns:
                now = 1_700_050_000.0 + step * 5.0
                step += 1
                weights, total = ext._get_dist(ctx)
                t0 = time.perf_counter()
                raw = ext.index.spelling('d', weights, total, ai_fetch, 2)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                ai = [[w, float(p)] for w, p in raw]
                syl = ('d' in ext.index.syllables)
                vis_rime = d_page[:5]
                src_words = {w.lstrip() for w, _ in ai} | set(vis_rime)
                cands, _, _ = brc._extract_page_visible(ai, d_page, 'd', syl, ctx, mem, now, base_gap=0.12, count=5)
                ok = bool(cands) and cands[0] == tgt
                if ok:
                    tot += 1
                if tgt == '都':
                    if tgt in src_words:
                        src_du += 1
                    if tgt in cands:
                        vis_du += 1
                    if ok:
                        t1_du += 1
                elif tgt == '的' and ok:
                    t1_de += 1
                elif tgt == 'do' and ok:
                    t1_do += 1
                if cands and tgt in cands:
                    if cands[0] != tgt and is_undo:
                        mem.record('d', cands[0], ctx, now=now)
                        mem.unrecord('d', cands[0], ctx)
                    mem.record('d', tgt, ctx, now=now + 0.2)
        print(f"{ai_fetch:>8} | {src_du:>5}/15   | {vis_du:>4}/15  | {t1_du:>4}/15  | "
              f"{t1_de:>4}/15  | {t1_do:>4}/10  | {tot:>2}/40 {tot/40:>2.0%} | {_pct(lat_ms, 95):>10.3f} ms")

    print('\n[1B. Extra Single-Initial / English / Paired ("的" vs "的一个") Checks (empty mem, visible count=5)]')
    for ai_fetch in (5, 8, 16, 24):
        hits = []
        misses = []
        for tag, code, page, ctx, tgt in extra_checks:
            ai, syl = ext.get_spelling(ctx, code, count=ai_fetch, mode=2)
            cands, _, _ = brc._extract_page_visible(ai, page, code, syl, ctx, rerank.PersonalMemory(), 1_700_060_000.0, count=5)
            ok = bool(cands) and cands[0] == tgt
            hits.append(ok)
            if not ok:
                misses.append(f"{tag}:{cands[0] if cands else ''}(want {tgt}, in5={tgt in cands})")
        print(f"  ai_fetch={ai_fetch:>2}: {sum(hits)}/{len(hits)} | misses={misses}")


def run_m2_feature_attribution(ext: brc.WorkerAligned2BExtractor):
    print('\n===========================================================================')
    print('EXP 2: M2 Feature Contribution Decomposition & Single-Feature Ablation (68-step)')
    print('===========================================================================')

    def _run_68_with_mask(mask_idx=None, dump_flips=False):
        """Run 68-step (count=8, gap=0.12) with optional zero-masked feature index."""
        def _mask(feats):
            if mask_idx is None:
                return feats
            out = []
            for f in feats:
                g = list(f)
                g[mask_idx] = 0.0
                out.append(g)
            return out

        records = []
        # G3 & G4 (where M2 had all 3 r->w flips: g3_r2:zmy, g4_first:xx, g4_first:cl)
        # Keep full 68 steps identical to bench_route_c_prod_baseline.py
        mem = rerank.PersonalMemory()
        lin = brc.OnlineLinearGeneral(mode='M2')
        train_items = []
        for code, page, _suf, (tr_a, _te_a, wa), (tr_b, _te_b, wb) in brc.SAME_SUFFIX_PAIRS:
            for t in tr_a:
                train_items.append((code, page, t, wa))
            for t in tr_b:
                train_items.append((code, page, t, wb))
        now = 1_700_000_000.0
        for idx, (code, page, ctx, pos_w) in enumerate(train_items):
            ai, syl = ext.get_spelling(ctx, code, count=8, mode=2)
            cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, ctx, mem, now + idx * 5.0, 0.12, 8)
            feats = _mask(feats)
            rk = brc._rank(cands, bs, feats, lin)
            if rk and pos_w in cands:
                if rk[0] != pos_w:
                    pi, ni = cands.index(pos_w), cands.index(rk[0])
                    lin.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                elif len(rk) >= 2:
                    pi, ni = cands.index(rk[0]), cands.index(rk[1])
                    lin.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                mem.record(code, pos_w, ctx, now=now + idx * 5.0 + 0.2)

        t_eval = 1_700_005_000.0
        for code, page, _suf, (_tr_a, te_a, wa), (_tr_b, te_b, wb) in brc.SAME_SUFFIX_PAIRS:
            for te, w in ((te_a, wa), (te_b, wb)):
                ai, syl = ext.get_spelling(te, code, count=8, mode=2)
                cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, te, mem, t_eval, 0.12, 8)
                feats = _mask(feats)
                rk = brc._rank(cands, bs, feats, lin)
                records.append(('g1', code, w, cands[0] if cands else '', rk[0] if rk else ''))
        for code, page, ctx, tgt in brc.NOVEL_COLLOCATION_TESTS:
            ai, syl = ext.get_spelling(ctx, code, count=8, mode=2)
            cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, ctx, mem, t_eval, 0.12, 8)
            feats = _mask(feats)
            rk = brc._rank(cands, bs, feats, lin)
            records.append(('g2', code, tgt, cands[0] if cands else '', rk[0] if rk else ''))

        # G3
        mem3 = rerank.PersonalMemory()
        lin3 = brc.OnlineLinearGeneral(mode='M2')
        for rnd in (1, 2):
            for idx, (code, _syl, page, ctx, tgt) in enumerate(brc.PHRASE_34_CASES):
                t_now = 1_700_010_000.0 + (rnd * 100 + idx) * 5.0
                ai, syl = ext.get_spelling(ctx, code, count=8, mode=2)
                cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, ctx, mem3, t_now, 0.12, 8)
                feats = _mask(feats)
                rk = brc._rank(cands, bs, feats, lin3)
                orig_top = cands[0] if cands else ''
                m2_top = rk[0] if rk else ''
                records.append((f'g3_r{rnd}', code, tgt, orig_top, m2_top))
                if dump_flips and orig_top == tgt and m2_top != tgt and m2_top in cands:
                    wi, ti = cands.index(m2_top), cands.index(tgt)
                    contribs = [(FEAT_NAMES[i], lin3.w[i] * (feats[wi][i] - feats[ti][i])) for i in range(len(FEAT_NAMES))]
                    contribs.sort(key=lambda x: abs(x[1]), reverse=True)
                    print(f"  [FLIP g3_r{rnd}:{code} {tgt}->{m2_top}] top contribs: "
                          + ', '.join(f"{n}={v:+.3f}" for n, v in contribs[:5]))
                if rk and tgt in cands:
                    if rk[0] != tgt:
                        pi, ni = cands.index(tgt), cands.index(rk[0])
                        lin3.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin3.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem3.record(code, tgt, ctx, now=t_now + 0.2)

        # G4
        mem4 = rerank.PersonalMemory()
        lin4 = brc.OnlineLinearGeneral(mode='M2')
        ts = 0
        for _rep in range(3):
            for code, _syl, page, oc, ow, _, _, _ in brc.REVERSE_STRESS_ITEMS:
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                ai, syl = ext.get_spelling(oc, code, count=8, mode=2)
                cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, oc, mem4, t_now, 0.12, 8)
                feats = _mask(feats)
                rk = brc._rank(cands, bs, feats, lin4)
                if rk and ow in cands:
                    if rk[0] != ow:
                        pi, ni = cands.index(ow), cands.index(rk[0])
                        lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem4.record(code, ow, oc, now=t_now + 0.2)
        for phase in ('first', 'repeat'):
            for code, _syl, page, _, _, c1, c2, nw in brc.REVERSE_STRESS_ITEMS:
                ctx = c1 if phase == 'first' else c2
                t_now = 1_700_020_000.0 + ts * 5.0
                ts += 1
                ai, syl = ext.get_spelling(ctx, code, count=8, mode=2)
                cands, bs, feats = brc._extract_page_visible(ai, page, code, syl, ctx, mem4, t_now, 0.12, 8)
                feats = _mask(feats)
                rk = brc._rank(cands, bs, feats, lin4)
                orig_top = cands[0] if cands else ''
                m2_top = rk[0] if rk else ''
                records.append((f'g4_{phase}', code, nw, orig_top, m2_top))
                if dump_flips and orig_top == nw and m2_top != nw and m2_top in cands:
                    wi, ti = cands.index(m2_top), cands.index(nw)
                    contribs = [(FEAT_NAMES[i], lin4.w[i] * (feats[wi][i] - feats[ti][i])) for i in range(len(FEAT_NAMES))]
                    contribs.sort(key=lambda x: abs(x[1]), reverse=True)
                    print(f"  [FLIP g4_{phase}:{code} {nw}->{m2_top}] top contribs: "
                          + ', '.join(f"{n}={v:+.3f}" for n, v in contribs[:5]))
                if rk and nw in cands:
                    if rk[0] != nw:
                        pi, ni = cands.index(nw), cands.index(rk[0])
                        lin4.update(feats[pi], feats[ni], weight=1.0, base_pos=bs[pi], base_neg=bs[ni])
                    elif len(rk) >= 2:
                        pi, ni = cands.index(rk[0]), cands.index(rk[1])
                        lin4.update(feats[pi], feats[ni], weight=0.25, base_pos=bs[pi], base_neg=bs[ni])
                    mem4.record(code, nw, ctx, now=t_now + 0.2)
        orig_t1 = sum(1 for r in records if r[3] == r[2])
        m2_t1 = sum(1 for r in records if r[4] == r[2])
        wr = sum(1 for r in records if r[3] != r[2] and r[4] == r[2])
        rw = sum(1 for r in records if r[3] == r[2] and r[4] != r[2])
        return orig_t1, m2_t1, wr, rw

    print('\n[2A. Exact Frozen-Weight Feature Contribution on M2 r->w Flips]')
    o0, m0, wr0, rw0 = _run_68_with_mask(None, dump_flips=True)
    print(f'  Baseline M2 (all 20 feats): Orig={o0}/68, M2={m0}/68 (w->r={wr0}, r->w={rw0})')

    print('\n[2B. Single-Feature Zero-Mask Ablation (replayed from scratch)]')
    for idx in (5, 7, 8, 10, 11, 17):
        _, m, wr, rw = _run_68_with_mask(idx, dump_flips=False)
        print(f"  Mask {FEAT_NAMES[idx]:<14}: M2={m}/68 (w->r={wr}, r->w={rw}, delta_vs_full={m-m0:+d})")


def main():
    ext = brc.WorkerAligned2BExtractor()
    try:
        run_ai_fetch_decouple(ext)
        run_m2_feature_attribution(ext)
    finally:
        ext.close()


if __name__ == '__main__':
    main()
