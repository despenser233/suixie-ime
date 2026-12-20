"""Real 2B Vulkan segmented-prediction entrypoint & 101-abbr A/B/C/D benchmark.

Privacy: Never prints personal text from cache records; outputs aggregate counts & timings only.

Usage (64-bit qwen35-env from repo root):
  python -B -X utf8 tests/bench_2b_segment.py --smoke
  python -B -X utf8 tests/bench_2b_segment.py --abbr101
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
IME_PY = ROOT / 'suixie-ime' / 'python'
for _p in (str(ROOT), str(IME_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ime_worker
from initial_index import InitialIndex
from native_predict import Predictor
from input_methods.suixie import incremental_decode, rerank, shadow_eval


BENCH_CACHE = (
    Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    / 'SuixieIME' / 'bench' / 'long_phrase_cache_v1.pkl'
)


def create_2b_worker_session(model_id=2):
    """Create a real 2B Vulkan Predictor + InitialIndex + WorkerSession."""
    engine = Predictor(model_id)
    index = InitialIndex(engine)
    opts = {
        'model': model_id,
        'count': 5,
        'ai': 1,
        'learning': 0,
        'lora': 0,
        'multitoken': 1,
        'rerank': 1,
        'first_token_guide': 0,
        'segment_predict': 0,
    }
    sess = ime_worker.WorkerSession(
        engine, index, opts, matcher=types.SimpleNamespace(update=lambda *_: None)
    )
    return sess


def make_real_segment_scorer(engine, budget_ms=60.0, max_steps=12, stats=None, expected_ctx_prefix=None):
    """Wrap real engine.score_candidates for replay_candidates(segment_scorer=...)."""
    def _scorer(tmp_ctx, cands):
        if stats is not None:
            stats['calls'] += 1
        if not tmp_ctx or not cands:
            return {}
        if expected_ctx_prefix is not None and not tmp_ctx.startswith(expected_ctx_prefix):
            raise AssertionError(f'tmp_ctx missing formal prefix: {tmp_ctx!r}')
        if stats is not None:
            stats['verified_ctx_prefix'] += 1
        res = engine.score_candidates(
            tmp_ctx, cands[:4], max_tokens=4, min_tokens=1,
            budget_ms=budget_ms, max_steps=max_steps,
        )
        if stats is not None and res:
            stats['nonempty_calls'] += 1
        return res
    return _scorer


def _merge_like_ime(base_words, inc_cands, count=5):
    """Mirror SuixieTextService._merge_incremental visible ordering."""
    out = []
    seen = set()
    for item in (inc_cands or ()):
        if not isinstance(item, dict):
            continue
        w = (item.get('text') or '').lstrip()
        if not w or w in seen:
            continue
        if not item.get('full_cover') and len(out) >= 1:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= count:
            return out
    for bw in (base_words or ()):
        w = (bw[0] if isinstance(bw, (list, tuple)) else bw).lstrip()
        if not w or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= count:
            break
    return out


def _base_rank_r5(rime5, ai_items, code, ctx, preedit, offline_bundle):
    """Baseline Group A ranking (R5 + 24d MLP if loaded, else rerank.rerank)."""
    norm_code = incremental_decode.normalize_code(code)
    if offline_bundle is not None and offline_bundle.loaded:
        u_cands, meta = shadow_eval.build_raw_union(
            ai_items, rime5, norm_code, False, ctx, None, False, preedit, count=5
        )
        if u_cands:
            _, _, u_feats = shadow_eval.extract_shared_features(
                (), u_cands, ai_items, rime5, preedit, norm_code, False, ctx, None, 0.0, meta, learning_on=False
            )
            scores = offline_bundle.score_mlp(u_feats)
            if scores is not None:
                return shadow_eval.rank_top_k(u_cands, scores, k=5), u_cands
    ranked = rerank.rerank(
        ai_items, rime5, code=norm_code, syllable=False, count=5,
        context=ctx, memory=None, learning_on=False, dynamic=True, preedit=preedit,
    )
    words = [it[0].lstrip() if isinstance(it, (list, tuple)) else str(it).lstrip() for it in ranked]
    return words[:5], words


def run_smoke(sess):
    samples = [
        ('', 'wjdzgwtygkyjj', ['我']),
        ('今天天气不错', 'wjdzgwtygkyjj', ['我']),
        ('这个问题', 'ygkyjj', ['应该']),
    ]
    print('=== 2B WorkerSession Smoke Check ===')
    for ctx, code, rime_page in samples:
        if ctx:
            sess.handle_request({'context': ctx, 'prefetch': True})
            dist = sess.engine.distribution
        else:
            sess.cached_context = None
            dist = sess.opening
        t0 = time.perf_counter()
        res = sess.handle_request({
            'context': ctx,
            'spelling': code,
            'mixed': True,
            'mode': 2,
            'count': 5,
            'rime_page': rime_page,
            'first_token_guide': 1,
            'segment_predict': 1,
        })
        ms = (time.perf_counter() - t0) * 1000.0
        inc = res.get('incremental', []) if isinstance(res, dict) else []
        full_cnt = sum(1 for c in inc if c.get('full_cover'))
        scored_cnt = sum(1 for c in inc if c.get('ai_prob') is not None)
        fb = res.get('fallback_count', 0) if isinstance(res, dict) else -1
        # Verify segment_scorer receives formal context + candidate path
        scorer_stats = {'calls': 0, 'verified_ctx_prefix': 0, 'nonempty_calls': 0}
        dec = incremental_decode.SegmentedDecoder()
        _ = incremental_decode.replay_candidates(
            code=code, context=ctx, rime_page=rime_page,
            distribution=dist, index=sess.index, vocab_words=sess.index.words,
            first_token_guide=True, segment_predict=True, beam_width=4,
            segment_scorer=make_real_segment_scorer(sess.engine, stats=scorer_stats, expected_ctx_prefix=ctx),
            decoder=dec,
        )
        print(
            f'ctx_len={len(ctx)} code_len={len(code)} worker_ms={ms:.1f} '
            f'inc={len(inc)} full_cover={full_cnt} scored={scored_cnt} fb={fb} '
            f'scorer_calls={scorer_stats["calls"]} nonempty={scorer_stats["nonempty_calls"]} '
            f'ctx_prefix_ok={scorer_stats["verified_ctx_prefix"] == scorer_stats["calls"]}'
        )


def run_abbr101(sess, budget_ms=60.0, limit=None):
    if not BENCH_CACHE.exists():
        print(f'Cache not found: {BENCH_CACHE}')
        return
    cache = pickle.loads(BENCH_CACHE.read_bytes())
    recs = [r for r in cache['records'] if r.get('mode') == 'abbr' and r.get('group') == 'long']
    if not recs:
        # Fallback if group naming differs
        recs = [r for r in cache['records'] if r.get('mode') == 'abbr' and r.get('n_words', 0) >= 3]
    if limit is not None:
        recs = recs[:limit]
    n = len(recs)
    print(f'Running 101-abbr benchmark on N={n} records (beam=4, R5, budget_ms={budget_ms})...')

    offline_bundle = shadow_eval.ShadowEvaluator().offline
    groups = [
        ('A', False, False),
        ('B', True, False),
        ('C', False, True),
        ('D', True, True),
    ]

    # Pre-warm opening distribution and per-context distribution once per unique ctx
    ctx_dists = {'': sess.opening}
    for r in recs:
        c = r.get('ctx', '')
        if c not in ctx_dists:
            sess.engine.capture_distribution = True
            sess.engine.predict(c)
            ctx_dists[c] = sess.engine.distribution

    all_top1 = {}
    for gname, ftg, seg in groups:
        dec = incremental_decode.SegmentedDecoder()
        scorer_stats = {'calls': 0, 'verified_ctx_prefix': 0, 'nonempty_calls': 0}
        scorer = make_real_segment_scorer(sess.engine, budget_ms=budget_ms, max_steps=10, stats=scorer_stats) if seg else None
        top1_hits = []
        top3_hits = 0
        pool_hits = 0
        scored_samples = 0
        fb_total = 0
        latencies = []

        for r in recs:
            ctx = r.get('ctx', '')
            code = r['code']
            target = r['target']
            rime5 = (r.get('rime20') or ())[:5]
            ai_items = r.get('ai_raw_items') or ()
            preedit = r.get('preedit') or code
            base_top5, base_pool = _base_rank_r5(rime5, ai_items, code, ctx, preedit, offline_bundle)

            t0 = time.perf_counter()
            if not ftg and not seg:
                vis = base_top5
                pool = base_pool
                fb = 0
                has_seg_ai = False
            else:
                prev_nonempty = scorer_stats['nonempty_calls']
                res = incremental_decode.replay_candidates(
                    code=code, context=ctx, rime_page=rime5, ai_items=ai_items,
                    distribution=ctx_dists.get(ctx), index=sess.index, vocab_words=sess.index.words,
                    first_token_guide=ftg, segment_predict=seg, beam_width=4,
                    segment_scorer=scorer, decoder=dec,
                )
                fb = res.get('fallback_count', 0)
                inc = res.get('candidates', [])
                vis = _merge_like_ime(base_top5, inc, count=5)
                pool = list(dict.fromkeys(vis + base_pool))
                has_seg_ai = scorer_stats['nonempty_calls'] > prev_nonempty
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)
            fb_total += fb
            if has_seg_ai:
                scored_samples += 1

            hit1 = bool(vis and vis[0] == target)
            top1_hits.append(hit1)
            if target in vis[:3]:
                top3_hits += 1
            if target in pool:
                pool_hits += 1

        all_top1[gname] = top1_hits
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
        p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
        within30 = sum(1 for x in latencies if x <= 30.0)
        rescue = sum(1 for a, x in zip(all_top1['A'], top1_hits) if not a and x)
        hurt = sum(1 for a, x in zip(all_top1['A'], top1_hits) if a and not x)
        print(
            f'Group {gname}: top1={sum(top1_hits)}/{n} top3={top3_hits}/{n} pool={pool_hits}/{n} '
            f'vs_A=+{rescue}/-{hurt} scored_samples={scored_samples} scorer_calls={scorer_stats["calls"]} '
            f'fb={fb_total} p50={p50:.2f}ms p95={p95:.2f}ms <=30ms={within30}/{n}'
        )
    if 'B' in all_top1 and 'D' in all_top1:
        d_vs_b_up = sum(1 for b, d in zip(all_top1['B'], all_top1['D']) if not b and d)
        d_vs_b_dn = sum(1 for b, d in zip(all_top1['B'], all_top1['D']) if b and not d)
        print(f'Paired D vs B: +{d_vs_b_up}/-{d_vs_b_dn} (net {d_vs_b_up - d_vs_b_dn:+d})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--abbr101', action='store_true')
    ap.add_argument('--budget-ms', type=float, default=60.0)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    if not args.smoke and not args.abbr101:
        args.smoke = True

    sess = create_2b_worker_session(model_id=2)
    try:
        if args.smoke:
            run_smoke(sess)
        if args.abbr101:
            run_abbr101(sess, budget_ms=args.budget_ms, limit=args.limit)
    finally:
        sess.engine.close()


if __name__ == '__main__':
    main()
