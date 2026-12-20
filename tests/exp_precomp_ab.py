"""Isolated A/B benchmark: deployed 3-syl C2 + shared 64-LRU (A) vs +1-2 syl idle precompute (B).

Codex 23:40 spec:
- Uses NEW live LoRA (00FFF9792A76) and verifies active_lora.
- Reuses the 8 sequences from exp_beam_reuse_abc.py.
- Covers 50 / 100 ms simulated inter-key gaps, separating COLD and REPEAT runs.
- Separates first-visible latency (hits only, denominator shown) from total worker finish time;
  first-frame hits count at first frame; misses stay in Top-1 / Top-8 denominators.
- Verifies top-3 never jump on 3-syl C2 (and slot 1 never jumps on 4+ syl B).
- Clearly labeled as worker simulation time (NOT real OS window paint).
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r'E:\AI\local')
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_precomp_ab' / time.strftime('%Y%m%d_%H%M%S')
REPORT_PATH = OUT_DIR / 'report.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
LIVE_MLP = ROOT / 'ranker_weights.json'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'suixie-ime' / 'python'))

import exp_beam_reuse_abc as base_exp


def _run_condition(precomp, gap_ms, pass_mode, rime_map, engine, index, direct, singles, offline, shadow_eval, rerank, adapter_key):
    """Run all 8 sequences for one (group, gap_ms, cold/repeat) condition."""
    seq_caches = {s['id']: base_exp.LRUCache(base_exp.MAX_CACHE) for s in base_exp.SEQUENCES}
    metrics = {'3syl': [], '4plus': []}
    next_key_waits = []
    total_cont = 0
    total_wasted = 0
    total_precomp_done = 0
    total_precomp_skip = 0
    total_hits = 0
    total_misses = 0
    top3_stable_ok = True
    slot1_stable_ok = True
    ctx_leak_ok = True

    def exec_pass(cache, seq, collect_metrics=True):
        nonlocal total_cont, total_wasted, total_precomp_done, total_precomp_skip
        nonlocal total_hits, total_misses, top3_stable_ok, slot1_stable_ok, ctx_leak_ok
        group_stats = {'total_cont': 0, 'cont_keys_computed': set()}
        precomp_keys = set()
        mem = rerank.PersonalMemory()
        real_times = []
        now_ms = 0.0
        worker_busy_until = 0.0
        last_ctx = None
        dist = None
        hits_before, misses_before, _ = cache.snapshot_counts()

        for i, st in enumerate(seq['steps']):
            ctx = st.get('ctx', seq.get('ctx', ''))
            code = st['code']
            rm = rime_map[code]
            segs = base_exp._segs(rm['preedit'])

            if i > 0:
                now_ms += gap_ms
            fg_wait_ms = max(0.0, worker_busy_until - now_ms)
            if collect_metrics and i > 0:
                next_key_waits.append(fg_wait_ms)
            fg_start = max(now_ms, worker_busy_until)

            t_d0 = time.perf_counter()
            if ctx != last_ctx or dist is None:
                engine.reset()
                engine.capture_distribution = True
                engine.predict(ctx or '。')
                dist = engine.distribution
                last_ctx = ctx
                dist_ms = (time.perf_counter() - t_d0) * 1000.0
            else:
                dist_ms = 0.0

            ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
            base_ranked = base_exp._rank_pool(offline, shadow_eval, ai_items, rm['page'], code, ctx, mem, rm['preedit'], 1000.0 + i)

            cont_count = 0
            hits_delta = 0
            cont_ms = 0.0
            final_page = base_ranked[:8]

            if len(segs) == 3:
                combos, cont_count, hits_delta, cont_ms = base_exp._run_3syl_c2(
                    direct, singles, engine, cache, adapter_key, ctx, dist, segs, real_times, group_stats
                )
                final_page = base_exp._merge_fixed_top3(base_ranked, combos, max_beam_add=2, limit=8)
                if collect_metrics and final_page[:3] != base_ranked[:3]:
                    top3_stable_ok = False
            elif len(segs) >= 4:
                all_words, cont_count, hits_delta, cont_ms = base_exp._run_4plus_beam_b(
                    direct, singles, engine, cache, adapter_key, ctx, dist, segs, real_times, group_stats
                )
                final_page = base_exp._merge_4plus_b(base_ranked, all_words, limit=8)
                if collect_metrics and base_ranked and final_page and final_page[0] != base_ranked[0]:
                    slot1_stable_ok = False

            first_frame_ms = (fg_start + dist_ms) - now_ms
            fg_end = fg_start + dist_ms + cont_ms
            worker_busy_until = fg_end

            if collect_metrics and st.get('check') and st.get('bucket'):
                target = st['target']
                b_page = base_ranked[:8]
                rank = (final_page.index(target) + 1) if target in final_page else 0
                in_first_frame = (
                    (len(segs) == 3 and target in b_page[:3])
                    or (len(segs) >= 4 and bool(b_page) and target == b_page[0])
                )
                first_vis_ms = None
                if 1 <= rank <= 8:
                    first_vis_ms = first_frame_ms if in_first_frame else (fg_end - now_ms)
                metrics[st['bucket']].append({
                    'seq': seq['id'], 'code': code, 'rank': rank,
                    'in_first_frame': in_first_frame,
                    'first_vis_ms': round(first_vis_ms, 1) if first_vis_ms is not None else None,
                    'fg_end_ms': round(fg_end - now_ms, 1),
                    'cont': cont_count, 'hits': hits_delta,
                })

            # Idle 1-2 syl precompute (Group B only)
            if precomp and len(segs) in (1, 2) and i + 1 < len(seq['steps']):
                limit_p = 1 if len(segs) == 1 else 2
                cands_p = base_exp._match_prefix_entries(direct, singles, segs, dist, exact_len=len(segs), limit=limit_p)
                next_key_at = now_ms + gap_ms
                cursor = fg_end
                for _w, ptid, _lp in cands_p:
                    key = (adapter_key, ctx, (int(ptid),))
                    if cache.has(key) or key in precomp_keys:
                        if collect_metrics:
                            total_precomp_skip += 1
                        continue
                    if cursor >= next_key_at:
                        if collect_metrics:
                            total_precomp_skip += 1
                        continue
                    t_p0 = time.perf_counter()
                    d_p = engine.continuation_distribution(ctx or '用户：', [int(ptid)])
                    p_ms = (time.perf_counter() - t_p0) * 1000.0
                    cache.put(key, d_p)
                    precomp_keys.add(key)
                    group_stats['total_cont'] += 1
                    group_stats['cont_keys_computed'].add(key)
                    cursor += p_ms
                    if collect_metrics:
                        total_precomp_done += 1
                worker_busy_until = max(worker_busy_until, cursor)

            if collect_metrics and seq['id'] == 'seq_ctx_switch' and i == 3:
                ctx_leak_ok = ctx_leak_ok and (cont_count > 0)

        if collect_metrics:
            hits_after, misses_after, _ = cache.snapshot_counts()
            total_hits += (hits_after - hits_before)
            total_misses += (misses_after - misses_before)
            total_cont += group_stats['total_cont']
            total_wasted += sum(1 for k in group_stats['cont_keys_computed'] if k not in cache.used_keys)

    for seq in base_exp.SEQUENCES:
        cache = seq_caches[seq['id']]
        if pass_mode == 'repeat':
            # Warm cache with one full identical pass, then measure the second pass
            exec_pass(cache, seq, collect_metrics=False)
        exec_pass(cache, seq, collect_metrics=True)

    def summarize(items):
        n = len(items)
        t1 = sum(1 for x in items if x['rank'] == 1)
        t3 = sum(1 for x in items if 1 <= x['rank'] <= 3)
        t8 = sum(1 for x in items if 1 <= x['rank'] <= 8)
        vis_vals = [x['first_vis_ms'] for x in items if x['first_vis_ms'] is not None]
        ff_hits = sum(1 for x in items if x['in_first_frame'])
        return {
            'n': n, 'top1': t1, 'top3': t3, 'top8': t8,
            'first_frame_hits': ff_hits,
            'vis_n': len(vis_vals),
            'first_vis_p50_ms': base_exp._pct(vis_vals, 50),
            'first_vis_p95_ms': base_exp._pct(vis_vals, 95),
            'hit100': sum(1 for v in vis_vals if v <= 100.0),
            'hit150': sum(1 for v in vis_vals if v <= 150.0),
            'avg_last_cont': round(sum(x['cont'] for x in items) / max(1, n), 2),
        }

    return {
        'group': 'B_precomp' if precomp else 'A_shared_lru',
        'gap_ms': gap_ms,
        'pass': pass_mode,
        '3syl': summarize(metrics['3syl']),
        '4plus': summarize(metrics['4plus']),
        'next_key_wait_p95_ms': base_exp._pct(next_key_waits, 95),
        'total_cont': total_cont,
        'wasted_cont': total_wasted,
        'precomp_done': total_precomp_done,
        'precomp_skipped': total_precomp_skip,
        'cache_hits': total_hits,
        'cache_misses': total_misses,
        'hit_rate_pct': round(100.0 * total_hits / max(1, total_hits + total_misses), 1),
        'top3_stable_ok': top3_stable_ok,
        'slot1_stable_ok': slot1_stable_ok,
        'ctx_leak_ok': ctx_leak_ok,
    }


def main():
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import incremental_decode, rerank, shadow_eval
    from sentence_search import SentenceSearch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    offline = shadow_eval.OfflineRankerBundle(weights_path=str(LIVE_MLP))
    if not offline.maybe_reload():
        raise RuntimeError(f'Missing MLP: {LIVE_MLP}')
    lora_sha = base_exp._sha12(LIVE_LORA)
    mlp_sha = base_exp._sha12(LIVE_MLP)

    all_codes = sorted({st['code'] for s in base_exp.SEQUENCES for st in s['steps']})
    rime_map = base_exp._query_rime_batch(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        engine.adapter(LIVE_LORA)
        if not engine.active_lora:
            raise RuntimeError('LoRA inactive!')
        adapter_key = f'lora:{lora_sha}'
        print(f'LoRA active={engine.active_lora} sha={lora_sha} MLP={mlp_sha}', flush=True)
        # Warmup
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()

        direct = incremental_decode.DirectAbbrIndex(index)
        ss = SentenceSearch(index, direct)
        singles = ss.singles

        runs = []
        for pass_mode in ('cold', 'repeat'):
            for gap_ms in (50, 100):
                for precomp in (False, True):
                    res = _run_condition(
                        precomp, gap_ms, pass_mode, rime_map,
                        engine, index, direct, singles, offline, shadow_eval, rerank, adapter_key
                    )
                    runs.append(res)
                    print(
                        f"{res['pass']:6s} gap={gap_ms:3d} {res['group']:12s} | "
                        f"3s p50/p95={res['3syl']['first_vis_p50_ms']}/{res['3syl']['first_vis_p95_ms']} T8={res['3syl']['top8']}/{res['3syl']['n']} | "
                        f"4+ p50/p95={res['4plus']['first_vis_p50_ms']}/{res['4plus']['first_vis_p95_ms']} T8={res['4plus']['top8']}/{res['4plus']['n']} | "
                        f"wait95={res['next_key_wait_p95_ms']} cont={res['total_cont']} waste={res['wasted_cont']} pre={res['precomp_done']}",
                        flush=True,
                    )
    finally:
        engine.close()

    rep = {
        'lora_sha12': lora_sha,
        'mlp_sha12': mlp_sha,
        'note': 'Worker simulation time (NOT real OS window paint time).',
        'runs': runs,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'DONE. REPORT={REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
