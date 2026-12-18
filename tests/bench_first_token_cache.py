"""Cache per-keystroke base candidates/scores for first-token A/B/C replay.

Codex 2026-12-19 (cancel Top-1 lock):
  A = current base pool + 24d MLP scores
  B = base pool + pinyin-matched first-token candidates, jointly rescored
  C = base pool only, with extra opening-token evidence added to base scores

This script only builds the shared A-side event cache:
  * every qualifying long-code record (normalized full code length >= 6)
  * every prefix position L = threshold .. len(code)
  * full base union (before Top-5 truncation) with MLP score, sources,
    inferred consumed code length, and opening-token probability for C
  * raw Rime page / AI items / preedit so B can rescore the union locally
  * the current first-token candidate list for B
All personal text stays in a local cache file; only aggregate progress is printed.

Usage (64-bit qwen env):
  python -B -X utf8 tests/bench_first_token_cache.py --cache <fixed cache> \
      --out <local events pkl>
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IME_PY = ROOT / 'suixie-ime' / 'python'
_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(IME_PY), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_long_phrase as blp
import bench_segment_ai as bsa
from input_methods.suixie import incremental_decode


def build_word_to_tid(idx):
    out = {}
    for tid, raw in getattr(idx, 'words', {}).items():
        if not isinstance(raw, str):
            continue
        cw = raw.lstrip()
        if cw and cw not in out:
            out[cw] = tid
    return out


def opening_token(word, weights, total, word_to_tid, max_len=4):
    """Longest model-token prefix (<=4 chars) with positive context probability."""
    if not word or weights is None or total <= 0.0:
        return '', 0.0
    for L in range(min(max_len, len(word)), 0, -1):
        tok = word[:L]
        tid = word_to_tid.get(tok)
        if tid is None:
            continue
        try:
            p = float(weights[tid]) / float(total)
        except (IndexError, TypeError):
            continue
        if p > 0.0:
            return tok, p
    return '', 0.0


def event_base(rec, code, ctx, preedit, rime5, ai_items, dist, mem, bundle, idx,
               word_to_tid, now_ts):
    from input_methods.suixie import shadow_eval, rerank
    syllable = code in idx.syllables
    union, meta = shadow_eval.build_raw_union(
        ai_items, rime5, code, syllable, ctx, mem, True, preedit, count=5)
    if not union:
        return [], [], None, meta
    _, _, feats = shadow_eval.extract_shared_features(
        (), union, ai_items, rime5, preedit, meta['norm_code'],
        meta['is_syllable'], ctx, mem, now_ts, meta, learning_on=True)
    scores = bundle.score_mlp(feats)
    if scores is None:
        raise RuntimeError('24d MLP scores unavailable')
    rime_set = set(rime5)
    ai_map = {}
    for it in (ai_items or ()):
        if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float)):
            ai_map.setdefault(it[0].lstrip(), float(it[1]))
    recalled = set(mem.recall(code, min_hits=2, limit=3)) if code else set()
    single_defaults = set(rerank.SINGLE_INITIAL_CHARS.get(code, ()) if len(code) == 1 else ())
    weights, total = dist if dist is not None else (None, 0.0)
    entries = []
    for w, score in zip(union, scores):
        w = (w or '').lstrip()
        srcs = []
        if w in rime_set:
            srcs.append('rime')
        if w in ai_map:
            srcs.append('ai')
        wl = w.lower()
        if wl in meta.get('dict_set', ()):
            srcs.append('dict')
        if wl in meta.get('proper_set', ()):
            srcs.append('proper')
        if w in recalled:
            srcs.append('memory')
        if w in single_defaults:
            srcs.append('single')
        if not srcs:
            srcs.append('other')
        lens = incremental_decode.match_word_prefixes(w, code)
        consumed = lens[-1] if lens else None
        otok, oprob = opening_token(w, weights, total, word_to_tid)
        entries.append({
            'text': w,
            'score': float(score),
            'sources': srcs,
            'match_lengths': lens,
            'consumed_len': consumed,
            'ai_prob': ai_map.get(w),
            'opening_token': otok,
            'opening_prob': float(oprob),
        })
    top5 = shadow_eval.rank_top_k(union, scores, k=5)
    return entries, [(w.lstrip() if isinstance(w, str) else w) for w in top5], scores, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--out', default=str(blp.BENCH_DIR / 'first_token_events_v1.pkl'))
    ap.add_argument('--modes', default='full,abbr,mix_first,mix_mid,mix_last')
    ap.add_argument('--threshold', type=int, default=6)
    ap.add_argument('--model', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)

    from input_methods.suixie import habits, shadow_eval
    weights_path = Path(shadow_eval.WEIGHTS_FILE)
    with open(args.cache, 'rb') as f:
        cache = pickle.load(f)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    records = [r for r in cache['records'] if r.get('group') == 'phrase' and r.get('mode') in modes]
    records = [r for r in records if len(incremental_decode.normalize_code(r['code'])) >= args.threshold]
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise SystemExit('no qualifying long-code records')
    digest = (cache.get('meta') or {}).get('sample_digest') or blp.sample_digest(cache['records'])
    versions = {
        'cache_sha256': blp.sha256_file(args.cache),
        'sample_digest': digest,
        'main_repo': blp._git_state(ROOT),
        'plugin_repo': blp._git_state(ROOT / 'suixie-ime'),
        'weights_sha256': blp.sha256_file(weights_path) if weights_path.exists() else '',
        'incremental_decode_sha256': blp.sha256_file(IME_PY / 'input_methods' / 'suixie' / 'incremental_decode.py'),
        'ime_worker_sha256': blp.sha256_file(ROOT / 'ime_worker.py'),
        'model_index': args.model,
        'lora': False,
        'threshold': args.threshold,
        'first_token_top_m': 24,
        'note': 'A-side base candidate cache for A/B/C; per-prefix independent',
    }
    print(f'[cache-build] records={len(records)} modes={modes} threshold={args.threshold}', flush=True)

    eng, idx = bsa.build_runtime(args.model)
    word_readings, char_readings = blp.load_dict_readings()
    vocab_set = set(habits.vocabulary())
    hist_sents = cache.get('hist_sents') or []
    mem, hist_words, bigram_counts, built_now = blp.build_history_index(
        hist_sents, word_readings, char_readings, vocab_set)
    now_ts = float(cache.get('now_ts') or built_now)
    bundle = shadow_eval.OfflineRankerBundle()
    if not (bundle.maybe_reload() and bundle.loaded):
        raise SystemExit('24d weights not loaded')
    word_to_tid = build_word_to_tid(idx)

    contexts = {r['ctx'] for r in records}
    import numpy as np
    t0 = time.perf_counter()
    dists = bsa.context_distributions(eng, contexts, np)
    print(f'[cache-build] contexts={len(dists)} in {time.perf_counter() - t0:.1f}s', flush=True)

    rime = blp.RimeClient()
    events = []
    stats = Counter()
    fw_hist = Counter()
    try:
        t_start = time.perf_counter()
        for n, rec in enumerate(records):
            target = rec['target']
            full_code = incremental_decode.normalize_code(rec['code'])
            ctx = rec['ctx']
            dist = dists.get(ctx)
            toks = blp.greedy_segment(target, vocab_set)
            fw_len = len(toks[0]) if toks else len(target)
            fw_hist[fw_len] += 1
            if fw_len <= 1:
                stats['single_char_first_word_records'] += 1
            for L in range(args.threshold, len(full_code) + 1):
                code = full_code[:L]
                if L == len(full_code):
                    rime5 = list(rec['rime20'][:5])
                    preedit = rec.get('preedit') or full_code
                    ai_items = rec.get('ai_raw_items') or []
                else:
                    preedit, rime5 = rime.query(code, max_k=5)
                    if not preedit:
                        preedit = code
                    ai_items = []
                    if dist is not None:
                        w_arr, tot = dist
                        ai_items = [[w, float(p)] for w, p in idx.spelling(code, w_arr, tot, 5, 2)]
                entries, top5, _scores, _meta = event_base(
                    rec, code, ctx, preedit, rime5, ai_items, dist, mem, bundle, idx,
                    word_to_tid, now_ts)
                # Distinct first-token candidates currently exposed by the entry point.
                ft_items = []
                ft_fb = 0
                if L >= args.threshold and dist is not None:
                    guided, ft_fb = incremental_decode.score_first_token_prefixes(
                        code, dist, idx, mode=2, top_m=24, min_code_len=args.threshold)
                    for g in guided:
                        ft_items.append({
                            'text': (g.get('text') or '').lstrip(),
                            'consumed_len': int(g.get('consumed_len') or 0),
                            'ai_prob': g.get('ai_prob'),
                            'combo_score': g.get('combo_score'),
                            'source': g.get('source'),
                        })
                events.append({
                    'record': n,
                    'mode': rec['mode'],
                    'L': L,
                    'code': code,
                    'ctx': ctx,
                    'target': target,
                    'first_word_len': fw_len,
                    'rime_page': list(rime5),
                    'ai_items': [[it[0], float(it[1])] for it in ai_items
                                 if isinstance(it, (list, tuple)) and len(it) >= 2],
                    'preedit': preedit,
                    'syllable': code in idx.syllables,
                    'base': entries,
                    'base_top5': top5,
                    'ft_candidates': ft_items,
                    'ft_fallback': int(ft_fb),
                })
                stats['events'] += 1
                stats['base_candidates'] += len(entries)
                stats['ft_candidates'] += len(ft_items)
            if (n + 1) % 10 == 0 or n + 1 == len(records):
                print(f'[cache-build] records={n + 1}/{len(records)} events={stats["events"]} '
                      f'elapsed={time.perf_counter() - t_start:.1f}s', flush=True)
    finally:
        rime.close()
        eng.close()

    payload = {
        'versions': versions,
        'records': len(records),
        'records_by_mode': dict(Counter(r['mode'] for r in records)),
        'first_word_len_hist': dict(sorted(fw_hist.items())),
        'stats': dict(stats),
        'events': events,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(payload, f, protocol=4)
    print(f'[cache-build] wrote {out} ({out.stat().st_size} bytes) events={len(events)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
