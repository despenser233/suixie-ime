"""Offline A/B/C/D comparison for long-sentence segmented AI (Codex 2026-12-19).

Groups (all on R5, fixed 24d MLP, no R10/MemAlt/Bigram):
  A: current path (Rime Top-5 + AI items -> 24d MLP -> plugin merge order)
  B: A + first_token_guide only
  C: A + segment_predict only (real 2B segment_scorer)
  D: A + first_token_guide + segment_predict

The replay reproduces `SuixieTextService.mixed_candidates` (24d MLP Raw Union)
followed by `_merge_incremental()` (incremental candidates before base words).
It reuses the fixed cache produced for the 101 long-phrase samples and computes
the 2B context distributions again (no LoRA, matching the cache builder).
All stdout is aggregate-only; no target/context text is printed.

Usage (64-bit qwen env from repo root):
  python -B -X utf8 tests/bench_segment_ai.py --modes abbr --limit 2
  python -B -X utf8 tests/bench_segment_ai.py --modes abbr --groups ABCD --json-out <path>
  python -B -X utf8 tests/bench_segment_ai.py --modes abbr,full,mix_first,mix_mid,mix_last --groups ABCD
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import threading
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


def build_runtime(model_index=2):
    import numpy as np  # noqa: F401
    import native_predict as npred
    from initial_index import InitialIndex
    from input_methods.suixie import habits, shadow_eval, incremental_decode  # noqa: F401
    eng = npred.Predictor(model=model_index)
    npred.bind('set_embeddings', None, npred.P, npred.B)(eng.ctx, False)
    idx = InitialIndex(eng)
    return eng, idx


def context_distributions(eng, contexts, np):
    dists = {}
    last_ctx = None
    for ctx in sorted(contexts):
        if last_ctx is None or not ctx.startswith(last_ctx):
            eng.reset()
        eng.distribution = None
        eng.capture_distribution = True
        eng.predict(ctx)
        weights, total = eng.distribution
        dists[ctx] = (weights.astype(np.float32, copy=True), float(total))
        last_ctx = ctx
    return dists


def base_page(record, mem, bundle, idx, now_ts):
    """Reproduce the MLP branch of ime.mixed_candidates for one record."""
    from input_methods.suixie import shadow_eval
    code = record['code']
    ctx = record['ctx']
    ai_items = record['ai_raw_items']
    rime_page = list(record['rime20'][:5])
    preedit = record['preedit'] or code
    syllable = code in idx.syllables
    union, meta = shadow_eval.build_raw_union(
        ai_items, rime_page, code, syllable, ctx, mem, True, preedit, count=5)
    if union:
        _, _, feats = shadow_eval.extract_shared_features(
            (), union, ai_items, rime_page, preedit, meta['norm_code'],
            meta['is_syllable'], ctx, mem, now_ts, meta, learning_on=True)
        scores = bundle.score_mlp(feats)
        words = shadow_eval.rank_top_k(union, scores, k=5)
    else:
        words = []
    ai_map = {}
    for it in (ai_items or ()):
        if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[1], (int, float)):
            ai_map.setdefault(it[0].lstrip(), (it[0], it[1]))
    base = [[ai_map[w][0], ai_map[w][1]] if w in ai_map else w for w in words]
    return base


def merge_incremental(base_words, inc_cands, count=5):
    """Mirror SuixieTextService._merge_incremental (Gemini 2026-12-19 fair merge).

    Base Top-1 is kept; full-cover incremental candidates follow it, then the
    remaining base words, then partial-cover incremental candidates.
    """
    out = []
    meta = []
    base_list = []
    base_seen = set()
    for bw in (base_words or ()):
        w = (bw[0] if isinstance(bw, list) else bw).lstrip()
        if not w or w in base_seen:
            continue
        base_seen.add(w)
        base_list.append((w, bw))
    inc_full = []
    inc_partial = []
    for item in (inc_cands or ()):
        if not isinstance(item, dict):
            continue
        w = (item.get('text') or '').lstrip()
        if not w:
            continue
        (inc_full if item.get('full_cover') else inc_partial).append((w, item))
    added = set()

    def emit(word, payload, entry):
        if word in added or len(out) >= count:
            return
        added.add(word)
        out.append(payload)
        meta.append(entry)

    if base_list:
        w0, p0 = base_list[0]
        emit(w0, p0, ('base', {'text': w0, 'full_cover': True}))
    for w, item in inc_full:
        ap = item.get('ai_prob')
        emit(w, [w, ap] if ap is not None else w, ('inc', item))
    for w, bw in base_list[1:]:
        emit(w, bw, ('base', {'text': w, 'full_cover': True}))
    for w, item in inc_partial:
        ap = item.get('ai_prob')
        emit(w, [w, ap] if ap is not None else w, ('inc', item))
    return out, meta


def page_has(meta, target, top_k):
    """Whole-sentence hit: first `top_k` visible items include exact full-cover target."""
    for src, item in meta[:top_k]:
        text = (item.get('text') or '').lstrip()
        full = bool(item.get('full_cover')) if src == 'inc' else True
        if text == target and full:
            return True
    return False


class SegmentStats:
    def __init__(self, engine, cancel):
        self.engine = engine
        self.cancel = cancel
        self.calls = 0
        self.candidate_words = 0
        self.valid_calls = 0
        self.valid_words = 0
        self.empty_calls = 0

    def scorer(self, tmp_ctx, cands):
        self.calls += 1
        self.candidate_words += len(cands)
        if self.cancel.is_set() or not tmp_ctx or not cands:
            return {}
        try:
            out = self.engine.score_candidates(
                tmp_ctx, cands[:4], max_tokens=4, min_tokens=1,
                budget_ms=20.0, max_steps=6, cancel=self.cancel,
            )
        except Exception:
            out = {}
        if out:
            self.valid_calls += 1
            self.valid_words += len(out)
        else:
            self.empty_calls += 1
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Offline A/B/C/D segmented-AI long-phrase benchmark.')
    ap.add_argument('--cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--modes', default='abbr')
    ap.add_argument('--groups', default='ABCD')
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--model', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--version', action='store_true', help='print versions and exit')
    args = ap.parse_args(argv)

    from input_methods.suixie import shadow_eval
    weights_path = Path(shadow_eval.WEIGHTS_FILE)
    with open(args.cache, 'rb') as f:
        cache = pickle.load(f)
    records = [r for r in cache['records'] if r.get('group') == 'phrase']
    wanted_modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    records = [r for r in records if r.get('mode') in wanted_modes]
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise SystemExit('no matching phrase records')

    digest = (cache.get('meta') or {}).get('sample_digest') or blp.sample_digest(cache['records'])
    versions = {
        'cache_sha256': blp.sha256_file(args.cache),
        'sample_digest': digest,
        'main_repo': blp._git_state(ROOT),
        'plugin_repo': blp._git_state(ROOT / 'suixie-ime'),
        'dict_sha256': blp.sha256_file(blp.DICT_YAML),
        'weights_sha256': blp.sha256_file(weights_path) if weights_path.exists() else '',
        'incremental_decode_sha256': blp.sha256_file(IME_PY / 'input_methods' / 'suixie' / 'incremental_decode.py'),
        'ime_worker_sha256': blp.sha256_file(ROOT / 'ime_worker.py'),
        'model_index': args.model,
        'lora': False,
        'beam_width': args.beam,
        'switches': {'A': 'off/off', 'B': 'first_token_guide', 'C': 'segment_predict', 'D': 'both'},
    }
    if args.version:
        print(json.dumps(versions, ensure_ascii=True, sort_keys=True, indent=2))
        return 0

    import numpy as np
    from input_methods.suixie import habits, incremental_decode
    eng, idx = build_runtime(args.model)
    word_readings, char_readings = blp.load_dict_readings()
    vocab_set = set(habits.vocabulary())
    hist_sents = cache.get('hist_sents') or []
    mem, hist_words, bigram_counts, built_now = blp.build_history_index(
        hist_sents, word_readings, char_readings, vocab_set)
    now_ts = float(cache.get('now_ts') or built_now)
    bundle = shadow_eval.OfflineRankerBundle()
    if not (bundle.maybe_reload() and bundle.loaded):
        raise SystemExit('24d weights not loaded; refusing A/B/C/D comparison')

    contexts = {r['ctx'] for r in records}
    print(f'[run] records={len(records)} modes={wanted_modes} contexts={len(contexts)} '
          f'sample_digest={digest} groups={args.groups} beam={args.beam}', flush=True)
    t0 = time.perf_counter()
    dists = context_distributions(eng, contexts, np)
    print(f'[2B] context distributions ready for {len(dists)} contexts in {time.perf_counter() - t0:.1f}s',
          flush=True)

    # Sanity check: fresh 2B AI spelling should equal the cached AI items (same model/no LoRA).
    ai_match = 0
    for r in records:
        dist = dists.get(r['ctx'])
        fresh = []
        if dist is not None:
            w_arr, tot = dist
            fresh = [[w, float(p)] for w, p in idx.spelling(r['code'], w_arr, tot, 5, 2)]
        old = [[it[0], float(it[1])] for it in r['ai_raw_items'] if isinstance(it, (list, tuple))]
        if len(fresh) == len(old) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-6
                                          for a, b in zip(fresh, old)):
            ai_match += 1
    print(f'[check] fresh AI spelling equals cached ai_raw_items: {ai_match}/{len(records)}', flush=True)

    groups = [g for g in args.groups if g in 'ABCD']
    # Shared decoder per flag combination: keeps the vocab buckets warm, but clear
    # prefix entries before each record so no result is reused across records.
    decoders = {}

    def get_decoder(ftg, seg):
        key = (bool(ftg), bool(seg))
        if key not in decoders:
            decoders[key] = incremental_decode.SegmentedDecoder()
        dec = decoders[key]
        try:
            dec.cache._entries.clear()
        except Exception:
            pass
        return dec

    per_group = {g: {'n': 0, 'top1': 0, 'top3': 0, 'top5': 0,
                     'seg_records': 0, 'seg_calls': 0, 'seg_valid_calls': 0,
                     'seg_valid_words': 0, 'seg_empty_calls': 0,
                     'ftg_fallback': 0, 'decode_ms': [], 'over30ms': 0} for g in groups}
    pair = {g: Counter() for g in groups}  # A->g rescue/hurt filled after
    per_record = []
    t_all = time.perf_counter()
    for n, r in enumerate(records):
        target = r['target']
        code = r['code']
        ctx = r['ctx']
        dist = dists.get(ctx)
        rime_page = list(r['rime20'][:5])
        ai_items = r['ai_raw_items']
        base = base_page(r, mem, bundle, idx, now_ts)
        row = {}
        for g in groups:
            if g == 'A':
                page = base
                meta = [('base', {'text': (b[0] if isinstance(b, list) else b).lstrip(),
                                  'full_cover': True}) for b in base]
                inc = []
                seg_stats = None
                fallback = 0
                dec_res = None
            else:
                ftg = g in ('B', 'D')
                seg = g in ('C', 'D')
                stats = SegmentStats(eng, threading.Event()) if seg else None
                dec = get_decoder(ftg, seg)
                dec_res = incremental_decode.replay_candidates(
                    code=code, context=ctx, rime_page=rime_page, ai_items=ai_items,
                    distribution=dist, index=idx, vocab_words=idx.words,
                    first_token_guide=ftg, segment_predict=seg,
                    beam_width=args.beam, mode=2,
                    decoder=dec, segment_scorer=(stats.scorer if stats else None),
                )
                inc = dec_res.get('candidates', [])
                page, meta = merge_incremental(base, inc, count=5)
                seg_stats = stats
                fallback = int(dec_res.get('fallback_count', 0))
            hit = (page_has(meta, target, 1), page_has(meta, target, 3), page_has(meta, target, 5))
            d = per_group[g]
            d['n'] += 1
            d['top1'] += hit[0]
            d['top3'] += hit[1]
            d['top5'] += hit[2]
            d['ftg_fallback'] += fallback
            if seg_stats is not None:
                d['seg_calls'] += seg_stats.calls
                d['seg_valid_calls'] += seg_stats.valid_calls
                d['seg_valid_words'] += seg_stats.valid_words
                d['seg_empty_calls'] += seg_stats.empty_calls
                if seg_stats.valid_words > 0:
                    d['seg_records'] += 1
            if dec_res is not None:
                ready_ms = float(dec_res.get('ready_ms', 0.0))
                d['decode_ms'].append(ready_ms)
                if ready_ms > 30.0:
                    d['over30ms'] += 1
            row[g] = {'top1': bool(hit[0]), 'top3': bool(hit[1]),
                      'seg_records': bool(seg_stats and seg_stats.valid_words > 0)}
        per_record.append({'idx': n, **{g: row[g] for g in groups}})
        if (n + 1) % 10 == 0 or n + 1 == len(records):
            print(f'[progress] {n + 1}/{len(records)} elapsed={time.perf_counter() - t_all:.1f}s',
                  flush=True)

    # Paired rescue/hurt relative to A (and D vs B).
    def paired(a, b):
        rescue = sum(1 for x in per_record if (not x[a]['top1']) and x[b]['top1'])
        hurt = sum(1 for x in per_record if x[a]['top1'] and (not x[b]['top1']))
        return rescue, hurt

    print('\n=== Offline untimed A/B/C/D (top1 = whole sentence exact/full-cover) ===')
    print('group  N    Top1   Top3   Top5   vsA(+/-)  seg_records  seg_calls  seg_valid  ftg_fallback  >30ms')
    for g in groups:
        d = per_group[g]
        r, h = paired('A', g) if 'A' in per_record[0] and g != 'A' else (0, 0)
        print(f"{g:5s} {d['n']:4d} {d['top1']:5d} {d['top3']:5d} {d['top5']:5d} "
              f"+{r}/-{h}   {d['seg_records']:5d}     {d['seg_calls']:6d} {d['seg_valid_calls']:6d} "
              f"{d['seg_valid_words']:6d} {d['ftg_fallback']:6d} {d['over30ms']:6d}")
    if 'D' in groups:
        r, h = paired('B', 'D') if 'B' in per_record[0] else (0, 0)
        print(f'D vs B paired: +{r}/-{h}')
    print('latency (decode ready_ms, untimed offline):')
    for g in groups:
        lat = per_group[g]['decode_ms']
        if lat:
            print(f"  {g}: P50={blp.pct(lat, 50):.1f} P95={blp.pct(lat, 95):.1f} "
                  f"P99={blp.pct(lat, 99):.1f} max={max(lat):.1f} n={len(lat)}")

    if args.json_out:
        out = {
            'versions': versions,
            'modes': wanted_modes,
            'records': len(records),
            'groups': {g: {k: (v if k != 'decode_ms' else {
                'p50': blp.pct(v, 50), 'p95': blp.pct(v, 95), 'p99': blp.pct(v, 99),
                'max': max(v) if v else 0.0, 'n': len(v)})
                for k, v in per_group[g].items()} for g in groups},
            'paired': {f'D_vs_B': paired('B', 'D') if 'B' in per_record[0] and 'D' in per_record[0] else None},
            'per_record': per_record,
            'ai_raw_match': ai_match,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
