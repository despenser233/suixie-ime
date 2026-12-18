"""Per-keystroke prefix replay for long-code first-token guidance (A vs B).

Codex 2026-12-19: for every record whose full normalized code length is >= 6,
replay prefixes from length 6 to the full code. A = current path; B = A plus
first_token_guide (the current B implementation; segment_predict is off).
Each prefix is evaluated independently (no cross-prefix decoder cache reuse).

Per prefix event we measure:
  * top1_fw / top3_fw: some of the visible Top-1/Top-3 candidate text matches
    the target's complete first word (fixed greedy segmentation of the target).
  * lcp1: longest common prefix length of the Top-1 text with the target
    (correct prefix length, in characters).
  * commit: characters of the Top-1 text that are an exact prefix of the
    target (the text you could commit consecutively without a wrong char).
  * code alignment / remaining code for an incremental Top-1 candidate
    (consumed_len must be a valid prefix match and the remainder is code[consumed:]).
Only aggregate counts are printed; cache contents stay local.

Usage (64-bit qwen env from repo root):
  python -B -X utf8 tests/bench_prefix_replay.py --modes full,abbr \
      --cache <fixed cache> --limit 2
  python -B -X utf8 tests/bench_prefix_replay.py --cache <fixed cache> --json-out <path>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import threading
import time
from collections import Counter, defaultdict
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


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def base_meta(base):
    out = []
    for b in base or ():
        text = (b[0] if isinstance(b, list) else b).lstrip()
        out.append(('base', {'text': text, 'full_cover': True}))
    return out


def metric(meta, target, fw_len, code):
    texts = []
    for _src, item in meta:
        texts.append((item.get('text') or '').lstrip())
    top1 = texts[0] if texts else ''
    lcp1 = lcp_len(top1, target)
    top3_lcp = max((lcp_len(t, target) for t in texts[:3]), default=0)
    commit = len(top1) if top1 and target.startswith(top1) else 0
    out = {
        'top1_fw': lcp1 >= fw_len,
        'top3_fw': top3_lcp >= fw_len,
        'lcp1': lcp1,
        'top3_lcp': top3_lcp,
        'commit': commit,
        'top1_align_ok': False,
        'inc_top1': False,
        'inc_consumed_ok': None,
        'inc_remaining_len': None,
    }
    if meta:
        src, item = meta[0]
        if src == 'inc':
            out['inc_top1'] = True
            consumed = int(item.get('consumed_len') or 0)
            lens = incremental_decode.match_word_prefixes(top1, code)
            out['inc_consumed_ok'] = consumed in lens
            out['inc_remaining_len'] = len(code) - consumed
        if top1:
            lens = incremental_decode.match_word_prefixes(top1, code)
            out['top1_align_ok'] = bool(lens)
    return out


def new_bucket():
    return {
        'events': 0,
        'top1_fw': 0,
        'top3_fw': 0,
        'lcp_sum': 0,
        'commit_sum': 0,
        'commit_0': 0,
        'commit_1': 0,
        'commit_2plus': 0,
        'lcp_ge1': 0,
        'lcp_ge2': 0,
        'lcp_ge3': 0,
        'align_ok': 0,
        'inc_top1': 0,
        'inc_consumed_ok': 0,
        'inc_remaining_nonempty': 0,
        'whole_top1': 0,
        'whole_top3': 0,
    }


def add_metric(bucket, m, whole=False):
    bucket['events'] += 1
    bucket['top1_fw'] += int(m['top1_fw'])
    bucket['top3_fw'] += int(m['top3_fw'])
    bucket['lcp_sum'] += m['lcp1']
    bucket['commit_sum'] += m['commit']
    bucket['commit_0'] += int(m['commit'] == 0)
    bucket['commit_1'] += int(m['commit'] == 1)
    bucket['commit_2plus'] += int(m['commit'] >= 2)
    bucket['lcp_ge1'] += int(m['lcp1'] >= 1)
    bucket['lcp_ge2'] += int(m['lcp1'] >= 2)
    bucket['lcp_ge3'] += int(m['lcp1'] >= 3)
    bucket['align_ok'] += int(m['top1_align_ok'])
    if m['inc_top1']:
        bucket['inc_top1'] += 1
        if m['inc_consumed_ok']:
            bucket['inc_consumed_ok'] += 1
        if (m['inc_remaining_len'] or 0) > 0:
            bucket['inc_remaining_nonempty'] += 1
    if whole:
        bucket['whole_top1'] += int(m.get('whole_top1', False))
        bucket['whole_top3'] += int(m.get('whole_top3', False))


def fmt_rate(num, den):
    return f'{100.0 * num / den:5.1f}%' if den else '  N/A '


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--modes', default='full,abbr,mix_first,mix_mid,mix_last')
    ap.add_argument('--groups', default='AB')
    ap.add_argument('--threshold', type=int, default=6)
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--model', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', default=None)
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
    n_by_mode = Counter(r['mode'] for r in records)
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
        'beam_width': args.beam,
        'note': 'each prefix independently decoded; no cross-prefix cache reuse',
    }
    print(f'[prefix] qualifying records={len(records)} by_mode={dict(n_by_mode)} '
          f'threshold={args.threshold} beam={args.beam} groups={args.groups}', flush=True)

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

    contexts = {r['ctx'] for r in records}
    import numpy as np
    t0 = time.perf_counter()
    dists = bsa.context_distributions(eng, contexts, np)
    print(f'[prefix] context distributions: {len(dists)} contexts in {time.perf_counter() - t0:.1f}s', flush=True)

    rime = blp.RimeClient()
    dec_B = incremental_decode.SegmentedDecoder()
    buckets = defaultdict(new_bucket)
    by_L = defaultdict(lambda: defaultdict(new_bucket))
    paired = Counter()
    fw_len_hist = Counter()
    records_with_fw = Counter()
    n_events = 0
    try:
        processed = 0
        for rec in records:
            target = rec['target']
            full_code = incremental_decode.normalize_code(rec['code'])
            ctx = rec['ctx']
            dist = dists.get(ctx)
            toks = blp.greedy_segment(target, vocab_set)
            fw_len = len(toks[0]) if toks else len(target)
            fw_len_hist[fw_len] += 1
            if fw_len <= 1:
                records_with_fw['single_char_first_word'] += 1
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
                prefix_rec = {
                    'code': code, 'ctx': ctx, 'preedit': preedit,
                    'rime20': rime5, 'ai_raw_items': ai_items,
                }
                base = bsa.base_page(prefix_rec, mem, bundle, idx, now_ts)
                page_meta = {
                    'A': base_meta(base),
                    'B': None,
                }
                if 'B' in args.groups:
                    try:
                        dec_B.cache._entries.clear()
                    except Exception:
                        pass
                    dec_res = incremental_decode.replay_candidates(
                        code=code, context=ctx, rime_page=rime5, ai_items=ai_items,
                        distribution=dist, index=idx, vocab_words=idx.words,
                        first_token_guide=True, segment_predict=False,
                        beam_width=args.beam, mode=2, decoder=dec_B,
                    )
                    _page, page_meta['B'] = bsa.merge_incremental(base, dec_res.get('candidates', []), count=5)
                whole = (L == len(full_code))
                ms = {}
                for g in args.groups:
                    if g not in ('A', 'B'):
                        continue
                    m = metric(page_meta[g], target, fw_len, code)
                    # whole-sentence hit at the full code only (full_cover or base)
                    if whole:
                        texts = []
                        for src, item in page_meta[g]:
                            texts.append((item.get('text') or '').lstrip())
                        m['whole_top1'] = bool(texts and texts[0] == target)
                        m['whole_top3'] = target in texts[:3]
                    ms[g] = m
                    add_metric(buckets[(g, rec['mode'])], m, whole=whole)
                    add_metric(buckets[(g, 'all')], m, whole=whole)
                    add_metric(by_L[L][g], m, whole=whole)
                    if g == 'A':
                        records_with_fw.setdefault('A_events', 0)
                if 'B' in args.groups:
                    paired['A_top1_fw'] += int(ms['A']['top1_fw'])
                    paired['B_top1_fw'] += int(ms['B']['top1_fw'])
                    paired['A_top3_fw'] += int(ms['A']['top3_fw'])
                    paired['B_top3_fw'] += int(ms['B']['top3_fw'])
                    paired['rescue_top1'] += int((not ms['A']['top1_fw']) and ms['B']['top1_fw'])
                    paired['hurt_top1'] += int(ms['A']['top1_fw'] and (not ms['B']['top1_fw']))
                    paired['rescue_top3'] += int((not ms['A']['top3_fw']) and ms['B']['top3_fw'])
                    paired['hurt_top3'] += int(ms['A']['top3_fw'] and (not ms['B']['top3_fw']))
                    paired['lcp_sum_A'] += ms['A']['lcp1']
                    paired['lcp_sum_B'] += ms['B']['lcp1']
                    paired['commit_sum_A'] += ms['A']['commit']
                    paired['commit_sum_B'] += ms['B']['commit']
                n_events += 1
            processed += 1
            if processed % 20 == 0 or processed == len(records):
                print(f'[prefix] records={processed}/{len(records)} events={n_events} '
                      f'elapsed={time.perf_counter() - t0:.1f}s', flush=True)
    finally:
        rime.close()
        eng.close()

    print(f'\n[key events] total={n_events} records={len(records)} first_word_len={dict(sorted(fw_len_hist.items()))} '
          f'single_char_first_word_records={records_with_fw["single_char_first_word"]}')
    print('group mode    recs events  top1_fw%  top3_fw%  meanLCP  commitAvg  lcp>=1%  align_ok%  inc_top1  inc_ok  remaining>0')
    for g in args.groups:
        if g not in ('A', 'B'):
            continue
        for key in [m for m in modes] + ['all']:
            b = buckets.get((g, key))
            if not b or not b['events']:
                continue
            recs_n = n_by_mode.get(key, len(records)) if key != 'all' else len(records)
            print(f"{g}     {key:9s} {recs_n:4d} {b['events']:6d} "
                  f"{fmt_rate(b['top1_fw'], b['events'])} {fmt_rate(b['top3_fw'], b['events'])} "
                  f"{b['lcp_sum'] / b['events']:7.2f} {b['commit_sum'] / b['events']:8.2f} "
                  f"{fmt_rate(b['lcp_ge1'], b['events'])} {fmt_rate(b['align_ok'], b['events'])} "
                  f"{b['inc_top1']:7d} {b['inc_consumed_ok']:7d} {b['inc_remaining_nonempty']:9d}")
    if 'B' in args.groups:
        print('[A->B paired key events]',
              f"top1_fw rescue={paired['rescue_top1']} hurt={paired['hurt_top1']}",
              f"top3_fw rescue={paired['rescue_top3']} hurt={paired['hurt_top3']}",
              f"lcp_sum A={paired['lcp_sum_A']} B={paired['lcp_sum_B']}",
              f"commit_sum A={paired['commit_sum_A']} B={paired['commit_sum_B']}")
    print('\n[by prefix length, all modes]')
    print('L    events  A_top1_fw%  B_top1_fw%  A_top3_fw%  B_top3_fw%  A_meanLCP  B_meanLCP  A_lcp>=1%  B_lcp>=1%')
    for L in sorted(by_L):
        row = by_L[L]
        if 'A' not in row or not row['A']['events']:
            continue
        a = row.get('A') or new_bucket()
        b = row.get('B') or new_bucket()
        print(f'{L:<4d} {a["events"]:6d} {fmt_rate(a["top1_fw"], a["events"])} '
              f'{fmt_rate(b["top1_fw"], b["events"])} {fmt_rate(a["top3_fw"], a["events"])} '
              f'{fmt_rate(b["top3_fw"], b["events"])} {a["lcp_sum"] / a["events"]:9.2f} '
              f'{(b["lcp_sum"] / b["events"]) if b["events"] else 0:9.2f} '
              f'{fmt_rate(a["lcp_ge1"], a["events"])} {fmt_rate(b["lcp_ge1"], b["events"])}')
    print('\n[full-code positions only: whole-sentence top1/top3]')
    for g in args.groups:
        if g not in ('A', 'B'):
            continue
        for key in modes:
            b = buckets.get((g, key))
            if not b or not b['events']:
                continue
            den = n_by_mode.get(key, 0)
            print(f"  {g} {key}: whole_top1={b['whole_top1']}/{den} whole_top3={b['whole_top3']}/{den}")

    if args.json_out:
        def clean(d):
            return dict(d)
        out = {
            'versions': versions,
            'records': len(records),
            'records_by_mode': dict(n_by_mode),
            'key_events': n_events,
            'first_word_len_hist': dict(sorted(fw_len_hist.items())),
            'single_char_first_word_records': records_with_fw['single_char_first_word'],
            'buckets': {f'{g}/{k}': clean(v) for (g, k), v in buckets.items()},
            'paired': dict(paired),
            'by_prefix_length': {str(L): {g: clean(v) for g, v in row.items()}
                                 for L, row in sorted(by_L.items())},
            'by_L_note': 'by_prefix_length buckets contain full-code whole_top1/whole_top3 only at L==len(code)',
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
