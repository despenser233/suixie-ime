"""Diagnose where the correct long-phrase path is lost in the segmented decoder.

No 2B inference is used here: only the real InitialIndex vocabulary and the
same incremental_decode candidate-list truncation limits are exercised.
For each abbr record it checks target reachability when candidate lists are:
  current limits (opening 16 / extension 8 per decoder), unlimited, or one side
  unlimited. Then the exact decoder (with optional segment_scorer) can be run
  separately to separate beam pruning from candidate truncation.

Usage:
  python -B -X utf8 tests/diag_segment_loss.py --modes abbr
"""
from __future__ import annotations

import argparse
import pickle
import sys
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--modes', default='abbr')
    ap.add_argument('--model', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--beam', type=int, default=4)
    args = ap.parse_args(argv)

    with open(args.cache, 'rb') as f:
        cache = pickle.load(f)
    modes = {m.strip() for m in args.modes.split(',') if m.strip()}
    records = [r for r in cache['records'] if r.get('group') == 'phrase' and r.get('mode') in modes]
    if args.limit:
        records = records[:args.limit]
    print(f'[trace] records={len(records)} modes={sorted(modes)} beam={args.beam}', flush=True)

    eng, idx = bsa.build_runtime(args.model)
    vocab_words = idx.words
    dec = incremental_decode.SegmentedDecoder()

    seg_cache = {}

    def segments(rem):
        if rem not in seg_cache:
            seg_cache[rem] = dec._dict_segments(rem, vocab_words, mode=2, limit=10 ** 9)
        return seg_cache[rem]

    def limited_segments(rem, limit):
        """Simulate the new length-quota selection for zero-score hits.

        With opening_dist/freq_map absent all hits score 0; _dict_segments calls
        _select_with_length_quota, which round-robins across consumed lengths.
        The unlimited call returns all hits sorted by (-consumed_len, ...).
        """
        full = segments(rem)
        if limit >= len(full):
            return full
        by_len = {}
        for w, l in full:
            by_len.setdefault(l, []).append((w, l))
        ordered_lens = sorted(by_len, reverse=True)
        chosen = []
        pos = {l: 0 for l in ordered_lens}
        while len(chosen) < limit:
            progressed = False
            for l in ordered_lens:
                if pos[l] < len(by_len[l]):
                    chosen.append(by_len[l][pos[l]])
                    pos[l] += 1
                    progressed = True
                    if len(chosen) >= limit:
                        break
            if not progressed:
                break
        chosen.sort(key=lambda x: (-x[1], -len(x[0]), x[0]))
        return chosen

    def reachable(rec, open_limit, ext_limit, ftg=False):
        code = incremental_decode.normalize_code(rec['code'])
        target = rec['target']
        n = len(code)
        opening = []
        # Rime Top-5 opening candidates
        for w in rec['rime20'][:5]:
            if not w:
                continue
            for l in incremental_decode.match_word_prefixes(w, code):
                opening.append((w, l))
        # dictionary opening candidates (new quota selection, opening_dist=None for C)
        opening.extend(limited_segments(code, open_limit))
        if ftg:
            # First-token candidates require a full distribution; the structural
            # pass for C only concerns Rime + dictionary opening. D is reported
            # separately with real distributions.
            pass
        states = set()
        for w, l in opening:
            if l > 0 and l <= n and target.startswith(w):
                states.add((l, len(w)))
        for _step in range(4):
            new = set(states)
            for pos, tp in states:
                if pos >= n or tp >= len(target):
                    continue
                for w, l in limited_segments(code[pos:], ext_limit):
                    if target.startswith(w, tp) and pos + l <= n and tp + len(w) <= len(target):
                        new.add((pos + l, tp + len(w)))
            states = new
        return (n, len(target)) in states

    stats = Counter()
    per = []
    grid = [(16, 8), (32, 8), (64, 8), (128, 8), (256, 8),
            (16, 16), (16, 32), (32, 16), (64, 16), (128, 16), (256, 16),
            (32, 32), (64, 32), (128, 32), (256, 32), (512, 32),
            (10 ** 9, 10 ** 9)]
    grid_counts = Counter()
    for i, r in enumerate(records):
        cur = reachable(r, 16, 8)
        unlimited = reachable(r, 10 ** 9, 10 ** 9)
        open_unlim = reachable(r, 10 ** 9, 8)
        ext_unlim = reachable(r, 16, 10 ** 9)
        for go, ge in grid:
            if reachable(r, go, ge):
                grid_counts[(go, ge)] += 1
        stats['current'] += cur
        stats['unlimited'] += unlimited
        stats['open_unlim'] += open_unlim
        stats['ext_unlim'] += ext_unlim
        if not unlimited:
            stats['not_composable_with_candidate_model'] += 1
        elif cur:
            stats['reachable_but_not_final_ranked'] += 1
        elif open_unlim:
            stats['lost_by_extension_limit'] += 1
        elif ext_unlim:
            stats['lost_by_opening_limit'] += 1
        else:
            stats['lost_by_both_limits'] += 1
        per.append({'idx': i, 'current': cur, 'unlimited': unlimited,
                    'open_unlim': open_unlim, 'ext_unlim': ext_unlim})
        if (i + 1) % 20 == 0 or i + 1 == len(records):
            print(f'[trace] {i + 1}/{len(records)} {dict(stats)}', flush=True)

    print(f'[trace] total={len(records)}')
    for k in ('current', 'open_unlim', 'ext_unlim', 'unlimited',
              'not_composable_with_candidate_model', 'lost_by_opening_limit',
              'lost_by_extension_limit', 'lost_by_both_limits',
              'reachable_but_not_final_ranked'):
        print(f'  {k}: {stats[k]}')
    print(f'[trace] distinct suffix lookups={len(seg_cache)}')
    print('[trace] reachable target count by (opening_limit, extension_limit):')
    for go, ge in grid:
        label_o = 'inf' if go > 100000 else str(go)
        label_e = 'inf' if ge > 100000 else str(ge)
        print(f'  open={label_o:>3s} ext={label_e:>3s}: {grid_counts[(go, ge)]}/101')
    not_comp = [i for i, x in enumerate(per) if not x['unlimited']]
    print(f'[trace] not_composable indices={not_comp}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
