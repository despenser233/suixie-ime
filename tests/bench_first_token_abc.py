"""Run the unlocked A/B/C first-token length-prefix experiment from a cached base pool.

A = base pool ordered by 24d MLP score, no new candidates
B = base pool + pinyin-matched first-token candidates, jointly ranked before Top-5
C = base pool only, with non-duplicated opening-token evidence added to base scores

Uses incremental_decode.rank_with_first_token (Gemini's shared scoring entry)
on the per-keystroke base cache built by tests/bench_first_token_cache.py.
All output is aggregate-only.

Usage:
  python -B -X utf8 tests/bench_first_token_abc.py \
      --events <local first_token_events_v1.pkl> --json-out <local result.json>
"""
from __future__ import annotations

import argparse
import json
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
from input_methods.suixie import incremental_decode


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def new_bucket():
    return {
        'events': 0, 'top1_fw': 0, 'top3_fw': 0, 'lcp_sum': 0, 'commit_sum': 0,
        'lcp_ge1': 0, 'lcp_ge2': 0, 'lcp_ge3': 0,
        'top1_text_changed': 0, 'top3_changed': 0, 'top5_order_changed': 0,
        'new_candidate_top1': 0,
        'whole_events': 0, 'whole_top1': 0, 'whole_top3': 0,
    }


def add(bucket, m, changed, new_top1, order_changed, whole):
    bucket['events'] += 1
    bucket['top1_fw'] += int(m['top1_fw'])
    bucket['top3_fw'] += int(m['top3_fw'])
    bucket['lcp_sum'] += m['lcp1']
    bucket['commit_sum'] += m['commit']
    bucket['lcp_ge1'] += int(m['lcp1'] >= 1)
    bucket['lcp_ge2'] += int(m['lcp1'] >= 2)
    bucket['lcp_ge3'] += int(m['lcp1'] >= 3)
    bucket['top1_text_changed'] += int(changed)
    bucket['top3_changed'] += int(m['top3_changed'])
    bucket['top5_order_changed'] += int(order_changed)
    bucket['new_candidate_top1'] += int(new_top1)
    if whole:
        bucket['whole_events'] += 1
        bucket['whole_top1'] += int(m['whole_top1'])
        bucket['whole_top3'] += int(m['whole_top3'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default=str(blp.BENCH_DIR / 'first_token_events_v1.pkl'))
    ap.add_argument('--modes', default='full,abbr,mix_first,mix_mid,mix_last')
    ap.add_argument('--count', type=int, default=5)
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--sample-per-mode', type=int, default=0,
                    help='L1 fixed sample: first N qualifying records per mode (all their prefix events)')
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    with open(args.events, 'rb') as f:
        data = pickle.load(f)
    t_loaded = time.perf_counter()
    events = data['events']
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    if modes:
        events = [e for e in events if e.get('mode') in modes]
    if args.sample_per_mode:
        chosen = {}
        for e in events:
            m = e['mode']
            recs = chosen.setdefault(m, [])
            if e['record'] not in recs and len(recs) < args.sample_per_mode:
                recs.append(e['record'])
        keep_records = {(m, r) for m, rs in chosen.items() for r in rs}
        events = [e for e in events if (e['mode'], e['record']) in keep_records]
        print(f'[abc] L1 fixed sample per_mode={args.sample_per_mode} '
              f'chosen={ {m: rs for m, rs in chosen.items()} }', flush=True)
    if args.limit:
        events = events[:args.limit]
    if not events:
        raise SystemExit('no events')
    print(f"[abc] events={len(events)} records={data.get('records')} "
          f"by_mode={dict(Counter(e['mode'] for e in events))} "
          f"versions={json.dumps(data.get('versions', {}), ensure_ascii=True, sort_keys=True)}",
          flush=True)

    buckets = {}
    pair = {g: Counter() for g in ('B', 'C')}
    pair_by_mode = {g: {} for g in ('B', 'C')}
    per_event = []
    A_expected = None
    full_len_by_record = {}
    for e in events:
        full_len_by_record[e['record']] = max(full_len_by_record.get(e['record'], 0), int(e['L']))
    for n, e in enumerate(events):
        code = e['code']
        target = e['target']
        fw_len = int(e['first_word_len'])
        base_raw = e['base']
        # Faithful A ordering: MLP score desc, then word (same tie-break as rank_top_k).
        base_sorted = sorted(base_raw, key=lambda b: (-round(float(b['score']), 9), b['text']))
        rime_page = e.get('rime_page') or []
        rime_rank = {w.lstrip(): i for i, w in enumerate(rime_page) if w}
        base_items = []
        for b in base_sorted:
            text = b['text']
            c_len = b.get('consumed_len')
            c_len = int(c_len) if c_len is not None else len(code)
            ap = b.get('ai_prob')
            base_items.append({
                'text': text,
                'source': '+'.join(b.get('sources') or ['base']),
                'consumed_len': c_len,
                'full_cover': bool(c_len == len(code) and c_len > 0),
                'ai_prob': ap,
                'rime_rank': rime_rank.get(text),
                'base_score': float(b['score']),
            })
        base_set = {b['text'] for b in base_sorted}
        inc = e.get('ft_candidates') or []
        inc_texts = {c.get('text') for c in inc if c.get('text')}

        ranked_by_group = {}
        for mode in ('A', 'B', 'C'):
            ranked = incremental_decode.rank_with_first_token(
                base_items, inc, mode=mode, count=args.count, total_code_len=len(code))
            ranked_by_group[mode] = ranked
        a_texts = [r['text'] for r in ranked_by_group['A']]
        whole = (int(e.get('L') or 0) == full_len_by_record.get(e['record'], 0))
        row = {'idx': n, 'mode': e['mode'], 'L': e.get('L')}
        for mode in ('A', 'B', 'C'):
            ranked = ranked_by_group[mode]
            texts = [r['text'] for r in ranked]
            top1 = texts[0] if texts else ''
            lcp1 = lcp_len(top1, target)
            top3_lcp = max((lcp_len(t, target) for t in texts[:3]), default=0)
            commit = len(top1) if top1 and target.startswith(top1) else 0
            m = {
                'top1_fw': lcp1 >= fw_len,
                'top3_fw': top3_lcp >= fw_len,
                'lcp1': lcp1,
                'commit': commit,
                'top3_changed': set(texts[:3]) != set(a_texts[:3]),
                'whole_top1': bool(whole and texts and texts[0] == target),
                'whole_top3': bool(whole and target in texts[:3]),
            }
            top1_item = ranked[0] if ranked else {}
            new_top1 = bool(mode == 'B' and top1 and top1 not in base_set)
            if mode in ('B', 'C'):
                a1_fw = lcp_len(a_texts[0] if a_texts else '', target) >= fw_len
                a_top3_lcp = max((lcp_len(t, target) for t in a_texts[:3]), default=0)
                a3_fw = a_top3_lcp >= fw_len
                pm = pair_by_mode[mode].setdefault(e['mode'], Counter())
                for dst in (pair[mode], pm):
                    dst['top1_fw_rescue'] += int((not a1_fw) and m['top1_fw'])
                    dst['top1_fw_hurt'] += int(a1_fw and (not m['top1_fw']))
                    dst['top3_fw_rescue'] += int((not a3_fw) and m['top3_fw'])
                    dst['top3_fw_hurt'] += int(a3_fw and (not m['top3_fw']))
            key = (mode, e['mode'])
            all_key = (mode, 'all')
            if key not in buckets:
                buckets[key] = new_bucket()
            if all_key not in buckets:
                buckets[all_key] = new_bucket()
            changed = bool(top1 != (a_texts[0] if a_texts else ''))
            order_changed = texts != a_texts
            add(buckets[key], m, changed, new_top1, order_changed, whole)
            add(buckets[all_key], m, changed, new_top1, order_changed, whole)
            row[mode] = {'top1': top1, 'top1_fw': bool(m['top1_fw']), 'top3_fw': bool(m['top3_fw']),
                         'lcp': lcp1, 'commit': commit, 'whole_top1': m['whole_top1'],
                         'whole_top3': m['whole_top3'], 'changed': changed,
                         'new_candidate_top1': new_top1}
        per_event.append(row)
        if (n + 1) % 200 == 0 or n + 1 == len(events):
            print(f'[abc] {n + 1}/{len(events)}', flush=True)

    # A reproduction check against the earlier prefix-replay A result.
    a_all = buckets.get(('A', 'all'))
    print('[A repro] ' + (f"events={a_all['events']} top1_fw={a_all['top1_fw']} "
                          f"top3_fw={a_all['top3_fw']} lcp_sum={a_all['lcp_sum']} "
                          f"commit_sum={a_all['commit_sum']}" if a_all else 'N/A'))

    print('\n=== A/B/C first-token prefix results (events, raw hits/denominators) ===')
    print('group mode       events  top1_fw%  top3_fw%  top1_changed  top3_changed  top5_order_changed  new_top1  meanLCP  commitAvg  lcp>=2%  wholeTop1  wholeTop3')
    for mode in modes + ['all']:
        for g in ('A', 'B', 'C'):
            b = buckets.get((g, mode))
            if not b or not b['events']:
                continue
            n = b['events']
            print(f"{g:5s} {mode:9s} {n:7d} {100*b['top1_fw']/n:8.1f} {100*b['top3_fw']/n:8.1f} "
                  f"{b['top1_text_changed']:12d} {b['top3_changed']:12d} {b['top5_order_changed']:15d} "
                  f"{b['new_candidate_top1']:9d} {b['lcp_sum']/n:8.2f} {b['commit_sum']/n:9.2f} "
                  f"{100*b['lcp_ge2']/n:7.1f} {b['whole_top1']:10d} {b['whole_top3']:10d}")
    for g in ('B', 'C'):
        print(f"[vsA {g}] " + ' '.join(f'{k}={v}' for k, v in sorted(pair[g].items())))
        for m in modes:
            if m in pair_by_mode[g]:
                print(f"  vsA {g}/{m}: " + ' '.join(f'{k}={v}' for k, v in sorted(pair_by_mode[g][m].items())))
    if args.json_out:
        out = {
            'versions': data.get('versions'),
            'event_cache': args.events,
            'event_count': len(events),
            'records': data.get('records'),
            'records_by_mode': data.get('records_by_mode'),
            'first_word_len_hist': data.get('first_word_len_hist'),
            'buckets': {f'{g}/{m}': dict(v) for (g, m), v in buckets.items()},
            'paired_vs_A': {g: dict(v) for g, v in pair.items()},
            'paired_vs_A_by_mode': {g: {m: dict(v) for m, v in d.items()}
                                    for g, d in pair_by_mode.items()},
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    print(f'[timing] load={t_loaded - t_start:.3f}s total={time.perf_counter() - t_start:.3f}s',
          flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
