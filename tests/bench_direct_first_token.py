"""Reproduce Codex's direct long-abbrev first-token pick from the cached events.

Rule (exactly as Codex 2026-12-19):
  if len(code) < 6 or set(code) & set("aeiouv"): return None
  eligible = (x for x in ft_candidates
              if 2 <= len(x["text"]) == x["consumed_len"] < len(code))
  return max(eligible, key=lambda x: x["ai_prob"], default=None)

If a candidate is picked it becomes Top-1; otherwise A's Top-1 is kept.
All output is aggregate-only. First-word metric: Top-1 text has the target's
fixed first word as prefix. Full-item-usable: the whole Top-1 text is an exact
prefix of the target (can be committed without a wrong character).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def pick(code, ft_candidates):
    if len(code) < 6 or set(code) & set('aeiouv'):
        return None
    eligible = (
        x for x in ft_candidates or ()
        if 2 <= len(x.get('text') or '') == x.get('consumed_len') < len(code)
    )
    return max(eligible, key=lambda x: x.get('ai_prob', 0.0), default=None)


def new_bucket():
    return {k: 0 for k in (
        'events', 'top1_fw', 'direct_fw', 'rescue', 'hurt', 'picked',
        'eligible', 'a_usable', 'direct_usable', 'whole_events',
        'a_whole', 'direct_whole', 'whole_rescue', 'whole_hurt',
    )}


def add(bucket, m):
    for k in ('events', 'top1_fw', 'direct_fw', 'rescue', 'hurt', 'picked',
              'eligible', 'a_usable', 'direct_usable', 'whole_events',
              'a_whole', 'direct_whole', 'whole_rescue', 'whole_hurt'):
        bucket[k] += int(m.get(k, 0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default=str(blp.BENCH_DIR / 'first_token_events_v1.pkl'))
    ap.add_argument('--json-out', default=None)
    args = ap.parse_args(argv)

    with open(args.events, 'rb') as f:
        data = pickle.load(f)
    events = data['events']
    full_len = {}
    for e in events:
        full_len[e['record']] = max(full_len.get(e['record'], 0), int(e['L']))
    groups = sorted({(e['ctx'], e['target']) for e in events},
                    key=lambda g: hashlib.sha1((g[0] + '\x00' + g[1]).encode('utf8')).hexdigest())
    n_val = max(1, int(round(len(groups) * 0.2)))
    val_groups = set(groups[:n_val])
    print(f'[direct] events={len(events)} records={data.get("records")} '
          f'train/val groups={len(groups)-n_val}/{n_val}', flush=True)

    buckets = {}
    per_event = []
    unique_seen = set()
    unique = {'events': 0, 'rescue': 0, 'hurt': 0, 'picked': 0,
              'a_fw': 0, 'direct_fw': 0}
    hurts = []
    for n, e in enumerate(events):
        code = e['code']
        target = e['target']
        fw_len = int(e['first_word_len'])
        base_top5 = e.get('base_top5') or []
        a_top1 = base_top5[0].lstrip() if base_top5 else ''
        ft = e.get('ft_candidates') or []
        eligible = []
        if len(code) >= 6 and not (set(code) & set('aeiouv')):
            eligible = [x for x in ft
                        if 2 <= len(x.get('text') or '') == x.get('consumed_len') < len(code)]
        chosen = pick(code, ft)
        d_top1 = (chosen.get('text') or '').lstrip() if chosen else a_top1
        a_fw = lcp_len(a_top1, target) >= fw_len
        d_fw = lcp_len(d_top1, target) >= fw_len
        a_usable = bool(a_top1) and target.startswith(a_top1)
        d_usable = bool(d_top1) and target.startswith(d_top1)
        whole = int(e['L']) == full_len.get(e['record'], 0)
        a_whole = bool(whole and a_top1 == target)
        d_whole = bool(whole and d_top1 == target)
        m = {
            'events': 1, 'top1_fw': a_fw, 'direct_fw': d_fw,
            'rescue': (not a_fw) and d_fw, 'hurt': a_fw and (not d_fw),
            'picked': chosen is not None, 'eligible': len(eligible),
            'a_usable': a_usable, 'direct_usable': d_usable,
            'whole_events': whole, 'a_whole': a_whole, 'direct_whole': d_whole,
            'whole_rescue': (not a_whole) and d_whole,
            'whole_hurt': a_whole and (not d_whole),
        }
        split = 'val' if (e['ctx'], e['target']) in val_groups else 'train'
        for key in ((e['mode'], 'all'), ('all', 'all'), (e['mode'], split), ('all', split)):
            b = buckets.get(key)
            if b is None:
                b = buckets[key] = new_bucket()
            add(b, m)
        uk = (e['ctx'], e['target'], code)
        if uk not in unique_seen:
            unique_seen.add(uk)
            unique['events'] += 1
            unique['rescue'] += int(m['rescue'])
            unique['hurt'] += int(m['hurt'])
            unique['picked'] += int(m['picked'])
            unique['a_fw'] += int(a_fw)
            unique['direct_fw'] += int(d_fw)
        if m['hurt']:
            hurts.append({
                'mode': e['mode'], 'code_len': len(code), 'fw_len': fw_len,
                'picked_len': len(d_top1), 'picked_lcp': lcp_len(d_top1, target),
                'picked_prefix_of_target': d_top1 and target.startswith(d_top1),
                'picked_len_lt_fw': len(d_top1) < fw_len,
                'eligible': len(eligible),
                'picked_ai_prob': float(chosen.get('ai_prob') or 0.0) if chosen else 0.0,
                'a_top1_len': len(a_top1),
                'a_top1_lcp': lcp_len(a_top1, target),
            })
        per_event.append({
            'mode': e['mode'], 'split': split, 'code_len': len(code),
            'a_fw': a_fw, 'direct_fw': d_fw, 'picked': chosen is not None,
            'a_usable': a_usable, 'direct_usable': d_usable,
            'whole': whole, 'a_whole': a_whole, 'direct_whole': d_whole,
        })
        if (n + 1) % 500 == 0 or n + 1 == len(events):
            print(f'[direct] {n + 1}/{len(events)}', flush=True)

    print('\n[direct rule] first-word Top1: A / direct / rescue / hurt / picked / eligible-events / whole A->direct')
    for mode in ('full', 'abbr', 'mix_first', 'mix_mid', 'mix_last', 'all'):
        for split in ('all', 'train', 'val'):
            b = buckets.get((mode, split))
            if not b:
                continue
            n = b['events']
            print(f"{mode:9s} {split:5s} n={n:4d} A={b['top1_fw']:4d} direct={b['direct_fw']:4d} "
                  f"rescue/hurt={b['rescue']}/{b['hurt']} picked={b['picked']:4d} "
                  f"eligible={b['eligible']:5d} usable={b['a_usable']}->{b['direct_usable']} "
                  f"whole={b['a_whole']}->{b['direct_whole']} wholeR/H={b['whole_rescue']}/{b['whole_hurt']}")
    print('[dedup by (ctx,target,code)]', unique)
    print(f'[hurt analysis] count={len(hurts)}')
    if hurts:
        print('  modes:', dict(Counter(h['mode'] for h in hurts)))
        print('  picked_len:', dict(sorted(Counter(h['picked_len'] for h in hurts).items())))
        print('  fw_len:', dict(sorted(Counter(h['fw_len'] for h in hurts).items())))
        print('  code_len:', dict(sorted(Counter(h['code_len'] for h in hurts).items())))
        print('  picked_lcp:', dict(sorted(Counter(h['picked_lcp'] for h in hurts).items())))
        print('  picked_prefix_of_target:', dict(Counter(h['picked_prefix_of_target'] for h in hurts)))
        print('  picked_len_lt_fw:', dict(Counter(h['picked_len_lt_fw'] for h in hurts)))
        print('  eligible counts:', dict(sorted(Counter(h['eligible'] for h in hurts).items())))
        print('  avg picked_ai_prob=%.5f avg a_top1_lcp=%.2f' % (
            sum(h['picked_ai_prob'] for h in hurts) / len(hurts),
            sum(h['a_top1_lcp'] for h in hurts) / len(hurts)))
    if args.json_out:
        out = {
            'versions': data.get('versions'),
            'events': len(events),
            'buckets': {f'{m}/{s}': dict(v) for (m, s), v in buckets.items()},
            'dedup': unique,
            'hurt_count': len(hurts),
            'hurt_aggregate': {
                'modes': dict(Counter(h['mode'] for h in hurts)),
                'picked_len': dict(sorted(Counter(h['picked_len'] for h in hurts).items())),
                'fw_len': dict(sorted(Counter(h['fw_len'] for h in hurts).items())),
                'code_len': dict(sorted(Counter(h['code_len'] for h in hurts).items())),
                'picked_lcp': dict(sorted(Counter(h['picked_lcp'] for h in hurts).items())),
                'picked_prefix_of_target': dict(Counter(h['picked_prefix_of_target'] for h in hurts)),
                'picked_len_lt_fw': dict(Counter(h['picked_len_lt_fw'] for h in hurts)),
                'eligible': dict(sorted(Counter(h['eligible'] for h in hurts).items())),
            },
            'hurt_note': 'aggregate counts only; raw personal text stays local',
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
