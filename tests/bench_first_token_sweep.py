"""54-combination first-token ranking sweep on the cached A-side events.

Codex 2026-12-19: reuse first_token_events_v1.pkl, do not rebuild caches or load 2B.
  C: open_bonus_weight in {0.125, 0.25, 0.5, 1, 2, 4} (6)
  B: same 6 weights x new_cand_margin/open_bonus_weight in
     {0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1.05} (48)
  margin = weight * ratio.

Group holdout (~20%): source-sentence id is absent in the fixed cache, so groups
are (context, target) -- same target/context, all modes and all prefix keys in
one group. Selection is strictly on the training groups; held-out groups are
only used for paired validation. All outputs are aggregate-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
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
from input_methods.suixie import incremental_decode

WEIGHTS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RATIOS = (0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1.05)


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def new_bucket():
    return {k: 0 for k in (
        'events', 'top1_fw', 'top3_fw', 'lcp_sum', 'commit_sum',
        'rescue1', 'hurt1', 'rescue3', 'hurt3', 'changed1', 'changed3',
        'new_top1', 'whole_events', 'whole_top1', 'whole_top3',
        'whole_rescue1', 'whole_hurt1', 'whole_rescue3', 'whole_hurt3',
    )}


def add_bucket(bucket, m, changed1, changed3, new_top1, whole_metrics=None):
    bucket['events'] += 1
    bucket['top1_fw'] += int(m['top1_fw'])
    bucket['top3_fw'] += int(m['top3_fw'])
    bucket['lcp_sum'] += m['lcp1']
    bucket['commit_sum'] += m['commit']
    bucket['rescue1'] += int(m['rescue1'])
    bucket['hurt1'] += int(m['hurt1'])
    bucket['rescue3'] += int(m['rescue3'])
    bucket['hurt3'] += int(m['hurt3'])
    bucket['changed1'] += int(changed1)
    bucket['changed3'] += int(changed3)
    bucket['new_top1'] += int(new_top1)
    if whole_metrics is not None:
        bucket['whole_events'] += 1
        bucket['whole_top1'] += int(whole_metrics['top1'])
        bucket['whole_top3'] += int(whole_metrics['top3'])
        bucket['whole_rescue1'] += int(whole_metrics['rescue1'])
        bucket['whole_hurt1'] += int(whole_metrics['hurt1'])
        bucket['whole_rescue3'] += int(whole_metrics['rescue3'])
        bucket['whole_hurt3'] += int(whole_metrics['hurt3'])


def metrics_for_texts(texts, target, fw_len, a_texts, base_set, mode, whole, a_whole):
    top1 = texts[0] if texts else ''
    lcp1 = lcp_len(top1, target)
    top3_lcp = max((lcp_len(t, target) for t in texts[:3]), default=0)
    a1 = lcp_len(a_texts[0] if a_texts else '', target) >= fw_len
    a3 = max((lcp_len(t, target) for t in a_texts[:3]), default=0) >= fw_len
    m1 = lcp1 >= fw_len
    m3 = top3_lcp >= fw_len
    out = {
        'top1_fw': m1, 'top3_fw': m3, 'lcp1': lcp1,
        'commit': len(top1) if top1 and target.startswith(top1) else 0,
        'rescue1': (not a1) and m1, 'hurt1': a1 and (not m1),
        'rescue3': (not a3) and m3, 'hurt3': a3 and (not m3),
    }
    whole_metrics = None
    if whole:
        wt1 = bool(texts and texts[0] == target)
        wt3 = bool(target in texts[:3])
        whole_metrics = {
            'top1': wt1, 'top3': wt3,
            'rescue1': (not a_whole['top1']) and wt1,
            'hurt1': a_whole['top1'] and (not wt1),
            'rescue3': (not a_whole['top3']) and wt3,
            'hurt3': a_whole['top3'] and (not wt3),
        }
    return out, whole_metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default=str(blp.BENCH_DIR / 'first_token_events_v1.pkl'))
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--train-frac', type=float, default=0.8)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)
    t_all = time.perf_counter()

    with open(args.events, 'rb') as f:
        data = pickle.load(f)
    events = data['events']
    if args.limit:
        events = events[:args.limit]
    if not events:
        raise SystemExit('no events')
    t_load = time.perf_counter()

    full_len = {}
    for e in events:
        full_len[e['record']] = max(full_len.get(e['record'], 0), int(e['L']))
    groups = sorted({(e['ctx'], e['target']) for e in events},
                    key=lambda g: hashlib.sha1((g[0] + '\x00' + g[1]).encode('utf8')).hexdigest())
    n_val = max(1, int(round(len(groups) * (1.0 - args.train_frac))))
    val_groups = set(groups[:n_val])
    split_of = {(e['ctx'], e['target']): ('val' if (e['ctx'], e['target']) in val_groups else 'train')
                for e in events}
    print(f'[sweep] events={len(events)} groups={len(groups)} train_groups={len(groups) - n_val} '
          f'val_groups={n_val} loaded={t_load - t_all:.2f}s', flush=True)

    # Precompute base_items / inc candidates only once. Same process reuses them.
    prepared = []
    for e in events:
        code = e['code']
        target = e['target']
        fw_len = int(e['first_word_len'])
        base_raw = e['base']
        base_sorted = sorted(base_raw, key=lambda b: (-round(float(b['score']), 9), b['text']))
        rime_page = e.get('rime_page') or []
        rime_rank = {w.lstrip(): i for i, w in enumerate(rime_page) if w}
        base_items = []
        for b in base_sorted:
            c_len = b.get('consumed_len')
            c_len = int(c_len) if c_len is not None else len(code)
            ap = b.get('ai_prob')
            base_items.append({
                'text': b['text'],
                'source': '+'.join(b.get('sources') or ['base']),
                'consumed_len': c_len,
                'full_cover': bool(c_len == len(code) and c_len > 0),
                'ai_prob': ap,
                'rime_rank': rime_rank.get(b['text']),
                'base_score': float(b['score']),
            })
        prepared.append({
            'code': code, 'target': target, 'fw_len': fw_len, 'mode': e['mode'],
            'split': split_of[(e['ctx'], e['target'])],
            'whole': int(e['L']) == full_len.get(e['record'], 0),
            'base_items': base_items,
            'base_set': {b['text'] for b in base_sorted},
            'inc': e.get('ft_candidates') or [],
        })

    combos = []
    for w in WEIGHTS:
        combos.append({'id': f'C_w{w}', 'mode': 'C', 'weight': w, 'ratio': None, 'margin': None})
    for w in WEIGHTS:
        for r in RATIOS:
            combos.append({'id': f'B_w{w}_r{r}', 'mode': 'B', 'weight': w,
                           'ratio': r, 'margin': w * r})
    bucket = {}
    for c in combos:
        for split in ('all', 'train', 'val'):
            for scope in ['all']:
                bucket[(c['id'], split, scope)] = new_bucket()

    t_sweep = time.perf_counter()
    default_ids = {'B', 'C'}
    for n, e in enumerate(prepared):
        # A baseline once
        ranked_a = incremental_decode.rank_with_first_token(
            e['base_items'], e['inc'], mode='A', count=5, total_code_len=len(e['code']))
        a_texts = [r['text'] for r in ranked_a]
        a1 = lcp_len(a_texts[0] if a_texts else '', e['target']) >= e['fw_len']
        a3 = max((lcp_len(t, e['target']) for t in a_texts[:3]), default=0) >= e['fw_len']
        a_whole = {}
        if e['whole']:
            a_whole = {'top1': bool(a_texts and a_texts[0] == e['target']),
                       'top3': e['target'] in a_texts[:3],
                       'rescue1': 0, 'hurt1': 0, 'rescue3': 0, 'hurt3': 0}
        else:
            a_whole = {'top1': False, 'top3': False,
                       'rescue1': 0, 'hurt1': 0, 'rescue3': 0, 'hurt3': 0}
        # A metrics
        for split in ('all', e['split']):
            b = bucket.get(('A', split, 'all'))
            if b is None:
                b = bucket[('A', split, 'all')] = new_bucket()
            add_bucket(b, {'top1_fw': a1, 'top3_fw': a3, 'lcp1': lcp_len(a_texts[0] if a_texts else '', e['target']),
                           'commit': 0, 'rescue1': 0, 'hurt1': 0, 'rescue3': 0, 'hurt3': 0},
                       0, 0, 0, a_whole if e['whole'] else None)
        for c in combos:
            ranked = incremental_decode.rank_with_first_token(
                e['base_items'], e['inc'], mode=c['mode'], count=5,
                open_bonus_weight=c['weight'],
                new_cand_margin=(c['margin'] if c['margin'] is not None else 1.0),
                total_code_len=len(e['code']))
            texts = [r['text'] for r in ranked]
            top1 = texts[0] if texts else ''
            m, wm = metrics_for_texts(texts, e['target'], e['fw_len'], a_texts,
                                      e['base_set'], c['mode'], e['whole'], a_whole)
            changed1 = top1 != (a_texts[0] if a_texts else '')
            changed3 = set(texts[:3]) != set(a_texts[:3])
            new_top1 = c['mode'] == 'B' and bool(top1) and top1 not in e['base_set']
            # update all + split, plus all-split mode scope
            for split in ('all', e['split']):
                key = (c['id'], split, 'all')
                if key not in bucket:
                    bucket[key] = new_bucket()
                add_bucket(bucket[key], m, changed1, changed3, new_top1, wm)
                mkey = (c['id'], split, e['mode'])
                if mkey not in bucket:
                    bucket[mkey] = new_bucket()
                add_bucket(bucket[mkey], m, changed1, changed3, new_top1, wm)
        if (n + 1) % 100 == 0 or n + 1 == len(prepared):
            print(f'[sweep] {n + 1}/{len(prepared)} elapsed={time.perf_counter() - t_sweep:.1f}s', flush=True)
    t_sweep_end = time.perf_counter()

    # Baseline reproduction check
    def find_combo(mode, w, r=None):
        for c in combos:
            if c['mode'] == mode and c['weight'] == w and (mode != 'B' or c['ratio'] == r):
                return c['id']
        return None
    base_b = bucket[(find_combo('B', 1.0, 0.5), 'all', 'all')]
    base_c = bucket[(find_combo('C', 1.0), 'all', 'all')]
    a_all = bucket[('A', 'all', 'all')]
    print(f"[baseline] A top1_fw={a_all['top1_fw']}/{a_all['events']} "
          f"B(default)={base_b['top1_fw']}/{base_b['events']} "
          f"C(default)={base_c['top1_fw']}/{base_c['events']}", flush=True)

    def net(b, field):
        if field == 'top1':
            return b['rescue1'] - b['hurt1']
        if field == 'top3':
            return b['rescue3'] - b['hurt3']
        return b['whole_rescue1'] - b['whole_hurt1']

    def rank_key(c):
        tr = bucket[(c['id'], 'train', 'all')]
        return (tr['rescue1'] - tr['hurt1'], tr['whole_rescue1'] - tr['whole_hurt1'],
                tr['rescue3'] - tr['hurt3'], -tr['hurt1'])

    leaders = {}
    for mode in ('B', 'C'):
        arr = sorted([c for c in combos if c['mode'] == mode], key=rank_key, reverse=True)
        leaders[mode] = arr[:3]

    print('\n[top3 by TRAIN top1 first-word net; holdout is validation only]')
    for mode in ('B', 'C'):
        print(f'--- {mode} ---')
        for c in leaders[mode]:
            for split in ('train', 'val'):
                b = bucket[(c['id'], split, 'all')]
                n = b['events'] or 1
                print(f"{mode} {c['id']:16s} w={c['weight']:>5} ratio={str(c['ratio']):>4} margin={str(c['margin']):>5} "
                      f"{split:5s} n={b['events']:4d} top1={b['top1_fw']:4d}/{n} "
                      f"rescue/hurt/net={b['rescue1']}/{b['hurt1']}/{net(b,'top1')} "
                      f"changed1={b['changed1']:4d} top3={b['top3_fw']:4d} "
                      f"top3r/h/n={b['rescue3']}/{b['hurt3']}/{net(b,'top3')} "
                      f"whole={b['whole_top1']}/{b['whole_events']} wholeNet={net(b,'whole')} "
                      f"meanLcp={b['lcp_sum']/n:.2f} commit={b['commit_sum']/n:.2f} newTop1={b['new_top1']}")
    print('\n[all 54 combos, train/val summary sorted by train top1 net]')
    arr = sorted(combos, key=rank_key, reverse=True)
    for c in arr:
        tr = bucket[(c['id'], 'train', 'all')]
        va = bucket[(c['id'], 'val', 'all')]
        print(f"{c['mode']} {c['id']:16s} w={c['weight']:>5} ratio={str(c['ratio']):>4} "
              f"train1={tr['top1_fw']}/{tr['events']} net={net(tr,'top1')} "
              f"val1={va['top1_fw']}/{va['events']} net={net(va,'top1')} "
              f"trainWholeNet={net(tr,'whole')} valWholeNet={net(va,'whole')}")

    if args.json_out:
        # include per-mode all-split bucket for each combo too
        out = {
            'versions': data.get('versions'),
            'events': args.events,
            'event_count': len(events),
            'record_count': data.get('records'),
            'groups': len(groups),
            'train_groups': len(groups) - n_val,
            'val_groups': n_val,
            'group_definition': 'fallback: (context, target); all modes/prefixes of a target stay together',
            'weights': list(WEIGHTS),
            'ratios': list(RATIOS),
            'combos': combos,
            'buckets': {f'{cid}/{split}/{scope}': dict(b) for (cid, split, scope), b in bucket.items()},
            'leaders': {mode: [c['id'] for c in cs] for mode, cs in leaders.items()},
            'elapsed_seconds': {
                'load': round(t_load - t_all, 3),
                'sweep': round(t_sweep_end - t_sweep, 3),
                'total': round(time.perf_counter() - t_all, 3),
            },
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    print(f'[timing] load={t_load - t_all:.2f}s sweep={t_sweep_end - t_sweep:.2f}s '
          f'total={time.perf_counter() - t_all:.2f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
