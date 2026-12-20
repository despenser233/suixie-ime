"""Codex 20:35 top1 learning rate 10-value sweep (fixed home_other=0.010, paged=0.015).

Reuses tier_lr_abc_cache.pkl and exp_tier_lr_abc._fit_init_model / _eval_stream.
Excludes the 2 ambiguous historical is_paging rows -> 309 fit / 463 eval, seeds 0..9.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_top1_lr_sweep.py
"""
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(r'E:\AI\local')
sys.path.insert(0, str(ROOT / 'tests'))
import exp_tier_lr_abc as base

BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
CACHE_PATH = BENCH_DIR / 'tier_lr_abc_cache.pkl'
RESULT_PATH = BENCH_DIR / 'top1_lr_sweep_result.json'

TOP1_RATES = [
    0.00005, 0.000075, 0.0001, 0.00015, 0.0002,
    0.0003, 0.0004, 0.0005, 0.00075, 0.001,
]


def main():
    with CACHE_PATH.open('rb') as f:
        payload = pickle.load(f)
    rows = payload['rows']
    cut = int(len(rows) * 0.40)  # 309
    fit_rows = rows[:cut]
    raw_eval = rows[cut:]
    eval_rows = [r for r in raw_eval if r['pick_tier'] != 'paged']
    print(f'fit={len(fit_rows)}, raw_eval={len(raw_eval)}, eval_no_paged={len(eval_rows)}, '
          f'top1={sum(r["pick_tier"]=="top1" for r in eval_rows)}, '
          f'home_other={sum(r["pick_tier"]=="home_other" for r in eval_rows)}')

    seeds = list(range(10))
    init_models = {sd: base._fit_init_model(fit_rows, seed=sd) for sd in seeds}

    table = []
    base_preds = None
    for lr in TOP1_RATES:
        rates = {'top1': lr, 'home_other': 0.010, 'paged': 0.015}
        seed_res = []
        seed_preds = []
        for sd in seeds:
            pt, pr, _ = base._eval_stream(init_models[sd], eval_rows, rates)
            seed_res.append(pt)
            seed_preds.append(pr)
        if base_preds is None:
            base_preds = seed_preds

        all_t1 = sum(x['all']['t1'] for x in seed_res) / len(seeds)
        top1_t1 = sum(x['top1']['t1'] for x in seed_res) / len(seeds)
        other_t1 = sum(x['home_other']['t1'] for x in seed_res) / len(seeds)
        ce_all = sum(x['all']['avg_ce'] for x in seed_res) / len(seeds)

        wins = losses = 0
        sw = st = sl = 0
        for bp, cp in zip(base_preds, seed_preds):
            w = sum((not b[0]) and c[0] for b, c in zip(bp, cp))
            l = sum(b[0] and (not c[0]) for b, c in zip(bp, cp))
            wins += w
            losses += l
            if w > l:
                sw += 1
            elif w < l:
                sl += 1
            else:
                st += 1

        row = {
            'top1_lr': lr,
            'all_t1_mean': round(all_t1, 2),
            'all_t1_pct': round(all_t1 / len(eval_rows) * 100.0, 2),
            'top1_group_mean': round(top1_t1, 2),
            'home_other_mean': round(other_t1, 2),
            'home_other_pct': round(other_t1 / 61.0 * 100.0, 2),
            'avg_ce': round(ce_all, 4),
            'gain_vs_base': round(wins / len(seeds), 2),
            'loss_vs_base': round(losses / len(seeds), 2),
            'seed_wtl': f'{sw}/{st}/{sl}',
        }
        table.append(row)
        print(json.dumps(row, ensure_ascii=False))

    RESULT_PATH.write_text(json.dumps({
        'fit_n': len(fit_rows),
        'eval_n': len(eval_rows),
        'fixed_home_other': 0.010,
        'fixed_paged': 0.015,
        'seeds': seeds,
        'table': table,
    }, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Saved: {RESULT_PATH}')


if __name__ == '__main__':
    main()
