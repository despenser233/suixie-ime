"""Split pf into (code_freq, global_freq, user_word_freq) A/B/C experiment (isolated).

Groups (all FP32 MLP, hidden=24, from scratch, seeds 0..9):
  - A (25 -> 24 -> 1): original 25d features (pf at index 7)
  - B (27 -> 24 -> 1): replace pf (index 7) with (code_freq, global_freq, user_word_freq)
  - C (28 -> 24 -> 1): keep all 25d features + append (code_freq, global_freq, user_word_freq)

Uses:
  - Real 32-bit Rime cache from exp_lora_lr/rime_cache.pkl (830 real chronological events)
  - Real Qwen3.5-2B Vulkan + live personal-2b.gguf LoRA (94B214FD04C5) AI scores (computed once)
  - Empty starting PersonalMemory replayed chronologically (no end-of-period leakage)
  - First 40% fit, last 60% holdout eval (frozen weights)
  - Interleaved 32-bit PIME Python FP32 latency benchmark (extract / MLP forward / full rerank)

Usage:
  1) Build AI + union + feature cache (once):
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_pf_split.py --build-cache
  2) Train & evaluate A/B/C across seeds 0..9:
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_pf_split.py --train-eval
  3) Run interleaved 32-bit FP32 latency benchmark:
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_pf_split.py --bench-32
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
RIME_CACHE = BENCH_DIR / 'exp_lora_lr' / 'rime_cache.pkl'
OUT_DIR = BENCH_DIR / 'exp_pf_split'
PF_CACHE = OUT_DIR / 'pf_split_cache.pkl'
RESULT_PATH = OUT_DIR / 'pf_split_tanh_result.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
_LOG1P_12 = math.log1p(12.0)


def sha12(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def split_pf_scores(mem, code, word, context='', use_ctx=True):
    """Return (code_freq, global_freq, user_word_freq, code_hits, global_hits, uw_hits) matching rerank.py."""
    key_word = word.lstrip()
    c = (code or '').lower()
    rec = mem.entries.get((c, key_word)) if c else None
    code_hits = float(rec[0]) if rec is not None else 0.0
    grec = mem.entries.get(('', key_word))
    global_hits = float(grec[0]) if grec is not None else 0.0
    uw_hits = float(mem.user_words_by_code.get(c, {}).get(key_word, 0)) if c else 0.0
    ctx_hits = 0.0
    if use_ctx and context and len(context) >= 2:
        for n in (6, 4, 2):
            if len(context) >= n:
                crec = mem.ctx_entries.get((context[-n:], c, key_word))
                if crec is not None:
                    ctx_hits = float(crec[0])
                    break
    sup = 1.0
    if context and len(context) >= 2 and ctx_hits <= 0.0 and c:
        ctxs = mem.word_contexts.get((c, key_word))
        if ctxs and len(ctxs) == 1 and '' not in ctxs:
            sup = 0.30
    cf = min(1.0, math.log1p(code_hits) / _LOG1P_12) * sup
    gf = min(1.0, math.log1p(global_hits) / _LOG1P_12) * sup
    uf = min(1.0, math.log1p(uw_hits) / _LOG1P_12) * sup
    return cf, gf, uf, code_hits, global_hits, uw_hits


def _make_feats(f25, split3, group):
    cf, gf, uf = split3
    if group == 'A':
        return list(f25)
    if group == 'B':
        return list(f25[:7]) + [cf, gf, uf] + list(f25[8:])
    if group == 'C':
        return list(f25) + [cf, gf, uf]
    raise ValueError(group)


def cmd_build_cache():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with RIME_CACHE.open('rb') as f:
        rc = pickle.load(f)
    rows = rc['rows']
    lora_sha = sha12(LIVE_LORA)
    print(f'Building pf cache on {len(rows)} rows with LIVE LoRA {lora_sha}...', flush=True)

    engine = Predictor(2)
    index = InitialIndex(engine)
    items = []
    mem = rerank.PersonalMemory()
    stats = {
        'nonzero_code': 0,
        'nonzero_global': 0,
        'nonzero_uw': 0,
        'pages_with_diff_sources': 0,
        'pages_with_any_pf': 0,
    }
    try:
        engine.adapter(LIVE_LORA)
        prev_ctx = None
        for r in rows:
            ctx = r['ctx_tail']
            code = r['code']
            pre = r['preedit']
            target = r['target']
            rime_cands = r['rime_cands']
            if ctx != prev_ctx:
                engine.reset()
                engine.capture_distribution = True
                engine.predict(ctx if ctx else '。')
                dist = engine.distribution
                prev_ctx = ctx
            ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []

            u_cands, meta = shadow_eval.build_raw_union(
                ai_items, rime_cands, code, False, ctx, mem, True, pre, count=8
            )
            now_m = time.monotonic()
            if u_cands:
                _, _, f25_list = shadow_eval.extract_shared_features(
                    (), u_cands, ai_items, rime_cands, pre, meta['norm_code'],
                    meta['is_syllable'], ctx, mem, now_m, meta, learning_on=True,
                )
                split_list = [split_pf_scores(mem, meta['norm_code'], w, ctx) for w in u_cands]
            else:
                f25_list = []
                split_list = []

            any_pf = False
            diff_src = False
            has_uw = False
            for sp in split_list:
                cf, gf, uf, ch, gh, uh = sp
                if ch > 0:
                    stats['nonzero_code'] += 1
                    any_pf = True
                if gh > 0:
                    stats['nonzero_global'] += 1
                    any_pf = True
                if uh > 0:
                    stats['nonzero_uw'] += 1
                    any_pf = True
                    has_uw = True
                if len({round(cf, 6), round(gf, 6), round(uf, 6)}) > 1:
                    diff_src = True
            if any_pf:
                stats['pages_with_any_pf'] += 1
            if diff_src:
                stats['pages_with_diff_sources'] += 1

            items.append({
                'code': code,
                'norm_code': meta['norm_code'],
                'preedit': pre,
                'is_syllable': meta['is_syllable'],
                'ctx': ctx,
                'target': target,
                'rime_cands': rime_cands,
                'ai_items': ai_items,
                'u_cands': u_cands,
                'f25': f25_list,
                'split3': [(sp[0], sp[1], sp[2]) for sp in split_list],
                'has_pf': any_pf,
                'has_uw': has_uw,
                'pick_tier': r.get('pick_tier'),
                'is_paging': bool(r.get('is_paging')),
            })
            # Chronological update matching live delta (no future leakage)
            delta = 2 if r.get('is_paging') else 1
            mem.record(code, target, ctx, delta=delta)
    finally:
        engine.close()

    with PF_CACHE.open('wb') as f:
        pickle.dump({'lora_sha12': lora_sha, 'stats': stats, 'items': items}, f)
    print('PF CACHE OK:', json.dumps(stats, ensure_ascii=False), flush=True)


def _train_mlp_numpy(np, pages, dim, seed, hidden=24, epochs=3, lr=0.015, l2=1e-4):
    """FP32 pairwise cross-entropy MLP matching live shadow_eval/idle_ranker (dim -> 24 -> 1, tanh)."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, math.sqrt(1.0 / max(1, dim)), size=(hidden, dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np.zeros(hidden, dtype=np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    order = list(range(len(pages)))
    py_rng = __import__('random').Random(seed)
    for _ in range(epochs):
        py_rng.shuffle(order)
        for idx in order:
            X, t_idx = pages[idx]
            h = np.tanh(X @ w1.T + b1)
            s = h @ w2 + b2[0]
            s = s - np.max(s)
            ex = np.exp(s)
            p = ex / (np.sum(ex) + np.float32(1e-12))
            g_s = p
            g_s[t_idx] -= np.float32(1.0)
            g_w2 = g_s @ h
            g_h = np.outer(g_s, w2)
            g_pre = g_h * (np.float32(1.0) - h * h)
            g_w1 = g_pre.T @ X
            g_b1 = np.sum(g_pre, axis=0)
            w2 -= np.float32(lr) * (g_w2 + np.float32(l2) * w2)
            w1 -= np.float32(lr) * (g_w1 + np.float32(l2) * w1)
            b1 -= np.float32(lr) * g_b1
    return w1, b1, w2, b2


def _eval_mlp_numpy(np, model, pages):
    w1, b1, w2, b2 = model
    preds = []
    for X, t_idx, row_meta in pages:
        if t_idx < 0 or X.shape[0] == 0:
            preds.append((0, row_meta))
            continue
        h = np.tanh(X @ w1.T + b1)
        s = h @ w2 + b2[0]
        order = np.argsort(-s, kind='stable')
        pos = int(np.where(order == t_idx)[0][0]) + 1
        preds.append((pos, row_meta))
    return preds


def cmd_train_eval():
    import numpy as np
    with PF_CACHE.open('rb') as f:
        data = pickle.load(f)
    items = data['items']
    n = len(items)
    split_idx = int(n * 0.4)
    fit_items = items[:split_idx]
    eval_items = items[split_idx:]
    print(f'Split: fit={len(fit_items)} (40%), eval={len(eval_items)} (60%), total={n}', flush=True)
    print('Source stats:', json.dumps(data['stats'], ensure_ascii=False), flush=True)

    # Build per-group matrices once
    group_dims = {'A': 25, 'B': 27, 'C': 28}
    fit_pages = {}
    eval_pages = {}
    for g in ('A', 'B', 'C'):
        fp = []
        for it in fit_items:
            if not it['u_cands']:
                continue
            try:
                t_idx = [c.lstrip() for c in it['u_cands']].index(it['target'])
            except ValueError:
                continue
            X = np.asarray([_make_feats(f25, sp, g) for f25, sp in zip(it['f25'], it['split3'])], dtype=np.float32)
            fp.append((X, t_idx))
        fit_pages[g] = fp

        ep = []
        for it in eval_items:
            if not it['u_cands']:
                ep.append((np.zeros((0, group_dims[g]), dtype=np.float32), -1, it))
                continue
            try:
                t_idx = [c.lstrip() for c in it['u_cands']].index(it['target'])
            except ValueError:
                t_idx = -1
            X = np.asarray([_make_feats(f25, sp, g) for f25, sp in zip(it['f25'], it['split3'])], dtype=np.float32)
            ep.append((X, t_idx, it))
        eval_pages[g] = ep

    seeds = list(range(10))
    summary = {g: {'t1': [], 't8': [], 'miss': [], 'in_pool_t1': [], 'pf_t1': [], 'ho_t1': [], 'pg_t1': [], 'uw_t1': []} for g in ('A', 'B', 'C')}
    seed_t1_hits = {g: [] for g in ('A', 'B', 'C')}
    win_vs_a = {'B': [], 'C': []}
    loss_vs_a = {'B': [], 'C': []}

    n_eval = len(eval_items)
    n_in_pool = sum(1 for _, ti, _ in eval_pages['A'] if ti >= 0)
    n_pf = sum(1 for _, _, it in eval_pages['A'] if it['has_pf'])
    n_ho = sum(1 for _, _, it in eval_pages['A'] if it.get('pick_tier') == 'home_other')
    n_pg = sum(1 for _, _, it in eval_pages['A'] if it.get('is_paging'))
    n_uw = sum(1 for _, _, it in eval_pages['A'] if it.get('has_uw'))

    for seed in seeds:
        cur_hits = {}
        for g in ('A', 'B', 'C'):
            m = _train_mlp_numpy(np, fit_pages[g], group_dims[g], seed)
            preds = _eval_mlp_numpy(np, m, eval_pages[g])
            t1_vec = [1 if rk == 1 else 0 for rk, _ in preds]
            t1 = sum(t1_vec)
            t8 = sum(1 for rk, _ in preds if 1 <= rk <= 8)
            miss = sum(1 for rk, _ in preds if rk == 0)
            pf_t1 = sum(1 for rk, it in preds if it['has_pf'] and rk == 1)
            ho_t1 = sum(1 for rk, it in preds if it.get('pick_tier') == 'home_other' and rk == 1)
            pg_t1 = sum(1 for rk, it in preds if it.get('is_paging') and rk == 1)
            uw_t1 = sum(1 for rk, it in preds if it.get('has_uw') and rk == 1)
            summary[g]['t1'].append(t1)
            summary[g]['t8'].append(t8)
            summary[g]['miss'].append(miss)
            summary[g]['in_pool_t1'].append(t1 / max(1, n_in_pool))
            summary[g]['pf_t1'].append(pf_t1)
            summary[g]['ho_t1'].append(ho_t1)
            summary[g]['pg_t1'].append(pg_t1)
            summary[g]['uw_t1'].append(uw_t1)
            cur_hits[g] = t1_vec
            seed_t1_hits[g].append(t1)
        for g in ('B', 'C'):
            w = sum(1 for a, b in zip(cur_hits['A'], cur_hits[g]) if b and not a)
            l = sum(1 for a, b in zip(cur_hits['A'], cur_hits[g]) if a and not b)
            win_vs_a[g].append(w)
            loss_vs_a[g].append(l)

    out = {
        'lora_sha12': data['lora_sha12'],
        'source_stats': data['stats'],
        'fit_n': len(fit_items),
        'fit_usable': len(fit_pages['A']),
        'eval_n': n_eval,
        'in_pool_n': n_in_pool,
        'pf_n': n_pf,
        'home_other_n': n_ho,
        'paging_n': n_pg,
        'uw_n': n_uw,
        'groups': {},
    }
    print(f'\nSubsets (eval n={n_eval}): in_pool={n_in_pool}, has_pf={n_pf}, home_other={n_ho}, paging={n_pg}, has_uw={n_uw}')
    for g in ('A', 'B', 'C'):
        s = summary[g]
        t1_mean = statistics.mean(s['t1'])
        t1_min, t1_max = min(s['t1']), max(s['t1'])
        t8_mean = statistics.mean(s['t8'])
        miss_mean = statistics.mean(s['miss'])
        pf_mean = statistics.mean(s['pf_t1'])
        ho_mean = statistics.mean(s['ho_t1'])
        pg_mean = statistics.mean(s['pg_t1'])
        uw_mean = statistics.mean(s['uw_t1'])
        w_m = statistics.mean(win_vs_a[g]) if g != 'A' else 0.0
        l_m = statistics.mean(loss_vs_a[g]) if g != 'A' else 0.0
        out['groups'][g] = {
            'dim': group_dims[g],
            't1_mean': round(t1_mean, 2),
            't1_pct': round(100.0 * t1_mean / max(1, n_eval), 2),
            't1_range': [t1_min, t1_max],
            'in_pool_t1_pct': round(100.0 * statistics.mean(s['in_pool_t1']), 2),
            't8_mean': round(t8_mean, 2),
            'miss_mean': round(miss_mean, 2),
            'pf_t1_mean': round(pf_mean, 2),
            'ho_t1_mean': round(ho_mean, 2),
            'pg_t1_mean': round(pg_mean, 2),
            'uw_t1_mean': round(uw_mean, 2),
            'win_vs_a': round(w_m, 2),
            'loss_vs_a': round(l_m, 2),
            'per_seed_t1': s['t1'],
            'per_seed_delta_vs_a': [s['t1'][i] - summary['A']['t1'][i] for i in range(len(seeds))],
            'wtl_vs_a': [
                sum(1 for i in range(len(seeds)) if s['t1'][i] > summary['A']['t1'][i]),
                sum(1 for i in range(len(seeds)) if s['t1'][i] == summary['A']['t1'][i]),
                sum(1 for i in range(len(seeds)) if s['t1'][i] < summary['A']['t1'][i]),
            ],
        }
        print(
            f'[{g} {group_dims[g]}d] Top1={t1_mean:.2f}/{n_eval} ({out["groups"][g]["t1_pct"]}%) [{t1_min}..{t1_max}] '
            f'poolT1={out["groups"][g]["in_pool_t1_pct"]}% Top8={t8_mean:.1f} miss={miss_mean:.1f} '
            f'vsA=+{w_m:.2f}/-{l_m:.2f} wtl={out["groups"][g]["wtl_vs_a"]} pf={pf_mean:.1f}/{n_pf} ho={ho_mean:.1f}/{n_ho} pg={pg_mean:.1f}/{n_pg} uw={uw_mean:.1f}/{n_uw}'
        )
        if g != 'A':
            print(f'  per-seed delta vs A: {out["groups"][g]["per_seed_delta_vs_a"]}')
    RESULT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf8')
    print('SAVED:', RESULT_PATH)


def _bench_32_worker():
    """Run interleaved FP32 timing inside 32-bit PIME Python (pure Python fallback if no numpy)."""
    import random as _rand
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from input_methods.suixie import rerank, shadow_eval

    with PF_CACHE.open('rb') as f:
        data = pickle.load(f)
    items = [it for it in data['items'] if it['u_cands']][:200]
    mem = rerank.PersonalMemory()
    for it in data['items'][:200]:
        mem.record(it['code'], it['target'], it['ctx'], delta=1)

    dims = {'A': 25, 'B': 27, 'C': 28}
    models = {}
    rng = _rand.Random(0)
    for g, d in dims.items():
        w1 = [[rng.gauss(0.0, 0.1) for _ in range(d)] for _ in range(24)]
        b1 = [0.0] * 24
        w2 = [rng.gauss(0.0, 0.1) for _ in range(24)]
        models[g] = (w1, b1, w2)

    def _forward_py(feats, model):
        w1, b1, w2 = model
        out = []
        for x in feats:
            s = 0.0
            for j in range(24):
                row = w1[j]
                acc = b1[j]
                for a, b in zip(row, x):
                    acc += a * b
                if acc > 0.0:
                    s += acc * w2[j]
            out.append(s)
        return out

    def _run_once(it, g):
        t0 = time.perf_counter()
        u_cands, meta = shadow_eval.build_raw_union(
            it['ai_items'], it['rime_cands'], it['code'], False, it['ctx'], mem, True, it['preedit'], count=8
        )
        _, _, f25_list = shadow_eval.extract_shared_features(
            (), u_cands, it['ai_items'], it['rime_cands'], it['preedit'],
            meta['norm_code'], meta['is_syllable'], it['ctx'], mem, time.monotonic(),
            meta, learning_on=True,
        )
        if g == 'A':
            feats = f25_list
        else:
            feats = []
            for w, f25 in zip(u_cands, f25_list):
                cf, gf, uf, *_ = split_pf_scores(mem, meta['norm_code'], w, it['ctx'])
                feats.append(_make_feats(f25, (cf, gf, uf), g))
        t1 = time.perf_counter()
        s = _forward_py(feats, models[g])
        t2 = time.perf_counter()
        _ = sorted(range(len(u_cands)), key=lambda i: (-s[i], i))[:8]
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t0) * 1000.0

    # Warmup
    for it in items[:20]:
        for g in ('A', 'B', 'C'):
            _run_once(it, g)

    # Interleaved benchmark (3 repeats)
    rec = {g: {'ext': [], 'mlp': [], 'tot': []} for g in ('A', 'B', 'C')}
    for rep in range(3):
        for it in items:
            order = ('A', 'B', 'C') if rep % 3 == 0 else (('B', 'C', 'A') if rep % 3 == 1 else ('C', 'A', 'B'))
            for g in order:
                e, m, tot = _run_once(it, g)
                rec[g]['ext'].append(e)
                rec[g]['mlp'].append(m)
                rec[g]['tot'].append(tot)

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]

    out = {}
    for g in ('A', 'B', 'C'):
        out[g] = {
            k: {'p50': round(pct(rec[g][k], 50), 4), 'p95': round(pct(rec[g][k], 95), 4)}
            for k in ('ext', 'mlp', 'tot')
        }
    print(json.dumps({'pages': len(items), 'repeats': 3, 'avg_cands': round(statistics.mean(len(it['u_cands']) for it in items), 2), 'latency_ms': out}, ensure_ascii=False))


def cmd_bench_32():
    helper = (
        f"import sys; sys.path.insert(0, r'{ROOT}'); sys.path.insert(0, r'{ROOT / 'tests'}'); "
        f"import exp_pf_split; exp_pf_split._bench_32_worker()"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        cwd=str(ROOT), capture_output=True, text=True, encoding='utf8'
    )
    if res.returncode != 0:
        print('BENCH32 FAILED:', res.stdout, res.stderr)
        raise SystemExit(res.returncode)
    print('BENCH32 OK:', res.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--train-eval', action='store_true')
    ap.add_argument('--bench-32', action='store_true')
    args = ap.parse_args()
    if args.build_cache:
        cmd_build_cache()
    if args.train_eval:
        cmd_train_eval()
    if args.bench_32:
        cmd_bench_32()


if __name__ == '__main__':
    main()
