"""Task 2 (Codex 23:33): Chinese over-completion ablation (25d vs 26d_cov vs 26d_extra vs 27d_both).

Uses fixed current live paging rule (+2) so it doesn't mix in Task 1's change.
Reuses one cached Rime+LoRA prediction pass. Never modifies live weights or PIME.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_zh_overcomp_ablation' / time.strftime('%Y%m%d_%H%M%S')
REPORT_PATH = OUT_DIR / 'report.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'

PROBES = [
    ('训练 LoRA 可以', 'zuo', '做', '做什么'),
    ('', 'wenjian', '文件', '文件夹'),
    ('', 'xian', '先', '现在'),
]


def _sha12(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def _query_rime_batch(codes):
    helper = (
        f"import sys, json; sys.path.insert(0, r'{PLUGIN_ROOT}'); "
        f"from input_methods.suixie import rime_engine; "
        f"e = rime_engine.Engine(ephemeral=True); out = {{}}; "
        "codes = json.load(sys.stdin);\n"
        "for c in codes:\n"
        "    e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        "    for ch in c: _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        "    out[c] = {'preedit': pre, 'page': list(pg or [])}\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        input=json.dumps(sorted(set(codes))), capture_output=True, text=True, encoding='utf8', timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _score(model, feats):
    x = np.asarray(feats, dtype=np.float32)
    h = np.tanh(x @ model['W1'] + model['b1'])
    return (h @ model['w2']).tolist()


def _train_fp32(pages, dim, hidden=24, epochs=12, lr=0.04, l2=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((dim, hidden)) * math.sqrt(1.0 / dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal(hidden) * math.sqrt(1.0 / hidden)).astype(np.float32)
    for _ in range(epochs):
        for idx in rng.permutation(len(pages)):
            x, tgt = pages[int(idx)]
            h = np.tanh(x @ W1 + b1)
            logits = h @ w2
            logits = logits - logits.max()
            p = np.exp(logits)
            p /= p.sum()
            p[tgt] -= np.float32(1.0)
            g_w2 = h.T @ p + np.float32(l2) * w2
            dh = np.outer(p, w2) * (np.float32(1.0) - h * h)
            g_b1 = dh.sum(axis=0)
            g_W1 = x.T @ dh + np.float32(l2) * W1
            w2 -= np.float32(lr) * g_w2
            b1 -= np.float32(lr) * g_b1
            W1 -= np.float32(lr) * g_W1
    return {'W1': W1, 'b1': b1, 'w2': w2}


def _bench_32bit_score(model, dim, sample_feats):
    helper = (
        "import json, math, sys, time\n"
        "d = json.load(sys.stdin)\n"
        "W1, b1, w2, X = d['W1'], d['b1'], d['w2'], d['X']\n"
        "h_dim = len(b1)\n"
        "times = []\n"
        "for _ in range(50):\n"
        "    for feats in X:\n"
        "        t0 = time.perf_counter()\n"
        "        for row in feats:\n"
        "            s = 0.0\n"
        "            for j in range(h_dim):\n"
        "                acc = b1[j]\n"
        "                for i, v in enumerate(row):\n"
        "                    acc += v * W1[i][j]\n"
        "                s += math.tanh(acc) * w2[j]\n"
        "        times.append((time.perf_counter() - t0) * 1000.0)\n"
        "times.sort()\n"
        "print(json.dumps({'p50': round(times[len(times)//2], 4), 'p95': round(times[int(len(times)*0.95)], 4)}))\n"
    )
    payload = {
        'W1': model['W1'].tolist(),
        'b1': model['b1'].tolist(),
        'w2': model['w2'].tolist(),
        'X': [f.tolist() for f in sample_feats[:20]],
    }
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        input=json.dumps(payload), capture_output=True, text=True, encoding='utf8', timeout=60,
    )
    if res.returncode != 0:
        return {'p50': -1, 'p95': -1}
    return json.loads(res.stdout.strip().splitlines()[-1])


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lora_sha = _sha12(LIVE_LORA)
    char_py = rerank._char_pinyins()

    def extra_match_cols(words, raw_code, norm_code):
        cols = []
        for w in words:
            ws = w.lstrip()
            # Keep English proper-noun path untouched
            if ws.isascii() and any(ch.isalpha() for ch in ws):
                cols.append((0.0, 0.0))
                continue
            _, comp, extra = shadow_eval.candidate_match_features(ws, raw_code, norm_code, char_pinyins=char_py)
            cov = 0.0 if comp < 0.0 else (1.0 - max(0.0, min(1.0, comp)))
            ext = 0.0 if extra < 0.0 else min(1.0, float(extra) / 4.0)
            cols.append((cov, ext))
        return np.asarray(cols, dtype=np.float32)

    events = []
    with EVENTS_PATH.open(encoding='utf8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            code = (r.get('norm_code') or r.get('code') or '').strip().lower()
            target = (r.get('target') or '').strip()
            if not code or not target or not re.fullmatch(r'[a-z]+', code):
                continue
            is_paged = bool(
                r.get('pick_tier') == 'paged'
                or (not r.get('pick_tier') and r.get('is_paging'))
            )
            events.append({
                'id': r.get('event_id'),
                'replaces': r.get('replaces_event_id') if r.get('is_undo') else None,
                'delta': 2 if is_paged else 1,
                'ts': float(r.get('ts') or 0.0),
                'ctx': r.get('ctx_tail') or '',
                'code': code,
                'target': target,
                'is_eng': target.isascii() and any(c.isalpha() for c in target),
            })
    events.sort(key=lambda e: e['ts'])

    all_codes = [c for _, c, _, _ in PROBES] + [e['code'] for e in events]
    rime_map = _query_rime_batch(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        engine.adapter(LIVE_LORA)
        if not engine.active_lora:
            raise RuntimeError('LoRA inactive')
        print(f'LoRA={lora_sha} events={len(events)}', flush=True)
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        ai_cache = {}
        def get_ai(ctx, code):
            k = (ctx, code)
            if k not in ai_cache:
                engine.reset()
                engine.distribution = None
                engine.capture_distribution = True
                engine.predict(ctx or '。')
                ai_cache[k] = index.spelling(code, *engine.distribution, 8, mode=2)
            return ai_cache[k]

        probe_ai = {(ctx, code): get_ai(ctx, code) for ctx, code, _, _ in PROBES}
        ev_ai = [get_ai(ev['ctx'], ev['code']) for ev in events]
    finally:
        engine.close()

    def build_page(mem, ev, rm, ai):
        code, ctx = ev['code'], ev['ctx']
        words, meta = shadow_eval.build_raw_union(
            ai, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8)
        tgt = next((i for i, w in enumerate(words) if w.lstrip() == ev['target']), None)
        if tgt is None:
            return None
        _, _, feats25 = shadow_eval.extract_shared_features(
            (), words, ai, rm['page'], rm['preedit'], meta['norm_code'],
            meta['is_syllable'], ctx, mem, ev['ts'], meta, learning_on=True)
        x25 = np.asarray(feats25, dtype=np.float32)
        ex2 = extra_match_cols(words, rm['preedit'], meta['norm_code'])
        return {
            'x25': x25, 'ex2': ex2, 'tgt': tgt,
            'is_exact': bool(x25[tgt, 24] > 0.5) if x25.shape[1] >= 25 else False,
            'tgt_comp': bool((not ev['is_eng']) and ex2[tgt, 0] < 0.999 and ex2[tgt, 0] > 0.0),
        }

    # Replay once with fixed current live paging rule (+2)
    mem = rerank.PersonalMemory()
    rows, hist, undone = [], {}, set()
    for ev, ai in zip(events, ev_ai):
        rep = ev['replaces']
        if rep and rep in hist:
            idx, prev = hist.pop(rep)
            mem.unrecord(prev['code'], prev['target'], prev['ctx'], delta=prev['delta'])
            undone.add(idx)
        rm = rime_map[ev['code']]
        pg_ai = build_page(mem, ev, rm, ai)
        pg_noai = build_page(mem, ev, rm, [])
        if ev['id']:
            hist[ev['id']] = (len(rows), ev)
        rows.append({'ev': ev, 'pg_ai': pg_ai, 'pg_noai': pg_noai})
        mem.record(ev['code'], ev['target'], ev['ctx'], ev['ts'], delta=ev['delta'])
    net = [r for i, r in enumerate(rows) if i not in undone]
    split = int(len(net) * 0.7)
    train_rows, test_rows = net[:split], net[split:]

    def slice_feats(pg, variant):
        if variant == '25d':
            return pg['x25']
        if variant == '26d_cov':
            return np.concatenate([pg['x25'], pg['ex2'][:, :1]], axis=1)
        if variant == '26d_extra':
            return np.concatenate([pg['x25'], pg['ex2'][:, 1:2]], axis=1)
        return np.concatenate([pg['x25'], pg['ex2']], axis=1)

    variants = [('25d', 25), ('26d_cov', 26), ('26d_extra', 26), ('27d_both', 27)]
    trained = {}
    for vname, dim in variants:
        tr_pages = [(slice_feats(r['pg_ai'], vname), r['pg_ai']['tgt']) for r in train_rows if r['pg_ai'] is not None]
        trained[vname] = (_train_fp32(tr_pages, dim=dim), dim)

    # Evaluate on test holdout (ai_ok & ai_empty)
    results = {}
    for ai_mode in ('ai_ok', 'ai_empty'):
        pkey = 'pg_ai' if ai_mode == 'ai_ok' else 'pg_noai'
        base_ranks = []
        results[ai_mode] = {}
        for vname, dim in variants:
            mdl, _ = trained[vname]
            t1 = t3 = t8 = recalled = 0
            ranks = []
            exact_n = exact_t1 = comp_n = comp_t1 = 0
            for r in test_rows:
                pg = r[pkey]
                if pg is None:
                    ranks.append(0)
                    continue
                recalled += 1
                sc = _score(mdl, slice_feats(pg, vname))
                order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))
                rk = order.index(pg['tgt']) + 1
                ranks.append(rk)
                t1 += (rk == 1)
                t3 += (rk <= 3)
                t8 += (rk <= 8)
                if not r['ev']['is_eng']:
                    if pg['is_exact']:
                        exact_n += 1
                        exact_t1 += (rk == 1)
                    elif pg['tgt_comp']:
                        comp_n += 1
                        comp_t1 += (rk == 1)
            if vname == '25d':
                base_ranks = ranks
            exact_gain = sum(1 for i, r in enumerate(test_rows) if r[pkey] is not None and not r['ev']['is_eng'] and r[pkey]['is_exact'] and base_ranks[i] != 1 and ranks[i] == 1)
            exact_loss = sum(1 for i, r in enumerate(test_rows) if r[pkey] is not None and not r['ev']['is_eng'] and r[pkey]['is_exact'] and base_ranks[i] == 1 and ranks[i] != 1)
            comp_gain = sum(1 for i, r in enumerate(test_rows) if r[pkey] is not None and not r['ev']['is_eng'] and r[pkey]['tgt_comp'] and base_ranks[i] != 1 and ranks[i] == 1)
            comp_loss = sum(1 for i, r in enumerate(test_rows) if r[pkey] is not None and not r['ev']['is_eng'] and r[pkey]['tgt_comp'] and base_ranks[i] == 1 and ranks[i] != 1)
            results[ai_mode][vname] = {
                'n': len(test_rows), 'recalled': recalled,
                'top1': t1, 'top3': t3, 'top8': t8,
                'exact_n': exact_n, 'exact_t1': exact_t1, 'exact_gain': exact_gain, 'exact_loss': exact_loss,
                'comp_n': comp_n, 'comp_t1': comp_t1, 'comp_gain': comp_gain, 'comp_loss': comp_loss,
            }

    # Probes: 训练 LoRA 可以 + zuo / wenjian / xian
    now = events[-1]['ts']
    probe_out = {}
    for ctx, code, short_w, comp_w in PROBES:
        rm = rime_map[code]
        probe_out[f'{ctx}|{code}'] = {}
        for ai_mode in ('ai_ok', 'ai_empty'):
            ai_items = probe_ai[(ctx, code)] if ai_mode == 'ai_ok' else []
            u_cands, meta = shadow_eval.build_raw_union(
                ai_items, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8
            )
            _, _, feats25 = shadow_eval.extract_shared_features(
                (), u_cands, ai_items, rm['page'], rm['preedit'], meta['norm_code'],
                meta['is_syllable'], ctx, mem, now, meta, learning_on=True,
            )
            x25 = np.asarray(feats25, dtype=np.float32)
            ex2 = extra_match_cols(u_cands, rm['preedit'], meta['norm_code'])
            pg_d = {'x25': x25, 'ex2': ex2}
            probe_out[f'{ctx}|{code}'][ai_mode] = {}
            for vname, _ in variants:
                mdl, _ = trained[vname]
                sc = _score(mdl, slice_feats(pg_d, vname))
                order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
                top4 = [u_cands[k].lstrip() for k in order[:4]]
                probe_out[f'{ctx}|{code}'][ai_mode][vname] = top4

    # 32-bit rerank latency p50 / p95
    sample_base = [r['pg_ai'] for r in test_rows if r['pg_ai'] is not None][:20]
    lat_32 = {}
    for vname, dim in variants:
        mdl, _ = trained[vname]
        lat_32[vname] = _bench_32bit_score(mdl, dim, [slice_feats(p, vname) for p in sample_base])

    rep = {
        'lora_sha12': lora_sha,
        'events_net': len(net),
        'train_n': len(train_rows),
        'test_n': len(test_rows),
        'holdout': results,
        'probes': probe_out,
        'latency_32bit_ms': lat_32,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'DONE. REPORT={REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
