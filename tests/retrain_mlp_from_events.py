"""Compare empty-memory and chronological 25-dim FP32 training. Never deploy."""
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
OUT_DIR = BENCH_DIR / 'replay_mlp_events' / time.strftime('%Y%m%d_%H%M%S')
REPORT_PATH = OUT_DIR / 'report.json'
LIVE_WEIGHTS = ROOT / 'ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'

ANTI_PREFIXES = ['ant', 'anti', 'antig', 'antigravity']
SHORT_CODES = [
    ('我很', 'an'),
    ('use ', 'an'),
    ('我很', 'ai'),
    ('use ', 'ai'),
    ('in ', 'the'),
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


def _train_fp32(pages, dim=25, hidden=24, epochs=12, lr=0.04, l2=1e-4, seed=42):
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


def _eval(model, pages, is_eng):
    t1 = t3 = t8 = en_n = en_t1 = en_t3 = en_t8 = zh_n = zh_t1 = 0
    for i, (x, tgt) in enumerate(pages):
        sc = _score(model, x)
        order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))
        rk = order.index(tgt) + 1
        t1 += (rk == 1)
        t3 += (rk <= 3)
        t8 += (rk <= 8)
        if is_eng[i]:
            en_n += 1
            en_t1 += (rk == 1)
            en_t3 += (rk <= 3)
            en_t8 += (rk <= 8)
        else:
            zh_n += 1
            zh_t1 += (rk == 1)
    return {
        'n': len(pages), 'top1': t1, 'top3': t3, 'top8': t8,
        'en_n': en_n, 'en_t1': en_t1, 'en_t3': en_t3, 'en_t8': en_t8,
        'zh_n': zh_n, 'zh_t1': zh_t1,
    }


def _page(api, mem, ev, rm, ai):
    code, ctx = ev['code'], ev['ctx']
    words, meta = api.build_raw_union(
        ai, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8)
    tgt = next((i for i, w in enumerate(words) if w.lstrip() == ev['target']), None)
    if tgt is None:
        return None
    _, _, feats = api.extract_shared_features(
        (), words, ai, rm['page'], rm['preedit'], meta['norm_code'],
        meta['is_syllable'], ctx, mem, ev['ts'], meta, learning_on=True)
    return np.asarray(feats, dtype=np.float32), tgt


def _replay(api, mem, events, rime_map, predict):
    # Keep the original commit visible only until the correction arrives.
    rows, history = [], {}
    undone = set()
    for ev in events:
        replaced = ev['replaces']
        if replaced and replaced in history:
            idx, prev = history.pop(replaced)
            mem.unrecord(prev['code'], prev['target'], prev['ctx'], delta=prev['delta'])
            undone.add(idx)
        rm = rime_map[ev['code']]
        ai = predict(ev)
        empty = _page(api, None, ev, rm, ai)
        actual = _page(api, mem, ev, rm, ai)
        if ev['id']:
            history[ev['id']] = (len(rows), ev)
        rows.append((ev, empty, actual))
        # A miss (e.g. a deep pick) still teaches the next page.
        mem.record(ev['code'], ev['target'], ev['ctx'], ev['ts'], delta=ev['delta'])
    return [row for i, row in enumerate(rows) if i not in undone]


def _metrics(model, rows):
    valid = [(ev, page) for ev, _, page in rows if page is not None]
    res = _eval(model, [p for _, p in valid], [e['is_eng'] for e, _ in valid])
    res['recalled'] = len(valid)
    res['n'] = len(rows)
    res['en_n'] = sum(e['is_eng'] for e, _, _ in rows)
    res['zh_n'] = len(rows) - res['en_n']
    return res


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = LIVE_WEIGHTS.read_bytes()
    old_sha = hashlib.sha256(snapshot).hexdigest()[:12].upper()
    old_raw = json.loads(snapshot)
    lora_sha = _sha12(LIVE_LORA)
    old_model = {
        'W1': np.asarray(old_raw['mlp_W1'], dtype=np.float32),
        'b1': np.asarray(old_raw['mlp_b1'], dtype=np.float32),
        'w2': np.asarray(old_raw['mlp_w2'], dtype=np.float32),
    }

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
            events.append({
                'id': r.get('event_id'),
                'replaces': r.get('replaces_event_id') if r.get('is_undo') else None,
                'delta': 2 if r.get('pick_tier') == 'paged' or
                         (not r.get('pick_tier') and r.get('is_paging')) else 1,
                'ts': float(r.get('ts') or 0.0),
                'ctx': r.get('ctx_tail') or '',
                'code': code,
                'target': target,
                'is_eng': target.isascii() and any(c.isalpha() for c in target),
            })
    events.sort(key=lambda e: e['ts'])

    all_codes = ['hai'] + ANTI_PREFIXES + [c for _, c in SHORT_CODES] + [e['code'] for e in events]
    rime_map = _query_rime_batch(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        engine.adapter(LIVE_LORA)
        if not engine.active_lora:
            raise RuntimeError('LoRA inactive')
        print('LoRA active', lora_sha, 'events', len(events), flush=True)
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        mem = rerank.PersonalMemory()
        def predict(ev):
            engine.reset()
            engine.distribution = None
            engine.capture_distribution = True
            engine.predict(ev['ctx'] or '。')
            if engine.distribution is None:
                raise RuntimeError('No prediction distribution')
            return index.spelling(ev['code'], *engine.distribution, 8, mode=2)

        rows = _replay(shadow_eval, mem, events, rime_map, predict)
        split = int(len(rows) * 0.7)
        train, test = rows[:split], rows[split:]
        baseline = _train_fp32([p for _, p, _ in train if p is not None])
        trial = _train_fp32([p for _, _, p in train if p is not None])
        groups = {
            'all': test,
            'personal': [r for r in test if r[2] is not None and r[2][0][r[2][1], 7] > 0],
            'paged': [r for r in test if r[0]['delta'] == 2],
        }
        results = {name: {k: _metrics(m, group) for k, m in
                          [('empty', baseline), ('replay', trial), ('live_reference', old_model)]}
                   for name, group in groups.items()}
        print('Holdout', results['all'], flush=True)
        pages = [p for _, _, p in rows if p is not None]
        final_model = _train_fp32(pages)
        mem_s = mem
        now = events[-1]['ts']
        hai = {'ctx': '', 'code': 'hai', 'target': '氦', 'ts': now}
        hai_check = {}
        for mode, items in [('ai_empty', []), ('ai_ok', predict(hai))]:
            page = _page(shadow_eval, mem, hai, rime_map['hai'], items)
            if page is None:
                hai_check[mode] = None
                continue
            x, tgt = page
            hai_check[mode] = {k: sorted(range(len(x)), key=lambda j: -scores[j]).index(tgt)+1
                               for k, model in [('live', old_model), ('final', final_model)]
                               for scores in [_score(model, x)]}
        print('hai', hai_check, flush=True)
        engine.reset()
        engine.capture_distribution = True
        engine.predict('分配给')
        dist_anti = engine.distribution
        anti_check = {}
        for mode in ('ai_empty', 'ai_ok'):
            ranks = {}
            for code in ANTI_PREFIXES:
                rm = rime_map[code]
                ai_items = index.spelling(code, dist_anti[0], dist_anti[1], 8, mode=2) if (mode == 'ai_ok' and dist_anti) else []
                u_cands, meta = shadow_eval.build_raw_union(
                    ai_items, rm['page'], code, False, '分配给', mem_s, True, rm['preedit'], count=8
                )
                _, _, feats = shadow_eval.extract_shared_features(
                    (), u_cands, ai_items, rm['page'], rm['preedit'], meta['norm_code'],
                    meta['is_syllable'], '分配给', mem_s, now, meta, learning_on=True,
                )
                sc = _score(final_model, feats)
                order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
                pg = [u_cands[k].lstrip() for k in order]
                ranks[code] = {'rank': next((i + 1 for i, w in enumerate(pg) if w.lower() == 'antigravity'), 0), 'top3': pg[:3]}
            anti_check[mode] = ranks
            print(f'ANTI {mode}:', {k: v['rank'] for k, v in ranks.items()}, flush=True)

        short_check = {}
        for ctx, code in SHORT_CODES:
            rm = rime_map[code]
            engine.reset()
            engine.capture_distribution = True
            engine.predict(ctx)
            dist = engine.distribution
            ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
            u_cands, meta = shadow_eval.build_raw_union(
                ai_items, rm['page'], code, False, ctx, mem_s, True, rm['preedit'], count=8
            )
            _, _, feats = shadow_eval.extract_shared_features(
                (), u_cands, ai_items, rm['page'], rm['preedit'], meta['norm_code'],
                meta['is_syllable'], ctx, mem_s, now, meta, learning_on=True,
            )
            sc = _score(final_model, feats)
            order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
            short_check[f'{ctx}|{code}'] = [u_cands[k].lstrip() for k in order[:3]]
            print(f'SHORT {ctx}|{code}:', short_check[f'{ctx}|{code}'], flush=True)
    finally:
        engine.close()

    # Diagnostic before any manual deployment: Antigravity must be in Top-3 on ant..antigravity
    ok_anti = all(
        1 <= anti_check[m][c]['rank'] <= 3
        for m in ('ai_empty', 'ai_ok')
        for c in ANTI_PREFIXES
    )


    # Atomic write preserving exact live schema
    payload = {
        'dim': 25,
        'feature_schema': shadow_eval.FEATURE_SCHEMA,
        'arch': '25->24->1',
        'linear_w': [0.0] * 25,
        'mlp_W1': final_model['W1'].tolist(),
        'mlp_b1': final_model['b1'].tolist(),
        'mlp_w2': final_model['w2'].tolist(),
        'mlp_b2': 0.0,
        'online_pages': len(pages),
        'online_precision': 'fp32',
        'trained_at': int(time.time()),
    }
    candidate = OUT_DIR / 'ranker_weights.json'
    tmp = candidate.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, candidate)
    new_sha = _sha12(candidate)

    rep = {
        'old_sha12': old_sha,
        'new_sha12': new_sha,
        'total_pages': len(pages),
        'lora_sha12': lora_sha,
        'events': len(events), 'net_events': len(rows),
        'train_empty': sum(p is not None for _, p, _ in train),
        'train_replay': sum(p is not None for _, _, p in train),
        'en_pages': sum(e['is_eng'] for e, _, p in rows if p is not None),
        'holdout': results, 'hai': hai_check, 'anti_pass': ok_anti,
        'anti_check': anti_check,
        'short_check': short_check,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'OFFLINE: {old_sha} -> {new_sha} (pages={len(pages)}, en={rep["en_pages"]})', flush=True)
    print(f'REPORT: {REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
