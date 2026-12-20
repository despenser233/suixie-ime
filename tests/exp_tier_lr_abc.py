"""Isolated verification for 19:57 fixes + 20:08 3-tier selection LR (A/B/C) experiment.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_tier_lr_abc.py
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_tier_lr_abc.py --from-cache
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
PLUGIN_DIR = PLUGIN_ROOT / 'input_methods' / 'suixie'
INSTALL = Path(r'C:\Program Files (x86)\PIME\python')
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
CACHE_PATH = BENCH_DIR / 'tier_lr_abc_cache.pkl'
RESULT_PATH = BENCH_DIR / 'tier_lr_abc_result.json'

RATES_B = {'top1': 0.00005, 'home_other': 0.001, 'paged': 0.001}
RATES_C = {'top1': 0.001, 'home_other': 0.005, 'paged': 0.010}


def _verify_fixes_and_routing():
    """Verify 19:57 migration + undo and 20:08 tier routing strictly in temp dir."""
    sys.path.insert(0, str(PLUGIN_ROOT))
    sys.path.insert(0, str(ROOT))
    from input_methods.suixie import personal_vocab as pv, shadow_eval, idle_ranker, rerank

    results = {}

    # 1. Explicit code prefs migration check on copy of pre_refactor3 snapshot
    snap = Path(r'C:\Users\83889\AppData\Local\SuixieIME\snapshots\pre_refactor3_20261220_183307\personal_vocab.json')
    raw = json.loads(snap.read_text('utf8'))
    old_exp = raw.get('explicit_code_prefs', {})
    old_cp = raw.get('code_prefs', {})
    old_hits = {k: old_cp.get(k) for k in old_exp}
    n1 = pv._normalize(raw)
    n2 = pv._normalize(n1)
    new_hits_1 = {k: n1['code_prefs'].get(k) for k in old_exp}
    new_hits_2 = {k: n2['code_prefs'].get(k) for k in old_exp}
    assert 'explicit_code_prefs' not in n1
    assert all(v >= 2 for v in new_hits_1.values() if v is not None)
    assert new_hits_1 == new_hits_2
    results['migration'] = {
        'old_explicit_count': len(old_exp),
        'old_hits_values': sorted(old_hits.values()),
        'after_migrate_hits_values': sorted(new_hits_1.values()),
        'idempotent': new_hits_1 == new_hits_2,
        'dropped_legacy_key': 'explicit_code_prefs' not in n1,
    }

    # 2. IdleTrainer tier routing unit checks (all 6 synthetic cases + missing target)
    class _StubTrainer:
        def __init__(self):
            self.calls = []
        def enqueue(self, event, replaces, rows, target, default, pick_tier=None):
            tier = pick_tier if pick_tier in idle_ranker.TIER_RATES else ('top1' if default else 'home_other')
            rate = idle_ranker.TIER_RATES[tier]
            self.calls.append((target, default, tier, rate))

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        ev = shadow_eval.ShadowEvaluator(
            stats_path=t / 's.json', events_path=t / 'e.jsonl',
            weights_path=t / 'w.json', eval_benchmarks=False,
        )
        ev.enabled = True
        stub = _StubTrainer()
        ev.online = stub

        cases = [
            ('home_pos0_space', 'top1', True, ['甲', '乙'], 0, '甲', 0.00005),
            ('home_pos0_digit1', 'top1', False, ['甲', '乙'], 0, '甲', 0.00005),
            ('home_pos2_digit3', 'home_other', False, ['甲', '乙', '丙'], 2, '丙', 0.001),
            ('paged_pos0_space', 'paged', True, ['丁', '戊'], 0, '丁', 0.001),
            ('paged_pos0_digit1', 'paged', False, ['丁', '戊'], 0, '丁', 0.001),
            ('paged_back_home_pos0', 'top1', True, ['甲', '乙'], 0, '甲', 0.00005),
        ]
        routing_out = []
        for name, tier, legacy_def, words, vis_idx, target, exp_rate in cases:
            ev._comp_pages = [{
                'code': 'ab', 'raw_code': 'ab', 'parts': ['ab'],
                'scenario': 'full_zh', 'ctx_tail': '', '_words': list(words),
                'is_paging': tier == 'paged', 'bench_active': False,
                'offline_active': True, 'u_cands': list(words),
                'lin_top5': [], 'mlp_top5': list(words),
                'online_rows': [[0.0] * 25 for _ in words],
            }]
            ev.record_commit(target, vis_idx, 'ab', legacy_def, is_undo=False, pick_tier=tier)
            got_idx, got_def, got_tier, got_rate = stub.calls[-1]
            assert got_idx == vis_idx and got_tier == tier and got_rate == exp_rate and got_def == legacy_def, (
                name, stub.calls[-1], (vis_idx, legacy_def, tier, exp_rate)
            )
            routing_out.append({'case': name, 'tier': got_tier, 'legacy_default': got_def, 'rate': got_rate, 'ok': True})

        # Missing target in non-home page -> target=None, IdleTrainer must skip pending append
        real_trainer = idle_ranker.IdleTrainer(t / 'w.json', 'raw25_v6_exact_match')
        ev.online = real_trainer
        ev._comp_pages = [{
            'code': 'ab', 'raw_code': 'ab', 'parts': ['ab'],
            'scenario': 'full_zh', 'ctx_tail': '', '_words': ['甲', '乙'],
            'is_paging': True, 'bench_active': False,
            'offline_active': True, 'u_cands': ['甲', '乙'],
            'lin_top5': [], 'mlp_top5': ['甲', '乙'],
            'online_rows': [[0.0] * 25, [0.0] * 25],
        }]
        # Note: target '氦' is NOT in words or u_cands -> recorded as unknown, not enqueued
        ev.record_commit('氦', 0, 'ab', True, is_undo=False, pick_tier='paged')
        assert len(real_trainer.pending) == 0
        routing_out.append({'case': 'paged_missing_target_skipped', 'pending_len': len(real_trainer.pending), 'ok': True})
        results['routing'] = routing_out

    # 3. Verify delta=2 record & unrecord exact symmetry
    mem = rerank.PersonalMemory()
    mem.record('hai', '氦', '', 10.0, delta=2)
    assert mem.entries[('hai', '氦')][0] == 2
    mem.unrecord('hai', '氦', '', delta=2)
    assert ('hai', '氦') not in mem.entries
    mem.record('hai', '氦', '', 10.0, delta=1)
    mem.record('hai', '氦', '', 11.0, delta=2)
    assert mem.entries[('hai', '氦')][0] == 3
    mem.unrecord('hai', '氦', '', delta=2)
    assert mem.entries[('hai', '氦')][0] == 1
    results['delta_undo_ok'] = True

    return results


def _child_main():
    t = Path(os.environ['SUIXIE_ROOT'])
    sys.path[:0] = [str(PLUGIN_ROOT), str(ROOT)]
    os.chdir(t)
    from input_methods.suixie import personal_vocab as pv, shadow_eval, rerank, habits, user_words, rime_engine
    assert pv.FILE.parent == t
    memory = rerank.PersonalMemory()
    memory.restore_code_counts(habits.code_counts())
    memory.restore_counts(habits.ranked()[:memory.max_entries])
    user_words.UserWordStore().sync_to_memory(memory)
    engine = rime_engine.Engine(ephemeral=True)

    def query(code):
        engine.step('clear', 2, 8, False)
        pre = ''
        page = []
        for c in code:
            _, pre, page = engine.step(ord(c), 2, 8, False)
        return pre, page

    for line in sys.stdin:
        ctx, code, ai = json.loads(line)
        pre, rime_page = query(code)
        u_cands, meta = shadow_eval.build_raw_union(ai, rime_page, code, False, ctx, memory, True, pre, count=8)
        if not u_cands:
            print('null', flush=True)
            continue
        _, _, u_feats = shadow_eval.extract_shared_features(
            (), u_cands, ai, rime_page, pre, meta['norm_code'],
            meta['is_syllable'], ctx, memory, time.monotonic(), meta, learning_on=True,
        )
        print(json.dumps({'u_cands': u_cands, 'u_feats': u_feats}, ensure_ascii=False), flush=True)
    engine.close()


def _build_cache():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    cache_src = Path(os.environ['LOCALAPPDATA']) / 'SuixieIME' / 'cache'
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    t = Path(tmp.name)
    (t / 'ime_worker.py').touch()
    for name in ('ranker_weights.json', 'personal_vocab.json', 'settings.json'):
        shutil.copyfile(ROOT / name, t / name)
    shutil.copytree(cache_src, t / 'cache')
    os.environ.update(
        SUIXIE_ROOT=str(t),
        SUIXIE_RIME_USER_DIR=str(t / 'rime'),
        SUIXIE_CACHE_DIR=str(t / 'cache'),
        LOCALAPPDATA=str(t),
        TEMP=str(t),
        TMP=str(t),
    )
    sys.path[:0] = [str(PLUGIN_ROOT), str(ROOT)]
    os.chdir(t)

    import native_predict as npred
    import ime_worker
    from initial_index import InitialIndex

    def sig(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()[:12]

    opts = json.loads((t / 'settings.json').read_text('utf8'))
    events = [json.loads(l) for l in (ROOT / 'shadow_events.jsonl').read_text('utf8').splitlines() if l]
    replaced = {x['replaces_event_id'] for x in events if x.get('replaces_event_id')}
    zh_events = []
    for x in events:
        if x.get('event_id') in replaced:
            continue
        code = (x.get('norm_code') or '').lower()
        target = (x.get('target') or '').strip()
        if not code or not code.isascii() or not code.isalpha() or not target:
            continue
        if not any('\u4e00' <= c <= '\u9fff' for c in target):
            continue
        zh_events.append(x)

    proc = subprocess.Popen(
        [str(INSTALL / 'python3' / 'python.exe'), '-B', '-X', 'utf8', str(Path(__file__).resolve()), 'child'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8',
    )
    assert opts['model'] == 2 and opts['lora'] == 1
    pred = npred.Predictor(2)
    idx = InitialIndex(pred)
    opening = ime_worker.opening_distribution(pred, opts)
    assert pred.active_lora and Path(pred.adapter_key[0]).resolve() == (ROOT / 'personal-2b.gguf').resolve()
    lora_sha = sig(ROOT / 'personal-2b.gguf')
    print(f'LoRA verified: {pred.model_path.name} {lora_sha}, zh_events={len(zh_events)}', flush=True)

    rows = []
    t0 = time.perf_counter()
    for i, x in enumerate(zh_events):
        ctx = x.get('ctx_tail') or ''
        code = x['norm_code'].lower()
        if ctx:
            pred.capture_distribution = True
            pred.predict(ctx)
            dist = pred.distribution
        else:
            dist = opening
        ai = list(idx.spelling(code, *dist, 8, 2))
        proc.stdin.write(json.dumps([ctx, code, ai], ensure_ascii=False) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError('Rime child exited')
        res = json.loads(line)
        if not res:
            continue
        is_paging = bool(x.get('is_paging'))
        chosen_idx = int(x.get('chosen_idx', 0))
        if is_paging:
            tier = 'paged'
        elif chosen_idx == 0:
            tier = 'top1'
        else:
            tier = 'home_other'
        rows.append({
            'event_id': x['event_id'],
            'ts': x.get('ts', 0),
            'code': code,
            'target': x['target'].strip(),
            'chosen_idx': chosen_idx,
            'is_paging': is_paging,
            'is_undo': bool(x.get('is_undo')),
            'pick_tier': tier,
            'u_cands': res['u_cands'],
            'u_feats': res['u_feats'],
        })
        if (i + 1) % 200 == 0 or (i + 1) == len(zh_events):
            print(f'  cached {i + 1}/{len(zh_events)} ({time.perf_counter() - t0:.1f}s)', flush=True)
    proc.stdin.close()
    proc.wait()

    payload = {
        'lora_sha12': lora_sha,
        'model_name': pred.model_path.name,
        'n_events_raw': len(events),
        'n_zh_events': len(zh_events),
        'rows': rows,
    }
    with CACHE_PATH.open('wb') as f:
        pickle.dump(payload, f)
    print(f'Saved cache: {CACHE_PATH} ({len(rows)} rows)', flush=True)
    return payload


def _fit_init_model(fit_rows, seed=4):
    import numpy as np
    dim, hidden = 25, 24
    samples = [(r['u_feats'], r['u_cands'].index(r['target'])) for r in fit_rows if r['target'] in r['u_cands']]
    N = len(samples)
    max_L = max(len(x) for x, _ in samples)
    X = np.zeros((N, max_L, dim), dtype=np.float32)
    m = np.zeros((N, max_L), dtype=np.bool_)
    t = np.zeros(N, dtype=np.int32)
    for i, (rows, ti) in enumerate(samples):
        L = len(rows)
        X[i, :L, :] = rows
        m[i, :L] = True
        t[i] = ti
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((dim, hidden)) * 0.15).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np.zeros(hidden, dtype=np.float32)
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mw2 = np.zeros_like(w2); vw2 = np.zeros_like(w2)
    step = 0
    for ep in range(35):
        perm = rng.permutation(N)
        for s in range(0, N, 32):
            idx = perm[s:s + 32]
            Xb, mb, tb = X[idx], m[idx], t[idx]
            B = len(idx)
            h = np.tanh(Xb @ W1 + b1)
            lg = np.where(mb, h @ w2, -1e9)
            lg -= lg.max(axis=1, keepdims=True)
            ex = np.where(mb, np.exp(lg), 0.0)
            p = ex / ex.sum(axis=1, keepdims=True)
            p[np.arange(B), tb] -= 1.0
            gw2 = np.einsum('bl,blh->h', p, h) / B + 2e-3 * w2
            gz = (p[:, :, None] * w2[None, None, :]) * (1.0 - h * h)
            gW1 = np.einsum('blh,bld->dh', gz, Xb) / B + 2e-3 * W1
            gb1 = gz.sum(axis=(0, 1)) / B
            step += 1
            for par, g, ma, va in ((W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1), (w2, gw2, mw2, vw2)):
                ma *= 0.9; ma += 0.1 * g
                va *= 0.999; va += 0.001 * (g * g)
                par -= 0.06 * (ma / (1 - 0.9 ** step)) / (np.sqrt(va / (1 - 0.999 ** step)) + 1e-8)
    return {'mlp_W1': W1.tolist(), 'mlp_b1': b1.tolist(), 'mlp_w2': w2.tolist(), 'mlp_b2': 0.0}


def _eval_stream(init_model, eval_rows, rates):
    import numpy as np
    sys.path.insert(0, str(PLUGIN_ROOT))
    from input_methods.suixie import idle_ranker

    model = json.loads(json.dumps(init_model))
    per_tier = {k: {'n': 0, 'updates': 0, 'skipped': 0, 't1': 0, 't8': 0, 'ce_sum': 0.0, 'ce_n': 0}
                for k in ('all', 'top1', 'home_other', 'paged')}
    preds = []
    corrected_codes = {}  # code -> target word after active correction
    repeat_n = 0
    repeat_hit = 0
    prev_home_top1_ok = 0
    prev_home_top1_now_wrong = 0

    for r in eval_rows:
        tier = r['pick_tier']
        u_cands = r['u_cands']
        target = r['target']
        code = r['code']
        rows = r['u_feats']
        W1 = np.asarray(model['mlp_W1'], dtype=np.float32)
        b1 = np.asarray(model['mlp_b1'], dtype=np.float32)
        w2 = np.asarray(model['mlp_w2'], dtype=np.float32)
        X = np.asarray(rows, dtype=np.float32)
        logits = np.tanh(X @ W1 + b1) @ w2
        order = sorted(range(len(u_cands)), key=lambda i: (-round(float(logits[i]), 9), u_cands[i]))
        top8 = [u_cands[i] for i in order[:8]]
        top1_ok = bool(top8 and top8[0] == target)
        top8_ok = target in top8

        # Cross-entropy if target in u_cands
        t_idx = u_cands.index(target) if target in u_cands else None
        ce = None
        if t_idx is not None:
            ex = np.exp(logits - logits.max())
            prob = float(ex[t_idx] / ex.sum())
            ce = -math.log(max(prob, 1e-12))

        for bucket in ('all', tier):
            b = per_tier[bucket]
            b['n'] += 1
            b['t1'] += int(top1_ok)
            b['t8'] += int(top8_ok)
            if ce is not None:
                b['ce_sum'] += ce
                b['ce_n'] += 1
            if t_idx is not None and len(rows) >= 2:
                b['updates'] += 1
            else:
                b['skipped'] += 1

        if code in corrected_codes and corrected_codes[code] == target:
            repeat_n += 1
            repeat_hit += int(top1_ok)

        preds.append((top1_ok, top8_ok, tier))

        # Online update AFTER scoring
        if t_idx is not None and len(rows) >= 2:
            idle_ranker.step(model, rows, t_idx, rates[tier])
            if tier in ('home_other', 'paged'):
                corrected_codes[code] = target

    for b in per_tier.values():
        b['t1_rate'] = round(b['t1'] / b['n'], 4) if b['n'] else 0.0
        b['t8_rate'] = round(b['t8'] / b['n'], 4) if b['n'] else 0.0
        b['avg_ce'] = round(b['ce_sum'] / b['ce_n'], 4) if b['ce_n'] else 0.0
    return per_tier, preds, {'repeat_n': repeat_n, 'repeat_hit': repeat_hit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='run')
    ap.add_argument('--from-cache', action='store_true')
    args = ap.parse_args()
    if args.mode == 'child':
        _child_main()
        return

    verify = _verify_fixes_and_routing()
    print('=== VERIFY 19:57 & 20:08 FIXES ===')
    print(json.dumps(verify, ensure_ascii=False, indent=2))

    if args.from_cache and CACHE_PATH.exists():
        with CACHE_PATH.open('rb') as f:
            payload = pickle.load(f)
    else:
        payload = _build_cache()

    rows = payload['rows']
    cut = int(len(rows) * 0.40)
    fit_rows = rows[:cut]
    eval_rows = rows[cut:]
    print(f'\n=== ONLINE MLP 3-TIER LR STREAM (init fitted on first {cut}, evaluated chronologically on last {len(eval_rows)}) ===')
    print('Tier counts in eval:', Counter(r['pick_tier'] for r in eval_rows))
    print('Note: Group A (legacy VK_SPACE vs digit 1) is UNMEASURABLE on legacy shadow_events.jsonl because chosen_idx omits raw key.')

    init_model = _fit_init_model(fit_rows, seed=4)
    res_B, pred_B, rep_B = _eval_stream(init_model, eval_rows, RATES_B)
    res_C, pred_C, rep_C = _eval_stream(init_model, eval_rows, RATES_C)

    win = sum((not b[0]) and c[0] for b, c in zip(pred_B, pred_C))
    loss = sum(b[0] and (not c[0]) for b, c in zip(pred_B, pred_C))
    home_top1_hurt = sum(b[0] and (not c[0]) and b[2] == 'top1' for b, c in zip(pred_B, pred_C))
    home_top1_gain = sum((not b[0]) and c[0] and b[2] == 'top1' for b, c in zip(pred_B, pred_C))

    out = {
        'verify': verify,
        'model_name': payload['model_name'],
        'lora_sha12': payload['lora_sha12'],
        'fit_n': len(fit_rows),
        'eval_n': len(eval_rows),
        'B': res_B,
        'C': res_C,
        'C_vs_B': {
            'win': win, 'loss': loss,
            'home_top1_gain': home_top1_gain,
            'home_top1_hurt': home_top1_hurt,
            'repeat_B': rep_B, 'repeat_C': rep_C,
        },
        'A_status': 'unmeasurable_on_legacy_logs_missing_raw_key',
    }
    print('\n=== B (0.00005 / 0.001 / 0.001) ===')
    print(json.dumps(res_B, ensure_ascii=False, indent=2))
    print('\n=== C (0.001 / 0.005 / 0.010) ===')
    print(json.dumps(res_C, ensure_ascii=False, indent=2))
    print('\n=== C vs B ===')
    print(json.dumps(out['C_vs_B'], ensure_ascii=False, indent=2))
    RESULT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Saved: {RESULT_PATH}')


if __name__ == '__main__':
    main()
