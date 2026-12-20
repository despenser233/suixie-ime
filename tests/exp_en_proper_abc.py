"""Isolated English proper-noun ranking reproduction & A/B/C experiment (Codex 22:47 / 22:53 P0).

Compares:
  - A: Frozen live 25-dim MLP (723205866BAA)
  - B: Retrained 25-dim MLP on time-split real events (including real English positives + Chinese competitors)
  - C: Same data/split/seed as B, 27-dim MLP adding:
       [25] en_prefix_cov  : case-insensitive ASCII prefix coverage len(code)/len(cand) (1.0 on full match, 0.0 if mismatch/non-ASCII)
       [26] personal_en_hit: 1.0 if learning_on and cand in confirmed personal_vocab v2 english_terms (in-memory set, no pending)

Strict isolation:
  - Read-only on E:\\AI\\local\\shadow_events.jsonl, personal_vocab v2, personal-2b.gguf, and frozen MLP.
  - Never modifies any live file or user data. Never hardcodes any specific word.
  - Saves anonymized aggregate metrics + synthetic case ranks to %LOCALAPPDATA%\\SuixieIME\\bench\\exp_en_proper_abc\\result.json.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_en_proper_abc.py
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

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_en_proper_abc'
RESULT_PATH = OUT_DIR / 'result.json'
FROZEN_MLP = BENCH_DIR / 'exp_lora_lr' / 'frozen_ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'

ANTI_PREFIXES = ['a', 'an', 'ant', 'anti', 'antig', 'antigr', 'antigra', 'antigrav', 'antigravi', 'antigravit', 'antigravity']
SHORT_CODES = [
    {'id': 'sc_an_zh', 'ctx': '我很', 'code': 'an'},
    {'id': 'sc_an_en', 'ctx': 'use ', 'code': 'an'},
    {'id': 'sc_ai_zh', 'ctx': '我很', 'code': 'ai'},
    {'id': 'sc_ai_en', 'ctx': 'use ', 'code': 'ai'},
    {'id': 'sc_the_en', 'ctx': 'in ', 'code': 'the'},
]
EXTRA_PROPER = [
    {'id': 'p_anti', 'ctx': '分配给', 'code': 'antigravity', 'target': 'Antigravity'},
    {'id': 'p_py_short', 'ctx': '用', 'code': 'pyt', 'target': 'Python'},
    {'id': 'p_codex', 'ctx': '问', 'code': 'cod', 'target': 'Codex'},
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
        f"codes = {json.dumps(sorted(set(codes)))};\n"
        "for c in codes:\n"
        "    e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        "    for ch in c: _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        "    out[c] = {'preedit': pre, 'page': list(pg or [])}\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        capture_output=True, text=True, encoding='utf8', timeout=30,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _en_extra_feats(cand, code, personal_en_set, learning_on=True):
    """Return [en_prefix_cov, personal_en_hit]."""
    w = (cand or '').lstrip()
    c = (code or '').strip().lower()
    if c and c.isascii() and c.isalpha() and w and w.isascii():
        wl = w.lower()
        cov = (len(c) / float(len(wl))) if wl.startswith(c) else 0.0
        if cov > 1.0:
            cov = 1.0
        p_hit = 1.0 if (learning_on and wl in personal_en_set) else 0.0
        return [cov, p_hit]
    return [0.0, 0.0]


def _score_mlp(model, feats):
    x = np.asarray(feats, dtype=np.float32)
    W1 = model['W1']
    b1 = model['b1']
    w2 = model['w2']
    h = np.tanh(x @ W1 + b1)
    return (h @ w2).tolist()


def _train_mlp_fp32(pages, dim, hidden=24, epochs=12, lr=0.04, l2=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((dim, hidden)) * math.sqrt(1.0 / dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal(hidden) * math.sqrt(1.0 / hidden)).astype(np.float32)
    for _ep in range(epochs):
        order = rng.permutation(len(pages))
        for idx in order:
            x, tgt = pages[int(idx)]
            h = np.tanh(x @ W1 + b1)
            logits = h @ w2
            logits = logits - logits.max()
            p = np.exp(logits)
            p /= p.sum()
            p[tgt] -= np.float32(1.0)
            # Softmax CE + mild L2
            g_w2 = h.T @ p + np.float32(l2) * w2
            dh = np.outer(p, w2) * (np.float32(1.0) - h * h)
            g_b1 = dh.sum(axis=0)
            g_W1 = x.T @ dh + np.float32(l2) * W1
            w2 -= np.float32(lr) * g_w2
            b1 -= np.float32(lr) * g_b1
            W1 -= np.float32(lr) * g_W1
    return {'W1': W1, 'b1': b1, 'w2': w2}


def _rank_with_model(model, feats, cands):
    if not cands:
        return []
    t0 = time.perf_counter()
    scores = _score_mlp(model, feats)
    ms = (time.perf_counter() - t0) * 1000.0
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
    return [cands[i].lstrip() for i in order], ms


def _build_union_and_feats(shadow_eval, en_dict, personal_en_set, ai_items, rime_page, code, ctx, mem, pre, ts, learning_on=True):
    u_cands, meta = shadow_eval.build_raw_union(
        ai_items, rime_page, code, False, ctx, mem, learning_on, pre, count=8
    )
    if not u_cands:
        return [], [], meta
    _, _, feats25 = shadow_eval.extract_shared_features(
        (), u_cands, ai_items, rime_page, pre, meta['norm_code'],
        meta['is_syllable'], ctx, mem, ts, meta, learning_on=learning_on,
    )
    feats27 = [list(f) + _en_extra_feats(w, code, personal_en_set, learning_on) for w, f in zip(u_cands, feats25)]
    return u_cands, (feats25, feats27), meta


def _eval_real_split(model, pages, use_27, is_eng_flags, base_top1=None):
    n = len(pages)
    t1 = t3 = t8 = 0
    en_n = en_t1 = en_t3 = en_t8 = 0
    zh_n = zh_t1 = 0
    zh_win = zh_loss = 0
    lats = []
    top1_list = []
    for i, ((f25, f27), tgt) in enumerate(pages):
        f = f27 if use_27 else f25
        t0 = time.perf_counter()
        sc = _score_mlp(model, f)
        lats.append((time.perf_counter() - t0) * 1000.0)
        order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))
        rk = order.index(tgt) + 1
        top1_list.append(order[0] == tgt)
        if rk == 1:
            t1 += 1
        if rk <= 3:
            t3 += 1
        if rk <= 8:
            t8 += 1
        if is_eng_flags[i]:
            en_n += 1
            if rk == 1:
                en_t1 += 1
            if rk <= 3:
                en_t3 += 1
            if rk <= 8:
                en_t8 += 1
        else:
            zh_n += 1
            if rk == 1:
                zh_t1 += 1
            if base_top1 is not None:
                cur = (rk == 1)
                if cur and not base_top1[i]:
                    zh_win += 1
                elif not cur and base_top1[i]:
                    zh_loss += 1
    lats_s = sorted(lats)
    p50 = round(lats_s[len(lats_s) // 2], 3) if lats_s else 0.0
    p95 = round(lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))], 3) if lats_s else 0.0
    return {
        'n': n, 'top1': t1, 'top3': t3, 'top8': t8,
        'en_n': en_n, 'en_t1': en_t1, 'en_t3': en_t3, 'en_t8': en_t8,
        'zh_n': zh_n, 'zh_t1': zh_t1, 'zh_win_vs_A': zh_win, 'zh_loss_vs_A': zh_loss,
        'score_p50_ms': p50, 'score_p95_ms': p95,
    }, top1_list


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import en_dict, personal_vocab, rerank, shadow_eval

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lora_sha = _sha12(LIVE_LORA)
    mlp_sha = _sha12(FROZEN_MLP)

    # Read-only personal_vocab v2 English terms (confirmed only, excludes phrase_candidate)
    store = personal_vocab.load()
    en_terms = personal_vocab.english_terms(store)
    personal_en_set = {w.lower() for w in en_terms if w and w.isascii()}
    anti_hits = None
    for ent in (store.get('personal_words') or {}).values():
        if ent.get('word', '').lower() == 'antigravity':
            anti_hits = ent.get('sources')
            break

    # Load real events from shadow_events.jsonl (read-only)
    events = []
    with EVENTS_PATH.open(encoding='utf8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get('is_undo'):
                continue
            code = (r.get('norm_code') or r.get('code') or '').strip().lower()
            target = (r.get('target') or '').strip()
            if not code or not target or not re.fullmatch(r'[a-z]+', code):
                continue
            events.append({
                'ts': float(r.get('ts') or 0.0),
                'ctx': r.get('ctx_tail') or '',
                'code': code,
                'target': target,
                'is_eng_tgt': target.isascii() and any(c.isalpha() for c in target),
            })
    events.sort(key=lambda e: e['ts'])

    all_codes = (
        ANTI_PREFIXES
        + [s['code'] for s in SHORT_CODES]
        + [s['code'] for s in EXTRA_PROPER]
        + [e['code'] for e in events]
    )
    rime_map = _query_rime_batch(all_codes)

    # Load frozen 25d MLP A
    raw_w = json.loads(FROZEN_MLP.read_text(encoding='utf8'))
    model_A = {
        'W1': np.asarray(raw_w['mlp_W1'], dtype=np.float32),
        'b1': np.asarray(raw_w['mlp_b1'], dtype=np.float32),
        'w2': np.asarray(raw_w['mlp_w2'], dtype=np.float32),
    }

    engine = Predictor(2)
    index = InitialIndex(engine)

    print(f'LoRA={lora_sha} FrozenMLP={mlp_sha} PersonalEnTerms={len(personal_en_set)} Events={len(events)} (en={sum(1 for e in events if e["is_eng_tgt"])})', flush=True)
    print(f'Antigravity in personal_en_set: {"antigravity" in personal_en_set} | sources={anti_hits}', flush=True)

    out = {
        'lora_sha12': lora_sha,
        'frozen_mlp_sha12': mlp_sha,
        'personal_en_count': len(personal_en_set),
        'antigravity_in_personal': 'antigravity' in personal_en_set,
        'real_events_total': len(events),
        'real_events_en': sum(1 for e in events if e['is_eng_tgt']),
    }

    try:
        engine.adapter(LIVE_LORA)
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        # --- Step 1: Collect features on real events (for B & C time-split) ---
        # Split strictly by time: 70% train / 30% eval
        split_idx = int(len(events) * 0.7)
        mem = rerank.PersonalMemory()
        pages_train_25 = []
        pages_train_27 = []
        pages_eval = []
        eval_is_eng = []
        miss_pool_en = 0
        miss_pool_zh = 0
        total_en_train = 0
        total_en_eval = 0

        for idx, ev in enumerate(events):
            rm = rime_map[ev['code']]
            engine.reset()
            engine.capture_distribution = True
            engine.predict(ev['ctx'] or '。')
            dist = engine.distribution
            ai_items = index.spelling(ev['code'], dist[0], dist[1], 8, mode=2) if dist else []
            u_cands, feats_pair, _ = _build_union_and_feats(
                shadow_eval, en_dict, personal_en_set, ai_items, rm['page'],
                ev['code'], ev['ctx'], mem, rm['preedit'], ev['ts'], learning_on=True,
            )
            tgt = None
            for k, w in enumerate(u_cands):
                if w.lstrip() == ev['target']:
                    tgt = k
                    break
            if tgt is None:
                if ev['is_eng_tgt']:
                    miss_pool_en += 1
                else:
                    miss_pool_zh += 1
                continue
            f25, f27 = feats_pair
            if idx < split_idx:
                pages_train_25.append((np.asarray(f25, dtype=np.float32), tgt))
                pages_train_27.append((np.asarray(f27, dtype=np.float32), tgt))
                if ev['is_eng_tgt']:
                    total_en_train += 1
            else:
                pages_eval.append((feats_pair, tgt))
                eval_is_eng.append(ev['is_eng_tgt'])
                if ev['is_eng_tgt']:
                    total_en_eval += 1

        print(f'Split: train={len(pages_train_25)} (en={total_en_train}), eval={len(pages_eval)} (en={total_en_eval}), miss_en={miss_pool_en}, miss_zh={miss_pool_zh}', flush=True)

        # --- Step 2: Train B (25d) and C (27d) with identical split & seed ---
        model_B = _train_mlp_fp32(pages_train_25, dim=25, hidden=24, epochs=12, lr=0.04, seed=42)
        model_C = _train_mlp_fp32(pages_train_27, dim=27, hidden=24, epochs=12, lr=0.04, seed=42)

        ev_A, a_top1 = _eval_real_split(model_A, pages_eval, False, eval_is_eng, base_top1=None)
        ev_B, _ = _eval_real_split(model_B, pages_eval, False, eval_is_eng, base_top1=a_top1)
        ev_C, _ = _eval_real_split(model_C, pages_eval, True, eval_is_eng, base_top1=a_top1)
        out['real_split'] = {
            'train_n': len(pages_train_25), 'train_en': total_en_train,
            'eval_n': len(pages_eval), 'eval_en': total_en_eval,
            'miss_en': miss_pool_en, 'miss_zh': miss_pool_zh,
            'A_live25': ev_A, 'B_retrain25': ev_B, 'C_27d': ev_C,
        }
        print('\n=== REAL TIME-SPLIT EVAL ===')
        print('A_live25   :', ev_A)
        print('B_retrain25:', ev_B)
        print('C_27d      :', ev_C)

        # --- Step 3: Reproduce 分配给 + ant -> antigravity (ai_ok, ai_empty, en_mode) ---
        mem_s = rerank.PersonalMemory()
        engine.reset()
        engine.capture_distribution = True
        engine.predict('分配给')
        dist_anti = engine.distribution

        def _trace_anti(mode_name):
            rows = []
            first_t8 = None
            first_t3 = None
            for code in ANTI_PREFIXES:
                rm = rime_map[code]
                if mode_name == 'en_mode':
                    en_cands = en_dict.lookup_proper(code, limit=8, use_user=True)
                    rk = 0
                    for i, w in enumerate(en_cands, 1):
                        if w.lower() == 'antigravity':
                            rk = i
                            break
                    rows.append({'code': code, 'pool_len': len(en_cands), 'A': rk, 'B': rk, 'C': rk, 'top3': en_cands[:3]})
                    if rk and first_t8 is None:
                        first_t8 = code
                    if rk and rk <= 3 and first_t3 is None:
                        first_t3 = code
                    continue
                ai_items = index.spelling(code, dist_anti[0], dist_anti[1], 8, mode=2) if (mode_name == 'ai_ok' and dist_anti) else []
                u_cands, feats_pair, _ = _build_union_and_feats(
                    shadow_eval, en_dict, personal_en_set, ai_items, rm['page'],
                    code, '分配给', mem_s, rm['preedit'], 1000.0, learning_on=True,
                )
                f25, f27 = feats_pair
                ra_page, _ = _rank_with_model(model_A, f25, u_cands)
                rb_page, _ = _rank_with_model(model_B, f25, u_cands)
                rc_page, _ = _rank_with_model(model_C, f27, u_cands)

                def _rk(pg):
                    for i, w in enumerate(pg, 1):
                        if w.lower() == 'antigravity':
                            return i
                    return 0

                def _case(pg):
                    for w in pg:
                        if w.lower() == 'antigravity':
                            return w
                    return None

                ra, rb, rc = _rk(ra_page), _rk(rb_page), _rk(rc_page)
                rows.append({
                    'code': code, 'pool_len': len(u_cands),
                    'in_pool': any(w.lower() == 'antigravity' for w in u_cands),
                    'A': ra, 'B': rb, 'C': rc,
                    'case_C': _case(rc_page),
                    'C_top3': rc_page[:3],
                })
            return rows

        anti_ai_empty = _trace_anti('ai_empty')
        anti_ai_ok = _trace_anti('ai_ok')
        anti_en_mode = _trace_anti('en_mode')
        out['antigravity_trace'] = {
            'ai_empty': anti_ai_empty,
            'ai_ok': anti_ai_ok,
            'en_mode': anti_en_mode,
        }

        def _first_keys(rows, col):
            f8 = next((r['code'] for r in rows if 1 <= r[col] <= 8), None)
            f3 = next((r['code'] for r in rows if 1 <= r[col] <= 3), None)
            full_rk = next((r[col] for r in rows if r['code'] == 'antigravity'), 0)
            return {'first_top8': f8, 'first_top3': f3, 'full_rank': full_rk}

        print('\n=== ANTIGRAVITY (分配给) SUMMARY ===')
        for mname, mrows in (('ai_empty', anti_ai_empty), ('ai_ok', anti_ai_ok), ('en_mode', anti_en_mode)):
            print(f'[{mname}] A={_first_keys(mrows, "A")} B={_first_keys(mrows, "B")} C={_first_keys(mrows, "C")}')
            for r in mrows:
                if r['code'] in ('an', 'ant', 'anti', 'antig', 'antigravity'):
                    print('  ', r['code'], 'pool=', r['pool_len'], 'A=', r['A'], 'B=', r['B'], 'C=', r['C'], 'case=', r.get('case_C'))

        # --- Step 4: Short codes & extra proper nouns ---
        short_out = []
        for sc in SHORT_CODES:
            rm = rime_map[sc['code']]
            engine.reset()
            engine.capture_distribution = True
            engine.predict(sc['ctx'])
            dist = engine.distribution
            ai_items = index.spelling(sc['code'], dist[0], dist[1], 8, mode=2) if dist else []
            u_cands, (f25, f27), _ = _build_union_and_feats(
                shadow_eval, en_dict, personal_en_set, ai_items, rm['page'],
                sc['code'], sc['ctx'], mem_s, rm['preedit'], 1000.0, learning_on=True,
            )
            pa, _ = _rank_with_model(model_A, f25, u_cands)
            pb, _ = _rank_with_model(model_B, f25, u_cands)
            pc, _ = _rank_with_model(model_C, f27, u_cands)
            short_out.append({'id': sc['id'], 'code': sc['code'], 'A_top3': pa[:3], 'B_top3': pb[:3], 'C_top3': pc[:3]})
            print(f"[short {sc['id']}] A={pa[:3]} | B={pb[:3]} | C={pc[:3]}")
        out['short_codes'] = short_out

    finally:
        engine.close()

    RESULT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'\nSAVED: {RESULT_PATH}', flush=True)


if __name__ == '__main__':
    main()
