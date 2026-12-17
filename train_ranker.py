"""Offline trainer & exporter for 24-dim Raw Union Linear + Tiny MLP (24->24->1) shadow rankers.

Reads local committed sentences (learning.DATA), builds exact Raw Union + 24-dim features using
the same code path as shadow_eval.py (32-bit Rime + 2B Vulkan emb=False), trains Linear(24d)
and MLP(24->24->1), and atomically writes pure numeric weights to ranker_weights.json.

Usage:
  # Full feature extraction + training (~30-45s first time, caches numeric features):
  python -B -X utf8 train_ranker.py

  # Fast retrain from cached features (~1-2s CPU):
  python -B -X utf8 train_ranker.py --from-cache
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'suixie-ime' / 'python'))

import learning
import native_predict as npred
from initial_index import InitialIndex
from input_methods.suixie import habits, rerank, rime_engine, shadow_eval

DIM = shadow_eval.RAW_FEAT_DIM
FEATURE_SCHEMA = shadow_eval.FEATURE_SCHEMA
HIDDEN = 24
CACHE_FILE = habits.FILE.parent / 'ranker_feat_cache.npz'


def _segment_sentences(sents, vocab, char_py, max_steps=1600):
    rng = random.Random(42)
    steps = []
    for sent in sents:
        i, n = 0, len(sent)
        while i < n:
            ch = sent[i]
            if '\u4e00' <= ch <= '\u9fff':
                matched = None
                for L in (4, 3, 2):
                    if i + L <= n:
                        sub = sent[i:i + L]
                        if all('\u4e00' <= c <= '\u9fff' for c in sub) and sub in vocab:
                            matched = sub
                            break
                if matched is None:
                    matched = ch
                ctx = sent[:i]
                if len(ctx) >= 2:
                    pys_chosen = []
                    ok = True
                    for c in matched:
                        pys = char_py.get(c)
                        if not pys:
                            ok = False
                            break
                        pys_chosen.append(sorted(pys)[0])
                    if ok:
                        mp = ''
                        if len(pys_chosen) >= 2:
                            fi = rng.randrange(len(pys_chosen))
                            mp = ''.join(p if k == fi else p[0] for k, p in enumerate(pys_chosen))
                        steps.append({
                            'kind': 'zh', 'ctx': ctx, 'target': matched,
                            'full': ''.join(pys_chosen), 'abbr': ''.join(p[0] for p in pys_chosen), 'mixed': mp,
                        })
                i += len(matched)
            elif ch.isascii() and ch.isalpha():
                j = i + 1
                while j < n and sent[j].isascii() and sent[j].isalpha():
                    j += 1
                word = sent[i:j]
                ctx = sent[:i]
                if len(ctx) >= 2 and 2 <= len(word) <= 16:
                    low = word.lower()
                    steps.append({
                        'kind': 'en', 'ctx': ctx, 'target': word,
                        'full': low, 'abbr': low[:min(3, len(low))], 'mixed': '',
                    })
                i = j
            else:
                i += 1
            if len(steps) >= max_steps:
                return steps
    return steps


def _extract_training_samples(max_steps=1200):
    if not learning.DATA.exists():
        raise FileNotFoundError(f'No local sentences found at {learning.DATA}')
    lines = [l.strip() for l in learning.DATA.read_text(encoding='utf8').splitlines() if l.strip()]
    if not lines:
        raise ValueError('learning_samples.txt is empty')

    vocab = habits.vocabulary()
    char_py = rerank._char_pinyins()
    steps = _segment_sentences(lines, vocab, char_py, max_steps=max_steps)

    unique_codes = sorted({st['full'] for st in steps} | {st['abbr'] for st in steps} | {st['mixed'] for st in steps if st['mixed']})
    t0 = time.perf_counter()
    eng = rime_engine.session(ephemeral=True)
    rime_pages, rime_preedits = {}, {}
    try:
        for code in unique_codes:
            eng.step('clear', mode=2, count=5, learning=False)
            cands, pre = [], ''
            for ch in code:
                if 'a' <= ch <= 'z':
                    _, pre, cands = eng.step(ord(ch), mode=2, count=5, learning=False)
            rime_pages[code] = cands[:5]
            rime_preedits[code] = pre or code
    finally:
        eng.close()
    print(f'[1/3] 32-bit Rime queried {len(unique_codes)} codes in {time.perf_counter() - t0:.1f}s', flush=True)

    t1 = time.perf_counter()
    pred = npred.Predictor(model=2)
    npred.bind('set_embeddings', None, npred.P, npred.B)(pred.ctx, False)
    idx_obj = InitialIndex(pred)
    all_ctxs = sorted({st['ctx'] for st in steps})
    dist_cache = {}
    for ctx in all_ctxs:
        pred.reset()
        pred.distribution = None
        pred.capture_distribution = True
        pred.predict(ctx)
        w, tot = pred.distribution
        dist_cache[ctx] = (w.copy(), float(tot))
    print(f'[2/3] 2B Vulkan precomputed {len(all_ctxs)} contexts in {time.perf_counter() - t1:.1f}s', flush=True)

    def _eq(a, b, kind):
        return a.lower() == b.lower() if kind == 'en' else a == b

    samples = []
    for mode_tag in ('full', 'abbr', 'mixed'):
        mem = rerank.PersonalMemory()
        for i, st in enumerate(steps):
            code = st.get(mode_tag, '')
            if not code:
                continue
            ctx = st['ctx']
            tgt = st['target']
            kind = st['kind']
            page = rime_pages.get(code, [])[:5]
            pre = rime_preedits.get(code, code)
            weights, total = dist_cache[ctx]
            raw_ai = idx_obj.spelling(code, weights, total, 5, 2)
            ai_items = [[w, float(p)] for w, p in raw_ai]
            syl = (code in idx_obj.syllables)
            now = 1000.0 + i * 5.0

            u_cands, meta = shadow_eval.build_raw_union(
                ai_items, page, code, syl, ctx, mem, True, pre, count=5
            )
            if len(u_cands) >= 2:
                _, _, u_feats = shadow_eval.extract_shared_features(
                    (), u_cands, ai_items, page, pre, code, syl, ctx, mem, now, meta, learning_on=True
                )
                t_idx = next((idx for idx, w in enumerate(u_cands) if _eq(w, tgt, kind)), -1)
                if t_idx >= 0:
                    samples.append((np.array(u_feats, dtype=np.float32), t_idx))
                    mem.record(code, u_cands[t_idx], ctx, now=now + 0.2)

    # Save numeric feature cache for ~1-2s retraining
    X_concat = np.concatenate([x for x, _ in samples], axis=0) if samples else np.zeros((0, DIM), dtype=np.float32)
    lens = np.array([len(x) for x, _ in samples], dtype=np.int32)
    targets = np.array([t for _, t in samples], dtype=np.int32)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_FILE, X=X_concat, lens=lens, targets=targets, n_sents=np.array([len(lines)]), feature_schema=np.array([FEATURE_SCHEMA]))
    return samples, len(lines)


def _load_cached_samples():
    if not CACHE_FILE.exists():
        raise FileNotFoundError(f'Feature cache not found at {CACHE_FILE}; run without --from-cache first.')
    d = np.load(CACHE_FILE)
    cached_schema = str(d['feature_schema'][0]) if 'feature_schema' in d else ''
    if cached_schema != FEATURE_SCHEMA:
        raise ValueError(f'Feature cache schema mismatch (got {cached_schema!r}, expected {FEATURE_SCHEMA!r}); run train_ranker.py without --from-cache to rebuild.')
    X_all = d['X']
    if X_all.ndim != 2 or X_all.shape[1] != DIM:
        got = X_all.shape[1] if X_all.ndim == 2 else X_all.shape
        raise ValueError(f'Feature cache dim mismatch (got {got}, expected {DIM}); run train_ranker.py without --from-cache to rebuild.')
    lens = d['lens']
    targets = d['targets']
    n_sents = int(d['n_sents'][0]) if 'n_sents' in d else 0
    samples = []
    pos = 0
    for L, t in zip(lens, targets):
        L = int(L)
        samples.append((X_all[pos:pos + L], int(t)))
        pos += L
    return samples, n_sents


def train_and_export(samples, n_sents, out_path, seed=2):
    t0 = time.perf_counter()
    # 1. Train Linear(24d)
    w_lin = np.zeros(DIM, dtype=np.float32)
    rng = np.random.default_rng(0)
    for ep in range(45):
        cur_lr = 0.15 / (1.0 + 0.05 * ep)
        for idx in rng.permutation(len(samples)):
            X, t = samples[idx]
            logits = X @ w_lin
            logits -= logits.max()
            ex = np.exp(logits)
            probs = ex / ex.sum()
            probs[t] -= 1.0
            grad = X.T @ probs + 1e-3 * w_lin
            w_lin -= cur_lr * np.clip(grad, -2.0, 2.0)

    # 2. Train MLP(24->24->1)
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((DIM, HIDDEN)) * 0.15).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    w2 = np.zeros(HIDDEN, dtype=np.float32)
    b2 = np.float32(0.0)
    for ep in range(55):
        cur_lr = 0.05 / (1.0 + 0.04 * ep)
        for idx in rng.permutation(len(samples)):
            X, t = samples[idx]
            h = np.tanh(X @ W1 + b1)
            logits = h @ w2 + b2
            logits -= logits.max()
            ex = np.exp(logits)
            probs = ex / ex.sum()
            probs[t] -= 1.0
            g_w2 = h.T @ probs + 2e-3 * w2
            g_z1 = np.outer(probs, w2) * (1.0 - h * h)
            g_W1 = X.T @ g_z1 + 2e-3 * W1
            g_b1 = g_z1.sum(axis=0)
            w2 -= cur_lr * np.clip(g_w2, -1.5, 1.5)
            W1 -= cur_lr * np.clip(g_W1, -1.5, 1.5)
            b1 -= cur_lr * np.clip(g_b1, -1.5, 1.5)

    train_s = time.perf_counter() - t0

    # Quick training-set sanity accuracy
    lin_ok = sum(1 for X, t in samples if int(np.argmax(X @ w_lin)) == t)
    mlp_ok = sum(1 for X, t in samples if int(np.argmax(np.tanh(X @ W1 + b1) @ w2 + b2)) == t)

    payload = {
        'version': 2,
        'feature_schema': FEATURE_SCHEMA,
        'dim': DIM,
        'hidden': HIDDEN,
        'seed': seed,
        'trained_at': int(time.time()),
        'n_sentences': n_sents,
        'n_samples': len(samples),
        'linear_w': [round(float(x), 7) for x in w_lin],
        'mlp_W1': [[round(float(x), 7) for x in row] for row in W1],
        'mlp_b1': [round(float(x), 7) for x in b1],
        'mlp_w2': [round(float(x), 7) for x in w2],
        'mlp_b2': round(float(b2), 7),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=True, separators=(',', ':')), encoding='utf8')
    os.replace(tmp, out_path)
    print(f'[3/3] Trained Linear({DIM}d) & MLP({DIM}->{HIDDEN}->1) on {len(samples)} pages ({n_sents} sents) '
          f'in {train_s:.2f}s | train_top1: Linear={lin_ok}/{len(samples)}, MLP={mlp_ok}/{len(samples)}')
    print(f'EXPORTED: {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-cache', action='store_true', help='Retrain in ~1-2s from cached numeric features')
    ap.add_argument('--max-steps', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=2)
    ap.add_argument('--out', type=str, default=str(shadow_eval.WEIGHTS_FILE))
    args = ap.parse_args()

    if args.from_cache:
        samples, n_sents = _load_cached_samples()
    else:
        samples, n_sents = _extract_training_samples(max_steps=args.max_steps)
    train_and_export(samples, n_sents, Path(args.out), seed=args.seed)


if __name__ == '__main__':
    main()
