"""Offline trainer & exporter for 24-dim Raw Union Linear + Tiny MLP (24->24->1) rankers.

Reads local committed sentences (learning.DATA), builds exact Raw Union + 24-dim features using
the same code path as shadow_eval.py (32-bit Rime + 2B Vulkan emb=False), trains Linear(24d)
and MLP(24->24->1), and atomically writes pure numeric weights to ranker_weights.json.

Usage:
  # Incremental by default. Use --full to rebuild the baseline and cache:
  python -B -X utf8 train_ranker.py

  # Fast retrain in <1s from cached features:
  python -B -X utf8 train_ranker.py --from-cache
"""
import argparse
import hashlib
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


def _word_pinyin(word, readings, char_py):
    """Resolve accurate pinyin syllables for a Chinese word using dictionary phrase readings first."""
    variants = readings.get(word) if readings is not None else None
    if variants:
        for syls in variants:
            if len(syls) == len(word):
                return list(syls)
    pys_chosen = []
    for ch in word:
        c_vars = readings.get(ch) if readings is not None else None
        if c_vars:
            pys_chosen.append(c_vars[0][0])
            continue
        pys = char_py.get(ch)
        if not pys:
            return None
        pys_chosen.append(sorted(pys)[0])
    return pys_chosen


def _segment_sentences(sents, vocab, char_py, readings=None, max_steps=2000):
    """Segment deduplicated sentences into training steps; if exceeding max_steps, keep the most recent."""
    rng = random.Random(42)
    steps = []
    for s_idx, sent in enumerate(sents):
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
                    pys_chosen = _word_pinyin(matched, readings, char_py)
                    if pys_chosen:
                        mp = ''
                        if len(pys_chosen) >= 2:
                            fi = rng.randrange(len(pys_chosen))
                            mp = ''.join(p if k == fi else p[0] for k, p in enumerate(pys_chosen))
                        steps.append({
                            'sent_id': s_idx, 'kind': 'zh', 'ctx': ctx, 'target': matched,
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
                        'sent_id': s_idx, 'kind': 'en', 'ctx': ctx, 'target': word,
                        'full': low, 'abbr': low[:min(3, len(low))], 'mixed': '',
                    })
                i = j
            else:
                i += 1
    if max_steps and len(steps) > max_steps:
        # Keep the most recent steps while preserving chronological order.
        steps = steps[-max_steps:]
    return steps


def _sentences():
    if not learning.DATA.exists():
        raise FileNotFoundError(f'No local sentences found at {learning.DATA}')
    raw_lines = [l.strip() for l in learning.DATA.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if not raw_lines:
        raise ValueError('learning_samples.txt is empty')
    # Deduplicate while preserving chronological order (keep latest occurrence of duplicates).
    seen = set()
    lines = []
    for l in reversed(raw_lines):
        if l not in seen:
            seen.add(l)
            lines.append(l)
    lines.reverse()
    return lines


def _extract_training_samples(max_steps=2000, lines=None, save_cache=True):
    if lines is None:
        lines = _sentences()

    t_init = time.perf_counter()
    pred = npred.Predictor(model=2)
    npred.bind('set_embeddings', None, npred.P, npred.B)(pred.ctx, False)
    idx_obj = InitialIndex(pred)

    vocab = habits.vocabulary()
    char_py = rerank._char_pinyins()
    steps = _segment_sentences(lines, vocab, char_py, readings=idx_obj.readings, max_steps=max_steps)

    # [1/3] 2B Vulkan precomputation in sentence/prefix order to maximize KV-cache reuse (no reset per step!)
    t1 = time.perf_counter()
    ordered_ctxs = []
    seen_ctx = set()
    for st in steps:
        c = st['ctx']
        if c not in seen_ctx:
            seen_ctx.add(c)
            ordered_ctxs.append(c)
    dist_cache = {}
    last_sent = None
    for ctx in ordered_ctxs:
        # Only reset when switching to an unrelated prefix; within a sentence, KV cache reuses prefix automatically.
        if last_sent is None or not ctx.startswith(last_sent):
            pred.reset()
        pred.distribution = None
        pred.capture_distribution = True
        pred.predict(ctx)
        w, tot = pred.distribution
        dist_cache[ctx] = (w.copy(), float(tot))
        last_sent = ctx
    print(f'[1/3] 2B Vulkan precomputed {len(ordered_ctxs)} contexts in {time.perf_counter() - t1:.1f}s (init {t1 - t_init:.1f}s)', flush=True)

    # [2/3] 32-bit Rime candidate lookup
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
    print(f'[2/3] 32-bit Rime queried {len(unique_codes)} codes in {time.perf_counter() - t0:.1f}s', flush=True)

    def _eq(a, b, kind):
        return a.lower() == b.lower() if kind == 'en' else a == b

    samples = []
    sent_ids = []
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
                    sent_ids.append(st['sent_id'])
                    mem.record(code, u_cands[t_idx], ctx, now=now + 0.2)

    pred.close()

    if not save_cache:
        return samples, len(lines), sent_ids

    # Save numeric feature cache for <1s retraining
    X_concat = np.concatenate([x for x, _ in samples], axis=0) if samples else np.zeros((0, DIM), dtype=np.float32)
    lens = np.array([len(x) for x, _ in samples], dtype=np.int32)
    targets = np.array([t for _, t in samples], dtype=np.int32)
    sids_arr = np.array(sent_ids, dtype=np.int32)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_FILE, X=X_concat, lens=lens, targets=targets, sent_ids=sids_arr,
        n_sents=np.array([len(lines)]), feature_schema=np.array([FEATURE_SCHEMA]),
    )
    return samples, len(lines), sent_ids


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


def _pack_padded(samples):
    """Pack variable-length pages into padded (N, max_L, DIM) arrays for fast vectorized mini-batch training."""
    N = len(samples)
    max_L = max(len(x) for x, _ in samples)
    X_pad = np.zeros((N, max_L, DIM), dtype=np.float32)
    mask = np.zeros((N, max_L), dtype=np.bool_)
    targets = np.zeros(N, dtype=np.int32)
    for i, (x, t) in enumerate(samples):
        L = len(x)
        X_pad[i, :L, :] = x
        mask[i, :L] = True
        targets[i] = t
    return X_pad, mask, targets


def _eval_linear(w, X_pad, mask, targets):
    logits = np.where(mask, X_pad @ w, -1e9)
    return int((np.argmax(logits, axis=1) == targets).sum())


def _eval_mlp(W1, b1, w2, b2, X_pad, mask, targets):
    h = np.tanh(X_pad @ W1 + b1)
    logits = np.where(mask, h @ w2 + b2, -1e9)
    return int((np.argmax(logits, axis=1) == targets).sum())


def _fit_linear(X_pad, mask, targets, epochs=45, batch_size=32, lr=0.25, l2=1e-3, seed=0, initial=None):
    N = len(targets)
    w = np.zeros(DIM, dtype=np.float32) if initial is None else np.array(initial, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        cur_lr = lr / (1.0 + 0.04 * ep)
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            Xb = X_pad[idx]
            mb = mask[idx]
            tb = targets[idx]
            B = len(idx)
            logits = np.where(mb, Xb @ w, -1e9)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.where(mb, np.exp(logits), 0.0)
            probs = ex / ex.sum(axis=1, keepdims=True)
            probs[np.arange(B), tb] -= 1.0
            grad = np.einsum('bl,bld->d', probs, Xb) / B + l2 * w
            w -= cur_lr * np.clip(grad, -2.0, 2.0)
    return w


def _fit_mlp(X_tr, m_tr, t_tr, X_val=None, m_val=None, t_val=None,
             epochs=80, batch_size=32, lr=0.08, l2=2e-3, seed=2, patience=18, initial=None):
    """Vectorized mini-batch Adam/SGD-momentum MLP trainer with optional validation early stopping."""
    N = len(t_tr)
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((DIM, HIDDEN)) * 0.15).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    w2 = np.zeros(HIDDEN, dtype=np.float32)
    b2 = np.float32(0.0)

    if initial is not None:
        W1, b1, w2 = [np.array(initial[k], dtype=np.float32) for k in ('mlp_W1', 'mlp_b1', 'mlp_w2')]
        b2 = np.float32(initial['mlp_b2'])

    # Adam state for fast, stable convergence with mini-batches
    m_W1, v_W1 = np.zeros_like(W1), np.zeros_like(W1)
    m_b1, v_b1 = np.zeros_like(b1), np.zeros_like(b1)
    m_w2, v_w2 = np.zeros_like(w2), np.zeros_like(w2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_val = -1
    best_ep = epochs
    best_state = None
    no_improve = 0

    for ep in range(1, epochs + 1):
        cur_lr = lr * (0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs))))
        cur_lr = max(cur_lr, lr * 0.05)
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            Xb = X_tr[idx]
            mb = m_tr[idx]
            tb = t_tr[idx]
            B = len(idx)

            h = np.tanh(Xb @ W1 + b1)  # (B, L, H)
            logits = np.where(mb, h @ w2 + b2, -1e9)  # (B, L)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.where(mb, np.exp(logits), 0.0)
            probs = ex / ex.sum(axis=1, keepdims=True)
            probs[np.arange(B), tb] -= 1.0

            g_w2 = np.einsum('bl,blh->h', probs, h) / B + l2 * w2
            g_z1 = (probs[:, :, None] * w2[None, None, :]) * (1.0 - h * h)
            g_W1 = np.einsum('bld,blh->dh', Xb, g_z1) / B + l2 * W1
            g_b1 = g_z1.sum(axis=(0, 1)) / B

            step += 1
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step

            m_w2 = beta1 * m_w2 + (1.0 - beta1) * g_w2
            v_w2 = beta2 * v_w2 + (1.0 - beta2) * (g_w2 * g_w2)
            w2 -= cur_lr * (m_w2 / b1_corr) / (np.sqrt(v_w2 / b2_corr) + eps)

            m_W1 = beta1 * m_W1 + (1.0 - beta1) * g_W1
            v_W1 = beta2 * v_W1 + (1.0 - beta2) * (g_W1 * g_W1)
            W1 -= cur_lr * (m_W1 / b1_corr) / (np.sqrt(v_W1 / b2_corr) + eps)

            m_b1 = beta1 * m_b1 + (1.0 - beta1) * g_b1
            v_b1 = beta2 * v_b1 + (1.0 - beta2) * (g_b1 * g_b1)
            b1 -= cur_lr * (m_b1 / b1_corr) / (np.sqrt(v_b1 / b2_corr) + eps)

        if X_val is not None:
            v_ok = _eval_mlp(W1, b1, w2, b2, X_val, m_val, t_val)
            if v_ok > best_val:
                best_val = v_ok
                best_ep = ep
                best_state = (W1.copy(), b1.copy(), w2.copy(), b2)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if best_state is not None:
        return best_state[0], best_state[1], best_state[2], best_state[3], best_val, best_ep
    return W1, b1, w2, b2, -1, epochs


def train_and_export(samples, n_sents, out_path, seed=2, sent_ids=None, previous=None, baseline=None):
    t0 = time.perf_counter()
    X_pad, mask, targets = _pack_padded(samples)
    N = len(samples)

    if previous is not None:
        chosen_seed = previous['seed']
        val_msg = ' (incremental, new pages only)'
        w_lin = _fit_linear(X_pad, mask, targets, epochs=3, lr=0.015, initial=previous['linear_w'])
        W1, b1, w2, b2, _, _ = _fit_mlp(
            X_pad, mask, targets, epochs=3, lr=0.0005, seed=chosen_seed, initial=previous)
    else:
        # 1. Train Linear(24d)
        w_lin = _fit_linear(X_pad, mask, targets, epochs=50, batch_size=32, lr=0.25, l2=1e-3, seed=0)

        # 2. Group-aware 85/15 validation split (latest 15% sentences) to pick best seed & epoch, then refit on 100%
        val_msg = ''
        chosen_seed = seed
        chosen_ep = 65
        if N >= 100:
            if sent_ids and len(sent_ids) == N:
                uniq_sids = sorted(set(sent_ids))
                cut_sid = uniq_sids[int(len(uniq_sids) * 0.85)]
                val_mask = np.array([s >= cut_sid for s in sent_ids], dtype=np.bool_)
            else:
                val_mask = np.zeros(N, dtype=np.bool_)
                val_mask[int(N * 0.85):] = True
            tr_mask = ~val_mask
            if tr_mask.sum() >= 50 and val_mask.sum() >= 20:
                X_tr, m_tr, t_tr = X_pad[tr_mask], mask[tr_mask], targets[tr_mask]
                X_va, m_va, t_va = X_pad[val_mask], mask[val_mask], targets[val_mask]
                best_v = -1
                for s in (seed, seed + 1, seed + 2):
                    _, _, _, _, v_ok, b_ep = _fit_mlp(
                        X_tr, m_tr, t_tr, X_va, m_va, t_va,
                        epochs=80, batch_size=32, lr=0.015, l2=2e-3, seed=s, patience=18
                    )
                    if v_ok > best_v:
                        best_v = v_ok
                        chosen_seed = s
                        chosen_ep = max(25, b_ep)
                val_n = int(val_mask.sum())
                val_msg = f' | val_top1={best_v}/{val_n} ({100.0 * best_v / val_n:.1f}%, seed={chosen_seed}, ep={chosen_ep})'

        # Refit MLP on 100% data using the validation-selected seed and epoch budget
        W1, b1, w2, b2, _, _ = _fit_mlp(
            X_pad, mask, targets, epochs=chosen_ep, batch_size=32, lr=0.015, l2=2e-3, seed=chosen_seed
        )
    train_s = time.perf_counter() - t0

    lin_ok = _eval_linear(w_lin, X_pad, mask, targets)
    mlp_ok = _eval_mlp(W1, b1, w2, b2, X_pad, mask, targets)

    payload = {
        'version': 2,
        'feature_schema': FEATURE_SCHEMA,
        'dim': DIM,
        'hidden': HIDDEN,
        'seed': chosen_seed,
        'trained_at': int(time.time()),
        'n_sentences': n_sents,
        'n_samples': N,
        'online_precision': 'fp32',
        'linear_w': np.asarray(w_lin, dtype=np.float32).tolist(),
        'mlp_W1': W1.astype(np.float32).tolist(),
        'mlp_b1': b1.astype(np.float32).tolist(),
        'mlp_w2': w2.astype(np.float32).tolist(),
        'mlp_b2': float(np.float32(b2)),
    }
    if previous is not None:
        payload['n_samples'] += previous['n_samples']
    if baseline is not None:
        payload['baseline'] = baseline
    _write_weights(payload, out_path)
    print(f'[3/3] Trained Linear & MLP on {N} pages in {train_s:.2f}s | '
          f'train_top1: Linear={lin_ok}/{N}, MLP={mlp_ok}/{N}{val_msg}')


def _write_weights(payload, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=True, separators=(',', ':')), encoding='utf8')
    os.replace(tmp, out_path)
    print(f'EXPORTED: {out_path}')


def update_ranker(out, max_steps=2000, seed=2, full=False):
    lines = _sentences()
    ids = [hashlib.sha256(line.encode()).hexdigest() for line in lines]
    baseline = dict(ids=ids, max_steps=max_steps, seed=seed)
    previous = None
    if out.exists() and not full:
        data = json.loads(out.read_text(encoding='utf8'))
        old = data.get('baseline', {})
        if (data.get('feature_schema') == FEATURE_SCHEMA and data.get('dim') == DIM
                and data.get('hidden') == HIDDEN and old.get('max_steps') == max_steps
                and old.get('seed') == seed and old.get('ids')):
            known = set(old['ids'])
            lines = [line for line, key in zip(lines, ids) if key not in known]
            if not lines:
                print('No new sentences. Skipping feature extraction and training.')
                return
            previous = data
    print(f'{"Incremental" if previous else "Full"} training: {len(lines)} sentences', flush=True)
    # Never truncate a new batch and then mark omitted sentences as processed.
    samples, _, sids = _extract_training_samples(
        max_steps=0 if previous else max_steps, lines=lines, save_cache=previous is None)
    if not samples:
        if previous is None:
            raise ValueError('No usable candidate pages for training')
        previous.update(baseline=baseline, n_sentences=len(ids))
        _write_weights(previous, out)
        print('No usable new pages. Weights unchanged.')
        return
    train_and_export(samples, len(ids), out, seed, sids, previous, baseline)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true', help='Rebuild weights and feature cache from current sentences')
    mode.add_argument('--from-cache', action='store_true', help='Refit cached baseline only, resets incremental history')
    ap.add_argument('--max-steps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=2)
    ap.add_argument('--out', type=str, default=str(shadow_eval.WEIGHTS_FILE))
    args = ap.parse_args()

    sent_ids = None
    if args.from_cache:
        samples, n_sents = _load_cached_samples()
        d = np.load(CACHE_FILE)
        if 'sent_ids' in d:
            sent_ids = [int(x) for x in d['sent_ids']]
    else:
        return update_ranker(Path(args.out), args.max_steps, args.seed, args.full)
    train_and_export(samples, n_sents, Path(args.out), seed=args.seed, sent_ids=sent_ids)


if __name__ == '__main__':
    main()
