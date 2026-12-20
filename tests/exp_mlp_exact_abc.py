# -*- coding: utf-8 -*-
"""Controlled A/B/C MLP experiment (24d vs 25d vs 27d) with hard-negative mining.

Groups strictly by (ctx, target) into train/val, mines up to 3 exact-opposing hard negatives
per train record using the frozen online 24d weights, trains A (24d), B (25d = A + exact_match),
and C (27d = B + completion_ratio + extra_syllables) with identical hyperparameters & seed.
Does NOT overwrite live ranker_weights.json.
"""
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "suixie-ime" / "python"
for _p in (str(ROOT), str(PLUGIN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from input_methods.suixie import rerank, shadow_eval

BENCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "SuixieIME" / "bench"
CACHE_PATH = BENCH_DIR / "long_phrase_cache_v1.pkl"
ONLINE_WEIGHTS_PATH = BENCH_DIR / "ranker_weights_frozen_453.json"


def _bucket_of(rec):
    m = rec.get("mode", "")
    code = (rec.get("code") or "").lower().replace(" ", "").replace("'", "")
    if m.startswith("d_") or len(code) == 1:
        return "single"
    if m == "full":
        return "full"
    if m == "abbr":
        return "abbr"
    if m.startswith("mix"):
        return "mix"
    return "other"


def _score_np(X, w_dict):
    W1 = np.array(w_dict["mlp_W1"], dtype=np.float32)
    b1 = np.array(w_dict["mlp_b1"], dtype=np.float32)
    w2 = np.array(w_dict["mlp_w2"], dtype=np.float32)
    b2 = float(w_dict["mlp_b2"])
    h = np.tanh(X @ W1 + b1)
    return h @ w2 + b2


def _build_dataset(cache_data):
    hist_sents = cache_data.get("hist_sents") or []
    now_ts = float(cache_data.get("now_ts") or time.monotonic())
    mem = rerank.PersonalMemory()
    # Populate read-only memory from history sentences (no leakage from eval targets).
    for s in hist_sents:
        if isinstance(s, dict):
            mem.record(s.get("code", ""), s.get("word", ""), s.get("ctx", ""), now=now_ts - 10.0)
    records = cache_data["records"]
    samples = []
    skipped_unrecalled = 0
    for rec in records:
        code = (rec.get("code") or "").lower().replace(" ", "").replace("'", "")
        raw_code = rec.get("preedit") or code
        target = (rec.get("target") or "").lstrip()
        ctx = rec.get("ctx") or ""
        rime_page = list(rec.get("rime20") or ())[:8]
        ai_items = list(rec.get("ai_raw_items") or ())
        if not code or not target or not (rime_page or ai_items):
            continue
        syl = bool(
            rime_page
            and len(rime_page[0]) == 1
            and code in rerank._char_pinyins().get(rime_page[0], ())
        )
        u_cands, meta = shadow_eval.build_raw_union(
            ai_items, rime_page, code, syl, ctx, mem, True, raw_code, count=8
        )
        if not u_cands:
            continue
        _, _, feats24 = shadow_eval.extract_shared_features(
            (), u_cands, ai_items, rime_page, raw_code, code, syl, ctx, mem, now_ts, meta, learning_on=True
        )
        if target not in u_cands:
            skipped_unrecalled += 1
            continue
        t_idx = u_cands.index(target)
        # Compute exact_match, completion_ratio, extra_syllables for every candidate
        ex_list = []
        cr_list = []
        es_list = []
        for w in u_cands:
            em, cr, es = shadow_eval.candidate_match_features(w, raw_code, code)
            ex_list.append(em)
            cr_list.append(cr)
            es_list.append(es)
        X24 = np.asarray(feats24, dtype=np.float32)
        ex_arr = np.asarray(ex_list, dtype=np.float32)[:, None]
        cr_arr = np.asarray(cr_list, dtype=np.float32)[:, None]
        es_arr = np.asarray(es_list, dtype=np.float32)[:, None]
        X25 = np.concatenate([X24, ex_arr], axis=1)
        X27 = np.concatenate([X25, cr_arr, es_arr], axis=1)
        samples.append({
            "group_key": (ctx, target),
            "bucket": _bucket_of(rec),
            "target": target,
            "t_idx": t_idx,
            "cands": u_cands,
            "exact": np.asarray(ex_list, dtype=np.float32),
            "X24": X24,
            "X25": X25,
            "X27": X27,
        })
    return samples, skipped_unrecalled


def _split_grouped(samples, seed=42, val_ratio=0.2):
    groups = sorted({s["group_key"] for s in samples})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    n_val = max(1, int(round(len(groups) * val_ratio)))
    val_groups = {groups[i] for i in perm[:n_val]}
    tr = [s for s in samples if s["group_key"] not in val_groups]
    va = [s for s in samples if s["group_key"] in val_groups]
    return tr, va


def _mine_hard_negs(train_samples, ref_weights, max_hn=3):
    mined_records = 0
    total_hn = 0
    for s in train_samples:
        scores = _score_np(s["X24"], ref_weights)
        ti = s["t_idx"]
        t_ex = s["exact"][ti]
        cand_w = np.ones(len(s["cands"]), dtype=np.float32)
        opposing = [
            (float(scores[j]), j)
            for j in range(len(s["cands"]))
            if j != ti and s["exact"][j] != t_ex and s["cands"][j] != s["target"]
        ]
        opposing.sort(key=lambda x: -x[0])
        chosen = opposing[:max_hn]
        if chosen:
            mined_records += 1
            total_hn += len(chosen)
            for _, j in chosen:
                cand_w[j] = 2.0
        s["cand_w"] = cand_w
    return mined_records, total_hn


def _pad_samples(samples, feat_key, use_weights=False):
    n = len(samples)
    dim = samples[0][feat_key].shape[1]
    max_l = max(len(s["cands"]) for s in samples)
    X = np.zeros((n, max_l, dim), dtype=np.float32)
    mask = np.zeros((n, max_l), dtype=np.float32)
    cw = np.ones((n, max_l), dtype=np.float32)
    targets = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(samples):
        L = len(s["cands"])
        X[i, :L] = s[feat_key]
        mask[i, :L] = 1.0
        if use_weights and "cand_w" in s:
            cw[i, :L] = s["cand_w"]
        targets[i] = s["t_idx"]
    return X, mask, cw, targets


def _fit_mlp_weighted(X_tr, m_tr, cw_tr, t_tr, X_va, m_va, t_va, hidden=24, epochs=35, batch_size=32, lr=0.03, l2=1e-4, seed=4):
    rng = np.random.default_rng(seed)
    n, max_l, dim = X_tr.shape
    W1 = (rng.standard_normal((dim, hidden)).astype(np.float32) * np.sqrt(2.0 / (dim + hidden)))
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal(hidden).astype(np.float32) * np.sqrt(1.0 / hidden))
    b2 = np.float32(0.0)

    params = [W1, b1, w2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0
    best_acc = -1
    best_state = None
    idx_all = np.arange(n)
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    def _eval(Xp, mp, tp):
        h = np.tanh(Xp @ W1 + b1)
        s = h @ w2 + b2
        s = np.where(mp > 0.5, s, -1e9)
        return int(np.sum(np.argmax(s, axis=1) == tp))

    for ep in range(epochs):
        rng.shuffle(idx_all)
        for st in range(0, n, batch_size):
            bi = idx_all[st : st + batch_size]
            Xb = X_tr[bi]
            mb = m_tr[bi]
            cwb = cw_tr[bi]
            tb = t_tr[bi]
            B = len(bi)
            Z = Xb @ W1 + b1
            H = np.tanh(Z)
            S = H @ w2 + b2
            # Weighted softmax: denom = sum(cw_j * exp(s_j))
            log_cw = np.log(np.maximum(cwb, 1e-6))
            S_w = np.where(mb > 0.5, S + log_cw, -1e9)
            S_w = S_w - S_w.max(axis=1, keepdims=True)
            exp_s = np.exp(S_w) * mb
            P = exp_s / np.maximum(exp_s.sum(axis=1, keepdims=True), 1e-12)
            G_s = P.copy()
            G_s[np.arange(B), tb] -= 1.0
            G_s *= mb / float(B)

            g_w2 = np.einsum("bl,blh->h", G_s, H) + l2 * w2
            g_H = G_s[:, :, None] * w2[None, None, :]
            g_Z = g_H * (1.0 - H * H)
            g_W1 = np.einsum("bld,blh->dh", Xb, g_Z) + l2 * W1
            g_b1 = g_Z.sum(axis=(0, 1))

            step += 1
            for pi, (p, g) in enumerate(zip(params, (g_W1, g_b1, g_w2))):
                m_adam[pi] = b1_a * m_adam[pi] + (1.0 - b1_a) * g
                v_adam[pi] = b2_a * v_adam[pi] + (1.0 - b2_a) * (g * g)
                m_hat = m_adam[pi] / (1.0 - b1_a ** step)
                v_hat = v_adam[pi] / (1.0 - b2_a ** step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        acc = _eval(X_va, m_va, t_va)
        if acc > best_acc:
            best_acc = acc
            best_state = {
                "dim": int(dim),
                "hidden": int(hidden),
                "mlp_W1": W1.copy().tolist(),
                "mlp_b1": b1.copy().tolist(),
                "mlp_w2": w2.copy().tolist(),
                "mlp_b2": float(b2),
            }
    return best_state, best_acc


def _evaluate(samples, feat_key, w_dict, base_preds=None):
    by_b = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])  # n, top1, top8, resc, hurt, ex_n, ex_beaten
    preds = []
    lat_ms = []
    for i, s in enumerate(samples):
        t0 = time.perf_counter()
        sc = _score_np(s[feat_key], w_dict)
        order = np.argsort(-sc)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p1 = int(order[0])
        preds.append(p1)
        ti = s["t_idx"]
        hit1 = int(p1 == ti)
        hit8 = int(ti in order[:8])
        b = s["bucket"]
        for key in ("ALL", b):
            r = by_b[key]
            r[0] += 1
            r[1] += hit1
            r[2] += hit8
            if base_preds is not None:
                bh = int(base_preds[i] == ti)
                r[3] += int((not bh) and hit1)
                r[4] += int(bh and (not hit1))
            if s["exact"][ti] > 0.5:
                r[5] += 1
                if p1 != ti and s["exact"][p1] < 0.5:
                    r[6] += 1
    p95 = float(np.percentile(lat_ms, 95)) if lat_ms else 0.0
    return by_b, preds, p95


def _probe_case(label, raw_code, norm_code, cands, ai_items, rime_page, weights_map):
    mem = rerank.PersonalMemory()
    u_cands, meta = shadow_eval.build_raw_union(
        ai_items, rime_page, norm_code, True, "", mem, False, raw_code, count=8
    )
    _, _, f24 = shadow_eval.extract_shared_features(
        (), u_cands, ai_items, rime_page, raw_code, norm_code, True, "", mem, 0.0, meta, learning_on=False
    )
    ex, cr, es = [], [], []
    for w in u_cands:
        a, b, c = shadow_eval.candidate_match_features(w, raw_code, norm_code)
        ex.append(a); cr.append(b); es.append(c)
    X24 = np.asarray(f24, dtype=np.float32)
    X25 = np.concatenate([X24, np.asarray(ex, dtype=np.float32)[:, None]], axis=1)
    X27 = np.concatenate([X25, np.asarray(cr, dtype=np.float32)[:, None], np.asarray(es, dtype=np.float32)[:, None]], axis=1)
    print(f"\n[Case: {label}]")
    for name, X in (("Orig24", X24), ("A_24", X24), ("B_25", X25), ("C_27", X27)):
        sc = _score_np(X, weights_map[name])
        order = np.argsort(-sc)[:6]
        print(f"  {name:6s}: " + " | ".join(f"{u_cands[j]}({sc[j]:.2f})" for j in order))


def main():
    cache_data = pickle.loads(CACHE_PATH.read_bytes())
    ref_w = json.loads(ONLINE_WEIGHTS_PATH.read_text(encoding="utf-8"))
    samples, skipped = _build_dataset(cache_data)
    tr, va = _split_grouped(samples, seed=42, val_ratio=0.2)
    mined_recs, total_hn = _mine_hard_negs(tr, ref_w, max_hn=3)
    print(f"samples_in_pool={len(samples)} skipped_unrecalled={skipped} train={len(tr)} val={len(va)} mined_recs={mined_recs} total_hn={total_hn}")

    models = {}
    for name, fk in (("A_24", "X24"), ("B_25", "X25"), ("C_27", "X27")):
        Xtr, mtr, cwtr, ttr = _pad_samples(tr, fk, use_weights=True)
        Xva, mva, _, tva = _pad_samples(va, fk, use_weights=False)
        best_w, best_acc = _fit_mlp_weighted(Xtr, mtr, cwtr, ttr, Xva, mva, tva, seed=4)
        models[name] = best_w
        out_p = BENCH_DIR / f"mlp_abc_{name}.json"
        out_p.write_text(json.dumps(best_w), encoding="utf-8")
        print(f"trained {name}: val_top1={best_acc}/{len(va)} ({best_acc/len(va):.2%}) -> {out_p.name}")

    # Evaluate Orig24, A_24, B_25, C_27 on the exact same held-out val set
    res_orig, _, p95_o = _evaluate(va, "X24", ref_w)
    res_a, preds_a, p95_a = _evaluate(va, "X24", models["A_24"])
    res_b, _, p95_b = _evaluate(va, "X25", models["B_25"], base_preds=preds_a)
    res_c, _, p95_c = _evaluate(va, "X27", models["C_27"], base_preds=preds_a)

    for label, res, p95 in (("Orig24", res_orig, p95_o), ("A_24", res_a, p95_a), ("B_25", res_b, p95_b), ("C_27", res_c, p95_c)):
        print(f"\n=== {label} (score p95={p95:.4f} ms) ===")
        for bk in ("ALL", "single", "full", "abbr", "mix"):
            r = res[bk]
            if r[0] == 0: continue
            ex_rate = f"{r[6]}/{r[5]} ({r[6]/r[5]:.1%})" if r[5] else "0/0"
            delta = f" vsA=+{r[3]}/-{r[4]}" if label in ("B_25", "C_27") else ""
            print(f"  {bk:7s} n={r[0]:3d} top1={r[1]:3d} ({r[1]/r[0]:.1%}) top8={r[2]:3d}{delta} exact_beaten_by_comp={ex_rate}")

    wmap = {"Orig24": ref_w, "A_24": models["A_24"], "B_25": models["B_25"], "C_27": models["C_27"]}
    _probe_case(
        "xian (先/现 vs 现在/想)",
        "xian", "xian", [],
        [["现在", 0.35], ["先", 0.08], ["现", 0.04], ["想", 0.03]],
        ["先", "现", "显", "线", "县", "现在", "想", "像"],
        wmap,
    )
    _probe_case(
        "加到mlp里 -> ba",
        "ba", "ba", [],
        [["吧", 0.02437], ["把", 0.012], ["巴", 0.002]],
        ["把", "吧", "八", "爸", "巴", "罢", "霸", "半"],
        wmap,
    )


if __name__ == "__main__":
    main()
