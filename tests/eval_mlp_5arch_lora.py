# -*- coding: utf-8 -*-
"""5-architecture MLP comparison (25-dim = orig 24 + exact_match, Tanh) using
REAL 32-bit PIME Rime replay + verified 2B + personal LoRA (Codex 2026-12-20 17:48).

Architectures (all Tanh hidden layers, scalar output):
  A: 25 -> 24 -> 1       (649 params)
  B: 25 -> 32 -> 1       (865 params)
  C: 25 -> 24 -> 8 -> 1  (833 params)
  D: 25 -> 16 -> 8 -> 1  (561 params)
  E: 25 -> 32 -> 16 -> 1 (1377 params)
Baseline: frozen live Orig24 (24 -> 24 -> 1) snapshot.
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
for _p in (str(ROOT), str(PLUGIN_ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ime_worker
import learning
import native_predict as npred
from initial_index import InitialIndex
from input_methods.suixie import incremental_decode, rerank, shadow_eval

BENCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "SuixieIME" / "bench"
REPLAY_FILE = BENCH_DIR / "real_rime_replay_1748.json"
SNAP_WEIGHTS = BENCH_DIR / "ranker_weights_snap_1748.json"
CACHE_PKL = BENCH_DIR / "mlp_5arch_cache_1748.pkl"
SETTINGS_FILE = ROOT / "settings.json"

ARCHS = {
    "A": (25, 24),
    "B": (25, 32),
    "C": (25, 24, 8),
    "D": (25, 16, 8),
    "E": (25, 32, 16),
}
SEEDS = (4, 14, 24)


def _param_count(dims):
    total = 0
    for i in range(len(dims) - 1):
        total += dims[i] * dims[i + 1] + dims[i + 1]
    return total + dims[-1] + 1


def _init_mlp(dims, seed):
    rng = np.random.default_rng(seed)
    ws, bs = [], []
    for i in range(len(dims) - 1):
        d_in, d_out = dims[i], dims[i + 1]
        ws.append((rng.standard_normal((d_in, d_out)).astype(np.float32) * np.sqrt(2.0 / (d_in + d_out))))
        bs.append(np.zeros(d_out, dtype=np.float32))
    w_out = (rng.standard_normal(dims[-1]).astype(np.float32) * np.sqrt(1.0 / dims[-1]))
    b_out = np.float32(0.0)
    return ws, bs, w_out, b_out


def _forward_mlp(X, ws, bs, w_out, b_out):
    h = X
    for W, b in zip(ws, bs):
        h = np.tanh(h @ W + b)
    return h @ w_out + b_out


def _fit_mlp(X_tr, m_tr, t_tr, dims, seed=4, epochs=30, batch_size=32, lr=0.025, l2=1e-4):
    ws, bs, w_out, b_out = _init_mlp(dims, seed)
    rng = np.random.default_rng(seed)
    n = X_tr.shape[0]
    params = list(ws) + list(bs) + [w_out]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8
    step = 0
    idx_all = np.arange(n)
    n_layers = len(ws)
    for _ in range(epochs):
        rng.shuffle(idx_all)
        for st in range(0, n, batch_size):
            bi = idx_all[st : st + batch_size]
            Xb, mb, tb = X_tr[bi], m_tr[bi], t_tr[bi]
            nb = len(bi)
            # Forward saving activations
            acts = [Xb]
            h = Xb
            for W, b in zip(ws, bs):
                h = np.tanh(h @ W + b)
                acts.append(h)
            logits = np.where(mb > 0.5, h @ w_out + b_out, -1e9)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits) * mb
            probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            dlog = probs
            dlog[np.arange(nb), tb] -= 1.0
            dlog /= max(nb, 1)
            # Backward
            dw_out = np.einsum("nc,nch->h", dlog, acts[-1]) + l2 * w_out
            dH = np.einsum("nc,h->nch", dlog, w_out)
            gws = [None] * n_layers
            gbs = [None] * n_layers
            for li in range(n_layers - 1, -1, -1):
                H_cur = acts[li + 1]
                dZ = dH * (1.0 - H_cur * H_cur)
                gws[li] = np.einsum("nci,ncj->ij", acts[li], dZ) + l2 * ws[li]
                gbs[li] = dZ.sum(axis=(0, 1))
                if li > 0:
                    dH = dZ @ ws[li].T
            grads = gws + gbs + [dw_out]
            step += 1
            for p, g, ma, va in zip(params, grads, m_adam, v_adam):
                ma[:] = b1_a * ma + (1.0 - b1_a) * g
                va[:] = b2_a * va + (1.0 - b2_a) * (g * g)
                mhat = ma / (1.0 - b1_a ** step)
                vhat = va / (1.0 - b2_a ** step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)
    return {
        "dims": list(dims),
        "ws": [W.tolist() for W in ws],
        "bs": [b.tolist() for b in bs],
        "w_out": w_out.tolist(),
        "b_out": float(b_out),
    }


def _score_model(X, model_dict):
    if "mlp_W1" in model_dict:
        W1 = np.array(model_dict["mlp_W1"], dtype=np.float32)
        b1 = np.array(model_dict["mlp_b1"], dtype=np.float32)
        w2 = np.array(model_dict["mlp_w2"], dtype=np.float32)
        b2 = float(model_dict["mlp_b2"])
        return np.tanh(X @ W1 + b1) @ w2 + b2
    ws = [np.array(W, dtype=np.float32) for W in model_dict["ws"]]
    bs = [np.array(b, dtype=np.float32) for b in model_dict["bs"]]
    w_out = np.array(model_dict["w_out"], dtype=np.float32)
    b_out = float(model_dict["b_out"])
    return _forward_mlp(X, ws, bs, w_out, b_out)


def _pad(sub, fk):
    mc = max(len(s["cands"]) for s in sub)
    d = sub[0][fk].shape[1]
    X = np.zeros((len(sub), mc, d), dtype=np.float32)
    m = np.zeros((len(sub), mc), dtype=np.float32)
    t = np.zeros(len(sub), dtype=np.int64)
    for i, s in enumerate(sub):
        n = len(s["cands"])
        X[i, :n] = s[fk]
        m[i, :n] = 1.0
        t[i] = s["t_idx"]
    return X, m, t


def _bucket(nc, rc, scen, t_ex):
    if len(nc) == 1:
        return "single_init"
    if scen == "abbrev":
        return "abbr"
    if scen == "mixed_py":
        return "mixed"
    n_syl = len((rc or "").replace("'", " ").split())
    if t_ex > 0.5 and n_syl == 1:
        return "single_syl"
    if t_ex > 0.5 and n_syl == 2:
        return "full_2syl"
    return "full_other"


def _eval_subset(subset, fk, model_dict):
    top1 = top8 = recall = 0
    ex_denom = ex_longer = ex_nonex = 0
    comp_denom = comp_top1 = 0
    by_b = defaultdict(lambda: [0, 0])
    hits = []
    for s in subset:
        t_ex, t_cr, _ = shadow_eval.candidate_match_features(s["target"], s["rime_preedit"], s["nc"])
        bk = _bucket(s["nc"], s["rime_preedit"], s["scenario"], t_ex)
        by_b[bk][1] += 1
        if s["in_pool"]:
            recall += 1
        if not s["cands"]:
            hits.append(False)
            continue
        sc = _score_model(s[fk], model_dict)
        order = np.argsort(-sc)
        p = int(order[0])
        top8_w = [s["cands"][i] for i in order[:8]]
        ok = (s["cands"][p] == s["target"])
        hits.append(ok)
        if ok:
            top1 += 1
            by_b[bk][0] += 1
        if s["target"] in top8_w:
            top8 += 1
        if t_ex > 0.5:
            ex_denom += 1
            if s["extras"][p, 0] < 0.5:
                ex_nonex += 1
                if s["extras"][p, 1] >= 0.0 and len(s["cands"][p]) > len(s["target"]):
                    ex_longer += 1
        elif t_cr >= 0.0:
            comp_denom += 1
            if ok:
                comp_top1 += 1
    return {
        "n": len(subset), "recall": recall, "top1": top1, "top8": top8,
        "ex_denom": ex_denom, "ex_longer": ex_longer, "ex_nonex": ex_nonex,
        "comp_denom": comp_denom, "comp_top1": comp_top1,
        "buckets": dict(by_b), "hits": hits,
    }


def _build_cache():
    replay = json.loads(REPLAY_FILE.read_text(encoding="utf-8"))
    events = replay["events"]
    opts = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    model_id = int(opts.get("model", 2))
    lora_on = int(bool(opts.get("lora", 0)))
    expected = learning.model_for(model_id)

    t0 = time.perf_counter()
    pred = npred.Predictor(model_id)
    idx = InitialIndex(pred)
    opening_dist = ime_worker.opening_distribution(pred, {"model": model_id, "mode": 2, "count": 8, "lora": lora_on})
    ak = getattr(pred, "adapter_key", None)
    print(f"Loaded model={model_id} lora={lora_on} in {time.perf_counter()-t0:.2f}s | pred.adapter_key={ak}")
    assert ak is not None and Path(ak[0]).resolve() == expected.resolve(), f"LoRA mismatch: {ak} vs {expected}"

    dist_cache = {"": opening_dist}
    ai_cache = {}

    def _get_dist(ctx):
        if ctx not in dist_cache:
            pred.capture_distribution = True
            pred.predict(ctx)
            w_arr, tot = pred.distribution
            dist_cache[ctx] = (w_arr.copy(), float(tot))
        return dist_cache[ctx]

    def _get_ai(ctx, nc):
        key = (ctx, nc)
        if key not in ai_cache:
            dist = _get_dist(ctx)
            if dist is None:
                ai_cache[key] = []
            else:
                try:
                    hits = idx.spelling(nc, *dist, 8, 2)
                    ai_cache[key] = [[w, float(p)] for w, p in hits] if hits else []
                except Exception:
                    ai_cache[key] = []
        return ai_cache[key]

    mem = rerank.PersonalMemory()
    records = []
    t1 = time.perf_counter()
    for it in events:
        nc = it["nc"]
        rp = list(it["rime_page"])
        pre = it["rime_preedit"]
        ai = _get_ai(it["ctx"], nc)
        syl = bool(rp and len(rp[0]) == 1 and nc in rerank._char_pinyins().get(rp[0], ()))
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, nc, syl, it["ctx"], mem, False, pre, count=8)
        in_pool = it["target"] in u_cands
        rec = {
            **it, "ai": ai, "syl": syl, "cands": u_cands, "in_pool": in_pool,
            "t_idx": u_cands.index(it["target"]) if in_pool else -1,
        }
        if u_cands:
            _, _, f24 = shadow_eval.extract_shared_features(
                (), u_cands, ai, rp, pre, nc, syl, it["ctx"], mem, 0.0, meta, learning_on=False
            )
            X24 = np.array(f24, dtype=np.float32)
            extras = np.array([shadow_eval.candidate_match_features(w, pre, nc) for w in u_cands], dtype=np.float32)
            rec["X24"] = X24
            rec["X25"] = np.hstack([X24, extras[:, :1]])
            rec["extras"] = extras
        records.append(rec)
    print(f"Real Rime + LoRA cache built in {time.perf_counter()-t1:.2f}s (records={len(records)}, unique_ctx={len(dist_cache)})")

    # Build diagnostic cases using real 2B + LoRA probs
    diags = {}
    for name, ctx, pre, nc, rp in [
        ("di_yi", "ok啊，马上也是发现问题了，", "di yi", "diyi", ["第一", "敌意", "地衣", "地", "第", "弟", "底"]),
        ("xian", "是", "xian", "xian", ["先", "现", "线", "显", "险", "仙", "咸"]),
        ("wenj", "", "wen j", "wenj", ["文件", "温江", "稳健", "文具"]),
        ("wenji", "", "wen ji", "wenji", ["文件", "文集", "问及", "温籍"]),
        ("wenjia", "", "wen jia", "wenjia", ["文件夹", "文件", "温家", "文家"]),
        ("wenjian", "", "wen jian", "wenjian", ["文件", "文件夹", "稳健", "文建"]),
        ("shuoyx", "详细", "shuo y x", "shuoyx", ["说一下", "说一些", "说有雪", "说要"]),
        ("ba_mlp", "加到mlp里", "ba", "ba", ["把", "吧", "巴", "八", "拔"]),
    ]:
        ai = _get_ai(ctx, nc)
        syl = bool(rp and len(rp[0]) == 1 and nc in rerank._char_pinyins().get(rp[0], ()))
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, nc, syl, ctx, mem, False, pre, count=8)
        _, _, f24 = shadow_eval.extract_shared_features(
            (), u_cands, ai, rp, pre, nc, syl, ctx, mem, 0.0, meta, learning_on=False
        )
        X24 = np.array(f24, dtype=np.float32)
        extras = np.array([shadow_eval.candidate_match_features(w, pre, nc) for w in u_cands], dtype=np.float32)
        diags[name] = {"ai": ai[:4], "cands": u_cands, "X24": X24, "X25": np.hstack([X24, extras[:, :1]]), "pre": pre, "nc": nc}

    pred.close()
    payload = {"adapter_key": ak, "orig_sha": replay["orig_sha"], "raw_n": replay["raw_n"], "dropped": replay["dropped"], "records": records, "diags": diags}
    CACHE_PKL.write_bytes(pickle.dumps(payload))
    return payload


def main():
    if "--eval-only" in sys.argv and CACHE_PKL.exists():
        payload = pickle.loads(CACHE_PKL.read_bytes())
    else:
        payload = _build_cache()

    orig_w = json.loads(SNAP_WEIGHTS.read_text(encoding="utf-8"))
    recs = payload["records"]
    print(f"\nDataset: raw={payload['raw_n']} kept={len(recs)} dropped={payload['dropped']} adapter={payload['adapter_key']}")

    # Chronological split: earliest 80% = dev (60% train / 20% val), latest 20% = untouched holdout
    n = len(recs)
    cut_hold = int(n * 0.8)
    cut_val = int(cut_hold * 0.75)
    dev_tr_all = recs[:cut_val]
    dev_va_all = recs[cut_val:cut_hold]
    holdout = recs[cut_hold:]
    full_tr_all = recs[:cut_hold]

    dev_tr = [r for r in dev_tr_all if r["in_pool"]]
    full_tr = [r for r in full_tr_all if r["in_pool"]]
    print(f"Split: dev_tr={len(dev_tr_all)} (in_pool={len(dev_tr)}) | dev_va={len(dev_va_all)} | holdout={len(holdout)} (in_pool={sum(1 for r in holdout if r['in_pool'])})")

    # Baseline Orig24 on holdout
    r_orig = _eval_subset(holdout, "X24", orig_w)
    print(f"\nOrig24 (snap {payload['orig_sha'][:12]}): Recall={r_orig['recall']}/{r_orig['n']} ({r_orig['recall']/r_orig['n']:.1%}) | Top1={r_orig['top1']}/{r_orig['n']} ({r_orig['top1']/r_orig['n']:.2%}) | Top8={r_orig['top8']}/{r_orig['n']} | ex_longer={r_orig['ex_longer']}/{r_orig['ex_denom']} | ex_nonex={r_orig['ex_nonex']}/{r_orig['ex_denom']} | early_comp={r_orig['comp_top1']}/{r_orig['comp_denom']}")
    print("  Orig24 buckets:", " | ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(r_orig["buckets"].items())))

    # Train A..E across 3 fixed seeds on full_tr (80%) and report mean/min/max on holdout + dev_va
    Xdt, mdt, tdt = _pad(dev_tr, "X25")
    Xft, mft, tft = _pad(full_tr, "X25")
    summary = {}
    print("\n=== 5-Arch Comparison (25-dim, Tanh, 3 seeds: 4, 14, 24) ===")
    print(f"{'Arch':4s} {'Shape':14s} {'Params':>6s} | {'Val mean':>9s} | {'Hold mean':>10s} {'[min..max]':>11s} | {'vs Orig':>10s} | {'vs A':>8s} | {'ex_lng':>6s} {'ex_ne':>6s}")
    a_hold_hits_by_seed = {}
    saved_models = {}
    for name, dims in ARCHS.items():
        val_scores = []
        hold_scores = []
        hold_res = []
        for sd in SEEDS:
            md_dev = _fit_mlp(Xdt, mdt, tdt, dims, seed=sd, epochs=30)
            rv = _eval_subset(dev_va_all, "X25", md_dev)
            val_scores.append(rv["top1"])

            md_full = _fit_mlp(Xft, mft, tft, dims, seed=sd, epochs=30)
            rh = _eval_subset(holdout, "X25", md_full)
            hold_scores.append(rh["top1"])
            hold_res.append(rh)
            if name == "A":
                a_hold_hits_by_seed[sd] = rh["hits"]
            (BENCH_DIR / f"mlp_5arch_{name}_s{sd}.json").write_text(json.dumps(md_full), encoding="utf-8")
            if sd == SEEDS[0]:
                saved_models[name] = md_full

        v_mean = sum(val_scores) / len(val_scores)
        h_mean = sum(hold_scores) / len(hold_scores)
        # Delta vs Orig24 and vs A on seed=4 (and mean delta)
        d_orig = [sum(1 for a, b in zip(r_orig["hits"], rh["hits"]) if not a and b) - sum(1 for a, b in zip(r_orig["hits"], rh["hits"]) if a and not b) for rh in hold_res]
        d_a = [sum(1 for a, b in zip(a_hold_hits_by_seed[sd], rh["hits"]) if not a and b) - sum(1 for a, b in zip(a_hold_hits_by_seed[sd], rh["hits"]) if a and not b) for sd, rh in zip(SEEDS, hold_res)]
        ex_l = sum(rh["ex_longer"] for rh in hold_res) / len(hold_res)
        ex_n = sum(rh["ex_nonex"] for rh in hold_res) / len(hold_res)
        shape = "->".join(str(x) for x in dims) + "->1"
        print(f"{name:4s} {shape:14s} {_param_count(dims):6d} | {v_mean:5.2f}/{len(dev_va_all):<3d} | {h_mean:5.2f}/{len(holdout):<3d} [{min(hold_scores):2d}..{max(hold_scores):2d}] | {sum(d_orig)/3:+6.2f}     | {sum(d_a)/3:+5.2f}   | {ex_l:5.2f}  {ex_n:5.2f}")
        summary[name] = {"dims": dims, "params": _param_count(dims), "val_scores": val_scores, "hold_scores": hold_scores, "res_s4": hold_res[0]}

    # Bucket table for seed=4
    print("\n=== Holdout Buckets (seed=4) ===")
    for name in ("A", "B", "C", "D", "E"):
        rh = summary[name]["res_s4"]
        bstr = " | ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(rh["buckets"].items()))
        print(f"  {name}: Top1={rh['top1']}/{rh['n']} ({rh['top1']/rh['n']:.2%}) Top8={rh['top8']}/{rh['n']} | {bstr}")

    # Diagnostics (seed=4)
    print("\n=== Diagnostics (LoRA ON, seed=4, no personal memory) ===")
    for dname, d in payload["diags"].items():
        print(f"  [{dname}] ({d['pre']}) ai_top3={[(w, round(p*100, 4)) for w, p in d['ai'][:3]]}")
        o_sc = _score_model(d["X24"], orig_w)
        print(f"    Orig24: {[d['cands'][i] for i in np.argsort(-o_sc)[:3]]}")
        for aname in ("A", "B", "C", "D", "E"):
            sc = _score_model(d["X25"], saved_models[aname])
            top3 = [d["cands"][i] for i in np.argsort(-sc)[:3]]
            if dname == "shuoyx":
                print(f"    {aname:6s}: {top3}  (4-syl direct_pick disabled={not incremental_decode.is_direct_first_token_code(d['nc'], d['pre'])})")
            else:
                print(f"    {aname:6s}: {top3}")


if __name__ == "__main__":
    main()
