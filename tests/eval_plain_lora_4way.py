# -*- coding: utf-8 -*-
"""Train Plain25 & Plain27 (uniform weight 1, no hard-negative mining) and evaluate
Orig24 / Plain24 / Plain25 / Plain27 with verified LoRA enabled on the exact same 400 real events.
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

import exp_mlp_exact_abc as e
import ime_worker
import learning
import native_predict as npred
from initial_index import InitialIndex
from input_methods.suixie import rerank, shadow_eval

BENCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "SuixieIME" / "bench"
SRC_CACHE = BENCH_DIR / "short_real_events_5way.pkl"
LORA_CACHE = BENCH_DIR / "short_real_events_lora_4way.pkl"
SETTINGS_FILE = ROOT / "settings.json"


def _train_plain_25_27():
    cache = pickle.loads(e.CACHE_PATH.read_bytes())
    samples, _ = e._build_dataset(cache)
    tr, va = e._split_grouped(samples, seed=42, val_ratio=0.2)
    out = {}
    for name, fk in (("Plain25", "X25"), ("Plain27", "X27")):
        Xtr, mtr, cwtr, ttr = e._pad_samples(tr, fk, use_weights=False)
        Xva, mva, _, tva = e._pad_samples(va, fk, use_weights=False)
        w, acc = e._fit_mlp_weighted(Xtr, mtr, cwtr, ttr, Xva, mva, tva, seed=4)
        out_p = BENCH_DIR / f"mlp_plain_{name}.json"
        out_p.write_text(json.dumps(w), encoding="utf-8")
        print(f"trained {name}: val_top1={acc}/{len(va)} ({acc/len(va):.2%}) -> {out_p.name}")
        out[name] = w
    return out


def _build_lora_cache():
    opts = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    model_id = int(opts.get("model", 2))
    lora_on = int(bool(opts.get("lora", 0)))
    adapter_path = learning.model_for(model_id)
    print(f"settings: model={model_id} lora={lora_on} adapter_exists={adapter_path.exists()} path={adapter_path}")

    src = pickle.loads(SRC_CACHE.read_bytes())
    t0 = time.perf_counter()
    pred = npred.Predictor(model_id)
    idx = InitialIndex(pred)
    opening_dist = ime_worker.opening_distribution(pred, {"model": model_id, "mode": 2, "count": 8, "lora": lora_on})
    print(f"loaded 2B+LoRA in {time.perf_counter() - t0:.2f}s | pred.adapter_key={getattr(pred, 'adapter_key', None)}")

    dist_cache = {"": opening_dist}

    def _get_dist(ctx):
        if ctx not in dist_cache:
            pred.capture_distribution = True
            pred.predict(ctx)
            w_arr, tot = pred.distribution
            dist_cache[ctx] = (w_arr.copy(), float(tot))
        return dist_cache[ctx]

    def _ai_items(ctx, nc):
        dist = _get_dist(ctx)
        if dist is None:
            return []
        try:
            hits = idx.spelling(nc, *dist, 8, 2)
            return [[w, float(p)] for w, p in hits] if hits else []
        except Exception:
            return []

    diag_new = []
    for d in src["diag"]:
        diag_new.append({**d, "ai": _ai_items(d["ctx"], d["nc"])})
    ev_new = []
    for rec in src["events"]:
        ev_new.append({**rec, "ai": _ai_items(rec["ctx"], rec["nc"])})

    payload = {
        "model": model_id,
        "lora": lora_on,
        "adapter_key": str(getattr(pred, "adapter_key", None)),
        "diag": diag_new,
        "events": ev_new,
    }
    LORA_CACHE.write_bytes(pickle.dumps(payload))
    print(f"saved LoRA cache -> {LORA_CACHE.name} (unique_ctx={len(dist_cache)})")
    return payload


def _score_np(X, w_dict):
    W1 = np.array(w_dict["mlp_W1"], dtype=np.float32)
    b1 = np.array(w_dict["mlp_b1"], dtype=np.float32)
    w2 = np.array(w_dict["mlp_w2"], dtype=np.float32)
    b2 = float(w_dict["mlp_b2"])
    return np.tanh(X @ W1 + b1) @ w2 + b2


def _classify(raw_code, nc, tgt, scenario):
    if len(nc) == 1:
        return "single_init"
    if scenario == "abbrev":
        return "abbr"
    if scenario == "mixed_py":
        return "mixed"
    ex, cr, _ = shadow_eval.candidate_match_features(tgt, raw_code, nc)
    n_syl = len((raw_code or "").replace("'", " ").split())
    if ex > 0.5 and n_syl == 1:
        return "single_syl_full"
    if ex < 0.5 and cr >= 0.0:
        return "prefix_early_comp"
    return "full_multi"


def _eval_4way(payload):
    w_map = {
        "Orig24": json.loads((BENCH_DIR / "ranker_weights_frozen_453.json").read_text(encoding="utf-8")),
        "Plain24": json.loads((BENCH_DIR / "mlp_abc_Plain_24.json").read_text(encoding="utf-8")),
        "Plain25": json.loads((BENCH_DIR / "mlp_plain_Plain25.json").read_text(encoding="utf-8")),
        "Plain27": json.loads((BENCH_DIR / "mlp_plain_Plain27.json").read_text(encoding="utf-8")),
    }
    mem = rerank.PersonalMemory()

    def _run_one(rec):
        nc = rec["nc"]
        raw_code = rec["raw_code"]
        rp = rec["rime"]
        ai = rec["ai"]
        syl = bool(rp and len(rp[0]) == 1 and nc in rerank._char_pinyins().get(rp[0], ()))
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, nc, syl, rec["ctx"], mem, False, raw_code, count=8)
        if not u_cands:
            return None
        _, _, f24 = shadow_eval.extract_shared_features(
            (), u_cands, ai, rp, raw_code, nc, syl, rec["ctx"], mem, 0.0, meta, learning_on=False
        )
        ex, cr, es = [], [], []
        for w in u_cands:
            a, b, c = shadow_eval.candidate_match_features(w, raw_code, nc)
            ex.append(a); cr.append(b); es.append(c)
        X24 = np.asarray(f24, dtype=np.float32)
        X25 = np.concatenate([X24, np.asarray(ex, dtype=np.float32)[:, None]], axis=1)
        X27 = np.concatenate([X25, np.asarray(cr, dtype=np.float32)[:, None], np.asarray(es, dtype=np.float32)[:, None]], axis=1)
        orders = {}
        for name, X in (("Orig24", X24), ("Plain24", X24), ("Plain25", X25), ("Plain27", X27)):
            sc = _score_np(X, w_map[name])
            orders[name] = np.argsort(-sc)
        return u_cands, np.asarray(ex, dtype=np.float32), orders

    print(f"\n=== DIAGNOSTIC CASES (LoRA adapter_key={payload['adapter_key']}) ===")
    for d in payload["diag"]:
        print(f"\n[{d['label']}] ai_top5=" + ", ".join(f"{w}({p:.3%})" for w, p in d["ai"][:5]))
        res = _run_one({"nc": d["nc"], "raw_code": d["pre"] or d["nc"], "rime": d["rime"], "ai": d["ai"], "ctx": d["ctx"]})
        if not res:
            continue
        u_cands, _, orders = res
        for name in ("Orig24", "Plain24", "Plain25", "Plain27"):
            print(f"  {name:7s}: " + " | ".join(u_cands[j] for j in orders[name][:8]))

    stats = {name: defaultdict(lambda: [0, 0, 0, 0, 0, 0]) for name in w_map}  # n, pool, top1, top8, ex_n, ex_beaten
    preds = {name: [] for name in w_map}
    for rec in payload["events"]:
        bk = _classify(rec["raw_code"], rec["nc"], rec["target"], rec["scenario"])
        tgt = rec["target"]
        t_ex, _, _ = shadow_eval.candidate_match_features(tgt, rec["raw_code"], rec["nc"])
        res = _run_one(rec)
        if res is None:
            for name in w_map:
                preds[name].append(False)
                for k in ("ALL", bk):
                    stats[name][k][0] += 1
                    if t_ex > 0.5: stats[name][k][4] += 1
            continue
        u_cands, ex_arr, orders = res
        in_pool = tgt in u_cands
        ti = u_cands.index(tgt) if in_pool else -1
        for name in w_map:
            oi = orders[name]
            p1 = int(oi[0])
            h1 = bool(in_pool and p1 == ti)
            h8 = bool(in_pool and ti in oi[:8])
            preds[name].append(h1)
            for k in ("ALL", bk):
                s = stats[name][k]
                s[0] += 1; s[1] += int(in_pool); s[2] += int(h1); s[3] += int(h8)
                if t_ex > 0.5:
                    s[4] += 1
                    if (not h1) and ex_arr[p1] < 0.5:
                        s[5] += 1

    print("\n=== 4-WAY PLAIN EVAL WITH LORA (N=400, no HN weights) ===")
    for name in ("Orig24", "Plain24", "Plain25", "Plain27"):
        print(f"\n[{name}]")
        for bk in ("ALL", "single_syl_full", "prefix_early_comp", "single_init", "abbr", "mixed", "full_multi"):
            s = stats[name][bk]
            if s[0] == 0: continue
            ex_s = f"{s[5]}/{s[4]} ({s[5]/s[4]:.1%})" if s[4] else "0/0"
            print(f"  {bk:18s} n={s[0]:3d} pool={s[1]:3d}({s[1]/s[0]:.1%}) top1={s[2]:3d}({s[2]/s[0]:.2%}) top8={s[3]:3d} ex_beaten={ex_s}")

    print("\n=== HEAD-TO-HEAD TOP1 DELTAS (LoRA ON) ===")
    for a, b in (("Orig24", "Plain24"), ("Orig24", "Plain25"), ("Orig24", "Plain27"), ("Plain24", "Plain25"), ("Plain25", "Plain27"), ("Plain24", "Plain27")):
        resc = sum(1 for x, y in zip(preds[a], preds[b]) if (not x) and y)
        hurt = sum(1 for x, y in zip(preds[a], preds[b]) if x and (not y))
        print(f"  {a:7s} -> {b:7s}: +{resc} / -{hurt} (net {resc - hurt:+d})")


if __name__ == "__main__":
    if "--eval-only" not in sys.argv:
        _train_plain_25_27()
        data = _build_lora_cache()
    else:
        data = pickle.loads(LORA_CACHE.read_bytes())
    _eval_4way(data)
