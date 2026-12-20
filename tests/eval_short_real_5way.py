# -*- coding: utf-8 -*-
"""Real 2B + 32-bit Rime 5-way evaluation of Orig24 / Plain24 / A_24 / B_25 / C_27 on short pinyin.

1. Evaluates diagnostic cases ('加到mlp里 -> ba', '里 -> ba', '是 -> xian') with real 2B probs.
2. Evaluates real user selections from E:/AI/local/shadow_events.jsonl (excluding undos/eng/empty).
   Runs real 2B + real Rime ONCE, caches to %LOCALAPPDATA%/SuixieIME/bench/short_real_events_5way.pkl,
   then scores all 5 weight sets identically on the exact same pool.
   Does NOT print private user context text; only prints aggregate metrics and the 2 public diagnostic cases.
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

import native_predict as npred
from initial_index import InitialIndex
from input_methods.suixie import rerank, rime_engine, shadow_eval

BENCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "SuixieIME" / "bench"
CACHE_OUT = BENCH_DIR / "short_real_events_5way.pkl"
SHADOW_EVENTS = ROOT / "shadow_events.jsonl"
TARGET_CODES = {"xian", "ba", "shi", "de", "wo", "hai", "xiang"}


def _load_weights():
    return {
        "Orig24": json.loads((BENCH_DIR / "ranker_weights_frozen_453.json").read_text(encoding="utf-8")),
        "Plain24": json.loads((BENCH_DIR / "mlp_abc_Plain_24.json").read_text(encoding="utf-8")),
        "A_24": json.loads((BENCH_DIR / "mlp_abc_A_24.json").read_text(encoding="utf-8")),
        "B_25": json.loads((BENCH_DIR / "mlp_abc_B_25.json").read_text(encoding="utf-8")),
        "C_27": json.loads((BENCH_DIR / "mlp_abc_C_27.json").read_text(encoding="utf-8")),
    }


def _score_np(X, w_dict):
    W1 = np.array(w_dict["mlp_W1"], dtype=np.float32)
    b1 = np.array(w_dict["mlp_b1"], dtype=np.float32)
    w2 = np.array(w_dict["mlp_w2"], dtype=np.float32)
    b2 = float(w_dict["mlp_b2"])
    return np.tanh(X @ W1 + b1) @ w2 + b2


def _classify_short(raw_code, norm_code, target, scenario):
    if len(norm_code) == 1:
        return "single_init"
    if scenario == "abbrev":
        return "abbr"
    if scenario == "mixed_py":
        return "mixed"
    ex, cr, es = shadow_eval.candidate_match_features(target, raw_code, norm_code)
    # Single syllable full pinyin vs incomplete prefix vs multi-syllable full pinyin
    n_syl = len((raw_code or "").replace("'", " ").split())
    if ex > 0.5 and n_syl == 1:
        return "single_syl_full"
    if ex < 0.5 and cr >= 0.0:
        return "prefix_early_comp"
    return "full_multi"


def _build_cache(max_events=400):
    raw_lines = [json.loads(l) for l in SHADOW_EVENTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    replaced = {e.get("replaces_event_id") for e in raw_lines if e.get("replaces_event_id")}
    # Filter valid real Chinese selection events (no undo, no replaced, no empty, no eng)
    valid = []
    for e in raw_lines:
        if e.get("is_undo") or e.get("event_id") in replaced:
            continue
        if e.get("scenario") == "eng":
            continue
        nc = (e.get("norm_code") or "").lower().replace(" ", "").replace("'", "")
        tgt = (e.get("target") or "").lstrip()
        if not nc or not tgt or not (nc.isascii() and nc.isalpha()):
            continue
        if len(nc) > 8:
            continue
        valid.append(e)

    # Prioritize target short codes first, then most recent
    prio = [e for e in valid if (e.get("norm_code") or "").lower() in TARGET_CODES]
    rest = [e for e in valid if (e.get("norm_code") or "").lower() not in TARGET_CODES]
    selected = (prio + list(reversed(rest)))[:max_events]
    print(f"shadow_valid={len(valid)} prio_target_codes={len(prio)} selected={len(selected)}")

    t0 = time.perf_counter()
    pred = npred.Predictor(2)
    idx = InitialIndex(pred)
    rime = rime_engine.session(ephemeral=True)
    print(f"loaded 2B + Rime in {time.perf_counter() - t0:.2f}s")

    import ime_worker
    opening_dist = ime_worker.opening_distribution(pred, {"mode": 2, "count": 8})
    dist_cache = {"": opening_dist}
    rime_cache = {}

    def _get_dist(ctx):
        if ctx not in dist_cache:
            pred.capture_distribution = True
            pred.predict(ctx)
            w_arr, tot = pred.distribution
            dist_cache[ctx] = (w_arr.copy(), float(tot))
        return dist_cache[ctx]

    def _get_rime(nc):
        if nc not in rime_cache:
            rime.step("clear")
            pre = ""
            words = []
            for ch in nc:
                _, pre, words = rime.step(ord(ch), 2, 8, False)
            rime_cache[nc] = (pre, list(words or ()))
        return rime_cache[nc]

    def _ai_items(ctx, nc):
        dist = _get_dist(ctx)
        if dist is None:
            return []
        try:
            hits = idx.spelling(nc, *dist, 8, 2)
            return [[w, float(p)] for w, p in hits] if hits else []
        except Exception:
            return []

    diag_defs = [
        ("加到mlp里 -> ba", "加到mlp里", "ba"),
        ("里 -> ba", "里", "ba"),
        ("是 -> xian", "是", "xian"),
    ]
    diag_records = []
    for label, ctx, nc in diag_defs:
        pre, rp = _get_rime(nc)
        ai = _ai_items(ctx, nc)
        diag_records.append({"label": label, "ctx": ctx, "nc": nc, "pre": pre, "rime": rp, "ai": ai})

    ev_records = []
    for e in selected:
        nc = (e.get("norm_code") or "").lower().replace(" ", "").replace("'", "")
        ctx = e.get("ctx_tail") or ""
        tgt = (e.get("target") or "").lstrip()
        pre, rp = _get_rime(nc)
        ai = _ai_items(ctx, nc)
        ev_records.append({
            "nc": nc,
            "raw_code": pre or e.get("code") or nc,
            "ctx": ctx,
            "target": tgt,
            "scenario": e.get("scenario") or "",
            "rime": rp,
            "ai": ai,
        })

    try:
        rime.close()
    except Exception:
        pass

    payload = {"diag": diag_records, "events": ev_records}
    CACHE_OUT.write_bytes(pickle.dumps(payload))
    print(f"cached -> {CACHE_OUT} (unique_ctx={len(dist_cache)}, unique_nc={len(rime_cache)})")
    return payload


def _eval_one_record(rec, mem, w_map):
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
    for name, X in (("Orig24", X24), ("Plain24", X24), ("A_24", X24), ("B_25", X25), ("C_27", X27)):
        sc = _score_np(X, w_map[name])
        orders[name] = (np.argsort(-sc), sc)
    return u_cands, np.asarray(ex, dtype=np.float32), orders


def _run_eval(payload):
    w_map = _load_weights()
    mem = rerank.PersonalMemory()

    print("\n=== DIAGNOSTIC CASES (real 2B probs, no personal memory) ===")
    for d in payload["diag"]:
        ai_map = {w.lstrip(): p for w, p in d["ai"]}
        print(f"\n[{d['label']}] ai_top5=" + ", ".join(f"{w}({p:.3%})" for w, p in d["ai"][:5]))
        res = _eval_one_record({"nc": d["nc"], "raw_code": d["pre"] or d["nc"], "rime": d["rime"], "ai": d["ai"], "ctx": d["ctx"]}, mem, w_map)
        if not res:
            print("  (empty union)")
            continue
        u_cands, ex_arr, orders = res
        for name in ("Orig24", "Plain24", "A_24", "B_25", "C_27"):
            ord_idx, sc = orders[name]
            top8 = [f"{u_cands[j]}" for j in ord_idx[:8]]
            print(f"  {name:7s}: " + " | ".join(top8))

    # Full 5-way short-pinyin evaluation
    stats = {name: defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0]) for name in w_map}
    # [n, recalled, top1, top8, ex_n, ex_beaten, early_comp_top1]
    preds = {name: [] for name in w_map}
    meta_list = []

    for rec in payload["events"]:
        bucket = _classify_short(rec["raw_code"], rec["nc"], rec["target"], rec["scenario"])
        res = _eval_one_record(rec, mem, w_map)
        tgt = rec["target"]
        t_ex, _, _ = shadow_eval.candidate_match_features(tgt, rec["raw_code"], rec["nc"])
        is_early = (t_ex < 0.5)
        if res is None:
            meta_list.append((bucket, False, t_ex > 0.5, is_early))
            for name in w_map:
                preds[name].append(False)
                for key in ("ALL", bucket):
                    stats[name][key][0] += 1
                    if t_ex > 0.5:
                        stats[name][key][4] += 1
            continue
        u_cands, ex_arr, orders = res
        in_pool = tgt in u_cands
        t_idx = u_cands.index(tgt) if in_pool else -1
        meta_list.append((bucket, in_pool, t_ex > 0.5, is_early))
        for name in w_map:
            ord_idx, _ = orders[name]
            p1 = int(ord_idx[0])
            hit1 = bool(in_pool and p1 == t_idx)
            hit8 = bool(in_pool and t_idx in ord_idx[:8])
            preds[name].append(hit1)
            for key in ("ALL", bucket):
                s = stats[name][key]
                s[0] += 1
                s[1] += int(in_pool)
                s[2] += int(hit1)
                s[3] += int(hit8)
                if t_ex > 0.5:
                    s[4] += 1
                    if (not hit1) and ex_arr[p1] < 0.5:
                        s[5] += 1
                if is_early and hit1:
                    s[6] += 1

    print("\n=== 5-WAY REAL SHORT-PINYIN EVAL (shadow_events.jsonl, no mem leakage) ===")
    for name in ("Orig24", "Plain24", "A_24", "B_25", "C_27"):
        print(f"\n[{name}]")
        for bk in ("ALL", "single_syl_full", "prefix_early_comp", "single_init", "abbr", "mixed", "full_multi"):
            s = stats[name][bk]
            if s[0] == 0:
                continue
            ex_s = f"{s[5]}/{s[4]} ({s[5]/s[4]:.1%})" if s[4] else "0/0"
            print(f"  {bk:18s} n={s[0]:3d} pool={s[1]:3d}({s[1]/s[0]:.1%}) top1={s[2]:3d}({s[2]/s[0]:.1%}) top8={s[3]:3d} ex_beaten={ex_s}")

    print("\n=== HEAD-TO-HEAD TOP1 DELTAS ===")
    for a, b in (("Orig24", "Plain24"), ("Plain24", "A_24"), ("A_24", "B_25"), ("B_25", "C_27"), ("Orig24", "B_25")):
        resc = sum(1 for x, y in zip(preds[a], preds[b]) if (not x) and y)
        hurt = sum(1 for x, y in zip(preds[a], preds[b]) if x and (not y))
        print(f"  {a:7s} -> {b:7s}: +{resc} / -{hurt} (net {resc - hurt:+d})")


if __name__ == "__main__":
    if "--eval-only" in sys.argv and CACHE_OUT.exists():
        data = pickle.loads(CACHE_OUT.read_bytes())
    else:
        data = _build_cache(max_events=400)
    _run_eval(data)
