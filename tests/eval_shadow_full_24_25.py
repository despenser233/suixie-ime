# -*- coding: utf-8 -*-
"""Full shadow_events.jsonl LoRA-ON time-ordered holdout experiment (Codex 2026-12-20 16:43):
  - Filters is_undo=True, events targeted by replaces_event_id, non-Chinese, missing code/target,
    and duplicate (ctx_tail, norm_code, target) entries (preserving earliest chronological).
  - Chronological 80% train / 20% latest holdout split; variant/same-session groups stay together.
  - Verifies pred.adapter_key corresponds to learning.model_for(2) (personal-2b.gguf).
  - Snapshots live ranker_weights.json (SHA-256) as Orig24 baseline.
  - Trains Real24 and Real25 (+exact_match) with identical Adam hyperparams, seed, fixed epochs (no holdout peeking!).
  - Reports overall recall/Top1/Top8, overlaps with old 400 cache, new-only subset, per-bucket,
    exact-beaten-by-longer-completion vs early-completion, and wenj->wenji->wenjia->wenjian diagnostics.
"""
import hashlib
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
from input_methods.suixie import rerank, shadow_eval

BENCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "SuixieIME" / "bench"
EVENTS_FILE = ROOT / "shadow_events.jsonl"
SETTINGS_FILE = ROOT / "settings.json"
LIVE_WEIGHTS = shadow_eval.WEIGHTS_FILE if shadow_eval.WEIGHTS_FILE.exists() else (BENCH_DIR / "ranker_weights.json")
OLD_400_CACHE = BENCH_DIR / "short_real_events_lora_4way.pkl"
FULL_CACHE = BENCH_DIR / "shadow_full_lora_24_25.pkl"
ORIG_SNAP = BENCH_DIR / "ranker_weights_snap_1643.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def _load_and_clean_events():
    raw_lines = [ln for ln in EVENTS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_recs = [json.loads(ln) for ln in raw_lines]
    replaces_ids = {r.get("replaces_event_id") for r in raw_recs if r.get("replaces_event_id")}

    seen_keys = set()
    kept = []
    dropped = defaultdict(int)
    for r in raw_recs:
        if r.get("is_undo"):
            dropped["is_undo"] += 1
            continue
        if r.get("event_id") and r.get("event_id") in replaces_ids:
            dropped["replaced_by_undo"] += 1
            continue
        tgt = (r.get("target") or "").strip()
        nc = (r.get("norm_code") or "").strip().lower()
        rc = (r.get("code") or "").strip()
        if not tgt or not nc:
            dropped["empty_target_or_code"] += 1
            continue
        if not any("\u4e00" <= ch <= "\u9fff" for ch in tgt):
            dropped["non_chinese"] += 1
            continue
        if r.get("scenario") == "eng":
            dropped["eng_scenario"] += 1
            continue
        ctx = r.get("ctx_tail") or ""
        dup_key = (ctx, nc, tgt)
        if dup_key in seen_keys:
            dropped["duplicate"] += 1
            continue
        seen_keys.add(dup_key)
        kept.append({
            "event_id": r.get("event_id", ""),
            "ts": int(r.get("ts", 0)),
            "ctx": ctx,
            "raw_code": rc or nc,
            "nc": nc,
            "target": tgt,
            "scenario": r.get("scenario", ""),
            "displayed": list(r.get("displayed") or ()),
            "union_cands": list(r.get("union_cands") or ()),
        })
    kept.sort(key=lambda x: (x["ts"], x["event_id"]))
    return len(raw_recs), kept, dict(dropped)


def _split_time_grouped(items, train_ratio=0.8):
    """Chronological 80/20 split keeping same (ctx, target) together on the earlier side or holdout."""
    n = len(items)
    cut_idx = int(n * train_ratio)
    cut_ts = items[cut_idx]["ts"]
    # Identify groups appearing in the later 20%
    hold_groups = set()
    for it in items[cut_idx:]:
        hold_groups.add((it["ctx"], it["target"]) if it["ctx"] else ("__empty__", it["event_id"]))
    tr, va = [], []
    for i, it in enumerate(items):
        g = (it["ctx"], it["target"]) if it["ctx"] else ("__empty__", it["event_id"])
        if i >= cut_idx or (it["ctx"] and g in hold_groups and it["ts"] >= cut_ts - 60):
            va.append(it)
        else:
            tr.append(it)
    return tr, va


def _score_np(X, wd):
    W1 = np.array(wd["mlp_W1"], dtype=np.float32)
    b1 = np.array(wd["mlp_b1"], dtype=np.float32)
    w2 = np.array(wd["mlp_w2"], dtype=np.float32)
    b2 = float(wd["mlp_b2"])
    return np.tanh(X @ W1 + b1) @ w2 + b2


def _pad_subset(sub, fk):
    max_c = max(len(s["cands"]) for s in sub)
    d = sub[0][fk].shape[1]
    X = np.zeros((len(sub), max_c, d), dtype=np.float32)
    m = np.zeros((len(sub), max_c), dtype=np.float32)
    t = np.zeros(len(sub), dtype=np.int64)
    for r, s in enumerate(sub):
        n = len(s["cands"])
        X[r, :n] = s[fk]
        m[r, :n] = 1.0
        t[r] = s["t_idx"]
    return X, m, t


def _fit_adam(X_tr, m_tr, t_tr, hidden=24, epochs=25, batch_size=32, lr=0.03, l2=1e-4, seed=4):
    r = np.random.default_rng(seed)
    n, _, dim = X_tr.shape
    W1 = (r.standard_normal((dim, hidden)).astype(np.float32) * np.sqrt(2.0 / (dim + hidden)))
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (r.standard_normal(hidden).astype(np.float32) * np.sqrt(1.0 / hidden))
    b2 = np.float32(0.0)
    params = [W1, b1, w2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0
    idx_all = np.arange(n)
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        r.shuffle(idx_all)
        for st in range(0, n, batch_size):
            bi = idx_all[st : st + batch_size]
            Xb, mb, tb = X_tr[bi], m_tr[bi], t_tr[bi]
            nb = len(bi)
            H = np.tanh(Xb @ W1 + b1)
            logits = np.where(mb > 0.5, H @ w2 + b2, -1e9)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits) * mb
            probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            dlog = probs
            dlog[np.arange(nb), tb] -= 1.0
            dlog /= max(nb, 1)
            dw2 = np.einsum("nc,nch->h", dlog, H) + l2 * w2
            dH = np.einsum("nc,h->nch", dlog, w2) * (1.0 - H * H)
            dW1 = np.einsum("ncd,nch->dh", Xb, dH) + l2 * W1
            db1 = dH.sum(axis=(0, 1))
            step += 1
            for p, g, ma, va in zip(params, [dW1, db1, dw2], m_adam, v_adam):
                ma[:] = b1_a * ma + (1 - b1_a) * g
                va[:] = b2_a * va + (1 - b2_a) * (g * g)
                mhat = ma / (1 - b1_a ** step)
                vhat = va / (1 - b2_a ** step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)
    return {"mlp_W1": W1.tolist(), "mlp_b1": b1.tolist(), "mlp_w2": w2.tolist(), "mlp_b2": float(b2)}


def _is_longer_completion(cand_w, raw_code, nc, target_len):
    ex, cr, _ = shadow_eval.candidate_match_features(cand_w, raw_code, nc)
    return ex < 0.5 and cr >= 0.0 and len(cand_w) > target_len


def _bucket_name(nc, raw_code, scenario, t_ex):
    if len(nc) == 1:
        return "single_init"
    if scenario == "abbrev":
        return "abbr"
    if scenario == "mixed_py":
        return "mixed"
    n_syl = len((raw_code or "").replace("'", " ").split())
    if t_ex > 0.5 and n_syl == 1:
        return "single_syl"
    if t_ex > 0.5 and n_syl == 2:
        return "full_2syl"
    return "full_other"


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    # Snapshot live ranker_weights.json
    orig_sha = _sha256(LIVE_WEIGHTS)
    ORIG_SNAP.write_bytes(LIVE_WEIGHTS.read_bytes())
    orig_w = json.loads(ORIG_SNAP.read_text(encoding="utf-8"))
    print(f"Snapshot live ranker_weights.json SHA256={orig_sha} -> {ORIG_SNAP.name}")

    raw_n, kept, dropped = _load_and_clean_events()
    print(f"Events: raw={raw_n} kept={len(kept)} dropped={dropped}")

    # Load old 400 keys for overlap reporting
    old_400_keys = set()
    old_ai_cache = {}
    old_adapter_key = None
    if OLD_400_CACHE.exists():
        old_p = pickle.loads(OLD_400_CACHE.read_bytes())
        old_adapter_key = old_p.get("adapter_key")
        for r in old_p["events"]:
            old_400_keys.add((r["ctx"], r["nc"], r["target"]))
            old_ai_cache[(r["ctx"], r["nc"])] = r["ai"]

    # Initialize 2B + LoRA and verify adapter_key
    opts = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    model_id = int(opts.get("model", 2))
    lora_on = int(bool(opts.get("lora", 0)))
    expected_adapter = learning.model_for(model_id)
    t0 = time.perf_counter()
    pred = npred.Predictor(model_id)
    idx = InitialIndex(pred)
    opening_dist = ime_worker.opening_distribution(pred, {"model": model_id, "mode": 2, "count": 8, "lora": lora_on})
    ak = getattr(pred, "adapter_key", None)
    print(f"Loaded model={model_id} lora={lora_on} in {time.perf_counter()-t0:.2f}s | pred.adapter_key={ak} | expected={expected_adapter}")
    assert ak is not None and Path(ak[0]).resolve() == expected_adapter.resolve(), f"Adapter mismatch: {ak} vs {expected_adapter}"

    reuse_old = (old_adapter_key == ak)
    print(f"Reuse old 400 LoRA AI cache: {reuse_old} (cached_pairs={len(old_ai_cache)})")

    dist_cache = {"": opening_dist}
    ai_cache = dict(old_ai_cache) if reuse_old else {}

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

    # Exact-match sanity check requested by Codex
    print("Exact-match check:")
    for w in ("文件", "文件夹", "文件的"):
        print(f"  wen jian vs {w}: {shadow_eval.candidate_match_features(w, 'wen jian', 'wenjian')}")

    # Build event pool using cached Rime union_cands minus AI-only entries OR live union_cands snapshot
    # (Using recorded union_cands ensures we never invent Rime candidates; AI probabilities are freshly computed with LoRA ON.)
    # To stay strictly aligned with real Rime, strip any word not in displayed/union_cands when reconstructing rime_page.
    mem = rerank.PersonalMemory()
    all_records = []
    t_inf = time.perf_counter()
    for it in kept:
        ai = _get_ai(it["ctx"], it["nc"])
        ai_set = {w for w, _ in ai}
        # Approximate Rime page from recorded union_cands preserving order
        rp = [w for w in (it["union_cands"] or it["displayed"]) if w not in ai_set]
        if not rp and it["displayed"]:
            rp = list(it["displayed"])
        syl = bool(rp and len(rp[0]) == 1 and it["nc"] in rerank._char_pinyins().get(rp[0], ()))
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, it["nc"], syl, it["ctx"], mem, False, it["raw_code"], count=8)
        in_pool = it["target"] in u_cands
        rec = {
            **it,
            "ai": ai,
            "rime": rp,
            "syl": syl,
            "cands": u_cands,
            "in_pool": in_pool,
            "in_old_400": (it["ctx"], it["nc"], it["target"]) in old_400_keys,
        }
        if u_cands:
            _, _, f24 = shadow_eval.extract_shared_features(
                (), u_cands, ai, rp, it["raw_code"], it["nc"], syl, it["ctx"], mem, 0.0, meta, learning_on=False
            )
            X24 = np.array(f24, dtype=np.float32)
            extras = np.array([shadow_eval.candidate_match_features(w, it["raw_code"], it["nc"]) for w in u_cands], dtype=np.float32)
            rec["X24"] = X24
            rec["X25"] = np.hstack([X24, extras[:, :1]])
            rec["extras"] = extras
            rec["t_idx"] = u_cands.index(it["target"]) if in_pool else -1
        all_records.append(rec)
    print(f"LoRA inference & feature build finished in {time.perf_counter()-t_inf:.2f}s (unique_ctx={len(dist_cache)})")

    # Split chronologically 80/20
    tr_all, va_all = _split_time_grouped(all_records, train_ratio=0.8)
    tr_in = [r for r in tr_all if r["in_pool"]]
    va_in_cnt = sum(1 for r in va_all if r["in_pool"])
    va_overlap = sum(1 for r in va_all if r["in_old_400"])
    print(f"Split: train_total={len(tr_all)} (in_pool={len(tr_in)}) | holdout_total={len(va_all)} (in_pool={va_in_cnt}, overlap_old400={va_overlap}, new_only={len(va_all)-va_overlap})")

    # Train Real24 & Real25 (identical hyperparams, seed=4, epochs=25, NO holdout peeking!)
    Xtr24, mtr, ttr = _pad_subset(tr_in, "X24")
    Xtr25, _, _ = _pad_subset(tr_in, "X25")
    w_r24 = _fit_adam(Xtr24, mtr, ttr, seed=4, epochs=25)
    w_r25 = _fit_adam(Xtr25, mtr, ttr, seed=4, epochs=25)
    (BENCH_DIR / "mlp_full_Real24.json").write_text(json.dumps(w_r24), encoding="utf-8")
    (BENCH_DIR / "mlp_full_Real25.json").write_text(json.dumps(w_r25), encoding="utf-8")

    # Evaluate on ALL holdout events (miss recall counts as error)
    def _eval_set(subset, label):
        print(f"\n=== {label} (N={len(subset)}) ===")
        preds_by_m = {}
        for mname, fk, wd in (("Orig24", "X24", orig_w), ("Real24", "X24", w_r24), ("Real25", "X25", w_r25)):
            top1 = top8 = recall = 0
            ex_denom = ex_beaten_longer = ex_beaten_nonex = 0
            comp_denom = comp_top1 = 0
            by_b = defaultdict(lambda: [0, 0])
            hits = []
            for r in subset:
                t_ex, t_cr, _ = shadow_eval.candidate_match_features(r["target"], r["raw_code"], r["nc"])
                bk = _bucket_name(r["nc"], r["raw_code"], r["scenario"], t_ex)
                by_b[bk][1] += 1
                if r["in_pool"]:
                    recall += 1
                if not r["cands"]:
                    hits.append(False)
                    continue
                sc = _score_np(r[fk], wd)
                order = np.argsort(-sc)
                p = int(order[0])
                top8_w = [r["cands"][i] for i in order[:8]]
                ok = (r["cands"][p] == r["target"])
                hits.append(ok)
                if ok:
                    top1 += 1
                    by_b[bk][0] += 1
                if r["target"] in top8_w:
                    top8 += 1
                if t_ex > 0.5:
                    ex_denom += 1
                    if r["extras"][p, 0] < 0.5:
                        ex_beaten_nonex += 1
                        if _is_longer_completion(r["cands"][p], r["raw_code"], r["nc"], len(r["target"])):
                            ex_beaten_longer += 1
                elif t_cr >= 0.0:
                    comp_denom += 1
                    if ok:
                        comp_top1 += 1
            preds_by_m[mname] = hits
            bstr = " | ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(by_b.items()))
            print(f"  {mname:6s}: Recall={recall}/{len(subset)} ({recall/len(subset):.1%}) | Top1={top1}/{len(subset)} ({top1/len(subset):.2%}) | Top8={top8}/{len(subset)} | ex_beaten_longer={ex_beaten_longer}/{ex_denom} | ex_beaten_nonex={ex_beaten_nonex}/{ex_denom} | early_comp={comp_top1}/{comp_denom}")
            print(f"          buckets: {bstr}")
        # Pairwise deltas
        for a, b in (("Orig24", "Real24"), ("Orig24", "Real25"), ("Real24", "Real25")):
            g = sum(1 for x, y in zip(preds_by_m[a], preds_by_m[b]) if not x and y)
            l = sum(1 for x, y in zip(preds_by_m[a], preds_by_m[b]) if x and not y)
            print(f"  Delta {a} -> {b}: +{g} / -{l} (net {g-l:+d})")

    _eval_set(va_all, "FULL HOLDOUT")
    va_new = [r for r in va_all if not r["in_old_400"]]
    if va_new:
        _eval_set(va_new, "HOLDOUT NEW-ONLY (not in old 400)")

    # Diagnostic replays: wenj->wenji->wenjia->wenjian, di yi, xian
    print("\n=== Diagnostics (LoRA ON, no personal memory) ===")
    diag_cases = [
        ("di yi", "di yi", "diyi", "ok啊，马上也是发现问题了，", ['第一', '敌意', '地衣', '地', '第', '弟', '底'], [['第一次', 0.00035], ['第一', 0.00024]]),
        ("xian", "xian", "xian", "是", ['先', '现', '线', '显', '险', '仙', '咸'], None),
    ]
    for label, rc, nc, ctx, rp, forced_ai in diag_cases:
        ai = forced_ai if forced_ai is not None else _get_ai(ctx, nc)
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, nc, False, ctx, mem, False, rc, count=8)
        _, _, f24 = shadow_eval.extract_shared_features((), u_cands, ai, rp, rc, nc, False, ctx, mem, 0.0, meta, learning_on=False)
        X24 = np.array(f24, dtype=np.float32)
        ex = np.array([shadow_eval.candidate_match_features(w, rc, nc) for w in u_cands], dtype=np.float32)
        X25 = np.hstack([X24, ex[:, :1]])
        print(f"  [{label}] ai_top4={ai[:4]}")
        for mname, X, wd in (("Orig24", X24, orig_w), ("Real24", X24, w_r24), ("Real25", X25, w_r25)):
            sc = _score_np(X, wd)
            order = np.argsort(-sc)[:3]
            print(f"    {mname:6s}: {[u_cands[i] for i in order]}")

    # wenj -> wenji -> wenjia -> wenjian (find matching ctx from shadow_events if any, else empty ctx)
    wj_ctx = ""
    for r in reversed(kept):
        if r["nc"] == "wenjian" and r["target"] == "文件":
            wj_ctx = r["ctx"]
            break
    print(f"  [wenj..wenjian] using ctx_len={len(wj_ctx)}:")
    for rc, nc, rp in [
        ("wen j", "wenj", ["文件", "温江", "稳健", "文具"]),
        ("wen ji", "wenji", ["文件", "文集", "问及", "温籍"]),
        ("wen jia", "wenjia", ["文件夹", "文件", "温家", "文家"]),
        ("wen jian", "wenjian", ["文件", "文件夹", "稳健", "文建"]),
    ]:
        ai = _get_ai(wj_ctx, nc)
        u_cands, meta = shadow_eval.build_raw_union(ai, rp, nc, False, wj_ctx, mem, False, rc, count=8)
        _, _, f24 = shadow_eval.extract_shared_features((), u_cands, ai, rp, rc, nc, False, wj_ctx, mem, 0.0, meta, learning_on=False)
        X24 = np.array(f24, dtype=np.float32)
        ex = np.array([shadow_eval.candidate_match_features(w, rc, nc) for w in u_cands], dtype=np.float32)
        X25 = np.hstack([X24, ex[:, :1]])
        print(f"    {rc:8s} ai_top4={[(w, round(p*100, 4)) for w, p in ai[:4]]}")
        for mname, X, wd in (("Orig24", X24, orig_w), ("Real24", X24, w_r24), ("Real25", X25, w_r25)):
            sc = _score_np(X, wd)
            order = np.argsort(-sc)[:3]
            print(f"      {mname:6s}: {[u_cands[i] for i in order]}")

    # Save cache
    FULL_CACHE.write_bytes(pickle.dumps({
        "adapter_key": ak,
        "orig_weights_sha": orig_sha,
        "raw_n": raw_n,
        "kept_n": len(kept),
        "dropped": dropped,
        "train_n": len(tr_all),
        "holdout_n": len(va_all),
    }))
    pred.close()


if __name__ == "__main__":
    main()
