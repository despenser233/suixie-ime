"""Step 1 offline benchmark: verify Qwen3.5-2B-Base-Q4_K_M Vulkan single-pass logits + h_t.

Strictly offline — does NOT modify native_predict.py or any live IME file.
Checks:
  1. Single llama_decode with llama_set_embeddings(ctx, True):
     - Are BOTH llama_get_logits_ith(ctx, -1) and llama_get_embeddings_ith(ctx, -1) valid?
     - Do logits and top-8 candidate distributions stay identical to baseline (embeddings=False)?
  2. Last-token alignment & KV-cache consistency:
     - Does h_t from KV-cache incremental decode match cold full-prefix decode?
     - Does h_t distinguish different contexts sharing the exact same trailing words?
  3. End-to-end latency (P50 / P95 ms):
     - Cold prefix (full decode) vs KV-cache reuse (incremental 1-2 word decode)
     - Baseline (logits-only) vs Single-pass (logits + h_t readback + 8-cand Bilinear MLP scoring)
"""
import ctypes as c
import statistics
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import native_predict as npred


TEST_PREFIXES = [
    '今天下午我们去',
    '我觉得这个方案',
    '我们大家都很喜欢',
    '请帮我把这个文件',
    '我用显卡训练模型的时候这个',
    '我用手机拍风景的时候这个',
    'I think we should',
    'The quick brown fox',
    '昨天在公司开会讨论了',
    '这个模型的推理速度',
    '明天早上九点半要',
    '帮我查一下最近的',
]

INCREMENTAL_CHAINS = [
    ['今天下午', '今天下午我们', '今天下午我们去', '今天下午我们去公园', '今天下午我们去公园散步'],
    ['这个项目', '这个项目的', '这个项目的进度', '这个项目的进度比', '这个项目的进度比预期'],
    ['我准备把', '我准备把这套', '我准备把这套代码', '我准备把这套代码提交', '我准备把这套代码提交上去'],
    ['The new', 'The new model', 'The new model runs', 'The new model runs very', 'The new model runs very fast'],
    ['昨天晚上', '昨天晚上我', '昨天晚上我在家', '昨天晚上我在家看了', '昨天晚上我在家看了一部'],
    ['关于这次', '关于这次实验', '关于这次实验的结果', '关于这次实验的结果大家', '关于这次实验的结果大家都很'],
]

SAME_TAIL_PAIRS = [
    ('我用显卡跑本地大模型写代码的时候这个', '我带着宠物去公园晒太阳的时候这个'),
    ('在数据库里做索引优化查询慢的时候我们', '在厨房里做红烧肉炖汤火候不够的时候我们'),
    ('这次版本发布前要跑完单元测试和回归然后', '这次周末自驾游前要检查胎压和路线然后'),
]


def _cos(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def main():
    print('Loading Qwen3.5-2B-Base-Q4_K_M on Vulkan...', flush=True)
    t0 = time.perf_counter()
    eng = npred.Predictor(model=2)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f'Loaded {eng.model_path.name} in {load_ms:.1f} ms (vocab={eng.n})', flush=True)

    set_embeddings = npred.bind('set_embeddings', None, npred.P, npred.B)
    get_emb_ith = npred.bind('get_embeddings_ith', c.POINTER(c.c_float), npred.P, npred.I)
    get_emb = npred.bind('get_embeddings', c.POINTER(c.c_float), npred.P)
    n_embd = int(npred.bind('model_n_embd', npred.I, npred.P)(eng.model))
    pooling = -999
    if hasattr(npred.lib, 'llama_pooling_type'):
        pooling = int(npred.bind('pooling_type', npred.I, npred.P)(eng.ctx))
    print(f'n_embd={n_embd}, pooling_type={pooling}', flush=True)

    # ------------------------------------------------------------------
    # 1. Single-pass dual-output correctness check (+ False vs False baseline repeatability)
    # ------------------------------------------------------------------
    print('\n=== 1. Single-Pass Dual-Output Check (False vs False, and False vs True) ===')
    base_logits = {}
    base_preds = {}
    set_embeddings(eng.ctx, False)
    for text in TEST_PREFIXES:
        eng.reset()
        preds = eng.predict(text)
        ptr = eng.logits(eng.ctx, -1)
        assert bool(ptr), f'Baseline logits NULL for {text!r}'
        base_logits[text] = np.array(np.ctypeslib.as_array(ptr, shape=(eng.n,)), copy=True)
        base_preds[text] = preds

    # Repeatability check: embeddings=False again
    ff_max_logit_diff = 0.0
    ff_top1_match = 0
    ff_top8_match = 0
    for text in TEST_PREFIXES:
        eng.reset()
        preds = eng.predict(text)
        ptr = eng.logits(eng.ctx, -1)
        cur_logits = np.array(np.ctypeslib.as_array(ptr, shape=(eng.n,)), copy=True)
        ff_max_logit_diff = max(ff_max_logit_diff, float(np.max(np.abs(cur_logits - base_logits[text]))))
        if preds and base_preds[text] and preds[0][0] == base_preds[text][0][0]:
            ff_top1_match += 1
        if [w for w, _ in preds] == [w for w, _ in base_preds[text]]:
            ff_top8_match += 1
    print(f'[Control False vs False] top-1 match={ff_top1_match}/{len(TEST_PREFIXES)}, '
          f'top-8 match={ff_top8_match}/{len(TEST_PREFIXES)}, max|logit diff|={ff_max_logit_diff:.6e}')

    set_embeddings(eng.ctx, True)
    logits_ok = 0
    emb_ith_ok = 0
    emb_default_ok = 0
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    exact_top1_match = 0
    exact_top8_match = 0
    emb_norms = []
    emb_finite = True

    for text in TEST_PREFIXES:
        eng.reset()
        preds = eng.predict(text)
        lptr = eng.logits(eng.ctx, -1)
        eptr_ith = get_emb_ith(eng.ctx, -1)
        eptr_def = get_emb(eng.ctx)

        if bool(lptr):
            logits_ok += 1
            cur_logits = np.array(np.ctypeslib.as_array(lptr, shape=(eng.n,)), copy=True)
            diff = float(np.max(np.abs(cur_logits - base_logits[text])))
            max_logit_diff = max(max_logit_diff, diff)

        if preds and base_preds[text] and preds[0][0] == base_preds[text][0][0]:
            exact_top1_match += 1
        if [w for w, _ in preds] == [w for w, _ in base_preds[text]]:
            exact_top8_match += 1
            for (_, p1), (_, p2) in zip(preds, base_preds[text]):
                max_prob_diff = max(max_prob_diff, abs(p1 - p2))

        if bool(eptr_ith):
            emb_ith_ok += 1
            vec = np.array(np.ctypeslib.as_array(eptr_ith, shape=(n_embd,)), copy=True)
            if not np.all(np.isfinite(vec)):
                emb_finite = False
            emb_norms.append(float(np.linalg.norm(vec)))
        if bool(eptr_def):
            emb_default_ok += 1

    print(f'logits_ith non-NULL:     {logits_ok}/{len(TEST_PREFIXES)}')
    print(f'embeddings_ith non-NULL: {emb_ith_ok}/{len(TEST_PREFIXES)}')
    print(f'embeddings() non-NULL:   {emb_default_ok}/{len(TEST_PREFIXES)}')
    print(f'top-1 word match:        {exact_top1_match}/{len(TEST_PREFIXES)}')
    print(f'top-8 word order match:  {exact_top8_match}/{len(TEST_PREFIXES)}')
    print(f'max |logit diff|:        {max_logit_diff:.6e}')
    print(f'max |top-8 prob diff|:   {max_prob_diff:.6e}')
    if emb_norms:
        print(f'h_t finite={emb_finite}, L2 norm min={min(emb_norms):.3f}, max={max(emb_norms):.3f}')
    else:
        print('WARNING: embeddings_ith returned NULL for all prefixes!')

    if emb_ith_ok < len(TEST_PREFIXES):
        print('Single-pass embeddings unavailable; aborting further checks.')
        eng.close()
        return

    # ------------------------------------------------------------------
    # 2. Last-token alignment & KV-cache consistency
    # ------------------------------------------------------------------
    print('\n=== 2. Last-Token Alignment & KV-Cache Consistency ===')
    cold_vs_cached_cos = []
    cold_vs_cached_mad = []
    step_change_cos = []

    for chain in INCREMENTAL_CHAINS:
        # Cold vectors for each step
        cold_vecs = []
        for s in chain:
            eng.reset()
            eng.predict(s)
            v = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
            cold_vecs.append(v)

        # Incremental KV-cache vectors
        eng.reset()
        cached_vecs = []
        for s in chain:
            eng.predict(s)
            v = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
            cached_vecs.append(v)

        for i in range(1, len(chain)):
            cold_vs_cached_cos.append(_cos(cold_vecs[i], cached_vecs[i]))
            cold_vs_cached_mad.append(float(np.max(np.abs(cold_vecs[i] - cached_vecs[i]))))
            step_change_cos.append(_cos(cached_vecs[i - 1], cached_vecs[i]))

    print(f'Cold vs KV-cached h_t cos: min={min(cold_vs_cached_cos):.6f}, mean={statistics.mean(cold_vs_cached_cos):.6f}')
    print(f'Cold vs KV-cached max|d|:  max={max(cold_vs_cached_mad):.6e}')
    print(f'Adjacent token-step cos:   min={min(step_change_cos):.4f}, mean={statistics.mean(step_change_cos):.4f}, max={max(step_change_cos):.4f}')

    same_tail_cos = []
    for a, b in SAME_TAIL_PAIRS:
        eng.reset()
        eng.predict(a)
        va = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
        eng.reset()
        eng.predict(b)
        vb = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
        same_tail_cos.append(_cos(va, vb))
    print(f'Same-tail different-context cos: {[round(x, 4) for x in same_tail_cos]}')

    # ------------------------------------------------------------------
    # 3. End-to-end latency benchmark (Cold vs KV-cache reuse)
    # ------------------------------------------------------------------
    print('\n=== 3. End-to-End Latency (Cold Prefix vs KV-Cache Reuse) ===')
    rng = np.random.default_rng(42)
    hidden_dim, proj_dim = 64, 64
    W1 = rng.normal(0.0, 0.05, size=(hidden_dim, n_embd)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = rng.normal(0.0, 0.02, size=(proj_dim, hidden_dim)).astype(np.float32)
    cand_proj = rng.normal(0.0, 0.1, size=(8, proj_dim)).astype(np.float32)  # 8 candidates

    def score_bilinear(h_vec):
        hn = h_vec / (np.linalg.norm(h_vec) + 1e-8)
        z = np.tanh(W1 @ hn + b1)
        q = W2 @ z
        return cand_proj @ q

    # Warmup
    for _ in range(3):
        eng.reset()
        eng.predict(TEST_PREFIXES[0])

    # 3a. Cold prefix (36 runs = 3 loops x 12 prefixes)
    cold_base_ms = []
    set_embeddings(eng.ctx, False)
    for _ in range(3):
        for text in TEST_PREFIXES:
            eng.reset()
            t0 = time.perf_counter()
            eng.predict(text)
            cold_base_ms.append((time.perf_counter() - t0) * 1000.0)

    cold_dual_ms = []
    cold_readback_mlp_ms = []
    set_embeddings(eng.ctx, True)
    for _ in range(3):
        for text in TEST_PREFIXES:
            eng.reset()
            t0 = time.perf_counter()
            eng.predict(text)
            t1 = time.perf_counter()
            h_vec = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
            _ = score_bilinear(h_vec)
            t2 = time.perf_counter()
            cold_dual_ms.append((t2 - t0) * 1000.0)
            cold_readback_mlp_ms.append((t2 - t1) * 1000.0)

    # 3b. KV-cache reuse (incremental steps: 3 loops x 6 chains x 4 incremental steps = 72 runs)
    kv_base_ms = []
    set_embeddings(eng.ctx, False)
    for _ in range(3):
        for chain in INCREMENTAL_CHAINS:
            eng.reset()
            eng.predict(chain[0])  # prime KV cache
            for s in chain[1:]:
                t0 = time.perf_counter()
                eng.predict(s)
                kv_base_ms.append((time.perf_counter() - t0) * 1000.0)

    kv_dual_ms = []
    kv_readback_mlp_ms = []
    set_embeddings(eng.ctx, True)
    for _ in range(3):
        for chain in INCREMENTAL_CHAINS:
            eng.reset()
            eng.predict(chain[0])  # prime KV cache
            for s in chain[1:]:
                t0 = time.perf_counter()
                eng.predict(s)
                t1 = time.perf_counter()
                h_vec = np.array(np.ctypeslib.as_array(get_emb_ith(eng.ctx, -1), shape=(n_embd,)), copy=True)
                _ = score_bilinear(h_vec)
                t2 = time.perf_counter()
                kv_dual_ms.append((t2 - t0) * 1000.0)
                kv_readback_mlp_ms.append((t2 - t1) * 1000.0)

    print(f'Cold prefix (N={len(cold_base_ms)}):')
    print(f'  Baseline (logits only):         P50={_pct(cold_base_ms, 50):.2f} ms, P95={_pct(cold_base_ms, 95):.2f} ms')
    print(f'  Dual (logits + h_t + 8-MLP):    P50={_pct(cold_dual_ms, 50):.2f} ms, P95={_pct(cold_dual_ms, 95):.2f} ms')
    print(f'  Local (h_t copy + 8-MLP only):  P50={_pct(cold_readback_mlp_ms, 50):.3f} ms, P95={_pct(cold_readback_mlp_ms, 95):.3f} ms')

    print(f'KV-cache reuse (N={len(kv_base_ms)}):')
    print(f'  Baseline (logits only):         P50={_pct(kv_base_ms, 50):.2f} ms, P95={_pct(kv_base_ms, 95):.2f} ms')
    print(f'  Dual (logits + h_t + 8-MLP):    P50={_pct(kv_dual_ms, 50):.2f} ms, P95={_pct(kv_dual_ms, 95):.2f} ms')
    print(f'  Local (h_t copy + 8-MLP only):  P50={_pct(kv_readback_mlp_ms, 50):.3f} ms, P95={_pct(kv_readback_mlp_ms, 95):.3f} ms')

    eng.close()


if __name__ == '__main__':
    main()
