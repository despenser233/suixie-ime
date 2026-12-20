"""3-syllable combo recall + 25/27-dim FP32 MLP experiment (offline, isolated).

Compares on the exact same cached batch (real 32-bit Rime + Qwen 2B + verified personal LoRA):
  - A: live frozen 25-dim MLP (no combo candidates)
  - B: combo recall + retrained 25-dim MLP (25 -> 24 -> 1, FP32)
  - C: combo recall + retrained 27-dim MLP (27 -> 24 -> 1, FP32)

Features added in C (0.0 when candidate has no combo source; never overwrites whole-word AI prob):
  - dim 26 (idx 25): log-normalized first-char AI prob: clamp(1 - log(max(p, 1e-6)) / log(1e-6), 0, 1)
  - dim 27 (idx 26): reciprocal rest-2-syllable Rime rank: 1.0 / (tail_rank + 1.0)

Usage:
  Build cache + train/eval:
    .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_combo_25_27.py
  Fast re-run from cache:
    .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_combo_25_27.py --from-cache
"""
import argparse
import ast
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

CLOCK = time.perf_counter
ROOT = Path(r'E:\AI\local')
INSTALL = Path(r'C:\Program Files (x86)\PIME\python')
PLUGIN_DIR = INSTALL / 'input_methods' / 'suixie'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
CACHE_PATH = BENCH_DIR / 'combo_25_27_cache.pkl'
RESULT_PATH = BENCH_DIR / 'combo_25_27_result.json'


def combo_extra_features(word, combo_meta):
    """Shared feature extractor for dim 26 & dim 27 (used by both training and inference)."""
    info = combo_meta.get(word) if combo_meta else None
    if not info:
        return 0.0, 0.0
    head_p, tail_rank = info
    p = max(float(head_p), 1e-6)
    head_log = 1.0 - math.log(p) / math.log(1e-6)
    if head_log < 0.0:
        head_log = 0.0
    elif head_log > 1.0:
        head_log = 1.0
    tail_rinv = 1.0 / (float(tail_rank) + 1.0)
    return head_log, tail_rinv


def _child_main():
    """32-bit PIME Rime worker child running strictly inside isolated SUIXIE_ROOT."""
    t = Path(os.environ['SUIXIE_ROOT'])
    sys.path[:0] = [str(INSTALL), str(ROOT)]
    os.chdir(t)
    opts = json.loads((t / 'settings.json').read_text('utf8'))

    from input_methods.suixie import personal_vocab as pv, shadow_eval, rerank, habits, user_words, rime_engine
    assert pv.FILE.parent == t, f'Isolation failed: {pv.FILE}'

    offline = shadow_eval.OfflineRankerBundle(t / 'ranker_weights.json')
    assert offline.maybe_reload() and offline.dim == 25

    memory = rerank.PersonalMemory()
    exp_map = {tuple(k.split('\t', 1)): v for k, v in habits.explicit_code_prefs().items() if '\t' in k}
    memory.restore_code_counts(habits.code_counts(include_explicit=True), explicit_map=exp_map)
    memory.restore_counts(habits.ranked()[:memory.max_entries])
    user_words.UserWordStore().sync_to_memory(memory)

    # Load helper functions directly from installed ime.py so baseline matches live behavior.
    src_ast = ast.parse((PLUGIN_DIR / 'ime.py').read_text('utf8'))
    ns = dict(globals())
    ns.update(CONTEXT_TIMEOUT=30, shadow_eval=shadow_eval, rerank=rerank, time=time)
    for f in ast.walk(src_ast):
        if isinstance(f, ast.FunctionDef) and f.name in ('_ensure_recent_explicit_visible',):
            exec(compile(ast.Module(body=[f], type_ignores=[]), 'ime.py', 'exec'), ns)
    ensure_recent_explicit = ns['_ensure_recent_explicit_visible']

    engine = rime_engine.Engine(ephemeral=True)
    tail = rime_engine.Engine(ephemeral=True)
    py = rerank._char_pinyins()

    def query(e, code):
        e.step('clear', 2, 8, False)
        pre = ''
        page = []
        for c in code:
            _, pre, page = e.step(ord(c), 2, 8, False)
        return pre, page

    def _build_union_and_feats(ctx, code, pre, rime_page, ai, mem, combo_meta, use_combo, use_27):
        u_cands, meta = shadow_eval.build_raw_union(
            ai, rime_page, code, False, ctx, mem, True, pre, count=8
        )
        if use_combo and combo_meta:
            for w in combo_meta:
                if w not in u_cands:
                    u_cands.append(w)
        if not u_cands:
            return [], [], meta
        _, _, u_feats_25 = shadow_eval.extract_shared_features(
            (), u_cands, ai, rime_page, pre, meta['norm_code'],
            meta['is_syllable'], ctx, mem, time.monotonic(), meta, learning_on=True,
        )
        if use_27:
            u_feats = []
            for w, f25 in zip(u_cands, u_feats_25):
                hl, tr = combo_extra_features(w, combo_meta if use_combo else None)
                u_feats.append(list(f25) + [hl, tr])
        else:
            u_feats = u_feats_25
        return u_cands, u_feats, meta

    def _rank_with_weights(u_cands, u_feats, code, mem, offline_obj):
        if not u_cands:
            return [], []
        scores = offline_obj.score_mlp(u_feats)
        if scores is None:
            scores = [0.0] * len(u_cands)
        order = sorted(range(len(u_cands)), key=lambda i: (-round(float(scores[i]), 9), u_cands[i]))
        out = [u_cands[i] for i in order[:8]]
        svc_dummy = NS(memory=mem, options=opts, eng_mode=False)
        out = ensure_recent_explicit(svc_dummy, out, code, 8)
        return out, [float(s) for s in scores]

    for line in sys.stdin:
        req = json.loads(line)
        kind = req.get('kind', 'combo')
        if kind == 'short_check':
            ctx = req['ctx']
            code = req['code']
            ai = req['ai']
            pre, rime_page = query(engine, code)
            u_cands, u_feats_25, meta = _build_union_and_feats(
                ctx, code, pre, rime_page, ai, memory, None, False, False
            )
            top8, scores = _rank_with_weights(u_cands, u_feats_25, code, memory, offline)
            print(json.dumps({
                'ok': True, 'pre': pre, 'u_cands': u_cands, 'u_feats_25': u_feats_25,
                'a_top8': top8, 'a_scores': scores,
                'recent_explicit': memory.recent_explicit.get(code),
            }, ensure_ascii=False), flush=True)
            continue

        ctx, parts, ai, head_items, trigger, cold = req['args']
        mem = rerank.PersonalMemory() if cold else memory
        code = ''.join(parts)
        pre, rime_page = query(engine, code)
        if pre.replace("'", ' ').split() != parts:
            print('null', flush=True)
            continue

        combo_meta = {}
        tail_page = []
        tail_ms = 0.0
        st = CLOCK()
        if trigger and head_items:
            _, tail_page = query(tail, ''.join(parts[1:]))
            for h_ch, h_prob in head_items:
                for t_rank, tw in enumerate(tail_page[:2]):
                    if len(tw) != 2:
                        continue
                    w = h_ch + tw
                    if all(p in py.get(c, ()) for c, p in zip(w, parts)):
                        # Keep best (highest head_prob, lowest tail_rank) if duplicated.
                        prev = combo_meta.get(w)
                        if prev is None or (h_prob, -t_rank) > (prev[0], -prev[1]):
                            combo_meta[w] = (float(h_prob), int(t_rank))
        tail_ms = (CLOCK() - st) * 1000.0

        # Interleaved timing for base (no combo) vs combo (25d)
        t_base, t_combo = [], []
        for use in ([0, 1, 1, 0] if trigger else [0]):
            st = CLOCK()
            uc, uf, _ = _build_union_and_feats(ctx, code, pre, rime_page, ai, mem, combo_meta, bool(use), False)
            _rank_with_weights(uc, uf, code, mem, offline)
            (t_combo if use else t_base).append((CLOCK() - st) * 1000.0)
        if not trigger:
            t_combo = t_base

        u_base, f_base_25, meta = _build_union_and_feats(ctx, code, pre, rime_page, ai, mem, None, False, False)
        a_top8, a_scores = _rank_with_weights(u_base, f_base_25, code, mem, offline)
        u_combo, f_combo_27, _ = _build_union_and_feats(ctx, code, pre, rime_page, ai, mem, combo_meta, True, True)
        f_combo_25 = [row[:25] for row in f_combo_27]

        print(json.dumps({
            'ok': True,
            'pre': pre,
            'rime_page': rime_page,
            'tail_page': tail_page[:2],
            'u_base': u_base,
            'u_combo': u_combo,
            'f_base_25': f_base_25,
            'f_combo_25': f_combo_25,
            'f_combo_27': f_combo_27,
            'combo_meta': {k: list(v) for k, v in combo_meta.items()},
            'a_top8': a_top8,
            'a_scores': a_scores,
            'tail_ms': tail_ms,
            'rank_base_ms': statistics.median(t_base),
            'rank_combo_ms': statistics.median(t_combo),
            'recent_explicit': mem.recent_explicit.get(code),
        }, ensure_ascii=False), flush=True)

    engine.close()
    tail.close()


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
    sys.path[:0] = [str(INSTALL), str(ROOT)]
    os.chdir(t)

    import numpy as np
    import native_predict as npred
    import ime_worker
    from input_methods.suixie import personal_vocab as pv
    from initial_index import InitialIndex
    assert pv.FILE.parent == t

    def sig(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()[:12]

    opts = json.loads((t / 'settings.json').read_text('utf8'))
    vocab = json.loads((t / 'personal_vocab.json').read_text('utf8'))
    live_weights = json.loads((t / 'ranker_weights.json').read_text('utf8'))
    snapshots = {
        'ranker_weights_sha12': sig(t / 'ranker_weights.json'),
        'personal_vocab_sha12': sig(t / 'personal_vocab.json'),
        'installed_ime_sha12': sig(PLUGIN_DIR / 'ime.py'),
        'installed_shadow_eval_sha12': sig(PLUGIN_DIR / 'shadow_eval.py'),
        'installed_user_words_sha12': sig(PLUGIN_DIR / 'user_words.py'),
        'installed_rerank_sha12': sig(PLUGIN_DIR / 'rerank.py'),
        'lora_sha12': sig(ROOT / 'personal-2b.gguf'),
    }
    print('snapshots:', json.dumps(snapshots), flush=True)

    events = [json.loads(l) for l in (ROOT / 'shadow_events.jsonl').read_text('utf8').splitlines() if l]
    replaced = {x['replaces_event_id'] for x in events if x.get('replaces_event_id')}
    samples = [l for l in (ROOT / 'learning_samples.txt').read_text('utf8').splitlines() if l.strip()]

    read = defaultdict(dict)
    for l in (PLUGIN_DIR / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml').open(encoding='utf8'):
        a = l.strip().split('\t')
        if len(a) >= 2 and len(a[0]) == 1 and re.fullmatch('[a-z]+', a[1]):
            read[a[0]][a[1].replace('ve', 'ue')] = int(a[2]) if len(a) > 2 and a[2].isdigit() else 1

    def convert(w, pre):
        ps = []
        for ch, p in zip(w, pre):
            options = {s: f for s, f in read[ch].items() if s == p or (len(p) <= 2 and s.startswith(p))}
            if not options:
                return []
            ps.append(p if p in options else max(options, key=options.get))
        return ps

    # 1. Real 3-syllable events (independent eval ONLY, never trained on)
    cases = []
    real_targets = set()
    real_ctx_words = set()
    for x in events:
        p = x['code'].lower().replace("'", ' ').replace('ve', 'ue').split()
        w = x['target'].strip()
        if x['event_id'] in replaced or len(p) != 3 or not re.fullmatch('[\u4e00-\u9fff]{3}', w):
            continue
        if ''.join(p) != x['norm_code'].replace('ve', 'ue'):
            continue
        ps = convert(w, p)
        if ps:
            grp = 'real' if ps == p else 'expanded'
            cases.append((grp, x['ctx_tail'], ps, w, -1))
            real_targets.add(w)
            real_ctx_words.add((x['ctx_tail'], w))

    # 2. Body text: split BY ORIGINAL SENTENCE FIRST (80% train sentences / 20% holdout sentences)
    unique_sents = list(dict.fromkeys(samples))
    rng = random.Random(42)
    sent_indices = list(range(len(unique_sents)))
    rng.shuffle(sent_indices)
    n_hold_sent = max(1, int(round(len(unique_sents) * 0.20)))
    hold_sent_set = set(sent_indices[:n_hold_sent])
    train_sent_set = set(sent_indices[n_hold_sent:])

    def extract_text_segs(sent_ids_set, seen_words):
        out = []
        for s_idx in sorted(sent_ids_set):
            line = unique_sents[s_idx]
            for m in re.finditer(r'(?=([\u4e00-\u9fff]{3}))', line):
                w = m[1]
                if w in seen_words or w in real_targets or not m.start() or w == '写回复':
                    continue
                ps = convert(w, [''] * 3)
                if ps:
                    ctx = line[max(0, m.start() - 16):m.start()]
                    if (ctx, w) in real_ctx_words:
                        continue
                    out.append((ctx, ps, w, s_idx))
                    seen_words.add(w)
        return out

    seen_text = set()
    train_segs = extract_text_segs(train_sent_set, seen_text)
    hold_segs = extract_text_segs(hold_sent_set, seen_text)
    rng.shuffle(train_segs)
    rng.shuffle(hold_segs)
    # Keep a generous balanced cap so build stays fast (~20-40s on RTX 4060).
    train_segs = train_segs[:600]
    hold_segs = hold_segs[:200]

    for ctx, ps, w, s_idx in train_segs:
        cases.append(('text_train', ctx, ps, w, s_idx))
    for ctx, ps, w, s_idx in hold_segs:
        cases.append(('text_holdout', ctx, ps, w, s_idx))
    cases.append(('case', '看，', ['xie', 'hui', 'fu'], '写回复', -2))
    cases.append(('cold', '看，', ['xie', 'hui', 'fu'], '写回复', -3))

    # Non-triggered short codes spot-check
    short_checks = [
        ('我是说', 'de', '的'),
        ('其实', 'wo', '我'),
        ('这个方案', 'wjd', '我觉得'),
        ('整体太亮', 'l', '了'),
        ('我们来', 'ceyx', '测一下'),
        ('然后', 'zheg', '这个'),
        ('代码', 'shengc', '生成'),
    ]

    print('counts:', Counter(c[0] for c in cases),
          f'unique_sents={len(unique_sents)} train_sents={len(train_sent_set)} hold_sents={len(hold_sent_set)}',
          flush=True)

    # Start 32-bit Rime child
    proc = subprocess.Popen(
        [str(INSTALL / 'python3' / 'python.exe'), '-B', '-X', 'utf8', str(Path(__file__).resolve()), 'child'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8',
    )

    assert opts['model'] == 2 and opts['lora'] == 1
    pred = npred.Predictor(2)
    idx = InitialIndex(pred)
    opening = ime_worker.opening_distribution(pred, opts)
    assert pred.active_lora and Path(pred.adapter_key[0]).resolve() == (ROOT / 'personal-2b.gguf').resolve()
    snapshots['model_name'] = pred.model_path.name
    snapshots['adapter_key'] = [str(pred.adapter_key[0]), int(pred.adapter_key[1])]
    print('LoRA verified:', snapshots['model_name'], snapshots['lora_sha12'], flush=True)

    records = []
    t_build_start = CLOCK()
    for i, (g, ctx, ps, w, s_idx) in enumerate(cases):
        st = CLOCK()
        if ctx:
            pred.capture_distribution = True
            pred.predict(ctx)
            dist = pred.distribution
        else:
            dist = opening
        dist_ms = (CLOCK() - st) * 1000.0

        code = ''.join(ps)
        ai = list(idx.spelling(code, *dist, 8, 2))
        missing = not ai
        used = {u.lstrip().lower() for u, p in ai}
        for u, n in vocab['phrases'].items():
            if g == 'cold' and u == '写回复':
                continue
            if u.lstrip().lower() not in used and idx.phrase_matches(u, code, 2):
                ai.append((u, min(0.5, 0.05 + n * 0.02)))
        ai = sorted(ai, key=lambda x: -x[1])[:8]

        st = CLOCK()
        head_items = []
        seen_h = set()
        if missing:
            for word, pr in idx.spelling(ps[0], *dist, 8, 2):
                ch = word.lstrip()
                if len(ch) == 1 and ps[0] in read[ch] and ch not in seen_h:
                    seen_h.add(ch)
                    head_items.append((ch, float(pr)))
                if len(head_items) == 2:
                    break
        head_ms = (CLOCK() - st) * 1000.0

        proc.stdin.write(json.dumps({
            'kind': 'combo',
            'args': [ctx, ps, ai, head_items, missing, g == 'cold'],
        }, ensure_ascii=False) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError('Rime child stopped')
        res = json.loads(line)
        if not res:
            continue
        res.update(
            group=g, ctx=ctx, parts=ps, target=w, sent_id=s_idx,
            trigger=missing, dist_ms=dist_ms, head_ms=head_ms,
            head_items=head_items,
        )
        records.append(res)
        if (i + 1) % 100 == 0 or (i + 1) == len(cases):
            print(f'  cached {i + 1}/{len(cases)} ({CLOCK() - t_build_start:.1f}s)', flush=True)

    short_records = []
    for ctx, code, expected in short_checks:
        pred.capture_distribution = True
        pred.predict(ctx)
        dist = pred.distribution
        ai = list(idx.spelling(code, *dist, 8, 2))
        proc.stdin.write(json.dumps({
            'kind': 'short_check', 'ctx': ctx, 'code': code, 'ai': ai,
        }, ensure_ascii=False) + '\n')
        proc.stdin.flush()
        res = json.loads(proc.stdout.readline())
        res.update(ctx=ctx, code=code, expected=expected)
        short_records.append(res)

    proc.stdin.close()
    proc.wait()

    payload = {
        'snapshots': snapshots,
        'live_weights': live_weights,
        'n_events_raw': len(events),
        'n_unique_sents': len(unique_sents),
        'n_train_sents': len(train_sent_set),
        'n_hold_sents': len(hold_sent_set),
        'records': records,
        'short_records': short_records,
    }
    with CACHE_PATH.open('wb') as f:
        pickle.dump(payload, f)
    print(f'Saved cache to {CACHE_PATH} ({len(records)} records, {CACHE_PATH.stat().st_size / 1024:.1f} KB)', flush=True)
    return payload


def _pack_padded(samples, dim):
    import numpy as np
    N = len(samples)
    max_L = max(len(x) for x, _ in samples)
    X_pad = np.zeros((N, max_L, dim), dtype=np.float32)
    mask = np.zeros((N, max_L), dtype=np.bool_)
    targets = np.zeros(N, dtype=np.int32)
    for i, (x, t) in enumerate(samples):
        L = len(x)
        X_pad[i, :L, :] = x
        mask[i, :L] = True
        targets[i] = t
    return X_pad, mask, targets


def _fit_mlp(X_tr, m_tr, t_tr, X_val, m_val, t_val, dim, hidden=24, epochs=80, batch_size=32, lr=0.06, l2=2e-3, seed=4, patience=18):
    import numpy as np
    N = len(t_tr)
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((dim, hidden)) * 0.15).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np.zeros(hidden, dtype=np.float32)
    b2 = np.float32(0.0)

    m_W1, v_W1 = np.zeros_like(W1), np.zeros_like(W1)
    m_b1, v_b1 = np.zeros_like(b1), np.zeros_like(b1)
    m_w2, v_w2 = np.zeros_like(w2), np.zeros_like(w2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_val = -1e9
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            Xb = X_tr[idx]
            mb = m_tr[idx]
            tb = t_tr[idx]
            B = len(idx)
            h = np.tanh(Xb @ W1 + b1)
            logits = np.where(mb, h @ w2 + b2, -1e9)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.where(mb, np.exp(logits), 0.0)
            probs = ex / ex.sum(axis=1, keepdims=True)
            probs[np.arange(B), tb] -= 1.0

            g_w2 = np.einsum('bl,blh->h', probs, h) / B + l2 * w2
            g_h = probs[:, :, None] * w2[None, None, :]
            g_z = g_h * (1.0 - h * h)
            g_W1 = np.einsum('blh,bld->dh', g_z, Xb) / B + l2 * W1
            g_b1 = g_z.sum(axis=(0, 1)) / B

            step += 1
            for param, grad, m_arr, v_arr in (
                (W1, g_W1, m_W1, v_W1),
                (b1, g_b1, m_b1, v_b1),
                (w2, g_w2, m_w2, v_w2),
            ):
                m_arr *= beta1
                m_arr += (1.0 - beta1) * grad
                v_arr *= beta2
                v_arr += (1.0 - beta2) * (grad * grad)
                mh = m_arr / (1.0 - beta1 ** step)
                vh = v_arr / (1.0 - beta2 ** step)
                param -= lr * mh / (np.sqrt(vh) + eps)

        # Evaluate validation loss (negative CE) + accuracy
        h_v = np.tanh(X_val @ W1 + b1)
        lg_v = np.where(m_val, h_v @ w2 + b2, -1e9)
        lg_v -= lg_v.max(axis=1, keepdims=True)
        ex_v = np.where(m_val, np.exp(lg_v), 0.0)
        p_v = ex_v / ex_v.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(p_v[np.arange(len(t_val)), t_val], 1e-12, 1.0)).mean()
        acc = float((np.argmax(lg_v, axis=1) == t_val).mean())
        score = acc - 0.05 * nll
        if score > best_val + 1e-6:
            best_val = score
            best_ep = ep + 1
            best_state = (W1.copy(), b1.copy(), w2.copy(), float(b2))
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    return best_state, best_ep


def _score_and_rank(state, cands, feats, recent_explicit=None):
    import numpy as np
    if not cands:
        return [], {}
    W1, b1, w2, b2 = state
    X = np.asarray(feats, dtype=np.float32)
    scores = np.tanh(X @ W1 + b1) @ w2 + b2
    sc_list = [float(s) for s in scores]
    order = sorted(range(len(cands)), key=lambda i: (-round(sc_list[i], 9), cands[i]))
    top8 = [cands[i] for i in order[:8]]
    if recent_explicit and recent_explicit in cands and recent_explicit not in top8:
        top8[-1] = recent_explicit
    sc_map = {w: round(s, 9) for w, s in zip(cands, sc_list)}
    return top8, sc_map


def _train_and_eval(payload):
    import numpy as np
    lw = payload['live_weights']
    state_A = (
        np.asarray(lw['mlp_W1'], dtype=np.float32),
        np.asarray(lw['mlp_b1'], dtype=np.float32),
        np.asarray(lw['mlp_w2'], dtype=np.float32),
        float(lw['mlp_b2']),
    )
    records = payload['records']
    print('\n=== SNAPSHOTS ===')
    print(json.dumps(payload['snapshots'], ensure_ascii=False, indent=2))
    print('Group counts:', Counter(r['group'] for r in records))
    print('Sentences: total=%d train=%d holdout=%d' % (
        payload['n_unique_sents'], payload['n_train_sents'], payload['n_hold_sents']))

    # 1. Verify cold '写回复' combo features distinguish the 4 combos
    cold_rec = next(r for r in records if r['group'] == 'cold')
    print('\n=== COLD "看，+ xie hui fu" COMBO FEATURE CHECK ===')
    print('head_items:', cold_rec['head_items'])
    print('tail_page[:2]:', cold_rec['tail_page'])
    for w, f27 in zip(cold_rec['u_combo'], cold_rec['f_combo_27']):
        if w in cold_rec['combo_meta'] or w in ('些回复', '写回复', '协会'):
            print(f'  {w:4s}  dim26(head_log)={f27[25]:.4f}  dim27(tail_rinv)={f27[26]:.4f}  in_base={w in cold_rec["u_base"]}')

    # 2. Build train/val split from text_train ONLY (split by sentence ID!)
    tr_recs = [r for r in records if r['group'] == 'text_train' and r['target'] in r['u_combo']]
    tr_sids = sorted({r['sent_id'] for r in tr_recs})
    rng = random.Random(101)
    rng.shuffle(tr_sids)
    n_val_s = max(1, int(round(len(tr_sids) * 0.20)))
    val_sids = set(tr_sids[:n_val_s])
    fit_recs = [r for r in tr_recs if r['sent_id'] not in val_sids]
    val_recs = [r for r in tr_recs if r['sent_id'] in val_sids]
    print(f'\n=== TRAINING DATA (text_train in-pool only, no target injection) ===')
    print(f'  text_train total={sum(r["group"]=="text_train" for r in records)}, in_pool={len(tr_recs)}, '
          f'fit={len(fit_recs)} ({len(tr_sids)-n_val_s} sents), val={len(val_recs)} ({n_val_s} sents)')

    s25_fit = [(r['f_combo_25'], r['u_combo'].index(r['target'])) for r in fit_recs]
    s25_val = [(r['f_combo_25'], r['u_combo'].index(r['target'])) for r in val_recs]
    s27_fit = [(r['f_combo_27'], r['u_combo'].index(r['target'])) for r in fit_recs]
    s27_val = [(r['f_combo_27'], r['u_combo'].index(r['target'])) for r in val_recs]

    X25_tr, m25_tr, t25_tr = _pack_padded(s25_fit, 25)
    X25_va, m25_va, t25_va = _pack_padded(s25_val, 25)
    X27_tr, m27_tr, t27_tr = _pack_padded(s27_fit, 27)
    X27_va, m27_va, t27_va = _pack_padded(s27_val, 27)

    seeds = [4, 14, 24]
    models_B = {}
    models_C = {}
    for sd in seeds:
        stB, epB = _fit_mlp(X25_tr, m25_tr, t25_tr, X25_va, m25_va, t25_va, dim=25, hidden=24, seed=sd)
        stC, epC = _fit_mlp(X27_tr, m27_tr, t27_tr, X27_va, m27_va, t27_va, dim=27, hidden=24, seed=sd)
        models_B[sd] = (stB, epB)
        models_C[sd] = (stC, epC)
        print(f'  seed={sd}: B_best_ep={epB}, C_best_ep={epC}')

    # 3. Evaluate A, B, C across all groups and seeds
    def eval_group(group, only_trigger=False):
        rr = [r for r in records if r['group'] == group and (not only_trigger or r['trigger'])]
        if not rr:
            return None
        n = len(rr)
        a_pool = sum(r['target'] in r['u_base'] for r in rr)
        bc_pool = sum(r['target'] in r['u_combo'] for r in rr)

        a_t1, a_t8 = 0, 0
        a_top1_list = []
        for r in rr:
            top8, _ = _score_and_rank(state_A, r['u_base'], r['f_base_25'], r.get('recent_explicit'))
            a_top1_list.append(top8[0] if top8 else '')
            a_t1 += int(top8 and top8[0] == r['target'])
            a_t8 += int(r['target'] in top8)

        def eval_model(state):
            t1 = t8 = winA = lossA = new1 = new8 = tie_cnt = multi_cnt = 0
            top1_list = []
            for i, r in enumerate(rr):
                top8, sc_map = _score_and_rank(state, r['u_combo'], r['f_combo_27'] if state[0].shape[0] == 27 else r['f_combo_25'], r.get('recent_explicit'))
                p1 = top8[0] if top8 else ''
                top1_list.append(p1)
                ok1 = (p1 == r['target'])
                okA = (a_top1_list[i] == r['target'])
                t1 += int(ok1)
                t8 += int(r['target'] in top8)
                winA += int((not okA) and ok1)
                lossA += int(okA and (not ok1))
                in_new = (r['target'] in r['u_combo']) and (r['target'] not in r['u_base'])
                new1 += int(in_new and ok1)
                new8 += int(in_new and (r['target'] in top8))
                new_words = [w for w in r['u_combo'] if w not in r['u_base']]
                if len(new_words) > 1:
                    multi_cnt += 1
                    vals = {round(sc_map[w], 6) for w in new_words}
                    if len(vals) == 1:
                        tie_cnt += 1
            return dict(t1=t1, t8=t8, winA=winA, lossA=lossA, new1=new1, new8=new8,
                        tie_cnt=tie_cnt, multi_cnt=multi_cnt, top1_list=top1_list)

        b_res = [eval_model(models_B[sd][0]) for sd in seeds]
        c_res = [eval_model(models_C[sd][0]) for sd in seeds]
        # C vs B win/loss averaged across seeds
        cb_win = sum(sum((b['top1_list'][i] != rr[i]['target']) and (c['top1_list'][i] == rr[i]['target']) for i in range(n)) for b, c in zip(b_res, c_res)) / len(seeds)
        cb_loss = sum(sum((b['top1_list'][i] == rr[i]['target']) and (c['top1_list'][i] != rr[i]['target']) for i in range(n)) for b, c in zip(b_res, c_res)) / len(seeds)

        def avg(lst, k):
            return sum(x[k] for x in lst) / len(lst)

        return {
            'group': group,
            'subset': 'trigger' if only_trigger else 'all',
            'n': n,
            'pool_A': a_pool,
            'pool_BC': bc_pool,
            'A_t1': a_t1, 'A_t8': a_t8,
            'B_t1_mean': round(avg(b_res, 't1'), 2),
            'B_t1_range': [min(x['t1'] for x in b_res), max(x['t1'] for x in b_res)],
            'B_t8_mean': round(avg(b_res, 't8'), 2),
            'B_winA': round(avg(b_res, 'winA'), 2), 'B_lossA': round(avg(b_res, 'lossA'), 2),
            'B_new1': round(avg(b_res, 'new1'), 2), 'B_new8': round(avg(b_res, 'new8'), 2),
            'B_tie': f'{round(avg(b_res, "tie_cnt"), 1)}/{b_res[0]["multi_cnt"]}',
            'C_t1_mean': round(avg(c_res, 't1'), 2),
            'C_t1_range': [min(x['t1'] for x in c_res), max(x['t1'] for x in c_res)],
            'C_t8_mean': round(avg(c_res, 't8'), 2),
            'C_winA': round(avg(c_res, 'winA'), 2), 'C_lossA': round(avg(c_res, 'lossA'), 2),
            'C_new1': round(avg(c_res, 'new1'), 2), 'C_new8': round(avg(c_res, 'new8'), 2),
            'C_tie': f'{round(avg(c_res, "tie_cnt"), 1)}/{c_res[0]["multi_cnt"]}',
            'C_vs_B_win': round(cb_win, 2), 'C_vs_B_loss': round(cb_loss, 2),
        }

    print('\n=== EVALUATION SUMMARY (A=frozen 25d, B=combo+retrain 25d, C=combo+retrain 27d; seeds=[4,14,24]) ===')
    all_summaries = []
    for grp in ('real', 'expanded', 'text_holdout'):
        for trig in (False, True):
            s = eval_group(grp, trig)
            if s:
                all_summaries.append(s)
                print(json.dumps(s, ensure_ascii=False))

    # 4. Special case: '看，+ xie hui fu' (personalized & cold)
    print('\n=== CASE: "看，+ xie hui fu" ===')
    case_details = {}
    for g in ('case', 'cold'):
        r = next(x for x in records if x['group'] == g)
        a_top8, a_sc = _score_and_rank(state_A, r['u_base'], r['f_base_25'], r.get('recent_explicit'))
        b_top8, b_sc = _score_and_rank(models_B[4][0], r['u_combo'], r['f_combo_25'], r.get('recent_explicit'))
        c_top8, c_sc = _score_and_rank(models_C[4][0], r['u_combo'], r['f_combo_27'], r.get('recent_explicit'))
        print(f'[{g}] A_rank={a_top8.index("写回复")+1 if "写回复" in a_top8 else "MISS"} top5={a_top8[:5]}')
        print(f'[{g}] B(s4)_rank={b_top8.index("写回复")+1 if "写回复" in b_top8 else "MISS"} top5={[(w, round(b_sc[w], 3)) for w in b_top8[:5]]}')
        print(f'[{g}] C(s4)_rank={c_top8.index("写回复")+1 if "写回复" in c_top8 else "MISS"} top5={[(w, round(c_sc[w], 3)) for w in c_top8[:5]]}')
        # All 3 seeds ranks for B and C
        b_ranks = [_score_and_rank(models_B[sd][0], r['u_combo'], r['f_combo_25'], r.get('recent_explicit'))[0] for sd in seeds]
        c_ranks = [_score_and_rank(models_C[sd][0], r['u_combo'], r['f_combo_27'], r.get('recent_explicit'))[0] for sd in seeds]
        print(f'[{g}] B_all_seeds_rank={[t.index("写回复")+1 if "写回复" in t else -1 for t in b_ranks]} '
              f'C_all_seeds_rank={[t.index("写回复")+1 if "写回复" in t else -1 for t in c_ranks]}')
        # Show combo scores distinguishing power on cold
        if g == 'cold':
            cwords = list(r['combo_meta'].keys())
            print('  cold combo scores B(s4):', [(w, round(b_sc[w], 4)) for w in cwords])
            print('  cold combo scores C(s4):', [(w, round(c_sc[w], 4)) for w in cwords])
        case_details[g] = {
            'A_top5': a_top8[:5],
            'B_top5_s4': b_top8[:5],
            'C_top5_s4': c_top8[:5],
            'B_ranks': [t.index('写回复') + 1 if '写回复' in t else -1 for t in b_ranks],
            'C_ranks': [t.index('写回复') + 1 if '写回复' in t else -1 for t in c_ranks],
        }

    # 5. Non-triggered short codes check (A vs B/C seed 4)
    print('\n=== NON-TRIGGERED SHORT CODE SPOT CHECK ===')
    short_out = []
    for sr in payload['short_records']:
        uc = sr['u_cands']
        f25 = sr['u_feats_25']
        f27 = [list(x) + [0.0, 0.0] for x in f25]
        a_t, _ = _score_and_rank(state_A, uc, f25, sr.get('recent_explicit'))
        b_t, _ = _score_and_rank(models_B[4][0], uc, f25, sr.get('recent_explicit'))
        c_t, _ = _score_and_rank(models_C[4][0], uc, f27, sr.get('recent_explicit'))
        row = {
            'code': sr['code'], 'expected': sr['expected'],
            'A1': a_t[0] if a_t else '', 'B1': b_t[0] if b_t else '', 'C1': c_t[0] if c_t else '',
            'A_ok': bool(a_t and a_t[0] == sr['expected']),
            'B_ok': bool(b_t and b_t[0] == sr['expected']),
            'C_ok': bool(c_t and c_t[0] == sr['expected']),
        }
        short_out.append(row)
        print(' ', json.dumps(row, ensure_ascii=False))

    # 6. Incremental latency summary (offline CPU/Rime, NOT UI/key-wait)
    trig_recs = [r for r in records if r['trigger']]
    lat = {}
    for k in ('dist_ms', 'head_ms', 'tail_ms', 'rank_base_ms', 'rank_combo_ms'):
        vals = [r[k] for r in trig_recs]
        lat[k] = [round(float(np.percentile(vals, 50)), 3), round(float(np.percentile(vals, 95)), 3)]
    extra_vals = [r['head_ms'] + r['tail_ms'] + r['rank_combo_ms'] - r['rank_base_ms'] for r in trig_recs]
    total_vals = [r['dist_ms'] + r['head_ms'] + r['tail_ms'] + r['rank_combo_ms'] for r in trig_recs]
    lat['extra_ms'] = [round(float(np.percentile(extra_vals, 50)), 3), round(float(np.percentile(extra_vals, 95)), 3)]
    lat['total_ms'] = [round(float(np.percentile(total_vals, 50)), 3), round(float(np.percentile(total_vals, 95)), 3)]
    lat['under_30ms'] = f'{sum(v <= 30.0 for v in total_vals)}/{len(total_vals)}'
    lat['under_50ms'] = f'{sum(v <= 50.0 for v in total_vals)}/{len(total_vals)}'
    print('\n=== INCREMENTAL LATENCY (offline triggered subset n=%d; excludes UI & key wait) ===' % len(trig_recs))
    print(json.dumps(lat, ensure_ascii=False, indent=2))

    # 7. Check learned dim 26/27 weight magnitudes in C
    W1_c = models_C[4][0][0]
    w2_c = models_C[4][0][2]
    print('\n=== C(seed=4) W1 ROW L2 NORMS (dim26/27 vs avg 1..25) ===')
    norms = np.linalg.norm(W1_c, axis=1)
    print(f'  avg_1_25={norms[:25].mean():.4f}  dim26(head_log)={norms[25]:.4f}  dim27(tail_rinv)={norms[26]:.4f}')

    RESULT_PATH.write_text(json.dumps({
        'snapshots': payload['snapshots'],
        'summaries': all_summaries,
        'cases': case_details,
        'short_checks': short_out,
        'latency': lat,
    }, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'\nSaved summary JSON to {RESULT_PATH}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='run')
    ap.add_argument('--from-cache', action='store_true')
    args = ap.parse_args()
    if args.mode == 'child':
        _child_main()
        return
    if args.from_cache and CACHE_PATH.exists():
        with CACHE_PATH.open('rb') as f:
            payload = pickle.load(f)
    else:
        payload = _build_cache()
    _train_and_eval(payload)


if __name__ == '__main__':
    main()
