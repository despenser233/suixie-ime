"""Paired seed replication for Qwen3.5-2B LoRA B (0.0003) vs D (0.0007) across seeds 42, 43, 44.

Addresses Codex 21:42 review:
  1. Copies live ranker_weights.json once into frozen_ranker_weights.json and logs its SHA-256.
  2. Reuses existing seed-42 lora_B.gguf / lora_D.gguf; trains paired seeds 43 and 44 from scratch.
  3. Replays PersonalMemory using event timestamp (now=r['ts']) so recency decay is identical across groups.
  4. Evaluates B42, D42, B43, D43, B44, D44 on the exact same frozen 25d FP32 MLP and cached 32-bit Rime.
  5. Strict isolation: never touches live personal-2b.gguf, ranker_weights.json, or user data.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_lora_bd_seeds.py --train
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_lora_bd_seeds.py --eval
"""
import argparse
import hashlib
import json
import os
import pickle
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_lora_lr'
SNAP_PATH = BENCH_DIR / 'learning_samples_20261219_0131.txt'
RIME_CACHE = OUT_DIR / 'rime_cache.pkl'
LIVE_WEIGHTS = ROOT / 'ranker_weights.json'
FROZEN_WEIGHTS = OUT_DIR / 'frozen_ranker_weights.json'
SEED_META = OUT_DIR / 'bd_seeds_meta.json'
SEED_RESULT = OUT_DIR / 'bd_seeds_result.json'

LR_MAP = {'B': 0.0003, 'D': 0.0007}
SEEDS = (42, 43, 44)


def sha12(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def ensure_frozen_weights():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not FROZEN_WEIGHTS.exists():
        shutil.copy2(LIVE_WEIGHTS, FROZEN_WEIGHTS)
    return sha12(FROZEN_WEIGHTS)


def adapter_path(tag, seed):
    if seed == 42:
        return OUT_DIR / f'lora_{tag}.gguf'
    return OUT_DIR / f'lora_{tag}_s{seed}.gguf'


def cmd_train():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'llama.cpp-b13171' / 'gguf-py'))
    import learning as L
    import torch
    from torch import nn
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    import gguf

    frozen_sha = ensure_frozen_weights()
    meta = json.loads(SEED_META.read_text(encoding='utf8')) if SEED_META.exists() else {}
    meta['frozen_mlp_sha12'] = frozen_sha
    meta.setdefault('adapters', {})

    train_lines = L.clean(SNAP_PATH.read_text(encoding='utf8'))
    base_path = ROOT / 'Qwen3.5-2B-Base'
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    enc = [tok.encode(s, add_special_tokens=False) for s in train_lines]
    enc = [ids for ids in enc if len(ids) >= 3]
    base_blocks = [ids[i:i + 80] for ids in enc for i in range(0, len(ids) - 1, 79)]

    # Register existing seed-42 adapters
    for tag in ('B', 'D'):
        p = adapter_path(tag, 42)
        if p.exists():
            meta['adapters'][f'{tag}42'] = {'tag': tag, 'seed': 42, 'lr': LR_MAP[tag], 'sha12': sha12(p), 'reused': True}

    to_train = []
    for seed in (43, 44):
        for tag in ('B', 'D'):
            p = adapter_path(tag, seed)
            if not p.exists():
                to_train.append((seed, tag, p))
            else:
                meta['adapters'][f'{tag}{seed}'] = {'tag': tag, 'seed': seed, 'lr': LR_MAP[tag], 'sha12': sha12(p), 'reused': True}

    if not to_train:
        SEED_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')
        print('All seed adapters already exist.', flush=True)
        return

    model = Qwen3_5ForCausalLM.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16,
        device_map='cuda', use_kernels=False, attn_implementation='sdpa'
    )
    model.requires_grad_(False).eval()
    n_layers = len(model.model.layers)
    orig_downs = {i: model.model.layers[i].mlp.down_proj for i in range(n_layers - 4, n_layers)}
    rank = 8
    batch_size = 4

    class Delta(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = nn.Linear(base.in_features, rank, bias=False, device='cuda')
            self.b = nn.Linear(rank, base.out_features, bias=False, device='cuda')
            nn.init.zeros_(self.b.weight)

        def forward(self, x):
            return self.base(x) + self.b(self.a(x.float())).to(x.dtype)

    def batch_loss(batch):
        m = max(len(x) for x in batch)
        ids = torch.full((len(batch), m), pad_id, dtype=torch.long, device='cuda')
        mask = torch.zeros((len(batch), m), dtype=torch.long, device='cuda')
        labels = torch.full((len(batch), m), -100, dtype=torch.long, device='cuda')
        for r, seq in enumerate(batch):
            n = len(seq)
            t = torch.tensor(seq, dtype=torch.long, device='cuda')
            ids[r, :n] = t
            mask[r, :n] = 1
            labels[r, :n] = t
        return model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss

    for seed, tag, out_gguf in to_train:
        lr = LR_MAP[tag]
        torch.manual_seed(seed)
        random.seed(seed)
        blocks = list(base_blocks)
        random.shuffle(blocks)
        schedule = (blocks if len(blocks) > 400 else (blocks * 2)[:400])[:1000]

        layers = {}
        for i, base in orig_downs.items():
            d = Delta(base)
            model.model.layers[i].mlp.down_proj = d
            layers[i] = d
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

        t0 = time.perf_counter()
        steps = 0
        for start in range(0, len(schedule), batch_size):
            opt.zero_grad(set_to_none=True)
            v = batch_loss(schedule[start:start + batch_size])
            if not torch.isfinite(v):
                raise ValueError(f'non-finite loss for {tag}{seed}')
            v.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
        torch.cuda.synchronize()
        train_sec = round(time.perf_counter() - t0, 2)

        tmp = out_gguf.with_suffix('.partial')
        w = gguf.GGUFWriter(tmp, 'qwen35')
        w.add_type('adapter')
        w.add_string('adapter.type', 'lora')
        w.add_float32('adapter.lora.alpha', float(rank))
        for i, m in layers.items():
            for k, layer in [('a', m.a), ('b', m.b)]:
                w.add_tensor(f'blk.{i}.ffn_down.weight.lora_{k}', layer.weight.detach().cpu().half().numpy())
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        tmp.replace(out_gguf)
        digest = sha12(out_gguf)
        meta['adapters'][f'{tag}{seed}'] = {
            'tag': tag, 'seed': seed, 'lr': lr, 'steps': steps,
            'train_sec': train_sec, 'sha12': digest, 'reused': False,
        }
        print(f'[{tag}{seed}] lr={lr} steps={steps} train_sec={train_sec}s sha12={digest}', flush=True)
        SEED_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')


def cmd_eval():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    frozen_sha = ensure_frozen_weights()
    with RIME_CACHE.open('rb') as f:
        cache = pickle.load(f)
    rows = cache['rows']
    n = len(rows)

    offline = shadow_eval.OfflineRankerBundle(weights_path=str(FROZEN_WEIGHTS))
    if not offline.maybe_reload():
        raise RuntimeError(f'Failed to load frozen MLP weights: {FROZEN_WEIGHTS}')
    print(f'Loaded FROZEN 25d MLP sha12={frozen_sha}, rows={n}', flush=True)

    engine = Predictor(2)
    index = InitialIndex(engine)
    results = {}
    try:
        # Warmup
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        for seed in SEEDS:
            for tag in ('B', 'D'):
                label = f'{tag}{seed}'
                ap = adapter_path(tag, seed)
                engine.adapter(ap)
                digest = sha12(ap)
                print(f'[{label}] adapter={ap.name} sha12={digest}', flush=True)

                mem = rerank.PersonalMemory()
                prev_ctx = None
                t1 = t3 = t8 = miss = post_n = post_t1 = 0
                hits_vec = []
                post_vec = []
                for r in rows:
                    ctx = r['ctx_tail']
                    code = r['code']
                    pre = r['preedit']
                    target = r['target']
                    rime_cands = r['rime_cands']
                    ts = float(r['ts'])

                    if ctx != prev_ctx:
                        engine.reset()
                        engine.capture_distribution = True
                        engine.predict(ctx if ctx else '。')
                        dist = engine.distribution
                        prev_ctx = ctx
                    ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []

                    u_cands, meta = shadow_eval.build_raw_union(
                        ai_items, rime_cands, code, False, ctx, mem, True, pre, count=8
                    )
                    if u_cands:
                        _, _, u_feats = shadow_eval.extract_shared_features(
                            (), u_cands, ai_items, rime_cands, pre, meta['norm_code'],
                            meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
                        )
                        scores = offline.score_mlp(u_feats) or [0.0] * len(u_cands)
                        order = sorted(range(len(u_cands)), key=lambda i: (-scores[i], i))
                        cand_texts = [u_cands[i].lstrip() for i in order[:8]]
                    else:
                        cand_texts = []
                    try:
                        rk = cand_texts.index(target) + 1
                    except ValueError:
                        rk = 0

                    if rk == 0:
                        miss += 1
                    else:
                        if rk == 1:
                            t1 += 1
                        if rk <= 3:
                            t3 += 1
                        if rk <= 8:
                            t8 += 1
                    hits_vec.append(1 if rk == 1 else 0)
                    if r.get('after_live_lora'):
                        post_n += 1
                        if rk == 1:
                            post_t1 += 1
                        post_vec.append(1 if rk == 1 else 0)
                    else:
                        post_vec.append(None)

                    delta = 2 if r.get('is_paging') else 1
                    mem.record(code, target, ctx, now=ts, delta=delta)

                results[label] = {
                    'tag': tag,
                    'seed': seed,
                    'lr': LR_MAP[tag],
                    'sha12': digest,
                    'n': n,
                    'top1': t1,
                    'top1_pct': round(100.0 * t1 / max(1, n), 2),
                    'top3': t3,
                    'top8': t8,
                    'miss': miss,
                    'post_n': post_n,
                    'post_t1': post_t1,
                    'post_pct': round(100.0 * post_t1 / max(1, post_n), 2),
                    'hits_vec': hits_vec,
                    'post_vec': post_vec,
                }
                print(
                    f'[{label}] Top1={t1}/{n} ({results[label]["top1_pct"]}%) Top3={t3} Top8={t8} miss={miss} post1401={post_t1}/{post_n} ({results[label]["post_pct"]}%)',
                    flush=True
                )
                prev_ctx = None
                engine.reset()
                engine.distribution = None
    finally:
        engine.close()

    # Paired D vs B summary per seed
    pairs = {}
    for seed in SEEDS:
        b = results[f'B{seed}']
        d = results[f'D{seed}']
        w = sum(1 for bv, dv in zip(b['hits_vec'], d['hits_vec']) if dv and not bv)
        l = sum(1 for bv, dv in zip(b['hits_vec'], d['hits_vec']) if bv and not dv)
        pairs[str(seed)] = {
            'd_vs_b_win': w,
            'd_vs_b_loss': l,
            'd_vs_b_net': w - l,
            'post_d_vs_b_net': d['post_t1'] - b['post_t1'],
        }
        print(f'SEED {seed}: D vs B = +{w}/-{l} (net={w-l:+d}), post1401 net={d["post_t1"]-b["post_t1"]:+d}', flush=True)

    # Strip large vectors before saving clean summary JSON
    clean_res = {
        k: {kk: vv for kk, vv in v.items() if kk not in ('hits_vec', 'post_vec')}
        for k, v in results.items()
    }
    payload = {
        'frozen_mlp_sha12': frozen_sha,
        'results': clean_res,
        'pairs': pairs,
    }
    SEED_RESULT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf8')
    print('SAVED:', SEED_RESULT, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--eval', action='store_true')
    args = ap.parse_args()
    if args.train:
        cmd_train()
    if args.eval:
        cmd_eval()


if __name__ == '__main__':
    main()
