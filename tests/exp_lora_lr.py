"""Isolated Qwen3.5-2B LoRA learning rate sweep on real held-out data.

Strict isolation:
  - Uses pre-eval snapshot: %LOCALAPPDATA%\\SuixieIME\\bench\\learning_samples_20261219_0131.txt (453 lines)
  - Held-out text loss: 203 new lines in E:\\AI\\local\\learning_samples.txt not in snapshot
  - Held-out replay events: shadow_events.jsonl strictly after 2026-12-19 01:31:00
  - Outputs only to %LOCALAPPDATA%\\SuixieIME\\bench\\exp_lora_lr\\
  - Never modifies live personal-2b.gguf, ranker_weights.json, or any user data file.

Usage:
  1) Cache real 32-bit Rime candidates:
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_lora_lr.py --cache-rime
  2) Train selected LoRA groups (also computes OFF held-out token loss):
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_lora_lr.py --train B,C
  3) Evaluate selected groups with real 2B Vulkan + 25d FP32 MLP:
     .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_lora_lr.py --eval OFF,B,C,LIVE
"""
import argparse
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
PLUGIN_DIR = PLUGIN_ROOT / 'input_methods' / 'suixie'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_lora_lr'
SNAP_PATH = BENCH_DIR / 'learning_samples_20261219_0131.txt'
CUR_SAMPLES_PATH = ROOT / 'learning_samples.txt'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'
LIVE_LORA_PATH = ROOT / 'personal-2b.gguf'
LIVE_WEIGHTS_PATH = ROOT / 'ranker_weights.json'
RIME_CACHE_PATH = OUT_DIR / 'rime_cache.pkl'

CUTOFF_TS = datetime(2026, 12, 19, 1, 31, 0).timestamp()
LIVE_LORA_TS = datetime(2026, 12, 19, 14, 1, 47).timestamp()

LR_MAP = {
    'A': 0.0001,
    'B': 0.0003,
    'C': 0.0005,
    'D': 0.0007,
    'E': 0.0010,
}


def sha12(path):
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def is_zh_event(ev):
    code = (ev.get('norm_code') or ev.get('code') or '').strip().lower()
    target = (ev.get('target') or '').strip()
    if not code or not target or ev.get('is_undo'):
        return False
    if not re.fullmatch(r'[a-z]+', code):
        return False
    if not any('\u4e00' <= c <= '\u9fff' for c in target):
        return False
    return True


def _run_rime_cache_worker(out_path):
    """Run inside 32-bit PIME Python to collect raw Rime candidates for held-out events."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from input_methods.suixie import rime_engine

    eng = rime_engine.Engine(ephemeral=True)
    def query_rime(code):
        eng.step('clear', 2, 8, False)
        pre = ''
        page = []
        for ch in code:
            _, pre, page = eng.step(ord(ch), 2, 8, False)
        eng.step('clear', 2, 8, False)
        return list(page or []), pre or ''

    if True:

        rows = []
        skipped_before = 0
        skipped_non_zh = 0
        with EVENTS_PATH.open(encoding='utf8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                ts = float(ev.get('ts') or 0.0)
                if ts <= CUTOFF_TS:
                    skipped_before += 1
                    continue
                if not is_zh_event(ev):
                    skipped_non_zh += 1
                    continue
                code = (ev.get('norm_code') or ev.get('code') or '').strip().lower()
                cands, preedit = query_rime(code)
                # Normalize candidate text list
                norm_cands = []
                for c in cands:
                    if isinstance(c, dict):
                        norm_cands.append(c.get('text') or '')
                    elif isinstance(c, (list, tuple)):
                        norm_cands.append(str(c[0]))
                    else:
                        norm_cands.append(str(c))
                rows.append({
                    'event_id': ev.get('event_id'),
                    'replaces_event_id': ev.get('replaces_event_id'),
                    'ts': ts,
                    'code': code,
                    'ctx_tail': ev.get('ctx_tail') or '',
                    'target': (ev.get('target') or '').strip(),
                    'chosen_idx': ev.get('chosen_idx'),
                    'pick_tier': ev.get('pick_tier'),
                    'is_paging': bool(ev.get('is_paging')),
                    'scenario': ev.get('scenario') or '',
                    'rime_cands': norm_cands,
                    'preedit': preedit,
                    'after_live_lora': ts > LIVE_LORA_TS,
                })
        meta = {
            'cutoff_ts': CUTOFF_TS,
            'live_lora_ts': LIVE_LORA_TS,
            'kept': len(rows),
            'skipped_before': skipped_before,
            'skipped_non_zh': skipped_non_zh,
            'min_ts': min((r['ts'] for r in rows), default=0.0),
            'max_ts': max((r['ts'] for r in rows), default=0.0),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'wb') as out:
            pickle.dump({'meta': meta, 'rows': rows}, out)
        print(json.dumps(meta, ensure_ascii=False))


def cmd_cache_rime():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Run the 32-bit Rime helper via PIME python3
    helper = (
        f"import sys; sys.path.insert(0, r'{ROOT}'); sys.path.insert(0, r'{ROOT / 'tests'}'); "
        f"import exp_lora_lr; exp_lora_lr._run_rime_cache_worker(r'{RIME_CACHE_PATH}')"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        cwd=str(ROOT), capture_output=True, text=True, encoding='utf8'
    )
    if res.returncode != 0:
        print('RIME CACHE FAILED:', res.stdout, res.stderr)
        raise SystemExit(res.returncode)
    print('RIME CACHE OK:', res.stdout.strip())


def cmd_train(tags):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'llama.cpp-b13171' / 'gguf-py'))
    import learning as L
    import torch
    from torch import nn
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    import gguf

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap_raw = SNAP_PATH.read_text(encoding='utf8')
    cur_raw = CUR_SAMPLES_PATH.read_text(encoding='utf8')
    train_lines = L.clean(snap_raw)
    cur_lines = L.clean(cur_raw)
    snap_set = set(train_lines)
    holdout_lines = [s for s in cur_lines if s not in snap_set]

    base_path = ROOT / 'Qwen3.5-2B-Base'
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def encode_blocks(lines):
        enc = [tok.encode(s, add_special_tokens=False) for s in lines]
        enc = [ids for ids in enc if len(ids) >= 3]
        return [ids[i:i + 80] for ids in enc for i in range(0, len(ids) - 1, 79)]

    # Build train blocks identically to train_personal.py
    random.seed(42)
    train_blocks = encode_blocks(train_lines)
    random.shuffle(train_blocks)
    schedule = (train_blocks if len(train_blocks) > 400 else (train_blocks * 2)[:400])[:1000]
    holdout_blocks = encode_blocks(holdout_lines)

    meta_path = OUT_DIR / 'train_meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf8')) if meta_path.exists() else {}
    meta['data'] = {
        'snap_raw_lines': len(snap_raw.splitlines()),
        'train_clean_lines': len(train_lines),
        'train_blocks': len(train_blocks),
        'schedule_samples': len(schedule),
        'cur_raw_lines': len(cur_raw.splitlines()),
        'cur_clean_lines': len(cur_lines),
        'holdout_lines': len(holdout_lines),
        'holdout_blocks': len(holdout_blocks),
        'batch_size': 4,
        'rank': 8,
        'seed': 42,
    }
    meta.setdefault('groups', {})

    model = Qwen3_5ForCausalLM.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16,
        device_map='cuda', use_kernels=False, attn_implementation='sdpa'
    )
    model.requires_grad_(False).eval()
    n_layers = len(model.model.layers)
    orig_downs = {i: model.model.layers[i].mlp.down_proj for i in range(n_layers - 4, n_layers)}

    def batch_loss(batch):
        if isinstance(batch[0], int):
            batch = [batch]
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

    @torch.no_grad()
    def eval_holdout_loss():
        total_loss = 0.0
        total_tokens = 0
        for seq in holdout_blocks:
            n_tok = max(1, len(seq) - 1)
            l = batch_loss(seq).item()
            total_loss += l * n_tok
            total_tokens += n_tok
        return total_loss / max(1, total_tokens), total_tokens

    # Always compute OFF holdout token loss if missing
    if 'OFF' not in meta['groups']:
        for i, base in orig_downs.items():
            model.model.layers[i].mlp.down_proj = base
        off_loss, n_tok = eval_holdout_loss()
        meta['groups']['OFF'] = {
            'lr': 0.0,
            'holdout_token_loss': off_loss,
            'holdout_tokens': n_tok,
            'train_sec': 0.0,
            'steps': 0,
            'gguf': None,
            'sha12': None,
        }
        print(f'[OFF] holdout_token_loss={off_loss:.5f} (tokens={n_tok})', flush=True)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')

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

    for tag in tags:
        if tag == 'OFF':
            continue
        lr = LR_MAP[tag]
        # Exact reproducible init matching train_personal.py
        torch.manual_seed(42)
        random.seed(42)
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
                raise ValueError(f'non-finite loss for {tag}')
            v.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0

        h_loss, n_tok = eval_holdout_loss()
        out_gguf = OUT_DIR / f'lora_{tag}.gguf'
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

        meta['groups'][tag] = {
            'lr': lr,
            'holdout_token_loss': h_loss,
            'holdout_tokens': n_tok,
            'train_sec': round(train_sec, 2),
            'steps': steps,
            'gguf': str(out_gguf),
            'sha12': digest,
        }
        print(f'[{tag}] lr={lr} steps={steps} train_sec={train_sec:.2f}s holdout_token_loss={h_loss:.5f} sha12={digest}', flush=True)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')


def _pct(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return s[idx]


def cmd_eval(tags):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    with RIME_CACHE_PATH.open('rb') as f:
        cache = pickle.load(f)
    rows = cache['rows']
    meta_cache = cache['meta']
    print(f'Loaded Rime cache: {len(rows)} rows (after_live_lora={sum(1 for r in rows if r["after_live_lora"])})', flush=True)

    # Load frozen live 25d FP32 MLP weights (read-only, never updated)
    offline = shadow_eval.OfflineRankerBundle(weights_path=str(LIVE_WEIGHTS_PATH))
    if not offline.maybe_reload():
        raise RuntimeError(f'Failed to load live MLP weights from {LIVE_WEIGHTS_PATH}')

    # Build predictor + initial index once; clear caches cleanly between groups
    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        # Warmup once
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        for tag in tags:
            if tag == 'OFF':
                adapter_path = None
            elif tag == 'LIVE':
                adapter_path = LIVE_LORA_PATH
            else:
                adapter_path = OUT_DIR / f'lora_{tag}.gguf'
            if adapter_path is not None and not adapter_path.exists():
                print(f'[{tag}] SKIP (missing {adapter_path})', flush=True)
                continue

            engine.adapter(adapter_path if adapter_path is not None else None)
            actual_sha = sha12(adapter_path) if adapter_path is not None else None
            print(f'[{tag}] loaded adapter={adapter_path} sha12={actual_sha} key={getattr(engine, "adapter_key", None)}', flush=True)

            # Empty starting memory replayed chronologically; no online MLP weight update
            mem = rerank.PersonalMemory()
            prev_ctx = None
            lat_ms = []
            preds = []
            top1 = 0
            top3 = 0
            top8 = 0
            miss_pool = 0
            home_other_n = 0
            home_other_t1 = 0

            for r in rows:
                ctx = r['ctx_tail']
                code = r['code']
                pre = r['preedit']
                target = r['target']
                rime_cands = r['rime_cands']
                # Recompute AI distribution cleanly when context changes (cleared per group)
                t0 = time.perf_counter()
                if ctx != prev_ctx:
                    engine.reset()
                    engine.capture_distribution = True
                    engine.predict(ctx if ctx else '。')
                    dist = engine.distribution
                    prev_ctx = ctx
                ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                # Build union pool + 25d features + score with frozen live FP32 MLP
                u_cands, meta = shadow_eval.build_raw_union(
                    ai_items, rime_cands, code, False, ctx, mem, True, pre, count=8
                )
                if u_cands:
                    _, _, u_feats = shadow_eval.extract_shared_features(
                        (), u_cands, ai_items, rime_cands, pre, meta['norm_code'],
                        meta['is_syllable'], ctx, mem, time.monotonic(), meta, learning_on=True,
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
                    miss_pool += 1
                else:
                    if rk == 1:
                        top1 += 1
                    if rk <= 3:
                        top3 += 1
                    if rk <= 8:
                        top8 += 1

                if r.get('pick_tier') == 'home_other':
                    home_other_n += 1
                    if rk == 1:
                        home_other_t1 += 1

                preds.append({'event_id': r['event_id'], 'rank': rk, 'after_live_lora': r['after_live_lora']})
                # Chronological memory update (no online MLP update)
                delta = 2 if r.get('is_paging') else 1
                mem.record(code, target, ctx, delta=delta)

            n = len(rows)
            summary = {
                'tag': tag,
                'sha12': actual_sha,
                'n': n,
                'top1': top1,
                'top3': top3,
                'top8': top8,
                'miss_pool': miss_pool,
                'top1_pct': round(100.0 * top1 / max(1, n), 2),
                'top3_pct': round(100.0 * top3 / max(1, n), 2),
                'top8_pct': round(100.0 * top8 / max(1, n), 2),
                'home_other_n': home_other_n,
                'home_other_t1': home_other_t1,
                'lat_p50_ms': round(_pct(lat_ms, 50), 2),
                'lat_p95_ms': round(_pct(lat_ms, 95), 2),
                'preds': preds,
                'cache_meta': meta_cache,
            }
            out_file = OUT_DIR / f'eval_{tag}.json'
            out_file.write_text(json.dumps(summary, ensure_ascii=False), encoding='utf8')
            print(
                f'[{tag}] Top1={top1}/{n} ({summary["top1_pct"]}%) '
                f'Top3={top3}/{n} ({summary["top3_pct"]}%) '
                f'Top8={top8}/{n} ({summary["top8_pct"]}%) '
                f'miss={miss_pool} home_other={home_other_t1}/{home_other_n} '
                f'lat p50/p95={summary["lat_p50_ms"]}/{summary["lat_p95_ms"]} ms',
                flush=True
            )
            # Clear cached distribution between groups
            prev_ctx = None
            engine.reset()
            engine.distribution = None
    finally:
        engine.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-rime', action='store_true')
    ap.add_argument('--train', type=str, default='')
    ap.add_argument('--eval', type=str, default='')
    args = ap.parse_args()
    if args.cache_rime:
        cmd_cache_rime()
    if args.train:
        cmd_train([t.strip().upper() for t in args.train.split(',') if t.strip()])
    if args.eval:
        cmd_eval([t.strip().upper() for t in args.eval.split(',') if t.strip()])


if __name__ == '__main__':
    main()
