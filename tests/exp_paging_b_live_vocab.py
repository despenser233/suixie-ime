"""Isolated follow-up for Codex 23:23: test real E:\\AI\\local\\personal_vocab.json via restore_code_counts.

Never modifies live weights, dictionaries, personal_vocab.json, or PIME installation.
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_paging_b_live_vocab' / time.strftime('%Y%m%d_%H%M%S')
REPORT_PATH = OUT_DIR / 'report.json'
LIVE_WEIGHTS = ROOT / 'ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
LIVE_VOCAB = ROOT / 'personal_vocab.json'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'

HAI_CONTEXTS = [
    ('normal', 'empty', ''),
    ('normal', '我', '我'),
    ('normal', '你', '你'),
    ('normal', '现在', '现在'),
    ('chem', '稀有气体', '稀有气体'),
]


def _sha12(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def _query_rime_hai():
    helper = (
        f"import sys, json; sys.path.insert(0, r'{PLUGIN_ROOT}'); "
        f"from input_methods.suixie import rime_engine; "
        f"e = rime_engine.Engine(ephemeral=True); "
        f"e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        f"for ch in 'hai': _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        f"print(json.dumps({{'preedit': pre, 'page': list(pg or [])}}, ensure_ascii=False))"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        capture_output=True, text=True, encoding='utf8', timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _query_rime_batch(codes):
    helper = (
        f"import sys, json; sys.path.insert(0, r'{PLUGIN_ROOT}'); "
        f"from input_methods.suixie import rime_engine; "
        f"e = rime_engine.Engine(ephemeral=True); out = {{}}; "
        "codes = json.load(sys.stdin);\n"
        "for c in codes:\n"
        "    e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        "    for ch in c: _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        "    out[c] = {'preedit': pre, 'page': list(pg or [])}\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        input=json.dumps(sorted(set(codes))), capture_output=True, text=True, encoding='utf8', timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _score(model, feats):
    x = np.asarray(feats, dtype=np.float32)
    h = np.tanh(x @ model['W1'] + model['b1'])
    return (h @ model['w2']).tolist()


def _train_fp32(pages, dim=25, hidden=24, epochs=12, lr=0.04, l2=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((dim, hidden)) * math.sqrt(1.0 / dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal(hidden) * math.sqrt(1.0 / hidden)).astype(np.float32)
    for _ in range(epochs):
        for idx in rng.permutation(len(pages)):
            x, tgt = pages[int(idx)]
            h = np.tanh(x @ W1 + b1)
            logits = h @ w2
            logits = logits - logits.max()
            p = np.exp(logits)
            p /= p.sum()
            p[tgt] -= np.float32(1.0)
            g_w2 = h.T @ p + np.float32(l2) * w2
            dh = np.outer(p, w2) * (np.float32(1.0) - h * h)
            g_b1 = dh.sum(axis=0)
            g_W1 = x.T @ dh + np.float32(l2) * W1
            w2 -= np.float32(lr) * g_w2
            b1 -= np.float32(lr) * g_b1
            W1 -= np.float32(lr) * g_W1
    return {'W1': W1, 'b1': b1, 'w2': w2}


def _page(api, mem, ev, rm, ai):
    code, ctx = ev['code'], ev['ctx']
    words, meta = api.build_raw_union(
        ai, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8)
    tgt = next((i for i, w in enumerate(words) if w.lstrip() == ev['target']), None)
    if tgt is None:
        return None
    _, _, feats = api.extract_shared_features(
        (), words, ai, rm['page'], rm['preedit'], meta['norm_code'],
        meta['is_syllable'], ctx, mem, ev['ts'], meta, learning_on=True)
    return np.asarray(feats, dtype=np.float32), tgt


def _eval_hai(api, model, mem, rm_hai, hai_ai, ts):
    out = {}
    for ai_mode in ('ai_empty', 'ai_ok'):
        rows = {}
        ok = 0
        worst_he = 0
        for kind, label, ctx in HAI_CONTEXTS:
            ai_items = hai_ai[ctx] if ai_mode == 'ai_ok' else []
            u_cands, meta = api.build_raw_union(
                ai_items, rm_hai['page'], 'hai', False, ctx, mem, True, rm_hai['preedit'], count=8
            )
            _, _, feats = api.extract_shared_features(
                (), u_cands, ai_items, rm_hai['page'], rm_hai['preedit'], meta['norm_code'],
                meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
            )
            sc = _score(model, feats)
            order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
            pg = [u_cands[k].lstrip() for k in order]
            hai_rk = next((i + 1 for i, w in enumerate(pg) if w == '还'), 0)
            he_rk = next((i + 1 for i, w in enumerate(pg) if w == '氦'), 0)
            rows[label] = {
                'hai': hai_rk, 'he': he_rk,
                'top4': pg[:4],
                'score_hai': round(sc[u_cands.index('还')], 3) if '还' in u_cands else None,
                'score_he': round(sc[u_cands.index('氦')], 3) if '氦' in u_cands else None,
            }
            if kind == 'normal':
                if hai_rk == 1 and 1 <= he_rk <= 8:
                    ok += 1
                worst_he = max(worst_he, he_rk if he_rk > 0 else 99)
        out[ai_mode] = {'contexts': rows, 'normal_joint_ok': ok, 'worst_he_normal': worst_he}
    return out


def _load_pairs_from_vocab(vocab_path, override_hai_he=None):
    raw = json.loads(Path(vocab_path).read_text(encoding='utf8'))
    cp = raw.get('code_prefs') or {}
    pairs = []
    for k, v in cp.items():
        if '\t' not in k:
            continue
        code, word = k.split('\t', 1)
        hits = int(v)
        if override_hai_he is not None and code == 'hai' and word == '氦':
            hits = override_hai_he
        pairs.append((code, word, hits))
    return pairs, {k: v for k, v in cp.items() if k.startswith('hai\t')}


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_sha = _sha12(LIVE_WEIGHTS)
    lora_sha = _sha12(LIVE_LORA)
    vocab_sha = _sha12(LIVE_VOCAB)
    live_raw = json.loads(LIVE_WEIGHTS.read_bytes())
    live_model = {
        'W1': np.asarray(live_raw['mlp_W1'], dtype=np.float32),
        'b1': np.asarray(live_raw['mlp_b1'], dtype=np.float32),
        'w2': np.asarray(live_raw['mlp_w2'], dtype=np.float32),
    }

    # Copy real vocab to isolated temp dir
    tmp_dir = Path(tempfile.mkdtemp(prefix='sx_vocab_iso_'))
    try:
        iso_vocab = tmp_dir / 'personal_vocab.json'
        shutil.copy2(LIVE_VOCAB, iso_vocab)
        pairs_as_is, hai_prefs_raw = _load_pairs_from_vocab(iso_vocab)
        pairs_minus1, _ = _load_pairs_from_vocab(iso_vocab, override_hai_he=7)
        pairs_minus3, _ = _load_pairs_from_vocab(iso_vocab, override_hai_he=5)

        # Load events for full-retrain A & B
        events = []
        with EVENTS_PATH.open(encoding='utf8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                code = (r.get('norm_code') or r.get('code') or '').strip().lower()
                target = (r.get('target') or '').strip()
                if not code or not target or not re.fullmatch(r'[a-z]+', code):
                    continue
                is_paged = bool(
                    r.get('pick_tier') == 'paged'
                    or (not r.get('pick_tier') and r.get('is_paging'))
                )
                events.append({
                    'id': r.get('event_id'),
                    'replaces': r.get('replaces_event_id') if r.get('is_undo') else None,
                    'is_paged': is_paged,
                    'ts': float(r.get('ts') or 0.0),
                    'ctx': r.get('ctx_tail') or '',
                    'code': code,
                    'target': target,
                })
        events.sort(key=lambda e: e['ts'])

        all_codes = ['hai'] + [e['code'] for e in events]
        rime_map = _query_rime_batch(all_codes)
        rm_hai = rime_map['hai']

        engine = Predictor(2)
        index = InitialIndex(engine)
        try:
            engine.adapter(LIVE_LORA)
            if not engine.active_lora:
                raise RuntimeError('LoRA inactive')
            print(f'LoRA={lora_sha} LIVE={live_sha} VOCAB={vocab_sha} hai_raw={hai_prefs_raw}', flush=True)
            engine.capture_distribution = True
            engine.predict('测试')
            engine.reset()
            engine.distribution = None

            ai_cache = {}
            def get_ai(ctx, code):
                k = (ctx, code)
                if k not in ai_cache:
                    engine.reset()
                    engine.distribution = None
                    engine.capture_distribution = True
                    engine.predict(ctx or '。')
                    ai_cache[k] = index.spelling(code, *engine.distribution, 8, mode=2)
                return ai_cache[k]

            hai_ai = {ctx: get_ai(ctx, 'hai') for _, _, ctx in HAI_CONTEXTS}
            ev_ai = [get_ai(ev['ctx'], ev['code']) for ev in events]
        finally:
            engine.close()

        # Full-retrain A (+2 paged) and B (+1 paged) on all net events
        def build_full_model(paged_delta):
            mem = rerank.PersonalMemory()
            rows, hist, undone = [], {}, set()
            for ev, ai in zip(events, ev_ai):
                rep = ev['replaces']
                if rep and rep in hist:
                    idx, prev = hist.pop(rep)
                    mem.unrecord(prev['code'], prev['target'], prev['ctx'], delta=(paged_delta if prev['is_paged'] else 1))
                    undone.add(idx)
                pg = _page(shadow_eval, mem, ev, rime_map[ev['code']], ai)
                if ev['id']:
                    hist[ev['id']] = (len(rows), ev)
                rows.append(pg)
                mem.record(ev['code'], ev['target'], ev['ctx'], ev['ts'], delta=(paged_delta if ev['is_paged'] else 1))
            net_pages = [p for i, p in enumerate(rows) if i not in undone and p is not None]
            return _train_fp32(net_pages), len(net_pages)

        mA_full, nA = build_full_model(2)
        mB_full, nB = build_full_model(1)
        now = events[-1]['ts']

        # 1 & 3: Evaluate real snapshot variants via production restore_code_counts (no timestamps!)
        snap_results = {}
        for sname, pairs in [
            ('real_as_is_8_5_3', pairs_as_is),
            ('explicit_pick_tier_minus1_7_5_3', pairs_minus1),
            ('ref_all_ispaging_minus3_5_5_3', pairs_minus3),
        ]:
            mem_snap = rerank.PersonalMemory()
            mem_snap.restore_code_counts(pairs)
            snap_results[sname] = {}
            for mname, mdl in [('LIVE', live_model), ('A_full', mA_full), ('B_full', mB_full)]:
                snap_results[sname][mname] = _eval_hai(shadow_eval, mdl, mem_snap, rm_hai, hai_ai, now)

        # 2: Real write -> close -> reload test separating +1 and first-paged-pick recall eligibility
        reload_test = {}
        disk_path = tmp_dir / 'code_prefs_reload.json'

        class ProtoMem(rerank.PersonalMemory):
            def __init__(self):
                super().__init__()
                self.paged_recall = set()

            def record_b(self, code, word, ctx, ts, is_paged):
                super().record(code, word, ctx, ts, delta=1)
                if is_paged and code and word:
                    self.paged_recall.add((code.lower(), word.lstrip()))

            def unrecord_b(self, code, word, ctx, is_paged):
                super().unrecord(code, word, ctx, delta=1)
                if is_paged and code and word:
                    self.paged_recall.discard((code.lower(), word.lstrip()))

            def recall(self, code, min_hits=2, limit=3):
                code = (code or '').lower()
                found = {}
                for w in self.by_code.get(code, ()):
                    rec = self.entries.get((code, w))
                    if rec is not None and (rec[0] >= min_hits or (code, w) in self.paged_recall):
                        found[w] = (rec[0], rec[1] if rec[1] is not None else -1.0)
                return [w for w, _ in sorted(found.items(), key=lambda x: (-x[1][0], -x[1][1]))[:limit]]

        # Session 1: 1 paged pick of 氦, 1 normal pick of 孩
        s1 = ProtoMem()
        s1.record_b('hai', '氦', '', now, is_paged=True)
        s1.record_b('hai', '孩', '', now, is_paged=False)
        reload_test['session1_paged_he_recalled'] = ('氦' in s1.recall('hai'))
        reload_test['session1_normal_hai_recalled'] = ('孩' in s1.recall('hai'))
        reload_test['session1_he_hits'] = s1.entries[('hai', '氦')][0]
        # Serialize ONLY code_prefs (standard format) vs code_prefs + paged_recall
        persisted = {
            'code_prefs': {f'{c}\t{w}': v[0] for (c, w), v in s1.entries.items() if c},
            'paged_recall': [f'{c}\t{w}' for (c, w) in sorted(s1.paged_recall)],
        }
        disk_path.write_text(json.dumps(persisted, ensure_ascii=False), encoding='utf8')
        del s1

        # Session 2a: standard restore_code_counts (hits>=2 filter, NO timestamps)
        raw2 = json.loads(disk_path.read_text(encoding='utf8'))
        s2_std = ProtoMem()
        s2_std.restore_code_counts([(k.split('\t')[0], k.split('\t')[1], v) for k, v in raw2['code_prefs'].items()])
        reload_test['reload_std_he_recalled'] = ('氦' in s2_std.recall('hai'))
        reload_test['reload_std_hai_recalled'] = ('孩' in s2_std.recall('hai'))

        # Session 2b: restore_code_counts + persisted paged_recall flag (NO timestamps)
        s2_keep = ProtoMem()
        s2_keep.restore_code_counts([(k.split('\t')[0], k.split('\t')[1], v) for k, v in raw2['code_prefs'].items()])
        for item in raw2['paged_recall']:
            c, w = item.split('\t', 1)
            hits = int(raw2['code_prefs'].get(item, 0))
            if hits >= 1:
                s2_keep.entries[(c, w)] = [hits, None]
                s2_keep.by_code.setdefault(c, set()).add(w)
                s2_keep.paged_recall.add((c, w))
        reload_test['reload_keep_he_recalled'] = ('氦' in s2_keep.recall('hai'))
        reload_test['reload_keep_hai_recalled'] = ('孩' in s2_keep.recall('hai'))
        reload_test['reload_keep_rank_B'] = _eval_hai(shadow_eval, mB_full, s2_keep, rm_hai, hai_ai, now)

        # Undo symmetry
        s2_keep.unrecord_b('hai', '氦', '', is_paged=True)
        reload_test['after_undo_he_recalled'] = ('氦' in s2_keep.recall('hai'))
        reload_test['after_undo_marker_left'] = (('hai', '氦') in s2_keep.paged_recall)

        rep = {
            'lora_sha12': lora_sha,
            'live_weights_sha12': live_sha,
            'live_vocab_sha12': vocab_sha,
            'hai_prefs_raw': hai_prefs_raw,
            'train_pages_A': nA,
            'train_pages_B': nB,
            'snapshot_results': snap_results,
            'reload_test': reload_test,
        }
        REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
        print(f'DONE. REPORT={REPORT_PATH}', flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
