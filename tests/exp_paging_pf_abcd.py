"""Isolated 4-group experiment: paging bonus (+2 vs +1) x training pf dropout (0% vs 30%).

Never modifies live weights, dictionaries, personal records, or PIME installation.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_paging_pf_abcd' / time.strftime('%Y%m%d_%H%M%S')
REPORT_PATH = OUT_DIR / 'report.json'
LIVE_WEIGHTS = ROOT / 'ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'
EVENTS_PATH = ROOT / 'shadow_events.jsonl'
LIVE_MEMORY_CANDIDATES = [
    Path(os.environ.get('LOCALAPPDATA', '')) / 'SuixieIME' / 'personal_vocab.json',
    Path(os.environ.get('LOCALAPPDATA', '')) / 'SuixieIME' / 'code_prefs.json',
]

ANTI_PREFIXES = ['ant', 'anti', 'antig', 'antigravity']
HAI_CONTEXTS = [
    ('normal', 'empty', ''),
    ('normal', '我', '我'),
    ('normal', '你', '你'),
    ('normal', '现在', '现在'),
    ('chem', '稀有气体', '稀有气体'),
]
HAI_CODES = ['hai']


def _sha12(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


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


def _train_fp32(pages, dim=25, hidden=24, epochs=12, lr=0.04, l2=1e-4, seed=42, pf_dropout=0.0, drop_seed=2026):
    rng = np.random.default_rng(seed)
    drop_rng = np.random.default_rng(drop_seed)
    W1 = (rng.standard_normal((dim, hidden)) * math.sqrt(1.0 / dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal(hidden) * math.sqrt(1.0 / hidden)).astype(np.float32)
    dropped_total = 0
    seen_total = 0
    for _ in range(epochs):
        for idx in rng.permutation(len(pages)):
            x_orig, tgt = pages[int(idx)]
            seen_total += 1
            if pf_dropout > 0.0 and drop_rng.random() < pf_dropout:
                x = x_orig.copy()
                x[:, 7] = np.float32(0.0)
                dropped_total += 1
            else:
                x = x_orig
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
    return {'W1': W1, 'b1': b1, 'w2': w2, 'dropped': dropped_total, 'seen': seen_total}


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


def _eval_rows(model, rows, mode='ai_ok'):
    # mode: 'ai_ok' or 'ai_empty'
    key = 'page_ai' if mode == 'ai_ok' else 'page_noai'
    n = len(rows)
    recalled = t1 = t3 = t8 = en_n = en_t1 = en_t3 = en_t8 = zh_n = zh_t1 = 0
    for r in rows:
        is_eng = r['ev']['is_eng']
        if is_eng:
            en_n += 1
        else:
            zh_n += 1
        pg = r[key]
        if pg is None:
            continue
        recalled += 1
        x, tgt = pg
        sc = _score(model, x)
        order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))
        rk = order.index(tgt) + 1
        t1 += (rk == 1)
        t3 += (rk <= 3)
        t8 += (rk <= 8)
        if is_eng:
            en_t1 += (rk == 1)
            en_t3 += (rk <= 3)
            en_t8 += (rk <= 8)
        else:
            zh_t1 += (rk == 1)
    return {
        'n': n, 'recalled': recalled,
        'top1': t1, 'top3': t3, 'top8': t8,
        'en_n': en_n, 'en_t1': en_t1, 'en_t3': en_t3, 'en_t8': en_t8,
        'zh_n': zh_n, 'zh_t1': zh_t1,
    }


def _rank_pair(api, model, mem, ctx, code, rm, ai_items, ts):
    u_cands, meta = api.build_raw_union(
        ai_items, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8
    )
    _, _, feats = api.extract_shared_features(
        (), u_cands, ai_items, rm['page'], rm['preedit'], meta['norm_code'],
        meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
    )
    sc = _score(model, feats)
    order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
    pg = [u_cands[k].lstrip() for k in order]
    hai_rk = next((i + 1 for i, w in enumerate(pg) if w == '还'), 0)
    he_rk = next((i + 1 for i, w in enumerate(pg) if w == '氦'), 0)
    return {'hai': hai_rk, 'he': he_rk, 'top8': pg[:8]}


def _rank_anti(api, model, mem, rm_map, dist_anti, ts):
    out = {}
    for mode in ('ai_empty', 'ai_ok'):
        ranks = {}
        for code in ANTI_PREFIXES:
            rm = rm_map[code]
            ai_items = dist_anti[code] if mode == 'ai_ok' else []
            u_cands, meta = api.build_raw_union(
                ai_items, rm['page'], code, False, '分配给', mem, True, rm['preedit'], count=8
            )
            _, _, feats = api.extract_shared_features(
                (), u_cands, ai_items, rm['page'], rm['preedit'], meta['norm_code'],
                meta['is_syllable'], '分配给', mem, ts, meta, learning_on=True,
            )
            sc = _score(model, feats)
            order = sorted(range(len(u_cands)), key=lambda k: (-sc[k], k))
            pg = [u_cands[k].lstrip() for k in order]
            ranks[code] = next((i + 1 for i, w in enumerate(pg) if w.lower() == 'antigravity'), 0)
        out[mode] = ranks
    return out


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    class PagedRecallMemory(rerank.PersonalMemory):
        """Variant B/D: paged pick scores delta=1 while preserving first-pick recall eligibility."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.paged_recall = {}

        def record_event(self, code, word, ctx, ts, is_paged):
            super().record(code, word, ctx, ts, delta=1)
            if is_paged and code and word:
                k = (code.lower(), word.lstrip())
                self.paged_recall[k] = self.paged_recall.get(k, 0) + 1

        def unrecord_event(self, code, word, ctx, is_paged):
            super().unrecord(code, word, ctx, delta=1)
            if is_paged and code and word:
                k = (code.lower(), word.lstrip())
                cnt = self.paged_recall.get(k, 0)
                if cnt <= 1:
                    self.paged_recall.pop(k, None)
                else:
                    self.paged_recall[k] = cnt - 1

        def recall(self, code, min_hits=2, limit=3):
            code = (code or '').lower()
            found = {}
            bucket = self.by_code.get(code)
            if bucket:
                for w in bucket:
                    rec = self.entries.get((code, w))
                    eligible = (rec is not None and (rec[0] >= min_hits or self.paged_recall.get((code, w), 0) > 0))
                    if eligible:
                        found[w] = (rec[0], rec[1] if rec[1] is not None else -1.0)
            if 2 <= len(code) <= 4:
                ab_bucket = self.abbrev_words.get(code)
                if ab_bucket:
                    for w in ab_bucket:
                        grec = self.entries.get(('', w))
                        if grec is not None and grec[0] >= min_hits:
                            ts = grec[1] if grec[1] is not None else -1.0
                            prev = found.get(w)
                            if prev is None or (grec[0], ts) > prev:
                                found[w] = (grec[0], ts)
            personal = dict.fromkeys(self.user_words_by_code.get(code, ()))
            if len(code) >= 2:
                personal.update(dict.fromkeys(self.personal_by_initial.get(code[:1], ())))
            if self.staged_word and code in self.staged_word[1]:
                personal[self.staged_word[0]] = None
            for w in personal:
                uhits = self._personal_hits(code, w)
                if uhits and (uhits, 0.0) > found.get(w, (0, 0.0)):
                    found[w] = (uhits, 0.0)
            if not found:
                return []
            ranked = sorted(found.items(), key=lambda x: (-x[1][0], -x[1][1]))
            return [w for w, _ in ranked[:limit]]

        def clone_persisted(self, min_hits=2, keep_paged_recall=False):
            m = PagedRecallMemory()
            for (c, w), (hits, ts) in self.entries.items():
                if hits >= min_hits:
                    m.entries[(c, w)] = [hits, ts]
                    if c:
                        m.by_code.setdefault(c, set()).add(w)
            if keep_paged_recall:
                for (c, w), cnt in self.paged_recall.items():
                    if cnt > 0 and (c, w) in self.entries:
                        m.entries[(c, w)] = list(self.entries[(c, w)])
                        m.by_code.setdefault(c, set()).add(w)
                        m.paged_recall[(c, w)] = cnt
            return m

    class StandardMemory(rerank.PersonalMemory):
        def record_event(self, code, word, ctx, ts, is_paged):
            super().record(code, word, ctx, ts, delta=(2 if is_paged else 1))

        def unrecord_event(self, code, word, ctx, is_paged):
            super().unrecord(code, word, ctx, delta=(2 if is_paged else 1))

        def clone_persisted(self, min_hits=2):
            m = StandardMemory()
            for (c, w), (hits, ts) in self.entries.items():
                if hits >= min_hits:
                    m.entries[(c, w)] = [hits, ts]
                    if c:
                        m.by_code.setdefault(c, set()).add(w)
            return m

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old_raw = json.loads(LIVE_WEIGHTS.read_bytes())
    old_sha = _sha12(LIVE_WEIGHTS)
    lora_sha = _sha12(LIVE_LORA)
    live_model = {
        'W1': np.asarray(old_raw['mlp_W1'], dtype=np.float32),
        'b1': np.asarray(old_raw['mlp_b1'], dtype=np.float32),
        'w2': np.asarray(old_raw['mlp_w2'], dtype=np.float32),
    }

    # Load immutable snapshot of shadow_events.jsonl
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
                'is_eng': target.isascii() and any(c.isalpha() for c in target),
            })
    events.sort(key=lambda e: e['ts'])

    all_codes = ['hai'] + ANTI_PREFIXES + [e['code'] for e in events]
    rime_map = _query_rime_batch(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        engine.adapter(LIVE_LORA)
        if not engine.active_lora:
            raise RuntimeError('LoRA inactive')
        print(f'LoRA active={engine.active_lora} sha={lora_sha} events={len(events)}', flush=True)
        # Warmup
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        # Precompute LoRA AI distributions ONCE per unique event (ctx, code)
        ai_cache = {}
        def get_ai(ctx, code):
            key = (ctx, code)
            if key not in ai_cache:
                engine.reset()
                engine.distribution = None
                engine.capture_distribution = True
                engine.predict(ctx or '。')
                if engine.distribution is None:
                    raise RuntimeError('No prediction distribution')
                ai_cache[key] = index.spelling(code, *engine.distribution, 8, mode=2)
            return ai_cache[key]

        # Precompute special checks
        hai_ai = {ctx: get_ai(ctx, 'hai') for _, _, ctx in HAI_CONTEXTS}
        anti_ai = {code: get_ai('分配给', code) for code in ANTI_PREFIXES}
        event_ai = [get_ai(ev['ctx'], ev['code']) for ev in events]
    finally:
        engine.close()

    def replay_variant(mem_cls):
        mem = mem_cls()
        rows, history, undone = [], {}, set()
        for ev, ai in zip(events, event_ai):
            replaced = ev['replaces']
            if replaced and replaced in history:
                idx, prev = history.pop(replaced)
                mem.unrecord_event(prev['code'], prev['target'], prev['ctx'], prev['is_paged'])
                undone.add(idx)
            rm = rime_map[ev['code']]
            pg_ai = _page(shadow_eval, mem, ev, rm, ai)
            pg_noai = _page(shadow_eval, mem, ev, rm, [])
            if ev['id']:
                history[ev['id']] = (len(rows), ev)
            rows.append({'ev': ev, 'page_ai': pg_ai, 'page_noai': pg_noai})
            mem.record_event(ev['code'], ev['target'], ev['ctx'], ev['ts'], ev['is_paged'])
        net = [r for i, r in enumerate(rows) if i not in undone]
        return net, mem

    print('Replaying Standard (+2) and PagedRecall (+1)...', flush=True)
    net_std, mem_std = replay_variant(StandardMemory)
    net_pr, mem_pr = replay_variant(PagedRecallMemory)
    assert len(net_std) == len(net_pr)
    n_net = len(net_std)
    split = int(n_net * 0.7)
    train_std, test_std = net_std[:split], net_std[split:]
    train_pr, test_pr = net_pr[:split], net_pr[split:]

    # Build A/B/C/D models (same init seed=42, hidden=24, epochs=12, lr=0.04, FP32)
    print('Training A/B/C/D...', flush=True)
    mA = _train_fp32([r['page_ai'] for r in train_std if r['page_ai'] is not None], pf_dropout=0.0)
    mB = _train_fp32([r['page_ai'] for r in train_pr if r['page_ai'] is not None], pf_dropout=0.0)
    mC = _train_fp32([r['page_ai'] for r in train_std if r['page_ai'] is not None], pf_dropout=0.30, drop_seed=2026)
    mD = _train_fp32([r['page_ai'] for r in train_pr if r['page_ai'] is not None], pf_dropout=0.30, drop_seed=2026)

    # Fixed slice indices based on Group A's test set
    idx_all = list(range(len(test_std)))
    idx_pers = [i for i, r in enumerate(test_std) if r['page_ai'] is not None and r['page_ai'][0][r['page_ai'][1], 7] > 0]
    idx_nopers = [i for i, r in enumerate(test_std) if i not in set(idx_pers)]
    idx_paged = [i for i, r in enumerate(test_std) if r['ev']['is_paged']]

    models = [
        ('A', mA, test_std, mem_std),
        ('B', mB, test_pr, mem_pr),
        ('C', mC, test_std, mem_std),
        ('D', mD, test_pr, mem_pr),
        ('LIVE', live_model, test_std, mem_std),
    ]

    holdout = {}
    for ai_mode in ('ai_ok', 'ai_empty'):
        holdout[ai_mode] = {}
        for sname, idxs in [('all', idx_all), ('personal', idx_pers), ('no_personal', idx_nopers), ('paged', idx_paged)]:
            holdout[ai_mode][sname] = {}
            for gname, mdl, trows, _ in models:
                sub = [trows[i] for i in idxs]
                holdout[ai_mode][sname][gname] = _eval_rows(mdl, sub, mode=ai_mode)

    # Load actual persisted hai preference snapshot if present (read-only)
    now = events[-1]['ts']
    hai_live_entries = {}
    for p in LIVE_MEMORY_CANDIDATES:
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding='utf8'))
                if isinstance(raw, dict):
                    prefs = raw.get('code_prefs') or {}
                    for k, v in prefs.items():
                        if 'hai' in str(k).lower():
                            hai_live_entries[str(k)] = v
            except Exception:
                pass

    # Special hai / 氦 checks across 3 memory scenarios:
    # 1) replay_history: memory after full replay of shadow_events.jsonl
    # 2) first_paged_pick: empty memory + 1 paged pick of 氦
    # 3) reloaded_hits2 / reloaded_keep_paged: after reload filter
    hai_scenarios = {}
    for gname, mdl, _, mem_replay in models:
        mem_1pick = (PagedRecallMemory if gname in ('B', 'D') else StandardMemory)()
        mem_1pick.record_event('hai', '氦', '', now - 5.0, is_paged=True)
        mem_reload_std = mem_1pick.clone_persisted(min_hits=2)
        mem_reload_keep = mem_1pick.clone_persisted(min_hits=2, keep_paged_recall=True) if gname in ('B', 'D') else mem_reload_std

        scen_map = {
            'replay_history': mem_replay,
            'first_paged_pick': mem_1pick,
            'reload_hits2_only': mem_reload_std,
            'reload_keep_paged': mem_reload_keep,
        }
        hai_scenarios[gname] = {}
        for sname, smem in scen_map.items():
            hai_scenarios[gname][sname] = {}
            for ai_mode in ('ai_empty', 'ai_ok'):
                rows_c = {}
                normal_ok = 0
                worst_he = 0
                for kind, label, ctx in HAI_CONTEXTS:
                    ai_items = hai_ai[ctx] if ai_mode == 'ai_ok' else []
                    res = _rank_pair(shadow_eval, mdl, smem, ctx, 'hai', rime_map['hai'], ai_items, now)
                    rows_c[label] = res
                    if kind == 'normal':
                        if res['hai'] == 1 and 1 <= res['he'] <= 8:
                            normal_ok += 1
                        worst_he = max(worst_he, res['he'] if res['he'] > 0 else 99)
                hai_scenarios[gname][sname][ai_mode] = {
                    'contexts': rows_c,
                    'normal_joint_ok': normal_ok,
                    'normal_total': 4,
                    'worst_he_normal': worst_he,
                }

    # Check Antigravity ranks for A/B/C/D/LIVE
    anti = {gname: _rank_anti(shadow_eval, mdl, mem_r, rime_map, anti_ai, now) for gname, mdl, _, mem_r in models}

    # Verify undo symmetry for PagedRecallMemory
    m_undo = PagedRecallMemory()
    m_undo.record_event('hai', '氦', '', now, is_paged=True)
    recalled_before = '氦' in m_undo.recall('hai')
    m_undo.unrecord_event('hai', '氦', '', is_paged=True)
    recalled_after = '氦' in m_undo.recall('hai')

    rep = {
        'lora_sha12': lora_sha,
        'live_weights_sha12': old_sha,
        'events_raw': len(events),
        'events_net': n_net,
        'train_n': split,
        'test_n': n_net - split,
        'slice_counts': {
            'all': len(idx_all),
            'personal': len(idx_pers),
            'no_personal': len(idx_nopers),
            'paged': len(idx_paged),
        },
        'dropout_stats': {
            'C': {'dropped': mC['dropped'], 'seen': mC['seen']},
            'D': {'dropped': mD['dropped'], 'seen': mD['seen']},
        },
        'undo_symmetry_check': {'recalled_before': recalled_before, 'recalled_after': recalled_after},
        'hai_live_entries_found': hai_live_entries,
        'holdout': holdout,
        'hai_scenarios': hai_scenarios,
        'anti': anti,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'DONE. REPORT={REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
