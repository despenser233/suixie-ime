"""Task 1 (Codex 23:33): Unified paging B validation + real temp-dir reload + smooth saturation experiment.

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
OUT_DIR = BENCH_DIR / 'exp_paging_b_complete' / time.strftime('%Y%m%d_%H%M%S')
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
ANTI_PREFIXES = ['ant', 'anti', 'antig', 'antigravity']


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


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import rerank, shadow_eval

    class UnifiedMemory(rerank.PersonalMemory):
        """Single unified memory class for both training replay and inference."""
        def __init__(self, paged_mode='A', saturate_noctx=False):
            super().__init__()
            self.paged_mode = paged_mode
            self.saturate_noctx = saturate_noctx
            self.paged_recall = {}  # (code, word) -> active paged-pick count (only kept while hits == 1)

        def record_event(self, code, word, ctx, ts, is_paged):
            if self.paged_mode == 'A':
                super().record(code, word, ctx, ts, delta=(2 if is_paged else 1))
                return
            super().record(code, word, ctx, ts, delta=1)
            if code and word:
                k = (code.lower(), word.lstrip())
                hits = self.entries.get(k, [0, None])[0]
                if hits >= 2:
                    # Reached normal persistence threshold: clear special marker
                    self.paged_recall.pop(k, None)
                elif is_paged:
                    self.paged_recall[k] = self.paged_recall.get(k, 0) + 1

        def unrecord_event(self, code, word, ctx, is_paged):
            if self.paged_mode == 'A':
                super().unrecord(code, word, ctx, delta=(2 if is_paged else 1))
                return
            super().unrecord(code, word, ctx, delta=1)
            if code and word:
                k = (code.lower(), word.lstrip())
                if k not in self.entries:
                    self.paged_recall.pop(k, None)
                elif is_paged and k in self.paged_recall:
                    cnt = self.paged_recall[k]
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
                    if rec is not None and (rec[0] >= min_hits or (self.paged_mode != 'A' and self.paged_recall.get((code, w), 0) > 0)):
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
            return [w for w, _ in sorted(found.items(), key=lambda x: (-x[1][0], -x[1][1]))[:limit]]

        def _has_ctx_match(self, code, word, ctx):
            if not ctx or len(ctx) < 2:
                return False
            key_word = word.lstrip()
            for n in (2, 4, 6):
                if len(ctx) >= n and (ctx[-n:], code, key_word) in self.ctx_entries:
                    return True
            return False

        def score(self, code, word, context='', now=None):
            if not self.saturate_noctx:
                return super().score(code, word, context=context, now=now)
            # Only adjust frequency feature input when NO context matches;
            # keep recall, dict, context hits, and recency untouched.
            code_l = (code or '').lower()
            key_word = word.lstrip()
            rec = self.entries.get((code_l, key_word))
            if rec is None or rec[0] <= 4 or self._has_ctx_match(code_l, key_word, context):
                return super().score(code, word, context=context, now=now)
            orig_hits = rec[0]
            sat_hits = 4.0 + (orig_hits - 4.0) * 0.25
            rec[0] = sat_hits
            try:
                return super().score(code, word, context=context, now=now)
            finally:
                rec[0] = orig_hits

        def save_to_vocab_file(self, path):
            """Write code_prefs (and minimal paged_recall marker for hits==1 paged picks) into vocab JSON."""
            data = json.loads(Path(path).read_text(encoding='utf8')) if Path(path).exists() else {}
            cp = {}
            for (c, w), (hits, _) in self.entries.items():
                if c and (hits >= 2 or (self.paged_mode != 'A' and self.paged_recall.get((c, w), 0) > 0)):
                    cp[f'{c}\t{w}'] = int(hits)
            data['code_prefs'] = cp
            if self.paged_mode != 'A':
                data['paged_recall'] = sorted(
                    f'{c}\t{w}' for (c, w), cnt in self.paged_recall.items()
                    if cnt > 0 and self.entries.get((c, w), [0, None])[0] == 1
                )
            else:
                data.pop('paged_recall', None)
            tmp = Path(str(path) + '.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
            os.replace(tmp, path)

        def load_from_vocab_file(self, path):
            """Reload via production restore_code_counts (no timestamps) + minimal paged_recall marker."""
            data = json.loads(Path(path).read_text(encoding='utf8'))
            cp = data.get('code_prefs') or {}
            pairs = []
            for k, v in cp.items():
                if '\t' in k:
                    c, w = k.split('\t', 1)
                    pairs.append((c, w, int(v)))
            self.restore_code_counts(pairs)
            if self.paged_mode != 'A':
                for k in data.get('paged_recall') or ():
                    if '\t' in k:
                        c, w = k.split('\t', 1)
                        hits = int(cp.get(k, 0))
                        if hits == 1:
                            self.entries[(c, w)] = [1, None]
                            self.by_code.setdefault(c, set()).add(w)
                            self.paged_recall[(c, w)] = 1

    def extract_page(mem, ev, rm, ai):
        code, ctx = ev['code'], ev['ctx']
        words, meta = shadow_eval.build_raw_union(
            ai, rm['page'], code, False, ctx, mem, True, rm['preedit'], count=8)
        tgt = next((i for i, w in enumerate(words) if w.lstrip() == ev['target']), None)
        if tgt is None:
            return None
        _, _, feats = shadow_eval.extract_shared_features(
            (), words, ai, rm['page'], rm['preedit'], meta['norm_code'],
            meta['is_syllable'], ctx, mem, ev['ts'], meta, learning_on=True)
        return np.asarray(feats, dtype=np.float32), tgt

    def eval_rows(model, rows, mode):
        k = 'pg_ai' if mode == 'ai_ok' else 'pg_noai'
        n = len(rows)
        recalled = t1 = t3 = t8 = en_n = en_t1 = zh_n = zh_t1 = 0
        ranks = []
        for r in rows:
            is_eng = r['ev']['is_eng']
            if is_eng:
                en_n += 1
            else:
                zh_n += 1
            pg = r[k]
            if pg is None:
                ranks.append(0)
                continue
            recalled += 1
            x, tgt = pg
            sc = _score(model, x)
            order = sorted(range(len(sc)), key=lambda j: (-sc[j], j))
            rk = order.index(tgt) + 1
            ranks.append(rk)
            t1 += (rk == 1)
            t3 += (rk <= 3)
            t8 += (rk <= 8)
            if is_eng:
                en_t1 += (rk == 1)
            else:
                zh_t1 += (rk == 1)
        return {
            'n': n, 'recalled': recalled, 'top1': t1, 'top3': t3, 'top8': t8,
            'en_n': en_n, 'en_t1': en_t1, 'zh_n': zh_n, 'zh_t1': zh_t1,
            'ranks': ranks,
        }

    def eval_hai(model, mem, rm_hai, hai_ai, ts):
        out = {}
        for ai_mode in ('ai_empty', 'ai_ok'):
            rows = {}
            ok = 0
            worst_he = 0
            for kind, label, ctx in HAI_CONTEXTS:
                ai_items = hai_ai[ctx] if ai_mode == 'ai_ok' else []
                u_cands, meta = shadow_eval.build_raw_union(
                    ai_items, rm_hai['page'], 'hai', False, ctx, mem, True, rm_hai['preedit'], count=8
                )
                _, _, feats = shadow_eval.extract_shared_features(
                    (), u_cands, ai_items, rm_hai['page'], rm_hai['preedit'], meta['norm_code'],
                    meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
                )
                sc = _score(model, feats)
                order = sorted(range(len(u_cands)), key=lambda j: (-sc[j], j))
                pg = [u_cands[j].lstrip() for j in order]
                hai_rk = next((i + 1 for i, w in enumerate(pg) if w == '还'), 0)
                he_rk = next((i + 1 for i, w in enumerate(pg) if w == '氦'), 0)
                rows[label] = {
                    'hai': hai_rk, 'he': he_rk,
                    'score_hai': round(sc[u_cands.index('还')], 3) if '还' in u_cands else None,
                    'score_he': round(sc[u_cands.index('氦')], 3) if '氦' in u_cands else None,
                }
                if kind == 'normal':
                    if hai_rk == 1 and 1 <= he_rk <= 8:
                        ok += 1
                    worst_he = max(worst_he, he_rk if he_rk > 0 else 99)
            out[ai_mode] = {'contexts': rows, 'normal_joint_ok': ok, 'worst_he_normal': worst_he}
        return out

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lora_sha = _sha12(LIVE_LORA)
    live_sha = _sha12(LIVE_WEIGHTS)
    vocab_sha = _sha12(LIVE_VOCAB)
    live_raw = json.loads(LIVE_WEIGHTS.read_bytes())
    live_model = {
        'W1': np.asarray(live_raw['mlp_W1'], dtype=np.float32),
        'b1': np.asarray(live_raw['mlp_b1'], dtype=np.float32),
        'w2': np.asarray(live_raw['mlp_w2'], dtype=np.float32),
    }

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
    rm_hai = rime_map['hai']

    engine = Predictor(2)
    index = InitialIndex(engine)
    try:
        engine.adapter(LIVE_LORA)
        if not engine.active_lora:
            raise RuntimeError('LoRA inactive')
        print(f'LoRA={lora_sha} LIVE={live_sha} VOCAB={vocab_sha} events={len(events)}', flush=True)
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

    def replay_group(paged_mode, saturate_noctx):
        mem = UnifiedMemory(paged_mode=paged_mode, saturate_noctx=saturate_noctx)
        rows, hist, undone = [], {}, set()
        for ev, ai in zip(events, ev_ai):
            rep = ev['replaces']
            if rep and rep in hist:
                idx, prev = hist.pop(rep)
                mem.unrecord_event(prev['code'], prev['target'], prev['ctx'], prev['is_paged'])
                undone.add(idx)
            pg_ai = extract_page(mem, ev, rime_map[ev['code']], ai)
            pg_noai = extract_page(mem, ev, rime_map[ev['code']], [])
            if ev['id']:
                hist[ev['id']] = (len(rows), ev)
            rows.append({'ev': ev, 'pg_ai': pg_ai, 'pg_noai': pg_noai})
            mem.record_event(ev['code'], ev['target'], ev['ctx'], ev['ts'], ev['is_paged'])
        net = [r for i, r in enumerate(rows) if i not in undone]
        return net, mem

    net_A, mem_A = replay_group('A', False)
    net_B, mem_B = replay_group('B', False)
    net_Bs, mem_Bs = replay_group('B', True)

    # Explain the exact diff in recalled pages between A (+2) and B (+1)
    diff_A_only = []
    for i, (ra, rb) in enumerate(zip(net_A, net_B)):
        if (ra['pg_ai'] is not None) != (rb['pg_ai'] is not None):
            diff_A_only.append({
                'idx': i, 'code': ra['ev']['code'], 'is_paged': ra['ev']['is_paged'],
                'A_in': ra['pg_ai'] is not None, 'B_in': rb['pg_ai'] is not None,
            })

    n_net = len(net_A)
    split = int(n_net * 0.7)
    mA = _train_fp32([r['pg_ai'] for r in net_A[:split] if r['pg_ai'] is not None])
    mB = _train_fp32([r['pg_ai'] for r in net_B[:split] if r['pg_ai'] is not None])
    mBs = _train_fp32([r['pg_ai'] for r in net_Bs[:split] if r['pg_ai'] is not None])

    mA_full = _train_fp32([r['pg_ai'] for r in net_A if r['pg_ai'] is not None])
    mB_full = _train_fp32([r['pg_ai'] for r in net_B if r['pg_ai'] is not None])
    mBs_full = _train_fp32([r['pg_ai'] for r in net_Bs if r['pg_ai'] is not None])

    test_A, test_B, test_Bs = net_A[split:], net_B[split:], net_Bs[split:]
    hf_idxs = [i for i, r in enumerate(test_A) if r['pg_ai'] is not None and r['pg_ai'][0][r['pg_ai'][1], 7] > 0.3]

    holdout = {}
    for ai_mode in ('ai_ok', 'ai_empty'):
        rA = eval_rows(mA, test_A, ai_mode)
        rB = eval_rows(mB, test_B, ai_mode)
        rBs = eval_rows(mBs, test_Bs, ai_mode)
        rL = eval_rows(live_model, test_A, ai_mode)
        hf_gains = lambda ra, rb: {
            'gain_t1': sum(1 for i in hf_idxs if ra['ranks'][i] != 1 and rb['ranks'][i] == 1),
            'loss_t1': sum(1 for i in hf_idxs if ra['ranks'][i] == 1 and rb['ranks'][i] != 1),
        }
        holdout[ai_mode] = {
            'A': {k: v for k, v in rA.items() if k != 'ranks'},
            'B': {k: v for k, v in rB.items() if k != 'ranks'},
            'B_sat': {k: v for k, v in rBs.items() if k != 'ranks'},
            'LIVE': {k: v for k, v in rL.items() if k != 'ranks'},
            'hf_n': len(hf_idxs),
            'B_vs_A_hf': hf_gains(rA, rB),
            'B_sat_vs_A_hf': hf_gains(rA, rBs),
            'paged_n': sum(1 for r in test_A if r['ev']['is_paged']),
        }

    # Real temp-dir write -> close -> reload -> undo test for B & B_sat
    now = events[-1]['ts']
    tmp_dir = Path(tempfile.mkdtemp(prefix='sx_b_reload_'))
    try:
        iso_vocab = tmp_dir / 'personal_vocab.json'
        shutil.copy2(LIVE_VOCAB, iso_vocab)

        # Scenario 1: Real snapshot as-is (untouched counts)
        hai_results = {}
        for gname, pmode, sat, mdl in [
            ('A', 'A', False, mA_full),
            ('B', 'B', False, mB_full),
            ('B_sat', 'B', True, mBs_full),
            ('LIVE', 'A', False, live_model),
        ]:
            ms = UnifiedMemory(paged_mode=pmode, saturate_noctx=sat)
            ms.load_from_vocab_file(iso_vocab)
            hai_results[f'{gname}_real_snapshot'] = eval_hai(mdl, ms, rm_hai, hai_ai, now)

            # Scenario 2: First paged pick in empty session
            m1 = UnifiedMemory(paged_mode=pmode, saturate_noctx=sat)
            m1.record_event('hai', '氦', '', now, is_paged=True)
            hai_results[f'{gname}_first_paged'] = eval_hai(mdl, m1, rm_hai, hai_ai, now)

            # Scenario 3: Write -> close -> reload (no timestamps)
            f_tmp = tmp_dir / f'{gname}_session.json'
            m1.save_to_vocab_file(f_tmp)
            m2 = UnifiedMemory(paged_mode=pmode, saturate_noctx=sat)
            m2.load_from_vocab_file(f_tmp)
            hai_results[f'{gname}_after_reload'] = eval_hai(mdl, m2, rm_hai, hai_ai, now)

        # Detailed B persistence & undo symmetry check
        fb = tmp_dir / 'b_cycle.json'
        s1 = UnifiedMemory(paged_mode='B', saturate_noctx=False)
        s1.record_event('hai', '氦', '', now, is_paged=True)     # paged 1 -> eligible
        s1.record_event('hai', '孩', '', now, is_paged=False)    # normal 1 -> NOT eligible
        s1.record_event('hai', '海', '', now, is_paged=True)     # paged 1 -> eligible
        s1.record_event('hai', '海', '', now, is_paged=False)    # hits=2 -> marker cleared!
        s1.save_to_vocab_file(fb)
        raw_saved = json.loads(fb.read_text(encoding='utf8'))
        s2 = UnifiedMemory(paged_mode='B', saturate_noctx=False)
        s2.load_from_vocab_file(fb)
        cycle_check = {
            'saved_paged_recall_marker': raw_saved.get('paged_recall'),
            'reload_paged1_he_recalled': '氦' in s2.recall('hai'),
            'reload_normal1_hai_recalled': '孩' in s2.recall('hai'),
            'reload_hits2_hai_recalled': '海' in s2.recall('hai'),
            'reload_hits2_marker_cleared': ('hai', '海') not in s2.paged_recall,
        }
        # Undo the paged-1 pick and reload again
        s2.unrecord_event('hai', '氦', '', is_paged=True)
        s2.save_to_vocab_file(fb)
        s3 = UnifiedMemory(paged_mode='B', saturate_noctx=False)
        s3.load_from_vocab_file(fb)
        cycle_check['after_undo_reload_he_recalled'] = '氦' in s3.recall('hai')
        cycle_check['after_undo_reload_marker_left'] = ('hai', '氦') in s3.paged_recall
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    rep = {
        'lora_sha12': lora_sha,
        'live_weights_sha12': live_sha,
        'live_vocab_sha12': vocab_sha,
        'events_net': n_net,
        'train_n': split,
        'test_n': n_net - split,
        'recalled_pages_A': sum(1 for r in net_A if r['pg_ai'] is not None),
        'recalled_pages_B': sum(1 for r in net_B if r['pg_ai'] is not None),
        'recalled_page_diffs': diff_A_only,
        'holdout': holdout,
        'hai_results': hai_results,
        'b_cycle_check': cycle_check,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'DONE. REPORT={REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
