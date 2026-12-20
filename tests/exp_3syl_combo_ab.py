"""Isolated 3-syllable 2-token (1+2 / 2+1) combo prediction A/B experiment (Codex 22:16).

Groups:
  - A (baseline): real 32-bit Rime + Qwen3.5-2B Vulkan + live LoRA (94B214FD04C5) + frozen 25d FP32 MLP
  - B (experiment): same pool + up to 4 deduplicated full-coverage 2-token combos (1+2, 2+1) into same MLP

Strict isolation:
  - Reuses frozen_ranker_weights.json (723205866BAA) if present, else copies live weights into bench dir.
  - Never modifies live personal-2b.gguf, ranker_weights.json, or any user data.
  - Synthetic cases reported separately from real event stats.
  - Never prints private user context text.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_3syl_combo_ab.py
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_3syl_combo'
RESULT_PATH = OUT_DIR / 'three_syl_ab_result.json'
FROZEN_MLP = BENCH_DIR / 'exp_lora_lr' / 'frozen_ranker_weights.json'
LIVE_MLP = ROOT / 'ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'

SYNTH_CASES = [
    {'id': 's1', 'ctx': '你', 'code': 'xieyiduan', 'target': '写一段', 'kind': 'full'},
    {'id': 's2', 'ctx': '看，', 'code': 'xiehuifu', 'target': '写回复', 'kind': 'full'},
    {'id': 's3', 'ctx': '我想', 'code': 'shuoyixia', 'target': '说一下', 'kind': 'full'},
    {'id': 's4', 'ctx': '我想', 'code': 'shuoyx', 'target': '说一下', 'kind': 'mixed'},
    {'id': 's5', 'ctx': '我', 'code': 'kanyixia', 'target': '看一下', 'kind': 'full'},
    {'id': 's6_neg_top1', 'ctx': '我今天', 'code': 'xiangqude', 'target': '想去的', 'kind': 'full'},
    {'id': 's7_neg_prefix', 'ctx': '我', 'code': 'kanyixia', 'target': '看', 'kind': 'prefix'},
]


def _sha12(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12].upper()


def _query_rime(codes):
    helper = (
        f"import sys, json; sys.path.insert(0, r'{PLUGIN_ROOT}'); "
        f"from input_methods.suixie import rime_engine; "
        f"e = rime_engine.Engine(ephemeral=True); out = {{}}; "
        f"codes = {json.dumps(codes)};\n"
        "for c in codes:\n"
        "    e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        "    for ch in c: _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        "    out[c] = {'preedit': pre, 'page': list(pg or [])}\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    res = subprocess.run([str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper], capture_output=True, text=True, encoding='utf8')
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _classify_code(segs):
    vowels = set('aeiouv')
    has_full = any(bool(set(s) & vowels) for s in segs)
    has_init = any(not bool(set(s) & vowels) for s in segs)
    if has_full and has_init:
        return 'mixed'
    if has_full:
        return 'full'
    return 'abbr'


def _load_real_events():
    ev_path = ROOT / 'shadow_events.jsonl'
    if not ev_path.exists():
        return []
    out = []
    with ev_path.open(encoding='utf8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get('is_undo'):
                continue
            code = (r.get('norm_code') or r.get('code') or '').strip().lower()
            target = (r.get('target') or '').strip()
            if not code or not target or not re.fullmatch(r'[a-z]{3,20}', code):
                continue
            if not any('\u4e00' <= c <= '\u9fff' for c in target):
                continue
            out.append({
                'ts': float(r.get('ts') or 0.0),
                'ctx': r.get('ctx_tail') or '',
                'code': code,
                'target': target,
                'is_paging': bool(r.get('is_paging')),
            })
    return out


def _matches_exact_segs(word, segs, char_pinyins):
    if len(word) != len(segs):
        return False
    for ch, seg in zip(word, segs):
        pys = char_pinyins.get(ch, ())
        if seg in pys:
            continue
        if len(seg) == 1 and any(p.startswith(seg) for p in pys):
            continue
        return False
    return True


def _combo_3syl(direct, singles, engine, ctx, dist, segs, max_prefixes=4, max_out=4):
    """Search ONLY 1+2 and 2+1 full-coverage 2-token combos for exactly 3 segments."""
    if len(segs) != 3:
        return [], 0, 0.0
    t0 = time.perf_counter()
    char_pinyins = direct.char_pinyins
    weights, total = dist
    tot = float(total)
    if tot <= 0:
        return [], 0, 0.0

    def _collect_matches(sub_segs, exact_len):
        key = ''.join(sub_segs)
        if exact_len == 1:
            entries = singles.get(key, ())
        else:
            bucket = direct.by_abbr if len(key) == exact_len else direct.by_opening
            entries = bucket.get(key, ())
        best = {}
        for tid, w in entries:
            if len(w) != exact_len:
                continue
            raw = float(weights[tid])
            if raw <= 0:
                continue
            if not _matches_exact_segs(w, sub_segs, char_pinyins):
                continue
            if w not in best or best[w][0] < raw:
                best[w] = (raw, int(tid))
        return [(w, tid, math.log(raw / tot)) for w, (raw, tid) in sorted(best.items(), key=lambda kv: -kv[1][0])]

    # Gather prefixes for 1+2 and 2+1
    p1 = _collect_matches(segs[:1], 1)
    p2 = _collect_matches(segs[:2], 2)
    prefixes = []
    # Balance both splits when available (up to max_prefixes=4)
    if p1:
        prefixes.append((1, p1[0]))
    if p2:
        prefixes.append((2, p2[0]))
    rest = [(1, x) for x in p1[1:4]] + [(2, x) for x in p2[1:4]]
    rest.sort(key=lambda item: -item[1][2])
    for item in rest:
        if len(prefixes) >= max_prefixes:
            break
        prefixes.append(item)

    uncached = 0
    combos = {}
    for split_len, (pw, ptid, lp1) in prefixes:
        rem_segs = segs[split_len:]
        rem_len = 3 - split_len
        d2 = engine.continuation_distribution(ctx or '用户：', [ptid])
        uncached += 1
        w2, tot2 = d2
        f2 = float(tot2)
        if f2 <= 0:
            continue
        key2 = ''.join(rem_segs)
        entries2 = singles.get(key2, ()) if rem_len == 1 else (
            direct.by_abbr if len(key2) == rem_len else direct.by_opening
        ).get(key2, ())
        best2 = {}
        for tid2, w in entries2:
            if len(w) != rem_len:
                continue
            raw2 = float(w2[tid2])
            if raw2 <= 0:
                continue
            if not _matches_exact_segs(w, rem_segs, char_pinyins):
                continue
            if w not in best2 or best2[w][0] < raw2:
                best2[w] = (raw2, int(tid2))
        for sw, (raw2, _tid2) in sorted(best2.items(), key=lambda kv: -kv[1][0])[:4]:
            full_w = pw + sw
            nlp = lp1 + math.log(raw2 / f2)
            if full_w not in combos or combos[full_w] < nlp:
                combos[full_w] = nlp

    ranked = sorted(combos.items(), key=lambda kv: -kv[1])[:max_out]
    ms = (time.perf_counter() - t0) * 1000.0
    # Map cumulative log-prob -> probability space without exceeding 1.0
    return [(w, math.exp(lp)) for w, lp in ranked], uncached, ms


def _rank_pool(offline, shadow_eval, ai_items, rime_page, code, ctx, mem, pre, ts):
    u_cands, meta = shadow_eval.build_raw_union(
        ai_items, rime_page, code, False, ctx, mem, True, pre, count=8
    )
    if not u_cands:
        return [], []
    _, _, feats = shadow_eval.extract_shared_features(
        (), u_cands, ai_items, rime_page, pre, meta['norm_code'],
        meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
    )
    scores = offline.score_mlp(feats) or [0.0] * len(u_cands)
    order = sorted(range(len(u_cands)), key=lambda i: (-scores[i], i))
    return [u_cands[i].lstrip() for i in order], [round(float(scores[i]), 4) for i in order]


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import incremental_decode, rerank, shadow_eval
    from sentence_search import SentenceSearch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mlp_path = FROZEN_MLP if FROZEN_MLP.exists() else (OUT_DIR / 'frozen_mlp.json')
    if not mlp_path.exists():
        shutil.copy2(LIVE_MLP, mlp_path)
    mlp_sha = _sha12(mlp_path)
    lora_sha = _sha12(LIVE_LORA)
    offline = shadow_eval.OfflineRankerBundle(weights_path=str(mlp_path))
    if not offline.maybe_reload():
        raise RuntimeError(f'Failed to load frozen MLP: {mlp_path}')

    raw_events = _load_real_events()
    all_codes = sorted({c['code'] for c in SYNTH_CASES} | {e['code'] for e in raw_events})
    rime_map = _query_rime(all_codes)

    def _segs(pre):
        return [s for s in pre.lower().replace("'", ' ').split() if s]

    # Collect real events whose actual Rime preedit has EXACTLY 3 syllables
    real_3syl = []
    for ev in raw_events:
        rm = rime_map[ev['code']]
        segs = _segs(rm['preedit'])
        if len(segs) == 3:
            real_3syl.append({
                'ctx': ev['ctx'],
                'code': ev['code'],
                'segs': segs,
                'target': ev['target'],
                'kind': _classify_code(segs),
                'is_full_target': len(ev['target']) >= 3,
                'ts': ev['ts'],
                'is_paging': ev['is_paging'],
                'preedit': rm['preedit'],
                'page': rm['page'],
            })

    print(f'LoRA={lora_sha} FrozenMLP={mlp_sha} Real3syl={len(real_3syl)} (full_target={sum(1 for r in real_3syl if r["is_full_target"])}, prefix_target={sum(1 for r in real_3syl if not r["is_full_target"])})', flush=True)

    engine = Predictor(2)
    index = InitialIndex(engine)
    direct = incremental_decode.DirectAbbrIndex(index)
    ss = SentenceSearch(index, direct)

    try:
        engine.adapter(LIVE_LORA)
        # Verify LoRA actually loaded
        print(f'Active adapter_key={getattr(engine, "adapter_key", None)}', flush=True)
        # Warmup
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        # --- 1) Synthetic cases (reported separately) ---
        synth_out = []
        mem_s = rerank.PersonalMemory()
        print('\n=== SYNTHETIC 3-SYLLABLE CASES ===', flush=True)
        for c in SYNTH_CASES:
            rm = rime_map[c['code']]
            segs = _segs(rm['preedit'])
            engine.reset()
            engine.capture_distribution = True
            engine.predict(c['ctx'] or '。')
            dist = engine.distribution
            ai_a = index.spelling(c['code'], dist[0], dist[1], 8, mode=2) if dist else []
            combos, n_unc, ms_c = _combo_3syl(direct, ss.singles, engine, c['ctx'], dist, segs)

            # Merge combos into AI list preserving stronger existing probabilities
            ai_map = {w.lstrip(): float(p) for w, p in ai_a}
            for cw, cp in combos:
                if cw not in ai_map or cp > ai_map[cw]:
                    ai_map[cw] = cp
            ai_b = sorted(ai_map.items(), key=lambda kv: -kv[1])

            ts_now = 1000.0
            rank_a, _ = _rank_pool(offline, shadow_eval, ai_a, rm['page'], c['code'], c['ctx'], mem_s, rm['preedit'], ts_now)
            rank_b, _ = _rank_pool(offline, shadow_eval, ai_b, rm['page'], c['code'], c['ctx'], mem_s, rm['preedit'], ts_now)
            t = c['target']
            ra = (rank_a.index(t) + 1) if t in rank_a else 0
            rb = (rank_b.index(t) + 1) if t in rank_b else 0
            no_shuoyao = all(w != '说要' for w, _ in combos)
            rec = {
                'id': c['id'], 'code': c['code'], 'segs': segs, 'target': t,
                'A_top5': rank_a[:5], 'B_top5': rank_b[:5],
                'combos': [(w, round(p, 6)) for w, p in combos],
                'A_rank': ra, 'B_rank': rb, 'combo_ms': round(ms_c, 1), 'uncached': n_unc,
                'no_shuoyao': no_shuoyao,
            }
            synth_out.append(rec)
            print(f"[{c['id']}] {c['ctx']} + {' '.join(segs)} -> {t} | A={ra} {rank_a[:5]} | B={rb} {rank_b[:5]} | combos={[w for w,_ in combos]} ({ms_c:.1f}ms, {n_unc} calls)")

        # --- 2) Real 3-syllable events (chronological, empty starting memory) ---
        mem_a = rerank.PersonalMemory()
        mem_b = rerank.PersonalMemory()
        stats = {
            'full': {'n': 0, 'A_pool': 0, 'B_pool': 0, 'A_t1': 0, 'A_t3': 0, 'A_t8': 0, 'B_t1': 0, 'B_t3': 0, 'B_t8': 0, 'win': 0, 'loss': 0, 'hurt_top1': 0, 'new_recalled': 0, 'new_ranked_low': 0, 'combo_ms': [], 'uncached': []},
            'prefix': {'n': 0, 'A_t1': 0, 'B_t1': 0, 'win': 0, 'loss': 0, 'hurt_top1': 0},
        }
        by_kind = {}
        for r in real_3syl:
            ctx, code, segs, target, ts = r['ctx'], r['code'], r['segs'], r['target'], r['ts']
            engine.reset()
            engine.capture_distribution = True
            engine.predict(ctx or '。')
            dist = engine.distribution
            ai_a = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
            combos, n_unc, ms_c = _combo_3syl(direct, ss.singles, engine, ctx, dist, segs)
            ai_map = {w.lstrip(): float(p) for w, p in ai_a}
            for cw, cp in combos:
                if cw not in ai_map or cp > ai_map[cw]:
                    ai_map[cw] = cp
            ai_b = sorted(ai_map.items(), key=lambda kv: -kv[1])

            rank_a, _ = _rank_pool(offline, shadow_eval, ai_a, r['page'], code, ctx, mem_a, r['preedit'], ts)
            rank_b, _ = _rank_pool(offline, shadow_eval, ai_b, r['page'], code, ctx, mem_b, r['preedit'], ts)
            ra = (rank_a.index(target) + 1) if target in rank_a else 0
            rb = (rank_b.index(target) + 1) if target in rank_b else 0

            if r['is_full_target']:
                st = stats['full']
                st['n'] += 1
                st['combo_ms'].append(ms_c)
                st['uncached'].append(n_unc)
                if ra > 0: st['A_pool'] += 1
                if rb > 0: st['B_pool'] += 1
                if ra == 1: st['A_t1'] += 1
                if 1 <= ra <= 3: st['A_t3'] += 1
                if 1 <= ra <= 8: st['A_t8'] += 1
                if rb == 1: st['B_t1'] += 1
                if 1 <= rb <= 3: st['B_t3'] += 1
                if 1 <= rb <= 8: st['B_t8'] += 1
                if rb == 1 and ra != 1: st['win'] += 1
                if ra == 1 and rb != 1:
                    st['loss'] += 1
                    st['hurt_top1'] += 1
                if ra == 0 and rb > 0:
                    st['new_recalled'] += 1
                    if rb > 3:
                        st['new_ranked_low'] += 1
                k = r['kind']
                bk = by_kind.setdefault(k, {'n': 0, 'A_t1': 0, 'B_t1': 0, 'A_pool': 0, 'B_pool': 0})
                bk['n'] += 1
                if ra == 1: bk['A_t1'] += 1
                if rb == 1: bk['B_t1'] += 1
                if ra > 0: bk['A_pool'] += 1
                if rb > 0: bk['B_pool'] += 1
            else:
                st = stats['prefix']
                st['n'] += 1
                if ra == 1: st['A_t1'] += 1
                if rb == 1: st['B_t1'] += 1
                if rb == 1 and ra != 1: st['win'] += 1
                if ra == 1 and rb != 1:
                    st['loss'] += 1
                    st['hurt_top1'] += 1

            delta = 2 if r['is_paging'] else 1
            mem_a.record(code, target, ctx, now=ts, delta=delta)
            mem_b.record(code, target, ctx, now=ts, delta=delta)
    finally:
        engine.close()

    ms_list = sorted(stats['full']['combo_ms'])
    p50 = round(ms_list[len(ms_list) // 2], 1) if ms_list else 0.0
    p95 = round(ms_list[min(len(ms_list) - 1, int(round(0.95 * (len(ms_list) - 1))))], 1) if ms_list else 0.0
    avg_unc = round(sum(stats['full']['uncached']) / max(1, len(stats['full']['uncached'])), 2)

    print('\n=== REAL 3-SYLLABLE FULL-TARGET SUMMARY ===')
    sf = stats['full']
    print(f"n={sf['n']} | pool A={sf['A_pool']} -> B={sf['B_pool']} (+{sf['new_recalled']}, ranked>3={sf['new_ranked_low']})")
    print(f"Top1 A={sf['A_t1']} -> B={sf['B_t1']} (win={sf['win']}, loss={sf['loss']}, hurt_top1={sf['hurt_top1']})")
    print(f"Top3 A={sf['A_t3']} -> B={sf['B_t3']} | Top8 A={sf['A_t8']} -> B={sf['B_t8']}")
    print(f"By kind: {by_kind}")
    print(f"Combo latency p50/p95={p50}/{p95}ms, avg_uncached={avg_unc}")
    print(f"Prefix-only n={stats['prefix']['n']}: Top1 A={stats['prefix']['A_t1']} -> B={stats['prefix']['B_t1']} (win={stats['prefix']['win']}, loss={stats['prefix']['loss']}, hurt={stats['prefix']['hurt_top1']})")

    payload = {
        'lora_sha12': lora_sha,
        'frozen_mlp_sha12': mlp_sha,
        'synth': synth_out,
        'real_full': {k: v for k, v in sf.items() if k not in ('combo_ms', 'uncached')},
        'real_full_by_kind': by_kind,
        'real_full_latency': {'p50_ms': p50, 'p95_ms': p95, 'avg_uncached': avg_unc},
        'real_prefix': stats['prefix'],
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf8')
    print('SAVED:', RESULT_PATH)


if __name__ == '__main__':
    main()
