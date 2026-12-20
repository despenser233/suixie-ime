"""3-syllable A vs C (fixed top-3, Beam fills 4..8) and C2 (Beam fills 4..5) experiment (Codex 22:24).

Strict isolation:
  - Real 32-bit PIME Rime + Qwen3.5-2B Vulkan + live LoRA (94B214FD04C5) + frozen 25d FP32 MLP (723205866BAA).
  - Never modifies live personal-2b.gguf, ranker_weights.json, or user data.
  - Saves anonymized per-row ranks and timings (no private user context text).

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_3syl_ac.py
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

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_3syl_ac'
RESULT_PATH = OUT_DIR / 'three_syl_ac_result.json'
FROZEN_MLP = BENCH_DIR / 'exp_lora_lr' / 'frozen_ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'

SYNTH_CASES = [
    {'id': 's1', 'ctx': '你', 'code': 'xieyiduan', 'target': '写一段', 'kind': 'full'},
    {'id': 's2', 'ctx': '看，', 'code': 'xiehuifu', 'target': '写回复', 'kind': 'full'},
    {'id': 's3', 'ctx': '我想', 'code': 'shuoyixia', 'target': '说一下', 'kind': 'full'},
    {'id': 's4', 'ctx': '我想', 'code': 'shuoyx', 'target': '说一下', 'kind': 'mixed'},
    {'id': 's5', 'ctx': '我', 'code': 'kanyixia', 'target': '看一下', 'kind': 'full'},
    {'id': 's6_neg_prefix', 'ctx': '我', 'code': 'kanyixia', 'target': '看', 'kind': 'prefix'},
]


def _sha12(path):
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


def _segs(pre):
    return [s for s in pre.lower().replace("'", ' ').split() if s]


def _classify_code(segs):
    vowels = set('aeiouv')
    has_full = any(bool(set(s) & vowels) for s in segs)
    has_init = any(not bool(set(s) & vowels) for s in segs)
    if has_full and has_init:
        return 'mixed'
    if has_full:
        return 'full'
    return 'abbr'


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


def _combo_3syl_all(direct, singles, engine, ctx, dist, segs, max_prefixes=4):
    """Return deduplicated full-coverage 1+2 / 2+1 combos sorted by cumulative log-prob (no premature truncation)."""
    t0 = time.perf_counter()
    char_pinyins = direct.char_pinyins
    weights, total = dist
    tot = float(total)
    if tot <= 0 or len(segs) != 3:
        return [], 0, 0.0

    def _collect(sub_segs, exact_len):
        key = ''.join(sub_segs)
        entries = singles.get(key, ()) if exact_len == 1 else (
            direct.by_abbr if len(key) == exact_len else direct.by_opening
        ).get(key, ())
        best = {}
        for tid, w in entries:
            if len(w) != exact_len:
                continue
            raw = float(weights[tid])
            if raw <= 0 or not _matches_exact_segs(w, sub_segs, char_pinyins):
                continue
            if w not in best or best[w][0] < raw:
                best[w] = (raw, int(tid))
        return [(w, tid, math.log(raw / tot)) for w, (raw, tid) in sorted(best.items(), key=lambda kv: -kv[1][0])]

    p1 = _collect(segs[:1], 1)
    p2 = _collect(segs[:2], 2)
    prefixes = []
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
            if raw2 <= 0 or not _matches_exact_segs(w, rem_segs, char_pinyins):
                continue
            if w not in best2 or best2[w][0] < raw2:
                best2[w] = (raw2, int(tid2))
        for sw, (raw2, _tid2) in sorted(best2.items(), key=lambda kv: -kv[1][0])[:6]:
            full_w = pw + sw
            nlp = lp1 + math.log(raw2 / f2)
            if full_w not in combos or combos[full_w] < nlp:
                combos[full_w] = nlp

    ranked = sorted(combos.items(), key=lambda kv: -kv[1])
    ms = (time.perf_counter() - t0) * 1000.0
    return [(w, lp) for w, lp in ranked], uncached, ms


def _merge_fixed_top3(base_ranked, combos, max_beam_add=5, limit=8):
    """Keep base_ranked[:3] fixed; append up to max_beam_add deduped combos; backfill from base_ranked[3:]."""
    rows = [w for w in base_ranked[:3]]
    used = set(rows)
    added = 0
    for w, _lp in combos:
        if added >= max_beam_add or len(rows) >= limit:
            break
        if w in used:
            continue
        rows.append(w)
        used.add(w)
        added += 1
    for w in base_ranked[3:]:
        if len(rows) >= limit:
            break
        if w not in used:
            rows.append(w)
            used.add(w)
    return rows


def _rank_pool(offline, shadow_eval, ai_items, rime_page, code, ctx, mem, pre, ts):
    u_cands, meta = shadow_eval.build_raw_union(
        ai_items, rime_page, code, False, ctx, mem, True, pre, count=8
    )
    if not u_cands:
        return []
    _, _, feats = shadow_eval.extract_shared_features(
        (), u_cands, ai_items, rime_page, pre, meta['norm_code'],
        meta['is_syllable'], ctx, mem, ts, meta, learning_on=True,
    )
    scores = offline.score_mlp(feats) or [0.0] * len(u_cands)
    order = sorted(range(len(u_cands)), key=lambda i: (-scores[i], i))
    return [u_cands[i].lstrip() for i in order]


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(q / 100.0 * (len(s) - 1))))], 1)


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import incremental_decode, rerank, shadow_eval
    from sentence_search import SentenceSearch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    offline = shadow_eval.OfflineRankerBundle(weights_path=str(FROZEN_MLP))
    if not offline.maybe_reload():
        raise RuntimeError(f'Missing frozen MLP: {FROZEN_MLP}')
    lora_sha = _sha12(LIVE_LORA)
    mlp_sha = _sha12(FROZEN_MLP)

    # Load real events
    ev_path = ROOT / 'shadow_events.jsonl'
    raw_events = []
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
            raw_events.append({
                'ts': float(r.get('ts') or 0.0),
                'ctx': r.get('ctx_tail') or '',
                'code': code,
                'target': target,
                'is_paging': bool(r.get('is_paging')),
            })

    all_codes = sorted({c['code'] for c in SYNTH_CASES} | {e['code'] for e in raw_events})
    rime_map = _query_rime(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    direct = incremental_decode.DirectAbbrIndex(index)
    ss = SentenceSearch(index, direct)

    real_3syl = []
    for ev in raw_events:
        rm = rime_map[ev['code']]
        segs = _segs(rm['preedit'])
        if len(segs) == 3:
            is_aligned_full = _matches_exact_segs(ev['target'], segs, direct.char_pinyins)
            real_3syl.append({
                'ctx': ev['ctx'],
                'code': ev['code'],
                'segs': segs,
                'target': ev['target'],
                'kind': _classify_code(segs),
                'is_aligned_full': is_aligned_full,
                'ts': ev['ts'],
                'is_paging': ev['is_paging'],
                'preedit': rm['preedit'],
                'page': rm['page'],
            })

    print(f'LoRA={lora_sha} FrozenMLP={mlp_sha} Real3syl={len(real_3syl)} (aligned_full={sum(1 for r in real_3syl if r["is_aligned_full"])})', flush=True)

    synth_out = []
    rows_out = []
    try:
        engine.adapter(LIVE_LORA)
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        # --- Synthetic cases ---
        mem_s = rerank.PersonalMemory()
        print('\n=== SYNTHETIC A vs C (slots 4..8) vs C2 (slots 4..5) ===')
        for c in SYNTH_CASES:
            rm = rime_map[c['code']]
            segs = _segs(rm['preedit'])
            engine.reset()
            engine.capture_distribution = True
            engine.predict(c['ctx'] or '。')
            dist = engine.distribution
            ai_a = index.spelling(c['code'], dist[0], dist[1], 8, mode=2) if dist else []
            base_ranked = _rank_pool(offline, shadow_eval, ai_a, rm['page'], c['code'], c['ctx'], mem_s, rm['preedit'], 1000.0)
            combos, n_unc, ms_c = _combo_3syl_all(direct, ss.singles, engine, c['ctx'], dist, segs)

            page_a = base_ranked[:8]
            page_c = _merge_fixed_top3(base_ranked, combos, max_beam_add=5, limit=8)
            page_c2 = _merge_fixed_top3(base_ranked, combos, max_beam_add=2, limit=8)
            t = c['target']
            ra = (page_a.index(t) + 1) if t in page_a else 0
            rc = (page_c.index(t) + 1) if t in page_c else 0
            rc2 = (page_c2.index(t) + 1) if t in page_c2 else 0
            rec = {
                'id': c['id'], 'code': c['code'], 'target': t,
                'A_rank': ra, 'C_rank': rc, 'C2_rank': rc2,
                'A': page_a, 'C': page_c, 'C2': page_c2,
                'combo_ms': round(ms_c, 1), 'uncached': n_unc,
            }
            synth_out.append(rec)
            print(f"[{c['id']}] {c['ctx']}+{c['code']} -> {t} | A={ra} C={rc} C2={rc2} | C={page_c} ({ms_c:.1f}ms)")

        # --- Real 3-syllable events (anonymized per-row) ---
        mem = rerank.PersonalMemory()
        for idx, r in enumerate(real_3syl, 1):
            ctx, code, segs, target, ts = r['ctx'], r['code'], r['segs'], r['target'], r['ts']
            engine.reset()
            engine.capture_distribution = True
            engine.predict(ctx or '。')
            dist = engine.distribution
            ai_a = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
            base_ranked = _rank_pool(offline, shadow_eval, ai_a, r['page'], code, ctx, mem, r['preedit'], ts)
            combos, n_unc, ms_c = _combo_3syl_all(direct, ss.singles, engine, ctx, dist, segs)

            page_a = base_ranked[:8]
            page_c = _merge_fixed_top3(base_ranked, combos, max_beam_add=5, limit=8)
            page_c2 = _merge_fixed_top3(base_ranked, combos, max_beam_add=2, limit=8)
            ra = (page_a.index(target) + 1) if target in page_a else 0
            rc = (page_c.index(target) + 1) if target in page_c else 0
            rc2 = (page_c2.index(target) + 1) if target in page_c2 else 0
            in_combo = any(w == target for w, _ in combos)
            assert page_a[:3] == page_c[:3] == page_c2[:3], 'Top-3 invariance violated!'

            rows_out.append({
                'idx': idx,
                'kind': r['kind'],
                'aligned_full': r['is_aligned_full'],
                'A_rank': ra,
                'C_rank': rc,
                'C2_rank': rc2,
                'in_combo': in_combo,
                'combo_ms': round(ms_c, 1),
                'uncached': n_unc,
            })
            delta = 2 if r['is_paging'] else 1
            mem.record(code, target, ctx, now=ts, delta=delta)
    finally:
        engine.close()

    def _summarize(subset, group_key):
        n = len(subset)
        t1 = sum(1 for r in subset if r[group_key] == 1)
        t3 = sum(1 for r in subset if 1 <= r[group_key] <= 3)
        t8 = sum(1 for r in subset if 1 <= r[group_key] <= 8)
        t8_100 = sum(1 for r in subset if (1 <= r['A_rank'] <= 3 and r[group_key] == r['A_rank']) or (1 <= r[group_key] <= 8 and r['combo_ms'] <= 100.0))
        t8_150 = sum(1 for r in subset if (1 <= r['A_rank'] <= 3 and r[group_key] == r['A_rank']) or (1 <= r[group_key] <= 8 and r['combo_ms'] <= 150.0))
        gain8 = sum(1 for r in subset if r['A_rank'] == 0 and 1 <= r[group_key] <= 8)
        loss8 = sum(1 for r in subset if 1 <= r['A_rank'] <= 8 and r[group_key] == 0)
        slot48_orig = [r for r in subset if 4 <= r['A_rank'] <= 8]
        slot48_delayed = sum(1 for r in slot48_orig if r[group_key] > r['A_rank'])
        slot48_dropped = sum(1 for r in slot48_orig if r[group_key] == 0)
        return {
            'n': n, 't1': t1, 't3': t3, 't8': t8,
            't8_100ms': t8_100, 't8_150ms': t8_150,
            'gain8': gain8, 'loss8': loss8,
            'slot48_n': len(slot48_orig), 'slot48_delayed': slot48_delayed, 'slot48_dropped': slot48_dropped,
        }

    combo_ms = [r['combo_ms'] for r in rows_out]
    miss4 = [r for r in rows_out if r['A_rank'] == 0]
    summary = {
        'all': {g: _summarize(rows_out, g) for g in ('A_rank', 'C_rank', 'C2_rank')},
        'aligned_full': {g: _summarize([r for r in rows_out if r['aligned_full']], g) for g in ('A_rank', 'C_rank', 'C2_rank')},
        'miss4_in_combo': sum(1 for r in miss4 if r['in_combo']),
        'miss4_total': len(miss4),
        'combo_ms_p50': _pct(combo_ms, 50),
        'combo_ms_p95': _pct(combo_ms, 95),
        'avg_uncached': round(sum(r['uncached'] for r in rows_out) / max(1, len(rows_out)), 2),
        'top3_identical_all': all(r['A_rank'] == r['C_rank'] for r in rows_out if 1 <= r['A_rank'] <= 3),
    }
    print('\n=== REAL 3-SYLLABLE SUMMARY (Top-3 invariance verified!) ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    payload = {
        'lora_sha12': lora_sha,
        'frozen_mlp_sha12': mlp_sha,
        'synth': synth_out,
        'summary': summary,
        'rows': rows_out,
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf8')
    print('SAVED:', RESULT_PATH)


if __name__ == '__main__':
    main()
