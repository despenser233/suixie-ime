"""Isolated A/B/C comparison for multi-word beam search (Codex 22:00 & 22:03).

Groups:
  - A: current 21:58 level-by-level sentence_search.py (width=4) + current GrowingPage append rule
  - B: same search output as A + 22:00 display rule (4-syllable: depth 2 adds <=1 AI word, defers base fill)
  - C: best-first single-path expansion (max 3 uncached calls in batch 1, finish 1-syllable-left prefix first,
       cross-depth comparison of complete matches by raw cumulative log-prob S, fixed displayed slots)

Strict note:
  - Measures worker/GrowingPage snapshot time (NOT TSF candidate window paint time).
  - Clears continuation cache between A and C so latency comparisons are fair.
  - Never prints private user context text; only synthetic cases and anonymized aggregate stats.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_beam_abc.py
"""
import json
import math
import os
import pickle
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_beam_abc'
RESULT_PATH = OUT_DIR / 'beam_abc_result.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'

SYNTH_CASES = [
    {'id': 's1', 'ctx': '为什么', 'segs': ['hui', 'z', 'y', 'n'], 'code': 'huizyn', 'target': '会这样呢', 'alt': ['会怎样呢']},
    {'id': 's2', 'ctx': '这是什么', 'segs': ['hui', 'z', 'y', 'n'], 'code': 'huizyn', 'target': '会这样呢', 'alt': ['会怎样呢']},
    {'id': 's3', 'ctx': '我今天', 'segs': ['xiang', 'c', 'h', 'g'], 'code': 'xiangchg', 'target': '想吃火锅', 'alt': []},
    {'id': 's4', 'ctx': '看，', 'segs': ['xie', 'hui', 'fu'], 'code': 'xiehuifu', 'target': '写回复', 'alt': []},
]


def _query_rime_batch(codes):
    """Fetch real 32-bit Rime base candidates & preedit for a list of codes."""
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


def _load_real_4syl_cases(limit=20):
    """Extract real >=4-syllable Chinese events from shadow_events.jsonl (anonymized in output)."""
    ev_path = ROOT / 'shadow_events.jsonl'
    if not ev_path.exists():
        return []
    cases = []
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
            if len(code) < 6 or not re.fullmatch(r'[a-z]+', code):
                continue
            if not any('\u4e00' <= c <= '\u9fff' for c in target):
                continue
            # Only keep full-sentence-like targets (len >= 3) separately labeled
            if len(target) >= 3:
                cases.append({
                    'id': f'r{len(cases) + 1}',
                    'ctx': r.get('ctx_tail') or '',
                    'code': code,
                    'target': target,
                    'is_full_target': len(target) >= 4,
                    'displayed': list(r.get('displayed') or []),
                })
    return cases[-limit:]


def _text(item):
    return item[0] if isinstance(item, (list, tuple)) else str(item)


def _sim_growing_page_B(base, segments, depth_results, limit=8):
    """22:00 rule: for 4-syllable inputs, depth 2 adds <=1 AI word and defers base fill to depth 3."""
    rows = list(base[:1])
    used = {_text(w).lstrip() for w in rows}
    timeline = []
    for depth, elapsed_ms, res in depth_results:
        more = bool(res.get('beam')) and depth < 4
        if len(segments) == 4 and depth == 2 and more:
            # Keep slot 1 fixed; append at most 1 unique AI word; defer base fill.
            for item in res.get('words', ()):
                w = item['text']
                if w not in used:
                    rows.append(w)
                    used.add(w)
                    break
        else:
            capacity = min(limit, depth * 2) if more else limit
            added = 0
            words = res.get('words', ())
            if len(segments) == 4 and depth == 3:
                # Prioritize complete coverage matches
                words = sorted(words, key=lambda it: (0 if it.get('full_cover') else 1, -float(it.get('score', -999))))
            for item in words:
                w = item['text']
                if w in used or len(rows) >= capacity:
                    continue
                rows.append(w)
                used.add(w)
                added += 1
                if added >= 2:
                    break
            for item in base:
                if len(rows) >= capacity:
                    break
                w = _text(item).lstrip()
                if w not in used:
                    rows.append(item)
                    used.add(w)
        timeline.append((depth, round(elapsed_ms, 1), list(rows)))
        if not more or len(rows) >= limit:
            break
    # Ensure filled if search ended early
    for item in base:
        if len(rows) >= limit:
            break
        w = _text(item).lstrip()
        if w not in used:
            rows.append(item)
            used.add(w)
    return timeline, rows


def _run_group_C(ss, engine, ctx, dist, segs, base, budget_ms=60.0, max_uncached_batch1=3, width=4, limit=8):
    """Best-first single-path expansion (Codex 22:03 proposal)."""
    target_len = len(segs)
    t_start = time.perf_counter()
    cache = OrderedDict()
    uncached_calls = 0

    def get_dist(ids):
        nonlocal uncached_calls
        key = tuple(ids)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        uncached_calls += 1
        d = engine.continuation_distribution(ctx or '用户：', ids)
        cache[key] = d
        if len(cache) > 64:
            cache.popitem(last=False)
        return d

    # Step 1: initial openings (top-1 + alternate different length if available + rest up to width)
    openings = list(ss.matches(segs, dist, opening=True, limit=max(6, width)))
    if not openings:
        openings = [x for x in ss.matches(segs, dist, opening=False, limit=width) if len(x[0]) < target_len]
    queue = []
    if openings:
        first = openings[0]
        queue.append((first[0], [first[1]], first[2]))
        first_len = len(first[0])
        alt = next((x for x in openings[1:] if len(x[0]) != first_len), None)
        if alt is not None:
            queue.append((alt[0], [alt[1]], alt[2]))
        for x in openings[1:]:
            if len(queue) >= width:
                break
            if alt is not None and x[0] == alt[0]:
                continue
            queue.append((x[0], [x[1]], x[2]))

    complete = {}  # text -> (text, ids, lp, n_tok)
    expanded_prefixes = set()
    batch1_done = False
    timeline = []
    rows = list(base[:1])
    used = {_text(w).lstrip() for w in rows}

    def emit_rows(words_pool, fill_base=False):
        nonlocal rows
        added = 0
        for item in sorted(words_pool, key=lambda x: -x[2]):
            w = item[0]
            if w in used or len(rows) >= limit:
                continue
            rows.append(w)
            used.add(w)
            added += 1
            if not fill_base and added >= 2:
                break
        if fill_base:
            for item in base:
                if len(rows) >= limit:
                    break
                w = _text(item).lstrip()
                if w not in used:
                    rows.append(item)
                    used.add(w)

    # Batch 1: up to max_uncached_batch1 decodes (soft budget_ms checked before each decode)
    last_expanded_one_syl_left = None
    while queue and uncached_calls < max_uncached_batch1:
        elapsed = (time.perf_counter() - t_start) * 1000.0
        if uncached_calls > 0 and elapsed >= budget_ms:
            break
        # Priority rule: if we just produced a strong prefix with only 1 syllable left, finish it first!
        pick_idx = 0
        if last_expanded_one_syl_left is not None:
            for idx, item in enumerate(queue):
                if item[0] == last_expanded_one_syl_left:
                    pick_idx = idx
                    break
            last_expanded_one_syl_left = None
        else:
            # Prune/defer prefixes whose raw cumulative lp is already below K=2 best complete match
            if len(complete) >= 2:
                kth_lp = sorted((v[2] for v in complete.values()), reverse=True)[1]
                viables = [i for i, it in enumerate(queue) if it[2] >= kth_lp]
                if not viables:
                    break
                pick_idx = max(viables, key=lambda i: queue[i][2] / len(queue[i][0]))
            else:
                pick_idx = max(range(len(queue)), key=lambda i: queue[i][2] / len(queue[i][0]))

        prefix, ids, lp = queue.pop(pick_idx)
        if tuple(ids) in expanded_prefixes:
            continue
        expanded_prefixes.add(tuple(ids))
        d2 = get_dist(ids)
        rem = segs[len(prefix):]
        best_next_1left = None
        for word, tid, score in ss.matches(rem, d2, limit=6):
            text = prefix + word
            nlp = lp + score
            if len(text) == target_len:
                if text not in complete or complete[text][2] < nlp:
                    complete[text] = (text, ids + [tid], nlp, len(ids) + 1)
            elif len(text) < target_len and len(ids) + 1 < 4:
                queue.append((text, ids + [tid], nlp))
                if target_len - len(text) == 1:
                    if best_next_1left is None or nlp > best_next_1left[1]:
                        best_next_1left = (text, nlp)
        # Keep top unique partial prefixes up to width*2
        dedup_q = {}
        for p, i_list, score in queue:
            if p not in dedup_q or dedup_q[p][2] < score:
                dedup_q[p] = (p, i_list, score)
        queue = sorted(dedup_q.values(), key=lambda x: -x[2] / len(x[0]))[:width * 2]
        if best_next_1left is not None:
            last_expanded_one_syl_left = best_next_1left[0]

    batch1_ms = (time.perf_counter() - t_start) * 1000.0
    if complete:
        emit_rows(complete.values(), fill_base=False)
        timeline.append(('batch1', round(batch1_ms, 1), list(rows)))
    else:
        emit_rows([], fill_base=True)
        timeline.append(('batch1_fallback', round(batch1_ms, 1), list(rows)))
    batch1_done = True

    # Background continuation (remaining prefixes, up to 6 more uncached calls)
    extra_budget = 6
    while queue and extra_budget > 0:
        if len(complete) >= 2:
            kth_lp = sorted((v[2] for v in complete.values()), reverse=True)[1]
            queue = [it for it in queue if it[2] >= kth_lp]
            if not queue:
                break
        prefix, ids, lp = queue.pop(0)
        if tuple(ids) in expanded_prefixes:
            continue
        expanded_prefixes.add(tuple(ids))
        d2 = get_dist(ids)
        extra_budget -= 1
        for word, tid, score in ss.matches(segs[len(prefix):], d2, limit=6):
            text = prefix + word
            nlp = lp + score
            if len(text) == target_len:
                if text not in complete or complete[text][2] < nlp:
                    complete[text] = (text, ids + [tid], nlp, len(ids) + 1)
            elif len(text) < target_len and len(ids) + 1 < 4:
                queue.append((text, ids + [tid], nlp))
        queue = sorted(queue, key=lambda x: -x[2] / len(x[0]))[:width * 2]

    final_ms = (time.perf_counter() - t_start) * 1000.0
    emit_rows(complete.values(), fill_base=True)
    timeline.append(('final', round(final_ms, 1), list(rows)))
    return {
        'timeline': timeline,
        'final_rows': rows,
        'batch1_ms': round(batch1_ms, 1),
        'final_ms': round(final_ms, 1),
        'uncached_calls': uncached_calls,
        'complete_top': sorted([(v[0], round(v[2], 3), v[3]) for v in complete.values()], key=lambda x: -x[1])[:4],
    }


def _find_first_visible(timeline, targets):
    for stage, ms, rows in timeline:
        texts = [_text(r).lstrip() for r in rows]
        for t in targets:
            if t in texts:
                return ms, texts.index(t) + 1, stage
    return None, 0, None


def _rank_at_time(timeline, targets, limit_ms):
    best_rows = None
    for stage, ms, rows in timeline:
        if ms <= limit_ms:
            best_rows = rows
    if best_rows is None:
        return 0
    texts = [_text(r).lstrip() for r in best_rows]
    for t in targets:
        if t in texts:
            return texts.index(t) + 1
    return 0


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PLUGIN_ROOT))
    from native_predict import Predictor
    from initial_index import InitialIndex
    from input_methods.suixie import incremental_decode
    from input_methods.suixie.growing_page import GrowingPage, sentence_segments
    from sentence_search import SentenceSearch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    real_raw = _load_real_4syl_cases(limit=24)
    all_codes = list({c['code'] for c in SYNTH_CASES} | {c['code'] for c in real_raw})
    rime_map = _query_rime_batch(all_codes)

    cases = []
    for s in SYNTH_CASES:
        rm = rime_map[s['code']]
        cases.append({
            'id': s['id'],
            'synthetic': True,
            'ctx': s['ctx'],
            'code': s['code'],
            'segs': s['segs'],
            'target': s['target'],
            'targets': [s['target']] + list(s.get('alt', ())),
            'base': rm['page'],
        })
    for r in real_raw:
        rm = rime_map[r['code']]
        segs = sentence_segments(rm['preedit'])
        if len(segs) < 4:
            continue
        cases.append({
            'id': r['id'],
            'synthetic': False,
            'ctx': r['ctx'],
            'code': r['code'],
            'segs': segs,
            'target': r['target'],
            'targets': [r['target']],
            'base': rm['page'],
        })

    print(f'Prepared {len(cases)} cases ({sum(1 for c in cases if c["synthetic"])} synth, {sum(1 for c in cases if not c["synthetic"])} real >=4-syl)', flush=True)

    engine = Predictor(2)
    index = InitialIndex(engine)
    direct = incremental_decode.DirectAbbrIndex(index)
    ss = SentenceSearch(index, direct)
    report = {'cases': [], 'summary': {}}
    try:
        engine.adapter(LIVE_LORA)
        # Warmup
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None

        for c in cases:
            ctx, segs, base, targets = c['ctx'], c['segs'], c['base'], c['targets']
            engine.reset()
            engine.capture_distribution = True
            engine.predict(ctx or '。')
            dist = engine.distribution

            # --- Group A & B (shared level-by-level search, fresh cache!) ---
            ss.cache.clear()
            sess = NS(engine=engine, cached_context=ctx, opening=dist, opening_key=engine.adapter_key, bg_cancel=threading.Event())
            t0 = time.perf_counter()
            gp_a = GrowingPage(base, segs, ctx, 8)
            tl_a = []
            depth_results = []
            beam = None
            for depth in (2, 3, 4):
                res = ss.expand(sess, dict(context=ctx, segments=segs, depth=depth, beam=beam))
                el = (time.perf_counter() - t0) * 1000.0
                depth_results.append((depth, el, res or {}))
                gp_a.append(depth, res or {})
                tl_a.append((f'd{depth}', round(el, 1), list(gp_a.snapshot[0])))
                beam = (res or {}).get('beam')
                if not beam or gp_a.done.is_set():
                    break
            final_a = list(gp_a.snapshot[0])
            for item in base:
                if len(final_a) >= 8:
                    break
                if _text(item).lstrip() not in {_text(x).lstrip() for x in final_a}:
                    final_a.append(item)
            tl_b, final_b = _sim_growing_page_B(base, segs, depth_results, limit=8)

            # --- Group C (fresh cache, best-first single-path!) ---
            res_c = _run_group_C(ss, engine, ctx, dist, segs, base, budget_ms=60.0, max_uncached_batch1=3, width=4, limit=8)
            tl_c = res_c['timeline']
            final_c = res_c['final_rows']

            rec = {
                'id': c['id'],
                'synthetic': c['synthetic'],
                'n_syl': len(segs),
                'A': {'final': final_a[:5] if c['synthetic'] else None, 'r100': _rank_at_time(tl_a, targets, 100), 'r150': _rank_at_time(tl_a, targets, 150), 'rfinal': _rank_at_time([('f', 0, final_a)], targets, 1), 'vis': _find_first_visible(tl_a, targets)},
                'B': {'final': final_b[:5] if c['synthetic'] else None, 'r100': _rank_at_time(tl_b, targets, 100), 'r150': _rank_at_time(tl_b, targets, 150), 'rfinal': _rank_at_time([('f', 0, final_b)], targets, 1), 'vis': _find_first_visible(tl_b, targets)},
                'C': {'final': final_c[:5] if c['synthetic'] else None, 'r100': _rank_at_time(tl_c, targets, 100), 'r150': _rank_at_time(tl_c, targets, 150), 'rfinal': _rank_at_time([('f', 0, final_c)], targets, 1), 'vis': _find_first_visible(tl_c, targets), 'batch1_ms': res_c['batch1_ms'], 'final_ms': res_c['final_ms'], 'uncached': res_c['uncached_calls']},
            }
            report['cases'].append(rec)
            if c['synthetic']:
                print(f"\n[{c['id']}] {c['ctx']} + {' '.join(segs)} (target={targets})")
                print(f"  A: {final_a[:5]} | vis={rec['A']['vis']}")
                print(f"  B: {final_b[:5]} | vis={rec['B']['vis']}")
                print(f"  C: {final_c[:5]} | vis={rec['C']['vis']} | b1={res_c['batch1_ms']}ms uncached={res_c['uncached_calls']}")
    finally:
        engine.close()

    # Aggregate summary
    n_all = len(report['cases'])
    for g in ('A', 'B', 'C'):
        t3_100 = sum(1 for c in report['cases'] if 1 <= c[g]['r100'] <= 3)
        t3_150 = sum(1 for c in report['cases'] if 1 <= c[g]['r150'] <= 3)
        t3_f = sum(1 for c in report['cases'] if 1 <= c[g]['rfinal'] <= 3)
        t8_f = sum(1 for c in report['cases'] if 1 <= c[g]['rfinal'] <= 8)
        vis_ms = sorted(c[g]['vis'][0] for c in report['cases'] if c[g]['vis'][0] is not None)
        p50 = vis_ms[len(vis_ms) // 2] if vis_ms else None
        p95 = vis_ms[min(len(vis_ms) - 1, int(round(0.95 * (len(vis_ms) - 1))))] if vis_ms else None
        report['summary'][g] = {
            'n': n_all,
            'top3_100ms': t3_100,
            'top3_150ms': t3_150,
            'top3_final': t3_f,
            'top8_final': t8_f,
            'vis_n': len(vis_ms),
            'vis_p50_ms': p50,
            'vis_p95_ms': p95,
        }
        print(f'\nSUMMARY [{g}] n={n_all}: Top3@100ms={t3_100}/{n_all} Top3@150ms={t3_150}/{n_all} Top3_final={t3_f}/{n_all} Top8_final={t8_f}/{n_all} vis={len(vis_ms)} p50/p95={p50}/{p95}ms')

    RESULT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print('\nSAVED:', RESULT_PATH)


if __name__ == '__main__':
    main()
