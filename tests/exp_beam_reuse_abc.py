"""Isolated keystroke-by-keystroke A/B/C benchmark for Beam cache reuse & 1-2 syl precompute (Codex 22:46).

Groups:
  - A (baseline): 3-syl C2 (fixed top-3, Beam fills 4..5) + 4+ syl B (beam_width=4, reserve slot 3)
                  with SEPARATE caches (no cross-stage cache sharing; no 1-2 syl precompute).
  - B (reuse):    Shared 64-entry LRU distribution cache across 3-syl C2 and 4+ syl B keyed by
                  (adapter_key, context, tuple(token_ids)), plus path validation/reuse on append,
                  backspace, and re-segmentation.
  - C (precomp):  B + idle precomputation on 1-syl (top-1 matching real Token ID) and 2-syl
                  (up to top-2 matching real Token IDs), strictly preempted by new keystrokes.

Strict isolation:
  - Real 32-bit PIME Rime + Qwen3.5-2B Vulkan + live LoRA (personal-2b.gguf) + frozen 25d FP32 MLP.
  - Never modifies live personal-2b.gguf, ranker_weights.json, personal_vocab v2, or any deployed file.
  - Outputs saved only to %LOCALAPPDATA%\\SuixieIME\\bench\\exp_beam_reuse_abc\\result.json.

Note: Inter-key intervals (50/100/200 ms) are SIMULATED; latencies are worker/snapshot simulation,
NOT real OS window paint time.

Usage:
  .\\qwen35-env\\Scripts\\python.exe -B -X utf8 tests\\exp_beam_reuse_abc.py
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PIME_PY32 = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'SuixieIME' / 'bench'
OUT_DIR = BENCH_DIR / 'exp_beam_reuse_abc'
RESULT_PATH = OUT_DIR / 'result.json'
FROZEN_MLP = BENCH_DIR / 'exp_lora_lr' / 'frozen_ranker_weights.json'
LIVE_LORA = ROOT / 'personal-2b.gguf'

MAX_CACHE = 64

# Each sequence specifies progressive keystroke states (code string), target word, and bucket ('3syl' or '4plus').
# 'check_at' marks indices where we evaluate target hit & latency (final keystroke or intermediate milestone).
SEQUENCES = [
    {
        'id': 'seq_xieyiduantsc',
        'desc': '你 + xie -> xieyi -> xieyid -> xieyiduan -> xieyiduantsc',
        'ctx': '你',
        'steps': [
            {'code': 'xie'},
            {'code': 'xieyi'},
            {'code': 'xieyid', 'bucket': '3syl', 'target': '写一段', 'check': True},
            {'code': 'xieyiduan', 'bucket': '3syl', 'target': '写一段', 'check': True},
            {'code': 'xieyiduant', 'bucket': '4plus', 'target': '写一段', 'check': False},
            {'code': 'xieyiduants', 'bucket': '4plus', 'target': '写一段', 'check': False},
            {'code': 'xieyiduantsc', 'bucket': '4plus', 'target': '写一段提示词', 'check': True},
        ],
    },
    {
        'id': 'seq_huizyn',
        'desc': '为什么 + h -> hu -> hui -> huiz -> huizy -> huizyn',
        'ctx': '为什么',
        'steps': [
            {'code': 'h'},
            {'code': 'hu'},
            {'code': 'hui'},
            {'code': 'huiz'},
            {'code': 'huizy'},
            {'code': 'huizyn', 'bucket': '4plus', 'target': '会这样呢', 'check': True},
        ],
    },
    {
        'id': 'seq_xiehuifu',
        'desc': '看， + xie -> xieh -> xiehui -> xiehuifu',
        'ctx': '看，',
        'steps': [
            {'code': 'xie'},
            {'code': 'xieh'},
            {'code': 'xiehui'},
            {'code': 'xiehuif', 'bucket': '3syl', 'target': '写回复', 'check': True},
            {'code': 'xiehuifu', 'bucket': '3syl', 'target': '写回复', 'check': True},
        ],
    },
    {
        'id': 'seq_shuoyx',
        'desc': '我想 + shuo -> shuoy -> shuoyx (mixed 3-syl)',
        'ctx': '我想',
        'steps': [
            {'code': 'shuo'},
            {'code': 'shuoy'},
            {'code': 'shuoyx', 'bucket': '3syl', 'target': '说一下', 'check': True},
        ],
    },
    {
        'id': 'seq_backspace',
        'desc': '你 + xieyiduan -> xieyidua (BS) -> xieyiduan (retype)',
        'ctx': '你',
        'steps': [
            {'code': 'xie'},
            {'code': 'xieyi'},
            {'code': 'xieyiduan', 'bucket': '3syl', 'target': '写一段', 'check': True},
            {'code': 'xieyidua', 'bucket': '3syl', 'target': '写一段', 'check': False},
            {'code': 'xieyiduan', 'bucket': '3syl', 'target': '写一段', 'check': True},
        ],
    },
    {
        'id': 'seq_reseg',
        'desc': '我 + xian -> xiang -> xiangz (re-segmentation) -> xiangzh -> xiangzhi -> xiangzhid',
        'ctx': '我',
        'steps': [
            {'code': 'xian'},
            {'code': 'xiang'},
            {'code': 'xiangz'},
            {'code': 'xiangzh'},
            {'code': 'xiangzhi'},
            {'code': 'xiangzhid', 'bucket': '3syl', 'target': '想知道', 'check': True},
        ],
    },
    {
        'id': 'seq_reseg_4',
        'desc': '我 + xian -> xiang -> xiangz -> xiangzhid -> xiangzhidao -> xiangzhidaon',
        'ctx': '我',
        'steps': [
            {'code': 'xian'},
            {'code': 'xiang'},
            {'code': 'xiangz'},
            {'code': 'xiangzhid', 'bucket': '3syl', 'target': '想知道', 'check': False},
            {'code': 'xiangzhidao', 'bucket': '3syl', 'target': '想知道', 'check': True},
            {'code': 'xiangzhidaon', 'bucket': '4plus', 'target': '想知道你', 'check': True},
        ],
    },
    {
        'id': 'seq_ctx_switch',
        'desc': 'Context switch: 你+xieyiduan then 我+xieyiduan (must NOT leak cache)',
        'ctx_per_step': True,
        'steps': [
            {'ctx': '你', 'code': 'xie'},
            {'ctx': '你', 'code': 'xieyi'},
            {'ctx': '你', 'code': 'xieyiduan', 'bucket': '3syl', 'target': '写一段', 'check': True},
            {'ctx': '我', 'code': 'xieyiduan', 'bucket': '3syl', 'target': '写一段', 'check': True},
        ],
    },
]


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
        f"codes = {json.dumps(sorted(set(codes)))};\n"
        "for c in codes:\n"
        "    e.step('clear', 2, 8, False); pre=''; pg=[]\n"
        "    for ch in c: _, pre, pg = e.step(ord(ch), 2, 8, False)\n"
        "    out[c] = {'preedit': pre, 'page': list(pg or [])}\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    res = subprocess.run(
        [str(PIME_PY32), '-B', '-X', 'utf8', '-c', helper],
        capture_output=True, text=True, encoding='utf8', timeout=30,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _segs(pre):
    return [s for s in (pre or '').lower().replace("'", ' ').split() if s]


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


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(q / 100.0 * (len(s) - 1))))], 1)


class LRUCache:
    def __init__(self, maxsize=MAX_CACHE):
        self.maxsize = maxsize
        self.od = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.used_keys = set()

    def get(self, key):
        if key in self.od:
            self.od.move_to_end(key)
            self.hits += 1
            self.used_keys.add(key)
            return self.od[key]
        self.misses += 1
        return None

    def put(self, key, value):
        self.od[key] = value
        self.od.move_to_end(key)
        if len(self.od) > self.maxsize:
            self.od.popitem(last=False)
            self.evictions += 1

    def has(self, key):
        return key in self.od

    def snapshot_counts(self):
        return self.hits, self.misses, self.evictions


def _merge_fixed_top3(base_ranked, combos, max_beam_add=2, limit=8):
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


def _match_prefix_entries(direct, singles, segs, dist, exact_len=None, opening=False, limit=6):
    weights, total = dist
    tot = float(total)
    if tot <= 0:
        return []
    best = {}
    key = ''
    for count, segment in enumerate(segs[:8], 1):
        key += segment
        if exact_len is not None and count != exact_len:
            continue
        if opening and count == len(segs):
            continue
        bucket = direct.by_abbr if len(key) == count else direct.by_opening
        entries = singles.get(key, ()) if count == 1 else bucket.get(key, ())
        for tid, word in entries:
            if len(word) != count:
                continue
            raw = float(weights[tid])
            if raw <= 0 or (word in best and best[word][0] >= raw):
                continue
            if count > 1 and len(key) != count:
                if not _matches_exact_segs(word, segs[:count], direct.char_pinyins):
                    continue
            best[word] = (raw, int(tid))
    return [
        (word, tid, math.log(raw / tot))
        for word, (raw, tid) in sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
    ]


def _call_cont(engine, cache, key, ctx, ids, real_times, group_stats):
    """Get continuation distribution from cache or compute on real 2B engine."""
    hit = cache.get(key)
    if hit is not None:
        return hit, 0.0, False
    # Measure real GPU continuation wall time (cache underlying GPU result separately for speed ONLY? No, measure real!)
    t0 = time.perf_counter()
    d = engine.continuation_distribution(ctx or '用户：', list(ids))
    ms = (time.perf_counter() - t0) * 1000.0
    cache.put(key, d)
    real_times.append(ms)
    group_stats['total_cont'] += 1
    group_stats['cont_keys_computed'].add(key)
    return d, ms, True


def _run_3syl_c2(direct, singles, engine, cache, adapter_key, ctx, dist, segs, real_times, group_stats, max_prefixes=4):
    """Run 3-syl C2 (1+2 / 2+1 full-coverage combos) using given cache."""
    p1 = _match_prefix_entries(direct, singles, segs, dist, exact_len=1, limit=4)
    p2 = _match_prefix_entries(direct, singles, segs, dist, exact_len=2, limit=4)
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

    combos = {}
    cont_ms = 0.0
    cont_count = 0
    hits_before = cache.hits
    for split_len, (pw, ptid, lp1) in prefixes:
        rem_segs = segs[split_len:]
        rem_len = 3 - split_len
        key = (adapter_key, ctx, (int(ptid),))
        d2, ms, did_compute = _call_cont(engine, cache, key, ctx, [int(ptid)], real_times, group_stats)
        cont_ms += ms
        if did_compute:
            cont_count += 1
        s_entries = _match_prefix_entries(direct, singles, rem_segs, d2, exact_len=rem_len, limit=6)
        for sw, _tid2, lp2 in s_entries:
            full_w = pw + sw
            nlp = lp1 + lp2
            if full_w not in combos or combos[full_w] < nlp:
                combos[full_w] = nlp
    hits_delta = cache.hits - hits_before
    ranked = sorted(combos.items(), key=lambda kv: -kv[1])
    return ranked, cont_count, hits_delta, cont_ms


def _run_4plus_beam_b(direct, singles, engine, cache, adapter_key, ctx, dist, segs, real_times, group_stats, beam_width=4):
    """Run 4+ syl Beam Search (B: beam_width=4, depth 2..4, allow 1-char openings)."""
    target_len = len(segs)
    beam = [
        (w, [int(tid)], lp)
        for w, tid, lp in _match_prefix_entries(direct, singles, segs, dist, opening=True, limit=beam_width)
    ]
    if not beam:
        beam = [
            (w, [int(tid)], lp)
            for w, tid, lp in _match_prefix_entries(direct, singles, segs, dist, opening=False, limit=beam_width)
            if len(w) < target_len
        ]

    all_words = {}  # depth -> list of dicts
    cont_ms = 0.0
    cont_count = 0
    hits_before = cache.hits

    for depth in (2, 3, 4):
        if not beam:
            break
        choices = {}
        for prefix, ids, lp in beam:
            key = (adapter_key, ctx, tuple(ids))
            d_next, ms, did_compute = _call_cont(engine, cache, key, ctx, ids, real_times, group_stats)
            cont_ms += ms
            if did_compute:
                cont_count += 1
            for word, tid, score in _match_prefix_entries(direct, singles, segs[len(prefix):], d_next, opening=False, limit=6):
                text = prefix + word
                if text not in choices or choices[text][2] < lp + score:
                    choices[text] = (text, ids + [int(tid)], lp + score)
        complete = sorted(
            (item for item in choices.values() if len(item[0]) == target_len),
            key=lambda item: -item[2],
        )
        partial = sorted(
            (item for item in choices.values() if len(item[0]) < target_len),
            key=lambda item: -item[2] / len(item[0]),
        )
        ranked = complete + partial
        all_words[depth] = [
            {'text': w, 'consumed_len': sum(len(s) for s in segs[:len(w)]), 'depth': depth, 'score': round(lp, 4), 'full_cover': len(w) == target_len}
            for w, _, lp in ranked[:4]
        ]
        beam = partial[:beam_width] if depth < 4 else []
        if complete and depth >= 3:
            break

    hits_delta = cache.hits - hits_before
    return all_words, cont_count, hits_delta, cont_ms


def _merge_4plus_b(base_ranked, all_words, limit=8):
    """Apply 4-syl B slot reservation: keep #1, #2 from base, reserve slot #3 for depth 3 if present, fill rest."""
    rows = [w for w in base_ranked[:2]]
    used = set(rows)
    # Depth 3 best full_cover candidate into slot 3
    d3 = [x['text'] for x in all_words.get(3, []) if x['full_cover'] and x['text'] not in used]
    d4 = [x['text'] for x in all_words.get(4, []) if x['full_cover'] and x['text'] not in used]
    d2 = [x['text'] for x in all_words.get(2, []) if x['full_cover'] and x['text'] not in used]
    slot3_pool = d3 or d4 or d2
    if slot3_pool:
        rows.append(slot3_pool[0])
        used.add(slot3_pool[0])
    # Remaining base + beam
    for w in base_ranked[2:]:
        if len(rows) >= limit:
            break
        if w not in used:
            rows.append(w)
            used.add(w)
    for pool in (d3, d4, d2, [x['text'] for d in (2, 3, 4) for x in all_words.get(d, [])]):
        for w in pool:
            if len(rows) >= limit:
                break
            if w not in used:
                rows.append(w)
                used.add(w)
    return rows[:limit]


def simulate_group(group, gap_ms, engine, index, direct, singles, offline, shadow_eval, rerank, rime_map, adapter_key):
    """Run all sequences for one group (A, B, or C) at a given simulated inter-key gap (ms)."""
    seq_reports = []
    bucket_metrics = {
        '3syl': {'lat_ms': [], 't3': 0, 't8': 0, 'n': 0, 'hit100': 0, 'hit150': 0, 'last_cont': [], 'cache_hits': 0},
        '4plus': {'lat_ms': [], 't3': 0, 't8': 0, 'n': 0, 'hit100': 0, 'hit150': 0, 'last_cont': [], 'cache_hits': 0},
    }
    next_key_waits = []
    total_cont = 0
    total_wasted_cont = 0
    total_precomp_done = 0
    total_precomp_skipped = 0
    total_cache_hits = 0
    total_cache_misses = 0
    ctx_leak_ok = True

    for seq in SEQUENCES:
        # Cold cache per independent sequence (within a sequence, cache is NOT cleared between keys)
        cache_3 = LRUCache(MAX_CACHE)
        cache_4 = cache_3 if group in ('B', 'C') else LRUCache(MAX_CACHE)
        group_stats = {'total_cont': 0, 'cont_keys_computed': set()}
        precomp_keys = set()
        used_on_check_keys = set()
        real_times = []
        mem = rerank.PersonalMemory()
        step_logs = []

        # Single-worker timeline in ms
        now_ms = 0.0
        worker_busy_until = 0.0
        last_ctx = None
        dist = None

        for i, st in enumerate(seq['steps']):
            ctx = st.get('ctx', seq.get('ctx', ''))
            code = st['code']
            rm = rime_map[code]
            segs = _segs(rm['preedit'])

            if i > 0:
                now_ms += gap_ms

            # Next-key foreground wait if worker was still busy (e.g., in-flight precompute not preempted mid-kernel)
            fg_wait_ms = max(0.0, worker_busy_until - now_ms)
            if i > 0:
                next_key_waits.append(fg_wait_ms)
            fg_start = max(now_ms, worker_busy_until)

            # Prime context distribution (same for all groups; cache only on identical ctx)
            t_d0 = time.perf_counter()
            if ctx != last_ctx or dist is None:
                engine.reset()
                engine.capture_distribution = True
                engine.predict(ctx or '。')
                dist = engine.distribution
                last_ctx = ctx
                dist_ms = (time.perf_counter() - t_d0) * 1000.0
            else:
                dist_ms = 0.0

            ai_items = index.spelling(code, dist[0], dist[1], 8, mode=2) if dist else []
            base_ranked = _rank_pool(offline, shadow_eval, ai_items, rm['page'], code, ctx, mem, rm['preedit'], 1000.0 + i)

            cont_count = 0
            hits_delta = 0
            cont_ms = 0.0
            final_page = base_ranked[:8]

            if len(segs) == 3:
                combos, cont_count, hits_delta, cont_ms = _run_3syl_c2(
                    direct, singles, engine, cache_3, adapter_key, ctx, dist, segs, real_times, group_stats
                )
                final_page = _merge_fixed_top3(base_ranked, combos, max_beam_add=2, limit=8)
            elif len(segs) >= 4:
                all_words, cont_count, hits_delta, cont_ms = _run_4plus_beam_b(
                    direct, singles, engine, cache_4, adapter_key, ctx, dist, segs, real_times, group_stats
                )
                final_page = _merge_4plus_b(base_ranked, all_words, limit=8)

            fg_end = fg_start + dist_ms + cont_ms
            worker_busy_until = fg_end

            # Check target metrics
            target = st.get('target')
            is_check = st.get('check', False)
            bucket = st.get('bucket')
            rank = (final_page.index(target) + 1) if (target and target in final_page) else 0
            base_rank = (base_ranked[:8].index(target) + 1) if (target and target in base_ranked[:8]) else 0
            total_lat_ms = fg_end - now_ms
            if is_check and bucket:
                bm = bucket_metrics[bucket]
                bm['n'] += 1
                bm['lat_ms'].append(round(total_lat_ms, 1))
                bm['last_cont'].append(cont_count)
                bm['cache_hits'] += hits_delta
                if 1 <= rank <= 3:
                    bm['t3'] += 1
                if 1 <= rank <= 8:
                    bm['t8'] += 1
                    if total_lat_ms <= 100.0:
                        bm['hit100'] += 1
                    if total_lat_ms <= 150.0:
                        bm['hit150'] += 1

            # Group C idle precomputation on 1-syl (limit=1) and 2-syl (limit=2)
            precomp_ran = 0
            precomp_skip = 0
            if group == 'C' and len(segs) in (1, 2) and i + 1 < len(seq['steps']):
                limit_p = 1 if len(segs) == 1 else 2
                cands_p = _match_prefix_entries(direct, singles, segs, dist, exact_len=len(segs), limit=limit_p)
                next_key_at = now_ms + gap_ms
                cursor = fg_end
                for _w, ptid, _lp in cands_p:
                    key = (adapter_key, ctx, (int(ptid),))
                    if cache_4.has(key) or key in precomp_keys:
                        precomp_skip += 1
                        continue
                    if cursor >= next_key_at:
                        # Immediately preempted before starting!
                        precomp_skip += 1
                        continue
                    t_p0 = time.perf_counter()
                    d_p = engine.continuation_distribution(ctx or '用户：', [int(ptid)])
                    p_ms = (time.perf_counter() - t_p0) * 1000.0
                    cache_4.put(key, d_p)
                    precomp_keys.add(key)
                    group_stats['total_cont'] += 1
                    group_stats['cont_keys_computed'].add(key)
                    cursor += p_ms
                    precomp_ran += 1
                worker_busy_until = max(worker_busy_until, cursor)
                total_precomp_done += precomp_ran
                total_precomp_skipped += precomp_skip

            # Context-switch isolation check
            if seq['id'] == 'seq_ctx_switch' and i == 3:
                # Verify cache did NOT serve '你' key for '我'
                ctx_leak_ok = ctx_leak_ok and all(k[1] in ('你', '我') for k in cache_3.od.keys())
                # Actually check '我' had a fresh compute (cont_count > 0)
                ctx_leak_ok = ctx_leak_ok and (cont_count > 0)

            step_logs.append({
                'code': code, 'segs': segs, 'ctx': ctx, 'rank': rank, 'base_rank': base_rank,
                'cont_count': cont_count, 'hits': hits_delta, 'dist_ms': round(dist_ms, 1),
                'cont_ms': round(cont_ms, 1), 'lat_ms': round(total_lat_ms, 1),
                'precomp_ran': precomp_ran, 'precomp_skip': precomp_skip,
                'page': final_page,
            })

        # Compute wasted continuations: computed keys never hit at all after insertion
        seq_hits = cache_3.hits + (0 if cache_3 is cache_4 else cache_4.hits)
        seq_misses = cache_3.misses + (0 if cache_3 is cache_4 else cache_4.misses)
        # Keys computed during the sequence that were never reused (hit)
        wasted = sum(1 for k in group_stats['cont_keys_computed'] if k not in cache_3.used_keys and k not in cache_4.used_keys)
        total_cont += group_stats['total_cont']
        total_wasted_cont += wasted
        total_cache_hits += seq_hits
        total_cache_misses += seq_misses

        seq_reports.append({
            'id': seq['id'],
            'total_cont': group_stats['total_cont'],
            'wasted_cont': wasted,
            'hits': seq_hits,
            'misses': seq_misses,
            'steps': step_logs,
        })

    def _fmt_bucket(b):
        n = b['n']
        return {
            'n': n,
            'lat_p50_ms': _pct(b['lat_ms'], 50),
            'lat_p95_ms': _pct(b['lat_ms'], 95),
            'top8_100ms': f"{b['hit100']}/{n}",
            'top8_150ms': f"{b['hit150']}/{n}",
            'top3': f"{b['t3']}/{n}",
            'top8': f"{b['t8']}/{n}",
            'avg_last_cont': round(sum(b['last_cont']) / max(1, n), 2),
            'cache_hits': b['cache_hits'],
        }

    return {
        'group': group,
        'gap_ms': gap_ms,
        '3syl': _fmt_bucket(bucket_metrics['3syl']),
        '4plus': _fmt_bucket(bucket_metrics['4plus']),
        'next_key_wait_p95_ms': _pct(next_key_waits, 95),
        'total_cont': total_cont,
        'wasted_cont': total_wasted_cont,
        'precomp_done': total_precomp_done,
        'precomp_skipped': total_precomp_skipped,
        'cache_hits': total_cache_hits,
        'cache_misses': total_cache_misses,
        'hit_rate_pct': round(100.0 * total_cache_hits / max(1, total_cache_hits + total_cache_misses), 1),
        'ctx_leak_ok': ctx_leak_ok,
        'sequences': seq_reports,
    }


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

    all_codes = [st['code'] for seq in SEQUENCES for st in seq['steps']]
    rime_map = _query_rime_batch(all_codes)

    engine = Predictor(2)
    index = InitialIndex(engine)
    direct = incremental_decode.DirectAbbrIndex(index)
    ss = SentenceSearch(index, direct)
    singles = ss.singles

    print(f'LoRA={lora_sha} FrozenMLP={mlp_sha} Codes={len(set(all_codes))} Seqs={len(SEQUENCES)}', flush=True)
    summary = {'lora_sha12': lora_sha, 'frozen_mlp_sha12': mlp_sha, 'runs': {}}
    try:
        engine.adapter(LIVE_LORA)
        engine.capture_distribution = True
        engine.predict('测试')
        engine.reset()
        engine.distribution = None
        adapter_key = f'lora:{lora_sha}'

        for gap_ms in (50, 100, 200):
            for grp in ('A', 'B', 'C'):
                rep = simulate_group(grp, gap_ms, engine, index, direct, singles, offline, shadow_eval, rerank, rime_map, adapter_key)
                key = f'{grp}_{gap_ms}ms'
                summary['runs'][key] = rep
                print(
                    f"[{key}] 3syl: p50={rep['3syl']['lat_p50_ms']} p95={rep['3syl']['lat_p95_ms']} "
                    f"T3={rep['3syl']['top3']} T8={rep['3syl']['top8']} @100={rep['3syl']['top8_100ms']} @150={rep['3syl']['top8_150ms']} "
                    f"lastCont={rep['3syl']['avg_last_cont']} | "
                    f"4+: p50={rep['4plus']['lat_p50_ms']} p95={rep['4plus']['lat_p95_ms']} "
                    f"T3={rep['4plus']['top3']} T8={rep['4plus']['top8']} @100={rep['4plus']['top8_100ms']} @150={rep['4plus']['top8_150ms']} "
                    f"lastCont={rep['4plus']['avg_last_cont']} | "
                    f"waitP95={rep['next_key_wait_p95_ms']} hit={rep['cache_hits']}/{rep['cache_hits']+rep['cache_misses']} ({rep['hit_rate_pct']}%) "
                    f"totCont={rep['total_cont']} wasted={rep['wasted_cont']} pre={rep['precomp_done']}/{rep['precomp_skipped']} ctxOK={rep['ctx_leak_ok']}",
                    flush=True,
                )
    finally:
        engine.close()

    RESULT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'SAVED: {RESULT_PATH}', flush=True)


if __name__ == '__main__':
    main()
