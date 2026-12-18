"""CPU dictionary beam search + real adjacent-word Bigram scoring benchmark.

Offline companion to tests/bench_long_phrase.py for Codex's third task:
  1. Build the same greedy-segmented history index as the R5/R10 benchmark.
  2. Run a CPU dictionary stitcher over the fixed long-phrase samples.
  3. Compare unigram-only with a history bigram bonus (word_bigram.WordBigramModel)
     and optionally the cached 2B first-token prior.
  4. For each bucket report the stage losses separately:
        theory-composable -> edge-truncation reachable -> beam survived
        -> final top-5 -> final top-1
     plus P50/P95/P99 search latency and average edge expansions.

Only aggregate counts are printed. Personal samples never leave the local cache.
The scorer interface lives in the plugin package:
  input_methods/suixie/word_bigram.py :: WordBigramModel
    model(prev, next) / model.bonus(prev, next)  -> additive bonus for
        incremental_decode.SegmentedDecoder.decode(bigram_fn=...)
    model.conditional_logp(prev, next)           -> log P(next|prev) with
        word-frequency backoff for an LM-style path scorer.

Usage (64-bit qwen env from repo root):
  python -B -X utf8 tests/bench_cpu_bigram.py --cache <local fixed cache>
  python -B -X utf8 tests/bench_cpu_bigram.py --cache <...> --bigram-scale 0.5
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IME_PY = ROOT / 'suixie-ime' / 'python'
_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(IME_PY), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_long_phrase as blp
from input_methods.suixie.word_bigram import WordBigramModel

DICT_YAML = IME_PY / 'input_methods' / 'suixie' / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml'
FUNC_CHARS = set(
    '我你他她它的了在是有不就也都还会要可到说这那和跟把被给对从用看想做去来上下中大小多少好没很太最再还又才只能得地着过吗呢吧啊个把让向往里外前后'
)
DEFAULT_BEAMS = (8, 16, 32)


# ---------------------------------------------------------------------------
# Ported CPU syllable-trie stitcher (dictionary-based multi-word beam search)
# ---------------------------------------------------------------------------
class SylNode:
    __slots__ = ('by_init', 'words', 'max_freq')

    def __init__(self):
        self.by_init = {}
        self.words = []
        self.max_freq = 0


class DictStitcher:
    def __init__(self, dict_path=DICT_YAML, min_freq_multi=20, max_word_len=4,
                 node_word_cap=8, init_branch_cap=12):
        t0 = time.perf_counter()
        self.root = SylNode()
        self.word_max_freq = {}
        self.char_readings = defaultdict(list)
        self.word_readings = defaultdict(list)
        self.node_word_cap = node_word_cap
        self.init_branch_cap = init_branch_cap

        raw_entries = []
        in_body = False
        with open(dict_path, 'r', encoding='utf8') as f:
            for line in f:
                if not in_body:
                    if line.strip() == '...':
                        in_body = True
                    continue
                line = line.rstrip('\r\n')
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue
                w = parts[0].strip()
                if not blp.is_zh(w):
                    continue
                syls = tuple(p.lower().replace('ü', 'v').replace('ve', 'ue')
                             for p in parts[1].strip().split() if p)
                if len(syls) != len(w):
                    continue
                try:
                    freq = int(parts[2].strip()) if len(parts) >= 3 else 0
                except ValueError:
                    freq = 0
                if freq > self.word_max_freq.get(w, -1):
                    self.word_max_freq[w] = freq
                if len(w) == 1:
                    self.char_readings[w].append((syls[0], freq))
                if len(w) <= max_word_len:
                    self.word_readings[w].append((syls, freq))
                    if len(w) == 1 or freq >= min_freq_multi:
                        raw_entries.append((w, syls, freq))

        raw_entries.sort(key=lambda x: -x[2])
        inserted = 0
        for w, syls, freq in raw_entries:
            node = self.root
            if freq > node.max_freq:
                node.max_freq = freq
            for syl in syls:
                c0 = syl[0]
                sub = node.by_init.get(c0)
                if sub is None:
                    sub = {}
                    node.by_init[c0] = sub
                nxt = sub.get(syl)
                if nxt is None:
                    nxt = SylNode()
                    sub[syl] = nxt
                if freq > nxt.max_freq:
                    nxt.max_freq = freq
                node = nxt
            if len(node.words) < node_word_cap and not any(ew == w for ew, _ in node.words):
                node.words.append((w, freq))
                inserted += 1

        self._finalize_node(self.root)
        self.total_freq = float(sum(self.word_max_freq.values())) + 1.0
        self.log_total = math.log(self.total_freq)
        self.build_sec = time.perf_counter() - t0
        self.inserted = inserted

    def _finalize_node(self, node):
        packed = {}
        for c0, sub in node.by_init.items():
            for child in sub.values():
                self._finalize_node(child)
            top_list = sorted(sub.items(), key=lambda kv: -kv[1].max_freq)[:self.init_branch_cap]
            packed[c0] = (sub, top_list)
        node.by_init = packed

    def match_edges_at(self, code, pos, max_edges=24):
        """Return (edges, nodes_visited) for code[pos:].

        Each edge is (rank_score, end_pos, word, freq, n_full_syllables, n_chars).
        """
        n = len(code)
        if pos >= n or code[pos] == "'":
            return [], 0
        sep_pos = code.find("'", pos)
        seg_end = sep_pos if sep_pos >= 0 else n
        best_by_end_word = {}
        stack = [(self.root, pos, 0, 0)]
        nodes_visited = 0
        while stack:
            node, cur, depth, n_full = stack.pop()
            nodes_visited += 1
            if depth > 0 and node.words:
                for w, freq in node.words:
                    key = (cur, w)
                    prev = best_by_end_word.get(key)
                    if prev is None or freq > prev[0] or (freq == prev[0] and n_full > prev[1]):
                        best_by_end_word[key] = (freq, n_full, depth)
            if cur >= seg_end or depth >= 4:
                continue
            c0 = code[cur]
            pack = node.by_init.get(c0)
            if pack is None:
                continue
            sub_dict, top_list = pack
            rem = seg_end - cur
            max_sl = min(6, rem)
            for sl in range(max_sl, 0, -1):
                child = sub_dict.get(code[cur:cur + sl])
                if child is not None:
                    stack.append((child, cur + sl, depth + 1, n_full + 1))
            two = code[cur:cur + 2] if rem >= 2 else ''
            has_digraph = two in ('zh', 'ch', 'sh')
            for syl, child in top_list:
                if has_digraph and syl.startswith(two) and len(syl) > 2:
                    stack.append((child, cur + 2, depth + 1, n_full))
                if len(syl) > 1:
                    stack.append((child, cur + 1, depth + 1, n_full))

        by_end = defaultdict(list)
        for (end_p, w), (freq, n_full, n_ch) in best_by_end_word.items():
            log_p = math.log(freq + 1.0) - self.log_total
            n_abbr = n_ch - n_full
            rank_s = log_p - 1.2 * n_abbr - (0.0 if (n_ch >= 2 or w in FUNC_CHARS) else 1.8)
            by_end[end_p].append((rank_s, end_p, w, freq, n_full, n_ch))
        edges = []
        for end_p, lst in by_end.items():
            lst.sort(key=lambda x: -x[0])
            edges.extend(lst[:max_edges])
        return edges, nodes_visited

    def search(self, code, beam=16, top_m=5, ctx_prior=None, bigram_model=None,
               prev_word='', target=None, prior_weight=0.55):
        """Beam search; returns (ranked top_m, stats).

        Unigram word score is identical to the prior Round-1 stitcher. With
        ``bigram_model`` the model's additive bonus is applied to the edge's
        word score before DP extension / beam pruning. ``target`` is only used
        for diagnostics (kept out of the returned ranked list).
        """
        n = len(code)
        if n == 0:
            return [], {'expansions': 0, 'edge_nodes': 0, 'target_survived': False}
        dp = [dict() for _ in range(n + 1)]
        dp[0][''] = (0.0, '', 0, 0)
        expansions = 0
        edge_nodes = 0
        target_survived = False

        for pos in range(n):
            if code[pos] == "'":
                for lw, st in dp[pos].items():
                    prev = dp[pos + 1].get(lw)
                    if prev is None or st[0] > prev[0]:
                        dp[pos + 1][lw] = st
                continue
            states = dp[pos]
            if not states:
                continue
            top_states = sorted(states.items(), key=lambda kv: -kv[1][0])[:beam]
            edges, nv = self.match_edges_at(code, pos, max_edges=min(16, beam))
            edge_nodes += nv
            if not edges:
                continue
            for lw, (sc, txt, nw, nf) in top_states:
                prev_tok = lw if pos > 0 else (prev_word or '')
                for _, end_p, w, freq, edge_full, n_ch in edges:
                    expansions += 1
                    log_p = math.log(freq + 1.0) - self.log_total
                    n_abbr = n_ch - edge_full
                    w_sc = log_p - 1.2 * n_abbr - 0.8
                    if n_ch == 1 and w not in FUNC_CHARS:
                        w_sc -= 2.2
                    if pos == 0 and ctx_prior:
                        p = ctx_prior.get(w)
                        if p is not None and p > 0.0:
                            w_sc = (1.0 - prior_weight) * w_sc + prior_weight * math.log(p)
                    if bigram_model is not None and prev_tok:
                        w_sc += bigram_model.bonus(prev_tok, w)
                    new_sc = sc + w_sc
                    cur_best = dp[end_p].get(w)
                    if cur_best is None or new_sc > cur_best[0]:
                        dp[end_p][w] = (new_sc, txt + w, nw + 1, nf + edge_full)

        final = dp[n]
        if target is not None:
            target_survived = any(txt == target for _sc, txt, _nw, _nf in final.values())
        if not final:
            return [], {'expansions': expansions, 'edge_nodes': edge_nodes,
                        'target_survived': target_survived}
        by_txt = {}
        for _lw, (sc, txt, _nw, _nf) in final.items():
            if txt not in by_txt or sc > by_txt[txt]:
                by_txt[txt] = sc
        ranked = sorted(by_txt.items(), key=lambda kv: -kv[1])
        return ranked[:top_m], {'expansions': expansions, 'edge_nodes': edge_nodes,
                                'target_survived': target_survived}


# ---------------------------------------------------------------------------
# Stage-loss helpers
# ---------------------------------------------------------------------------
def word_match_lengths(word, code, word_readings, char_readings):
    """All code-prefix lengths consumed by `word` (full/initial/mixed syllables)."""
    readings = word_readings.get(word)
    if not readings:
        return _char_match_lengths(word, code, char_readings)
    syllable_lists = [syls for syls, _freq in readings]
    out = set()
    for syls in syllable_lists:
        states = {0}
        for syl in syls:
            nxt = set()
            for pos in states:
                if pos >= len(code):
                    continue
                if code.startswith(syl, pos):
                    nxt.add(pos + len(syl))
                if code[pos] == syl[0]:
                    nxt.add(pos + 1)
                if len(syl) >= 2 and syl[:2] in ('zh', 'ch', 'sh') and code.startswith(syl[:2], pos):
                    nxt.add(pos + 2)
            states = nxt
            if not states:
                break
        out.update(states)
    return out


def _char_match_lengths(word, code, char_readings):
    """Word readings are unavailable; match one character at a time."""
    states = {0}
    for ch in word:
        nxt = set()
        rs = char_readings.get(ch, ())
        if not rs:
            return set()
        for pos in states:
            if pos >= len(code):
                continue
            for syl, _freq in rs:
                if code.startswith(syl, pos):
                    nxt.add(pos + len(syl))
                if code[pos] == syl[0]:
                    nxt.add(pos + 1)
                if len(syl) >= 2 and syl[:2] in ('zh', 'ch', 'sh') and code.startswith(syl[:2], pos):
                    nxt.add(pos + 2)
        states = nxt
        if not states:
            return set()
    return states


def can_compose_target(target, code, word_readings, char_readings):
    """True when the target text can be segmented into dictionary words matching code."""
    memo = set()

    def dfs(ti, ci):
        if ti == len(target):
            return ci == len(code)
        state = (ti, ci)
        if state in memo:
            return False
        memo.add(state)
        max_len = min(4, len(target) - ti)
        for length in range(1, max_len + 1):
            word = target[ti:ti + length]
            if word not in word_readings and not all(c in char_readings for c in word):
                continue
            lens = word_match_lengths(word, code[ci:], word_readings, char_readings)
            for L in lens:
                if L > 0 and dfs(ti + length, ci + L):
                    return True
        return False

    return dfs(0, 0)


def reachable_with_edges(target, code, stitcher, max_edges=16):
    """Target reachable in the per-position edge graph after edge truncation."""
    states = {(0, 0)}
    seen = set()
    while states:
        nxt = set()
        for pos, tp in states:
            if (pos, tp) in seen:
                continue
            seen.add((pos, tp))
            if pos == len(code) and tp == len(target):
                return True
            if pos >= len(code) or tp >= len(target):
                continue
            edges, _ = stitcher.match_edges_at(code, pos, max_edges=max_edges)
            for _rank, end_p, w, _freq, _full, _nch in edges:
                if end_p > pos and target.startswith(w, tp):
                    nxt.add((end_p, tp + len(w)))
        states = nxt
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description='CPU dictionary stitcher Bigram benchmark (aggregate-only).')
    ap.add_argument('--cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--alpha', type=float, default=8.0)
    ap.add_argument('--bigram-scale', type=float, default=0.25)
    ap.add_argument('--beams', default='8,16,32')
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--skip-stage', action='store_true')
    args = ap.parse_args(argv)

    beams = tuple(int(x) for x in args.beams.split(',') if x.strip())
    with open(args.cache, 'rb') as f:
        cache = pickle.load(f)
    records = [r for r in cache['records'] if r.get('group') == 'phrase']
    hist_sents = cache.get('hist_sents') or []
    ctx_top_zh = cache.get('ctx_top_zh') or {}
    digest = (cache.get('meta') or {}).get('sample_digest') or blp.sample_digest(cache['records'])
    print(f'[cache] {args.cache}')
    print(f'[cache] phrase records={len(records)} history_sents={len(hist_sents)} '
          f'sample_digest={digest} cache_sha256={blp.sha256_file(args.cache)}')

    stitcher = DictStitcher()
    print(f'[stitcher] built in {stitcher.build_sec:.2f}s inserted={stitcher.inserted}')

    from input_methods.suixie import habits
    vocab_set = set(habits.vocabulary())
    mem, hist_words, bigram_counts, now_ts = blp.build_history_index(
        hist_sents, stitcher.word_readings, stitcher.char_readings, vocab_set)
    model = WordBigramModel(unigram=hist_words, bigram=bigram_counts,
                            alpha=args.alpha, scale=args.bigram_scale)
    print(f'[bigram] history words={sum(hist_words.values())} unique_words={len(hist_words)} '
          f'unique_adjacent_pairs={len(bigram_counts)} alpha={args.alpha} scale={args.bigram_scale}')

    # Context last words and sample-level bigram coverage (aggregate only).
    def last_zh_word(text):
        toks = blp.greedy_segment(text, vocab_set)
        return toks[-1] if toks and blp.is_zh(toks[-1]) else ''

    prev_words = []
    coverage = Counter()
    evidence_pairs = 0
    for r in records:
        prev_words.append(last_zh_word(r['ctx']))
        toks = blp.greedy_segment(r['target'], vocab_set)
        pairs = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
        hit = sum(1 for p in pairs if model.bigram.get(p, 0) > 0)
        evidence_pairs += hit
        coverage[r['mode']] += 1 if hit else 0
    print(f'[bigram] target spans with >=1 observed adjacent pair: '
          f'{sum(coverage.values())}/{len(records)} (pairs={evidence_pairs}) by mode: '
          f'{dict(sorted(coverage.items()))}')

    scoring = [
        ('freq_only', False, False),
        ('freq+bigram', True, False),
        ('freq+2B_first', False, True),
        ('freq+2B_first+bigram', True, True),
    ]
    modes = ('full', 'abbr', 'mix_first', 'mix_mid', 'mix_last')
    # Stage metrics are scoring-independent until beam pruning; compute once.
    theory = {}
    edge_ok = {}
    if not args.skip_stage:
        t0 = time.perf_counter()
        for idx, r in enumerate(records):
            theory[idx] = can_compose_target(r['target'], r['code'],
                                             stitcher.word_readings, stitcher.char_readings)
            edge_ok[idx] = reachable_with_edges(r['target'], r['code'], stitcher, max_edges=16)
        print(f'[stage] theory/edge reachability computed in {time.perf_counter() - t0:.1f}s')

    results = {}
    for tag, use_bg, use_prior in scoring:
        for beam in beams:
            hits = defaultdict(lambda: [0, 0, 0, 0, 0])  # N, top1, top3, top5, survived
            lats = []
            exps = []
            for i, r in enumerate(records):
                t0 = time.perf_counter()
                cands, st = stitcher.search(
                    r['code'], beam=beam, top_m=5,
                    ctx_prior=ctx_top_zh.get(r['ctx']) if use_prior else None,
                    bigram_model=model if use_bg else None,
                    prev_word=prev_words[i],
                    target=r['target'],
                )
                lats.append((time.perf_counter() - t0) * 1000.0)
                exps.append(st['expansions'])
                words = [w for w, _ in cands]
                b = hits[r['mode']]
                b[0] += 1
                if r['target'] in words[:1]:
                    b[1] += 1
                if r['target'] in words[:3]:
                    b[2] += 1
                if r['target'] in words[:5]:
                    b[3] += 1
                if st.get('target_survived'):
                    b[4] += 1
            results[(tag, beam)] = {'hits': {m: list(hits[m]) for m in modes}, 'lat_ms': lats,
                                    'expansions': exps}
            p50, p95, p99 = blp.pct(lats, 50), blp.pct(lats, 95), blp.pct(lats, 99)
            parts = ' | '.join(f"{m}:{hits[m][1]}/{hits[m][2]}/{hits[m][3]}" for m in modes)
            print(f'[run] {tag:22s} beam={beam:2d} P50={p50:5.2f}ms P95={p95:5.2f}ms '
                  f'P99={p99:6.2f}ms exp={sum(exps)/max(1,len(exps)):6.0f} | {parts}', flush=True)

    if not args.skip_stage:
        print('\n=== Stage loss by scoring (beam=32), N=101 per mode ===')
        print('  scoring                 mode        theory edge beam32 survive top5 top1')
        for tag, _b, _p in scoring:
            for mode in modes:
                idxs = [i for i, r in enumerate(records) if r['mode'] == mode]
                n = len(idxs)
                th = sum(1 for i in idxs if theory.get(i))
                ed = sum(1 for i in idxs if edge_ok.get(i))
                res = results.get((tag, 32))
                if res is None:
                    continue
                h = res['hits'][mode]
                print(f'  {tag:22s} {mode:10s} {th:5d} {ed:5d} {h[4]:7d} {h[3]:5d} {h[1]:5d}')
    if args.json_out:
        import json
        out = {
            'cache': args.cache,
            'cache_sha256': blp.sha256_file(args.cache),
            'sample_digest': digest,
            'alpha': args.alpha,
            'bigram_scale': args.bigram_scale,
            'coverage_by_mode': dict(coverage),
            'coverage_pairs': evidence_pairs,
            'hist_unique_words': len(hist_words),
            'hist_unique_adjacent_pairs': len(bigram_counts),
            'stage': {'theory': theory, 'edge_ok': edge_ok},
            'results': {f'{tag}|{beam}': {'hits': v['hits'],
                                          'p50': blp.pct(v['lat_ms'], 50),
                                          'p95': blp.pct(v['lat_ms'], 95),
                                          'p99': blp.pct(v['lat_ms'], 99),
                                          'avg_expansions': sum(v['expansions']) / max(1, len(v['expansions']))}
                        for (tag, beam), v in results.items()},
        }
        out['stage']['theory'] = {str(k): bool(v) for k, v in theory.items()}
        out['stage']['edge_ok'] = {str(k): bool(v) for k, v in edge_ok.items()}
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
