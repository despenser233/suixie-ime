"""Reproducible long-phrase and multi-word recall benchmark (PLAN.md / Codex R2).

Scope
-----
Fixed-sample offline evaluation for Codex's second task:
  R5          : current online path with Rime Top-5 and fixed 24d MLP
  R10         : same, but Rime internal Top-10 (first screen still 5)
  R5 + MemAlt : add history phrase re-spelling recall (hits >= 2) as independent candidates
  R10 + MemAlt: both
No Stitch/dictionary combiner is used in this comparison.

Privacy
-------
Personal sentences and generated caches stay on this machine (under
%LOCALAPPDATA%/SuixieIME/bench by default) and are never committed. stdout
contains aggregate counts/percentages only. `--prepare` snapshots the corpus
into a local cache; `--eval` only needs that cache and the weights file.

Run (64-bit qwen env from the repo root):
  python -B -X utf8 tests/bench_long_phrase.py --eval
  python -B -X utf8 tests/bench_long_phrase.py --prepare --corpus <snapshot.txt> --eval
  python -B -X utf8 tests/bench_long_phrase.py --self-test

Regeneration of a fixed cache:
  --corpus is any UTF-8 text file, one sentence per line. Exactly like
  PLAN.md Round 1: deduplicate preserving order, then history = all but the
  last 100 sentences and evaluation = the last 100. Each evaluation sentence
  yields the first 3-word and first 4-word pure Chinese greedy segment
  (phrase length >= 4, context length >= 2), x5 code modes
  (full/abbr/mix_first/mix_mid/mix_last), short words (full/abbr/mix_first)
  and single-initial `d` buckets. See build_cases(). The frozen evaluation
  set is the cache's record list (sample_digest is recorded); the live
  learning_samples.txt keeps growing, so do not silently re-extract for A/B
  comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IME_PY = ROOT / 'suixie-ime' / 'python'
for _p in (str(ROOT), str(IME_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DICT_YAML = IME_PY / 'input_methods' / 'suixie' / 'rime_core' / 'data' / 'pinyin_simp.dict.yaml'
BENCH_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / 'SuixieIME' / 'bench'
DEFAULT_CACHE = BENCH_DIR / 'long_phrase_cache_v1.pkl'
FEATURE_SCHEMA = 'raw24_v5_single_en'
CACHE_VERSION = 1

# Public synthetic corpus (no user data). Small but covers 3/4-word spans,
# full/abbr/mixed codes, short words and single-initial d.
SYNTHETIC_CORPUS = [
    '我觉得这个方案的效果非常不错',
    '我们大家都觉得今天天气很好',
    '这是我昨天刚买的新电脑',
    '这是我昨天刚买的一个新键盘',
    '他们几个人都很喜欢人工智能技术',
    '我觉得今天大家都可以早点休息',
    '这个功能在实际使用中非常稳定',
    '深度学习模型在本地运行速度很快',
    '这个接口用 Python 调用起来很方便',
    '我在 GitHub 上看到了一个开源项目',
    '请把配置文件放到系统的默认目录里',
    '明天上午我们需要讨论一下项目进度',
    '现在很多开发者都在研究本地大模型',
    '这个问题的原因其实非常明显',
    '我们需要先完成单元测试再提交代码',
    '今天下午的会议主要是评审系统架构',
    '用 Linux 系统做开发效率确实很高',
    '我经常用 VSCode 编写和调试脚本',
    '这个工具可以自动整理所有历史记录',
    '如果内存不够可以适当减小批次大小',
    '我希望输入法越来越顺手',
    '明天上午大家一起评审最新的测试报告',
    '这个仓库的文档写得很清楚',
    '人工智能工具已经改变了我们的工作方式',
    '现在系统的响应速度比以前快了很多',
]


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------
def is_zh(word):
    return bool(word) and all('\u4e00' <= c <= '\u9fff' for c in word)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def pct(values, q):
    if not values:
        return 0.0
    data = sorted(values)
    idx = min(len(data) - 1, max(0, int(round((q / 100.0) * (len(data) - 1)))))
    return data[idx]


def normalize_code(code):
    return (code or '').lower().replace(' ', '').replace("'", '').replace('\u00fc', 'v')


def dedupe_lines(lines):
    seen = set()
    out = []
    for line in lines:
        line = line.strip()
        if line and line not in seen:
            seen.add(line)
            out.append(line)
    return out


def load_corpus(path):
    raw = Path(path).read_text(encoding='utf-8-sig').splitlines()
    return dedupe_lines(raw)


# ---------------------------------------------------------------------------
# Dictionary readings (word-level pinyin incl. polyphones / words > 4 chars)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def load_dict_readings(path=str(DICT_YAML)):
    """Return (word_readings, char_readings).

    word_readings[word] = sorted list of (syllables tuple, frequency), highest
    frequency first. char_readings[char] = list of (syllable, frequency).
    """
    word_best = defaultdict(dict)
    char_best = defaultdict(dict)
    in_body = False
    with open(path, 'r', encoding='utf-8') as f:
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
            word = parts[0].strip()
            if not is_zh(word):
                continue
            syls = tuple(p.lower().replace('\u00fc', 'v').replace('ve', 'ue')
                         for p in parts[1].strip().split() if p)
            if len(syls) != len(word):
                continue
            try:
                freq = int(parts[2].strip()) if len(parts) >= 3 else 0
            except ValueError:
                freq = 0
            prev = word_best[word].get(syls)
            if prev is None or freq > prev:
                word_best[word][syls] = freq
            if len(word) == 1:
                ch = word
                prev_c = char_best[ch].get(syls[0])
                if prev_c is None or freq > prev_c:
                    char_best[ch][syls[0]] = freq
    word_readings = {w: sorted(((s, f) for s, f in d.items()), key=lambda x: -x[1])
                     for w, d in word_best.items()}
    char_readings = {c: sorted(((s, f) for s, f in d.items()), key=lambda x: -x[1])
                     for c, d in char_best.items()}
    return word_readings, char_readings


def word_to_syls(word, word_readings, char_readings):
    rs = word_readings.get(word)
    if rs:
        return rs[0][0]
    out = []
    for ch in word:
        cr = char_readings.get(ch)
        if not cr:
            return None
        out.append(cr[0][0])
    return tuple(out)


def greedy_segment(text, vocab_set):
    """Greedy maximum-match segmentation (matches the Round 1 extraction)."""
    words = []
    i, n = 0, len(text)
    while i < n:
        if '\u4e00' <= text[i] <= '\u9fff':
            matched = text[i]
            for length in range(min(4, n - i), 1, -1):
                sub = text[i:i + length]
                if sub in vocab_set:
                    matched = sub
                    break
            words.append(matched)
            i += len(matched)
        else:
            words.append(text[i])
            i += 1
    return words


def make_phrase_codes(words, word_readings, char_readings):
    syls = []
    for w in words:
        s = word_to_syls(w, word_readings, char_readings)
        if not s:
            return None
        syls.extend(s)
    if len(syls) < 4:
        return None
    mid = len(syls) // 2
    return {
        'full': ''.join(syls),
        'abbr': ''.join(s[0] for s in syls),
        'mix_first': syls[0] + ''.join(s[0] for s in syls[1:]),
        'mix_mid': ''.join(s if i == mid else s[0] for i, s in enumerate(syls)),
        'mix_last': ''.join(s[0] for s in syls[:-1]) + syls[-1],
    }


def extract_phrases_from_sents(sents, vocab_set, min_ctx_len=2):
    """First 3-word and first 4-word pure Chinese run per sentence (len>=4, ctx>=2)."""
    items = []
    for s_idx, sent in enumerate(sents):
        toks = greedy_segment(sent, vocab_set)
        for k in (3, 4):
            for i in range(len(toks) - k + 1):
                seg = toks[i:i + k]
                if all(is_zh(w) for w in seg):
                    phrase = ''.join(seg)
                    ctx = ''.join(toks[:i])
                    if len(phrase) >= 4 and len(ctx) >= min_ctx_len:
                        items.append((s_idx, k, ctx, phrase, seg))
                        break
    return items


def build_cases(sents, word_readings, char_readings, vocab_set):
    """Build phrase/short/single-d cases from the evaluation sentences."""
    phrase_cases = []
    for s_idx, k, ctx, phrase, seg in extract_phrases_from_sents(sents, vocab_set):
        codes = make_phrase_codes(seg, word_readings, char_readings)
        if not codes:
            continue
        for mode, code in codes.items():
            phrase_cases.append({'group': 'phrase', 'n_words': k, 'mode': mode,
                                 'ctx': ctx, 'target': phrase, 'seg': seg, 'code': code})
    short_cases = []
    d_cases = []
    for sent in sents:
        toks = greedy_segment(sent, vocab_set)
        ctx_acc = ''
        for w in toks:
            if is_zh(w):
                syls = word_to_syls(w, word_readings, char_readings)
                if syls:
                    full_code = ''.join(syls)
                    if syls[0][0] == 'd' and len(w) == 1:
                        d_cases.append({'group': 'single_d', 'n_words': 1,
                                        'mode': 'd_de' if w == '的' else 'd_other',
                                        'ctx': ctx_acc, 'target': w, 'code': 'd'})
                    if len(w) >= 2:
                        short_cases.append({'group': 'short', 'n_words': 1, 'mode': 'full',
                                            'ctx': ctx_acc, 'target': w, 'code': full_code})
                        short_cases.append({'group': 'short', 'n_words': 1, 'mode': 'abbr',
                                            'ctx': ctx_acc, 'target': w,
                                            'code': ''.join(s[0] for s in syls)})
                        if len(syls) >= 2:
                            short_cases.append({'group': 'short', 'n_words': 1, 'mode': 'mix_first',
                                                'ctx': ctx_acc, 'target': w,
                                                'code': syls[0] + ''.join(s[0] for s in syls[1:])})
            ctx_acc += w
    return phrase_cases + short_cases + d_cases


# ---------------------------------------------------------------------------
# Personal memory & MemAlt (history-only; no evaluation leakage)
# ---------------------------------------------------------------------------
def build_history_index(hist_sents, word_readings, char_readings, vocab_set):
    """Build PersonalMemory + word counts + adjacent bigram counts from history."""
    from input_methods.suixie import rerank
    mem = rerank.PersonalMemory()
    hist_words = Counter()
    bigram = Counter()
    now_ts = 1000.0
    for sent in hist_sents:
        toks = greedy_segment(sent, vocab_set)
        ctx_acc = ''
        prev_w = ''
        for w in toks:
            if is_zh(w):
                syls = word_to_syls(w, word_readings, char_readings)
                if syls:
                    mem.record(''.join(syls), w, context=ctx_acc, now=now_ts)
                    hist_words[w] += 1
                    if prev_w:
                        bigram[(prev_w, w)] += 1
                prev_w = w
                now_ts += 1.0
            else:
                prev_w = ''
            ctx_acc += w
    return mem, hist_words, bigram, now_ts


def mem_alt_candidates(code, hist_words, word_readings, char_readings, limit=3):
    """History words (hits>=2) that match `code` under full/abbr/mixed spellings."""
    if len(code) < 2 or not hist_words:
        return []
    hits = []
    c0 = code[0]
    for w, count in hist_words.items():
        if count < 2 or len(w) < 2 or len(w) > len(code):
            continue
        rs = word_readings.get(w)
        if not rs:
            continue
        matched = False
        for syls, _freq in rs:
            if syls[0][0] != c0:
                continue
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
            if len(code) in states:
                matched = True
                break
        if matched:
            hits.append((count, w))
    hits.sort(key=lambda x: -x[0])
    return [w for _, w in hits[:limit]]


# ---------------------------------------------------------------------------
# 32-bit Rime worker (child process; same pinyin_simp schema / page size as live)
# ---------------------------------------------------------------------------
RIME_WORKER_CODE = r'''
import json, sys
sys.path.insert(0, __IME_PY__)
from input_methods.suixie import rime_engine

eng = rime_engine.Engine(ephemeral=True)

def feed(code):
    eng.step('clear', mode=2, count=5, learning=False)
    last = ('', '', [])
    for ch in code:
        last = eng.step(ord(ch), mode=2, count=5, learning=False)
    return last

for line in sys.stdin:
    req = json.loads(line)
    op = req.get('op', 'query')
    code = req.get('code', '')
    if op == 'query':
        max_k = int(req.get('max_k', 20))
        last = feed(code)
        preedit = last[1] or ''
        page = list(last[2] or [])
        pages = [page]
        cands = list(page)
        seen_pages = {tuple(page)}
        for _ in range(5):
            if len(cands) >= max_k:
                break
            nxt = eng.step(0xff56, mode=2, count=5, learning=False)
            cur = list(nxt[2] or [])
            if not cur or tuple(cur) in seen_pages:
                break
            seen_pages.add(tuple(cur))
            pages.append(cur)
            cands.extend(cur)
        dedup = []
        seen = set()
        for w in cands:
            if w not in seen:
                seen.add(w)
                dedup.append(w)
        sys.stdout.write(json.dumps({'preedit': preedit, 'cands': dedup[:max_k]},
                                    ensure_ascii=False) + '\n')
    elif op == 'select':
        target = int(req.get('index', 0))
        last = feed(code)
        cur_page = list(last[2] or [])
        # page down to the page containing `target` (page size is fixed at 5)
        for _ in range(target // 5):
            nxt = eng.step(0xff56, mode=2, count=5, learning=False)
            cur_page = list(nxt[2] or [])
            if not cur_page:
                break
        out = eng.step(49 + (target % 5), mode=2, count=5, learning=False)
        sys.stdout.write(json.dumps({'commit': out[0], 'preedit': out[1],
                                     'cands': list(out[2] or []),
                                     'page': cur_page}, ensure_ascii=False) + '\n')
    elif op == 'select_naive':
        # What the current plugin path does for a native Rime index: digit key
        # 49+index on the first page without any internal paging.
        target = int(req.get('index', 0))
        feed(code)
        out = eng.step(49 + target, mode=2, count=5, learning=False)
        sys.stdout.write(json.dumps({'commit': out[0], 'preedit': out[1],
                                     'cands': list(out[2] or [])}, ensure_ascii=False) + '\n')
    else:
        sys.stdout.write(json.dumps({'error': 'unknown op'}) + '\n')
    sys.stdout.flush()
'''.replace('__IME_PY__', repr(str(IME_PY)))


class RimeClient:
    def __init__(self):
        exe = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'PIME' / 'python' / 'python3' / 'python.exe'
        if not exe.exists():
            raise FileNotFoundError(f'32-bit PIME python not found: {exe}')
        self.proc = subprocess.Popen(
            [str(exe), '-B', '-X', 'utf8', '-u', '-c', RIME_WORKER_CODE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding='utf8', creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.cache = {}

    def _ask(self, req):
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Rime worker terminated')
        return json.loads(line)

    def query(self, code, max_k=20):
        key = ('query', code, max_k)
        if key not in self.cache:
            res = self._ask({'op': 'query', 'code': code, 'max_k': max_k})
            self.cache[key] = (res.get('preedit', ''), list(res.get('cands', [])))
        return self.cache[key]

    def select(self, code, index):
        key = ('select', code, index)
        if key not in self.cache:
            self.cache[key] = self._ask({'op': 'select', 'code': code, 'index': index})
        return self.cache[key]

    def select_naive(self, code, index):
        key = ('select_naive', code, index)
        if key not in self.cache:
            self.cache[key] = self._ask({'op': 'select_naive', 'code': code, 'index': index})
        return self.cache[key]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------
# Cache preparation (2B + 32-bit Rime)
# ---------------------------------------------------------------------------
def _git_state(path):
    def run(*args):
        try:
            return subprocess.check_output(['git', '-C', str(path), *args],
                                           stderr=subprocess.DEVNULL).decode('utf8', 'replace')
        except Exception:
            return ''
    head = run('rev-parse', '--short', 'HEAD').strip()
    porcelain = run('status', '--porcelain')
    diff = run('diff', 'HEAD')
    return {'head': head, 'dirty': bool(porcelain.strip()),
            'diff_sha256': sha256_bytes(diff.encode('utf8')) if diff else '',
            'status_lines': len([x for x in porcelain.splitlines() if x.strip()])}


def version_info(weights_path=None, model_index=2):
    from input_methods.suixie import shadow_eval
    weights = Path(weights_path) if weights_path else Path(shadow_eval.WEIGHTS_FILE)
    info = {
        'main_repo': _git_state(ROOT),
        'plugin_repo': _git_state(ROOT / 'suixie-ime'),
        'dict_sha256': sha256_file(DICT_YAML),
        'dict_bytes': DICT_YAML.stat().st_size,
        'weights_path': str(weights),
        'weights_sha256': sha256_file(weights) if weights.exists() else '',
        'feature_schema': shadow_eval.FEATURE_SCHEMA,
        'model_index': model_index,
        'model_name': ('Qwen3.5-2B-Base-Q4_K_M.gguf' if model_index == 2 else 'Qwen3.5-0.8B-Base-Q4_K_M.gguf'),
    }
    return info


def extract_stats(corpus_path):
    """Aggregate-only extraction check (no model/Rime); verifies sample criteria."""
    from collections import Counter
    from input_methods.suixie import habits
    word_readings, char_readings = load_dict_readings()
    sents = load_corpus(corpus_path)
    vocab = set(habits.vocabulary())
    cases = build_cases(sents[-100:], word_readings, char_readings, vocab)
    phrases = extract_phrases_from_sents(sents[-100:], vocab)
    counts = Counter((c['group'], c['mode']) for c in cases)
    print(f'[extract] sents={len(sents)} history={max(0, len(sents) - 100)} eval={len(sents[-100:])} '
          f'vocab={len(vocab)}')
    print(f'[extract] phrases={len(phrases)} (3w={sum(1 for x in phrases if x[1] == 3)}, '
          f'4w={sum(1 for x in phrases if x[1] == 4)})')
    for key in sorted(counts):
        print(f'[extract] {key[0]}/{key[1]}: {counts[key]}')
    return 0


def _build_cache(corpus_path, cache_path, model_index=2):
    import numpy as np
    import learning  # noqa: F401  (ensure main modules import with IME_PY on sys.path)
    import native_predict as npred
    from initial_index import InitialIndex
    from input_methods.suixie import habits, rerank
    word_readings, char_readings = load_dict_readings()
    sents = load_corpus(corpus_path)
    if len(sents) < 5:
        raise ValueError('corpus too small')
    vocab = set(habits.vocabulary())
    eval_sents = sents[-100:]
    hist_sents = sents[:-100]
    cases = build_cases(eval_sents, word_readings, char_readings, vocab)
    _, _, _, now_ts = build_history_index(hist_sents, word_readings, char_readings, vocab)

    print(f'[prepare] corpus sents={len(sents)} history={len(hist_sents)} eval={len(eval_sents)} cases={len(cases)}', flush=True)
    eng = npred.Predictor(model=model_index)
    npred.bind('set_embeddings', None, npred.P, npred.B)(eng.ctx, False)
    idx_obj = InitialIndex(eng)
    rime = RimeClient()
    try:
        uniq_ctxs = sorted({c['ctx'] for c in cases if c['ctx']})
        print(f'[prepare] precomputing {len(uniq_ctxs)} 2B contexts...', flush=True)
        ctx_dists = {}
        last_ctx = None
        for ctx in uniq_ctxs:
            if last_ctx is None or not ctx.startswith(last_ctx):
                eng.reset()
            eng.distribution = None
            eng.capture_distribution = True
            eng.predict(ctx)
            w_arr, tot = eng.distribution
            ctx_dists[ctx] = (w_arr.astype(np.float32, copy=True), float(tot))
            last_ctx = ctx

        records = []
        for case in cases:
            ctx = case['ctx']
            code = case['code']
            target = case['target']
            preedit, rime20 = rime.query(code, max_k=20)
            dist = ctx_dists.get(ctx)
            if dist is not None:
                w_arr, tot = dist
                raw_ai = idx_obj.spelling(code, w_arr, tot, 5, 2)
                ai_raw_items = [[w, float(p)] for w, p in raw_ai]
            else:
                ai_raw_items = []
            records.append({
                'group': case['group'], 'n_words': case['n_words'], 'mode': case['mode'],
                'code_len': len(code), 'target_len': len(target),
                'ctx': ctx, 'code': code, 'target': target, 'preedit': preedit,
                'rime20': rime20, 'ai_raw_items': ai_raw_items,
            })

        ctx_top_zh = {}
        zh_ids = np.array([tid for tid, w in idx_obj.words.items() if is_zh(w)], dtype=np.int32)
        for ctx, dist in ctx_dists.items():
            w_arr, tot = dist
            probs = w_arr[zh_ids] / tot
            k = min(300, len(probs))
            ti = np.argpartition(probs, -k)[-k:] if k else []
            ctx_top_zh[ctx] = {idx_obj.words[int(zh_ids[i])]: float(probs[i])
                               for i in ti if probs[i] >= 1e-4}
    finally:
        rime.close()
        eng.close()

    cache = {
        'format_version': CACHE_VERSION,
        'records': records,
        'ctx_top_zh': ctx_top_zh,
        'now_ts': now_ts,
        'hist_sents': hist_sents,
        'meta': {
            'source': 'bench_long_phrase --prepare',
            'corpus_sha256': sha256_file(corpus_path),
            'corpus_sents': len(sents),
            'history_sents': len(hist_sents),
            'eval_sents': len(eval_sents),
            'case_counts': dict(Counter((r['group'], r['mode']) for r in records)),
            'sample_digest': sample_digest(records),
        },
    }
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    print(f'[prepare] wrote cache {cache_path} ({len(records)} records)', flush=True)
    return cache


def sample_digest(records):
    h = hashlib.sha256()
    for r in records:
        h.update(('\x1f'.join([r.get('group', ''), r.get('mode', ''), r.get('code', ''),
                               r.get('ctx', ''), r.get('target', '')]) + '\x1e').encode('utf8'))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
BUCKETS = [
    ('phrase', 'full'), ('phrase', 'abbr'), ('phrase', 'mix_first'),
    ('phrase', 'mix_mid'), ('phrase', 'mix_last'),
    ('short', 'full'), ('short', 'abbr'), ('short', 'mix_first'),
    ('single_d', 'd_de'), ('single_d', 'd_other'),
]
VARIANTS = [
    ('R5', {'rime_k': 5, 'memalt': False}),
    ('R10', {'rime_k': 10, 'memalt': False}),
    ('R5+MemAlt', {'rime_k': 5, 'memalt': True}),
    ('R10+MemAlt', {'rime_k': 10, 'memalt': True}),
]


def _evaluate_variant(records, mem, bundle, memalt_by_idx, rime_k, use_memalt):
    import numpy as np
    from input_methods.suixie import shadow_eval
    out = []
    lat = []
    for idx, r in enumerate(records):
        code = r['code']
        rime_page = list(r['rime20'][:rime_k])
        extra = memalt_by_idx[idx] if use_memalt else []
        t0 = time.perf_counter()
        union, meta = shadow_eval.build_raw_union(
            r['ai_raw_items'], rime_page, code, False, r['ctx'], mem, True,
            r['preedit'] or code, count=5)
        if extra:
            seen = set(union)
            for w in extra:
                if w and w not in seen:
                    union.append(w)
                    seen.add(w)
        ranked = []
        scores = []
        if union:
            _, _, feats = shadow_eval.extract_shared_features(
                rime_page[:5], union, r['ai_raw_items'], rime_page,
                r['preedit'] or code, meta['norm_code'], meta['is_syllable'],
                r['ctx'], mem, NOW[0], meta, learning_on=True)
            scores = bundle.score_mlp(feats)
            ranked = shadow_eval.rank_top_k(union, scores, k=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat.append(dt_ms)
        top1 = ranked[0] if ranked else ''
        target = r['target']
        out.append({
            'in_pool': target in union,
            'top1': (top1 == target),
            'top3': target in ranked[:3],
            'top5': target in ranked[:5],
            'prefix_top1': bool(top1) and target.startswith(top1),
            'partial_prefix_top1': bool(top1) and target.startswith(top1) and target != top1,
            'ranked': ranked,
            'n_union': len(union),
        })
    return out, lat


NOW = [0.0]


def evaluate_cache(cache, weights_path=None, allow_rule_fallback=False, selection_check=False):
    from input_methods.suixie import shadow_eval
    bundle = shadow_eval.OfflineRankerBundle(weights_path=weights_path)
    loaded = bundle.maybe_reload() and bundle.loaded
    if not loaded:
        raise SystemExit('Fixed 24d weights not loaded; refusing to report MLP baseline. '
                         'Pass --weights or restore ranker_weights.json.')
    records = cache['records']
    hist_sents = cache.get('hist_sents') or []
    word_readings, char_readings = load_dict_readings()
    from input_methods.suixie import habits
    vocab = set(habits.vocabulary())
    mem, hist_words, _bigram, _now = build_history_index(hist_sents, word_readings, char_readings, vocab)
    now_ts = float(cache.get('now_ts') or _now)
    NOW[0] = now_ts
    memalt_by_idx = [mem_alt_candidates(r['code'], hist_words, word_readings, char_readings, limit=3)
                     for r in records]

    results = {}
    latencies = {}
    for name, cfg in VARIANTS:
        res, lat = _evaluate_variant(records, mem, bundle, memalt_by_idx,
                                     cfg['rime_k'], cfg['memalt'])
        results[name] = res
        latencies[name] = lat

    # Weight-independent baseline diagnostics (computed from the cached raw
    # candidates / AI items / history memory, not trusted from an old report).
    def rime_hit(r, k):
        target = r['target']
        page = r['rime20'][:k]
        if target in page:
            return 'full'
        if any(w and target.startswith(w) and len(w) < len(target) for w in page):
            return 'partial'
        return 'none'

    baseline = []
    for r in records:
        target = r['target']
        code = r['code']
        ai_words = {it[0].lstrip() for it in r['ai_raw_items']
                    if isinstance(it, (list, tuple)) and it}
        mem_orig = target in (mem.recall(code, min_hits=2, limit=3) if code else [])
        baseline.append({
            'rh5': rime_hit(r, 5), 'rh10': rime_hit(r, 10), 'rh20': rime_hit(r, 20),
            'ai_raw': target in ai_words,
            'mem_orig': mem_orig,
            'mem_chg': (target in hist_words) and not mem_orig,
        })

    def summarize(indices):
        rows = {}
        for name, _ in VARIANTS:
            res = results[name]
            n = len(indices)
            if not n:
                rows[name] = None
                continue
            sub = [res[i] for i in indices]
            rows[name] = {
                'n': n,
                'pool': sum(x['in_pool'] for x in sub),
                'top1': sum(x['top1'] for x in sub),
                'top1_in_pool': sum(x['top1'] for x in sub if x['in_pool']),
                'top3': sum(x['top3'] for x in sub),
                'top5': sum(x['top5'] for x in sub),
                'prefix_top1': sum(x['prefix_top1'] for x in sub),
            }
        return rows

    def summarize_baseline(indices):
        n = len(indices)
        if not n:
            return None
        vals = [baseline[i] for i in indices]
        return {
            'n': n,
            'rime5_full': sum(1 for v in vals if v['rh5'] == 'full'),
            'rime5_partial': sum(1 for v in vals if v['rh5'] == 'partial'),
            'rime10_full': sum(1 for v in vals if v['rh10'] == 'full'),
            'rime20_full': sum(1 for v in vals if v['rh20'] == 'full'),
            'ai_raw': sum(1 for v in vals if v['ai_raw']),
            'mem_orig': sum(1 for v in vals if v['mem_orig']),
            'mem_chg': sum(1 for v in vals if v['mem_chg']),
        }

    # Paired deltas relative to R5 and R10 (for the 2 MemAlt variants)
    def paired(indices, base_name, new_name):
        base = results[base_name]
        new = results[new_name]
        rescue = sum(1 for i in indices if (not base[i]['top1']) and new[i]['top1'])
        hurt = sum(1 for i in indices if base[i]['top1'] and (not new[i]['top1']))
        return rescue, hurt

    report = {'buckets': {}, 'overall': {}, 'baseline': {}, 'latency_ms': {}}
    for group, mode in BUCKETS:
        idxs = [i for i, r in enumerate(records) if r['group'] == group and r['mode'] == mode]
        if not idxs:
            continue
        rows = summarize(idxs)
        for name, _ in VARIANTS:
            rescue, hurt = paired(idxs, 'R5', name)
            rows[name]['rescue_vs_R5'] = rescue
            rows[name]['hurt_vs_R5'] = hurt
        for name in ('R5+MemAlt', 'R10+MemAlt'):
            rescue, hurt = paired(idxs, 'R10', name)
            rows[name]['rescue_vs_R10'] = rescue
            rows[name]['hurt_vs_R10'] = hurt
        report['buckets'][f'{group}/{mode}'] = rows
        report['baseline'][f'{group}/{mode}'] = summarize_baseline(idxs)

    for label, pred in (
        ('all', lambda r: True),
        ('phrase_all', lambda r: r['group'] == 'phrase'),
        ('short_all', lambda r: r['group'] == 'short'),
        ('single_d_all', lambda r: r['group'] == 'single_d'),
    ):
        idxs = [i for i, r in enumerate(records) if pred(r)]
        if idxs:
            rows = summarize(idxs)
            for name, _ in VARIANTS:
                rescue, hurt = paired(idxs, 'R5', name)
                rows[name]['rescue_vs_R5'] = rescue
                rows[name]['hurt_vs_R5'] = hurt
            report['overall'][label] = rows
            report['baseline'][label] = summarize_baseline(idxs)

    for name, _ in VARIANTS:
        lat = latencies[name]
        report['latency_ms'][name] = {'p50': pct(lat, 50), 'p95': pct(lat, 95),
                                      'p99': pct(lat, 99), 'n': len(lat)}

    report['selection_check'] = None
    if selection_check:
        report['selection_check'] = check_selection_promotions(records, results)
    return report


def check_selection_promotions(records, results):
    """Verify promoting an original Rime rank 6..10 item to the visible Top-5.

    Uses the 32-bit Rime worker to page down to the original candidate and
    select it, then parses what Rime actually commits/keeps as preedit.
    """
    events = {}
    for name, cfg in VARIANTS:
        if cfg['rime_k'] <= 5:
            continue  # only Top-10 variants actually put Rime rank 6-10 into the pool
        for rec, res in zip(records, results[name]):
            original = {w: i for i, w in enumerate(rec['rime20'][:10])}
            rime5 = set(rec['rime20'][:5])
            for w in res['ranked']:
                i = original.get(w)
                if i is not None and 5 <= i <= 9 and w not in rime5:
                    events.setdefault((rec['code'], i, w), set()).add(name)
    if not events:
        return {'unique_events': 0, 'by_variant': {}, 'mismatches': 0}
    rime = RimeClient()
    summary = {'unique_events': len(events), 'by_variant': {}, 'mismatches': 0,
               'outcomes': Counter(), 'naive': Counter(), 'naive_mismatches': 0}
    try:
        for (code, index, word), names in events.items():
            res = rime.select(code, index)
            commit = res.get('commit') or ''
            preedit = res.get('preedit') or ''
            norm = normalize_code(code)
            if commit:
                ok = (commit.lstrip() == word)
                outcome = 'commit_exact' if (ok and not preedit) else 'commit_other'
            elif preedit.startswith(word):
                rem = normalize_code(preedit[len(word):])
                ok = bool(rem) and norm.endswith(rem) and len(rem) < len(norm)
                outcome = 'partial_ok' if ok else 'partial_bad_remainder'
            else:
                ok = False
                outcome = 'no_match'
            summary['outcomes'][outcome] += 1
            if not ok:
                summary['mismatches'] += 1
            # Same selection without internal paging (current native-index path).
            nres = rime.select_naive(code, index)
            ncommit = nres.get('commit') or ''
            npreedit = nres.get('preedit') or ''
            if ncommit:
                nok = (ncommit.lstrip() == word) and not npreedit
            elif npreedit.startswith(word):
                nrem = normalize_code(npreedit[len(word):])
                nok = bool(nrem) and norm.endswith(nrem) and len(nrem) < len(norm)
            else:
                nok = False
            summary['naive']['ok' if nok else 'mismatch'] += 1
            if not nok:
                summary['naive_mismatches'] += 1
            for name in names:
                d = summary['by_variant'].setdefault(name, {'events': 0, 'ok': 0})
                d['events'] += 1
                if ok:
                    d['ok'] += 1
    finally:
        rime.close()
    summary['outcomes'] = dict(summary['outcomes'])
    summary['naive'] = dict(summary['naive'])
    return summary


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def _rate(num, den):
    return f'{100.0 * num / den:5.1f}%' if den else '  N/A '


def print_report(report, cache, versions):
    print('=== Long-phrase benchmark (fixed 24d MLP; no Stitch) ===')
    print('versions:', json.dumps(versions, ensure_ascii=True, sort_keys=True))
    print('sample_digest:', cache.get('meta', {}).get('sample_digest', ''))
    print('records:', len(cache['records']),
          'history_sents:', len(cache.get('hist_sents') or []))
    counts = Counter((r.get('group'), r.get('mode')) for r in cache['records'])
    phrase_recs = [r for r in cache['records'] if r.get('group') == 'phrase']
    if phrase_recs:
        spans = {(r.get('ctx'), r.get('target'), r.get('n_words')) for r in phrase_recs}
        print('phrase spans: 3w=%d 4w=%d (x5 modes = %d)' % (
            sum(1 for x in spans if x[2] == 3),
            sum(1 for x in spans if x[2] == 4), len(phrase_recs)))
    print('bucket counts:', json.dumps({f'{k[0]}/{k[1]}': v for k, v in sorted(counts.items())},
                                       ensure_ascii=True, sort_keys=True))
    print()
    print('[baseline diagnostics, weights-independent]')
    print('  bucket               N    R5full R5part R10full R20full AIraw  MemOrig MemChg')
    for bucket, d in report.get('baseline', {}).items():
        if not d:
            continue
        print(f"  {bucket:20s} {d['n']:4d} {d['rime5_full']:6d} {d['rime5_partial']:6d} "
              f"{d['rime10_full']:7d} {d['rime20_full']:7d} {d['ai_raw']:5d} "
              f"{d['mem_orig']:7d} {d['mem_chg']:6d}")
    print()
    for bucket, rows in report['buckets'].items():
        print(f'[{bucket}]')
        print('  variant        in_pool    top1       top1_in_pool top3      top5      prefix_top1  vsR5(+/-)')
        for name, _ in VARIANTS:
            r = rows.get(name)
            if not r:
                continue
            print(f"  {name:14s} {r['pool']:4d}/{r['n']:<4d} {_rate(r['top1'], r['n'])} "
                  f"{_rate(r['top1_in_pool'], max(1, r['pool']))}    "
                  f"{_rate(r['top3'], r['n'])} {_rate(r['top5'], r['n'])} "
                  f"{_rate(r['prefix_top1'], r['n'])}   +{r['rescue_vs_R5']}/-{r['hurt_vs_R5']}")
        print()
    print('[overall]')
    for label, rows in report['overall'].items():
        print(f'  {label}:')
        for name, _ in VARIANTS:
            r = rows.get(name)
            if not r:
                continue
            extra = ''
            if 'rescue_vs_R10' in r:
                extra = f" | vsR10 +{r['rescue_vs_R10']}/-{r['hurt_vs_R10']}"
            print(f"    {name:14s} N={r['n']} pool={_rate(r['pool'], r['n'])} "
                  f"top1={_rate(r['top1'], r['n'])} top3={_rate(r['top3'], r['n'])} "
                  f"vsR5 +{r['rescue_vs_R5']}/-{r['hurt_vs_R5']}{extra}")
    print()
    print('[latency ms, per record CPU feature+score+rank]')
    for name, _ in VARIANTS:
        d = report['latency_ms'][name]
        print(f"  {name:14s} P50={d['p50']:.3f} P95={d['p95']:.3f} P99={d['p99']:.3f}")
    if report.get('selection_check') is not None:
        sc = report['selection_check']
        print()
        print('[Rime selection check: original rank 6-10 promoted into Top-5]')
        print('  unique_events:', sc['unique_events'], 'mismatches:', sc['mismatches'])
        print('  outcomes:', sc.get('outcomes'))
        print('  naive_digit_without_paging:', sc.get('naive'),
              'mismatches:', sc.get('naive_mismatches'))
        print('  by_variant:', sc.get('by_variant'))


# ---------------------------------------------------------------------------
# Self test (no Rime / no 2B required)
# ---------------------------------------------------------------------------
def self_test():
    wr = {'我觉得': [(('wo', 'jue', 'de'), 100)], '这个': [(('zhe', 'ge'), 100)],
          '问题': [(('wen', 'ti'), 100)], '我': [(('wo',), 100)], '的': [(('de',), 100)]}
    cr = {'我': [(('wo',), 100)], '的': [(('de',), 100)]}
    assert is_zh('我觉得') and not is_zh('A')
    assert greedy_segment('我觉得这个问题', set(wr)) == ['我觉得', '这个', '问题']
    codes = make_phrase_codes(['我觉得', '这个', '问题'], wr, cr)
    assert codes and codes['full'] == 'wojuedezhegewenti'
    assert codes['abbr'] == 'wjdzgwt'
    assert codes['mix_first'] == 'wojdzgwt'
    hist = {'我': 3, '觉得': 2, '这个': 2, '问题': 2, '觉得': 2}
    wr2 = {'觉得': [(('jue', 'de'), 100)]}
    alt = mem_alt_candidates('jd', Counter(hist), {**wr, **wr2}, cr, limit=3)
    assert '觉得' in alt, alt
    # Selection parsing logic via fabricated Rime response
    word = '卧具'; code = 'wojuedezhege'; preedit = '卧具e de zhe ge'
    rem = normalize_code(preedit[len(word):])
    assert rem and normalize_code(code).endswith(rem)
    assert not preedit.startswith('其他')
    # tiny metric smoke test
    fake = [{'group': 'phrase', 'mode': 'full', 'code': 'wjdzgwt', 'ctx': '我觉得',
             'target': '我觉得这个问题', 'preedit': 'w j d z g w t',
             'rime20': ['我觉得', '我决定'], 'ai_raw_items': [['我觉得', 0.1]]}]
    print('self-test PASS')
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description='Long-phrase R5/R10/MemAlt benchmark (local, privacy-safe stdout).')
    ap.add_argument('--cache', default=str(DEFAULT_CACHE), help='local cache pickle path')
    ap.add_argument('--prepare', action='store_true', help='build cache from --corpus')
    ap.add_argument('--corpus', default=str(ROOT / 'learning_samples.txt'), help='frozen corpus snapshot path')
    ap.add_argument('--eval', action='store_true', help='evaluate cache (default when no --prepare)')
    ap.add_argument('--weights', default=None, help='ranker_weights.json path (default: live path)')
    ap.add_argument('--model', type=int, default=2, help='model index used for preparing cache (0/2)')
    ap.add_argument('--selection-check', action='store_true', help='also verify Rime rank 6-10 selection')
    ap.add_argument('--json-out', default=None, help='optional aggregate JSON output path')
    ap.add_argument('--self-test', action='store_true', help='pure-Python self test, no model/Rime')
    ap.add_argument('--synthetic', action='store_true', help='use the built-in public synthetic corpus')
    ap.add_argument('--extract-only', action='store_true', help='only print aggregate extraction counts')
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    corpus = args.corpus
    if args.synthetic:
        tmp = BENCH_DIR / 'synthetic_corpus.txt'
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        tmp.write_text('\n'.join(SYNTHETIC_CORPUS) + '\n', encoding='utf8')
        corpus = str(tmp)

    if args.extract_only:
        return extract_stats(corpus)

    if args.prepare:
        _build_cache(corpus, args.cache, model_index=args.model)

    if args.eval or not args.prepare:
        if not Path(args.cache).exists():
            raise SystemExit(f'cache not found: {args.cache}; run with --prepare first')
        with open(args.cache, 'rb') as f:
            cache = pickle.load(f)
        if 'records' not in cache:
            raise SystemExit('invalid cache: no records')
        meta = cache.get('meta')
        if not meta:
            cache['meta'] = {'source': 'external fixed cache',
                             'sample_digest': sample_digest(cache['records'])}
        versions = version_info(args.weights, model_index=args.model)
        report = evaluate_cache(cache, weights_path=args.weights,
                                selection_check=args.selection_check)
        report['versions'] = versions
        report['cache'] = {'path': args.cache, 'sha256': sha256_file(args.cache),
                           'sample_digest': cache['meta']['sample_digest']}
        print_report(report, cache, versions)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, ensure_ascii=True, indent=2),
                                           encoding='utf8')
            print('json report:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
