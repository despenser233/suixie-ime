"""Isolated unit & integration tests for P1 (dynamic rerank + two-stage multi-token scoring)."""
import io
import json
import math
import queue
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path('suixie-ime/python').resolve()))

import associations
import completions
import ime_worker
import learning
import preferences
from input_methods.suixie import habits, ime, rerank


def test_p1_1_dynamic_rerank():
    mem = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
    now = 2000.0

    # 1. Confidence ordering: peaked high-prob > moderate > flat-ambiguous > tiny
    c_high = rerank._ai_confidence([0.25, 0.01, 0.005])
    c_mod = rerank._ai_confidence([0.01, 0.004])
    c_flat = rerank._ai_confidence([0.005, 0.0048, 0.0045])
    c_tiny = rerank._ai_confidence([0.0002, 0.00018])
    assert c_high > c_mod > c_flat > c_tiny, (c_high, c_mod, c_flat, c_tiny)
    assert c_tiny < rerank.LOW_CONFIDENCE_THRESHOLD

    # Dynamic weights stay normalized and move w_ai in the right direction
    base = rerank._intent_weights('wjd', False, ['我觉得', '文件袋'], [['我觉得', 0.01]])
    w_low = rerank._dynamic_weights(base, 0.25)
    w_high = rerank._dynamic_weights(base, 0.95)
    assert abs(sum(w_low) - 1.0) < 1e-9
    assert abs(sum(w_high) - 1.0) < 1e-9
    assert w_low[0] < base[0] < w_high[0]
    assert w_low[1] > base[1] > w_high[1]

    # Mismatched AI candidate ('苹果' for 'wjd') must not inflate matched confidence
    out_mismatch = rerank.rerank([['苹果', 0.40]], ['我觉得', '文件袋'],
                                 code='wjd', syllable=False, count=5, learning_on=False, now=now)
    assert out_mismatch == ['我觉得', '文件袋'], out_mismatch

    # 2. Low-confidence AI falls back to Rime without fabricating probabilities
    out_low = rerank.rerank([['默写', 0.0002], ['冥想', 0.00018]], ['明显', '模型', '明星'],
                            code='mx', syllable=False, count=5, learning_on=False, now=now)
    assert out_low == ['明显', '模型', '明星'], out_low
    assert all(isinstance(x, str) for x in out_low)

    # Low-confidence fallback still respects personal memory when learning is on
    for _ in range(3):
        mem.record('mx', '模型', context='人工智能', now=now)
    out_low_mem = rerank.rerank([['默写', 0.0002]], ['明显', '模型', '明星'],
                                code='mx', syllable=False, count=5, context='人工智能',
                                memory=mem, learning_on=True, now=now + 1)
    assert out_low_mem[0] == '模型' and '默写' not in out_low_mem, out_low_mem
    assert all(isinstance(x, str) for x in out_low_mem)

    # 3. Protect 'de' and 'wo', English, and missing-prob Rime candidates
    for syl in (True, False):
        out_de = rerank.rerank([['Dear', 0.05], ['Debug', 0.04]], ['的', '得', '地', '的确'],
                               code='de', syllable=syl, count=3, learning_on=False, now=now)
        assert [x[0] if isinstance(x, list) else x for x in out_de] == ['的', '得', '地'], (syl, out_de)

        out_wo = rerank.rerank([['work', 0.08], ['world', 0.05]], ['我', '我们', '握', '卧'],
                               code='wo', syllable=syl, count=3, learning_on=False, now=now)
        assert [x[0] if isinstance(x, list) else x for x in out_wo] == ['我', '我们', '握'], (syl, out_wo)

    out_wo_cn = rerank.rerank([['我们', 0.15]], ['我', '握', '卧', '我们'],
                              code='wo', syllable=True, count=4, learning_on=False, now=now)
    assert out_wo_cn[0] == '我' and out_wo_cn[1] == ['我们', 0.15] and out_wo_cn[2] == '握', out_wo_cn

    # Pure English prefix is protected even at low prob when Rime has no candidates
    out_en = rerank.rerank([['python', 0.0002], ['pytorch', 0.0001]], [],
                           code='pyth', syllable=False, count=5, learning_on=False, now=now)
    assert out_en == [['python', 0.0002], ['pytorch', 0.0001]], out_en

    out_en_only = rerank.rerank([['https', 0.002]], ['黑体图片'],
                                code='http', syllable=False, count=5, learning_on=False, now=now)
    assert out_en_only == [['https', 0.002]], out_en_only

    # 4. Rollback switch (dynamic=False) restores P0 behavior
    out_no_dyn = rerank.rerank([['默写', 0.0002]], ['明显', '模型'],
                               code='mx', syllable=False, count=5, learning_on=False, now=now, dynamic=False)
    assert any(isinstance(x, list) and x[0] == '默写' for x in out_no_dyn), out_no_dyn

    # 5. Latency P95 < 1ms
    lats = []
    for _ in range(600):
        t0 = time.perf_counter()
        rerank.rerank([['我觉得', 0.05], ['我决定', 0.02], ['我记得', 0.01]],
                      ['我觉得', '文件袋', '文具店', '我记得', '我决定'],
                      code='wjd', syllable=False, count=5, context='现在', memory=mem, learning_on=True, now=now)
        lats.append((time.perf_counter() - t0) * 1000)
    p95 = sorted(lats)[int(0.95 * (len(lats) - 1))]
    assert p95 < 1.0, f'P1 rerank P95 too high: {p95:.3f}ms'
    return p95


def test_p1_2_native_predict_score_candidates():
    if struct.calcsize('P') != 8:
        return 'skipped_32bit'
    try:
        import numpy as np
        import native_predict
    except OSError:
        return 'skipped_no_dll'

    # Build an isolated Predictor stub without loading llama.dll model weights
    p = native_predict.Predictor.__new__(native_predict.Predictor)
    vocab = {'我': [1], '喜': [2], '欢': [3], '输': [4], '入': [5], '法': [6], '的': [7]}
    p.n = 16
    p.vocab = None
    p.ctx = None
    p.mem = None
    p.saved = {}
    p.ids = []
    p._logits_valid = False
    p.distribution = None
    p.capture_distribution = False

    # Fixed conditional logits per prefix tuple
    # P(4 | [1,2,3]) = exp(2)/(exp(2)+15*1) ; P(5 | [1,2,3,4]) ; P(6 | [1,2,3,4,5])
    seq_mem = {0: []}
    active_logits = np.zeros(p.n, dtype=np.float32)

    def fake_tokenize(_vocab, raw, _rlen, buf, _blen, add_special, _parse):
        s = bytes(raw).decode('utf8')
        ids = []
        for ch in s:
            ids.extend(vocab.get(ch, [8]))
        for i, tid in enumerate(ids):
            buf[i] = tid
        return len(ids)

    def fake_remove(_mem, seq, start, end):
        if start == 0 and end == -1:
            seq_mem[seq] = []
        return True

    def fake_copy(_mem, src, dst, start, end):
        seq_mem[dst] = list(seq_mem.get(src, []))

    def fake_clear(_mem, _data):
        seq_mem.clear()
        seq_mem[0] = []

    def fake_batch(ptr, count):
        arr = native_predict.c.cast(ptr, native_predict.c.POINTER(native_predict.I))
        return [arr[i] for i in range(count)]

    decode_calls = []

    def fake_decode(_ctx, batch):
        decode_calls.append(list(batch))
        seq_mem[0].extend(batch)
        active_logits.fill(0.0)
        cur = tuple(seq_mem[0])
        if cur == (1, 2, 3):
            active_logits[4] = 3.0
        elif cur == (1, 2, 3, 4):
            active_logits[5] = 4.0
        elif cur == (1, 2, 3, 4, 5):
            active_logits[6] = 5.0
        return 0

    def fake_logits(_ctx, _ith):
        return active_logits.ctypes.data_as(native_predict.c.POINTER(native_predict.c.c_float))

    p.tokenize = fake_tokenize
    p.remove = fake_remove
    p.copy = fake_copy
    p.clear = fake_clear
    p.batch = fake_batch
    p.decode = fake_decode
    p.logits = fake_logits

    # Pre-populate ctx [1,2,3] in seq 0 and cached distribution
    p.ids = [1, 2, 3]
    seq_mem[0] = [1, 2, 3]
    p._logits_valid = True
    w = np.ones(p.n, dtype=np.float32)
    w[4] = math.exp(3.0)
    dist = (w, float(w.sum()))
    p.distribution = dist

    scores = p.score_candidates('我喜欢', ['输入法', '的'], max_tokens=6, min_tokens=2,
                                budget_ms=500.0, max_steps=16, distribution=dist)
    assert '的' not in scores  # single token skipped
    assert '输入法' in scores
    # Expected conditional prob: P(4|ctx)*P(5|ctx,4)*P(6|ctx,4,5)
    p0 = math.exp(3.0) / (math.exp(3.0) + 15.0)
    p1 = math.exp(4.0) / (math.exp(4.0) + 15.0)
    p2 = math.exp(5.0) / (math.exp(5.0) + 15.0)
    expected = p0 * p1 * p2
    assert abs(scores['输入法'] - expected) < 1e-5, (scores['输入法'], expected)
    # KV state & distribution cache protected!
    assert p.distribution is dist
    assert p.ids == [1, 2, 3]
    assert seq_mem[0] == [1, 2, 3]
    assert any(v == [1, 2, 3] for v in p.saved.values())

    # Cancellation stops scoring cleanly and restores KV
    cancel = threading.Event()
    cancel.set()
    assert p.score_candidates('我喜欢', ['输入法'], cancel=cancel, distribution=dist) == {}
    assert p.ids == [1, 2, 3]

    # Budget / max_steps cap respected
    assert p.score_candidates('我喜欢', ['输入法'], max_steps=1, distribution=dist) == {}
    assert p.ids == [1, 2, 3]
    return 'ok'


def test_p1_2_worker_priority_and_concurrency():
    # Mock single-threaded engine enforcing strict non-concurrent access
    class MockEngine:
        def __init__(self):
            self.distribution = None
            self.capture_distribution = False
            self.adapter_key = None
            self.active = 0
            self.max_active = 0
            self.threads = set()
            self.score_calls = []
            self.raise_on_score = False
            self.bg_started = None

        def _enter(self):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.threads.add(threading.get_ident())

        def _exit(self):
            self.active -= 1

        def adapter(self, _path):
            self._enter()
            self._exit()

        def reset(self):
            self._enter()
            self._exit()

        def predict(self, text):
            self._enter()
            try:
                weights = 3.0  # scalar stand-in for vector arithmetic during warmup
                if self.capture_distribution:
                    self.distribution = (weights, 3.0)
                    self.capture_distribution = False
                return [('好', 0.2)]
            finally:
                self._exit()

        def score_candidates(self, context, candidates, max_tokens=6, budget_ms=60.0,
                             max_steps=16, cancel=None, distribution=None):
            self._enter()
            try:
                self.score_calls.append((context, list(candidates), distribution is not None))
                if self.bg_started is not None:
                    self.bg_started.set()
                if self.raise_on_score:
                    raise RuntimeError('simulated decode failure')
                out = {}
                for w in candidates:
                    if cancel is not None:
                        if self.bg_started is not None:
                            if cancel.wait(0.05):
                                break
                        elif cancel.is_set():
                            break
                    out[w] = 0.08
                return out
            finally:
                self._exit()

        def close(self):
            pass

    class MockIndex:
        def __init__(self):
            self.syllables = {'de', 'wo'}

        def spelling(self, code, weights, total, count, mode=2):
            return [('输入', 0.02)] if code.startswith('sr') else []

        def rank(self, weights, total, count):
            return {'s': [['是', 0.1]]}

    engine = MockEngine()
    index = MockIndex()
    opts = preferences.clean({'ai': 1, 'rerank': 1, 'multitoken': 1, 'learning': 0, 'lora': 0})
    sess = ime_worker.WorkerSession(engine, index, opts, matcher=associations.Matcher())

    # Foreground commit sets cached_context + engine.distribution
    commit_res = sess.handle_request({'context': '我喜欢'},read_opts=lambda:dict(opts))
    assert 'initials' in commit_res
    assert sess.cached_context == '我喜欢'
    saved_dist = engine.distribution

    # Stage 1 spelling uses cached distribution and does not call score_candidates
    sp_res = sess.handle_request({'context': '我喜欢', 'spelling': 'srf', 'mixed': True, 'count': 5})
    assert sp_res['items'] == [('输入', 0.02)]
    assert not engine.score_calls
    assert engine.distribution is saved_dist

    # Stage 2 bg scores only <= MAX_BG_CANDIDATES and caches hits
    bg_res = sess.handle_request({
        'context': '我喜欢', 'spelling': 'srf',
        'candidates': ['输入法', '双人房', '私人房', '四人房', '第五个'],
        'bg': True, 'gen': 1,
    })
    assert len(bg_res['scores']) == ime_worker.MAX_BG_CANDIDATES
    assert '第五个' not in bg_res['scores']
    assert engine.distribution is saved_dist  # distribution untouched!
    prev_calls = len(engine.score_calls)

    # Repeat same candidates -> served from worker mt_cache without re-scoring
    bg_res2 = sess.handle_request({
        'context': '我喜欢', 'spelling': 'srf',
        'candidates': ['输入法', '双人房'],
        'bg': True, 'gen': 2,
    })
    assert bg_res2['scores']['输入法'] == 0.08
    assert len(engine.score_calls) == prev_calls

    # Exception fallback in score_candidates returns error=True cleanly
    engine.raise_on_score = True
    err_res = sess.handle_request({
        'context': '我喜欢', 'spelling': 'xyz', 'candidates': ['新词组'], 'bg': True, 'gen': 3,
    })
    assert err_res['error'] is True and err_res['scores'] == {}
    engine.raise_on_score = False

    # Rollback switch multitoken=0 disables bg scoring
    sess.opts['multitoken'] = 0
    off_res = sess.handle_request({
        'context': '我喜欢', 'spelling': 'xyz', 'candidates': ['另一个'], 'bg': True, 'gen': 4,
    })
    assert off_res['scores'] == {}
    sess.opts['multitoken'] = 1

    # Priority & concurrency test via serve() stream loop
    r_in, w_in = io.StringIO(), io.StringIO()
    in_lines = queue.Queue()
    out_lines = queue.Queue()

    class PipeIn:
        def __iter__(self):
            return self

        def __next__(self):
            item = in_lines.get()
            if item is None:
                raise StopIteration
            return item

    class PipeOut:
        def write(self, s):
            out_lines.put(json.loads(s))

        def flush(self):
            pass

    srv_thread = threading.Thread(
        target=ime_worker.serve, args=(sess, PipeIn(), PipeOut()),
        kwargs={'read_opts': lambda: opts}, daemon=True,
    )
    engine.threads.clear()  # Exclude warmup on the test driver thread.
    srv_thread.start()

    # Send slow bg job and wait until worker enters score_candidates, then send fg spelling
    engine.bg_started = threading.Event()
    in_lines.put(json.dumps({'id': 1, 'payload': {'context': '我喜欢', 'spelling': 'sr', 'candidates': ['未缓存A', '未缓存B'], 'bg': True, 'gen': 5}}) + '\n')
    assert engine.bg_started.wait(1.0)
    t_fg0 = time.perf_counter()
    in_lines.put(json.dumps({'id': 2, 'payload': {'context': '我喜欢', 'spelling': 'sr', 'mixed': True, 'count': 5}}) + '\n')
    replies = {}
    for _ in range(2):
        msg = out_lines.get(timeout=2.0)
        replies[msg['id']] = msg['data']
    fg_elapsed = time.perf_counter() - t_fg0
    in_lines.put(None)
    srv_thread.join(timeout=2.0)

    assert replies[1]['cancelled'] is True
    assert replies[2]['items'] == [['输入', 0.02]]
    assert fg_elapsed < 0.25
    assert engine.max_active == 1
    assert len(engine.threads) == 1  # Strictly single-thread engine access!

    # Bridge foreground priority drops queued bg job and notifies callback cleanly
    b = ime.Bridge.__new__(ime.Bridge)
    b.jobs = queue.Queue(maxsize=1)
    b.submit_lock = threading.Lock()
    b.ready = threading.Event()
    b.ready.set()
    b._cv = threading.Condition()
    b._fg_job = None
    b._bg_job = None
    b._next_id = 0
    b._pending = {}
    b._inflight_fg = 0
    b._inflight_bg = 0
    b._closed = False
    dropped = []
    assert b.submit_background({'context': 'c', 'candidates': ['词组'], 'bg': True}, on_done=dropped.append)
    fg_q = b.submit({'context': 'c', 'spelling': 'cz'})
    assert fg_q is not None and b._bg_job is None
    assert dropped == [{'scores': {}, 'cancelled': True}]


def test_p1_2_ime_two_stage_integration():
    orig_habits_file = habits.FILE
    orig_settings = ime.SETTINGS
    orig_pref_file = preferences.FILE
    orig_learn_data = learning.DATA
    orig_learn_hist = learning.HISTORY
    orig_learn_link = learning.LINK
    orig_comp_file = completions.FILE
    orig_comp_cand = completions.CANDIDATES_FILE
    orig_assoc_file = associations.FILE
    orig_worker = ime._worker

    class TwoStageMockBridge(ime.Bridge):
        def __init__(self):
            self.jobs = queue.Queue(maxsize=1)
            self.submit_lock = threading.Lock()
            self.ready = threading.Event()
            self.ready.set()
            self._closed = False
            self._cv = threading.Condition()
            self.fg_calls = []
            self.bg_calls = []
            self.bg_callbacks = []

        def submit(self, payload):
            self.fg_calls.append(payload)
            q = queue.Queue(maxsize=1)
            if isinstance(payload, dict) and 'spelling' in payload:
                q.put({'items': [], 'syllable': False})
            else:
                q.put({'words': [], 'initials': {'s': [['是', 0.1]]}})
            return q

        def submit_background(self, payload, on_done=None):
            self.bg_calls.append(payload)
            self.bg_callbacks.append((payload, on_done))
            return True

    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            preferences.FILE = d / 'prefs.json'
            habits.FILE = d / 'habits.dpapi'
            learning.DATA = d / 'learning_samples.dpapi'
            learning.HISTORY = d / 'trained_samples.dpapi'
            learning.LINK = d / 'learning_document.dpapi'
            completions.FILE = d / 'my_phrases.json'
            completions.CANDIDATES_FILE = d / 'phrase_candidates.json'
            associations.FILE = d / 'associations.dpapi'
            ime.SETTINGS = d / 'cfg.json'
            ime.SETTINGS.write_text(json.dumps(dict(
                learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1, dynamic_rerank=1, multitoken=1
            )))

            mock = TwoStageMockBridge()
            ime._worker = mock
            s = ime.SuixieTextService(object())
            s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))

            def press(k, up=True):
                st = [0] * 256
                def run(m):
                    return s.handleRequest(dict(method=m, keyCode=k, charCode=0,
                                                repeatCount=1, scanCode=0, isExtended=False, keyStates=st))
                if not run('filterKeyDown')['return']:
                    if up and run('filterKeyUp')['return']:
                        run('onKeyUp')
                    return None
                r = run('onKeyDown')
                if r.get('commitString'):
                    s.handleRequest(dict(method='onCompositionTerminated', forced=False))
                if up and run('filterKeyUp')['return']:
                    run('onKeyUp')
                return r.get('commitString')

            # Without context -> Stage 2 background scoring MUST NOT run
            press(ord('S'))
            press(ord('R'))
            assert len(mock.bg_calls) == 0
            press(0x1B)  # VK_ESCAPE clear

            # Set preceding context + initials (simulating committed phrase)
            s.context = '我喜欢用'
            s.last_commit = time.monotonic()
            s.initials = {'s': [['是', 0.1]]}

            # Type 'srf' -> Rime has multi-token candidates like '输入法'
            for ch in b'SRF':
                press(ch)
            assert s.rime_page
            assert len(mock.bg_calls) >= 1
            last_bg_payload, last_cb = mock.bg_callbacks[-1]
            target_cand = next((w for w in s.rime_page if len(w) >= 2), s.rime_page[0])
            assert target_cand in last_bg_payload['candidates']

            # Snapshot visible menu BEFORE bg finishes; callback must NOT mutate s.words (no jumping!)
            before_words = list(s.words)
            # Pick a non-first Rime candidate (if available) to verify promotion on next request
            promo_cand = next((w for w in last_bg_payload['candidates'] if w != s.rime_page[0]), target_cand)
            last_cb({'scores': {promo_cand: 0.25}, 'cancelled': False, 'gen': last_bg_payload['gen']})
            assert s.words == before_words

            # Next request matching SAME context + SAME pinyin (Backspace then re-type 'F') uses cached score!
            press(0x08)  # VK_BACK -> 'sr'
            press(ord('F'))  # -> 'srf'
            assert s.words[0] == promo_cand, (promo_cand, s.words)

            # Continued typing under same context ('s' -> 'r' -> 'f') also reuses cached score
            s.clear()
            s.context = '我喜欢用'
            s.last_commit = time.monotonic()
            s.initials = {'s': [['是', 0.1]]}
            press(ord('S'))
            press(ord('R'))
            s._mt_cache[('我喜欢用', promo_cand)] = (0.25, time.monotonic())
            press(ord('F'))
            assert s.words[0] == promo_cand, (promo_cand, s.words)

            # Stale protection: change context / clear -> old bg callback must be ignored
            old_gen_payload, old_cb = mock.bg_callbacks[-1]
            s.clear()
            s.context = '另一个前文'
            s.last_commit = time.monotonic()
            old_cb({'scores': {'输入法': 0.99}, 'cancelled': False, 'gen': old_gen_payload['gen']})
            assert not s._mt_cache

            # TTL expiration: expired cache entry is ignored
            s._mt_cache[('另一个前文', promo_cand)] = (0.99, time.monotonic() - ime.CONTEXT_TIMEOUT - 5.0)
            merged_expired = s._merge_mt_cache([], '另一个前文', time.monotonic())
            assert merged_expired == []

            # Rollback switch multitoken=0 invalidates cache and stops scheduling bg
            s._mt_cache[('另一个前文', promo_cand)] = (0.50, time.monotonic())
            ime.SETTINGS.write_text(json.dumps(dict(
                learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1, dynamic_rerank=1, multitoken=0
            )))
            s.sync()
            assert not s._mt_cache
            bg_before = len(mock.bg_calls)
            s.context = '另一个前文'
            s.last_commit = time.monotonic()
            s.initials = {'s': [['是', 0.1]]}
            press(ord('S'))
            press(ord('R'))
            assert len(mock.bg_calls) == bg_before

            s.onDeactivate()
    finally:
        habits.FILE = orig_habits_file
        ime.SETTINGS = orig_settings
        preferences.FILE = orig_pref_file
        learning.DATA = orig_learn_data
        learning.HISTORY = orig_learn_hist
        learning.LINK = orig_learn_link
        completions.FILE = orig_comp_file
        completions.CANDIDATES_FILE = orig_comp_cand
        associations.FILE = orig_assoc_file
        ime._worker = orig_worker


if __name__ == '__main__':
    p95 = test_p1_1_dynamic_rerank()
    np_status = test_p1_2_native_predict_score_candidates()
    test_p1_2_worker_priority_and_concurrency()
    test_p1_2_ime_two_stage_integration()
    print(f'PASS test_p1 (rerank_p95={p95:.4f}ms, native_predict={np_status})')
