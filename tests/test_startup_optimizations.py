"""Tests for startup optimizations: unready Bridge zero-wait, char_pinyins cache, and InitialIndex NPZ cache."""
import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
import numpy as np

import _paths
_paths.setup()
import initial_index
from input_methods.suixie import bridge as bridge_mod
from input_methods.suixie import ime as ime_mod
from input_methods.suixie import rerank as rerank_mod


class _KeyEvent:
    def __init__(self, key_code, char_code=0, shift=False, ctrl=False, alt=False, caps=False):
        self.keyCode = key_code
        self.charCode = char_code
        self._down = set()
        if shift:
            self._down.add(ime_mod.VK_SHIFT)
        if ctrl:
            self._down.add(ime_mod.VK_CONTROL)
        if alt:
            self._down.add(ime_mod.VK_MENU)
        self._caps = caps

    def isKeyDown(self, vk):
        return vk in self._down

    def isKeyToggled(self, vk):
        return self._caps if vk == ime_mod.VK_CAPITAL else False


class _StubRime:
    def __init__(self):
        self.buf = ''
        self.closed = False

    def step(self, sym, mode=2, count=5, learning=True):
        if sym == 'clear':
            self.buf = ''
            return '', '', []
        if sym == 0xff08:
            self.buf = self.buf[:-1]
            return '', self.buf, (['测试', '测算'] if self.buf else [])
        if 49 <= sym <= 56:
            word = {'ni': '你', 'hao': '好', 'ma': '吗', 'de': '的', 'ce': '测'}.get(self.buf, self.buf or '词')
            self.buf = ''
            return word, '', []
        if 97 <= sym <= 122:
            self.buf += chr(sym)
            table = {
                'n': ['你', '那'], 'ni': ['你', '拟'],
                'h': ['好', '和'], 'ha': ['哈', '好'], 'hao': ['好', '号'],
                'm': ['吗', '没'], 'ma': ['吗', '马'],
                'd': ['的', '大'], 'de': ['的', '得'],
                'c': ['测', '从'], 'ce': ['测', '策'],
            }
            return '', self.buf, table.get(self.buf, ['词'])
        return '', self.buf, []

    def close(self):
        self.closed = True


class _ControllableBridge(bridge_mod.Bridge):
    """Subclass of Bridge with no background subprocess so tests control ready/replies deterministically."""

    def __init__(self, ready=False):
        self.jobs = queue.Queue(maxsize=1)
        self.submit_lock = threading.Lock()
        self.ready = threading.Event()
        if ready:
            self.ready.set()
        self._cv = threading.Condition()
        self._fg_job = None
        self._bg_job = None
        self._next_id = 0
        self._pending = {}
        self._inflight_fg = 0
        self._inflight_bg = 0
        self._closed = False
        self.submitted = []
        self.next_replies = []

    def submit(self, text):
        if self._closed or not self.ready.is_set():
            return None
        self.submitted.append(text)
        q = queue.Queue(maxsize=1)
        if self.next_replies:
            reply = self.next_replies.pop(0)
            if reply is not None:
                q.put_nowait(reply)
        return q


class _FakeVocabEngine:
    def __init__(self, pieces, model_path):
        self._pieces = list(pieces)
        self.n = len(self._pieces)
        self.vocab = object()
        self.model_path = Path(model_path)

    def piece(self, vocab, tid, buf, size, lstrip, special):
        data = self._pieces[tid].encode('utf8')
        buf.raw = data + b'\x00' * (size - len(data))
        return len(data)


class TestUnreadyBridgeStartup(unittest.TestCase):
    def _make_svc(self, br):
        svc = ime_mod.SuixieTextService(None)
        svc.options = {'ai': 1, 'mode': 2, 'count': 5, 'learning': 0, 'context': 128, 'rerank': 1}
        svc.rime = _StubRime()
        svc.predict = br
        svc.committed = []
        svc.setCommitString = lambda s: svc.committed.append(s)
        svc.setCompositionString = lambda s: None
        svc.setCompositionCursor = lambda i: None
        svc.setCandidateList = lambda xs: None
        svc.setCandidateCursor = lambda i: None
        svc.setShowCandidates = lambda b: None
        svc.customizeUI = lambda **kw: None
        svc.setSelKeys = lambda s: None
        return svc

    def _type_and_commit(self, svc, letters):
        for ch in letters:
            vk = ord(ch.upper())
            svc.onKeyDown(_KeyEvent(vk, ord(ch)))
        svc.onKeyDown(_KeyEvent(ime_mod.VK_SPACE, ord(' ')))
        return svc.filterKeyUp(_KeyEvent(ime_mod.VK_SPACE))

    def test_unready_bridge_zero_wait_and_recovery_after_ready(self):
        br = _ControllableBridge(ready=False)
        svc = self._make_svc(br)

        # Commit 3 words + a comma while worker is still loading: zero pending waits.
        for word_py in ('ni', 'hao', 'ma'):
            need_up = self._type_and_commit(svc, word_py)
            self.assertFalse(need_up)
            self.assertIsNone(svc.pending)
            self.assertIsNone(svc.refresh_key)
        svc.onKeyDown(_KeyEvent(0xbc, ord(',')))
        self.assertFalse(svc.filterKeyUp(_KeyEvent(0xbc)))
        self.assertIsNone(svc.pending)
        self.assertEqual(svc.committed, ['你', '好', '吗', '，'])
        self.assertEqual(svc.context, '你好吗，')
        self.assertEqual(br.submitted, [])

        # Worker becomes ready: first key triggers silent prefetch (no late popup),
        # second key picks up initials and resumes AI contextual spelling.
        br.next_replies.append({'words': [], 'initials': {'d': [['的', 0.6]]}})
        br.next_replies.append({'items': [['的', 0.6], ['得', 0.2]], 'syllable': True})
        br.ready.set()

        svc.onKeyDown(_KeyEvent(ord('D'), ord('d')))
        self.assertEqual(len(br.submitted), 1)
        self.assertEqual(br.submitted[0], {'context': '你好吗，', 'prefetch': True})
        self.assertEqual(svc.initials, {'d': [['的', 0.6]]})

        svc.onKeyDown(_KeyEvent(ord('E'), ord('e')))
        self.assertEqual(len(br.submitted), 2)
        self.assertEqual(br.submitted[1]['context'], '你好吗，')
        self.assertEqual(br.submitted[1]['spelling'], 'de')

    def test_focus_loss_clears_recovery_and_failed_worker_keeps_rime_working(self):
        br = _ControllableBridge(ready=False)
        svc = self._make_svc(br)
        self._type_and_commit(svc, 'ni')
        self.assertTrue(svc._need_ready_prefetch)
        svc.onDeactivate()
        self.assertFalse(svc._need_ready_prefetch)
        self.assertEqual(svc.context, '')

        # Even if worker never becomes ready, Rime commits normally without waits.
        svc.rime = _StubRime()
        svc._active = True
        need_up = self._type_and_commit(svc, 'hao')
        self.assertFalse(need_up)
        self.assertEqual(svc.committed[-1], '好')
        self.assertEqual(br.submitted, [])

    def test_on_activate_only_starts_worker_when_ai_enabled(self):
        old_worker = ime_mod._worker
        old_bridge_cls = ime_mod.Bridge
        created = []

        class _TrackingBridge(_ControllableBridge):
            def __init__(self):
                super().__init__(ready=False)
                created.append(self)

        try:
            ime_mod._worker = None
            ime_mod.Bridge = _TrackingBridge
            svc = ime_mod.SuixieTextService(object())
            svc.rime = _StubRime()
            svc.customizeUI = lambda **kw: None
            svc.setSelKeys = lambda s: None
            svc.options = {'ai': 0, 'rerank': 0, 'learning': 0}
            svc.sync = lambda force=False: None
            svc.onActivate()
            self.assertEqual(len(created), 0)
            self.assertIsNone(svc.predict)

            # Toggling AI on during runtime starts worker via _ensure_worker.
            svc.options['ai'] = 1
            svc._ensure_worker()
            self.assertEqual(len(created), 1)
            self.assertIs(svc.predict, created[0])
        finally:
            ime_mod._worker = old_worker
            ime_mod.Bridge = old_bridge_cls


class TestCharPinyinsCache(unittest.TestCase):
    def test_cache_roundtrip_and_corruption_fallback(self):
        old_env = os.environ.get('SUIXIE_CACHE_DIR')
        with tempfile.TemporaryDirectory() as td:
            os.environ['SUIXIE_CACHE_DIR'] = td
            try:
                rerank_mod._char_pinyins.cache_clear()
                first = rerank_mod._char_pinyins()
                cache_file = rerank_mod._char_pinyin_cache_path()
                self.assertTrue(cache_file.exists())
                self.assertGreater(len(first), 7000)

                rerank_mod._char_pinyins.cache_clear()
                second = rerank_mod._char_pinyins()
                self.assertEqual(first, second)

                # Corrupt cache -> silently rebuilds identical table.
                cache_file.write_text('{broken json', encoding='utf8')
                rerank_mod._char_pinyins.cache_clear()
                rebuilt = rerank_mod._char_pinyins()
                self.assertEqual(first, rebuilt)
            finally:
                rerank_mod._char_pinyins.cache_clear()
                if old_env is None:
                    os.environ.pop('SUIXIE_CACHE_DIR', None)
                else:
                    os.environ['SUIXIE_CACHE_DIR'] = old_env


class TestInitialIndexCache(unittest.TestCase):
    def test_npz_cache_roundtrip_invalidation_and_model_switch(self):
        old_env = os.environ.get('SUIXIE_CACHE_DIR')
        with tempfile.TemporaryDirectory() as td:
            os.environ['SUIXIE_CACHE_DIR'] = td
            try:
                dict_file = Path(td) / 'mini.dict.yaml'
                dict_file.write_text(
                    '的\tde\n的\tdi\n目\tmu\n目的\tmu di\n真\tzhen\n行\txing\n行\thang\n银行\tyin hang\n银\tyin\n',
                    encoding='utf8',
                )
                m1 = Path(td) / 'model_a.gguf'
                m2 = Path(td) / 'model_b.gguf'
                m1.write_bytes(b'GGUF_A')
                m2.write_bytes(b'GGUF_B_LONGER')

                pieces_a = ['的', '目的', '真的', '银行', ' Python', 'Qwen', '###']
                pieces_b = ['的', '目的', '真', ' Go', 'Rust']
                eng_a = _FakeVocabEngine(pieces_a, m1)
                eng_b = _FakeVocabEngine(pieces_b, m2)

                idx1 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertFalse(idx1.loaded_from_cache)

                idx2 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertTrue(idx2.loaded_from_cache)
                self.assertEqual(idx1.syllables, idx2.syllables)
                self.assertEqual(idx1.words, idx2.words)
                self.assertEqual(idx1.full, idx2.full)
                self.assertEqual(idx1.abbreviated, idx2.abbreviated)
                for w, vs in idx1.readings.items():
                    self.assertEqual(idx2.readings.get(w), vs)
                self.assertIsNone(idx2.readings.get('不存在词'))
                self.assertEqual(set(idx1.groups.keys()), set(idx2.groups.keys()))
                for k in idx1.groups:
                    self.assertTrue(np.array_equal(idx1.groups[k], idx2.groups[k]))

                weights = np.array([0.4, 0.3, 0.2, 0.15, 0.25, 0.35, 0.05], dtype=np.float32)
                self.assertEqual(idx1.rank(weights, 1.0, 5), idx2.rank(weights, 1.0, 5))
                for q in ('m', 'md', 'mudi', 'zhd', 'py', 'qw'):
                    self.assertEqual(idx1.spelling(q, weights, 1.0, 5), idx2.spelling(q, weights, 1.0, 5))
                for ph, code in [('目的', 'md'), ('真的', 'zd'), ('银行', 'yh'), ('真的', 'zhende')]:
                    self.assertEqual(idx1.phrase_matches(ph, code), idx2.phrase_matches(ph, code))

                # Model switch creates a separate cache file without clobbering model A.
                idx_b1 = initial_index.InitialIndex(eng_b, dictionary=dict_file)
                self.assertFalse(idx_b1.loaded_from_cache)
                idx_b2 = initial_index.InitialIndex(eng_b, dictionary=dict_file)
                self.assertTrue(idx_b2.loaded_from_cache)
                idx_a3 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertTrue(idx_a3.loaded_from_cache)

                # Corrupt cache file -> falls back cleanly and rewrites valid cache.
                meta_a = initial_index._cache_fingerprint(eng_a, dict_file)
                cache_a = initial_index._cache_file_for(meta_a)
                cache_a.write_bytes(b'not a valid npz')
                idx_a4 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertFalse(idx_a4.loaded_from_cache)
                idx_a5 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertTrue(idx_a5.loaded_from_cache)

                # Model file change invalidates cache.
                m1.write_bytes(b'GGUF_A_UPDATED')
                idx_a6 = initial_index.InitialIndex(eng_a, dictionary=dict_file)
                self.assertFalse(idx_a6.loaded_from_cache)
                for obj in (idx2, idx_b2, idx_a3, idx_a5):
                    if hasattr(obj.readings, 'close'):
                        obj.readings.close()
            finally:
                if old_env is None:
                    os.environ.pop('SUIXIE_CACHE_DIR', None)
                else:
                    os.environ['SUIXIE_CACHE_DIR'] = old_env


if __name__ == '__main__':
    unittest.main()
