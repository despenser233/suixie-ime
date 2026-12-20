"""Regression tests for Codex 11th-round P0/P1 personalization fixes."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

import _paths
_paths.setup()
import completions
import ime_worker
import learning
from input_methods.suixie import habits, ime as ime_mod, personal_vocab, private_store, user_words


class _FakeEngine:
    def __init__(self):
        self.distribution = (np.array([0.70, 0.25], dtype=np.float32), 1.0)
        self.adapter_key = None
        self.capture_distribution = False

    def adapter(self, path):
        self.adapter_key = path

    def predict(self, text):
        self.distribution = (np.array([0.70, 0.25], dtype=np.float32), 1.0)

    def reset(self):
        pass


class _FakeIndex:
    def __init__(self):
        self.syllables = set()

    def spelling(self, code, weights, total, count, mode=2):
        return [('alpha', 0.70), ('alpine', 0.25)][:count]

    def phrase_matches(self, phrase, code, mode=2):
        return False


class TestLegacyHabitsMigration(unittest.TestCase):
    def test_code_prefs_dpapi_merges_on_first_write_and_does_not_false_clear(self):
        orig_file = habits.FILE
        orig_legacy = habits.LEGACY_FILE
        orig_code = habits.CODE_FILE
        orig_legacy_code = habits.LEGACY_CODE_FILE
        orig_pv = personal_vocab.FILE
        orig_uw = user_words.FILE
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            habits.FILE = d / 'phrase_counts.json'
            habits.LEGACY_FILE = d / 'phrase_counts.dpapi'
            habits.CODE_FILE = d / 'code_prefs.json'
            habits.LEGACY_CODE_FILE = d / 'code_prefs.dpapi'
            personal_vocab.FILE = d / 'personal_vocab.json'
            user_words.FILE = d / 'personal_vocab.json'
            try:
                private_store.write(habits.LEGACY_CODE_FILE, json.dumps({'cs\t测试': 4}, ensure_ascii=False))
                svc = ime_mod.SuixieTextService(None)
                # Safety guard: ensure ShadowEvaluator is strictly isolated inside temp dir
                for sp in (svc._shadow.stats_path, svc._shadow.events_path,
                           svc._shadow.weights_path, svc._shadow.feat_cache_path):
                    self.assertTrue(Path(sp).resolve().is_relative_to(d.resolve()), f'Path leaked: {sp}')
                self.assertIsNone(svc._shadow.online)
                svc.options = {'learning': 1, 'ai': 0}
                svc.customizeUI = lambda **kw: None
                svc._restore_habits()
                self.assertIn(('cs', '测试'), svc.memory.entries)

                # Consecutive sync() must NOT treat legacy-only file as cleared.
                for _ in range(3):
                    svc._sync_habits()
                self.assertIn(('cs', '测试'), svc.memory.entries)

                # First write merges legacy record + new record, then removes legacy file.
                svc._code_prefs.enqueue('sr', '输入', 2)
                self.assertTrue(svc._code_prefs.flush(3.0))
                self.assertTrue(habits.CODE_FILE.exists())
                self.assertFalse(habits.LEGACY_CODE_FILE.exists())
                merged = dict(((c, w), h) for c, w, h in habits.code_counts())
                self.assertEqual(merged.get(('cs', '测试')), 4)
                self.assertEqual(merged.get(('sr', '输入')), 2)

                # Explicit clear deletes new file -> sync clears memory.
                habits.CODE_FILE.unlink()
                svc._sync_habits()
                self.assertEqual(len(svc.memory.entries), 0)
                svc._code_prefs.close()
                svc._habits.close()
            finally:
                habits.FILE = orig_file
                habits.LEGACY_FILE = orig_legacy
                habits.CODE_FILE = orig_code
                habits.LEGACY_CODE_FILE = orig_legacy_code
                personal_vocab.FILE = orig_pv
                user_words.FILE = orig_uw

    def test_corrupt_legacy_code_prefs_preserved_on_new_write(self):
        orig_code = habits.CODE_FILE
        orig_legacy_code = habits.LEGACY_CODE_FILE
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            habits.CODE_FILE = d / 'code_prefs.json'
            habits.LEGACY_CODE_FILE = d / 'code_prefs.dpapi'
            try:
                habits.LEGACY_CODE_FILE.write_text('{corrupt', encoding='utf8')
                writer = ime_mod._CodePrefsWriter()
                writer.enqueue('sr', '输入', 2)
                self.assertTrue(writer.flush(3.0))
                self.assertTrue(habits.CODE_FILE.exists())
                # Corrupt legacy file must NOT be silently deleted.
                self.assertTrue(habits.LEGACY_CODE_FILE.exists())
                writer.close()
            finally:
                habits.CODE_FILE = orig_code
                habits.LEGACY_CODE_FILE = orig_legacy_code


class TestWorkerLearningGateAndRanking(unittest.TestCase):
    def test_worker_returns_only_model_probabilities(self):
        orig_file = completions.FILE
        with tempfile.TemporaryDirectory() as td:
            completions.FILE = Path(td) / 'my_phrases.json'
            try:
                completions.save({'albatross': 3})
                eng = _FakeEngine()
                idx = _FakeIndex()
                opts = {'model': 0, 'lora': 0, 'count': 2, 'learning': 0, 'ai': 1}
                sess = ime_worker.WorkerSession(eng, idx, opts, matcher=object())

                # learning=0: personal phrase must NOT appear.
                res_off = sess.handle_request({'context': '', 'spelling': 'al', 'count': 2, 'learning': 0})
                self.assertEqual([w for w, _ in res_off], ['alpha', 'alpine'])

                # learning=0 via session opts (no explicit flag in request) also disables phrases.
                res_off2 = sess.handle_request({'context': '', 'spelling': 'al', 'count': 2})
                self.assertEqual([w for w, _ in res_off2], ['alpha', 'alpine'])

                # Personal terms cannot evict model hits.
                res_on_2 = sess.handle_request({'context': '', 'spelling': 'al', 'count': 2, 'learning': 1})
                self.assertEqual([w for w, _ in res_on_2], ['alpha', 'alpine'])

                # Even a free slot must not be filled with an invented model probability.
                res_on_3 = sess.handle_request({'context': '', 'spelling': 'al', 'count': 3, 'learning': 1})
                self.assertEqual(res_on_3, res_off)
            finally:
                completions.FILE = orig_file


class TestNoDoubleLearnPhrases(unittest.TestCase):
    def test_capture_does_not_double_count_phrases(self):
        orig_data = learning.DATA
        orig_legacy = learning.LEGACY_DATA
        orig_file = completions.FILE
        orig_cand = completions.CANDIDATES_FILE
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            learning.DATA = d / 'learning_samples.txt'
            learning.LEGACY_DATA = d / 'learning_samples.dpapi'
            completions.FILE = d / 'my_phrases.json'
            completions.CANDIDATES_FILE = d / 'phrase_candidates.json'
            try:
                learning.capture('这是一句测试 CustomTerm 的完整句子')
                self.assertFalse(completions.FILE.exists())
                self.assertFalse(completions.CANDIDATES_FILE.exists())

                # Single commit learn_phrases counts exactly once.
                completions.learn_phrases('CustomTerm')
                cand = json.loads(completions.CANDIDATES_FILE.read_text(encoding='utf8'))
                self.assertEqual(cand.get('CustomTerm'), 1)
            finally:
                learning.DATA = orig_data
                learning.LEGACY_DATA = orig_legacy
                completions.FILE = orig_file
                completions.CANDIDATES_FILE = orig_cand


if __name__ == '__main__':
    unittest.main()
