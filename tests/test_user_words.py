"""Unit tests for Suixie-owned dynamic new-word recall (user_words.py) and Rime userdb disabled."""
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _paths
_paths.setup()

from input_methods.suixie import rerank, user_words


class TestUserWords(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / 'user_words.json'
        self.store = user_words.UserWordStore(path=self.path)
        self.mem = rerank.PersonalMemory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_partial_commit_coining_and_full_plus_abbrev_recall(self):
        ok = self.store.record_partial_commit('哈基米', raw_code='hajimi', memory=self.mem)
        self.assertTrue(ok)
        self.assertIn('哈基米', self.mem.recall('hajimi'))
        self.assertIn('哈基米', self.mem.recall('hjm'))

        # Verify rerank surfaces recalled user word into Top-5 even if absent from Rime & AI
        out_full = rerank.rerank(
            [], ['哈吉米', '哈鸡米'], code='hajimi', syllable=False, count=5,
            context='我觉得', memory=self.mem, learning_on=True, preedit='ha ji mi',
        )
        words_full = [x[0] if isinstance(x, list) else x for x in out_full]
        self.assertIn('哈基米', words_full)

        # Verify reload from disk restores full + abbrev recall
        mem2 = rerank.PersonalMemory()
        store2 = user_words.UserWordStore(path=self.path)
        store2.sync_to_memory(mem2)
        self.assertIn('哈基米', mem2.recall('hajimi'))
        self.assertIn('哈基米', mem2.recall('hjm'))

    def test_consecutive_segment_coining_requires_2_hits_and_skips_known_vocab(self):
        known = {'你好', '世界'}
        # Known word should NOT be promoted
        for t in (100.0, 110.0):
            self.store.reset_buffer()
            self.store.record_segment('你', 'ni', now=t, memory=self.mem, known_vocab=known)
            self.store.record_segment('好', 'hao', now=t + 0.5, memory=self.mem, known_vocab=known)
        self.assertNotIn('你好', self.store.words)

        # OOV word promoted on 2nd confirmation
        self.store.reset_buffer()
        self.store.record_segment('哈', 'ha', now=200.0, memory=self.mem, known_vocab=known)
        self.store.record_segment('基', 'ji', now=200.5, memory=self.mem, known_vocab=known)
        self.store.record_segment('米', 'mi', now=201.0, memory=self.mem, known_vocab=known)
        self.assertNotIn('哈基米', self.store.words)

        self.store.reset_buffer()
        self.store.record_segment('哈', 'ha', now=210.0, memory=self.mem, known_vocab=known)
        self.store.record_segment('基', 'ji', now=210.5, memory=self.mem, known_vocab=known)
        self.store.record_segment('米', 'mi', now=211.0, memory=self.mem, known_vocab=known)
        self.assertIn('哈基米', self.store.words)
        self.assertIn('哈基米', self.mem.recall('hajimi'))
        self.assertIn('哈基米', self.mem.recall('hjm'))

    def test_clear_removes_file_and_memory(self):
        self.store.record_partial_commit('哈基米', raw_code='hajimi', memory=self.mem)
        self.assertTrue(self.path.exists())
        self.store.clear()
        self.mem.clear_user_words()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.mem.recall('hajimi'), [])

    def test_schema_files_have_user_dict_disabled(self):
        data_dir = Path(__file__).resolve().parents[1] / 'suixie-ime' / 'python' / 'input_methods' / 'suixie' / 'rime_core' / 'data'
        for name in ('pinyin_simp.schema.yaml', 'suixie_full.schema.yaml'):
            text = (data_dir / name).read_text(encoding='utf8')
            self.assertIn('enable_user_dict: false', text)
            self.assertNotIn('enable_user_dict: true', text)

    def test_polyphone_disambiguation_derives_exact_abbrev(self):
        # Codex regression: derive_codes('音乐', 'yinyue') must derive 'yy', NOT 'yinle'/'yl'
        codes = user_words.derive_codes('音乐', 'yinyue')
        self.assertEqual(codes, ['yinyue', 'yy'])
        self.assertNotIn('yinle', codes)
        self.assertNotIn('yl', codes)


if __name__ == '__main__':
    unittest.main()
