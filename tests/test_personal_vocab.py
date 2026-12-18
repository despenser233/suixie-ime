"""Unit tests for unified personal_vocab.json (6-in-1 lossless migration, concurrency, clear)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _paths
_paths.setup()

from input_methods.suixie import personal_vocab


class TestPersonalVocab(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.pv_file = self.root / 'personal_vocab.json'

    def tearDown(self):
        self._tmp.cleanup()

    def test_lossless_migration_from_6_legacy_files_and_cleanup(self):
        # Populate all 6 legacy files
        (self.root / 'phrase_counts.json').write_text(json.dumps({'模型': 12, '测试': 3}, ensure_ascii=False), encoding='utf8')
        (self.root / 'code_prefs.json').write_text(json.dumps({'mx\t模型': 5}, ensure_ascii=False), encoding='utf8')
        (self.root / 'user_words.json').write_text(json.dumps({'哈基米': {'codes': ['hajimi', 'hjm'], 'hits': 4}}, ensure_ascii=False), encoding='utf8')
        (self.root / 'user_en_words.txt').write_text('Qwen\nCodex\nqwen\n', encoding='utf8')
        (self.root / 'my_phrases.json').write_text(json.dumps({'本地微调': 6}, ensure_ascii=False), encoding='utf8')
        (self.root / 'phrase_candidates.json').write_text(json.dumps({'候选词': 2, '本地微调': 1}, ensure_ascii=False), encoding='utf8')

        data = personal_vocab.load(path=self.pv_file, auto_migrate=True)
        self.assertTrue(self.pv_file.exists())

        # Verify all 6 sections migrated losslessly
        self.assertEqual(data['counts'], {'模型': 12, '测试': 3})
        self.assertEqual(data['code_prefs'], {'mx\t模型': 5})
        self.assertEqual(data['user_words']['哈基米']['hits'], 4)
        self.assertEqual(data['user_words']['哈基米']['codes'], ['hajimi', 'hjm'])
        self.assertEqual(data['en_words'], ['Qwen', 'Codex'])
        self.assertEqual(data['phrases'], {'本地微调': 6})
        # Already-promoted phrase must not remain in phrase_candidates
        self.assertEqual(data['phrase_candidates'], {'候选词': 2})

        # All 6 legacy files must be cleaned up after successful migration
        for name in ('phrase_counts.json', 'code_prefs.json', 'user_words.json',
                     'user_en_words.txt', 'my_phrases.json', 'phrase_candidates.json'):
            self.assertFalse((self.root / name).exists(), f'Legacy file not cleaned: {name}')

    def test_section_updates_do_not_clobber_each_other(self):
        personal_vocab.set_section('counts', {'模型': 7}, path=self.pv_file)
        personal_vocab.set_section('en_words', ['Qwen', 'LoRA'], path=self.pv_file)
        personal_vocab.set_section('user_words', {'随写': {'codes': ['suixie', 'sx'], 'hits': 3}}, path=self.pv_file)

        loaded = personal_vocab.load(path=self.pv_file, auto_migrate=False)
        self.assertEqual(loaded['counts'], {'模型': 7})
        self.assertEqual(loaded['en_words'], ['Qwen', 'LoRA'])
        self.assertEqual(loaded['user_words']['随写']['hits'], 3)

    def test_clear_all_removes_unified_and_any_legacy_files(self):
        personal_vocab.set_section('counts', {'模型': 2}, path=self.pv_file)
        (self.root / 'user_en_words.txt').write_text('Qwen\n', encoding='utf8')
        self.assertTrue(self.pv_file.exists())

        personal_vocab.clear_all(path=self.pv_file)
        self.assertFalse(self.pv_file.exists())
        self.assertFalse((self.root / 'user_en_words.txt').exists())


if __name__ == '__main__':
    unittest.main()
