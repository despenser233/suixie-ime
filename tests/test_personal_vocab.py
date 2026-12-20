"""Unit & P0 safety tests for unified personal_vocab.json.

Covers Codex's P0 checklist:
  1. Lossless 6-in-1 migration + post-write readback verification + archive/cleanup.
  2. Fail-closed on corrupt legacy JSON (retains source file, raises error, no data loss).
  3. Fail-closed on corrupt/undecryptable .dpapi file and corrupt existing target file.
  4. Fail-closed on interrupted write (retains source files untouched).
  5. Idempotent repeat migration.
  6. True cross-process concurrent read-modify-write (parent + child subprocess) retains BOTH updates.
  7. Isolated install manifest check against setup.ps1 $pyFiles (verifies no missing module like personal_vocab.py).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _paths
_paths.setup()

from input_methods.suixie import personal_vocab

ROOT = Path(__file__).resolve().parent.parent


class TestPersonalVocab(unittest.TestCase):
    def test_v2_single_table_and_stable_migration(self):
        legacy = {'version': 1, 'counts': {'词汇': 8}, 'code_prefs': {'hai\t氦': 2},
                  'user_words': {'写一段': {'codes': ['xyd'], 'hits': 2}},
                  'en_words': ['Qwen', 'Codex'],
                  'phrases': {'写一段': 5, 'Qwen': 6, 'qwen': 2, 'AlphaNew': 4},
                  'phrase_candidates': {'候选词': 2}}
        self.pv_file.write_text(json.dumps(legacy), encoding='utf8')
        migrated = personal_vocab.update(lambda d: True, path=self.pv_file, upgrade=True)
        disk = json.loads(self.pv_file.read_text(encoding='utf8'))
        self.assertEqual(set(disk), {'version', 'personal_words', 'counts', 'code_prefs'})
        self.assertEqual(disk['version'], 2)
        self.assertEqual(len(disk['personal_words']), 5)
        self.assertEqual(personal_vocab.english_terms(migrated), ['Qwen', 'Codex', 'AlphaNew'])
        self.assertEqual(dict((e['word'], h) for e, h in personal_vocab.active_words(migrated))['写一段'], 5)
        self.assertEqual(migrated, personal_vocab.load(self.pv_file))
        for key in legacy.keys() - {'version'}:
            self.assertEqual(migrated[key], legacy[key])
        backup = self.root / 'legacy_vocab_backup' / 'personal_vocab.v1.json'
        self.assertEqual(json.loads(backup.read_text(encoding='utf8')), legacy)
        personal_vocab.update(lambda d: personal_vocab.learn_coded_word(d, '写一段', ['xieyiduan']), path=self.pv_file)
        entry = personal_vocab.load(self.pv_file)['user_words']['写一段']
        self.assertEqual(entry, {'hits': 6, 'codes': ['xieyiduan', 'xyd']})

    def test_corrupt_v2_cannot_be_overwritten(self):
        for obj in [{'version': 2}, {'version': 2, 'personal_words': {'broken': {}}}]:
            original = json.dumps(obj)
            self.pv_file.write_text(original, encoding='utf8')
            with self.assertRaises(ValueError):
                personal_vocab.set_section('en_words', [], path=self.pv_file)
            self.assertEqual(self.pv_file.read_text(encoding='utf8'), original)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.pv_file = self.root / 'personal_vocab.json'

    def tearDown(self):
        self._tmp.cleanup()

    def test_lossless_migration_archives_legacy_by_default_and_supports_remove(self):
        (self.root / 'phrase_counts.json').write_text(json.dumps({'模型': 12, '测试': 3}, ensure_ascii=False), encoding='utf8')
        (self.root / 'code_prefs.json').write_text(json.dumps({'mx\t模型': 5}, ensure_ascii=False), encoding='utf8')
        (self.root / 'user_words.json').write_text(json.dumps({'哈基米': {'codes': ['hajimi', 'hjm'], 'hits': 4}}, ensure_ascii=False), encoding='utf8')
        (self.root / 'user_en_words.txt').write_text('Qwen\nCodex\nqwen\n', encoding='utf8')
        (self.root / 'my_phrases.json').write_text(json.dumps({'本地微调': 6}, ensure_ascii=False), encoding='utf8')
        (self.root / 'phrase_candidates.json').write_text(json.dumps({'候选词': 2, '本地微调': 1}, ensure_ascii=False), encoding='utf8')

        ok = personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=False, archive_legacy=True, strict=True)
        self.assertTrue(ok)
        self.assertTrue(self.pv_file.exists())

        data = personal_vocab.load(path=self.pv_file, auto_migrate=False)
        self.assertEqual(data['counts'], {'模型': 12, '测试': 3})
        self.assertEqual(data['code_prefs'], {'mx\t模型': 5})
        self.assertEqual(data['user_words']['哈基米']['hits'], 4)
        self.assertEqual(data['user_words']['哈基米']['codes'], ['hajimi', 'hjm'])
        self.assertEqual(data['en_words'], ['Qwen', 'Codex'])
        self.assertEqual(data['phrases'], {'本地微调': 6})
        self.assertEqual(data['phrase_candidates'], {'候选词': 2})

        # Legacy files must be archived into legacy_vocab_backup/, not deleted
        backup_dir = self.root / 'legacy_vocab_backup'
        self.assertTrue(backup_dir.is_dir())
        for name in ('phrase_counts.json', 'code_prefs.json', 'user_words.json',
                     'user_en_words.txt', 'my_phrases.json', 'phrase_candidates.json'):
            self.assertFalse((self.root / name).exists())
            self.assertTrue((backup_dir / name).exists(), f'Missing archived backup: {name}')

        # Repeat migration is an idempotent no-op
        self.assertFalse(personal_vocab.migrate_legacy(path=self.pv_file, strict=True))

    def test_corrupt_legacy_json_fails_closed_and_preserves_source(self):
        bad = self.root / 'phrase_counts.json'
        bad.write_text('{"test":3', encoding='utf8')  # truncated JSON missing '}'
        with self.assertRaises(ValueError):
            personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=True, strict=True)
        # Source file must remain intact and target must not be created
        self.assertTrue(bad.exists())
        self.assertEqual(bad.read_text(encoding='utf8'), '{"test":3')
        self.assertFalse(self.pv_file.exists())

        # Non-strict auto-migrate in load() also preserves source and records error
        data = personal_vocab.load(path=self.pv_file, auto_migrate=True)
        self.assertTrue(bad.exists())
        self.assertFalse(self.pv_file.exists())
        self.assertEqual(data['counts'], {})
        self.assertTrue(personal_vocab.last_migration_error())

    def test_corrupt_dpapi_and_corrupt_existing_target_fail_closed(self):
        bad_dpapi = self.root / 'phrase_counts.dpapi'
        bad_dpapi.write_bytes(b'not-valid-dpapi-ciphertext')
        with mock.patch.object(personal_vocab.private_store, 'read', return_value=None):
            with self.assertRaises(ValueError):
                personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=True, strict=True)
        self.assertTrue(bad_dpapi.exists())
        bad_dpapi.unlink()

        # Existing corrupt personal_vocab.json must NOT be overwritten with empty store
        self.pv_file.write_text('{corrupt', encoding='utf8')
        good_legacy = self.root / 'phrase_counts.json'
        good_legacy.write_text('{"模型":5}', encoding='utf8')
        with self.assertRaises(ValueError):
            personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=True, strict=True)
        self.assertEqual(self.pv_file.read_text(encoding='utf8'), '{corrupt')
        self.assertTrue(good_legacy.exists())

    def test_write_interruption_preserves_legacy_files(self):
        src = self.root / 'phrase_counts.json'
        src.write_text('{"模型":9}', encoding='utf8')
        with mock.patch.object(personal_vocab, '_write_atomic', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=True, strict=True)
        self.assertTrue(src.exists())
        self.assertFalse(self.pv_file.exists())

    def test_cross_process_concurrent_update_preserves_both_writes(self):
        # Seed initial file
        personal_vocab.set_section('counts', {'初始': 1}, path=self.pv_file)

        child_code = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(ROOT / 'suixie-ime' / 'python')!r}); "
            "from input_methods.suixie import personal_vocab; "
            f"personal_vocab.set_section('en_words', ['Qwen', 'Codex'], path=Path({str(self.pv_file)!r}))"
        )

        child_proc = [None]

        def _parent_updater(data):
            # While parent holds cross-process lock inside update(), launch independent child process
            # that attempts to update en_words concurrently.
            child_proc[0] = subprocess.Popen([sys.executable, '-X', 'utf8', '-c', child_code])
            time.sleep(0.25)  # Give child plenty of time to contend on the lock
            data['counts']['模型'] = 7

        personal_vocab.update(_parent_updater, path=self.pv_file)
        rc = child_proc[0].wait(timeout=10.0)
        self.assertEqual(rc, 0)

        final = personal_vocab.load(path=self.pv_file, auto_migrate=False)
        self.assertEqual(final['counts'].get('模型'), 7)
        self.assertEqual(final['en_words'], ['Qwen', 'Codex'])

    def test_clear_all_removes_unified_legacy_and_backup_archive(self):
        (self.root / 'phrase_counts.json').write_text('{"模型":2}', encoding='utf8')
        personal_vocab.migrate_legacy(path=self.pv_file, remove_legacy=False, archive_legacy=True, strict=True)
        backup_file = self.root / 'legacy_vocab_backup' / 'phrase_counts.json'
        self.assertTrue(self.pv_file.exists())
        self.assertTrue(backup_file.exists())

        personal_vocab.clear_all(path=self.pv_file)
        self.assertFalse(self.pv_file.exists())
        self.assertFalse(backup_file.exists())
        self.assertFalse((self.root / 'legacy_vocab_backup').exists())

    def test_normal_write_preserves_corrupt_target_bytes(self):
        corrupt_raw = '{"counts":{"demo":4},'
        self.pv_file.write_text(corrupt_raw, encoding='utf8')
        with self.assertRaises(ValueError):
            personal_vocab.set_section('en_words', ['Test'], path=self.pv_file)
        with self.assertRaises(ValueError):
            personal_vocab.save(personal_vocab._empty_store(), path=self.pv_file)
        # Corrupt target must remain byte-for-byte untouched
        self.assertEqual(self.pv_file.read_text(encoding='utf8'), corrupt_raw)

    def test_normal_write_fails_closed_on_corrupt_legacy_and_recovers_after_repair(self):
        bad_legacy = self.root / 'phrase_counts.json'
        bad_legacy.write_text('{"demo":', encoding='utf8')
        with self.assertRaises(ValueError):
            personal_vocab.set_section('en_words', ['Test'], path=self.pv_file)
        # Must NOT create new personal_vocab.json that would shadow the legacy file
        self.assertFalse(self.pv_file.exists())
        self.assertTrue(bad_legacy.exists())

        # After user/admin repairs the legacy file, retry succeeds and recovers counts
        bad_legacy.write_text('{"demo":4}', encoding='utf8')
        personal_vocab.set_section('en_words', ['Test'], path=self.pv_file)
        data = personal_vocab.load(path=self.pv_file, auto_migrate=False)
        self.assertEqual(data['counts'], {'demo': 4})
        self.assertEqual(data['en_words'], ['Test'])

    def test_normal_write_rejects_wrong_section_type_and_transient_read_error(self):
        # Valid JSON, wrong section type ('counts' is a list instead of dict)
        wrong_type_raw = '{"version":1,"counts":[1,2,3]}'
        self.pv_file.write_text(wrong_type_raw, encoding='utf8')
        with self.assertRaises(ValueError):
            personal_vocab.set_section('en_words', ['Test'], path=self.pv_file)
        self.assertEqual(self.pv_file.read_text(encoding='utf8'), wrong_type_raw)

        # Transient OSError during read on valid target must preserve target intact
        valid_raw = json.dumps(personal_vocab._empty_store())
        self.pv_file.write_text(valid_raw, encoding='utf8')
        with mock.patch.object(Path, 'read_text', side_effect=OSError('transient read error')):
            with self.assertRaises(OSError):
                personal_vocab.set_section('en_words', ['Test'], path=self.pv_file)
        self.assertEqual(self.pv_file.read_text(encoding='utf8'), valid_raw)

    def test_setup_ps1_manifest_supports_isolated_import(self):
        ps1 = (ROOT / 'setup.ps1').read_text(encoding='utf8')
        m = re.search(r'\$pyFiles\s*=\s*@\(([^)]+)\)', ps1)
        self.assertIsNotNone(m, 'setup.ps1 missing $pyFiles manifest')
        files = re.findall(r'"([^"]+)"', m.group(1))
        self.assertIn('personal_vocab.py', files)

        src = ROOT / 'suixie-ime' / 'python' / 'input_methods' / 'suixie'
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / 'input_methods' / 'suixie'
            dst.mkdir(parents=True)
            (Path(td) / 'input_methods' / '__init__.py').write_text('', encoding='utf8')
            for f in files:
                p = src / f
                self.assertTrue(p.exists(), f'Manifest entry missing in repo: {f}')
                shutil.copy2(p, dst / f)

            # Run an isolated child interpreter whose sys.path has ONLY td (no source repo!)
            probe = (
                "import sys, types; from pathlib import Path; "
                f"td = {td!r}; "
                "ts = types.ModuleType('textService'); ts.TextService = object; sys.modules['textService'] = ts; "
                "kc = types.ModuleType('keycodes'); "
                "[setattr(kc, n, 0) for n in ('VK_CONTROL','VK_MENU','VK_CAPITAL','VK_SHIFT','VK_TAB','VK_BACK','VK_ESCAPE','VK_UP','VK_DOWN','VK_SPACE','VK_RETURN')]; "
                "sys.modules['keycodes'] = kc; "
                "sys.path = [td] + [p for p in sys.path if 'suixie-ime' not in p.lower() and 'tests' not in p.lower()]; "
                "from input_methods.suixie import personal_vocab, habits, user_words, en_dict, shadow_eval, ime; "
                "assert Path(personal_vocab.__file__).resolve().parent == (Path(td)/'input_methods'/'suixie').resolve(); "
                "assert Path(ime.__file__).resolve().parent == (Path(td)/'input_methods'/'suixie').resolve(); "
                "print('OK')"
            )
            res = subprocess.run([sys.executable, '-X', 'utf8', '-c', probe], capture_output=True, text=True, timeout=15)
            self.assertEqual(res.returncode, 0, f'Isolated import failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}')
            self.assertIn('OK', res.stdout)


if __name__ == '__main__':
    unittest.main()
