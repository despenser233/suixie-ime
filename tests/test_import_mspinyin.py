"""Unit and Rime integration tests for Microsoft Pinyin vocabulary importer."""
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
import import_mspinyin
from input_methods.suixie import rime_engine


def _make_fake_ih(words):
    header = b'\x55\xaa\x88\x80\x02\x00\x60\x00' + b'\x00' * (0x1000 - 8)
    body = b''.join((w + '\x00').encode('utf-16le') + b'\x01\x00\x00\x00' for w in words)
    return header + body


def _make_adjacent_null_ih(words):
    header = b'\x55\xaa\x88\x80\x02\x00\x60\x00' + b'\x00' * (0x1000 - 8)
    body = ('\x00'.join(words) + '\x00').encode('utf-16le')
    return header + body


class TestImportMsPinyin(unittest.TestCase):
    def test_extract_filters_sensitive_and_validates_magic(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bad = d / 'ChsPinyinUDL.dat'
            bad.write_bytes(b'\x55\xaa\x88\x81' + b'\x00' * 0x1020)
            with self.assertRaises(ValueError):
                import_mspinyin.extract_from_ih(bad)

            good = d / 'ChsPinyinIH.dat'
            good.write_bytes(_make_fake_ih(['随写专词', '银行卡', '支付密码', '人工智能', '随写专词']))
            extracted = import_mspinyin.extract_from_ih(good)
            self.assertEqual(extracted, ['随写专词', '人工智能'])

    def test_extract_adjacent_single_null_words(self):
        with tempfile.TemporaryDirectory() as td:
            ih = Path(td) / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_adjacent_null_ih(['人工智能', '输入法', '随写专词']))
            extracted = import_mspinyin.extract_from_ih(ih)
            self.assertEqual(extracted, ['人工智能', '输入法', '随写专词'])

    def test_import_defaults_no_freq_seed_and_separate_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ih = d / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_fake_ih(['随写专词', '人工智能', '输入法']))
            rime_dir = d / 'rime_user'
            rime_dir.mkdir()
            manual_cp = rime_dir / 'custom_phrase.txt'
            manual_cp.write_text('# manual comment\n手工词\tshougongci\t10\n', encoding='utf8')
            habits_file = d / 'phrase_counts.json'

            # Dry run writes nothing; default seed_freq=False does not seed habits.
            prev = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=True
            )
            self.assertEqual(prev['oov_added'], 1)
            self.assertEqual(prev['in_dict_total'], 2)
            self.assertEqual(prev['freq_seeded'], 0)
            self.assertFalse((rime_dir / 'mspinyin_import.txt').exists())
            self.assertFalse(habits_file.exists())

            # Real import writes OOV to mspinyin_import.txt, preserves custom_phrase.txt untouched.
            res1 = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=False
            )
            self.assertEqual(res1['oov_added'], 1)
            self.assertEqual(res1['freq_seeded'], 0)
            imp = (rime_dir / 'mspinyin_import.txt').read_text(encoding='utf8')
            self.assertIn('随写专词\tsuixiezhuanci\t1', imp)
            self.assertEqual(manual_cp.read_text(encoding='utf8'), '# manual comment\n手工词\tshougongci\t10\n')
            self.assertFalse(habits_file.exists())

            # Re-importing is idempotent.
            res2 = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=False
            )
            self.assertEqual(res2['oov_added'], 0)
            self.assertEqual(res2['freq_seeded'], 0)

    def test_freq_seed_cap_not_breached_on_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            txt = d / 'words.txt'
            txt.write_text('人工智能\n输入法\n中国\n', encoding='utf8')
            rime_dir = d / 'rime_user'
            habits_file = d / 'phrase_counts.json'

            seeded = []
            for _ in range(3):
                res = import_mspinyin.import_ms_pinyin(
                    text_paths=[txt], rime_user_dir=rime_dir, habits_file=habits_file,
                    seed_freq=True, max_freq_seed=1, dry_run=False,
                )
                seeded.append(res['freq_seeded'])
            self.assertEqual(seeded, [1, 0, 0])
            counts = json.loads(habits_file.read_text(encoding='utf8'))
            self.assertEqual(len(counts), 1)
            self.assertTrue(all(v == 2 for v in counts.values()))

    def test_fail_closed_on_corrupt_existing_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ih = d / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_fake_ih(['随写专词', '人工智能']))
            rime_dir = d / 'rime_user'
            rime_dir.mkdir()

            # Corrupt mspinyin_import.txt must raise ValueError and not be overwritten.
            imp_file = rime_dir / 'mspinyin_import.txt'
            corrupt_imp = 'broken line without tab\n'
            imp_file.write_text(corrupt_imp, encoding='utf8')
            with self.assertRaises(ValueError):
                import_mspinyin.import_ms_pinyin(ih_path=ih, rime_user_dir=rime_dir, dry_run=False)
            self.assertEqual(imp_file.read_text(encoding='utf8'), corrupt_imp)
            imp_file.unlink()

            # Corrupt phrase_counts.json must raise ValueError and not write mspinyin_import.txt or overwrite JSON.
            habits_file = d / 'phrase_counts.json'
            corrupt_json = '{bad json'
            habits_file.write_text(corrupt_json, encoding='utf8')
            with self.assertRaises(ValueError):
                import_mspinyin.import_ms_pinyin(
                    ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file,
                    seed_freq=True, dry_run=False,
                )
            self.assertFalse(imp_file.exists())
            self.assertEqual(habits_file.read_text(encoding='utf8'), corrupt_json)

            # Existing valid mspinyin_import.txt must also stay byte-identical if habits_file is corrupt.
            existing_imp = b'# existing\n\xe6\x97\xa7\xe8\xaf\x8d\tjiuci\t1\n'
            imp_file.write_bytes(existing_imp)
            with self.assertRaises(ValueError):
                import_mspinyin.import_ms_pinyin(
                    ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file,
                    seed_freq=True, dry_run=False,
                )
            self.assertEqual(imp_file.read_bytes(), existing_imp)
            self.assertEqual(habits_file.read_text(encoding='utf8'), corrupt_json)

    def test_rime_loads_mspinyin_import_without_overriding_top1(self):
        with tempfile.TemporaryDirectory() as td:
            rime_dir = Path(td) / 'rime_user'
            ih = Path(td) / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_fake_ih(['随写专词', '史捷']))
            import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, seed_freq=False, dry_run=False
            )
            eng = rime_engine.Engine(user_dir=rime_dir)
            try:
                words_oov = []
                for ch in 'suixiezhuanci':
                    _, _, words_oov = eng.step(ord(ch), mode=2, count=5, learning=True)
                self.assertIn('随写专词', words_oov)
            finally:
                eng.close()

            eng2 = rime_engine.Engine(user_dir=rime_dir)
            try:
                words_sj = []
                for ch in 'shijie':
                    _, _, words_sj = eng2.step(ord(ch), mode=2, count=5, learning=True)
                self.assertEqual(words_sj[0], '世界')
                self.assertIn('史捷', words_sj)
            finally:
                eng2.close()

    def test_collect_vocab_sections(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rime_dir = d / 'rime_user'
            rime_dir.mkdir()
            (rime_dir / 'mspinyin_import.txt').write_text('随写专词\tsuixiezhuanci\t1\n', encoding='utf8')
            (rime_dir / 'custom_phrase.txt').write_text('固定短语\tgudingduanyu\t2\n', encoding='utf8')
            hab = d / 'phrase_counts.json'
            sj_hash = import_mspinyin.habits.vocabulary()['世界']
            hab.write_text(json.dumps({'测试词': 5, sj_hash: 12}, ensure_ascii=False), encoding='utf8')
            cp = d / 'code_prefs.json'
            cp.write_text('{"ceshi\\t测试": 3}', encoding='utf8')
            mp = d / 'my_phrases.json'
            mp.write_text('{"自动词": 4}', encoding='utf8')
            cand = d / 'phrase_candidates.json'
            cand.write_text('{"候选词": 2}', encoding='utf8')
            en_u = d / 'user_en_words.txt'
            en_u.write_text('# comment\nQwen\nDeepSeek\n', encoding='utf8')

            secs = import_mspinyin.collect_vocab_sections(
                rime_user_dir=rime_dir,
                habits_file=hab,
                code_prefs_file=cp,
                my_phrases_file=mp,
                candidates_file=cand,
                en_user_file=en_u,
            )
            by_key = {s['key']: s for s in secs}
            self.assertEqual(by_key['imported']['count'], 1)
            self.assertEqual(by_key['imported']['lines'], ['随写专词\tsuixiezhuanci'])
            self.assertEqual(by_key['custom']['count'], 1)
            self.assertEqual(by_key['custom']['lines'], ['固定短语\tgudingduanyu\t2'])
            self.assertEqual(by_key['habits']['count'], 3)
            self.assertTrue(by_key['habits']['lines'][0].startswith('世界\t(12 次)'))
            self.assertIn('测试 [ceshi]\t(3 次)', by_key['habits']['lines'])
            self.assertEqual(by_key['auto_phrases']['count'], 2)
            self.assertEqual(by_key['en_user']['count'], 2)
            self.assertEqual(by_key['en_user']['lines'], ['Qwen', 'DeepSeek'])
            self.assertTrue(all(s['error'] is None for s in secs))


if __name__ == '__main__':
    unittest.main()
