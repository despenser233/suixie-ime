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

    def test_import_oov_and_freq_seeding_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ih = d / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_fake_ih(['随写专词', '人工智能', '输入法']))
            rime_dir = d / 'rime_user'
            habits_file = d / 'phrase_counts.json'

            # Dry run writes nothing.
            prev = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=True
            )
            self.assertEqual(prev['oov_added'], 1)
            self.assertGreaterEqual(prev['freq_seeded'], 1)
            self.assertFalse((rime_dir / 'custom_phrase.txt').exists())
            self.assertFalse(habits_file.exists())

            # Real import writes OOV to custom_phrase.txt and seeds known freq to 2.
            res1 = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=False
            )
            self.assertEqual(res1['oov_added'], 1)
            cp = (rime_dir / 'custom_phrase.txt').read_text(encoding='utf8')
            self.assertIn('随写专词\tsuixiezhuanci\t1', cp)
            self.assertTrue(habits_file.exists())
            counts = json.loads(habits_file.read_text(encoding='utf8'))
            self.assertTrue(all(v == 2 for v in counts.values()))

            # Re-importing is idempotent (0 new OOV, 0 new freq seeded).
            res2 = import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, habits_file=habits_file, dry_run=False
            )
            self.assertEqual(res2['oov_added'], 0)
            self.assertEqual(res2['freq_seeded'], 0)

    def test_rime_loads_custom_phrase_file(self):
        with tempfile.TemporaryDirectory() as td:
            rime_dir = Path(td) / 'rime_user'
            ih = Path(td) / 'ChsPinyinIH.dat'
            ih.write_bytes(_make_fake_ih(['随写专词']))
            import_mspinyin.import_ms_pinyin(
                ih_path=ih, rime_user_dir=rime_dir, seed_freq=False, dry_run=False
            )
            eng = rime_engine.Engine(user_dir=rime_dir)
            try:
                words = []
                for ch in 'suixiezhuanci':
                    _, _, words = eng.step(ord(ch), mode=2, count=5, learning=True)
                self.assertIn('随写专词', words)
            finally:
                eng.close()


if __name__ == '__main__':
    unittest.main()
