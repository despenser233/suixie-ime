import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(r'E:\AI\local\suixie-ime\python')
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from input_methods.suixie.growing_page import GrowingPage


class TestGrowingPageB(unittest.TestCase):
    def test_4syl_reserves_slot3_for_depth3_full_cover(self):
        base = ['会只要你', '会在一年', '会展业', '回转窑', '会占用', '会在意', '会怎样', '会']
        gp = GrowingPage(base, ['hui', 'z', 'y', 'n'], '为什么', limit=8)
        self.assertEqual(gp.snapshot[0], ['会只要你'])

        # Depth 2 with more paths: keeps slot 1 fixed, appends <=1 AI word, defers base fill.
        gp.append(2, {
            'beam': [('会这样', [1, 2], -8.0)],
            'words': [
                {'text': '会在一年', 'consumed_len': 6, 'depth': 2, 'score': -15.2, 'full_cover': True},
                {'text': '会这样', 'consumed_len': 5, 'depth': 2, 'score': -8.0, 'full_cover': False},
            ],
        })
        self.assertEqual(gp.snapshot[0], ['会只要你', '会在一年'])
        self.assertFalse(gp.done.is_set())

        # Depth 3 arrives: same-length full_cover words land at slots 3 & 4 without shifting 1 or 2.
        gp.append(3, {
            'beam': [],
            'words': [
                {'text': '会这样', 'consumed_len': 5, 'depth': 3, 'score': -8.0, 'full_cover': False},
                {'text': '会怎样呢', 'consumed_len': 6, 'depth': 3, 'score': -14.5, 'full_cover': True},
                {'text': '会这样呢', 'consumed_len': 6, 'depth': 3, 'score': -12.1, 'full_cover': True},
            ],
        })
        rows = gp.snapshot[0]
        self.assertEqual(rows[:4], ['会只要你', '会在一年', '会这样呢', '会怎样呢'])
        self.assertEqual(len(rows), 8)
        self.assertTrue(gp.done.is_set())

    def test_4syl_empty_beam_backfills_immediately(self):
        base = ['香肠狗', '想吃瓜', '想查', '相册', '乡村']
        gp = GrowingPage(base, ['xiang', 'c', 'h', 'g'], '我今天', limit=5)
        gp.append(2, {'beam': [], 'words': [{'text': '想吃火锅', 'consumed_len': 8, 'depth': 2, 'score': -10.0, 'full_cover': True}]})
        self.assertEqual(gp.snapshot[0], ['香肠狗', '想吃火锅', '想吃瓜', '想查', '相册'])
        self.assertTrue(gp.done.is_set())

    def test_stop_prevents_stale_append(self):
        base = ['a', 'b', 'c', 'd']
        gp = GrowingPage(base, ['hui', 'z', 'y', 'n'], '为什么', limit=4)
        gp.stop()
        gp.append(2, {'beam': [('x', [1], -1.0)], 'words': [{'text': '新词', 'consumed_len': 4, 'depth': 2}]})
        self.assertEqual(gp.snapshot[0], ['a'])


if __name__ == '__main__':
    unittest.main()
