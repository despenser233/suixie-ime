import unittest
import numpy as np

import initial_index


def _make_index():
    idx = initial_index.InitialIndex.__new__(initial_index.InitialIndex)
    idx._phrase_codes = {}
    idx.loaded_from_cache = False
    idx.syllables = {'zhi', 'zhe', 'zui', 'hou', 'yi', 'chi', 'ce', 'hua', 'shi', 'sui', 'gao', 'xing', 'xin', 'ha', 'he'}
    idx.readings = {
        '只': [('zhi',)],
        '这': [('zhe',)],
        '最': [('zui',)],
        '后': [('hou',)],
        '一': [('yi',)],
        '之': [('zhi',)],
        '吃': [('chi',)],
        '策': [('ce',)],
        '划': [('hua',)],
        '是': [('shi',)],
        '随': [('sui',)],
        '高': [('gao',)],
        '兴': [('xing',)],
        '新': [('xin',)],
        '哈': [('ha',)],
        '和': [('he',)],
        '最后': [('zui', 'hou')],
        '之后': [('zhi', 'hou')],
        '最后一': [('zui', 'hou', 'yi')],
        '策划': [('ce', 'hua')],
        '策划一': [('ce', 'hua', 'yi')],
        '随后': [('sui', 'hou')],
        '随后一': [('sui', 'hou', 'yi')],
        '高兴': [('gao', 'xing')],
        '高兴新': [('gao', 'xing', 'xin')],
    }
    idx.words = {
        0: '只',
        1: '这',
        2: '最后',
        3: '之后',
        4: '最后一',
        5: '吃',
        6: '策划',
        7: '策划一',
        8: '是',
        9: '随后',
        10: '随后一',
        11: '高兴',
        12: '高兴新',
    }
    full = []
    abbr = []
    groups = {}
    for tid, w in idx.words.items():
        for syls in idx.readings[w]:
            groups.setdefault(syls[0][0], set()).add(tid)
            full.append((''.join(syls), tid))
            abbr.append((''.join(s[0] for s in syls), tid))
    idx.full = sorted(set(full))
    idx.abbreviated = sorted(set(abbr))
    idx.groups = {k: np.array(sorted(v), dtype=np.int32) for k, v in groups.items()}
    return idx


class TestDigraphInitialIndex(unittest.TestCase):
    def setUp(self):
        self.idx = _make_index()
        self.weights = np.ones(len(self.idx.words), dtype=np.float32)
        self.total = float(self.weights.sum())

    def _words(self, code, mode=2, count=10, weights=None):
        w = self.weights if weights is None else weights
        return [word for word, _ in self.idx.spelling(code, w, float(w.sum()), count, mode=mode)]

    def test_zh_rejects_long_abbr_prefix_and_keeps_valid(self):
        # Give 最/后/一 huge weight so it would easily win top-1 if eligible.
        w = self.weights.copy()
        w[4] = 100.0
        got = self._words('zh', mode=2, count=2, weights=w)
        self.assertNotIn('最后一', got)
        all_zh = set(self._words('zh', mode=2, count=10, weights=w))
        self.assertNotIn('最后一', all_zh)
        self.assertTrue({'只', '这', '最后', '之后'}.issubset(all_zh))

        self.assertFalse(self.idx.phrase_matches('最后一', 'zh', mode=2))
        self.assertTrue(self.idx.phrase_matches('最后', 'zh', mode=2))
        self.assertTrue(self.idx.phrase_matches('之后', 'zh', mode=2))
        self.assertTrue(self.idx.phrase_matches('只', 'zh', mode=2))
        self.assertTrue(self.idx.phrase_matches('这', 'zh', mode=2))

        # zhy still recalls 最后一 in both paths.
        self.assertIn('最后一', self._words('zhy', mode=2, count=5, weights=w))
        self.assertTrue(self.idx.phrase_matches('最后一', 'zhy', mode=2))

    def test_zh_mode0_disables_abbr(self):
        all_zh = set(self._words('zh', mode=0, count=10))
        self.assertEqual(all_zh, {'只', '这', '之后'})
        self.assertFalse(self.idx.phrase_matches('最后', 'zh', mode=0))
        self.assertFalse(self.idx.phrase_matches('最后一', 'zh', mode=0))
        self.assertTrue(self.idx.phrase_matches('只', 'zh', mode=0))

    def test_ch_and_sh_same_rule(self):
        all_ch = set(self._words('ch', mode=2, count=10))
        self.assertTrue({'吃', '策划'}.issubset(all_ch))
        self.assertNotIn('策划一', all_ch)
        self.assertTrue(self.idx.phrase_matches('策划', 'ch', mode=2))
        self.assertFalse(self.idx.phrase_matches('策划一', 'ch', mode=2))
        self.assertIn('策划一', self._words('chy', mode=2, count=5))

        all_sh = set(self._words('sh', mode=2, count=10))
        self.assertTrue({'是', '随后'}.issubset(all_sh))
        self.assertNotIn('随后一', all_sh)
        self.assertTrue(self.idx.phrase_matches('随后', 'sh', mode=2))
        self.assertFalse(self.idx.phrase_matches('随后一', 'sh', mode=2))
        self.assertIn('随后一', self._words('shy', mode=2, count=5))

    def test_ordinary_abbr_and_full_pinyin_unchanged(self):
        all_gx = set(self._words('gx', mode=2, count=10))
        self.assertEqual(all_gx, {'高兴', '高兴新'})
        self.assertTrue(self.idx.phrase_matches('高兴新', 'gx', mode=2))
        self.assertEqual(set(self._words('zhi', mode=2, count=10)), {'只', '之后'})


if __name__ == '__main__':
    unittest.main()
