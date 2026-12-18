"""Pure-Python tests for the CPU bigram scorer and the stitch stage helpers."""
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / 'suixie-ime' / 'python'),
           str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from input_methods.suixie.word_bigram import WordBigramModel
import bench_cpu_bigram as bcb


class TestWordBigram(unittest.TestCase):
    def test_from_tokenized_uses_real_adjacency_and_breaks_on_non_zh(self):
        model = WordBigramModel.from_tokenized([
            ['我们', '今天', '去', '公园'],
            ['我们', '今天', '很', '开心'],
            ['A', '我们', '今天'],
        ])
        self.assertEqual(model.pair_count('我们', '今天'), 3)
        self.assertEqual(model.pair_count('今天', '去'), 1)
        self.assertEqual(model.pair_count('A', '我们'), 0)
        self.assertEqual(model.context_count('我们'), 3)
        self.assertEqual(model.unigram['今天'], 3)

    def test_unseen_pair_falls_back_to_word_frequency(self):
        model = WordBigramModel(unigram={'我们': 2, '今天': 2, '天气': 1},
                                bigram={('我们', '今天'): 2},
                                alpha=8.0, scale=0.25)
        # Observed adjacent pair: conditional probability beats the unigram prior.
        self.assertTrue(model.has_evidence('我们', '今天'))
        self.assertGreater(model.bonus('我们', '今天'), 0.0)
        # Sparse/unseen pair: no bonus, so the caller keeps its word-frequency score.
        self.assertEqual(model.bonus('今天', '天气'), 0.0)
        self.assertEqual(model.bonus('', '今天'), 0.0)
        # Unknown context also backs off exactly to the unigram distribution.
        self.assertAlmostEqual(model.conditional_logp('不存在', '今天'),
                               model.unigram_logp('今天'))
        self.assertEqual(model.bonus('不存在', '今天'), 0.0)

    def test_conditional_probability_interpolates_with_unigram(self):
        model = WordBigramModel(unigram={'我们': 2, '今天': 2},
                                bigram={('我们', '今天'): 1}, alpha=8.0)
        uni = model.unigram_prob('今天')
        ctx = model.context_count('我们')
        expected = (1 + 8.0 * uni) / (ctx + 8.0)
        self.assertAlmostEqual(model.conditional_prob('我们', '今天'), expected)
        self.assertGreaterEqual(model.conditional_prob('我们', '今天'), 0.0)
        self.assertAlmostEqual(model.conditional_prob('', '今天'), uni)

    def test_scale_only_affects_bonus(self):
        a = WordBigramModel(unigram={'我们': 2, '今天': 2},
                            bigram={('我们', '今天'): 2}, scale=0.25)
        b = WordBigramModel(unigram={'我们': 2, '今天': 2},
                            bigram={('我们', '今天'): 2}, scale=0.5)
        self.assertAlmostEqual(a.conditional_logp('我们', '今天'),
                               b.conditional_logp('我们', '今天'))
        self.assertAlmostEqual(b.bonus('我们', '今天'), 2.0 * a.bonus('我们', '今天'))


class TestStitchHelpers(unittest.TestCase):
    def test_word_match_lengths_full_abbr_mixed(self):
        wr = {'觉得': [(('jue', 'de'), 10)]}
        cr = {'觉': [(('jue',), 10)], '得': [(('de',), 10)]}
        self.assertEqual(bcb.word_match_lengths('觉得', 'juede', wr, cr), {4, 5})
        self.assertEqual(bcb.word_match_lengths('觉得', 'jd', wr, cr), {2})
        # Full pinyin in the first syllable + initial in the rest (mixed).
        self.assertEqual(bcb.word_match_lengths('觉得', 'jued', wr, cr), {4})
        self.assertEqual(bcb.word_match_lengths('觉得', 'jue', wr, cr), set())

    def test_char_fallback_reading(self):
        cr = {'觉': [('jue', 10)], '得': [('de', 10), ('dei', 10)]}
        self.assertIn(4, bcb._char_match_lengths('觉得', 'juede', cr))
        self.assertIn(2, bcb._char_match_lengths('觉得', 'jd', cr))

    def test_can_compose_target_with_readings(self):
        wr = {'觉得': [(('jue', 'de'), 10)], '这个': [(('zhe', 'ge'), 10)]}
        cr = {'觉': [('jue', 10)], '得': [('de', 10)],
              '这': [('zhe', 10)], '个': [('ge', 10)]}
        self.assertTrue(bcb.can_compose_target('觉得这个', 'juedezhege', wr, cr))
        self.assertTrue(bcb.can_compose_target('觉得这个', 'jdzg', wr, cr))
        self.assertFalse(bcb.can_compose_target('觉得这个', 'xxyy', wr, cr))
        # Single-character fallback still composes.
        self.assertTrue(bcb.can_compose_target('觉得这个', 'jdzg', {}, cr))


if __name__ == '__main__':
    unittest.main()
