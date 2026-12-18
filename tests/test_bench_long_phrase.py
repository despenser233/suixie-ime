"""Unit tests for tests/bench_long_phrase.py helpers (no model or Rime needed)."""
import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import bench_long_phrase as b


class TestLongPhraseBench(unittest.TestCase):
    def test_self_test(self):
        self.assertEqual(b.self_test(), 0)

    def test_extraction_skips_short_context_span(self):
        # The first 3-word run has an empty context; extraction must keep
        # scanning and take the later span whose context is >= 2 chars.
        vocab = {'我们', '大家', '都', '觉得', '这个', '问题', '可以', '解决'}
        sents = ['我们大家都觉得这个问题可以解决']
        got = b.extract_phrases_from_sents(sents, vocab)
        self.assertTrue(got)
        _sidx, k, ctx, phrase, seg = got[0]
        self.assertEqual(k, 3)
        self.assertEqual(ctx, '我们')
        self.assertEqual(phrase, '大家都觉得')
        self.assertEqual(seg, ['大家', '都', '觉得'])

    def test_phrase_code_modes(self):
        wr = {'我': [(('wo',), 10)], '觉得': [(('jue', 'de'), 10)],
              '这个': [(('zhe', 'ge'), 10)], '问题': [(('wen', 'ti'), 10)]}
        cr = {c: [(syl[0][0], 10)] for c, syl in wr.items()}
        codes = b.make_phrase_codes(['我', '觉得', '这个', '问题'], wr, cr)
        self.assertEqual(codes['full'], 'wojuedezhegewenti')
        self.assertEqual(codes['abbr'], 'wjdzgwt')
        self.assertEqual(codes['mix_first'], 'wojdzgwt')
        self.assertEqual(codes['mix_mid'], 'wjdzhegwt')
        self.assertEqual(codes['mix_last'], 'wjdzgwti')

    def test_mem_alt_matches_changed_spelling_only_with_reading(self):
        wr = {'觉得': [(('jue', 'de'), 10)], '解决': [(('jie', 'jue'), 10)]}
        cr = {'觉': [(('jue',), 10)], '得': [(('de',), 10)],
              '解': [(('jie',), 10)], '决': [(('jue',), 10)]}
        hist = {'觉得': 2, '解决': 1}
        self.assertEqual(b.mem_alt_candidates('jd', hist, wr, cr), ['觉得'])
        self.assertEqual(b.mem_alt_candidates('jj', hist, wr, cr), [])

    def test_sample_digest_is_order_sensitive(self):
        recs = [
            {'group': 'phrase', 'mode': 'full', 'code': 'a', 'ctx': 'x', 'target': '甲乙'},
            {'group': 'short', 'mode': 'abbr', 'code': 'b', 'ctx': 'y', 'target': '丙丁'},
        ]
        self.assertNotEqual(b.sample_digest(recs), b.sample_digest(list(reversed(recs))))


if __name__ == '__main__':
    unittest.main()
