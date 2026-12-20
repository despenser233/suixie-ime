"""In-memory chronological replay checks, without PIME or user files."""
import unittest
from unittest.mock import patch

import retrain_mlp_from_events as training


class ReplayTest(unittest.TestCase):
    def test_miss_then_recall_then_correction(self):
        class Memory:
            def __init__(self):
                self.counts = {}

            def record(self, code, word, ctx, ts, delta):
                self.counts[word] = self.counts.get(word, 0) + delta

            def unrecord(self, code, word, ctx, delta):
                self.counts[word] -= delta

        mem = Memory()
        events = [
            dict(code='hai', ctx='', ts=i, id=str(i), target=w, delta=d, replaces=r)
            for i, (w, d, r) in enumerate([
                ('氦', 2, None), ('氦', 2, None), ('海', 1, '1'), ('氦', 1, None)
            ])
        ]

        def page(api, state, ev, rm, ai):
            if state is None or not state.counts:
                return None
            return state.counts.copy()

        with patch.object(training, '_page', page):
            rows = training._replay(None, mem, events, {'hai': {}}, lambda ev: [])
        self.assertEqual([r[0]['id'] for r in rows], ['0', '2', '3'])
        self.assertEqual([r[2] for r in rows], [None, {'氦': 2}, {'氦': 2, '海': 1}])
        self.assertTrue(all(r[1] is None for r in rows))

    def test_misses_count_in_denominator(self):
        res = training._metrics({}, [({'is_eng': False}, None, None)])
        self.assertEqual((res['n'], res['zh_n'], res['recalled'], res['top1']), (1, 1, 0, 0))


if __name__ == '__main__':
    unittest.main()
