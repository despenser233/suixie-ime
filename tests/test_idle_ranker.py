import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'suixie-ime' / 'python'))
from input_methods.suixie import shadow_eval as se, rerank
from input_methods.suixie.idle_ranker import IdleTrainer, step


class TestIdle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / 'ranker_weights.json'
        dim = se.RAW_FEAT_DIM
        self.model = dict(version=2, feature_schema=se.FEATURE_SCHEMA, dim=dim, hidden=24,
                          linear_w=[0]*dim, mlp_W1=[[0.015625]*24 for _ in range(dim)],
                          mlp_b1=[0]*24, mlp_w2=[0.125]*24, mlp_b2=0)
        self.path.write_text(json.dumps(self.model))
        self.ev = se.ShadowEvaluator(stats_path=root / 'stats.json')
        self.online = IdleTrainer(self.path, se.FEATURE_SCHEMA, factory=se.OfflineRankerBundle)
        self.ev.online = self.online
        self.ev.set_enabled(True)

    def page(self, index, undo=False):
        words = ['项目', '厦门', '小明']
        self.ev.record_page('xm', words, [['项目', 0.25]], words, False, '今天',
                            rerank.PersonalMemory(), 1000.)
        self.ev.record_commit(words[index], index, 'xm', False, is_undo=undo)

    def test_idle(self):
        self.page(0)
        self.page(1, True)
        for _ in range(15):
            self.online.activity()
            time.sleep(.1)
        self.assertEqual(self.online.revision, 0)
        start = time.monotonic()
        self.online.activity()
        self.assertEqual(self.online.delay, 4.0)
        while not self.online.revision and time.monotonic()-start < self.online.delay + 2:
            time.sleep(.005)
        elapsed = time.monotonic()-start
        print('idle seconds', elapsed)
        self.assertGreaterEqual(elapsed, self.online.delay)
        self.assertEqual(self.online.revision, 1)
        self.assertIsNone(self.online.error)
        self.assertTrue(self.online.ready.loaded)
        result = json.loads(self.path.read_text())
        self.assertEqual(result['online_pages'], 1)
        self.assertEqual(result['online_precision'], 'fp32')
        self.assertNotEqual(result['mlp_W1'], self.model['mlp_W1'])
        self.assertNotIn('项目', self.path.read_text())

    def test_wrong_feature_width_does_not_write(self):
        rows = [[0.0] * (se.RAW_FEAT_DIM - 1)] * 2
        self.online.pending.append(['event', True, rows, 0, 0.001])
        self.online.batch()
        self.assertFalse(self.online.pending)
        self.assertEqual(self.online.revision, 0)
        self.assertEqual(json.loads(self.path.read_text()), self.model)

    def test_score_cache_tracks_features_and_weight_reload(self):
        ranker = se.OfflineRankerBundle(self.path)
        self.assertTrue(ranker.maybe_reload())
        row = [0.0] * se.RAW_FEAT_DIM
        self.assertEqual(ranker.score_mlp([row]), [0.0])
        row[-1] = 1.0
        score = ranker.score_mlp([row])[0]
        self.assertGreater(score, 0.0)
        self.assertEqual(ranker.score_mlp([row[:], row]), [score, score])
        self.model['mlp_b2'] = 1.0
        self.path.write_text(json.dumps(self.model))
        ranker.mtime_ns = 0
        self.assertTrue(ranker.maybe_reload())
        self.assertAlmostEqual(ranker.score_mlp([row])[0], score + 1.0)
        ranker.clear_loaded()
        self.assertIsNone(ranker.score_mlp([row]))

    def test_cancel(self):
        self.page(1)
        self.ev.set_enabled(False)
        self.assertFalse(self.online.pending)
        self.assertEqual(json.loads(self.path.read_text()), self.model)

    def test_fp32(self):
        ranker = se.OfflineRankerBundle(self.path)
        self.assertTrue(ranker.maybe_reload())
        for a in (ranker.linear_w, ranker.mlp_W1, ranker.mlp_b1, ranker.mlp_w2, ranker.mlp_b2):
            self.assertEqual(a.dtype.name, 'float32')
        rows = [[0.] * se.RAW_FEAT_DIM, [0.] * (se.RAW_FEAT_DIM - 1) + [0.0009]]
        step(self.model, rows, 1, 0.001)
        self.assertGreater(self.model['mlp_W1'][-1][0], 0.015625)
        self.assertEqual(self.model['mlp_W1'][0][0], 0.015625)


if __name__ == '__main__':
    unittest.main()
