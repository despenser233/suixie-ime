import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import train_ranker as trainer


class IncrementalTest(unittest.TestCase):
    def test_resume_and_skip(self):
        page = np.eye(2, trainer.DIM, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder, patch.object(
            trainer, '_sentences', side_effect=[['a'], ['a', 'b'], ['b', 'a'], ['a', 'b']]
        ), patch.object(trainer, '_extract_training_samples',
                        return_value=([(page, 0)], 1, [0])) as extract:
            out = Path(folder) / 'weights.json'
            trainer.update_ranker(out)
            first = json.loads(out.read_text())
            trainer.update_ranker(out)
            extract.assert_called_with(max_steps=0, lines=['b'], save_cache=False)
            second = json.loads(out.read_text())
            self.assertEqual(second['n_samples'], 2)
            self.assertNotEqual(first['mlp_W1'], second['mlp_W1'])
            trainer.update_ranker(out)
            self.assertEqual(extract.call_count, 2)
            self.assertEqual(second, json.loads(out.read_text()))
            trainer.update_ranker(out, full=True)
            extract.assert_called_with(max_steps=2000, lines=['a', 'b'], save_cache=True)
