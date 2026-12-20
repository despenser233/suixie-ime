"""Isolated real key-entry tests for 20:33 3-tier pick rates & undo symmetry."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(r'E:\AI\local')
PLUGIN_ROOT = ROOT / 'suixie-ime' / 'python'
sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(ROOT))

from input_methods.suixie import ime as ime_mod, shadow_eval, idle_ranker, personal_vocab, habits, user_words


class _FakeKeyEvent:
    def __init__(self, key_code, char_code=0, shift=False, ctrl=False, alt=False):
        self.keyCode = key_code
        self.charCode = char_code
        self._shift = shift
        self._ctrl = ctrl
        self._alt = alt

    def isKeyDown(self, vk):
        if vk == ime_mod.VK_SHIFT:
            return self._shift
        if vk == ime_mod.VK_CONTROL:
            return self._ctrl
        if vk == ime_mod.VK_MENU:
            return self._alt
        return False

    def isKeyToggled(self, vk):
        return False


class TestTierKeyEntry(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Path(self._tmp.name)
        self._old_pv = (personal_vocab.ROOT, personal_vocab.FILE)
        self._old_h = (habits.FILE, habits.CODE_FILE)
        self._old_uw = user_words.FILE
        personal_vocab.ROOT = self.t
        personal_vocab.FILE = self.t / 'personal_vocab.json'
        habits.FILE = self.t / 'counts.json'
        habits.CODE_FILE = self.t / 'code_prefs.json'
        user_words.FILE = self.t / 'uw.json'

        self.svc = ime_mod.SuixieTextService(object())
        self.svc.keyboardOpen = True
        self.svc.options = {'ai': 0, 'learning': 1, 'mlp_rerank': 0, 'count': 8, 'context': 128}
        self.svc._shadow = shadow_eval.ShadowEvaluator(
            stats_path=self.t / 's.json', events_path=self.t / 'e.jsonl',
            weights_path=self.t / 'w.json', eval_benchmarks=False,
        )
        self.svc._shadow.set_enabled(True)
        # Never spawn the background idle worker thread during deterministic assertions.
        self.trainer = idle_ranker.IdleTrainer(self.t / 'w.json', shadow_eval.FEATURE_SCHEMA, delay=999.0)
        self.trainer.thread = object()
        self.svc._shadow.online = self.trainer
        self.committed = []
        self.svc.setCommitString = lambda s: self.committed.append(s)

    def tearDown(self):
        personal_vocab.ROOT, personal_vocab.FILE = self._old_pv
        habits.FILE, habits.CODE_FILE = self._old_h
        user_words.FILE = self._old_uw
        self._tmp.cleanup()

    def _stage_page(self, words, page_idx=0, code='ab', u_cands=None):
        """Stage a displayed candidate page mimicking ime.display()."""
        uc = list(words if u_cands is None else u_cands)
        self.svc.code = code
        self.svc.words = list(words)
        self.svc.rime_page = list(words)
        self.svc.show_list = list(words)
        class _FakeRime:
            def step(self, key, mode=2, psize=8, learn_on=False):
                if key == 'clear':
                    return '', '', []
                i = key - 49
                return (words[i] if 0 <= i < len(words) else ''), '', []
        self.svc.rime = _FakeRime()
        self.svc._cur_page_is_paged = page_idx > 0
        self.svc._disp_page_idx = page_idx
        self.svc._disp_cursor = 0
        self.svc.page_cursor = 0
        self.svc.composing = True
        self.svc.has_ai = False
        self.svc._shadow._comp_pages.append({
            'code': code, 'raw_code': code, 'parts': [code],
            'scenario': 'full_zh', 'ctx_tail': '',
            '_words': list(words),
            'is_paging': page_idx > 0,
            'bench_active': False, 'offline_active': True,
            'u_cands': uc, 'lin_top5': [], 'mlp_top5': list(words),
            'online_rows': [[0.0] * shadow_eval.RAW_FEAT_DIM for _ in uc],
        })

    def test_all_key_entry_tiers_and_rates(self):
        cases = [
            # (name, page_idx, key, char, words, exp_word, exp_rate, exp_delta)
            ('home_digit1', 0, ord('1'), ord('1'), ['甲', '乙'], '甲', 0.00005, 1),
            ('home_digit2', 0, ord('2'), ord('2'), ['甲', '乙'], '乙', 0.010, 1),
            ('page2_space', 1, ime_mod.VK_SPACE, 32, ['丙', '丁'], '丙', 0.015, 2),
            ('page2_digit1', 1, ord('1'), ord('1'), ['戊', '己'], '戊', 0.015, 2),
            ('back_home_space', 0, ime_mod.VK_SPACE, 32, ['庚', '辛'], '庚', 0.00005, 1),
        ]
        for name, pidx, vk, ch, words, exp_word, exp_rate, exp_delta in cases:
            with self.subTest(name=name):
                self.trainer.pending.clear()
                self.svc.memory.clear()
                self.svc._last_commit_op = None
                self.svc._pending_disk_commit = None
                self._stage_page(words, page_idx=pidx, code='ab')
                self.svc.onKeyDown(_FakeKeyEvent(vk, ch))
                self.assertEqual(self.committed[-1], exp_word)
                self.assertEqual(len(self.trainer.pending), 1)
                ev_id, valid, rows, target_idx, rate = self.trainer.pending[-1]
                self.assertTrue(valid)
                self.assertEqual(target_idx, words.index(exp_word))
                self.assertAlmostEqual(rate, exp_rate, places=9)
                self.assertEqual(self.svc.memory.entries[('ab', exp_word)][0], exp_delta)

    def test_paged_missing_target_skipped(self):
        self.trainer.pending.clear()
        self._stage_page(['丙', '丁'], page_idx=1, code='hai', u_cands=['甲', '乙'])
        self.svc.onKeyDown(_FakeKeyEvent(ord('1'), ord('1')))
        self.assertEqual(self.committed[-1], '丙')
        self.assertEqual(len(self.trainer.pending), 0)

    def test_backspace_undo_and_replace_single_deduct(self):
        self.trainer.pending.clear()
        self.svc.memory.clear()
        # 1. Pick paged word '丙' (delta=2, rate=0.015)
        self._stage_page(['丙', '丁'], page_idx=1, code='ab')
        self.svc.onKeyDown(_FakeKeyEvent(ord('1'), ord('1')))
        self.assertEqual(self.svc.memory.entries[('ab', '丙')][0], 2)
        self.assertEqual(len(self.trainer.pending), 1)
        # 2. Backspace once (1 char word -> triggers whole-word undo via filterKeyDown with delta=2!)
        self.svc.filterKeyDown(_FakeKeyEvent(ime_mod.VK_BACK, 8))
        self.assertNotIn(('ab', '丙'), self.svc.memory.entries)
        self.assertTrue(self.svc._last_commit_op['mem_undone'])
        # 3. Retype & pick '丁' on home page digit 2 (rate=0.010, delta=1)
        self._stage_page(['甲', '丁'], page_idx=0, code='ab')
        self.svc.onKeyDown(_FakeKeyEvent(ord('2'), ord('2')))
        self.assertEqual(len(self.trainer.pending), 2)
        self.assertFalse(self.trainer.pending[0][1], 'old event must be invalidated on replace')
        self.assertTrue(self.trainer.pending[1][1])
        self.assertAlmostEqual(self.trainer.pending[1][4], 0.010, places=9)
        self.assertNotIn(('ab', '丙'), self.svc.memory.entries)
        self.assertEqual(self.svc.memory.entries[('ab', '丁')][0], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
