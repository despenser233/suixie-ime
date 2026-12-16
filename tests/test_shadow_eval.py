"""Unit & privacy tests for shadow_eval.py and its zero-mutation integration in ime.py."""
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

from input_methods.suixie import rerank, shadow_eval


class TestShadowEvaluator(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.stats_path = Path(self._tmp.name) / 'shadow_stats.json'
        self.ev = shadow_eval.ShadowEvaluator(stats_path=self.stats_path)
        self.ev.set_enabled(True)
        self.mem = rerank.PersonalMemory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_privacy_no_plaintext_persisted_and_ram_cleared_on_commit(self):
        secret_ctx = '张三昨天在机密会议室提到'
        secret_words = ['机密代号甲', '私人词条乙', '普通词']
        self.ev.record_page(
            'jmdh', secret_words, [['机密代号甲', 0.25]], secret_words,
            False, secret_ctx, self.mem, 1000.0,
        )
        self.ev.record_commit('机密代号甲', 0, 'jmdh', is_default_accept=True)
        # Intra-composition candidate list must be wiped immediately after commit
        self.assertEqual(self.ev._comp_pages, [])

        self.ev.flush()
        self.assertTrue(self.stats_path.exists())
        raw = self.stats_path.read_text(encoding='utf8')
        for forbidden in ('张三', '机密', '私人', '普通词', 'jmdh'):
            self.assertNotIn(forbidden, raw)
        parsed = json.loads(raw)
        self.assertEqual(parsed['stats']['total_commits'], 1)
        self.assertEqual(parsed['stats']['default_accept'], 1)
        self.assertEqual(len(parsed['m2_weights']), shadow_eval.FEAT_DIM)

    def test_intra_composition_absent_then_retyped_and_paging(self):
        # Page 1: target absent on pure abbrev (Rime segmented preedit)
        self.ev.record_page(
            'b z d z m y', ['不知道怎么一', '不知道怎么', '标准电阻'], [], ['不知道怎么一', '不知道怎么', '标准电阻'],
            False, '换了新架构之后效果', self.mem, 1000.0, is_paging=False,
        )
        # Page 2: user adds suffix letters, target now at index 0
        self.ev.record_page(
            'b z d z m yang', ['不知道怎么样', '不知道怎么', '标准电阻'], [], ['不知道怎么样', '不知道怎么', '标准电阻'],
            False, '换了新架构之后效果', self.mem, 1001.0, is_paging=False,
        )
        self.ev.record_commit('不知道怎么样', 0, 'bzdzmyang', is_default_accept=True)
        self.assertEqual(self.ev.stats['absent_earlier_pages'], 1)
        self.assertEqual(self.ev.stats['retyped_after_absent'], 1)
        self.assertEqual(self.ev.stats['paging_commits'], 0)
        self.assertEqual(self.ev.stats['extra_keys_sum'], 0)

        # Now test paging + active pick at index 1
        self.ev.record_page('d', ['的', '到', '大', '地', '但'], [], ['的', '到', '大', '地', '但'],
                            False, '我们大家', self.mem, 1010.0, is_paging=False)
        self.ev.record_page('d', ['得', '都', '对', '多', '打'], [], ['得', '都', '对', '多', '打'],
                            False, '我们大家', self.mem, 1011.0, is_paging=True)
        self.ev.record_commit('都', 1, 'd', is_default_accept=False)
        self.assertEqual(self.ev.stats['same_code_paging_absent'], 1)
        self.assertEqual(self.ev.stats['paging_commits'], 1)
        self.assertEqual(self.ev.stats['active_pick_2_5'], 1)
        self.assertEqual(self.ev.stats['in_page_non_top1'], 1)
        self.assertEqual(self.ev.stats['extra_keys_sum'], 2)  # 1 page + 1 non-top1 selection

    def test_undo_reselect_rolls_back_prior_positive_feedback(self):
        cands = ['都', '的', '到', '大', '地']
        ai = [['都', 0.25], ['的', 0.05]]
        # Step 1: user accidentally accepts top-1 ('都')
        self.ev.record_page('d', cands, ai, ['的', '到', '大', '地', '但'], False, '我觉得这个', self.mem, 1000.0)
        self.ev.record_commit('都', 0, 'd', is_default_accept=True, is_undo=False)
        self.assertEqual(self.ev.stats['total_commits'], 1)
        self.assertEqual(self.ev.stats['default_accept'], 1)
        self.assertEqual(self.ev.stats['orig_top1'], 1)

        # Step 2: user backspaces and re-types 'd', selects index 1 ('的') with is_undo=True
        self.ev.record_page('d', cands, ai, ['的', '到', '大', '地', '但'], False, '我觉得这个', self.mem, 1002.0)
        self.ev.record_commit('的', 1, 'd', is_default_accept=False, is_undo=True)
        # Prior positive commit must be rolled back, leaving only 1 total commit (undo_reselect)
        self.assertEqual(self.ev.stats['total_commits'], 1)
        self.assertEqual(self.ev.stats['default_accept'], 0)
        self.assertEqual(self.ev.stats['undo_reselect'], 1)
        self.assertEqual(self.ev.stats['orig_top1'], 0)

    def test_unaligned_commit_marked_unknown_without_updating_weights(self):
        self.ev.record_page('mx', ['明显', '模型'], [], ['明显', '模型'], False, '测试', self.mem, 1000.0)
        w_before = list(self.ev.model.w)
        self.ev.record_commit('完全不相关的词', 0, 'mx', is_default_accept=True)
        self.assertEqual(self.ev.stats['unknown'], 1)
        self.assertEqual(self.ev.stats['total_commits'], 0)
        self.assertEqual(self.ev.model.w, w_before)

    def test_disable_and_clear_lifecycle(self):
        self.ev.record_page('mx', ['明显', '模型'], [], ['明显', '模型'], False, '测试', self.mem, 1000.0)
        self.ev.record_commit('模型', 1, 'mx', is_default_accept=False)
        self.ev.flush()
        self.assertTrue(self.stats_path.exists())
        self.assertTrue(any(abs(x) > 1e-9 for x in self.ev.model.w))

        # Disable stops recording and clears volatile buffers
        self.ev.record_page('mx', ['明显', '模型'], [], ['明显', '模型'], False, '测试', self.mem, 1005.0)
        self.ev.set_enabled(False)
        self.assertEqual(self.ev._comp_pages, [])
        self.assertIsNone(self.ev._last_commit)
        self.ev.record_commit('模型', 1, 'mx', is_default_accept=False)
        self.assertEqual(self.ev.stats['total_commits'], 1)

        # Clear wipes disk file, counters, and weights
        self.ev.clear_all()
        self.assertFalse(self.stats_path.exists())
        self.assertEqual(self.ev.stats['total_commits'], 0)
        self.assertEqual(self.ev.model.w, [0.0] * shadow_eval.FEAT_DIM)

    def test_has_mem_feature_is_disabled(self):
        self.mem.record('mx', '模型', '训练本地大', now=990.0)
        _, feats, _ = shadow_eval.extract_features(
            ['模型', '明显'], [], ['明显', '模型'], 'mx', False, '训练本地大', self.mem, 1000.0, learning_on=True
        )
        # Index 11 (binary has_mem) must stay 0.0 while continuous pers_f (index 7) > 0
        self.assertEqual(feats[0][11], 0.0)
        self.assertGreater(feats[0][7], 0.0)

    def test_ime_integration_zero_order_change_and_undo(self):
        import types
        import sys
        # Stub PIME base modules if not running inside PIME
        if 'textService' not in sys.modules:
            ts_mod = types.ModuleType('textService')
            class _FakeTS:
                def __init__(self, client):
                    self.client = client
                    self.showCandidates = False
                def setCompositionString(self, s): pass
                def setCompositionCursor(self, i): pass
                def setCandidateList(self, l): self._cand_list = list(l)
                def setCandidateCursor(self, i): pass
                def setShowCandidates(self, b): self.showCandidates = b
                def setCommitString(self, s): self._committed = s
                def customizeUI(self, **kw): pass
                def setSelKeys(self, s): pass
                def onCompositionTerminated(self, f): pass
            ts_mod.TextService = _FakeTS
            sys.modules['textService'] = ts_mod
        if 'keycodes' not in sys.modules:
            kc = types.ModuleType('keycodes')
            for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                              ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                              ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
                setattr(kc, name, val)
            sys.modules['keycodes'] = kc

        from input_methods.suixie import ime
        svc = ime.SuixieTextService(client=object())
        svc.options = {'learning': 1, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}
        svc._shadow = shadow_eval.ShadowEvaluator(stats_path=self.stats_path)
        svc._shadow.set_enabled(True)
        svc.code = 'mx'
        svc.rime_page = ['明显', '模型', '冒险', '梦想', '明星']
        svc.display(list(svc.rime_page))
        words_with_shadow = list(svc.words)

        svc._shadow.set_enabled(False)
        svc.display(list(svc.rime_page))
        words_without_shadow = list(svc.words)
        # Live candidate order must be 100% identical with or without shadow evaluator
        self.assertEqual(words_with_shadow, words_without_shadow)

    def test_progressive_5char_abbrev_not_counted_as_absent_and_classified_abbrev(self):
        # Codex regression: progressively typing z -> zg -> zgg -> zggn -> zggnh and picking top-1
        # must NOT increment absent_earlier_pages, and must classify 5-char abbrev into 'abbrev' (not full_zh).
        steps = [
            ('z', ['在', '这', '中']),
            ('z g', ['这个', '中国', '整个']),
            ('z g g', ['中国工', '这个个', '这个功']),
            ('z g g n', ['这个功能', '这个概念', '中国姑娘']),
            ('z g g n h', ['这个功能很', '这个功能或', '这个功能']),
        ]
        for i, (pre, cands) in enumerate(steps):
            self.ev.record_page(pre, cands, [], cands, False, '实际用下来我发现', self.mem, 1000.0 + i)
        self.ev.record_commit('这个功能很', 0, 'zggnh', is_default_accept=True)
        self.assertEqual(self.ev.stats['absent_earlier_pages'], 0)
        self.assertEqual(self.ev.stats['same_code_paging_absent'], 0)
        self.assertEqual(self.ev.stats['retyped_after_absent'], 0)
        self.assertEqual(self.ev.stats['by_scenario']['abbrev']['n'], 1)
        self.assertEqual(self.ev.stats['by_scenario']['full_zh']['n'], 0)

    def test_mixed_pinyin_retyped_after_full_abbrev_absent(self):
        # Full 6-letter abbrev for 6-char target misses -> user adds suffix letters (mixed_py) -> hits
        self.ev.record_page('b z d z m y', ['不知道怎么一', '不知道怎么'], [], ['不知道怎么一', '不知道怎么'],
                            False, '换了新架构之后效果', self.mem, 1000.0)
        self.ev.record_page('b z d z m yang', ['不知道怎么样', '不知道怎么'], [], ['不知道怎么样', '不知道怎么'],
                            False, '换了新架构之后效果', self.mem, 1001.0)
        self.ev.record_commit('不知道怎么样', 0, 'bzdzmyang', is_default_accept=True)
        self.assertEqual(self.ev.stats['retyped_after_absent'], 1)
        self.assertEqual(self.ev.stats['absent_earlier_pages'], 1)
        self.assertEqual(self.ev.stats['by_scenario']['mixed_py']['n'], 1)

    def test_normal_full_pinyin_progressive_not_counted_as_retyped_absent(self):
        # Codex regression: normal full-pinyin typing (nihao, shijie, rengongzhineng) must NOT
        # trigger retyped_after_absent or absent_earlier_pages.
        cases = [
            ('你好', [('n', ['你', '那']), ('ni', ['你', '拟']), ('ni h', ['你会', '你和']),
                    ('ni ha', ['你哈', '你好']), ('ni hao', ['你好', '拟好'])]),
            ('世界', [('s', ['是', '说']), ('sh', ['是', '什么']), ('shi', ['是', '时']),
                    ('shi j', ['时间', '实际']), ('shi ji', ['实际', '世纪']), ('shi jie', ['世界', '视界'])]),
            ('人工智能', [('r', ['人']), ('re', ['热']), ('ren', ['人']), ('ren g', ['人工']),
                       ('ren go', ['人工']), ('ren gon', ['人工']), ('ren gong', ['人工']),
                       ('ren gong z', ['人工智能']), ('ren gong zh', ['人工智']),
                       ('ren gong zhi', ['人工智']), ('ren gong zhi n', ['人工智能']),
                       ('ren gong zhi neng', ['人工智能', '人工只能'])]),
        ]
        t = 1000.0
        for target, steps in cases:
            for pre, cands in steps:
                self.ev.record_page(pre, cands, [], cands, True, '今天', self.mem, t)
                t += 0.1
            self.ev.record_commit(target, 0, steps[-1][0], is_default_accept=True)
        self.assertEqual(self.ev.stats['total_commits'], 3)
        self.assertEqual(self.ev.stats['retyped_after_absent'], 0)
        self.assertEqual(self.ev.stats['absent_earlier_pages'], 0)

    def test_same_code_refresh_not_counted_as_paging_absent(self):
        # Codex regression: two non-paging refreshes with same code (m x) must NOT increment
        # same_code_paging_absent or absent_earlier_pages; track separately in same_code_refresh_absent.
        self.ev.record_page('m x', ['明显'], [], ['明显'], False, '测试', self.mem, 1000.0, is_paging=False)
        self.ev.record_page('m x', ['模型'], [['模型', 0.4]], ['明显'], False, '测试', self.mem, 1000.1, is_paging=False)
        self.ev.record_commit('模型', 0, 'm x', is_default_accept=True)
        self.assertEqual(self.ev.stats['same_code_paging_absent'], 0)
        self.assertEqual(self.ev.stats['paging_commits'], 0)
        self.assertEqual(self.ev.stats['absent_earlier_pages'], 0)
        self.assertEqual(self.ev.stats['same_code_refresh_absent'], 1)

    def test_schema_version_mismatch_resets_legacy_stats(self):
        legacy = {
            'version': 1,
            'stats': {'total_commits': 99, 'absent_earlier_pages': 42},
            'm2_weights': [0.1] * shadow_eval.FEAT_DIM,
        }
        self.stats_path.write_text(json.dumps(legacy), encoding='utf8')
        ev2 = shadow_eval.ShadowEvaluator(stats_path=self.stats_path)
        ev2.set_enabled(True)
        self.assertEqual(ev2.stats['total_commits'], 0)
        self.assertEqual(ev2.stats['absent_earlier_pages'], 0)
        self.assertEqual(ev2.model.w, [0.0] * shadow_eval.FEAT_DIM)
        ev2.record_page('mx', ['明显', '模型'], [], ['明显', '模型'], False, '测试', self.mem, 1000.0)
        ev2.record_commit('模型', 1, 'mx', is_default_accept=False)
        ev2.flush()
        saved = json.loads(self.stats_path.read_text(encoding='utf8'))
        self.assertEqual(saved['version'], shadow_eval.SCHEMA_VERSION)


if __name__ == '__main__':
    unittest.main()
