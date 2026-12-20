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
        self.ev = shadow_eval.ShadowEvaluator(stats_path=self.stats_path, eval_benchmarks=True)
        self.ev.set_enabled(True)
        self.mem = rerank.PersonalMemory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_v3_stats_and_plaintext_events_recorded(self):
        ctx = '昨天在会议室提到'
        words = ['项目进度', '项目计划', '普通词']
        self.ev.record_page(
            'x m j d', words, [['项目进度', 0.25]], words,
            False, ctx, self.mem, 1000.0,
        )
        self.ev.record_commit('项目进度', 0, 'xmjd', is_default_accept=True)
        self.assertEqual(self.ev._comp_pages, [])

        self.ev.flush()
        self.assertTrue(self.stats_path.exists())
        self.assertTrue(self.ev.events_path.exists())
        parsed = json.loads(self.stats_path.read_text(encoding='utf8'))
        self.assertEqual(parsed['version'], shadow_eval.SCHEMA_VERSION)
        self.assertEqual(parsed['stats']['total_commits'], 1)
        self.assertEqual(parsed['stats']['default_accept'], 1)
        self.assertEqual(len(parsed['m2_weights']), shadow_eval.FEAT_DIM)
        events = [json.loads(line) for line in self.ev.events_path.read_text(encoding='utf8').splitlines() if line.strip()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['target'], '项目进度')
        self.assertEqual(events[0]['orig_top1'], '项目进度')
        self.assertEqual(events[0]['scenario'], 'abbrev')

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

        # Clear wipes disk files (stats, events, weights, feat_cache), counters, and weights
        self.ev.weights_path.write_text('{}', encoding='utf8')
        self.ev.feat_cache_path.write_bytes(b'npz')
        self.ev.clear_all()
        self.assertFalse(self.stats_path.exists())
        self.assertFalse(self.ev.events_path.exists())
        self.assertFalse(self.ev.weights_path.exists())
        self.assertFalse(self.ev.feat_cache_path.exists())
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

        # Prediction popup mouse-click boundary, empty-list, and concurrent generation race checks
        w = ime._PredictionMouseWatcher()
        wins = [(100, (0, 0, 100, 100))]
        # Inside vs exclusive right/bottom edges vs empty list
        self.assertFalse(w._is_click_outside(0, 0, wins))
        self.assertFalse(w._is_click_outside(99, 99, wins))
        self.assertTrue(w._is_click_outside(100, 50, wins))
        self.assertTrue(w._is_click_outside(50, 100, wins))
        self.assertFalse(w._is_click_outside(400, 400, []))

        # Reproducible concurrent race: stale click captured on gen1 -> main thread shows gen2 -> stale callback resumes
        import threading
        hidden_calls = []
        w._hide_windows = lambda ws: hidden_calls.extend(ws)
        svc.code = ''
        svc.words = ['旧预测A', '旧预测B']
        svc.context = '旧上下文'
        svc._popup_gen = 10
        w._target = svc
        w._gen = 10

        click_captured = threading.Event()
        new_page_shown = threading.Event()
        race_result = []

        def stale_worker():
            gen_snapshot = 10
            click_captured.set()
            new_page_shown.wait(timeout=2.0)
            race_result.append(w._try_dismiss(svc, gen_snapshot, 400, 400, wins))

        t = threading.Thread(target=stale_worker)
        t.start()
        click_captured.wait(timeout=2.0)
        # Main thread advances to a brand-new page (gen 11) before stale callback completes
        svc.words = ['新预测C', '新预测D']
        svc._popup_gen = 11
        w._gen = 11
        new_page_shown.set()
        t.join(timeout=2.0)

        self.assertEqual(race_result, [False])
        self.assertEqual(hidden_calls, [])
        self.assertEqual(svc.words, ['新预测C', '新预测D'])

        # Valid dismissal on current gen (11) succeeds and hides only scoped windows
        self.assertTrue(w._try_dismiss(svc, 11, 400, 400, wins))
        self.assertEqual(hidden_calls, wins)
        self.assertTrue(svc._mouse_dismissed)
        self.assertEqual(svc.words, [])
        self.assertEqual(svc.context, '')
        self.assertFalse(svc.showCandidates)
        self.assertEqual(svc._hidden_ime_hwnds, [100])
        # Clearing empty composition before next keystroke must preserve _hidden_ime_hwnds until next display(words)
        svc.clear()
        self.assertEqual(svc._hidden_ime_hwnds, [100])
        shown_calls = []
        orig_show = ime._mouse_watcher._show_windows
        orig_client = svc.client
        try:
            ime._mouse_watcher._show_windows = lambda hs: shown_calls.append(list(hs))
            svc.client = object()
            svc.code = 'n'
            svc.display(['你'])
            self.assertEqual(shown_calls, [[100]])
            self.assertEqual(svc._hidden_ime_hwnds, [])
        finally:
            ime._mouse_watcher._show_windows = orig_show
            svc.client = orig_client
            svc.code = ''
            svc.words = []
        # Active pinyin composition is NOT cleared by prediction mouse dismiss
        svc.code = 'mx'
        svc.words = ['明显', '模型']
        self.assertFalse(svc._dismiss_by_mouse())
        self.assertEqual(svc.words, ['明显', '模型'])

        # Live 26d MLP rerank path + AI prob preservation + clean fallback when mlp_rerank=0
        lw = [0.0] * shadow_eval.RAW_FEAT_DIM
        W1 = [[0.0] * 4 for _ in range(shadow_eval.RAW_FEAT_DIM)]
        W1[1][0] = 3.0  # strong preference for ai_log
        wpath = self.stats_path.with_name('live_mlp_weights.json')
        wpath.write_text(json.dumps({
            'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA,
            'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 4,
            'linear_w': lw, 'mlp_W1': W1, 'mlp_b1': [0.0] * 4,
            'mlp_w2': [4.0, 0.0, 0.0, 0.0], 'mlp_b2': 0.0,
        }), encoding='utf8')
        svc._shadow = shadow_eval.ShadowEvaluator(stats_path=self.stats_path, weights_path=wpath)
        svc._shadow.set_enabled(True)
        svc.options = {'learning': 1, 'ai': 1, 'rerank': 1, 'mlp_rerank': 1, 'count': 5, 'mode': 2, 'probability': 1}
        svc.code = 'm x'
        svc.rime_page = ['明显', '模型', '冒险', '梦想', '明星']
        out_mlp = svc.mixed_candidates([['模型', 0.45], ['明显', 0.02]], syllable=False)
        self.assertEqual(out_mlp[0], ['模型', 0.45])
        # Fallback cleanly when mlp_rerank=0
        svc.options['mlp_rerank'] = 0
        out_fb = svc.mixed_candidates([['模型', 0.45], ['明显', 0.02]], syllable=False)
        self.assertTrue(len(out_fb) >= 2)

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

    def test_v3_offline_ranker_bundle_parallel_stats_and_undo(self):
        # Create a deterministic weights file that strongly prefers high ai_log (feature index 1)
        lw = [0.0] * shadow_eval.RAW_FEAT_DIM
        lw[1] = 5.0
        W1 = [[0.0] * 4 for _ in range(shadow_eval.RAW_FEAT_DIM)]
        W1[1][0] = 2.0
        b1 = [0.0, 0.0, 0.0, 0.0]
        w2 = [3.0, 0.0, 0.0, 0.0]
        wpath = self.stats_path.with_name('ranker_weights.json')
        wpath.write_text(json.dumps({
            'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA,
            'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 4,
            'linear_w': lw, 'mlp_W1': W1, 'mlp_b1': b1, 'mlp_w2': w2, 'mlp_b2': 0.0,
        }), encoding='utf8')

        ev = shadow_eval.ShadowEvaluator(stats_path=self.stats_path, weights_path=wpath, eval_benchmarks=True)
        ev.set_enabled(True)
        self.assertTrue(ev.offline.loaded)

        # Orig rule puts '明显' at top-1 when AI is empty/weak or Rime dominates; use a case where rule picks '明显'
        # while MLP (strongly preferring ai_log) picks '模型' even if MLP is driving live displayed order.
        ev.record_page('m x', ['模型', '明显'], [['模型', 0.0005]], ['明显', '模型'],
                       False, '测试', self.mem, 1000.0)
        ev.record_commit('模型', 0, 'mx', is_default_accept=True)
        self.assertEqual(ev.stats['live_top1'], 1)
        self.assertEqual(ev.stats['orig_top1'], 0)
        self.assertEqual(ev.stats['lin_loaded_commits'], 1)
        self.assertEqual(ev.stats['lin_top1'], 1)
        self.assertEqual(ev.stats['lin_rescue'], 1)
        self.assertEqual(ev.stats['mlp_top1'], 1)
        self.assertEqual(ev.stats['mlp_rescue'], 1)
        self.assertEqual(ev.stats['by_scenario']['abbrev']['lin_rescue'], 1)
        self.assertEqual(ev.stats['by_scenario']['abbrev']['mlp_rescue'], 1)

        # Undo-reselect back to '明显' rolls back prior lin/mlp rescue counts cleanly (even across flush)
        ev.flush()
        ev.record_page('m x', ['模型', '明显'], [['模型', 0.0005]], ['明显', '模型'],
                       False, '测试', self.mem, 1001.0)
        ev.record_commit('明显', 1, 'mx', is_default_accept=False, is_undo=True)
        ev.flush()
        self.assertEqual(ev.stats['total_commits'], 1)
        self.assertEqual(ev.stats['live_top1'], 0)
        self.assertEqual(ev.stats['orig_top1'], 1)
        self.assertEqual(ev.stats['lin_rescue'], 0)
        self.assertEqual(ev.stats['lin_hurt'], 1)
        self.assertEqual(ev.stats['mlp_rescue'], 0)
        self.assertEqual(ev.stats['mlp_hurt'], 1)
        events = [json.loads(line) for line in ev.events_path.read_text(encoding='utf8').splitlines() if line.strip()]
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]['live_top1'], '模型')
        self.assertEqual(events[0]['orig_top1'], '明显')
        self.assertTrue(events[0]['event_id'])
        self.assertIsNone(events[0]['replaces_event_id'])
        self.assertEqual(events[1]['replaces_event_id'], events[0]['event_id'])

    def test_v6_feature_schema_guard_and_reload_failure_clears_loaded(self):
        import os
        wpath = self.stats_path.with_name('schema_guard.json')
        lw = [0.0] * shadow_eval.RAW_FEAT_DIM
        W1 = [[0.0] * 4 for _ in range(shadow_eval.RAW_FEAT_DIM)]
        b = shadow_eval.OfflineRankerBundle(weights_path=wpath)

        # 1. Legacy 24d weights WITHOUT feature_schema must be rejected
        wpath.write_text(json.dumps({
            'version': 1, 'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 4,
            'linear_w': lw, 'mlp_W1': W1, 'mlp_b1': [0.0] * 4, 'mlp_w2': [0.0] * 4, 'mlp_b2': 0.0,
        }), encoding='utf8')
        self.assertFalse(b.maybe_reload())
        self.assertFalse(b.loaded)

        # 2. Valid weights load cleanly
        valid_payload = json.dumps({
            'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA,
            'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 4,
            'linear_w': lw, 'mlp_W1': W1, 'mlp_b1': [0.0] * 4, 'mlp_w2': [0.0] * 4, 'mlp_b2': 0.0,
        })
        wpath.write_text(valid_payload, encoding='utf8')
        self.assertTrue(b.maybe_reload())
        self.assertTrue(b.loaded)

        # 3. Replacing with wrong-dim / corrupted file MUST clear loaded=False so IME falls back cleanly
        wpath.write_text(json.dumps({'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA, 'dim': 26}), encoding='utf8')
        os.utime(wpath, (2000000000, 2000000000))
        self.assertFalse(b.maybe_reload())
        self.assertFalse(b.loaded)
        self.assertIsNone(b.score_mlp([[0.0] * shadow_eval.RAW_FEAT_DIM]))

        # 4. Recovering with valid file restores loaded=True
        wpath.write_text(valid_payload, encoding='utf8')
        os.utime(wpath, (2000000010, 2000000010))
        self.assertTrue(b.maybe_reload())
        self.assertTrue(b.loaded)

    def test_v3_graceful_degrade_without_weights_file(self):
        self.assertFalse(self.ev.offline.loaded)
        self.ev.record_page('m x', ['明显', '模型'], [['模型', 0.45]], ['明显', '模型'],
                            False, '训练本地大', self.mem, 1000.0)
        self.ev.record_commit('模型', 1, 'mx', is_default_accept=False)
        self.assertEqual(self.ev.stats['total_commits'], 1)
        self.assertEqual(self.ev.stats['lin_loaded_commits'], 0)
        self.assertEqual(self.ev.stats['mlp_loaded_commits'], 0)

    def test_v3_cross_process_32bit_parity(self):
        import subprocess
        pime_py = Path(r'C:\Program Files (x86)\PIME\python\python3\python.exe')
        if not pime_py.exists():
            self.skipTest('32-bit PIME Python not installed')
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy not installed in this Python runtime')
        rng = np.random.default_rng(7)
        lw = rng.normal(0.0, 0.3, size=(shadow_eval.RAW_FEAT_DIM,)).astype(np.float32)
        W1 = rng.normal(0.0, 0.2, size=(shadow_eval.RAW_FEAT_DIM, 24)).astype(np.float32)
        b1 = rng.normal(0.0, 0.1, size=(24,)).astype(np.float32)
        w2 = rng.normal(0.0, 0.2, size=(24,)).astype(np.float32)
        b2 = np.float32(0.05)
        wpath = self.stats_path.with_name('ranker_weights.json')
        wpath.write_text(json.dumps({
            'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA,
            'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 24,
            'linear_w': lw.tolist(), 'mlp_W1': W1.tolist(), 'mlp_b1': b1.tolist(),
            'mlp_w2': w2.tolist(), 'mlp_b2': float(b2),
        }), encoding='utf8')
        u, meta = shadow_eval.build_raw_union(
            [['模型', 0.31], ['明显', 0.12]], ['明显', '模型', '冒险', '梦想', '明星'],
            'mx', False, '训练本地大', self.mem, True, 'm x', count=5,
        )
        _, _, uf = shadow_eval.extract_shared_features(
            ['明显', '模型'], u, [['模型', 0.31], ['明显', 0.12]], ['明显', '模型', '冒险', '梦想', '明星'],
            'm x', 'mx', False, '训练本地大', self.mem, 1000.0, meta, True,
        )
        X = np.array(uf, dtype=np.float32)
        np_lin = (X @ lw).tolist()
        np_mlp = (np.tanh(X @ W1 + b1) @ w2 + b2).tolist()
        script = (
            "import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'suixie-ime' / 'python')!r}); "
            "from input_methods.suixie import shadow_eval; "
            f"b = shadow_eval.OfflineRankerBundle(weights_path={str(wpath)!r}); "
            "assert b.maybe_reload(); rows = json.loads(sys.stdin.read()); "
            "print(json.dumps({'lin': b.score_linear(rows), 'mlp': b.score_mlp(rows)}))"
        )
        out = subprocess.check_output([str(pime_py), '-B', '-X', 'utf8', '-c', script], input=json.dumps(uf), text=True)
        py32 = json.loads(out)
        diff_lin = max(abs(a - b) for a, b in zip(np_lin, py32['lin']))
        diff_mlp = max(abs(a - b) for a, b in zip(np_mlp, py32['mlp']))
        self.assertLess(diff_lin, 1e-5)
        self.assertLess(diff_mlp, 1e-5)


    def test_live_mode_skips_benchmarks_and_reuses_precomputed(self):
        lw = [0.0] * shadow_eval.RAW_FEAT_DIM
        lw[1] = 5.0
        W1 = [[0.0] * 4 for _ in range(shadow_eval.RAW_FEAT_DIM)]
        W1[1][0] = 2.0
        b1 = [0.0, 0.0, 0.0, 0.0]
        w2 = [3.0, 0.0, 0.0, 0.0]
        wpath = self.stats_path.with_name('ranker_weights_live.json')
        wpath.write_text(json.dumps({
            'version': 2, 'feature_schema': shadow_eval.FEATURE_SCHEMA,
            'dim': shadow_eval.RAW_FEAT_DIM, 'hidden': 4,
            'linear_w': lw, 'mlp_W1': W1, 'mlp_b1': b1, 'mlp_w2': w2, 'mlp_b2': 0.0,
        }), encoding='utf8')

        ev = shadow_eval.ShadowEvaluator(stats_path=self.stats_path, weights_path=wpath)
        self.assertFalse(ev.eval_benchmarks)
        ev.set_enabled(True)
        enqueued = []
        class _FakeOnline:
            def enqueue(self, *args, **kwargs):
                enqueued.append(args)
            def cancel(self):
                pass
        ev.online = _FakeOnline()

        u_cands = ['模型', '明显']
        u_feats = [[0.0] * shadow_eval.RAW_FEAT_DIM, [0.0] * shadow_eval.RAW_FEAT_DIM]
        u_feats[0][1] = 1.0
        mlp_scores = [2.5, 0.1]
        pre = {
            'raw_code': 'm x',
            'norm_code': 'mx',
            'u_cands': u_cands,
            'u_feats': u_feats,
            'mlp_scores': mlp_scores,
            'meta': {'norm_code': 'mx', 'eng_ctx': False, 'unsegmented': False,
                     'is_syllable': False, 'dict_set': set(), 'proper_set': set()},
        }
        orig_build = shadow_eval.build_raw_union
        orig_extract = shadow_eval.extract_shared_features
        orig_score_lin = ev.offline.score_linear
        orig_score_mlp = ev.offline.score_mlp
        orig_rerank = shadow_eval.rerank.rerank
        def _boom(*a, **kw):
            raise AssertionError('should not be called when precomputed and eval_benchmarks=False')
        shadow_eval.build_raw_union = _boom
        shadow_eval.extract_shared_features = _boom
        ev.offline.score_linear = _boom
        ev.offline.score_mlp = _boom
        shadow_eval.rerank.rerank = _boom
        try:
            ev.record_page('m x', ['模型', '明显'], [['模型', 0.05]], ['明显', '模型'],
                           False, '测试', self.mem, 1000.0, precomputed=pre)
        finally:
            shadow_eval.build_raw_union = orig_build
            shadow_eval.extract_shared_features = orig_extract
            ev.offline.score_linear = orig_score_lin
            ev.offline.score_mlp = orig_score_mlp
            shadow_eval.rerank.rerank = orig_rerank

        ev.record_commit('模型', 0, 'mx', is_default_accept=True)
        ev.flush()
        events = [json.loads(line) for line in ev.events_path.read_text(encoding='utf8').splitlines() if line.strip()]
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0]['orig_top1'])
        self.assertIsNone(events[0]['m2_top1'])
        self.assertIsNone(events[0]['lin_top1'])
        self.assertEqual(events[0]['mlp_top1'], '模型')
        self.assertEqual(events[0]['live_top1'], '模型')
        self.assertEqual(ev.stats['orig_top1'], 0)
        self.assertEqual(ev.stats['m2_top1'], 0)
        self.assertEqual(ev.stats['lin_loaded_commits'], 0)
        self.assertEqual(ev.stats['mlp_loaded_commits'], 1)
        self.assertEqual(ev.stats['mlp_top1'], 1)
        self.assertEqual(len(enqueued), 1)
        self.assertEqual(enqueued[0][2], u_feats)
        self.assertEqual(enqueued[0][3], 0)
        self.assertTrue(all(abs(x) == 0.0 for x in ev.model.w))


if __name__ == '__main__':
    unittest.main()
