import sys
import threading
import types
import unittest

import _paths
import ime_worker
import numpy as np
from input_methods.suixie import incremental_decode


_MINI_PINYIN = {
    '我': ('wo',),
    '觉': ('jue', 'jiao'),
    '得': ('de', 'dei'),
    '这': ('zhe',),
    '个': ('ge',),
    '问': ('wen',),
    '题': ('ti',),
    '应': ('ying',),
    '该': ('gai',),
    '可': ('ke',),
    '以': ('yi',),
    '解': ('jie',),
    '决': ('jue',),
    '的': ('de',),
    '工': ('gong',),
    '作': ('zuo',),
}


class _FakeIndex:
    def __init__(self, words):
        self.words = list(words)
        self.groups = {}
        self.syllables = {'wo', 'jue', 'de', 'zhe', 'ge', 'wen', 'ti', 'ying', 'gai', 'ke', 'yi', 'jie'}
        for i, w in enumerate(self.words):
            ch = w[0]
            pys = _MINI_PINYIN.get(ch, ())
            for p in pys:
                self.groups.setdefault(p[0], [])
                if i not in self.groups[p[0]]:
                    self.groups[p[0]].append(i)
        for k, v in list(self.groups.items()):
            self.groups[k] = np.array(v, dtype=np.int32)

    def spelling(self, code, weights, total, count, mode=2):
        return []

    def rank(self, weights, total, count):
        return {}


class TestIncrementalDecode(unittest.TestCase):
    def test_first_token_guidance_and_fallback_count(self):
        idx = _FakeIndex(['我觉得', '工作', '问题', '这个'])
        weights = np.array([6.0, 2.0, 1.0, 1.0], dtype=np.float32)
        # Short code (< FIRST_TOKEN_MIN_LEN=6) is gated off by default
        items_short, fb_short = incremental_decode.score_first_token_prefixes(
            'wjdzg', (weights, 20.0), idx, char_pinyins=_MINI_PINYIN, mode=2
        )
        self.assertEqual(items_short, [])
        self.assertEqual(fb_short, 0)
        # Long code (>= 6) runs pinyin-first filter with full-vocab normalization
        items, fb = incremental_decode.score_first_token_prefixes(
            'wjdzgw', (weights, 20.0), idx, char_pinyins=_MINI_PINYIN, mode=2
        )
        self.assertEqual(fb, 0)
        self.assertEqual(items[0]['text'], '我觉得')
        self.assertEqual(items[0]['consumed_len'], 3)
        self.assertAlmostEqual(items[0]['ai_prob'], 0.3, places=5)
        self.assertEqual(items[0]['source'], 'ai_1tok')

        # Missing distribution on long code increments fallback_count cleanly
        items2, fb2 = incremental_decode.score_first_token_prefixes(
            'wjdzgw', None, idx, char_pinyins=_MINI_PINYIN
        )
        self.assertEqual(items2, [])
        self.assertEqual(fb2, 1)

        # Length quota reservation prevents long matches from crowding out shorter valid prefixes
        q = incremental_decode._select_with_length_quota([
            ('甲词', 4, 1.0), ('乙词', 4, 0.9), ('丙词', 4, 0.8), ('丁词', 3, 0.5),
        ], limit=2)
        self.assertEqual({c[1] for c in q}, {4, 3})

    def test_segmented_decode_long_mixed_and_bigram(self):
        vocab = ['我觉得', '这个问题', '应该', '可以', '解决', '工作']
        dec = incremental_decode.SegmentedDecoder(char_pinyins=_MINI_PINYIN)

        # Group A (both switches off): baseline only, no stitching
        res_a = incremental_decode.replay_candidates(
            'wjdzgwtygkyjj', rime_page=['我'], ai_items=[],
            first_token_guide=False, segment_predict=False, decoder=dec,
        )
        self.assertEqual([c['text'] for c in res_a['candidates']], ['我'])

        # Group C/D: segmented incremental prediction stitches full sentence on abbreviated/mixed code
        res_c = incremental_decode.replay_candidates(
            'wjdzgwtygkyjj',
            rime_page=['我'],
            vocab_words=vocab,
            first_token_guide=False,
            segment_predict=True,
            beam_width=4,
            decoder=dec,
        )
        full_texts = [c['text'] for c in res_c['candidates'] if c['full_cover']]
        self.assertIn('我觉得这个问题应该可以解决', full_texts)

        # Prefix cache hit & backspace reuse
        res_cached = incremental_decode.replay_candidates(
            'wjdzgwtygkyjj',
            rime_page=['我'],
            vocab_words=vocab,
            first_token_guide=False,
            segment_predict=True,
            beam_width=4,
            decoder=dec,
        )
        self.assertTrue(res_cached['cache_hit'])

        # Bigram hook (E/F) boosts preferred continuation
        def bigram_fn(prev_w, next_w):
            return 2.0 if (prev_w, next_w) == ('我觉得', '这个问题') else 0.0

        res_f = incremental_decode.replay_candidates(
            'wjdzgwt',
            vocab_words=vocab,
            first_token_guide=False,
            segment_predict=True,
            beam_width=4,
            bigram_fn=bigram_fn,
            decoder=incremental_decode.SegmentedDecoder(char_pinyins=_MINI_PINYIN),
        )
        self.assertEqual(res_f['candidates'][0]['text'], '我觉得这个问题')
        self.assertTrue(res_f['candidates'][0]['full_cover'])

    def test_worker_session_switches_and_cancel(self):
        class _FakeEngine:
            adapter_key = None
            distribution = (np.array([5.0, 1.0], dtype=np.float32), 10.0)
            def predict(self, _t): pass
            def reset(self): pass
            def adapter(self, _p): pass
            def score_candidates(self, ctx, cands, **_kw):
                return {c: 0.25 for c in cands}
            def close(self): pass

        idx = _FakeIndex(['我觉得', '这个问题'])
        opts = {'model': 0, 'count': 5, 'ai': 1, 'learning': 0, 'lora': 0, 'multitoken': 1, 'rerank': 1}
        sess = ime_worker.WorkerSession(_FakeEngine(), idx, opts, matcher=types.SimpleNamespace(update=lambda *a: None))
        sess.cached_context = '今天'
        sess.engine.distribution = (np.array([5.0, 1.0], dtype=np.float32), 10.0)

        # Switches off -> no 'incremental' key
        r_off = sess.handle_request({'context': '今天', 'spelling': 'wjd', 'mixed': True, 'mode': 2, 'count': 5})
        self.assertNotIn('incremental', r_off)

        # Switches on -> returns aligned incremental candidates
        r_on = sess.handle_request({
            'context': '今天', 'spelling': 'wjdzgwt', 'mixed': True, 'mode': 2, 'count': 5,
            'rime_page': ['我'], 'first_token_guide': 1, 'segment_predict': 1,
        })
        self.assertIn('incremental', r_on)
        self.assertGreaterEqual(len(r_on['incremental']), 1)

    def test_worker_session_with_int_keyed_words_dict(self):
        class _DictIndex:
            words = {101: '我觉得', 102: ' 这个问题', 103: '应该', 104: '可以', 105: '解决'}
            groups = {'w': np.array([0], dtype=np.int32)}
            syllables = {'wo', 'jue', 'de'}
            def __init__(self):
                # Map indices matching InitialIndex (token_id -> str)
                self.words = {0: '我觉得', 102: ' 这个问题', 103: '应该', 104: '可以', 105: '解决'}
            def spelling(self, code, weights, total, count, mode=2):
                return []
            def rank(self, weights, total, count):
                return {}

        class _FakeEngine:
            adapter_key = None
            distribution = (np.array([5.0], dtype=np.float32), 10.0)
            def predict(self, _t): pass
            def reset(self): pass
            def adapter(self, _p): pass
            def score_candidates(self, ctx, cands, **_kw):
                return {}
            def close(self): pass

        idx = _DictIndex()
        opts = {'model': 0, 'count': 5, 'ai': 1, 'learning': 0, 'lora': 0, 'multitoken': 1, 'rerank': 1}
        sess = ime_worker.WorkerSession(_FakeEngine(), idx, opts, matcher=types.SimpleNamespace(update=lambda *a: None))
        sess.cached_context = '今天'
        sess.engine.distribution = (np.array([5.0], dtype=np.float32), 10.0)
        res = sess.handle_request({
            'context': '今天', 'spelling': 'wjdzgwtygkyjj', 'mixed': True, 'mode': 2, 'count': 5,
            'rime_page': ['我'], 'first_token_guide': 1, 'segment_predict': 1,
        })
        self.assertIn('incremental', res)
        texts = [c['text'] for c in res['incremental'] if c['full_cover']]
        self.assertIn('我觉得这个问题应该可以解决', texts)

    def test_ime_deep_page_selection_paginates_before_digit(self):
        if 'textService' not in sys.modules:
            ts = types.ModuleType('textService')
            class FakeTS:
                def __init__(self, client=None):
                    self.client = client
                    self.showCandidates = False
                def setCompositionString(self, s): pass
                def setCompositionCursor(self, p): pass
                def setCandidateList(self, l): pass
                def setCandidateCursor(self, i): pass
                def setShowCandidates(self, b): self.showCandidates = b
                def setCommitString(self, s): self.committed = getattr(self, 'committed', []) + [s]
            ts.TextService = FakeTS
            sys.modules['textService'] = ts
        if 'keycodes' not in sys.modules:
            kc = types.ModuleType('keycodes')
            for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                              ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                              ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
                setattr(kc, name, val)
            sys.modules['keycodes'] = kc

        from input_methods.suixie import ime
        svc = ime.SuixieTextService(client=object())
        svc.options = {'learning': 0, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}

        calls = []
        class _FakeRime:
            partial = False
            typed = 'cs'
            def step(self, sym, *_args):
                calls.append(sym)
                if sym == 49 + 2:
                    return ('深页词', '', [])
                return ('', 'cs', ['词0', '词1', '词2', '词3', '词4'])

        svc.rime = _FakeRime()
        svc._rime_page_size = 5
        svc._rime_cur_page = 0
        svc.code = 'cs'
        svc.rime_page = ['词0', '词1', '词2', '词3', '词4', '词5', '词6', '深页词', '词8', '词9']
        svc.words = ['深页词', '词0', '词1', '词2', '词3']
        svc.initial_menu = True
        svc.native_indices = [7, 0, 1, 2, 3]
        ev = types.SimpleNamespace(keyCode=32, isKeyDown=lambda *_: False)
        self.assertTrue(svc.onKeyDown(ev))
        self.assertEqual(calls, [0xff56, 51, 'clear'])
        self.assertEqual(svc.committed, ['深页词'])

    def test_ime_partial_commit_preserves_unconsumed_code(self):
        if 'textService' not in sys.modules:
            ts = types.ModuleType('textService')
            class FakeTS:
                def __init__(self, client=None):
                    self.client = client
                    self.showCandidates = False
                def setCompositionString(self, s): pass
                def setCompositionCursor(self, p): pass
                def setCandidateList(self, l): pass
                def setCandidateCursor(self, i): pass
                def setShowCandidates(self, b): self.showCandidates = b
                def setCommitString(self, s): self.committed = getattr(self, 'committed', []) + [s]
            ts.TextService = FakeTS
            sys.modules['textService'] = ts
        if 'keycodes' not in sys.modules:
            kc = types.ModuleType('keycodes')
            for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                              ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                              ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
                setattr(kc, name, val)
            sys.modules['keycodes'] = kc

        from input_methods.suixie import ime
        svc = ime.SuixieTextService(client=object())
        svc.options = {'learning': 0, 'ai': 1, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}

        class _FakeRime:
            partial = False
            typed = ''
            def step(self, sym, *_args):
                if sym == 'clear':
                    return ('', '', [])
                return ('', chr(sym), ['这'])

        svc.rime = _FakeRime()
        merged = svc._merge_incremental(
            ['我'],
            [incremental_decode.make_candidate('我觉得', 3, 5, 'ai_1tok', -1.0, ai_prob=0.3)],
            5,
        )
        # Unlocked scoring (mode B): high-confidence opening candidate (p=0.3) wins slot 0
        self.assertEqual(merged[0], ['我觉得', 0.3])
        self.assertEqual(merged[1], '我')
        svc.code = 'wjd zg'
        svc.display(merged)
        svc.initial_menu = True
        svc.native_indices = [None] * len(svc.words)
        # Pick slot 1 (Space -> keyCode 32) to commit partial opening candidate and keep unconsumed code
        ev = types.SimpleNamespace(keyCode=32, isKeyDown=lambda *_: False)
        self.assertTrue(svc.onKeyDown(ev))
        self.assertEqual(svc.committed, ['我觉得'])
        self.assertEqual(svc.code, 'g')

    def test_rank_with_first_token_abc_unlocked(self):
        base = [
            {'text': '错误词', 'base_score': 1.0, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '我觉得', 'base_score': 0.85, 'source': 'base', 'consumed_len': 3, 'full_cover': False, 'ai_prob': None},
        ]
        # Scenario 1: B lets a brand-new high-confidence ai_1tok candidate win #1
        inc_new = [incremental_decode.make_candidate('我们觉得', 4, 6, 'ai_1tok', -1.0, ai_prob=0.35)]
        res_a = incremental_decode.rank_with_first_token(base, inc_new, mode='A', count=5, total_code_len=6)
        res_b = incremental_decode.rank_with_first_token(base, inc_new, mode='B', count=5, total_code_len=6)
        self.assertEqual(res_a[0]['text'], '错误词')
        self.assertEqual(res_b[0]['text'], '我们觉得')
        self.assertEqual(res_b[0]['source'], 'ai_1tok')
        self.assertGreater(res_b[0]['final_score'], res_b[1]['final_score'])

        # Scenario 2: B does NOT let a tiny-prob noise candidate (p=0.0005) steal #1
        inc_low = [incremental_decode.make_candidate('噪声词', 3, 6, 'ai_1tok', -7.6, ai_prob=0.0005)]
        res_b_low = incremental_decode.rank_with_first_token(base, inc_low, mode='B', count=5, total_code_len=6)
        self.assertEqual(res_b_low[0]['text'], '错误词')

        # Scenario 3: C keeps EXACT same pool as A and boosts existing #2 to #1
        inc_exist = [incremental_decode.make_candidate('我觉得', 3, 6, 'ai_1tok', -1.0, ai_prob=0.35)]
        res_c = incremental_decode.rank_with_first_token(base, inc_exist, mode='C', count=5, total_code_len=6)
        self.assertEqual({r['text'] for r in res_c}, {'错误词', '我觉得'})
        self.assertEqual(res_c[0]['text'], '我觉得')
        self.assertGreater(res_c[0]['open_bonus'], 0.0)

        # Round-2 param 1: partial_bonus_scale=0.0 zeroes partial bonus while keeping full-cover intact
        res_p0 = incremental_decode.rank_with_first_token(
            base, inc_exist, mode='C', count=5, total_code_len=6, partial_bonus_scale=0.0
        )
        self.assertEqual(res_p0[0]['text'], '错误词')
        self.assertEqual(res_p0[1]['open_bonus'], 0.0)

        # Round-2 param 2: max_top2_gap gates intervention using only online-visible base scores
        # base gap = 1.0 - 0.85 = 0.15
        res_gated = incremental_decode.rank_with_first_token(
            base, inc_new, mode='B', count=5, total_code_len=6, max_top2_gap=0.10
        )
        self.assertEqual([r['text'] for r in res_gated], ['错误词', '我觉得'])
        res_ungated = incremental_decode.rank_with_first_token(
            base, inc_new, mode='B', count=5, total_code_len=6, max_top2_gap=0.20
        )
        self.assertEqual(res_ungated[0]['text'], '我们觉得')

    def test_ime_merge_parity_with_full_base_pool(self):
        if 'textService' not in sys.modules:
            ts = types.ModuleType('textService')
            class FakeTS:
                def __init__(self, client=None):
                    self.client = client
                    self.showCandidates = False
                def setCompositionString(self, s): pass
                def setCompositionCursor(self, p): pass
                def setCandidateList(self, l): pass
                def setCandidateCursor(self, i): pass
                def setShowCandidates(self, b): self.showCandidates = b
                def setCommitString(self, s): self.committed = getattr(self, 'committed', []) + [s]
            ts.TextService = FakeTS
            sys.modules['textService'] = ts
        if 'keycodes' not in sys.modules:
            kc = types.ModuleType('keycodes')
            for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                              ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                              ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
                setattr(kc, name, val)
            sys.modules['keycodes'] = kc

        from input_methods.suixie import ime
        svc = ime.SuixieTextService(client=object())
        svc.options = {'first_token_rank_mode': 'C', 'count': 5}
        svc.code = 'wjdzgw'
        # 6-item pre-truncation pool (6th item would be missed if _merge_incremental only saw Top-5)
        full_pool = [
            {'text': '词A', 'base_score': 2.0, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '词B', 'base_score': 1.9, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '词C', 'base_score': 1.8, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '词D', 'base_score': 1.7, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '词E', 'base_score': 1.6, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
            {'text': '我觉得', 'base_score': 1.5, 'source': 'base', 'consumed_len': 6, 'full_cover': True, 'ai_prob': None},
        ]
        svc._last_base_scored = list(full_pool)
        svc._last_base_code = 'wjdzgw'
        inc = [incremental_decode.make_candidate('我觉得', 3, 6, 'ai_1tok', -1.0, ai_prob=0.35)]
        plugin_out = [x[0] if isinstance(x, list) else x for x in svc._merge_incremental(['词A', '词B', '词C', '词D', '词E'], inc, 5)]
        replay_out = [r['text'] for r in incremental_decode.rank_with_first_token(full_pool, inc, mode='C', count=5, total_code_len=6)]
        self.assertEqual(plugin_out, replay_out)
        self.assertEqual(plugin_out[0], '我觉得')

    def test_first_token_direct_respects_rime_segments(self):
        words = {0: '身高', 1: '账号', 2: '先干', 3: '相安'}
        pinyins = {
            '身': ('shen',), '高': ('gao',), '账': ('zhang',), '号': ('hao',),
            '先': ('xian',), '干': ('gan',), '相': ('xiang',), '安': ('an',),
        }
        index = incremental_decode.DirectAbbrIndex(types.SimpleNamespace(words=words), pinyins)
        distribution = ([0.3, 0.3, 0.3, 0.1], 1.0)
        self.assertIsNone(index.pick('shengc', distribution, preedit='sheng c')[0])
        self.assertIsNone(index.pick('zhaoyixia', distribution, preedit='zhao yi xia')[0])
        # 3-syllable codes are now gated off even when valid
        self.assertIsNone(index.pick('xianganhao', distribution, preedit='xiang an hao')[0])
        self.assertIsNone(index.pick('xiangahao', distribution, preedit='xiang a hao')[0])
        # 4-syllable codes still match valid opening segments
        winner, _ = index.pick('xianganhaoba', distribution, preedit='xiang an hao ba')
        self.assertEqual(winner['text'], '相安')
        self.assertIsNone(incremental_decode.first_token_pick(
            'xianganhaoba', [{'text': '先干', 'consumed_len': 7, 'ai_prob': 0.3}],
            preedit='xiang an hao ba',
        ))
        winner, _ = index.pick('xiangahaoba', distribution, preedit='xiang a hao ba')
        self.assertEqual(winner['text'], '相安')

    def test_first_token_direct_rule_and_commit_remainder(self):
        # FIRST_TOKEN_MIN_LEN stays 6 (shared by other features)
        self.assertEqual(incremental_decode.FIRST_TOKEN_MIN_LEN, 6)
        self.assertEqual(incremental_decode.DIRECT_MIN_SYLLABLES, 4)
        cands = [
            {'text': '我', 'consumed_len': 1, 'ai_prob': 0.9},        # len < 2 -> ineligible
            {'text': '我觉得', 'consumed_len': 3, 'ai_prob': 0.35},   # eligible (3 syllables of 6)
            {'text': '我们觉得', 'consumed_len': 4, 'ai_prob': 0.35}, # tie -> keeps earlier '我觉得'
            {'text': '整句词', 'consumed_len': 6, 'ai_prob': 0.95},   # consumed == len(code) -> ineligible
            {'text': '长错配', 'consumed_len': 4, 'ai_prob': 0.80},   # len(text) != consumed_len -> ineligible
        ]
        # Empty preedit (no reliable segmentation) MUST NOT guess length
        self.assertFalse(incremental_decode.is_direct_first_token_code('wjdzgw'))
        self.assertIsNone(incremental_decode.first_token_pick('wjdzgw', cands))
        # 4+ syllable preedit picks highest eligible candidate with tie preserving order
        pick = incremental_decode.first_token_pick('wjdzgw', cands, preedit='w j d z g w')
        self.assertIsNotNone(pick)
        self.assertEqual(pick['text'], '我觉得')
        # 1-3 syllables are disabled across full, mixed, and abbr modes
        self.assertFalse(incremental_decode.is_direct_first_token_code('shuoyx', 'shuo y x'))
        self.assertFalse(incremental_decode.is_direct_first_token_code('xiangyixia', 'xiang yi xia'))
        self.assertFalse(incremental_decode.is_direct_first_token_code('wzd', 'w z d'))
        self.assertFalse(incremental_decode.is_direct_first_token_code('shijie', 'shi jie'))
        # 4-5 syllables are enabled across short abbr, mixed, and full modes
        self.assertTrue(incremental_decode.is_direct_first_token_code('wxyz', 'w x y z'))
        self.assertTrue(incremental_decode.is_direct_first_token_code('woxyz', 'wo x y z'))
        self.assertTrue(incremental_decode.is_direct_first_token_code('woxiangshuoyixia', 'wo xiang shuo yi xia'))
        self.assertTrue(incremental_decode.is_direct_first_token_code('xzchangshuru', 'x z chang shu ru'))
        # Short 4-syllable abbr 'w x y z' is NOT blocked by FIRST_TOKEN_MIN_LEN=6
        self.assertEqual(incremental_decode.preedit_syllable_count("w'x y'z"), 4)
        # Single-syllable collision guard: 'wang xia' (2 syllables) blocked
        self.assertIsNone(incremental_decode.first_token_pick(
            'wangxia',
            [{'text': '完工', 'consumed_len': 4, 'ai_prob': 0.0001}],
            preedit='wang xia',
        ))
        merged, picked = incremental_decode.apply_first_token_direct(
            'wangxia',
            [['往下', 0.001], '网下'],
            [{'text': '完工', 'consumed_len': 4, 'ai_prob': 0.0001}],
            count=5,
            preedit='wang xia',
        )
        self.assertIsNone(picked)
        self.assertEqual(merged[0], ['往下', 0.001])
        # Lower-prob opening pick must NOT displace a higher-prob full-match AI candidate
        merged2, picked2 = incremental_decode.apply_first_token_direct(
            'xzchangshuru',
            [['选择长沙', 0.05], '修造厂'],
            [{'text': '现在', 'consumed_len': 2, 'ai_prob': 0.001}],
            count=5,
            preedit='x z chang shu ru',
        )
        self.assertIsNone(picked2)
        self.assertEqual(merged2[0], ['选择长沙', 0.05])
        # Valid 2-syllable opening 'x z' DOES promote when prob is higher (5-syllable preedit)
        merged3, picked3 = incremental_decode.apply_first_token_direct(
            'xzchangshuru',
            [['修造厂', 0.0001], '选择长沙'],
            [{'text': '现在', 'consumed_len': 2, 'ai_prob': 0.05}],
            count=5,
            preedit='x z chang shu ru',
        )
        self.assertIsNotNone(picked3)
        self.assertEqual(merged3[0][0], '现在')
        # Regression (user report): 'shuo y x' (3 syllables) must NOT pin '说要' above '说一下'
        merged_syx, picked_syx = incremental_decode.apply_first_token_direct(
            'shuoyx',
            ['说一下', '说有'],
            [{'text': '说要', 'consumed_len': 5, 'ai_prob': 0.00001}],
            count=5,
            preedit='shuo y x',
        )
        self.assertIsNone(picked_syx)
        self.assertEqual(merged_syx[0], '说一下')
        # Regression: 4-syllable 'zhao yi xia ba' still blocks low-confidence full-syllable opening
        self.assertIsNone(incremental_decode.first_token_pick(
            'zhaoyixiaba',
            [{'text': '着一', 'consumed_len': 6, 'ai_prob': 0.0007}],
            preedit='zhao yi xia ba',
        ))
        merged4, picked4 = incremental_decode.apply_first_token_direct(
            'zhaoyixiaba',
            ['找一下', '照一下'],
            [{'text': '着一', 'consumed_len': 6, 'ai_prob': 0.0007}],
            count=5,
            preedit='zhao yi xia ba',
        )
        self.assertIsNone(picked4)
        self.assertEqual(merged4[0], '找一下')
        self.assertIsNone(incremental_decode.first_token_pick(
            'shengc',
            [{'text': '身高', 'consumed_len': 5, 'ai_prob': 0.00001}],
            preedit='sheng c',
        ))
        # Very confident (>=5%) full-syllable opening on 4+ syllable code is still allowed
        self.assertIsNotNone(incremental_decode.first_token_pick(
            'zhaoyixiaba',
            [{'text': '着一', 'consumed_len': 6, 'ai_prob': 0.2}],
            preedit='zhao yi xia ba',
        ))
        # DirectAbbrIndex honours both 4-syllable gate and floor
        class _Idx2:
            words = {1: '着一', 2: '现在', 3: '我觉得'}
        di2 = incremental_decode.DirectAbbrIndex(_Idx2())
        self.assertIsNone(di2.pick('zhaoyixia', ({1: 0.2, 2: 0.0, 3: 0.0}, 1.0), preedit='zhao yi xia')[0])
        self.assertIsNone(di2.pick('zhaoyixiaba', ({1: 0.0007, 2: 0.0, 3: 0.0}, 1.0), preedit='zhao yi xia ba')[0])
        self.assertIsNotNone(di2.pick('zhaoyixiaba', ({1: 0.2, 2: 0.0, 3: 0.0}, 1.0), preedit='zhao yi xia ba')[0])
        # Short 4-syllable abbr 'w j d z' (len=4 < 6) IS picked by DirectAbbrIndex!
        w_short, _ = di2.pick('wjdz', ({1: 0.0, 2: 0.0, 3: 0.3}, 1.0), preedit='w j d z')
        self.assertIsNotNone(w_short)
        self.assertEqual(w_short['text'], '我觉得')
        self.assertEqual(w_short['consumed_len'], 3)
        # Backspace from 4 segments back to 3 segments must NOT pin old candidate
        self.assertIsNone(incremental_decode.apply_first_token_direct(
            'wjd', ['我就到'], [w_short], count=5, preedit='w j d'
        )[1])

        # Promote winner to slot 0, keep remaining base candidates in order & deduped
        merged, p = incremental_decode.apply_first_token_direct(
            'wjdzgw', ['错甲', '我觉得', '错乙'], cands, count=5, preedit='w j d z g w'
        )
        self.assertEqual(p['text'], '我觉得')
        self.assertEqual([x[0] if isinstance(x, list) else x for x in merged], ['我觉得', '错甲', '错乙'])

        # WorkerSession respects first_token_direct=1 with preedit syllable count
        class _FakeEngine:
            adapter_key = None
            distribution = (np.array([5.0, 1.0], dtype=np.float32), 10.0)
            def predict(self, _t): pass
            def reset(self): pass
            def adapter(self, _p): pass
            def close(self): pass

        idx = _FakeIndex(['我觉得', '问题'])
        opts = {'model': 0, 'count': 5, 'ai': 1, 'learning': 0, 'lora': 0, 'multitoken': 0, 'rerank': 1}
        sess = ime_worker.WorkerSession(_FakeEngine(), idx, opts, matcher=types.SimpleNamespace(update=lambda *a: None))
        sess.cached_context = '今天'
        sess.engine.distribution = (np.array([5.0, 1.0], dtype=np.float32), 10.0)
        r_no_pre = sess.handle_request({'context': '今天', 'spelling': 'wjdzgw', 'mixed': True, 'first_token_direct': 1})
        self.assertNotIn('direct_pick', r_no_pre)
        r_3syl = sess.handle_request({'context': '今天', 'spelling': 'wjd', 'preedit': 'w j d', 'mixed': True, 'first_token_direct': 1})
        self.assertNotIn('direct_pick', r_3syl)
        r_4syl = sess.handle_request({'context': '今天', 'spelling': 'wjdz', 'preedit': 'w j d z', 'mixed': True, 'first_token_direct': 1})
        self.assertEqual(r_4syl['direct_pick']['text'], '我觉得')
        self.assertEqual(r_4syl['direct_pick']['consumed_len'], 3)
        r_abbr = sess.handle_request({'context': '今天', 'spelling': 'wjdzgw', 'preedit': 'w j d z g w', 'mixed': True, 'first_token_direct': 1})
        self.assertEqual(r_abbr['direct_pick']['text'], '我觉得')
        self.assertEqual(r_abbr['direct_pick']['consumed_len'], 3)

        # preferences roundtrip persists first_token_direct
        import preferences
        self.assertIn('first_token_direct', preferences.LIMITS)
        self.assertEqual(preferences.clean({'first_token_direct': 1})['first_token_direct'], 1)
        self.assertEqual(preferences.clean({})['first_token_direct'], 0)

        # End-to-end synthetic commit checks: Space, digit '1', digit '2', Escape, Backspace
        if 'textService' not in sys.modules:
            ts = types.ModuleType('textService')
            class FakeTS:
                def __init__(self, client=None):
                    self.client = client
                    self.showCandidates = False
                def setCompositionString(self, s): pass
                def setCompositionCursor(self, p): pass
                def setCandidateList(self, l): pass
                def setCandidateCursor(self, i): pass
                def setShowCandidates(self, b): self.showCandidates = b
                def setCommitString(self, s): self.committed = getattr(self, 'committed', []) + [s]
            ts.TextService = FakeTS
            sys.modules['textService'] = ts
        if 'keycodes' not in sys.modules:
            kc = types.ModuleType('keycodes')
            for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                              ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                              ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
                setattr(kc, name, val)
            sys.modules['keycodes'] = kc
        from input_methods.suixie import ime
        class _SeqRime:
            partial = False
            typed = ''
            def step(self, sym, *_a):
                if sym == 'clear':
                    self.typed = ''
                    return ('', '', [])
                if sym == 49:  # digit '1' -> native item
                    return ('整词备选', '', [])
                if sym == 8 or sym == 0xff08:
                    self.typed = self.typed[:-1]
                    return ('', self.typed, ['整词备选'])
                self.typed += chr(sym)
                return ('', self.typed, ['余'])
        for key_code, expected_commit, expected_rem in [(32, ['我觉得'], 'zgw'), (49, ['我觉得'], 'zgw')]:
            svc = ime.SuixieTextService(client=object())
            svc.options = {'learning': 0, 'ai': 1, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0, 'first_token_direct': 1}
            svc.rime = _SeqRime()
            merged, pk = incremental_decode.apply_first_token_direct('wjdzgw', ['整词备选', '备选二'], cands, count=5, preedit='w j d z g w')
            svc._inc_meta = {pk['text']: pk}
            svc.code = 'wjdzgw'
            svc.display(merged)
            svc.initial_menu = True
            svc.native_indices = [None, 0, 1]
            ev = types.SimpleNamespace(keyCode=key_code, isKeyDown=lambda *_: False)
            self.assertTrue(svc.onKeyDown(ev))
            self.assertEqual(svc.committed, expected_commit)
            self.assertTrue(svc.code.endswith(expected_rem))
        # Picking digit '2' commits non-direct base candidate cleanly
        svc2 = ime.SuixieTextService(client=object())
        svc2.options = {'learning': 0, 'ai': 1, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0, 'first_token_direct': 1}
        svc2.rime = _SeqRime()
        merged2, pk2 = incremental_decode.apply_first_token_direct('wjdzgw', ['整词备选', '备选二'], cands, count=5, preedit='w j d z g w')
        svc2._inc_meta = {pk2['text']: pk2}
        svc2.code = 'wjdzgw'
        svc2.display(merged2)
        svc2.initial_menu = True
        svc2.native_indices = [None, 0, 1]
        self.assertTrue(svc2.onKeyDown(types.SimpleNamespace(keyCode=50, isKeyDown=lambda *_: False)))
        self.assertEqual(svc2.committed, ['整词备选'])
        self.assertEqual(svc2.code, '')
        # Escape clears composition and _inc_meta cleanly
        svc2._inc_meta = {pk2['text']: pk2}
        svc2.code = 'wjdzgw'
        self.assertTrue(svc2.onKeyDown(types.SimpleNamespace(keyCode=27, isKeyDown=lambda *_: False)))
        self.assertEqual(svc2.code, '')
        self.assertEqual(svc2._inc_meta, {})


if __name__ == '__main__':
    unittest.main()
