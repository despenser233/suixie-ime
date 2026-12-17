"""Paired experiments and chronological replay for context-scoped preferences and undo-correction."""
import statistics
import time
import unittest

import _paths
_paths.setup()
from input_methods.suixie import ime as ime_mod, rerank


class _KeyEvent:
    def __init__(self, key_code, char_code=0, shift=False, ctrl=False, alt=False, caps=False):
        self.keyCode = key_code
        self.charCode = char_code
        self._down = set()
        if shift:
            self._down.add(ime_mod.VK_SHIFT)
        if ctrl:
            self._down.add(ime_mod.VK_CONTROL)
        if alt:
            self._down.add(ime_mod.VK_MENU)
        self._caps = caps

    def isKeyDown(self, vk):
        return vk in self._down

    def isKeyToggled(self, vk):
        return self._caps if vk == ime_mod.VK_CAPITAL else False


class _StubRime:
    def __init__(self):
        self.buf = ''

    def step(self, sym, mode=2, count=5, learning=True):
        if sym == 'clear':
            self.buf = ''
            return '', '', []
        if sym == 0xff08:
            self.buf = self.buf[:-1]
            return '', self.buf, (['明显', '模型', '冒险'] if self.buf else [])
        if 49 <= sym <= 56:
            page = {'mx': ['明显', '模型', '冒险'], 'qt': ['其他', '前提']}.get(self.buf, ['词'])
            idx = min(sym - 49, len(page) - 1)
            word = page[idx]
            self.buf = ''
            return word, '', []
        if 97 <= sym <= 122:
            self.buf += chr(sym)
            table = {
                'm': ('m', ['吗', '没']),
                'mx': ('m x', ['明显', '模型', '冒险']),
                'q': ('q', ['去', '请']),
                'qt': ('q t', ['其他', '前提']),
            }
            pre, words = table.get(self.buf, (self.buf, ['词']))
            return '', pre, words
        return '', self.buf, []

    def close(self):
        pass


AMBIGUOUS_PAIRS = [
    ('mx', ['明显', '模型', '冒险', '梦想', '明星'],
     ('我觉得人工智能', '现在人工智能', '模型'),
     ('其实这个问题很', '感觉这个问题很', '明显')),
    ('sj', ['时间', '数据', '设计', '世界', '手机'],
     ('先把底层数据库', '需要排查数据库', '数据'),
     ('今天安排的时间', '最近抽出的时间', '时间')),
    ('js', ['结束', '技术', '介绍', '计算', '角色'],
     ('研究前沿的开发', '不断打磨的开发', '技术'),
     ('整场比赛快要', '这场会议快要', '结束')),
    ('gj', ['工具', '关键', '感觉', '国家', '改进'],
     ('找出定位最核心', '抓住问题最核心', '关键'),
     ('装好常用的效率', '换个顺手的效率', '工具')),
    ('xx', ['消息', '学习', '信息', '谢谢', '详细'],
     ('深度强化神经', '继续研究神经', '学习'),
     ('刚刚收到你的', '马上回复你的', '消息')),
    ('cl', ['材料', '策略', '处理', '成立', '车辆'],
     ('调整排序核心', '重新优化核心', '策略'),
     ('采购实验室用', '新建实验室用', '材料')),
    ('jc', ['基础', '检查', '进程', '坚持', '集成'],
     ('提交前做单元测试', '上线前跑单元测试', '检查'),
     ('先把算法打牢', '一定要先打牢', '基础')),
    ('fg', ['风格', '分工', '覆盖', '返工', '风光'],
     ('明确团队内部', '讨论团队内部', '分工'),
     ('统一设置界面', '调整一下界面', '风格')),
]


class _LegacySingleSuffixMemory(rerank.PersonalMemory):
    """Baseline reproducing old behavior: only stores longest 6-char suffix, no unrecord."""

    def record(self, code, word, context='', now=None):
        if not word:
            return
        now = time.monotonic() if now is None else now
        code = (code or '').lower()
        key_word = word.lstrip()
        if code:
            self._bump(self.entries, (code, key_word), self.max_entries, now)
        if 2 <= len(key_word) <= 4 and all('\u4e00' <= c <= '\u9fff' for c in key_word):
            self._bump(self.entries, ('', key_word), self.max_entries, now)
            self._index_abbrevs(key_word)
        if context and len(context) >= 2:
            for n in (6, 4, 2):
                if len(context) >= n:
                    self._bump(self.ctx_entries, (context[-n:], code, key_word), self.max_ctx, now)
                    break

    def unrecord(self, code, word, context=''):
        pass


def _top_word(code, page, ctx, mem, now):
    out = rerank.rerank([], page, code=code, syllable=False, count=5,
                        context=ctx, memory=mem, learning_on=True, dynamic=True, now=now)
    return out[0] if out else '', out


class TestContextScopedAndUndoCorrection(unittest.TestCase):
    def test_same_code_different_contexts_with_changed_prefix(self):
        old_mem = _LegacySingleSuffixMemory()
        new_mem = rerank.PersonalMemory()
        t = 1000.0
        old_hits = 0
        new_hits = 0
        new_degraded = 0
        total = 0

        for code, page, (ctx_a1, ctx_a2, word_a), (ctx_b1, ctx_b2, word_b) in AMBIGUOUS_PAIRS:
            # Train 1 selection in context A and 1 in context B.
            for mem in (old_mem, new_mem):
                mem.record(code, word_a, ctx_a1, now=t)
                mem.record(code, word_b, ctx_b1, now=t + 1.0)
            t += 10.0

            # Test on new prefix sharing only 4-char/2-char tail.
            for ctx_test, expected in ((ctx_a2, word_a), (ctx_b2, word_b)):
                total += 1
                o_top, _ = _top_word(code, page, ctx_test, old_mem, t)
                n_top, _ = _top_word(code, page, ctx_test, new_mem, t)
                if o_top == expected:
                    old_hits += 1
                if n_top == expected:
                    new_hits += 1
                elif o_top == expected:
                    new_degraded += 1

        self.assertGreater(new_hits, old_hits)
        self.assertEqual(new_degraded, 0)
        self.assertEqual(new_hits, total)

    def test_ime_full_backspace_undo_and_reselect_promotes_corrected_word(self):
        svc = ime_mod.SuixieTextService(object())
        svc.options = {'ai': 0, 'mode': 2, 'count': 5, 'learning': 1, 'context': 128, 'rerank': 1, 'sentences': 0}
        svc._habits_restored = True
        svc.keyboardOpen = True
        svc.rime = _StubRime()
        svc.committed = []
        svc.setCommitString = lambda s: svc.committed.append(s)
        svc.setCompositionString = lambda s: None
        svc.setCompositionCursor = lambda i: None
        svc.setCandidateList = lambda xs: None
        svc.setCandidateCursor = lambda i: None
        svc.setShowCandidates = lambda b: None
        svc.customizeUI = lambda **kw: None
        svc.setSelKeys = lambda s: None
        svc._habits.enqueue = lambda w: None
        svc._code_prefs.enqueue = lambda c, w, h: None
        svc._learn_committed = lambda w: None

        # Set context to "我觉得人工智能", type mx and accidentally accept #1 ("明显").
        svc.context = '我觉得人工智能'
        svc.last_commit = time.monotonic()
        svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        svc.onKeyDown(_KeyEvent(ord('1'), ord('1')))
        self.assertEqual(svc.committed[-1], '明显')
        self.assertIn(('mx', '明显'), svc.memory.entries)

        # Backspace twice to fully delete "明显" (in non-composing state).
        for _ in range(2):
            svc.filterKeyDown(_KeyEvent(ime_mod.VK_BACK))

        # Retype mx and choose #2 ("模型").
        svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        svc.onKeyDown(_KeyEvent(ord('2'), ord('2')))
        self.assertEqual(svc.committed[-1], '模型')

        # Accidental "明显" boost must be undone; "模型" must rank #1 for "现在人工智能" + mx.
        self.assertNotIn(('mx', '明显'), svc.memory.entries)
        top, _ = _top_word('mx', ['明显', '模型', '冒险'], '现在人工智能', svc.memory, time.monotonic())
        self.assertEqual(top, '模型')

    def test_extra_backspace_or_different_code_or_focus_loss_does_not_penalize(self):
        def _make_svc():
            svc = ime_mod.SuixieTextService(object())
            svc.options = {'ai': 0, 'mode': 2, 'count': 5, 'learning': 1, 'context': 128, 'rerank': 1, 'sentences': 0}
            svc.rime = _StubRime()
            svc.setCommitString = lambda s: None
            svc.setCompositionString = lambda s: None
            svc.setCompositionCursor = lambda i: None
            svc.setCandidateList = lambda xs: None
            svc.setCandidateCursor = lambda i: None
            svc.setShowCandidates = lambda b: None
            svc.customizeUI = lambda **kw: None
            svc.setSelKeys = lambda s: None
            svc._habits.enqueue = lambda w: None
            svc._code_prefs.enqueue = lambda c, w, h: None
            svc._learn_committed = lambda w: None
            svc.context = '这个问题很'
            svc.last_commit = time.monotonic()
            svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
            svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
            svc.onKeyDown(_KeyEvent(ord('1'), ord('1')))
            return svc

        # Case 1: over-backspace (3 backspaces for 2-char word) -> no undo.
        s1 = _make_svc()
        for _ in range(3):
            s1.filterKeyDown(_KeyEvent(ime_mod.VK_BACK))
        s1.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        s1.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        s1.onKeyDown(_KeyEvent(ord('2'), ord('2')))
        self.assertIn(('mx', '明显'), s1.memory.entries)

        # Case 2: backspace 2 chars then type different code 'qt' -> no undo.
        s2 = _make_svc()
        for _ in range(2):
            s2.filterKeyDown(_KeyEvent(ime_mod.VK_BACK))
        s2.onKeyDown(_KeyEvent(ord('Q'), ord('q')))
        s2.onKeyDown(_KeyEvent(ord('T'), ord('t')))
        s2.onKeyDown(_KeyEvent(ord('1'), ord('1')))
        self.assertIn(('mx', '明显'), s2.memory.entries)

        # Case 3: focus loss clears pending undo state.
        s3 = _make_svc()
        for _ in range(2):
            s3.filterKeyDown(_KeyEvent(ime_mod.VK_BACK))
        s3.onDeactivate()
        self.assertIsNone(s3._last_commit_op)

    def test_chronological_replay_metrics(self):
        # 3-way ablation: baseline vs multi-suffix context vs multi-suffix + undo correction.
        def run_mode(mode):
            mem = _LegacySingleSuffixMemory() if mode == 'baseline' else rerank.PersonalMemory()
            t = 2000.0
            top1 = 0
            top5 = 0
            after_corr_top1 = 0
            after_corr_total = 0
            extra_keys = 0
            chars = 0
            latencies_ms = []
            per_step_ok = []

            # Pass 1: user encounters each context A (accidental #1 commit -> backspace undo -> select word_a)
            # and context B (select word_b).
            for code, page, (ctx_a1, ctx_a2, word_a), (ctx_b1, ctx_b2, word_b) in AMBIGUOUS_PAIRS:
                # Accidental #1 selection in context A, then undo & correct to word_a.
                wrong = page[0]
                mem.record(code, wrong, ctx_a1, now=t)
                if mode == 'ctx_undo':
                    mem.unrecord(code, wrong, ctx_a1)
                mem.record(code, word_a, ctx_a1, now=t + 0.5)
                # Normal selection in context B.
                mem.record(code, word_b, ctx_b1, now=t + 2.0)
                t += 15.0

            # Pass 2 & Pass 3: evaluate predict-before-learn on varied prefixes for both contexts.
            for rnd in range(2):
                for code, page, (ctx_a1, ctx_a2, word_a), (ctx_b1, ctx_b2, word_b) in AMBIGUOUS_PAIRS:
                    for ctx_eval, target, was_corrected in ((ctx_a2, word_a, True), (ctx_b2, word_b, False)):
                        t0 = time.perf_counter()
                        pred, ranked = _top_word(code, page, ctx_eval, mem, t)
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        hit1 = (pred == target)
                        per_step_ok.append(hit1)
                        if hit1:
                            top1 += 1
                        else:
                            extra_keys += 1
                        if target in ranked:
                            top5 += 1
                        if was_corrected:
                            after_corr_total += 1
                            if hit1:
                                after_corr_top1 += 1
                        chars += len(target)
                        mem.record(code, target, ctx_eval, now=t + 0.2)
                        t += 12.0

            p95 = sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))]
            return {
                'top1': top1, 'total': len(per_step_ok), 'top5': top5,
                'corr_top1': after_corr_top1, 'corr_total': after_corr_total,
                'extra_per_100': extra_keys * 100.0 / chars,
                'p95_ms': p95, 'ok': per_step_ok,
            }

        r_base = run_mode('baseline')
        r_ctx = run_mode('ctx_only')
        r_undo = run_mode('ctx_undo')
        degraded = sum(1 for a, b in zip(r_base['ok'], r_undo['ok']) if a and not b)
        print(
            f"REPLAY baseline={r_base['top1']}/{r_base['total']} (corr={r_base['corr_top1']}/{r_base['corr_total']}, extra/100={r_base['extra_per_100']:.1f}) | "
            f"ctx_only={r_ctx['top1']}/{r_ctx['total']} (corr={r_ctx['corr_top1']}/{r_ctx['corr_total']}, extra/100={r_ctx['extra_per_100']:.1f}) | "
            f"ctx_undo={r_undo['top1']}/{r_undo['total']} (corr={r_undo['corr_top1']}/{r_undo['corr_total']}, extra/100={r_undo['extra_per_100']:.1f}, degraded={degraded}, p95={r_undo['p95_ms']:.4f}ms)"
        )
        self.assertGreater(r_undo['top1'], r_base['top1'])
        self.assertGreater(r_undo['corr_top1'], r_ctx['corr_top1'])
        self.assertEqual(degraded, 0)
        self.assertEqual(r_undo['top1'], r_undo['total'])

    def test_unilateral_correction_preserves_unseen_context(self):
        """Codex long-term regression: 3 corrections under one context must not hijack an unseen context."""
        mem = rerank.PersonalMemory()
        page = ['模型', '明显', '面向', '描写', '民心']
        t = 3000.0
        for _ in range(3):
            mem.record('mx', '模型', '这个问题很', now=t)
            mem.unrecord('mx', '模型', '这个问题很')
            mem.record('mx', '明显', '这个问题很', now=t + 0.5)
            t += 10.0

        top_problem, _ = _top_word('mx', page, '你看这个问题很', mem, t)
        top_ai, _ = _top_word('mx', page, '最近在研究人工智能', mem, t)
        self.assertEqual(top_problem, '明显')
        self.assertEqual(top_ai, '模型')

    def test_staged_disk_commit_dropped_on_undo_and_on_learning_off(self):
        svc = ime_mod.SuixieTextService(object())
        svc.options = {'ai': 0, 'mode': 2, 'count': 5, 'learning': 1, 'context': 128, 'rerank': 1, 'sentences': 0}
        svc._habits_restored = True
        svc.keyboardOpen = True
        svc.rime = _StubRime()
        svc.setCommitString = lambda s: None
        svc.setCompositionString = lambda s: None
        svc.setCompositionCursor = lambda i: None
        svc.setCandidateList = lambda xs: None
        svc.setCandidateCursor = lambda i: None
        svc.setShowCandidates = lambda b: None
        svc.customizeUI = lambda **kw: None
        svc.setSelKeys = lambda s: None

        enqueued_habits = []
        enqueued_phrases = []
        svc._habits.enqueue = lambda w: enqueued_habits.append(w)
        svc._code_prefs.enqueue = lambda c, w, h: None
        svc._learn_committed = lambda w: enqueued_phrases.append(w)

        svc.context = '我觉得人工智能'
        svc.last_commit = time.monotonic()
        # Accidental #1 ("明显") -> staged, NOT yet enqueued to disk.
        svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        svc.onKeyDown(_KeyEvent(ord('1'), ord('1')))
        self.assertEqual(enqueued_habits, [])
        self.assertEqual(enqueued_phrases, [])

        # Full backspace undo + same-code reselect #2 ("模型") -> "明显" is dropped from disk too.
        for _ in range(2):
            svc.filterKeyDown(_KeyEvent(ime_mod.VK_BACK))
        svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        svc.onKeyDown(_KeyEvent(ord('2'), ord('2')))
        svc.onDeactivate()
        self.assertEqual(enqueued_habits, ['模型'])
        self.assertEqual(enqueued_phrases, ['模型'])

        # Turning off learning discards any staged disk write.
        enqueued_habits.clear()
        svc.rime = _StubRime()
        svc._active = True
        svc.onKeyDown(_KeyEvent(ord('M'), ord('m')))
        svc.onKeyDown(_KeyEvent(ord('X'), ord('x')))
        svc.onKeyDown(_KeyEvent(ord('1'), ord('1')))
        self.assertIsNotNone(svc._pending_disk_commit)
        svc.options['learning'] = 0
        svc._flush_pending_disk_commit()
        self.assertEqual(enqueued_habits, [])

    def test_single_letter_d_prior_is_monotonic_and_yields_to_high_conf_ai(self):
        mem = rerank.PersonalMemory()
        mem.restore_code_counts([('d', '的', 41)])
        rime_d = ['的', '到', '大', '地', '但', '得', '对', '多']
        # Monotonicity: AI giving '的' 1% must NEVER rank '的' lower than AI giving 0%.
        out_no_de = rerank.rerank([['都', 0.25], ['对', 0.10], ['到', 0.05]], rime_d,
                                  code='d', syllable=False, count=8, context='我觉得这个',
                                  memory=mem, learning_on=True, dynamic=True, preedit='d')
        out_1pct_de = rerank.rerank([['都', 0.25], ['的', 0.01], ['对', 0.10], ['到', 0.05]], rime_d,
                                    code='d', syllable=False, count=8, context='我觉得这个',
                                    memory=mem, learning_on=True, dynamic=True, preedit='d')
        top_no_de = out_no_de[0][0] if isinstance(out_no_de[0], list) else out_no_de[0]
        top_1pct = out_1pct_de[0][0] if isinstance(out_1pct_de[0], list) else out_1pct_de[0]
        self.assertEqual(top_no_de, '的')
        self.assertEqual(top_1pct, '的')
        # High-confidence AI (>= 35%) still wins #1 while '的' stays near top.
        out_high = rerank.rerank([['都', 0.40], ['的', 0.01], ['对', 0.10], ['到', 0.05]], rime_d,
                                 code='d', syllable=False, count=8, context='我觉得这个',
                                 memory=mem, learning_on=True, dynamic=True, preedit='d')
        top_high = out_high[0][0] if isinstance(out_high[0], list) else out_high[0]
        self.assertEqual(top_high, '都')
        # Low-confidence single-letter 'd' must NOT strip '的''s Rime rank score and let lower-prob '打'/'对' overtake it.
        low_ai = [['登录', 0.0024], ['的', 0.00238], ['代码', 0.00168], ['对', 0.0015], ['打', 0.00139]]
        for rime_order in (['打', '的', '对', '大', '都'], ['的', '打', '对', '大', '都'], ['的', '对', '打', '大', '都']):
            out_low = rerank.rerank(
                low_ai, rime_order, code='d', syllable=False, count=8,
                context='手感还是有点差。mlp', memory=rerank.PersonalMemory(),
                learning_on=True, dynamic=True, preedit='d',
            )
            top_low = out_low[0][0] if isinstance(out_low[0], list) else out_low[0]
            self.assertEqual(top_low, '的', f'Failed for rime_order={rime_order}: {out_low[:3]}')

    def test_single_initial_chinese_preserved_when_ai_returns_ascii_only(self):
        """ASCII-only AI reply must not wipe out non-empty Chinese Rime page for single initials."""
        cases = [
            ('d', ['的', '大', '对', '都', '到'], [[' do', 0.03]], '的', 'do'),
            ('w', ['我', '为', '无', '问', '完'], [[' wo', 0.03]], '我', 'wo'),
            ('s', ['是', '说', '上', '时', '所'], [[' so', 0.03]], '是', 'so'),
        ]
        for code, rime_page, ai_ascii, zh_top, en_top in cases:
            with self.subTest(mode='zh_context', code=code):
                out_zh = rerank.rerank(ai_ascii, rime_page, code=code, syllable=False, count=5,
                                       context='这是我', learning_on=False, dynamic=True, preedit=code)
                words_zh = [x[0].lstrip() if isinstance(x, list) else x.lstrip() for x in out_zh]
                self.assertIn(zh_top, words_zh)
                self.assertEqual(words_zh[0], zh_top, (code, out_zh))
                self.assertTrue(all(w in words_zh for w in rime_page[:2]), (code, out_zh))

            with self.subTest(mode='en_context', code=code):
                out_en = rerank.rerank(ai_ascii, rime_page, code=code, syllable=False, count=5,
                                       context='I want to ', learning_on=False, dynamic=True, preedit=code)
                words_en = [x[0].lstrip() if isinstance(x, list) else x.lstrip() for x in out_en]
                self.assertEqual(words_en[0], en_top, (code, out_en))

        # End-to-end IME commit check: Chinese context + 'd' + ASCII-only AI -> Space commits '的';
        # explicit Shift+D still enters eng_mode.
        class _MiniDRime:
            def __init__(self):
                self.buf = ''
            def step(self, sym, mode=2, count=5, learning=True):
                if sym == 'clear':
                    self.buf = ''
                    return '', '', []
                if 49 <= sym <= 56:
                    page = {'d': ['的', '大', '对', '都', '到'], 'de': ['的', '地', '得'], 'da': ['大', '打']}.get(self.buf, ['的'])
                    w = page[min(sym - 49, len(page) - 1)]
                    self.buf = ''
                    return w, '', []
                if 97 <= sym <= 122:
                    self.buf += chr(sym)
                    page = {'d': ['的', '大', '对', '都', '到'], 'de': ['的', '地', '得'], 'da': ['大', '打']}.get(self.buf, ['的'])
                    return '', self.buf, page
                return '', self.buf, []
            def close(self):
                pass

        svc = ime_mod.SuixieTextService(object())
        svc.options = {'ai': 1, 'mode': 2, 'count': 5, 'learning': 0, 'context': 128, 'rerank': 1, 'sentences': 0}
        svc._habits_restored = True
        svc.keyboardOpen = True
        svc.rime = _MiniDRime()
        svc.committed = []
        svc.setCommitString = lambda s: svc.committed.append(s)
        svc.setCompositionString = lambda s: None
        svc.setCompositionCursor = lambda i: None
        svc.setCandidateList = lambda xs: None
        svc.setCandidateCursor = lambda i: None
        svc.setShowCandidates = lambda b: None
        svc.customizeUI = lambda **kw: None
        svc.setSelKeys = lambda s: None

        svc.context = '这是我'
        svc.last_commit = time.monotonic()
        svc.initials = {'d': [[' do', 0.03]]}
        svc.onKeyDown(_KeyEvent(ord('D'), ord('d')))
        self.assertIn('的', svc.words)
        self.assertEqual(svc.words[0], '的')
        svc.onKeyDown(_KeyEvent(ime_mod.VK_SPACE, ord(' ')))
        self.assertEqual(svc.committed[-1], '的')

        # Explicit Shift+D still enters English mode.
        svc.onKeyDown(_KeyEvent(ord('D'), ord('D'), shift=True))
        self.assertTrue(svc.eng_mode)
        self.assertEqual(svc.words[0], 'D')


if __name__ == '__main__':
    unittest.main()
