import json, queue, sys, tempfile, threading, time
from pathlib import Path

import _paths

_paths.setup()
import learning, preferences
from input_methods.suixie import ime, habits, rerank

# 1. Pure unit test for rerank + missing prob + tie-preserving + intent + personal memory
mem = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
now = 1000.0
# Missing AI probability on Rime multi-token word should NOT be eliminated
out = rerank.rerank([['的时候', 0.01], ['的', 0.002], ['的状态', 0.00001]], ['的', '得', '地', '的确'],
                    code='de', syllable=True, count=5, memory=mem, learning_on=False, now=now)
words = [x[0] if isinstance(x, list) else x for x in out]
assert words[:3] == ['的', '的时候', '得'], out
assert '的状态' not in words
# Real AI prob preserved only for AI items, never fabricated for Rime-only items
assert isinstance(out[1], list) and out[1][1] == 0.01
assert isinstance(out[2], str) and out[2] == '得'

# Regression: learning_off on 'de' must NOT be squeezed out by pure-English 'Dear'
for syl_flag in (True, False):
    out_de = rerank.rerank([['Dear', 0.05]], ['的', '得', '地', '的确'],
                           code='de', syllable=syl_flag, count=5, learning_on=False, now=now)
    words_de = [x[0] if isinstance(x, list) else x for x in out_de]
    assert words_de[0] == '的' and '得' in words_de and '地' in words_de, (syl_flag, out_de)

out_de_mix = rerank.rerank([['的', 0.002], ['Dear', 0.05]], ['的', '得', '地'],
                           code='de', syllable=True, count=5, learning_on=False, now=now)
words_de_mix = [x[0] if isinstance(x, list) else x for x in out_de_mix]
assert words_de_mix[0] == '的' and '得' in words_de_mix and '地' in words_de_mix, out_de_mix

# Regression: real pinyin coverage scoring for full, abbreviated (简拼), and mixed (混拼)
assert rerank._pinyin_match('我觉得', 'wojuede', None, False, True) > rerank._pinyin_match('我', 'wojuede', None, False, True)
assert rerank._pinyin_match('我觉得', 'wjd', None, False, True) > rerank._pinyin_match('我的', 'wjd', None, False, True)
assert rerank._pinyin_match('测一下', 'ceyx', None, False, True) > rerank._pinyin_match('测试', 'ceyx', None, False, True)
assert rerank._pinyin_match('功能', 'gongn', None, False, True) > 0.85
assert rerank._pinyin_match('苹果', 'wjd', None, False, True) == 0.0

out_cov = rerank.rerank([['苹果', 0.20], ['我觉得', 0.005]], ['我觉得', '文件袋'],
                        code='wjd', syllable=False, count=5, learning_on=False, now=now)
assert (out_cov[0][0] if isinstance(out_cov[0], list) else out_cov[0]) == '我觉得', out_cov

# Low-prob (<0.01%) ASCII noise like 'bied' must not hide Rime Chinese candidates
out_bied = rerank.rerank([[' bied', 9.8e-8], [' biedt', 3.0e-8], [' bieden', 9.0e-9]], ['别的', '别动', '别的了'],
                         code='bied', syllable=False, count=5, context='看一下', memory=mem, learning_on=False, now=now)
assert out_bied == ['别的', '别动', '别的了'], out_bied

# Repeatedly selected page-2 character like '氢' for 'qing' is recalled onto page 1 and promoted
mem_q = rerank.PersonalMemory()
mem_q.record('qing', '氢', now=now)
out_q1 = rerank.rerank([], ['请', '清', '情', '轻', '青', '庆', '晴', '倾'],
                       code='qing', syllable=True, count=8, memory=mem_q, learning_on=True, now=now + 1)
assert '氢' not in out_q1  # single accidental hit does not pollute page 1
mem_q.record('qing', '氢', now=now + 2)
mem_q.record('qing', '氢', now=now + 3)
out_q3 = rerank.rerank([], ['请', '清', '情', '轻', '青', '庆', '晴', '倾'],
                       code='qing', syllable=True, count=8, memory=mem_q, learning_on=True, now=now + 4)
assert out_q3[0] == '请' and '氢' in out_q3[:5], out_q3

# Single-initial 'd' fallback: weak AI ('打' 4.8%) yields to '的', strong AI ('对' 20%) stays #1 with '的' #2
out_d_weak = rerank.rerank(
    [['打', 0.048], ['打的', 0.015], ['打个', 0.013], ['当然', 0.00689]], [],
    code='d', syllable=False, count=8, memory=mem_q, learning_on=True, now=now + 5,
)
words_d_weak = [x[0] if isinstance(x, list) else x for x in out_d_weak]
assert words_d_weak[0] == '的' and words_d_weak[1] == '打', out_d_weak

out_d_strong = rerank.rerank(
    [['对', 0.20], ['打', 0.02]], [],
    code='d', syllable=False, count=8, memory=mem_q, learning_on=True, now=now + 5,
)
words_d_strong = [x[0] if isinstance(x, list) else x for x in out_d_strong]
assert words_d_strong[0] == '对' and words_d_strong[1] == '的', out_d_strong

# mode=2 non-empty rime_page single-initial 'd' behaves identically (weak AI yields #1 to '的', strong AI stays #1)
out_d_m2_weak = rerank.rerank(
    [['打', 0.048], ['打的', 0.015], ['当时', 0.0018]], ['的', '到', '大', '地', '但'],
    code='d', syllable=False, count=8, memory=mem_q, learning_on=False, now=now + 5,
)
words_d_m2_weak = [x[0] if isinstance(x, list) else x for x in out_d_m2_weak]
assert words_d_m2_weak[0] == '的' and words_d_m2_weak[1] == '打', out_d_m2_weak

out_d_m2_strong = rerank.rerank(
    [['对', 0.20], ['打', 0.02]], ['的', '到', '大', '地', '但'],
    code='d', syllable=False, count=8, memory=mem_q, learning_on=False, now=now + 5,
)
words_d_m2_strong = [x[0] if isinstance(x, list) else x for x in out_d_m2_strong]
assert words_d_m2_strong[0] == '对' and words_d_m2_strong[1] == '的', out_d_m2_strong

# Single-initial 2-char fallback is decoupled from learning_on and yields to personal 3x preference
out_z_off = rerank.rerank([['找', 0.03]], [], code='z', syllable=False, count=8, memory=mem_q, learning_on=False, now=now + 5)
words_z_off = [x[0] if isinstance(x, list) else x for x in out_z_off]
assert '在' in words_z_off[:2] and '这' in words_z_off[:5], out_z_off

for _ in range(3):
    mem_q.record('z', '这', now=now + 6)
out_z_pref = rerank.rerank([['找', 0.03]], [], code='z', syllable=False, count=8, memory=mem_q, learning_on=True, now=now + 7)
words_z_pref = [x[0] if isinstance(x, list) else x for x in out_z_pref]
assert words_z_pref.index('这') < words_z_pref.index('在'), out_z_pref

# 2-4 letter abbreviated pinyin uses PersBoost weights and protects Rime #1 in Top-5 under low AI confidence
assert rerank._intent_weights('jh', False, ['就行', '计划'], [['就会', 0.01]]) == (0.40, 0.20, 0.15, 0.15, 0.06, 0.04)
out_jh = rerank.rerank(
    [['就会', 0.002], ['机会', 0.0018], ['计划', 0.0015], ['结合', 0.0012], ['交互', 0.001]],
    ['就行', '计划', '机会', '集合', '交互'],
    code='jh', syllable=False, count=8, context='我觉得这样', memory=mem_q, learning_on=False, now=now + 7,
)
words_jh = [x[0] if isinstance(x, list) else x for x in out_jh]
assert '就行' in words_jh[:5], out_jh

# Low-confidence Rime #1 guard: respects count=4, rescues Rime #1 to slot 5 for count=5/8 without duplicates, skips when AI conf >= 0.35
_ai_low = [['计划', 0.0050], ['机会', 0.0049], ['结合', 0.0048], ['交互', 0.0047], ['结婚', 0.0046], ['几何', 0.0045]]
_rp_jh = ['就行', '计划', '机会', '结合', '交互', '结婚', '几何', '激活']
out_jh4 = rerank.rerank(_ai_low, _rp_jh, code='jh', syllable=False, count=4, context='我觉得这样', memory=mem_q, learning_on=False, now=now + 7)
assert len(out_jh4) == 4 and '就行' not in [x[0] if isinstance(x, list) else x for x in out_jh4], out_jh4

out_jh5 = rerank.rerank(_ai_low, _rp_jh, code='jh', syllable=False, count=5, context='我觉得这样', memory=mem_q, learning_on=False, now=now + 7)
words_jh5 = [x[0] if isinstance(x, list) else x for x in out_jh5]
assert len(words_jh5) == 5 and len(set(words_jh5)) == 5 and words_jh5[4] == '就行', out_jh5

out_jh8 = rerank.rerank(_ai_low, _rp_jh, code='jh', syllable=False, count=8, context='我觉得这样', memory=mem_q, learning_on=False, now=now + 7)
words_jh8 = [x[0] if isinstance(x, list) else x for x in out_jh8]
assert len(words_jh8) == 8 and len(set(words_jh8)) == 8 and words_jh8[4] == '就行', out_jh8

out_jh_conf = rerank.rerank(
    [['就会', 0.04], ['机会', 0.03], ['计划', 0.02], ['结合', 0.015], ['交互', 0.012]],
    ['就行', '计划', '机会', '集合', '交互'],
    code='jh', syllable=False, count=8, context='我觉得这样', memory=mem_q, learning_on=False, now=now + 7,
)
words_jh_conf = [x[0] if isinstance(x, list) else x for x in out_jh_conf]
assert words_jh_conf.index('就行') >= 5, out_jh_conf

# 2. Context-dependent personal memory: mx after 人工智能 -> 模型, after 这个问题很 -> 明显
for _ in range(3):
    mem.record('mx', '模型', context='人工智能', now=now)
    mem.record('mx', '明显', context='这个问题很', now=now)

out_ai = rerank.rerank([['模型', 0.02], ['明显', 0.02]], ['明显', '模型', '明星'],
                       code='mx', syllable=False, count=5, context='人工智能', memory=mem, learning_on=True, now=now + 1)
out_prob = rerank.rerank([['模型', 0.02], ['明显', 0.02]], ['明显', '模型', '明星'],
                         code='mx', syllable=False, count=5, context='这个问题很', memory=mem, learning_on=True, now=now + 1)
assert (out_ai[0][0] if isinstance(out_ai[0], list) else out_ai[0]) == '模型', out_ai
assert (out_prob[0][0] if isinstance(out_prob[0], list) else out_prob[0]) == '明显', out_prob

# Learning off ignores personal memory
out_off = rerank.rerank([['明星', 0.05], ['模型', 0.02]], ['明星', '模型'],
                        code='mx', syllable=False, count=5, context='人工智能', memory=mem, learning_on=False, now=now + 1)
assert (out_off[0][0] if isinstance(out_off[0], list) else out_off[0]) == '明星', out_off

# Restore counts without context
mem_restored = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
mem_restored.restore_counts([('我觉得', 6)], now=now)
assert not mem_restored.ctx_entries
assert mem_restored.score('wjd', '我觉得', context='', now=now + 1)[0] > 0.0
assert mem_restored.score('wojuede', '我觉得', context='任意上下文', now=now + 1)[0] > 0.0

# Restore code_counts separates long-term frequency from short-term recency and ignores context
mem_code = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
mem_code.restore_code_counts([('jh', '就行', 3)])
assert not mem_code.ctx_entries
freq_jh, rec_jh = mem_code.score('jh', '就行', context='任意上下文', now=now + 10)
assert freq_jh > 0.0 and rec_jh == 0.0, (freq_jh, rec_jh)

# Global + code restore must NOT double-count hits
m_g = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
m_g.restore_counts([('我觉得', 2)])
m_c = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
m_c.restore_code_counts([('wjd', '我觉得', 2)])
m_both = rerank.PersonalMemory(max_entries=16, max_ctx=16, tau=300.0)
m_both.restore_counts([('我觉得', 2)])
m_both.restore_code_counts([('wjd', '我觉得', 2)])
assert m_g.score('wjd', '我觉得', now=now) == m_c.score('wjd', '我觉得', now=now) == m_both.score('wjd', '我觉得', now=now)
assert m_both.score('wjd', '我觉得', now=now)[1] == 0.0

# High-frequency full-pinyin / restored global words auto-backfill into 2-4 letter initial recall
mem_bf = rerank.PersonalMemory(max_entries=32, max_ctx=16, tau=300.0)
mem_bf.record('houxuanci', '候选词', now=now)
assert '候选词' not in mem_bf.recall('hxc', min_hits=2)  # single hit does not backfill
mem_bf.record('houxuanci', '候选词', now=now + 1)
assert '候选词' in mem_bf.recall('hxc', min_hits=2)
out_hxc = rerank.rerank(
    [], ['滑雪场', '华西村', '含羞草', '好下场', '海鲜城', '黄晓春', '红星村', '核心层'],
    code='hxc', syllable=False, count=8, memory=mem_bf, learning_on=True, now=now + 2,
)
assert '候选词' in out_hxc[:5], out_hxc

# Polyphone backfill: 微调 (wei tiao / wei diao) -> recalls on 'wt'
mem_bf.record('weitiao', '微调', now=now + 2)
mem_bf.record('weitiao', '微调', now=now + 3)
assert '微调' in mem_bf.recall('wt', min_hits=2)

# Restored global counts (e.g. from habits.FILE after restart) also backfill initials with recency=0
mem_bf2 = rerank.PersonalMemory(max_entries=32, max_ctx=16, tau=300.0)
mem_bf2.restore_counts([('优化一下', 3), ('测一下', 3)])
assert '优化一下' in mem_bf2.recall('yhyx', min_hits=2)
assert '测一下' in mem_bf2.recall('cyx', min_hits=2)
assert mem_bf2.score('yhyx', '优化一下', now=now + 10)[1] == 0.0
out_yhyx = rerank.rerank(
    [], ['有何影响', '一呼一吸', '有好印象', '又黄又稀', '又黑又小'],
    code='yhyx', syllable=False, count=5, memory=mem_bf2, learning_on=True, now=now + 10,
)
assert '优化一下' in out_yhyx[:5], out_yhyx

# Clear invalidates personal memory immediately
mem.clear()
assert not mem.entries and not mem.ctx_entries

# 3. Rerank own latency P95 < 1ms over 600 calls
lats = []
for _ in range(600):
    t0 = time.perf_counter()
    rerank.rerank([['我觉得', 0.05], ['我决定', 0.02], ['我记得', 0.01]], ['我觉得', '文件袋', '文具店', '我记得', '我决定'],
                  code='wjd', syllable=False, count=5, context='现在', memory=mem, learning_on=True, now=now)
    lats.append((time.perf_counter() - t0) * 1000)
p95 = sorted(lats)[int(0.95 * (len(lats) - 1))]
assert p95 < 1.0, f'rerank P95 too high: {p95:.3f}ms'

# 4. Preferences persistence for rerank switch + IME integration in isolated temp dir
orig_habits_file = habits.FILE
orig_code_file = habits.CODE_FILE
orig_pv_root = ime.personal_vocab.ROOT
orig_pv_file = ime.personal_vocab.FILE
orig_uw_file = ime.user_words.FILE
orig_settings = ime.SETTINGS
orig_pref_file = preferences.FILE
orig_learn_data = learning.DATA
orig_learn_hist = learning.HISTORY
orig_learn_link = learning.LINK
orig_worker = ime._worker


class SlowMock(ime.Bridge):
    """Real Bridge subclass so isinstance(..., Bridge) and ready.is_set() trigger the 15ms timeout path."""

    def __init__(self):
        self.jobs = queue.Queue(maxsize=1)
        self.submit_lock = threading.Lock()
        self.ready = threading.Event()
        self.ready.set()
        self.calls = []
        self.last_queue = None

    def submit(self, payload):
        self.calls.append(payload)
        self.last_queue = queue.Queue()  # never populated -> triggers 15ms timeout fallback
        return self.last_queue


try:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        preferences.FILE = d / 'prefs.json'
        preferences.save({'rerank': 0, 'learning': 1})
        assert preferences.read()['rerank'] == 0
        preferences.save({'rerank': 1})
        assert preferences.read()['rerank'] == 1
        assert preferences.clean({})['rerank'] == 1

        pv_dir = d / 'pv'
        pv_dir.mkdir(exist_ok=True)
        ime.personal_vocab.ROOT = pv_dir
        ime.personal_vocab.FILE = pv_dir / 'personal_vocab.json'
        ime.user_words.FILE = ime.personal_vocab.FILE
        habits.FILE = d / 'habits.dpapi'
        habits.CODE_FILE = d / 'code_prefs.dpapi'
        learning.DATA = d / 'learning_samples.dpapi'
        learning.HISTORY = d / 'trained_samples.dpapi'
        learning.LINK = d / 'learning_document.dpapi'
        ime.SETTINGS = d / 'cfg.json'
        ime.SETTINGS.write_text(json.dumps(dict(learning=1, sentences=1, ai=1, probability=1, count=5, rerank=1)))

        mock = SlowMock()
        ime._worker = mock
        s = ime.SuixieTextService(object())
        for _sp in (s._shadow.stats_path, s._shadow.events_path, s._shadow.weights_path, s._shadow.feat_cache_path):
            assert Path(_sp).resolve().is_relative_to(d.resolve()), f'Shadow path leaked: {_sp}'
        assert s._shadow.online is None
        s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))

        def press_on(svc, k, ch='', up=True):
            st = [0] * 256
            def run(m):
                return svc.handleRequest(dict(method=m, keyCode=k, charCode=ord(ch) if ch else 0,
                                              repeatCount=1, scanCode=0, isExtended=False, keyStates=st))
            if not run('filterKeyDown')['return']:
                if up and run('filterKeyUp')['return']:
                    run('onKeyUp')
                return None
            r = run('onKeyDown')
            if r.get('commitString'):
                svc.handleRequest(dict(method='onCompositionTerminated', forced=False))
            if up and run('filterKeyUp')['return']:
                run('onKeyUp')
            return r.get('commitString')

        def press(k, ch='', up=True):
            return press_on(s, k, ch, up)

        # Timeout fallback actually exercises Bridge.submit -> 15ms timeout -> Rime candidates
        t_spell0 = time.perf_counter()
        for c in b'WJD':
            press(c)
        spell_ms = (time.perf_counter() - t_spell0) * 1000
        assert any(isinstance(c, dict) and c.get('spelling') == 'wjd' for c in mock.calls), mock.calls
        assert spell_ms >= 12.0, f'expected real 15ms timeout path, took {spell_ms:.2f}ms'
        assert s.words[0] == '我觉得' and not s.initial_menu

        # Late reply arriving after timeout is ignored
        mock.last_queue.put({'items': [['晚间档', 0.99]], 'syllable': False})
        assert s.words[0] == '我觉得'

        assert press(32) == '我觉得'
        assert s.memory.entries.get(('wjd', '我觉得'), [0])[0] == 1

        # Enter and period preserve PersonalMemory (flush_sentence must not reset memory)
        press(0x0D)  # VK_RETURN
        assert s.memory.entries.get(('wjd', '我觉得'), [0])[0] == 1
        press(ord('W'))
        press(ord('O'))
        press(32)
        press(0xBE)  # '.' -> '。' triggers append_sentence(..., end=True) -> flush_sentence()
        assert s.memory.entries.get(('wjd', '我觉得'), [0])[0] == 1

        # Native selection indices preserved for Rime words even when wrapped with AI probs
        for c in b'DE':
            press(c)
        assert s.rime_page and s.rime_page[0] == '的'
        target_idx = 1 if len(s.rime_page) > 1 else 0
        target_word = s.rime_page[target_idx]
        s.display([s.rime_page[0], ['Dear', 0.05], [target_word, 0.02]])
        assert s.initial_menu is True
        assert s.native_indices == [0, None, target_idx], s.native_indices
        assert press(ord('3')) == target_word

        # Async habits persistence flushes to disk without saving context
        assert s._habits.flush(10.0)
        assert habits.FILE.exists()
        raw_habits = habits.FILE.read_text(encoding='utf8')
        assert '人工智能' not in raw_habits and 'wjd' not in raw_habits

        # Turning learning off stops updating memory and habits
        ime.SETTINGS.write_text(json.dumps(dict(learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        s.sync()
        mem_before = s.memory.entries.get(('wjd', '我觉得'), [0])[0]
        counts_before = habits.counts()
        for c in b'WJD':
            press(c)
        assert press(32) == '我觉得'
        assert s._habits.flush(2.0)
        assert s.memory.entries.get(('wjd', '我觉得'), [0])[0] == mem_before
        assert habits.counts() == counts_before

        # Clearing habits file invalidates in-memory table via sync() WITHOUT force=True or touching SETTINGS
        habits.FILE.unlink()
        s.sync()
        assert not s.memory.entries and not s.memory.ctx_entries

        # Rollback switch works
        s.options['rerank'] = 0
        s.rime_page = ['的', '得', '地']
        res = s.mixed_candidates([['的时候', 0.01]], True)
        assert res[0] == '的' and res[1][0] == '的时候'

        # Re-enable learning, record with context, deactivate, and verify recovery without context
        ime.SETTINGS.write_text(json.dumps(dict(learning=1, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        s.sync()
        s.clear()
        s.context = '人工智能'
        s.last_commit = time.monotonic()
        for c in b'WJD':
            press(c)
        assert press(32) == '我觉得'
        assert s.memory.ctx_entries
        s.onDeactivate()

        assert habits.FILE.exists()
        ranked = dict(habits.ranked())
        assert ranked.get('我觉得', 0) >= 1

        # Async global habits restore: onActivate & first Chinese input return immediately before background load finishes
        orig_ranked = habits.ranked
        load_started, load_gate = threading.Event(), threading.Event()
        def paused_ranked():
            load_started.set()
            load_gate.wait(5.0)
            return orig_ranked()
        habits.ranked = paused_ranked
        try:
            s2 = ime.SuixieTextService(object())
            s2.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
            assert load_started.wait(2.0)
            # First Chinese input works immediately while habits.ranked() is still blocked in background
            for c in b'WJD':
                press_on(s2, c)
            assert s2.words and s2.words[0] == '我觉得', s2.words
            s2.clear()
            load_gate.set()
            s2._restore_thread.join(timeout=5.0)
            # Normal sync() (without SETTINGS mtime change) picks up the completed background restore
            s2.sync()
            assert not s2.memory.ctx_entries
            assert s2.memory.score('wjd', '我觉得')[0] > 0.0
            s2.onDeactivate()

            # Stale background restore is discarded if learning is turned off before it finishes
            load_started.clear(); load_gate.clear()
            s2b = ime.SuixieTextService(object())
            s2b.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
            assert load_started.wait(2.0)
            ime.SETTINGS.write_text(json.dumps(dict(learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1)))
            s2b.sync()
            load_gate.set()
            s2b._restore_thread.join(timeout=5.0)
            s2b.sync()
            assert s2b.memory.score('wjd', '我觉得')[0] == 0.0
            s2b.onDeactivate()
            ime.SETTINGS.write_text(json.dumps(dict(learning=1, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        finally:
            load_gate.set()
            habits.ranked = orig_ranked

        # (code, word) persistence test: 1 hit not written; 2+ hits written for both Rime and AI without double count or context
        habits.FILE.unlink(missing_ok=True)
        habits.CODE_FILE.unlink(missing_ok=True)
        s3 = ime.SuixieTextService(object())
        s3.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
        s3.context = '人工智能'
        s3.last_commit = time.monotonic()
        for c in b'WJD':
            press_on(s3, c)
        assert press_on(s3, 32) == '我觉得'
        assert s3._code_prefs.flush(2.0)
        assert not habits.CODE_FILE.exists()  # single hit must not persist

        # Second Rime commit on 'wjd' -> count 2 persists
        for c in b'WJD':
            press_on(s3, c)
        assert press_on(s3, 32) == '我觉得'

        # Two AI commits on 'jh' -> '就行' (without double-counting)
        for _ in range(2):
            for c in b'JH':
                press_on(s3, c)
            s3.display([['就行', 0.05], '计划'])
            assert s3.initial_menu and s3.native_indices[0] is None
            assert press_on(s3, 32) == '就行'
        assert s3._code_prefs.flush(2.0)
        assert habits.CODE_FILE.exists()
        raw_cp = habits.CODE_FILE.read_text(encoding='utf8')
        assert '人工智能' not in raw_cp
        cp_map = {(c, w): h for c, w, h in habits.code_counts()}
        assert cp_map.get(('wjd', '我觉得')) == 2 and cp_map.get(('jh', '就行')) == 2, cp_map
        s3.onDeactivate()

        # Restored in fresh service: has frequency > 0 and recency == 0.0, suppressed when learning=0
        s4 = ime.SuixieTextService(object())
        s4.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
        f_wjd, r_wjd = s4.memory.score('wjd', '我觉得')
        assert f_wjd > 0.0 and r_wjd == 0.0, (f_wjd, r_wjd)
        assert '就行' in s4.memory.recall('jh', min_hits=2)

        ime.SETTINGS.write_text(json.dumps(dict(learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        s4.sync()
        for c in b'JH':
            press_on(s4, c)
        res_off = s4.mixed_candidates([['计划', 0.05]], False)
        assert '就行' not in [x[0] if isinstance(x, list) else x for x in res_off]

        # Re-enable learning, verify scope (ASCII excluded, single-initial & full-pinyin Chinese included) & cross-restart 1+1
        ime.SETTINGS.write_text(json.dumps(dict(learning=1, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        s4.sync()
        for _ in range(2):
            for c in b'PYTH':
                press_on(s4, c)
            s4.display([['python', 0.2]])
            assert press_on(s4, 32) == 'python'
        for code_b, word_zh in ((b'Z', '这'), (b'QING', '氢')):
            for _ in range(2):
                for c in code_b:
                    press_on(s4, c)
                s4.display([word_zh])
                assert press_on(s4, 32) == word_zh
        for c in b'CS':
            press_on(s4, c)
        s4.display(['测试'])
        assert press_on(s4, 32) == '测试'
        assert s4._code_prefs.flush(2.0)
        cp_scope = {(c, w): h for c, w, h in habits.code_counts()}
        assert ('pyth', 'python') not in cp_scope
        assert cp_scope.get(('z', '这')) == 2 and cp_scope.get(('qing', '氢')) == 2, cp_scope
        assert ('cs', '测试') not in cp_scope
        s4.onDeactivate()

        # Cross-restart 1+1 hit stays below threshold (only persists when hits >= 2 in session)
        s5 = ime.SuixieTextService(object())
        s5.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
        assert s5.memory.entries.get(('cs', '测试')) is None
        for c in b'CS':
            press_on(s5, c)
        s5.display(['测试'])
        assert press_on(s5, 32) == '测试'
        assert s5._code_prefs.flush(2.0)
        assert ('cs', '测试') not in {(c, w): h for c, w, h in habits.code_counts()}

        # Delete CODE_FILE -> stale writer must not recreate, stays cleared across restart
        habits.CODE_FILE.unlink()
        s5.sync()
        assert not s5.memory.entries
        assert s5._code_prefs.flush(2.0)
        assert not habits.CODE_FILE.exists()

        # Pre-first-write clear race: in-flight async write invalidated when learning flips off before CODE_FILE exists
        assert not habits.CODE_FILE.exists()
        started, gate = threading.Event(), threading.Event()
        orig_build = s5._code_prefs._build_payload
        def paused_build(target, batch):
            started.set()
            gate.wait(2.0)
            return orig_build(target, batch)
        s5._code_prefs._build_payload = paused_build
        s5._code_prefs.enqueue('jh', '就行', 2)
        assert started.wait(2.0)
        ime.SETTINGS.write_text(json.dumps(dict(learning=0, sentences=0, ai=1, probability=1, count=5, rerank=1)))
        s5.sync()
        gate.set()
        assert s5._code_prefs.flush(2.0)
        assert not habits.CODE_FILE.exists()
        s5.onDeactivate()
        assert not habits.CODE_FILE.exists()
finally:
    habits.FILE = orig_habits_file
    habits.CODE_FILE = orig_code_file
    ime.personal_vocab.ROOT = orig_pv_root
    ime.personal_vocab.FILE = orig_pv_file
    ime.user_words.FILE = orig_uw_file
    ime.SETTINGS = orig_settings
    preferences.FILE = orig_pref_file
    learning.DATA = orig_learn_data
    learning.HISTORY = orig_learn_hist
    learning.LINK = orig_learn_link
    ime._worker = orig_worker

print(f'PASS test_rerank (rerank_p95={p95:.4f}ms)')
