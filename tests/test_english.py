"""Unit and integration tests for English composing, context bias, and built-in dictionary."""
import queue
import sys
import tempfile
import time
from pathlib import Path

import _paths
_paths.setup(sys.argv[1] if len(sys.argv) > 1 else None)

from input_methods.suixie import en_dict, ime, rerank


# 1. Built-in English dictionary prefix lookup and case adaptation
assert en_dict.lookup('configur')[0] == 'configuration'
assert 'authentication' in en_dict.lookup('authenti')
assert en_dict.lookup('kubern')[0] == 'Kubernetes'
assert en_dict.lookup('Pyth')[0] == 'Python'
assert en_dict.lookup('CONFIG')[0] == 'CONFIG' and 'CONFIGURATION' in en_dict.lookup('CONFIG')
assert en_dict.lookup('iO')[0] == 'iOS'
assert en_dict.lookup('GitH')[0] == 'GitHub'

# 2. English context detector (pure English vs isolated English term in Chinese)
for ctx in ('I want to ', 'Hello, ', 'use Python ', 'I ', 'a ', '用 GitHub Actions '):
    assert en_dict.is_english_context(ctx), ctx
for ctx in ('', '我觉得', '这是A', '第1个', '你好，', '这个 API ', '用 Python ', '看 GitHub '):
    assert not en_dict.is_english_context(ctx), ctx

# 3. Rerank: English context prefers English over ambiguous Chinese syllables
for code, rime_page in [
    ('go', ['狗', '够', '购']),
    ('he', ['和', '喝', '合']),
    ('me', ['么', '默']),
    ('an', ['按', '安', '暗']),
    ('in', ['因', '音']),
]:
    out_en = rerank.rerank([], rime_page, code=code, syllable=True, count=5, context='I want to ')
    w_en = [x[0] if isinstance(x, list) else x for x in out_en]
    assert w_en[0] == code, (code, w_en)

    out_zh = rerank.rerank([], rime_page, code=code, syllable=True, count=5, context='我觉得')
    w_zh = [x[0] if isinstance(x, list) else x for x in out_zh]
    assert w_zh[0] == rime_page[0], (code, w_zh)

# 3b. Isolated English term inside Chinese sentence preserves Chinese first word (EN->ZH)
for ctx, code, rime_page, expected in [
    ('这个 API ', 'de', ['的', '得', '地'], '的'),
    ('用 Python ', 'shi', ['是', '时', '使'], '是'),
    ('看 GitHub ', 'he', ['和', '喝', '合'], '和'),
]:
    out = rerank.rerank([], rime_page, code=code, syllable=True, count=5, context=ctx)
    w = [x[0] if isinstance(x, list) else x for x in out]
    assert w[0] == expected, (ctx, code, w)

# 4. Rerank: long multi-token English word fallback when Rime returns empty
out_cfg = rerank.rerank([], [], code='configur', syllable=False, count=5, context='修改一下')
assert out_cfg[0] == 'configuration', out_cfg

# 4b. AI model proper nouns surface in Top-2 even in lowercase Chinese context
for code, rime_page, pre, expected in [
    ('gpt', ['高频头', '果皮筒'], 'g p t', 'GPT'),
    ('qwen', ['请问', '全文'], 'q wen', 'Qwen'),
    ('gemin', ['个民', '个'], 'ge min', 'Gemini'),
    ('claud', ['欻啦', '刺啦'], 'c laud', 'Claude'),
    ('opus', ['哦菩萨', '哦'], 'o pu s', 'Opus'),
    ('lora', ['了哦热爱', '了哦'], 'l o r a', 'LoRA'),
    ('relu', ['热炉', '热'], 're lu', 'ReLU'),
]:
    out = rerank.rerank([], rime_page, code=code, syllable=False, count=5, context='我用的是', preedit=pre)
    ws = [x[0] if isinstance(x, list) else x for x in out]
    assert expected.lower() in [w.lower() for w in ws[:2]], (code, ws)
    if code == 'qwen':
        assert ws[0] == '请问' and ws[1] == 'Qwen', ws

# 4c. Auto-promotion of unseen custom model/tech words into user_en_words.txt (hot-reloaded)
with tempfile.TemporaryDirectory() as udir:
    orig_ufile = en_dict.USER_DICT_FILE
    try:
        en_dict.USER_DICT_FILE = Path(udir) / 'user_en_words.txt'
        en_dict._USER_STAMP = -1
        assert en_dict.lookup('mycustom') == []
        promoted = en_dict.promote_from_text(
            '今天测试 MyCustom9B 模型\n明天继续测 MyCustom9B 和 mytoolx\n再测一次 mytoolx\n'
            '只出现一次 OnlyOnce9B\nthe there the there\nqwen qwen',
            min_hits=2,
        )
        # Ordinary English words (the/there) must NOT be promoted; built-in proper nouns keep canonical casing (Qwen)
        assert 'MyCustom9B' in promoted and 'mytoolx' in promoted and 'OnlyOnce9B' not in promoted, promoted
        assert 'the' not in promoted and 'there' not in promoted, promoted
        assert 'Qwen' in promoted and 'qwen' not in promoted, promoted
        assert en_dict.lookup('mycust')[0] == 'MyCustom9B'
        assert 'mytoolx' in en_dict.lookup_proper('myto', use_user=True)
        assert en_dict.lookup_proper('myto', use_user=False) == []
        # Chinese abbrev `the` keeps all 5 Chinese candidates intact
        zh_the = ['通话额', '太好了', '天黑了', '听话的', '挺好的']
        out_the = rerank.rerank([], zh_the, code='the', syllable=False, count=5, context='我觉得', preedit='t h e', learning_on=True)
        assert [x[0] if isinstance(x, list) else x for x in out_the] == zh_the, out_the
        # learning_on=True surfaces user-promoted term; learning_on=False does not
        out_u_on = rerank.rerank([], ['美团', '眉头'], code='myto', syllable=False, count=5, context='我用的', preedit='m y t o', learning_on=True)
        assert 'mytoolx' in [x[0] if isinstance(x, list) else x for x in out_u_on][:2], out_u_on
        out_u_off = rerank.rerank([], ['美团', '眉头'], code='myto', syllable=False, count=5, context='我用的', preedit='m y t o', learning_on=False)
        assert 'mytoolx' not in [x[0] if isinstance(x, list) else x for x in out_u_off], out_u_off
        # Built-in Qwen keeps canonical casing even after lowercase qwen was typed twice
        out_qw = rerank.rerank([], ['请问', '全文'], code='qwen', syllable=False, count=5, context='我用', preedit='q wen', learning_on=True)
        assert [x[0] if isinstance(x, list) else x for x in out_qw][:2] == ['请问', 'Qwen'], out_qw
        # Empty text clears user_en_words.txt and hot-reloads to empty
        assert en_dict.promote_from_text('') == []
        assert not en_dict.USER_DICT_FILE.exists()
        assert en_dict.lookup_proper('myto', use_user=True) == []
    finally:
        en_dict.USER_DICT_FILE = orig_ufile
        en_dict._USER_STAMP = -1

# 5. Full IME keystroke integration
tmp = tempfile.TemporaryDirectory()
ime.SETTINGS = Path(tmp.name) / 'cfg'
ime.SETTINGS.write_text('{"learning":0,"probability":1,"count":5}')


class Mock:
    def submit(self, text):
        q = queue.Queue()
        q.put([])
        return q


ime._worker = Mock()
s = ime.SuixieTextService(object())
s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))


def press(k, ch='', shift=False, caps=False, ctrl=False, up=True):
    st = [0] * 256
    if shift:
        st[16] = 128
    if ctrl:
        st[17] = 128
    if caps:
        st[20] = 1
    ev = dict(method='filterKeyDown', keyCode=k, charCode=ord(ch) if ch else 0,
              repeatCount=1, scanCode=0, isExtended=False, keyStates=st)
    if not s.handleRequest(ev)['return']:
        return None
    r = s.handleRequest(dict(ev, method='onKeyDown'))
    if up:
        ev2 = dict(ev, method='filterKeyUp')
        if s.handleRequest(ev2)['return']:
            s.handleRequest(dict(ev, method='onKeyUp'))
    return r.get('commitString')


# 5a. Uppercase Shift+P + yth + Space -> Python (no premature commit on P!)
assert press(ord('P'), 'P', shift=True) is None
assert s.eng_mode and s.code == 'P' and s.words[0] == 'P'
assert press(ord('Y'), 'y') is None
assert press(ord('T'), 't') is None
assert press(ord('H'), 'h') is None
assert s.code == 'Pyth' and s.words[0] == 'Python'
assert press(32) == 'Python'
assert not s.eng_mode and not s.code

# 5b. Single uppercase letter Shift+A + Space -> A
assert press(ord('A'), 'A', shift=True) is None
assert s.eng_mode and s.words[0] == 'A'
assert press(32) == 'A'

# 5c. Mid-word Shift uppercase: GitHub
for ch, sh in [('G', True), ('i', False), ('t', False), ('H', True), ('u', False), ('b', False)]:
    assert press(ord(ch.upper()), ch, shift=sh) is None
assert s.code == 'GitHub' and s.words[0] == 'GitHub'
assert press(32) == 'GitHub'

# 5d. Lowercase-to-uppercase mid-word transition: i + Shift+O + Shift+S -> iOS
assert press(ord('I'), 'i') is None
assert press(ord('O'), 'O', shift=True) is None
assert press(ord('S'), 'S', shift=True) is None
assert s.eng_mode and s.code == 'iOS' and s.words[0] == 'iOS'
assert press(13) == 'iOS'

# 5e. Backspace exits eng_mode cleanly
assert press(ord('P'), 'P', shift=True) is None
assert press(8) is None
assert not s.eng_mode and not s.code

# 5f. CapsLock ON passes through directly (does not enter eng_mode)
assert press(ord('A'), 'A', caps=True) is None
assert not s.eng_mode and not s.code

# 5g. Lowercase long English word fallback with AI off: configur + Space -> configuration
s.clear()
s.options['ai'] = 0
for ch in 'configur':
    assert press(ord(ch.upper()), ch) is None
assert s.words[0] == 'configuration', s.words
assert press(32) == 'configuration'

# 5h. English context + lowercase ambiguous word: "I want to " + go + Space -> go
s.clear()
s.options['ai'] = 1
s.context = 'I want to '
s.last_commit = time.monotonic()
for ch in 'go':
    assert press(ord(ch.upper()), ch) is None
assert s.words[0] == 'go', s.words
assert press(32) == 'go'

s.onDeactivate()
tmp.cleanup()
print('PASS test_english')
