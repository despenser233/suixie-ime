"""Unit and integration tests for typed-evidence + UIA final-text sentence capture."""
import queue
import sys
import tempfile
from pathlib import Path

import _paths
_paths.setup(sys.argv[1] if len(sys.argv) > 1 else None)

from input_methods.suixie import habits, ime, sentence_capture
import learning


# 1. Pure pasted text (no typed evidence) -> REJECTED
ev = sentence_capture.SentenceEvidence()
assert ev.resolve('这是一段直接复制粘贴过来的别人写的长句子') is None

# 2. Pasted paragraph + small typed prefix -> REJECTED (coverage < 80%)
ev.reset()
ev.record_typed('帮我润色一下')
assert ev.resolve('帮我润色一下：人工智能技术在过去十年里取得了突破性的进展和广泛的应用。') is None

# 3. Multiset check (typed 3 chars cannot cover 30 chars even if they repeat the same chars)
ev.reset()
ev.record_typed('我觉得')
assert ev.resolve('我觉得我觉得我觉得我觉得我觉得我觉得我觉得') is None

# 4. Box-select delete + retype: local buffer has stale chars, UIA has clean final text -> CAPTURED cleanly
ev.reset()
ev.record_typed('我今天去买点水果')
ev.record_backspace()  # only 1 backspace seen for a 2-char selection delete
ev.record_typed('买些')
assert ev.resolve('我今天去买些水果') == '我今天去买些水果'

# 5. Arrow-key mid-sentence insertion: dirty=True, UIA has exact final order -> CAPTURED cleanly
ev.reset()
ev.record_typed('我觉得这个方案可以')
ev.mark_dirty()  # user pressed Left arrow twice
ev.record_typed('完全')
assert ev.resolve('我觉得这个方案完全可以') == '我觉得这个方案完全可以'

# 6. Multi-sentence box: earlier unrelated text + newly typed trailing sentence -> captures ONLY new sentence
ev.reset()
ev.record_typed('今天天气真不错呀。')
res = ev.resolve('这是很早之前写的一段完全不相关的内容。今天天气真不错呀。')
assert res == '今天天气真不错呀。', res

# 7. Password box -> ALWAYS blocked, never falls back
ev.reset()
ev.record_typed('mysecretpassword123')
assert ev.resolve(sentence_capture.PASSWORD_BLOCKED) is None

# 8. Non-UIA app (uia_text=None): clean falls back, dirty rejects
ev.reset()
ev.record_typed('普通文本直接回退保存')
assert ev.resolve(None) == '普通文本直接回退保存'
ev.mark_dirty()
assert ev.resolve(None) is None

# 8b. Codex 7th-round adversarial cases
# (a) Type ABCDE -> 5x backspace -> paste EDCBA -> REJECTED (evidence revoked!)
ev.reset()
ev.record_typed('ABCDE')
for _ in range(5):
    ev.record_backspace()
assert not ev.typed_counts
ev.mark_paste()
assert ev.resolve('EDCBA') is None

# (b) Type ABCDE -> 5x backspace -> retype VWXYZ -> ACCEPTED
ev.reset()
ev.record_typed('ABCDE')
for _ in range(5):
    ev.record_backspace()
ev.record_typed('VWXYZ')
assert ev.resolve('VWXYZ') == 'VWXYZ'

# (c) Paired ABXCDE: X pasted -> REJECTED vs X cursor-moved & typed -> ACCEPTED
ev.reset()
ev.record_typed('ABCDE')
ev.mark_paste()
assert ev.resolve('ABXCDE') is None

ev.reset()
ev.record_typed('ABCDE')
ev.mark_cursor_move()
ev.record_typed('X')
assert ev.resolve('ABXCDE') == 'ABXCDE'

# (d) Reversed paste without Ctrl+V flag (same multiset, wrong order) -> REJECTED by LCS check
ev.reset()
ev.record_typed('ABCDE')
assert ev.resolve('EDCBA') is None

# (e) English period sentence splitting + decimal/version/URL/abbreviation preservation
ev.reset()
ev.record_typed('ABCDE.')
assert ev.resolve('FGHIJ. ABCDE.') == 'ABCDE.'

for intact in (
    'price is 3.14 dollars',
    'release v2.0 is ready',
    'visit https://github.com/a today',
    'Dr. Smith is here',
):
    parts = sentence_capture._split_sentences(intact)
    assert parts == [intact], (intact, parts)

# 9. End-to-end SuixieTextService integration with mocked UIA_READER
tmp = tempfile.TemporaryDirectory()
d = Path(tmp.name)
orig_settings, orig_data, orig_hist = ime.SETTINGS, learning.DATA, learning.HISTORY
orig_hfile, orig_cfile, orig_reader = habits.FILE, habits.CODE_FILE, ime.UIA_READER

try:
    ime.SETTINGS = d / 'settings.json'
    ime.SETTINGS.write_text('{"learning":1,"sentences":1,"ai":0}', encoding='utf8')
    learning.DATA = d / 'data.dpapi'
    learning.HISTORY = d / 'history.dpapi'
    habits.FILE = d / 'habits.dpapi'
    habits.CODE_FILE = d / 'code_prefs.dpapi'

    class MockClient:
        pass

    s = ime.SuixieTextService(MockClient())
    s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))

    def key_down(k, ch='', ctrl=False):
        st = [0] * 256
        if ctrl:
            st[17] = 128
        ev_msg = dict(method='filterKeyDown', keyCode=k, charCode=ord(ch) if ch else 0,
                      repeatCount=1, scanCode=0, isExtended=False, keyStates=st)
        if s.handleRequest(ev_msg)['return']:
            s.handleRequest(dict(ev_msg, method='onKeyDown'))

    # 9a. Arrow-key edited sentence verified via UIA on Enter
    s.append_sentence('我觉得这个方案可以')
    key_down(0x25)  # VK_LEFT -> marks dirty without clearing typed evidence
    s.append_sentence('完全')
    ime.UIA_READER = lambda: '我觉得这个方案完全可以'
    key_down(13)  # Enter -> flushes via UIA
    assert learning.clean(learning.read()) == ['我觉得这个方案完全可以'], learning.read()

    # 9b. Pasted text on Enter -> rejected, nothing added
    key_down(ord('V'), 'v', ctrl=True)
    ime.UIA_READER = lambda: '这是一段直接从网页复制粘贴过来的文字内容'
    key_down(13)
    assert learning.clean(learning.read()) == ['我觉得这个方案完全可以'], learning.read()

    # 9c. Password box on Enter -> rejected
    s.append_sentence('测试密码框不会收录任何内容')
    ime.UIA_READER = lambda: sentence_capture.PASSWORD_BLOCKED
    key_down(13)
    assert learning.clean(learning.read()) == ['我觉得这个方案完全可以'], learning.read()

    # 9d. Sentence ending with period (pending_commit appended when UIA hasn't committed period yet)
    s.append_sentence('这个验证机制非常靠谱')
    ime.UIA_READER = lambda: '这个验证机制非常靠谱'
    s.append_sentence('。', end=True)
    assert learning.clean(learning.read()) == ['我觉得这个方案完全可以', '这个验证机制非常靠谱。'], learning.read()

    s.onDeactivate()
finally:
    ime.SETTINGS, learning.DATA, learning.HISTORY = orig_settings, orig_data, orig_hist
    habits.FILE, habits.CODE_FILE, ime.UIA_READER = orig_hfile, orig_cfile, orig_reader
    tmp.cleanup()

print('PASS test_sentence_capture')
