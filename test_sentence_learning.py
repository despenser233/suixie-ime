import sys, tempfile, json, queue
from pathlib import Path

base = Path(sys.argv[1] if len(sys.argv) > 1 else 'suixie-ime/python').resolve()
sys.path.insert(0, str(base))
from input_methods.suixie import ime, habits
import learning, preferences

assert preferences.clean({})['sentences'] == 1
assert preferences.clean({'sentences': 5})['sentences'] == 1

class Mock:
    answer = []
    def submit(self, text):
        q = queue.Queue()
        q.put(self.answer)
        return q

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    habits.FILE = d / 'habits.dpapi'
    habits.CODE_FILE = d / 'code_prefs.dpapi'
    learning.DATA = d / 'samples.dpapi'
    learning.HISTORY = d / 'trained.dpapi'
    ime.SETTINGS = d / 'opts.json'
    ime._worker = Mock()
    s = ime.SuixieTextService(object())

    def opt(learning_on=1, sentences_on=1, ai_on=1):
        ime.SETTINGS.write_text(json.dumps(dict(learning=learning_on, sentences=sentences_on, ai=ai_on)))
        s.sync(True)

    opt(1, 1, 1)
    s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))

    def press(k, ch='', shift=False):
        st = [0] * 256
        if shift: st[16] = 128
        def dispatch(method):
            return s.handleRequest(dict(method=method, keyCode=k, charCode=ord(ch) if ch else 0,
                                        repeatCount=1, scanCode=0, isExtended=False, keyStates=st))
        if dispatch('filterKeyDown')['return']:
            dispatch('onKeyDown')
            if dispatch('filterKeyUp')['return']:
                dispatch('onKeyUp')

    def spell_space(letters):
        for c in letters.encode():
            press(c)
        press(32)

    # 1. Full sentence with Rime selection, ignored wrong AI prediction, AI acceptance, comma, and period.
    s.display([['没意思', 0.5]])
    spell_space('WJD')          # 我觉得 (ignores wrong AI prediction)
    s.display([['这个功能', 0.4]])
    press(49)                   # accepts AI candidate '这个功能'
    spell_space('HAIKEYI')      # 还可以
    press(188, ',')             # ，
    spell_space('ZUIHAO')       # 最好
    press(190, '.')             # 。

    captured = learning.read().splitlines()
    assert len(captured) == 1, captured
    assert captured[0] == '我觉得这个功能还可以，最好。', captured[0]
    assert '我觉得'.encode() in learning.DATA.read_bytes()

    # 2. Enter flushes sentence without period (even when AI is off)
    opt(1, 1, 0)
    spell_space('WJD')
    spell_space('HAIKEYI')
    press(13)                   # VK_RETURN
    captured = learning.read().splitlines()
    assert len(captured) == 2 and captured[1] == '我觉得还可以', captured

    # 3. Backspace outside composition trims the last character instead of wiping the whole sentence
    spell_space('WJD')          # 我觉得
    spell_space('HAIKEYI')      # 还可以
    press(8)                    # delete 以
    press(8)                    # delete 可
    spell_space('ZUIHAO')       # 最好
    press(190, '.')             # 。
    captured = learning.read().splitlines()
    assert len(captured) == 3 and captured[2] == '我觉得还最好。', captured

    # 4. Deactivate flushes sentence
    spell_space('WJD')
    spell_space('WOMENDE')      # 我们的
    s.handleRequest(dict(method='onDeactivate'))
    captured = learning.read().splitlines()
    assert len(captured) == 4 and captured[3] == '我觉得我们的', captured

    # 5. Disabled sentences toggle does not capture
    s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))
    opt(1, 0, 1)
    spell_space('WJD')
    spell_space('WMD')
    press(190, '.')
    assert len(learning.read().splitlines()) == 4

    s.onDeactivate()
    print('PASS sentence auto-learning')
