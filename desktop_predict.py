"""Local completion for the currently focused Windows editor."""
import ctypes as C
from ctypes import wintypes as W
import sys, os, time, re
import json, queue, msvcrt
import learning, preferences, completions, threading
from native_edit import native_edit
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from candidate_bar import render, paint

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'desktop-deps'))
sys.coinit_flags = 0
import comtypes.client as cc
from comtypes import COMError
U = cc.GetModule('UIAutomationCore.dll')
uia = cc.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)
user = C.WinDLL('user32', use_last_error=True)
user.SetProcessDPIAware()
user.GetForegroundWindow.restype = W.HWND
user.CreateWindowExW.restype = W.HWND
user.CreateWindowExW.argtypes = [W.DWORD,W.LPCWSTR,W.LPCWSTR,W.DWORD,*([C.c_int]*4),W.HWND,W.HMENU,W.HINSTANCE,C.c_void_p]
user.SetWindowPos.argtypes = [W.HWND,W.HWND,*([C.c_int]*4),W.UINT]

class Key(C.Structure):
    _fields_ = [('vk',W.WORD),('scan',W.WORD),('flags',W.DWORD),
                ('time',W.DWORD),('extra',C.c_size_t)]

class Input(C.Structure):
    _fields_ = [('kind',W.DWORD),('key',Key),('padding',C.c_byte*8)]

def insert(word):
    units = memoryview(word.encode('utf-16-le')).cast('H')
    events = [Input(1,Key(0,unit,flag)) for unit in units for flag in (4,6)]
    return user.SendInput(len(events),(Input*len(events))(*events),C.sizeof(Input)) == len(events)

def terminal(e):
    return e.CurrentControlType == 50020 and e.CurrentClassName == 'TermControl'

def web_field(e):
    return e.CurrentControlType in (50004,50003,50026) and e.CurrentFrameworkId == 'Chrome'

def editable(e):
    if not e or e.CurrentIsPassword or not e.CurrentIsEnabled:
        return False
    if web_field(e):
        if not e.CurrentIsKeyboardFocusable:
            return False
        if e.GetCurrentPropertyValue(30043):  # IsValuePatternAvailable
            return not e.GetCurrentPattern(10002).QueryInterface(U.IUIAutomationValuePattern).CurrentIsReadOnly
        if not e.GetCurrentPropertyValue(30040):
            return False
        doc = e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern).DocumentRange
        return doc.GetAttributeValue(40015) is False
    if e.CurrentControlType == 50004 or terminal(e):
        return True
    # Document and Custom providers must explicitly expose editable text.
    if e.CurrentControlType not in (50030,50025):
        return False
    return bool(e.CurrentIsKeyboardFocusable and e.GetCurrentPropertyValue(30040))  # IsTextPatternAvailable

def powershell_line(e):
    pattern = e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern)
    ranges = pattern.GetSelection()
    if ranges.Length != 1: return None
    cursor = ranges.GetElement(0)
    if cursor.CompareEndpoints(0,cursor,1): return None
    line = cursor.Clone()
    line.ExpandToEnclosingUnit(3)  # TextUnit_Line, never use the terminal document
    line.MoveEndpointByRange(1,cursor,1)
    prefix = line.GetText(-1).rstrip('\r\n')
    match = re.match(r'^\s*PS(?: [^>\r\n]*)?>[ \t]?(.*)$',prefix)
    if not match: return None
    text = match[1][-384:]
    rect = line.GetBoundingRectangles()
    if not rect: return None
    x,y,width,h = map(round,rect[-4:])
    return text,x+width,y,h

def focused():
    e = uia.GetFocusedElement()
    if not editable(e):
        return None
    return user.GetForegroundWindow(), e.CurrentProcessId, tuple(e.GetRuntimeId())

def rich_snapshot(e, value=None):
    # ProseMirror may have a readable value while Chromium reports no
    # selection or a caret outside its own document range.
    if value is None:
        value = draft(e)
    if value is None:
        return None
    bounds = e.CurrentBoundingRectangle
    x,y,h = bounds.left+6,bounds.top,20
    caret = doc = None
    try:
        pat = e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern)
        sel = pat.GetSelection()
        if sel.Length > 1:
            return None
        if sel.Length == 1:
            caret = sel.GetElement(0)
            if caret.CompareEndpoints(0,caret,1) and caret.GetText(2):
                return None
        doc = pat.DocumentRange
    except Exception:
        caret = None
    if not caret or not doc:
        try:
            pat = e.GetCurrentPattern(10024).QueryInterface(U.IUIAutomationTextPattern2)
            active, caret = pat.GetCaretRange()
            if not active:
                caret = None
            doc = pat.DocumentRange
        except Exception:
            caret = None
    if caret and doc:
        try:
            rect = caret.GetBoundingRectangles()
            if rect and bounds.left-2 <= rect[0] <= bounds.right+2 and bounds.top-2 <= rect[1] <= bounds.bottom+2:
                x,y,_,h = map(round,rect[:4])
        except Exception:
            pass
        try:
            if caret.CompareEndpoints(0,doc,0)>=0 and caret.CompareEndpoints(1,doc,1)<=0:
                left = doc.Clone()
                left.MoveEndpointByRange(1,caret,1)
                text = left.GetText(-1)
                if text.strip() or not value.strip():
                    return text[-384:],x,y,h
                right = doc.Clone()
                right.MoveEndpointByRange(0,caret,0)
                if right.GetText(-1).strip() == value.strip():
                    return '',x,y,h
        except Exception:
            pass
    # At an unknown caret, explicitly label the end-of-draft approximation.
    return (value.rstrip('\r\n\u200b')[-384:],x,y,h,'draft')

def draft(e):
    try:
        value = e.GetCurrentPattern(10002).QueryInterface(U.IUIAutomationValuePattern)
        if value.CurrentIsReadOnly:
            return None
        text = value.CurrentValue
        if text and text.strip('\r\n\u200b') or 'ProseMirror' not in (e.CurrentClassName or ''):
            return text
        return e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern).DocumentRange.GetText(-1)
    except (COMError, ValueError, AttributeError, OSError):
        return e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern).DocumentRange.GetText(-1)

def composing(e, rich=False):
    try:
        pat = e.GetCurrentPattern(10032).QueryInterface(U.IUIAutomationTextEditPattern)
        active = pat.GetActiveComposition()
        if not active:
            return False
        part = active.GetText(64)
        if rich and part.isascii():
            # Chromium can retain a composition range after switching to English.
            thread = user.GetWindowThreadProcessId(user.GetForegroundWindow(),None)
            if thread and (user.GetKeyboardLayout(thread) & 0x3ff) == 9:
                return False
        # A stale composition range can outlive the committed Chinese text.
        if rich and any('\u3400' <= ch <= '\u9fff' for ch in part):
            return False
        return bool(part.strip())
    except (COMError, ValueError, AttributeError, OSError):
        return False

def added(old, new):
    if old is None or old == new:
        return ''
    i = 0
    while i < min(len(old),len(new)) and old[i] == new[i]:
        i += 1
    j = 0
    while j < min(len(old),len(new))-i and old[-1-j] == new[-1-j]:
        j += 1
    return new[i:len(new)-j]

def committed(change):
    # IME composition is checked separately before submitting a prediction.
    # A trailing space is meaningful when predicting the next English word.
    return bool(change.strip() or change in (' ', '\u00a0'))

PROVIDER_ERRORS = (COMError, ValueError, AttributeError, OSError)

def read_context(target,e):
    if e.CurrentIsPassword or not e.CurrentIsEnabled or tuple(e.GetRuntimeId()) != target[2]:
        return None,None,'blocked'
    ranged = e.CurrentControlType != 50004 and not web_field(e)
    try:
        value = None if ranged else draft(e)
        if not ranged and value is None:
            return None,None,'readonly'
        point = uia_snapshot(e,value)
        if point is not None:
            return point,point[0] if ranged else value,'uia'
    except PROVIDER_ERRORS:
        pass
    if not ranged and not web_field(e):
        point = native_edit(target,e)
        if point is not None:
            return point,point[0],'win32'
    return None,None,'unavailable'

def snapshot(target, e=None, value=None):
    if not target or (e is None and focused() != target):
        return None
    if e is None:
        e = uia.GetFocusedElement()
    return read_context(target,e)[0]

def uia_snapshot(e,value):
    if terminal(e):
        return powershell_line(e)
    if web_field(e) or (e.CurrentControlType == 50004 and 'ProseMirror' in (e.CurrentClassName or '')):
        return rich_snapshot(e,value)
    pattern = e.GetCurrentPattern(10014).QueryInterface(U.IUIAutomationTextPattern)
    try:
        selection = pattern.GetSelection()
        if selection.Length > 1:
            return None
        caret = selection.GetElement(0) if selection.Length else None
    except PROVIDER_ERRORS:
        caret = None
    if not caret:
        pat2 = e.GetCurrentPattern(10024).QueryInterface(U.IUIAutomationTextPattern2)
        active,caret = pat2.GetCaretRange()
        if not active or not caret:
            return None
    if caret.CompareEndpoints(0,caret,1):
        return None
    if e.CurrentControlType != 50004 and caret.GetAttributeValue(40015) is not False:
        return None
    bounds = e.CurrentBoundingRectangle
    # Chromium can move a range beyond the editor into the surrounding page.
    doc = pattern.DocumentRange
    if caret.CompareEndpoints(0,doc,0)<0 or caret.CompareEndpoints(1,doc,1)>0:
        return None
    rect = caret.GetBoundingRectangles()
    if rect:
        x,y,width,height = map(round,rect[:4])
    else:
        # WPF exposes an empty rectangle for a zero-width selection.
        prev = caret.Clone()
        if caret.CompareEndpoints(0,doc,0)>0:
            prev.MoveEndpointByUnit(0,0,-1)
        rect = prev.GetBoundingRectangles()
        if rect:
            x,y,width,height = map(round,rect[-4:])
            x += width
        else:
            x,y,height = bounds.left,bounds.top,18
    if not (bounds.left-2 <= x <= bounds.right+2 and bounds.top-2 <= y <= bounds.bottom+2):
        x,y,height = bounds.left,bounds.top,18
    if e.CurrentControlType != 50004:
        left = caret.Clone()
        left.MoveEndpointByUnit(0,0,-384)
        if left.CompareEndpoints(0,doc,0)<0:
            left.MoveEndpointByRange(0,doc,0)
        return left.GetText(768)[-384:],x,y,height
    # Clip the end first. Moving a collapsed Chromium range backwards
    # can jump into a different text provider (the surrounding message list).
    prefix = doc.Clone()
    prefix.MoveEndpointByRange(1,caret,1)
    text = prefix.GetText(-1)[-384:]
    if not text.strip() and caret.CompareEndpoints(0,doc,0)>0:
        previous = caret.Clone()
        previous.MoveEndpointByUnit(0,0,-384)
        if previous.CompareEndpoints(0,doc,0)>=0:
            text = previous.GetText(768)[-384:]
    return text,x,y,height

class MonitorInfo(C.Structure):
    _fields_ = [('size', W.DWORD), ('screen', W.RECT), ('work', W.RECT), ('flags', W.DWORD)]

user.MonitorFromPoint.argtypes = [W.POINT, W.DWORD]
user.MonitorFromPoint.restype = W.HANDLE
user.GetMonitorInfoW.argtypes = [W.HANDLE, C.POINTER(MonitorInfo)]
user.SendMessageW.argtypes = [W.HWND,W.UINT,W.WPARAM,W.LPARAM]

class Suggestion:
    def __init__(self):
        self.window = W.HWND(user.CreateWindowExW(0x080800A8,'STATIC','',0x80000000,
                                        0,0,0,0,None,None,None,None))
        if not self.window: raise C.WinError(C.get_last_error())
        self.words = []
        self.keys = set()
        self.index = 0
        self.dpi = user.GetDpiForWindow(self.window) or 96

    @property
    def word(self):
        return self.words[self.index] if self.words else ''

    def cycle(self, delta):
        self.index = (self.index+delta) % len(self.words)
        self.image = render(self.words,self.index,self.dpi,self.probs,self.style)
        self.move(self.point)

    def hide(self):
        for key in self.keys:
            user.UnregisterHotKey(None,key)
        self.keys.clear()
        self.words.clear()
        user.ShowWindow(self.window,0)

    def move(self, point):
        _,x,y,h = point[:4]
        self.point = point
        w,height = self.image.size
        info = MonitorInfo(C.sizeof(MonitorInfo))
        monitor = user.MonitorFromPoint(W.POINT(x,y),2)
        if not user.GetMonitorInfoW(monitor,C.byref(info)):
            return False
        area = info.work
        x = max(area.left,min(x-round(15*self.dpi/96),area.right-w))
        y = y+h-round(4*self.dpi/96) if y+h+height<=area.bottom else max(area.top,y-height+7)
        if not paint(self.window,self.image,x,y): return False
        return user.SetWindowPos(self.window,-1,0,0,0,0,0x53)

    def show(self, point, result, show_probability=True):
        self.hide()
        ranked = {}
        for word,p in result:
            ranked.setdefault(word,p)
        self.words = list(ranked)[:8]
        self.labels = [ranked[word] for word in self.words]
        self.probs = self.labels if show_probability else None
        if not self.words: return
        self.index = 0
        self.image = render(self.words,self.index,self.dpi,self.probs,self.style)
        if not self.move(point):
            self.hide()
            return
        for key,vk in [(3,9),(4,38),(5,40),(6,27)]:
            if not user.RegisterHotKey(None,key,0x4000,vk):
                self.hide()
                print('候选快捷键被占用。',flush=True)
                return
            self.keys.add(key)
        for i in range(len(self.words)):
            if user.RegisterHotKey(None,11+i,0x4001,49+i):
                self.keys.add(11+i)

def load():
    from native_predict import Predictor
    engine = Predictor(preferences.read()['model'])
    engine.predict('输入预测')
    return engine

def main():
    options = preferences.read()
    commands = queue.SimpleQueue()
    pipe = W.HANDLE(msvcrt.get_osfhandle(0)) if '--gui' in sys.argv else None
    buffer = b''
    trace = (ROOT/'desktop-status.log').open('w',encoding='utf8',buffering=1)
    phase = None
    def mark(label):
        nonlocal phase
        if phase != label:
            print(time.strftime('%H:%M:%S'),label,file=trace)
            phase = label
    for i,vk in [(1,32),(2,ord('Q'))]:
        if not user.RegisterHotKey(None,i,0x4003,vk):
            raise RuntimeError('快捷键被占用，请检查是否已经启动随写。')
    if not user.RegisterHotKey(None,20,0x4003,0x78):  # Ctrl+Alt+F9
        print('学习提示：收录快捷键被占用',flush=True)
    gui_pid = int(os.getenv('SUIXIE_GUI_PID','0'))
    popup = Suggestion()
    pool = ThreadPoolExecutor(1)
    loading = pool.submit(load)
    target = last = task = submitted = engine = None
    cancel = threading.Event()
    baseline = anchor = None
    due = None
    immediate = False
    enabled = True
    state = None
    def status(message):
        nonlocal state
        if state != message:
            print(message,flush=True)
            state = message
    msg = W.MSG()
    print('随写桌面版 v8  ·  正在加载模型\n自动跟随输入焦点。Ctrl+Alt+空格 暂停或恢复，↑↓ 切换，Tab 采纳，Alt+1~5 直选，Esc 收起，Ctrl+Alt+Q 退出。',flush=True)
    try:
        while True:
            if not engine and loading.done():
                engine = loading.result()
                mark('ready')
                print('模型已就绪。',flush=True)
            if pipe:
                available = W.DWORD()
                if not C.windll.kernel32.PeekNamedPipe(pipe,None,0,None,C.byref(available),None):
                    return
                if available.value:
                    buffer += os.read(0,available.value)
                    while b'\n' in buffer:
                        line,buffer=buffer.split(b'\n',1)
                        commands.put(line.decode().strip())
            while not commands.empty():
                command = commands.get()
                if command == 'quit': return
                if command == 'toggle':
                    user.PostThreadMessageW(C.windll.kernel32.GetCurrentThreadId(),0x312,1,0)
                elif command.startswith('settings '):
                    options = preferences.clean(json.loads(command[9:]))
                    popup.hide()
                    anchor = last = submitted = due = None
            while user.PeekMessageW(C.byref(msg),None,0,0,1):
                if msg.message != 0x312:
                    user.TranslateMessage(C.byref(msg))
                    user.DispatchMessageW(C.byref(msg))
                    continue
                if msg.wParam == 20:
                    note='请在已启用预测的普通输入框中完成输入后再收录'
                    try:
                        if enabled and target and focused()==target:
                            field=uia.GetFocusedElement()
                            if not terminal(field) and not composing(field,web_field(field)):
                                point=snapshot(target,field)
                                if point and focused()==target:
                                    note=learning.capture(point[0].rstrip('\r\n').splitlines()[-1][-160:] if point[0].strip() else '')
                    except Exception:
                        note='未收录，请检查焦点和样本文件'
                    print('学习提示：'+note,flush=True)
                    continue
                if msg.wParam == 2: return
                if msg.wParam == 1:
                    enabled = not enabled
                    popup.hide()
                    target = last = submitted = None
                    baseline = anchor = due = None
                    immediate = False
                    mark('enabled' if enabled else 'disabled')
                    status('自动预测已恢复。' if enabled else '自动预测已暂停。')
                elif msg.wParam in popup.keys and popup.word:
                    key = msg.wParam
                    if key == 6:
                        popup.hide()
                        last = submitted = due = None
                        continue
                    if key in (4,5):
                        popup.cycle(-1 if key == 4 else 1)
                        continue
                    word = popup.word if key == 3 else popup.words[key-11]
                    popup.hide()
                    try:
                        at = snapshot(target)
                        if last and at and last[0] == at[0] and focused()==target:
                            personal = popup.labels[popup.index if key==3 else key-11]=='常用'
                            if not insert(word): print('应用拒绝插入文字。',flush=True)
                            else:
                                if personal and options['personal']:
                                    try: completions.accepted(at[0][-options['context']:],word)
                                    except OSError: status('常用语排序保存失败')
                    except Exception as exc:
                        status('采纳失败：'+type(exc).__name__)
                    last = None
            if not enabled or not engine or not options['ai']:
                time.sleep(.04)
                continue
            try:
                foreground = user.GetForegroundWindow()
                editor = uia.GetFocusedElement()
                current = None
                if (not user.GetPropW(W.HWND(foreground),'SuixieOwnIME')
                        and editable(editor) and editor.CurrentHasKeyboardFocus
                        and editor.CurrentProcessId != gui_pid
                        and foreground and foreground == user.GetForegroundWindow()):
                    current = foreground,editor.CurrentProcessId,tuple(editor.GetRuntimeId())
                if current != target:
                    if popup.word: popup.hide()
                    target = current
                    last = submitted = anchor = due = None
                    baseline = None
                    immediate = False
                    mark(('bound web '+str(editor.CurrentControlType) if web_field(editor) else 'bound') if target else 'focus-away')
                if not target:
                    time.sleep(.06)
                    continue
                ranged = editor.CurrentControlType != 50004 and not web_field(editor)
                point,text,source = read_context(target,editor)
                if source == 'win32':
                    ranged = True
                    if baseline is None: mark('source win32')
                if text != baseline:
                    previous = baseline
                    if popup.word: popup.hide()
                    last = submitted = anchor = due = None
                    change = added(baseline,text) if text is not None else ''
                    baseline = text
                    immediate = committed(change)
                    if ranged and previous and text and not terminal(editor):
                        # A large jump or a cursor move is handled by the idle timer.
                        if len(change)>16 or previous.startswith(text):
                            immediate = False
                # Never expire a commit while the IME is still releasing the caret.
                rich = web_field(editor) or 'ProseMirror' in (editor.CurrentClassName or '')
                ime = composing(editor,rich)
                now = None if text is None or ime else point
                if not now or not now[0].strip():
                    mark('ime' if ime else 'no-caret' if not now else 'empty-prefix')
                    if popup.word: popup.hide()
                    anchor = due = last = submitted = None
                else:
                    if rich and anchor and now[0] == anchor[0] and now != anchor:
                        # Electron adjusts caret geometry as its composer resizes.
                        # Only a changed prefix should invalidate the model response.
                        anchor = now
                        if last:
                            if popup.word: popup.move(now)
                            if submitted == last: submitted = now
                            last = now
                    elif now != anchor:
                        mark('commit' if immediate else 'idle-wait')
                        if popup.word: popup.hide()
                        anchor = now
                        last = submitted = None
                        due = (time.monotonic() + (.018 if immediate else options['delay']/1000)
                               if immediate or options['idle'] else None)
                    if due is not None and time.monotonic() >= due:
                        last = now
                        due = None
                        immediate = False
            except Exception as exc:
                mark('read-error '+type(exc).__name__)
                if popup.word: popup.hide()
                last = submitted = anchor = due = None
                status('暂时无法读取输入框：'+type(exc).__name__)
                time.sleep(.06)
                continue
            if task and submitted is None: cancel.set()
            if task and task.done():
                result = task.result()
                if last and last == submitted and result:
                    popup.dpi = round((user.GetDpiForWindow(popup.window) or 96)*options['size']/14)
                    popup.style=options
                    popup.show(now,result[:options['count']],options['probability'])
                    mark('shown' if popup.word else 'popup-failed')
                elif last and last == submitted:
                    mark('no-candidates')
                task = None
            if last and not task and submitted != last:
                submitted = last
                mark('predict')
                cancel = threading.Event()
                task = pool.submit(completions.complete,engine,last[0][-options['context']:],options,cancel)
            time.sleep(.018 if immediate or task else .04)
    finally:
        trace.close()
        popup.hide()
        for i in (1,2,20): user.UnregisterHotKey(None,i)
        user.DestroyWindow(popup.window)
        pool.shutdown()
        if engine: engine.close()

if __name__ == '__main__':
    with (ROOT/'desktop-engine.log').open('w') as out:
        os.dup2(out.fileno(),2)
    try:
        main()
    except Exception as exc:
        print('启动或运行失败',exc,flush=True)
        raise
