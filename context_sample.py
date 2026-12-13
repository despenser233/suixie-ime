"""Explicit preview and submission of the most recent IME prediction prefix."""
import ctypes as c
from ctypes import wintypes as w
import threading,time
import preferences,learning

user=c.WinDLL('user32',use_last_error=True)
user.GetForegroundWindow.restype=w.HWND
user.MessageBoxW.argtypes=[w.HWND,w.LPCWSTR,w.LPCWSTR,w.UINT]
latest=None
wake=threading.Event()

def offer(text,opts):
    global latest
    latest=(time.monotonic()+8,user.GetForegroundWindow(),text) if opts['learning'] and opts['ai'] else None
    wake.set()

def eligible(item,window,now):
    if not item or not window or item[1]!=window or now>=item[0]: return ''
    text=item[2].strip()
    if len(text)>384 or not text.isprintable() or not learning.clean(text): return ''
    return text

def preview(item):
    if not preferences.read()['learning']: return
    text=eligible(item,user.GetForegroundWindow(),time.monotonic())
    title='随写 · 收录上下文'
    if not text:
        user.MessageBoxW(None,'请在原窗口连续上屏至少 5 个字符，避开敏感信息。',title,0x40000)
        return
    if user.MessageBoxW(None,'将以下内容加入本地 LoRA 正文样本？\n\n'+text,title,0x40124)!=6: return
    if not preferences.read()['learning']: return
    try: note=learning.capture(text)
    except (OSError,ValueError): note='保存失败，请稍后重试'
    user.MessageBoxW(None,note,title,0x40000)

def listen():
    global latest
    msg=w.MSG()
    while True:
        wake.wait()
        wake.clear()
        if not latest: continue
        registered=user.RegisterHotKey(None,1,0x4003,0x77)
        try:
            while latest and time.monotonic()<latest[0]:
                if user.GetForegroundWindow()!=latest[1]:
                    latest=None
                    break
                if registered and user.PeekMessageW(c.byref(msg),None,0x312,0x312,1):
                    item=latest
                    latest=None
                    user.UnregisterHotKey(None,1)
                    registered=False
                    preview(item)
                    break
                time.sleep(.04)
            else:
                if latest and time.monotonic()>=latest[0]: latest=None
        finally:
            if registered: user.UnregisterHotKey(None,1)

def start():
    threading.Thread(target=listen,daemon=True).start()

