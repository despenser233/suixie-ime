"""Bounded Win32 fallback for the focused standard EDIT control only."""
import ctypes as c
from ctypes import wintypes as w

u = c.WinDLL("user32", use_last_error=True)
class GUI(c.Structure):
    _fields_ = [('size', w.DWORD), ('flags',w.DWORD)] + [
        (name,w.HWND) for name in ('active','focus','capture','menu','move','caret')
    ] + [('rect',w.RECT)]

u.GetGUIThreadInfo.argtypes = [w.DWORD,c.POINTER(GUI)]
u.GetClassNameW.argtypes = [w.HWND,w.LPWSTR,c.c_int]
u.GetWindowLongW.argtypes = [w.HWND,c.c_int]
u.ClientToScreen.argtypes = [w.HWND,c.POINTER(w.POINT)]
u.SendMessageTimeoutW.argtypes = [w.HWND,w.UINT,w.WPARAM,w.LPARAM,w.UINT,w.UINT,c.POINTER(c.c_size_t)]
u.SendMessageTimeoutW.restype = w.LPARAM
u.GetWindowThreadProcessId.argtypes = [w.HWND,c.POINTER(w.DWORD)]

def query(hwnd,msg,wp=0,lp=0):
    result = c.c_size_t()
    if not u.SendMessageTimeoutW(hwnd,msg,wp,lp,0x22,25,c.byref(result)):
        raise OSError('EDIT unavailable')
    return result.value

def native_edit(target, e):
    if e.CurrentControlType != 50004 or e.CurrentIsPassword or not e.CurrentIsEnabled:
        return None
    hwnd = e.CurrentNativeWindowHandle
    if not hwnd or not e.CurrentHasKeyboardFocus:
        return None
    info = GUI(c.sizeof(GUI))
    pid = w.DWORD()
    name = c.create_unicode_buffer(64)
    def valid():
        return (u.GetGUIThreadInfo(0,c.byref(info)) and info.active == target[0]
                and info.focus == hwnd and info.caret == hwnd
                and u.GetWindowThreadProcessId(hwnd,c.byref(pid)) and pid.value == target[1]
                and u.GetClassNameW(hwnd,name,64) and name.value.lower() == 'edit'
                and not u.GetWindowLongW(hwnd,-16) & (0x20 | 0x800 | 0x08000000)
                and not query(hwnd,0xD2))  # EM_GETPASSWORDCHAR
    try:
        if not valid():
            return None
        sel = query(hwnd,0xB0)  # EM_GETSEL
        end = sel & 0xffff
        if end == 0xffff or end != sel >> 16 or end > 32768:
            return None
        buf = c.create_unicode_buffer(end+1)
        if query(hwnd,0xD,end+1,c.addressof(buf)) != end:
            return None
        if not valid() or query(hwnd,0xB0) != sel:
            return None
        pt = w.POINT(info.rect.left,info.rect.top)
        if u.ClientToScreen(hwnd,c.byref(pt)):
            return buf.value[-384:],pt.x,pt.y,max(12,info.rect.bottom-info.rect.top)
    except (OSError,ValueError):
        return None
