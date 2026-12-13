"""Repair PIME popups stranded at the desktop origin after a TSF layout failure."""
import ctypes as c
from ctypes import wintypes as w
from pathlib import Path
import sys
import threading
import time

u=c.WinDLL("user32")
H=w.HWND
u.FindWindowExW.argtypes=[H,H,w.LPCWSTR,w.LPCWSTR]
u.FindWindowExW.restype=u.GetForegroundWindow.restype=H
u.GetWindow.argtypes=[H,w.UINT]
u.GetWindow.restype=H
u.GetWindowRect.argtypes=[H,c.POINTER(w.RECT)]
u.IsWindowVisible.argtypes=[H]
u.GetClassNameW.argtypes=[H,w.LPWSTR,c.c_int]
u.SetWindowPos.argtypes=[H,H,c.c_int,c.c_int,c.c_int,c.c_int,w.UINT]
u.MonitorFromPoint.argtypes=[w.POINT,w.DWORD]
u.MonitorFromPoint.restype=w.HANDLE

class Monitor(c.Structure):
    _fields_=[('size',w.DWORD),('bounds',w.RECT),('work',w.RECT),('flags',w.DWORD)]

u.GetMonitorInfoW.argtypes=[w.HANDLE,c.POINTER(Monitor)]

def position(caret,size,area):
    """Place below the caret or flip above near the monitor's bottom edge."""
    x,y,h=caret
    width,height=size
    left,top,right,bottom=area
    below=y+h
    target=below if below+height<=bottom else y-height
    return max(left,min(x,right-width)),max(top,min(target,bottom-height))

def stranded(hwnd,owner):
    if not owner or u.GetForegroundWindow()!=owner or u.GetWindow(hwnd,4)!=owner:
        return None
    rect=w.RECT()
    if not u.IsWindowVisible(hwnd) or not u.GetWindowRect(hwnd,c.byref(rect)):
        return None
    if rect.left or rect.top or rect.right<=0 or rect.bottom<=0:
        return None
    name=c.create_unicode_buffer(64)
    u.GetClassNameW(hwnd,name,len(name))
    if name.value=='LibImeWindow':
        return rect.right,rect.bottom

def caret_reader():
    # Only inspect geometry. Do not request values or text from the editor.
    sys.path.insert(0,str(Path(__file__).parent/'desktop-deps'))
    import comtypes.client as cc
    U=cc.GetModule('UIAutomationCore.dll')
    client=cc.CreateObject(U.CUIAutomation,interface=U.IUIAutomation)
    def locate():
        element=client.GetFocusedElement()
        if not element or element.CurrentIsPassword: return None
        box=element.CurrentBoundingRectangle
        for pattern in (10014,10024):
            try:
                obj=element.GetCurrentPattern(pattern)
                if pattern==10014:
                    ranges=obj.QueryInterface(U.IUIAutomationTextPattern).GetSelection()
                    if ranges.Length!=1: continue
                    span=ranges.GetElement(0)
                else:
                    active,span=obj.QueryInterface(U.IUIAutomationTextPattern2).GetCaretRange()
                    if not active: continue
                coords=span.GetBoundingRectangles()
                if not coords: continue
                x,y,width,h=map(round,coords[-4:])
                if (0<h<=200 and box.left-2<=x<=box.right+2 and
                        box.top-2<=y<=box.bottom+2 and (x or y)):
                    return x,y,h
            except (c.COMError,AttributeError,ValueError,OSError):
                continue
        if 0<box.right-box.left and 0<box.bottom-box.top<=180 and (box.left or box.top):
            return box.left,box.top,box.bottom-box.top
    return locate

def repair(hwnd,owner,locate):
    if not stranded(hwnd,owner): return False
    caret=locate()
    if not caret: return False
    info=Monitor()
    info.size=c.sizeof(info)
    if not u.GetMonitorInfoW(u.MonitorFromPoint(w.POINT(*caret[:2]),2),c.byref(info)):
        return False
    # The normal TSF layout callback may have won the race while COM was busy.
    size=stranded(hwnd,owner)
    if not size: return False
    r=info.work
    x,y=position(caret,size,(r.left,r.top,r.right,r.bottom))
    if not (x or y): return False
    # No resize, z-order change or activation. Never block the IME thread.
    return bool(u.SetWindowPos(hwnd,None,x,y,0,0,0x4015))

def watch():
    if hasattr(u,'SetThreadDpiAwarenessContext'):
        u.SetThreadDpiAwarenessContext(c.c_void_p(-4))
    locate=caret_reader()
    while True:
        time.sleep(.04)
        owner=u.GetForegroundWindow()
        hwnd=None
        while owner:
            hwnd=u.FindWindowExW(None,hwnd,'LibImeWindow',None)
            if not hwnd: break
            try:
                if repair(hwnd,owner,locate): break
            except (c.COMError,ValueError,OSError,AttributeError):
                time.sleep(.15)
                break

def start():
    threading.Thread(target=watch,daemon=True,name='PIME popup placement').start()
