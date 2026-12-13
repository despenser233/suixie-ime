import ctypes as c
from unittest.mock import MagicMock,patch
import os
import _paths
_paths.setup()
import desktop_predict as d
u=d.user
root=u.CreateWindowExW(0,'STATIC','Suixie test',0x10cf0000,50,50,420,160,None,None,None,None)
u.SetActiveWindow(root)
try:
 for style,start,end,ok in [(0,4,4,True),(0,1,4,False),(32,4,4,False),(2048,4,4,False)]:
  hwnd=u.CreateWindowExW(0,'EDIT','ab\U0001f600cd',0x50000000|style,5,5,350,40,root,None,None,None)
  u.SetFocus(hwnd)
  u.SendMessageW(hwnd,0xb1,start,end)
  import native_edit as n
  # Exercise our test thread without stealing desktop focus.
  gui=n.u.GetGUIThreadInfo
  tid=c.windll.kernel32.GetCurrentThreadId()
  e=MagicMock(CurrentControlType=50004,CurrentNativeWindowHandle=hwnd,CurrentIsEnabled=True,CurrentIsPassword=False,CurrentHasKeyboardFocus=True,CurrentFrameworkId='Win32')
  e.GetRuntimeId.return_value=[1]
  with patch.object(n.u,'GetGUIThreadInfo',lambda _,ptr: gui(tid,ptr)), patch.object(d,'draft',side_effect=ValueError()):
   point,text,src=d.read_context((root,os.getpid(),(1,)),e)
   print(style,start,end,src)
   assert (point is not None)==ok
   if ok: assert text=='ab\U0001f600' and src=='win32'
  u.DestroyWindow(hwnd)
finally:
 u.DestroyWindow(root)

