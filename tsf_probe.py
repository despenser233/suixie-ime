"""Run in a fresh process. Only exercise the calling thread's TSF document."""
import ctypes as c
from uuid import UUID

P = c.c_void_p
def call(obj, slot, *args):
    addr = c.cast(obj, c.POINTER(c.POINTER(P))).contents[slot]
    result = c.WINFUNCTYPE(c.c_long, P, *([P]*len(args)))(addr)(obj, *args)
    if result < 0:
        raise OSError(hex(result & 0xffffffff))
    return result

def guid(s):
    return c.create_string_buffer(UUID(s).bytes_le)

def probe():
    ole = c.oledll.ole32
    ole.CoInitializeEx(None, 2)
    mgr, doc, focused = P(), P(), P()
    active = False
    try:
        ole.CoCreateInstance(guid('529a9e6b-6587-4f23-ab9e-9c7d683e3c50'), None, 1,
                             guid('aa80e801-2021-11d2-93e0-0060b067b86e'), c.byref(mgr))
        client = c.c_ulong()
        call(mgr, 3, c.byref(client))
        active = True
        call(mgr, 7, c.byref(focused))
        print('Initial TSF document:', bool(focused))
        if focused:
            return
        call(mgr, 5, c.byref(doc))
        call(mgr, 8, doc)
        call(mgr, 7, c.byref(focused))
        print('Own document focused:', bool(focused) and focused.value == doc.value)
    finally:
        if focused: call(focused, 2)
        if doc:
            call(mgr, 8, None)
            call(doc, 2)
        if active: call(mgr, 4)
        if mgr: call(mgr, 2)
        c.windll.ole32.CoUninitialize()

if __name__ == '__main__':
    probe()
