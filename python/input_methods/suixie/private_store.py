"""Plaintext UTF-8 storage with transparent read fallback for legacy DPAPI files."""
import ctypes as c
from ctypes import wintypes as w
import os
import tempfile

class Blob(c.Structure):
    _fields_=[('size',w.DWORD),('data',c.c_void_p)]

crypt=c.WinDLL('crypt32',use_last_error=True)
free=c.WinDLL('kernel32').LocalFree
free.argtypes=[c.c_void_p]
free.restype=c.c_void_p

def unprotect(data):
    buf=c.create_string_buffer(data)
    src=Blob(len(data),c.addressof(buf))
    dst=Blob()
    fn=crypt.CryptUnprotectData
    fn.argtypes=[c.POINTER(Blob),c.c_void_p,c.c_void_p,c.c_void_p,c.c_void_p,w.DWORD,c.POINTER(Blob)]
    fn.restype=w.BOOL
    if not fn(c.byref(src),None,None,None,None,1,c.byref(dst)):
        raise c.WinError(c.get_last_error())
    try:
        return c.string_at(dst.data,dst.size)
    finally:
        free(dst.data)

def write(path,text):
    data=text.encode('utf8')
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        name=f.name
        f.write(data)
    try:
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def read(path):
    if not path.exists(): return ''
    raw=path.read_bytes()
    try:
        return raw.decode('utf8')
    except UnicodeDecodeError:
        return unprotect(raw).decode('utf8')
