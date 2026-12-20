# SPDX-License-Identifier: LGPL-2.1-or-later
"""Warm up the Suixie PIME backend right after logon.

The PIME text service only connects to PIMELauncher when it is first
activated.  That first activation used to pay for spawning the Python
backend, loading Rime and the pinyin caches.  On a cold boot that can
easily exceed the TSF client's 2-second activation timeout, which makes
PIME drop the connection and retry while the user only sees raw English.

This script is a tiny, short-lived PIME pipe client.  It sends the same
init + onActivate handshake as the real TSF client, waits for the backend
to finish warming, then disconnects.  PIMELauncher keeps the backend (and
its initialized Rime module and worker process) alive, so the first real
keystroke is cheap.

Requests deliberately omit seqNum: PIMELauncher's hang watchdog only
tracks requests that carry a seqNum.  This lets a genuinely cold Rime
deployment finish without being mistaken for a hung backend and killed
after 15 seconds.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

GUID = "{D0591405-9035-47E7-A03A-33935185F9DE}"
PIME_ROOT = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "PIME"
LAUNCHER = PIME_ROOT / "PIMELauncher.exe"

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
FILE_FLAG_OVERLAPPED = 0x40000000
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
ERROR_IO_PENDING = 997
ERROR_PIPE_BUSY = 231
ERROR_FILE_NOT_FOUND = 2
ERROR_ALREADY_EXISTS = 183
CREATE_NO_WINDOW = 0x08000000
INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
]
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
kernel32.WaitNamedPipeW.restype = wintypes.BOOL
kernel32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.CreateEventW.restype = wintypes.HANDLE
kernel32.ResetEvent.argtypes = [wintypes.HANDLE]
kernel32.ResetEvent.restype = wintypes.BOOL
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
kernel32.CancelIoEx.restype = wintypes.BOOL
kernel32.GetOverlappedResult.argtypes = [
    wintypes.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
]
kernel32.GetOverlappedResult.restype = wintypes.BOOL
kernel32.ReadFile.argtypes = [
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED),
]
kernel32.ReadFile.restype = wintypes.BOOL
kernel32.WriteFile.argtypes = [
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED),
]
kernel32.WriteFile.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.CreateMutexW.restype = wintypes.HANDLE
advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
advapi32.GetUserNameW.argtypes = [wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
advapi32.GetUserNameW.restype = wintypes.BOOL


def current_user() -> str:
    buf = ctypes.create_unicode_buffer(257)
    size = wintypes.DWORD(257)
    if advapi32.GetUserNameW(buf, ctypes.byref(size)):
        return buf.value
    return os.environ.get("USERNAME", "")


def log_path() -> Path:
    override = os.environ.get("SUIXIE_PREWARM_LOG")
    if override:
        return Path(override)
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return base / "SuixieIME" / "prewarm.log"


def log(message: str) -> None:
    path = log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 1024 * 1024:
            old = path.with_suffix(".log.old")
            try:
                old.unlink(missing_ok=True)
                path.replace(old)
            except OSError:
                pass
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {message}\n")
    except OSError:
        pass


def acquire_mutex():
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, True, r"Local\SuixieIME_Prewarm")
    if not handle:
        return None
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return handle


class PipeTimeout(TimeoutError):
    pass


class PipeClosed(OSError):
    pass


class PipeClient:
    def __init__(self, pipe_path: str):
        self.pipe_path = pipe_path
        self.handle = kernel32.CreateFileW(
            pipe_path, GENERIC_READ | GENERIC_WRITE, 0, None,
            OPEN_EXISTING, FILE_FLAG_OVERLAPPED, None,
        )
        if not self.handle or self.handle == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise OSError(err, f"CreateFileW failed for {pipe_path}")
        self.event = kernel32.CreateEventW(None, True, False, None)
        if not self.event:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(self.handle)
            self.handle = None
            raise OSError(err, "CreateEventW failed")
        self.read_buf = bytearray()

    def close(self) -> None:
        if getattr(self, "handle", None):
            kernel32.CloseHandle(self.handle)
            self.handle = None
        if getattr(self, "event", None):
            kernel32.CloseHandle(self.event)
            self.event = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def write_line(self, payload: bytes, timeout: float) -> None:
        if not payload.endswith(b"\n"):
            payload += b"\n"
        deadline = time.monotonic() + timeout
        offset = 0
        while offset < len(payload):
            chunk = payload[offset:]
            buf = ctypes.create_string_buffer(chunk, len(chunk))
            ov = OVERLAPPED()
            ov.hEvent = self.event
            kernel32.ResetEvent(self.event)
            written = wintypes.DWORD(0)
            ok = kernel32.WriteFile(
                self.handle, ctypes.cast(buf, wintypes.LPVOID), len(chunk),
                ctypes.byref(written), ctypes.byref(ov),
            )
            if ok:
                count = written.value
            else:
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    if err in (109, 232, 233):
                        raise PipeClosed(err, "PIME pipe closed")
                    raise OSError(err, "WriteFile failed")
                count = self._wait_count(ov, max(0.1, deadline - time.monotonic()))
            if count <= 0:
                raise PipeClosed(0, "PIME pipe closed")
            offset += count

    def _wait_count(self, ov: OVERLAPPED, timeout: float) -> int:
        ms = max(1, int(timeout * 1000))
        rc = kernel32.WaitForSingleObject(self.event, ms)
        if rc == WAIT_OBJECT_0:
            n = wintypes.DWORD(0)
            if not kernel32.GetOverlappedResult(self.handle, ctypes.byref(ov), ctypes.byref(n), False):
                err = ctypes.get_last_error()
                if err in (109, 232, 233):
                    raise PipeClosed(err, "PIME pipe closed")
                raise OSError(err, "GetOverlappedResult failed")
            return n.value
        if rc == WAIT_TIMEOUT:
            kernel32.CancelIoEx(self.handle, ctypes.byref(ov))
            n = wintypes.DWORD(0)
            kernel32.GetOverlappedResult(self.handle, ctypes.byref(ov), ctypes.byref(n), True)
            raise PipeTimeout("PIME pipe operation timed out")
        raise OSError(ctypes.get_last_error(), "WaitForSingleObject failed")

    def read_line(self, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        while True:
            pos = self.read_buf.find(b"\n")
            if pos >= 0:
                line = bytes(self.read_buf[:pos])
                del self.read_buf[:pos + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PipeTimeout("PIME pipe read timed out")
            buf = ctypes.create_string_buffer(4096)
            ov = OVERLAPPED()
            ov.hEvent = self.event
            kernel32.ResetEvent(self.event)
            got = wintypes.DWORD(0)
            ok = kernel32.ReadFile(
                self.handle, ctypes.cast(buf, wintypes.LPVOID), 4096,
                ctypes.byref(got), ctypes.byref(ov),
            )
            if ok:
                count = got.value
            else:
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    if err in (109, 232, 233):  # broken pipe / no data / not connected
                        raise PipeClosed(err, "PIME pipe closed")
                    raise OSError(err, "ReadFile failed")
                count = self._wait_count(ov, remaining)
            if count == 0:
                raise PipeClosed(0, "PIME pipe closed")
            self.read_buf += buf.raw[:count]

    def rpc(self, request: dict, timeout: float) -> dict:
        payload = (json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8")
        self.write_line(payload, min(timeout, 10.0))
        deadline = time.monotonic() + timeout
        while True:
            line = self.read_line(max(0.1, deadline - time.monotonic()))
            if not line.strip():
                continue
            try:
                reply = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(reply, dict):
                return reply


def _pipe_path() -> str:
    user = current_user()
    if not user:
        raise RuntimeError("cannot determine current user name")
    return rf"\\.\pipe\{user}\PIME\Launcher"


def attempt(pipe_path: str, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    # WaitNamedPipe returns immediately when an instance is free.
    if not kernel32.WaitNamedPipeW(pipe_path, min(2000, int(max(0.1, remaining) * 1000))):
        return False
    try:
        with PipeClient(pipe_path) as client:
            init = {
                "method": "init",
                "id": GUID,
                "isWindows8Above": True,
                "isMetroApp": False,
                "isUiLess": False,
                "isConsole": False,
            }
            init_reply = client.rpc(init, min(30.0, max(1.0, deadline - time.monotonic())))
            if not init_reply.get("success"):
                log(f"init failed: {init_reply!r}")
                return False
            t0 = time.monotonic()
            act_reply = client.rpc(
                {"method": "onActivate", "isKeyboardOpen": False},
                max(1.0, deadline - time.monotonic()),
            )
            elapsed = time.monotonic() - t0
            if not act_reply.get("success"):
                log(f"onActivate failed after {elapsed:.2f}s: {act_reply!r}")
                return False
            log(f"prewarmed in {elapsed:.2f}s")
            return True
    except PipeTimeout as exc:
        log(f"timeout: {exc}")
        return False
    except (OSError, RuntimeError, ValueError) as exc:
        log(f"attempt failed: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    mutex = acquire_mutex()
    if mutex is None:
        return 0
    start = time.monotonic()
    deadline = start + 180.0
    pipe_path = _pipe_path()
    launched = False
    last_attempt = 0.0
    try:
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now - last_attempt >= 1.0:
                last_attempt = now
                if attempt(pipe_path, deadline):
                    return 0
            if not launched and time.monotonic() - start > 15.0:
                # The PIME startup shortcut normally starts the launcher.  If it
                # was delayed or missed, start it ourselves; the launcher has a
                # single-instance mutex, so this is harmless when already running.
                if LAUNCHER.exists():
                    try:
                        subprocess.Popen(
                            [str(LAUNCHER)], cwd=str(PIME_ROOT),
                            creationflags=CREATE_NO_WINDOW,
                        )
                        log("started PIMELauncher")
                    except OSError as exc:
                        log(f"could not start PIMELauncher: {exc}")
                launched = True
            time.sleep(0.3)
        log(f"gave up after {time.monotonic() - start:.1f}s")
        return 1
    finally:
        if mutex:
            kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    sys.exit(main())
