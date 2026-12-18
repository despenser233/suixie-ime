# SPDX-License-Identifier: LGPL-2.1-or-later
"""Capture verified user-authored sentences by cross-checking IME typed evidence against UIA final text."""
from collections import Counter
import ctypes as c
from ctypes import wintypes as w
import queue
import re
import threading
import time

PASSWORD_BLOCKED = object()
MIN_COVERAGE = 0.80
MIN_CHARS = 5
MAX_CHARS = 384
IDLE_TIMEOUT = 60.0

_NORM_RE = re.compile(r'[\u4e00-\u9fff]|[a-z0-9]')
_ZH_SENTENCE_SPLIT = re.compile(r'(?<=[。！？!?])\s*')
_EN_PERIOD_SPLIT = re.compile(
    r'(?<!\d)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bvs)(?<!\bNo)(?<!\be\.g)(?<!\bi\.e)(?<!\betc)\.\s+(?=[A-Za-z\u4e00-\u9fff])'
)
_URL_TOKEN = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)


class _GUID(c.Structure):
    _fields_ = [
        ('Data1', w.DWORD),
        ('Data2', w.WORD),
        ('Data3', w.WORD),
        ('Data4', c.c_ubyte * 8),
    ]


class _GUITHREADINFO(c.Structure):
    _fields_ = [
        ('cbSize', w.DWORD),
        ('flags', w.DWORD),
        ('hwndActive', w.HWND),
        ('hwndFocus', w.HWND),
        ('hwndCapture', w.HWND),
        ('hwndMenuOwner', w.HWND),
        ('hwndMoveSize', w.HWND),
        ('hwndCaret', w.HWND),
        ('rcCaret', w.RECT),
    ]


def _guid(text):
    parts = text.strip('{}').split('-')
    d4 = bytes.fromhex(parts[3] + parts[4])
    return _GUID(int(parts[0], 16), int(parts[1], 16), int(parts[2], 16), (c.c_ubyte * 8)(*d4))


_CLSID_UIA = _guid('ff48dba4-60ef-4201-aa87-54103eef594e')
_IID_UIA = _guid('30cbe57d-d9d0-452a-ab13-7ac5ac4825ee')
_IID_VALUE_PAT = _guid('a94cd8b1-0844-4cd6-9d2d-640537ab39e9')
_IID_TEXT_PAT = _guid('32eba289-3583-42c9-9c59-3b6d9a1e9b6a')

_user32 = c.WinDLL('user32', use_last_error=True)
_ole32 = c.OleDLL('ole32')
_oleaut32 = c.OleDLL('oleaut32')
_oleaut32.SysFreeString.argtypes = [c.c_void_p]
_oleaut32.SysFreeString.restype = None


def _vcall(ptr, idx, restype, *argtypes):
    vtbl = c.cast(c.cast(ptr, c.POINTER(c.c_void_p))[0], c.POINTER(c.c_void_p))
    return c.WINFUNCTYPE(restype, c.c_void_p, *argtypes)(vtbl[idx])


def _release(ptr):
    if ptr and ptr.value:
        try:
            _vcall(ptr, 2, w.ULONG)(ptr)
        except Exception:
            pass
        ptr.value = None


def _take_bstr(bstr_ptr):
    if not bstr_ptr or not bstr_ptr.value:
        return ''
    try:
        return c.wstring_at(bstr_ptr.value)
    finally:
        _oleaut32.SysFreeString(bstr_ptr.value)
        bstr_ptr.value = None


def _read_win32_edit():
    """Fast path (<0.5ms) for standard Win32 EDIT controls; returns None if not an EDIT control."""
    try:
        fg = _user32.GetForegroundWindow()
        if not fg:
            return None
        tid = _user32.GetWindowThreadProcessId(fg, None)
        if not tid:
            return None
        info = _GUITHREADINFO()
        info.cbSize = c.sizeof(_GUITHREADINFO)
        if not _user32.GetGUIThreadInfo(tid, c.byref(info)) or not info.hwndFocus:
            return None
        hwnd = info.hwndFocus
        cls_buf = c.create_unicode_buffer(64)
        _user32.GetClassNameW(hwnd, cls_buf, 64)
        cls_low = cls_buf.value.lower()
        if cls_low != 'edit' and 'richedit' not in cls_low:
            return None
        style = _user32.GetWindowLongW(hwnd, -16)  # GWL_STYLE
        if style & 0x0020:  # ES_PASSWORD
            return PASSWORD_BLOCKED
        length = _user32.SendMessageW(hwnd, 0x000E, 0, 0)  # WM_GETTEXTLENGTH
        if length <= 0 or length > 65536:
            return '' if length == 0 else None
        buf = c.create_unicode_buffer(length + 1)
        _user32.SendMessageW(hwnd, 0x000D, length + 1, buf)  # WM_GETTEXT
        text = buf.value
        start = w.DWORD(0)
        end = w.DWORD(0)
        _user32.SendMessageW(hwnd, 0x00B0, c.byref(start), c.byref(end))  # EM_GETSEL
        if 0 < end.value <= len(text):
            before = text[:end.value]
            line = before.replace('\r\n', '\n').replace('\r', '\n').split('\n')[-1]
            if line.strip():
                return line[-MAX_CHARS:]
        lines = [ln for ln in text.replace('\r\n', '\n').replace('\r', '\n').split('\n') if ln.strip()]
        return lines[-1][-MAX_CHARS:] if lines else ''
    except Exception:
        return None


class _UIAReader:
    """Dedicated MTA worker thread for non-blocking UI Automation text reads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._req = queue.Queue(maxsize=1)
        self._started = False

    def _ensure_started(self):
        with self._lock:
            if not self._started:
                self._started = True
                t = threading.Thread(target=self._loop, daemon=True)
                t.start()

    def _read_once(self, uia):
        elem = c.c_void_p()
        txt_pat = c.c_void_p()
        val_pat = c.c_void_p()
        sel_arr = c.c_void_p()
        rng = c.c_void_p()
        bstr = c.c_void_p()
        try:
            hr = _vcall(uia, 8, c.HRESULT, c.POINTER(c.c_void_p))(uia, c.byref(elem))
            if hr != 0 or not elem.value:
                return None
            is_pw = w.BOOL(0)
            if _vcall(elem, 35, c.HRESULT, c.POINTER(w.BOOL))(elem, c.byref(is_pw)) == 0 and is_pw.value:
                return PASSWORD_BLOCKED

            # Prefer TextPattern (browsers, Electron, VS Code, Win11 Notepad, Qt, Word)
            hr = _vcall(elem, 14, c.HRESULT, c.c_int, c.POINTER(_GUID), c.POINTER(c.c_void_p))(
                elem, 10014, c.byref(_IID_TEXT_PAT), c.byref(txt_pat)
            )
            if hr == 0 and txt_pat.value:
                if _vcall(txt_pat, 5, c.HRESULT, c.POINTER(c.c_void_p))(txt_pat, c.byref(sel_arr)) == 0 and sel_arr.value:
                    arr_len = c.c_int(0)
                    if _vcall(sel_arr, 3, c.HRESULT, c.POINTER(c.c_int))(sel_arr, c.byref(arr_len)) == 0 and arr_len.value > 0:
                        if _vcall(sel_arr, 4, c.HRESULT, c.c_int, c.POINTER(c.c_void_p))(sel_arr, 0, c.byref(rng)) == 0 and rng.value:
                            # ExpandToEnclosingUnit(TextUnit_Paragraph = 4)
                            try:
                                _vcall(rng, 6, c.HRESULT, c.c_int)(rng, 4)
                            except Exception:
                                pass
                            if _vcall(rng, 12, c.HRESULT, c.c_int, c.POINTER(c.c_void_p))(rng, MAX_CHARS, c.byref(bstr)) == 0:
                                text = _take_bstr(bstr)
                                if text.strip():
                                    return text
                _release(rng)
                if _vcall(txt_pat, 7, c.HRESULT, c.POINTER(c.c_void_p))(txt_pat, c.byref(rng)) == 0 and rng.value:
                    if _vcall(rng, 12, c.HRESULT, c.c_int, c.POINTER(c.c_void_p))(rng, MAX_CHARS, c.byref(bstr)) == 0:
                        text = _take_bstr(bstr)
                        if text.strip():
                            return text

            # Fallback to ValuePattern (single-line inputs, chat boxes, dialogs)
            hr = _vcall(elem, 14, c.HRESULT, c.c_int, c.POINTER(_GUID), c.POINTER(c.c_void_p))(
                elem, 10002, c.byref(_IID_VALUE_PAT), c.byref(val_pat)
            )
            if hr == 0 and val_pat.value:
                if _vcall(val_pat, 4, c.HRESULT, c.POINTER(c.c_void_p))(val_pat, c.byref(bstr)) == 0:
                    return _take_bstr(bstr)
            return None
        except Exception:
            return None
        finally:
            if bstr.value:
                _oleaut32.SysFreeString(bstr.value)
            _release(rng)
            _release(sel_arr)
            _release(val_pat)
            _release(txt_pat)
            _release(elem)

    def _loop(self):
        try:
            _ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        except Exception:
            pass
        uia = c.c_void_p()
        try:
            hr = _ole32.CoCreateInstance(c.byref(_CLSID_UIA), None, 1, c.byref(_IID_UIA), c.byref(uia))
            if hr != 0:
                uia.value = None
        except Exception:
            uia.value = None
        while True:
            res_q = self._req.get()
            if res_q is None:
                break
            val = self._read_once(uia) if uia.value else None
            try:
                res_q.put_nowait(val)
            except queue.Full:
                pass
        _release(uia)

    def read(self, timeout=0.035):
        self._ensure_started()
        res_q = queue.Queue(maxsize=1)
        try:
            self._req.put_nowait(res_q)
        except queue.Full:
            return None
        try:
            return res_q.get(timeout=timeout)
        except queue.Empty:
            return None


_uia_reader = _UIAReader()


def read_focused_text(timeout=0.035):
    """Read the focused input box's text (Win32 fast path -> UIA MTA thread), skipping passwords."""
    win32 = _read_win32_edit()
    if win32 is PASSWORD_BLOCKED or (isinstance(win32, str) and win32.strip()):
        return win32
    return _uia_reader.read(timeout=timeout)


def _norm_counter(text):
    return Counter(_NORM_RE.findall((text or '').lower()))


def _split_sentences(line):
    """Split a line into sentences on CJK/ASCII enders and safe English periods (preserving decimals/versions/URLs/abbrevs)."""
    if not line:
        return []
    # Temporarily mask URLs so dots inside URLs never split.
    urls = []
    def _mask(m):
        urls.append(m.group(0))
        return f'\x00URL{len(urls) - 1}\x00'
    masked = _URL_TOKEN.sub(_mask, line)
    chunks = []
    for part in _ZH_SENTENCE_SPLIT.split(masked):
        part = part.strip()
        if not part:
            continue
        # Restore period at end of each split piece from _EN_PERIOD_SPLIT
        sub = _EN_PERIOD_SPLIT.split(part)
        for i, s in enumerate(sub):
            s = s.strip()
            if not s:
                continue
            if i < len(sub) - 1 and not s.endswith('.'):
                s += '.'
            chunks.append(s)
    restored = []
    for ch in chunks:
        for i, u in enumerate(urls):
            ch = ch.replace(f'\x00URL{i}\x00', u)
        restored.append(ch)
    return restored


def _extract_candidates(raw_text):
    """Extract candidate final sentences (last non-empty line, plus its trailing sentence if multi-sentence)."""
    if not raw_text:
        return []
    lines = [ln.strip() for ln in raw_text.replace('\r\n', '\n').replace('\r', '\n').split('\n') if ln.strip()]
    if not lines:
        return []
    last_line = lines[-1][-MAX_CHARS:].strip()
    out = [last_line]
    parts = _split_sentences(last_line)
    if len(parts) > 1 and parts[-1] != last_line:
        out.append(parts[-1])
    return out


def _lcs_len(a, b):
    """Length of longest common subsequence for short normalized char lists (bounded to MAX_CHARS)."""
    if not a or not b:
        return 0
    if len(a) > 160:
        a = a[-160:]
    if len(b) > 160:
        b = b[-160:]
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


class SentenceEvidence:
    """Tracks IME-typed character evidence and verifies UIA final text to reject pasted/non-user text."""

    def __init__(self):
        self.typed_counts = Counter()
        self.typed_seq = []
        self.fallback_text = ''
        self.cursor_moved = False
        self.had_paste = False
        self.had_undo = False
        self.last_time = 0.0

    @property
    def dirty(self):
        return self.cursor_moved or self.had_paste or self.had_undo

    def has_evidence(self):
        return bool(self.typed_counts or self.fallback_text)

    def reset(self):
        self.typed_counts.clear()
        self.typed_seq.clear()
        self.fallback_text = ''
        self.cursor_moved = False
        self.had_paste = False
        self.had_undo = False
        self.last_time = 0.0

    def record_typed(self, text, now=None):
        if not text:
            return
        ts = time.monotonic() if now is None else now
        norm = _NORM_RE.findall(text.lower())
        self.typed_counts.update(norm)
        self.typed_seq.extend(norm)
        if len(self.typed_seq) > MAX_CHARS * 2:
            self.typed_seq = self.typed_seq[-MAX_CHARS * 2:]
        self.fallback_text += text
        self.last_time = ts

    def record_backspace(self):
        if self.fallback_text:
            removed = self.fallback_text[-1]
            self.fallback_text = self.fallback_text[:-1]
            self.last_time = time.monotonic()
            # Revoke character evidence for confirmed trailing backspaces (no cursor jump / paste / undo).
            if not self.dirty:
                for nc in _NORM_RE.findall(removed.lower()):
                    if self.typed_counts.get(nc, 0) > 1:
                        self.typed_counts[nc] -= 1
                    else:
                        self.typed_counts.pop(nc, None)
                    if self.typed_seq and self.typed_seq[-1] == nc:
                        self.typed_seq.pop()

    def mark_cursor_move(self):
        self.cursor_moved = True

    def mark_paste(self):
        self.had_paste = True

    def mark_undo(self):
        self.had_undo = True

    def mark_dirty(self):
        """Legacy helper: marks cursor/edit state as non-linear without clearing typed evidence."""
        self.cursor_moved = True

    def verify_final_text(self, final_text, min_coverage=MIN_COVERAGE, min_chars=MIN_CHARS):
        if not final_text or not self.typed_counts:
            return None
        # If an explicit paste occurred, require 100% character coverage so pasted fragments cannot sneak in.
        req_cov = 1.0 if self.had_paste else min_coverage
        for cand in _extract_candidates(final_text):
            if len(cand) < min_chars:
                continue
            cand_norm = _NORM_RE.findall(cand.lower())
            total = len(cand_norm)
            if total < min_chars:
                continue
            cc = Counter(cand_norm)
            matched = sum((cc & self.typed_counts).values())
            if (matched / total) < req_cov:
                continue
            # Order sanity check: rejects reversed/scrambled pastes reusing the same characters (e.g. EDCBA vs ABCDE)
            # while allowing genuine mid-sentence cursor insertions (LCS remains >= 0.55).
            if total >= 5 and self.typed_seq:
                lcs = _lcs_len(self.typed_seq, cand_norm)
                if (lcs / total) < 0.55:
                    continue
            return cand
        return None

    def resolve(self, uia_text=None, min_coverage=MIN_COVERAGE, min_chars=MIN_CHARS):
        """Return verified sentence text or None.
        - If UIA reports a password box -> always None.
        - If UIA returned non-empty text -> MUST pass typed-evidence verification (blocks pastes!).
        - If UIA is unavailable/empty -> fall back to clean local buffer only when not dirty.
        """
        if uia_text is PASSWORD_BLOCKED:
            return None
        if isinstance(uia_text, str) and uia_text.strip():
            return self.verify_final_text(uia_text, min_coverage=min_coverage, min_chars=min_chars)
        if not self.dirty:
            fb = self.fallback_text.strip()
            if len(fb) >= min_chars:
                return fb
        return None
