# -*- coding: utf-8 -*-
"""Regression tests for P0 pagination bugs:
1. Selecting candidates after paging must commit the exact visible word (never flip back to page 0).
2. Subsequent pages must exclude every word already shown on page 0 (including AI/English mixed entries)
   while keeping native words pushed off page 0 (e.g. '亥' for 'hai').
3. Round-trip paging, EOF paging, punctuation commit from page 1+, partial commit, Backspace/Esc reset.
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "suixie-ime" / "python"
for _p in (str(ROOT), str(PLUGIN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _install_pime_stub():
    if "textService" not in sys.modules:
        ts = types.ModuleType("textService")

        class _TextService:
            def __init__(self, client=None):
                self.client = client
                self._commit = ""
                self._comp = ""
                self._cands = []
                self._cursor = 0
                self.showCandidates = False

            def setCommitString(self, s):
                self._commit = s

            def setCompositionString(self, s):
                self._comp = s

            def setCompositionCursor(self, i):
                pass

            def setCandidateList(self, items):
                self._cands = list(items)

            def setCandidateCursor(self, i):
                self._cursor = i

            def setShowCandidates(self, flag):
                self.showCandidates = bool(flag)

        ts.TextService = _TextService
        sys.modules["textService"] = ts

    if "keycodes" not in sys.modules:
        kc = types.ModuleType("keycodes")
        kc.VK_BACK = 8
        kc.VK_TAB = 9
        kc.VK_RETURN = 13
        kc.VK_SHIFT = 16
        kc.VK_CONTROL = 17
        kc.VK_MENU = 18
        kc.VK_CAPITAL = 20
        kc.VK_ESCAPE = 27
        kc.VK_SPACE = 32
        kc.VK_UP = 38
        kc.VK_DOWN = 40
        sys.modules["keycodes"] = kc


_install_pime_stub()
from input_methods.suixie import ime as ime_mod
from input_methods.suixie import rime_engine


class _KeyEvent:
    def __init__(self, key_code, shift=False, ctrl=False, alt=False, caps=False, char_code=0):
        self.keyCode = key_code
        self.charCode = char_code
        self._shift = shift
        self._ctrl = ctrl
        self._alt = alt
        self._caps = caps

    def isKeyDown(self, vk):
        if vk == 16:
            return self._shift
        if vk == 17:
            return self._ctrl
        if vk == 18:
            return self._alt
        return False

    def isKeyToggled(self, vk):
        return self._caps if vk == 20 else False


def _make_service(rime_dir, count=8, mode=2):
    svc = ime_mod.SuixieTextService(client=None)
    svc.rime = rime_engine.Engine(user_dir=rime_dir, ephemeral=False)
    svc.predict = None
    svc._shadow.enabled = False
    svc.options = {
        "ai": 0,
        "learning": 0,
        "mode": mode,
        "count": count,
        "probability": 0,
        "context": 128,
        "rerank": 1,
        "dynamic_rerank": 0,
        "multitoken": 0,
        "first_token_direct": 0,
    }
    return svc


def _type_letters(svc, text):
    for ch in text:
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(ord(ch.upper())))


class TestPagingFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="suixie-paging-test-")
        cls.rime_dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _collect_all_native_words(self, svc, code, count=8, mode=2):
        eng = rime_engine.Engine(user_dir=self.rime_dir, ephemeral=False)
        try:
            eng.step("clear")
            words = []
            prev = None
            page_words = []
            for ch in code:
                _, _, page_words = eng.step(ord(ch), mode, count, False)
            while page_words and tuple(page_words) != prev:
                prev = tuple(page_words)
                words.extend(page_words)
                _, _, page_words = eng.step(0xFF56, mode, count, False)
            return words
        finally:
            eng.close()

    def test_hai_no_duplicate_and_exact_commit_all_pages(self):
        svc = _make_service(self.rime_dir, count=8, mode=2)
        try:
            _type_letters(svc, "hai")
            page0 = list(svc.words)
            self.assertTrue(page0, "page0 should not be empty")

            # Collect all display pages using PageDown (0x22)
            pages = [page0]
            seen_pages = {tuple(page0)}
            for _ in range(10):
                svc.onKeyDown(_KeyEvent(0x22))
                cur = list(svc.words)
                if tuple(cur) in seen_pages:
                    break
                seen_pages.add(tuple(cur))
                pages.append(cur)

            self.assertGreaterEqual(len(pages), 2, "hai should have at least 2 pages")
            p0_set = set(pages[0])
            for pi in range(1, len(pages)):
                overlap = p0_set & set(pages[pi])
                self.assertEqual(overlap, set(), f"page {pi} overlapped page 0: {overlap}")

            # Verify no native Rime words were lost (including '亥' pushed off page 0)
            all_displayed = [w for p in pages for w in p]
            native_all = self._collect_all_native_words(svc, "hai", count=8, mode=2)
            for nw in native_all[: len(pages) * 8]:
                self.assertIn(nw, all_displayed, f"missing native word {nw!r}")
            if "亥" in native_all:
                self.assertIn("亥", all_displayed)

            # Verify round-trip back to page 0 matches exact original order
            for _ in range(len(pages) + 2):
                svc.onKeyDown(_KeyEvent(0x21))
            self.assertEqual(list(svc.words), page0)

            # Verify EVERY visible item on pages 0 and 1 commits its EXACT text via digits 1..N
            found_helium = False
            for pi in range(min(2, len(pages))):
                for slot, expected in enumerate(pages[pi]):
                    svc.clear()
                    _type_letters(svc, "hai")
                    for _ in range(pi):
                        svc.onKeyDown(_KeyEvent(0x22))
                    self.assertEqual(svc.words[slot], expected)
                    svc._commit = ""
                    svc.onKeyDown(_KeyEvent(49 + slot))
                    self.assertEqual(
                        svc._commit,
                        expected,
                        f"page={pi} slot={slot}: displayed={expected!r}, committed={svc._commit!r}",
                    )
                    if expected == "氦":
                        found_helium = True
            self.assertTrue(found_helium, "expected to test committing '氦' on page 1")

            # Verify EOF extra PageDown does not desync selection
            svc.clear()
            _type_letters(svc, "hai")
            for _ in range(len(pages) + 3):
                svc.onKeyDown(_KeyEvent(0xBB))  # '=' key
            last_page = list(svc.words)
            svc._commit = ""
            svc.onKeyDown(_KeyEvent(49 + min(1, len(last_page) - 1)))
            self.assertEqual(svc._commit, last_page[min(1, len(last_page) - 1)])

            # Verify Down+Space commits the highlighted item on page 1
            svc.clear()
            _type_letters(svc, "hai")
            svc.onKeyDown(_KeyEvent(0xBB))
            target_idx = min(2, len(svc.words) - 1)
            expected = svc.words[target_idx]
            for _ in range(target_idx):
                svc.onKeyDown(_KeyEvent(40))  # VK_DOWN
            svc._commit = ""
            svc.onKeyDown(_KeyEvent(32))  # VK_SPACE
            self.assertEqual(svc._commit, expected)
        finally:
            svc.rime.close()

    def test_three_page_code_no_overlap_and_equal_minus_keys(self):
        svc = _make_service(self.rime_dir, count=8, mode=2)
        try:
            _type_letters(svc, "shi")
            pages = [list(svc.words)]
            for _ in range(3):
                svc.onKeyDown(_KeyEvent(0xBB))  # '='
                pages.append(list(svc.words))
            self.assertEqual(len(pages), 4)
            p0 = set(pages[0])
            for i in range(1, len(pages)):
                self.assertEqual(p0 & set(pages[i]), set())

            # Page back with '-' to page 2 and pick item 3
            svc.onKeyDown(_KeyEvent(0xBD))  # '-'
            self.assertEqual(list(svc.words), pages[2])
            expected = svc.words[2]
            svc._commit = ""
            svc.onKeyDown(_KeyEvent(51))  # '3'
            self.assertEqual(svc._commit, expected)

            # Backspace & Esc reset paging state cleanly
            svc.clear()
            _type_letters(svc, "shi")
            svc.onKeyDown(_KeyEvent(0xBB))
            svc.onKeyDown(_KeyEvent(8))  # VK_BACK -> 'sh'
            self.assertEqual(svc._disp_page_idx, 0)
            svc.onKeyDown(_KeyEvent(27))  # VK_ESCAPE
            self.assertEqual(svc.code, "")
            self.assertEqual(svc._disp_pages, [])
        finally:
            svc.rime.close()

    def test_ai_promoted_deep_page_word_excluded_later(self):
        svc = _make_service(self.rime_dir, count=8, mode=2)
        try:
            _type_letters(svc, "hai")
            # Simulate AI promoting '氦' from native page 1 onto displayed page 0
            deep_word = "氦"
            custom_page0 = [[deep_word, 0.9]] + list(svc.rime_page[:7])
            svc.display(custom_page0)
            self.assertEqual(svc.words[0], deep_word)

            svc.onKeyDown(_KeyEvent(0x22))
            self.assertNotIn(deep_word, svc.words)
            for w in svc.words:
                self.assertNotIn(w, {deep_word} | set(svc.rime_page[:7]))

            # Picking an item on page 1 still commits the exact visible word
            expected = svc.words[1]
            svc._commit = ""
            svc.onKeyDown(_KeyEvent(50))
            self.assertEqual(svc._commit, expected)
        finally:
            svc.rime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
