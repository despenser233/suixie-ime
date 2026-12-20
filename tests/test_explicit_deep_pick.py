# -*- coding: utf-8 -*-
"""Regression tests for explicit deep-page pick persistence & page-0 visibility.

Covers:
1. Pre-seed hai -> 孩: 5 only; flip and pick 氦 once -> count == 1 in memory & on disk,
   visible on page 0 immediately AND after restarting a new service instance.
2. Second cross-session pick accumulates to count == 2 (never fakes 2 on first pick).
3. Non-hai code (general, no special-casing).
4. Normal page-0 single pick is NOT persisted as an explicit preference.
5. Learning OFF does not record or promote.
6. Undo/reselect cancels the accidental explicit pick.
7. Page 1+ dedups the promoted explicit word.
"""
import json
import sys
import tempfile
import time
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
                self.keyboardOpen = True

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

            def customizeUI(self, **kwargs):
                pass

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
from input_methods.suixie import habits, ime as ime_mod, personal_vocab, rime_engine


class _KeyEvent:
    def __init__(self, key_code, char_code=0):
        self.keyCode = key_code
        self.charCode = char_code

    def isKeyDown(self, vk):
        return False

    def isKeyToggled(self, vk):
        return False


def _type_letters(svc, text):
    for ch in text:
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(ord(ch.upper())))


class TestExplicitDeepPick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="suixie-deep-pick-")
        cls.base = Path(cls._tmp.name)
        cls.rime_dir = cls.base / "rime"
        cls.rime_dir.mkdir(parents=True, exist_ok=True)
        cls.vocab_file = cls.base / "personal_vocab.json"
        cls._orig_pv_file = personal_vocab.FILE
        personal_vocab.FILE = cls.vocab_file

    @classmethod
    def tearDownClass(cls):
        personal_vocab.FILE = cls._orig_pv_file
        cls._tmp.cleanup()

    def _reset_store(self, code_prefs=None, explicit=None):
        data = {
            "version": 1,
            "counts": {},
            "code_prefs": dict(code_prefs or {}),
            "explicit_code_prefs": dict(explicit or {}),
            "user_words": {},
            "en_words": [],
            "phrases": {},
            "phrase_candidates": {},
        }
        self.vocab_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _read_store(self):
        return json.loads(self.vocab_file.read_text(encoding="utf-8"))

    def _make_svc(self, learning=1, count=8):
        svc = ime_mod.SuixieTextService(client=object())
        svc.rime = rime_engine.Engine(user_dir=self.rime_dir, ephemeral=False)
        svc.predict = None
        svc._shadow.enabled = False
        svc.options = {
            "ai": 0,
            "learning": learning,
            "mode": 2,
            "count": count,
            "probability": 0,
            "context": 128,
            "rerank": 1,
            "dynamic_rerank": 0,
            "multitoken": 0,
            "first_token_direct": 0,
        }
        svc._restore_habits()
        return svc

    def _flush_and_close(self, svc):
        rime = svc.rime
        svc.onDeactivate()
        svc._code_prefs.flush(timeout=2.0)
        svc._habits.flush(timeout=2.0)
        time.sleep(0.08)
        if rime is not None and svc.rime is rime:
            rime.close()

    def test_single_deep_pick_hai_persists_and_shows_on_page0(self):
        self._reset_store(code_prefs={"hai\t孩": 5})

        # Instance 1: pick 氦 ONCE from page 1
        svc1 = self._make_svc(learning=1, count=8)
        _type_letters(svc1, "hai")
        self.assertNotIn("氦", svc1.words)
        svc1.onKeyDown(_KeyEvent(0x22))  # PageDown
        idx = svc1.words.index("氦")
        svc1._commit = ""
        svc1.onKeyDown(_KeyEvent(49 + idx))
        self.assertEqual(svc1._commit, "氦")
        self.assertEqual(svc1.memory.entries[("hai", "氦")][0], 1)

        # Immediately re-type hai in SAME instance -> 氦 must be on page 0
        _type_letters(svc1, "hai")
        self.assertIn("氦", svc1.words, f"氦 not on page 0 in same session: {svc1.words}")
        # PageDown must NOT repeat 氦
        svc1.onKeyDown(_KeyEvent(0x22))
        self.assertNotIn("氦", svc1.words)
        svc1.clear()
        self._flush_and_close(svc1)

        # Check disk: count is EXACTLY 1, 孩 stays 5
        st1 = self._read_store()
        self.assertEqual(st1["code_prefs"].get("hai\t氦"), 1)
        self.assertEqual(st1["code_prefs"].get("hai\t孩"), 5)
        self.assertIn("hai\t氦", st1["explicit_code_prefs"])

        # Instance 2: fresh instance restores count == 1 and shows 氦 on page 0
        svc2 = self._make_svc(learning=1, count=8)
        self.assertEqual(svc2.memory.entries[("hai", "氦")][0], 1)
        _type_letters(svc2, "hai")
        self.assertIn("氦", svc2.words, f"氦 not on page 0 after restart: {svc2.words}")
        # Simulate a second explicit pick from page 1 (reset store temporarily? No, pick on page 0 increments to 2!)
        idx2 = svc2.words.index("氦")
        svc2._commit = ""
        svc2.onKeyDown(_KeyEvent(49 + idx2))
        self.assertEqual(svc2._commit, "氦")
        self.assertEqual(svc2.memory.entries[("hai", "氦")][0], 2)
        self._flush_and_close(svc2)

        st2 = self._read_store()
        self.assertEqual(st2["code_prefs"].get("hai\t氦"), 2)
        self.assertEqual(st2["code_prefs"].get("hai\t孩"), 5)

        # Instance 3: count == 2 still restored & visible on page 0
        svc3 = self._make_svc(learning=1, count=8)
        self.assertEqual(svc3.memory.entries[("hai", "氦")][0], 2)
        _type_letters(svc3, "hai")
        self.assertIn("氦", svc3.words)
        self._flush_and_close(svc3)

    def test_normal_page0_single_pick_not_persisted(self):
        self._reset_store()
        svc = self._make_svc(learning=1, count=8)
        _type_letters(svc, "hai")
        first = svc.words[0]
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(32))  # Space on page 0
        self.assertEqual(svc._commit, first)
        self._flush_and_close(svc)
        st = self._read_store()
        self.assertNotIn(f"hai\t{first}", st["code_prefs"])
        self.assertEqual(st["explicit_code_prefs"], {})

    def test_learning_off_does_not_save_or_promote(self):
        self._reset_store()
        svc = self._make_svc(learning=0, count=8)
        _type_letters(svc, "hai")
        svc.onKeyDown(_KeyEvent(0x22))
        idx = svc.words.index("氦")
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(49 + idx))
        self.assertEqual(svc._commit, "氦")
        _type_letters(svc, "hai")
        self.assertNotIn("氦", svc.words)
        self._flush_and_close(svc)
        st = self._read_store()
        self.assertNotIn("hai\t氦", st["code_prefs"])

    def test_general_non_hai_code_persists(self):
        self._reset_store()
        svc = self._make_svc(learning=1, count=8)
        _type_letters(svc, "zhong")
        svc.onKeyDown(_KeyEvent(0x22))
        target = svc.words[0]
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(49))
        self.assertEqual(svc._commit, target)
        self._flush_and_close(svc)

        st = self._read_store()
        self.assertEqual(st["code_prefs"].get(f"zhong\t{target}"), 1)
        svc2 = self._make_svc(learning=1, count=8)
        _type_letters(svc2, "zhong")
        self.assertIn(target, svc2.words)
        self._flush_and_close(svc2)

    def test_undo_reselect_cancels_explicit_pick(self):
        self._reset_store()
        svc = self._make_svc(learning=1, count=8)
        _type_letters(svc, "hai")
        svc.onKeyDown(_KeyEvent(0x22))
        idx = svc.words.index("氦")
        svc.onKeyDown(_KeyEvent(49 + idx))
        self.assertEqual(svc.memory.entries[("hai", "氦")][0], 1)
        # User immediately deletes the accidental commit and retypes hai, picking a DIFFERENT word on page 0
        svc.filterKeyDown(_KeyEvent(8))  # VK_BACK in filterKeyDown triggers undo window
        _type_letters(svc, "hai")
        alt_idx = next(i for i, w in enumerate(svc.words) if w != "氦")
        svc.onKeyDown(_KeyEvent(49 + alt_idx))
        self.assertNotIn(("hai", "氦"), svc.memory.entries)
        self.assertNotIn(("hai", "氦"), svc.memory.explicit_keys)
        self._flush_and_close(svc)
        st = self._read_store()
        self.assertNotIn("hai\t氦", st["code_prefs"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
