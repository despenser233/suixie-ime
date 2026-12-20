# -*- coding: utf-8 -*-
"""Regression test for P0: Enter-committing raw English/letters preserves context."""
import queue
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock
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
                self._cands = []
                self._cursor = 0
                self.showCandidates = False
                self.keyboardOpen = True

            def setCommitString(self, s):
                self._commit = s

            def setCompositionString(self, s):
                pass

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
from input_methods.suixie import ime as ime_mod, rime_engine


class _KeyEvent:
    def __init__(self, key_code, shift=False, char_code=0):
        self.keyCode = key_code
        self.charCode = char_code
        self._shift = shift

    def isKeyDown(self, vk):
        return self._shift if vk == 16 else False

    def isKeyToggled(self, vk):
        return False


class _RecordingPredict:
    def __init__(self):
        self.calls = []

    def submit(self, payload):
        self.calls.append(payload)
        return None


class TestEnterContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="suixie-enter-ctx-")
        cls.rime_dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _make_svc(self):
        svc = ime_mod.SuixieTextService(client=object())
        svc.rime = rime_engine.Engine(user_dir=self.rime_dir, ephemeral=False)
        svc.predict = _RecordingPredict()
        svc._shadow.enabled = False
        svc.options = {
            "ai": 1,
            "learning": 0,
            "mode": 2,
            "count": 8,
            "probability": 0,
            "context": 128,
            "rerank": 1,
            "dynamic_rerank": 0,
            "multitoken": 0,
            "first_token_direct": 0,
        }
        return svc

    def test_numeric_context_refresh(self):
        svc = self._make_svc()
        svc.sync = lambda: None
        svc.predict = Mock(spec=ime_mod.Bridge)
        svc.predict.ready = Mock()
        svc.predict.ready.is_set.return_value = True
        svc.predict.submit.side_effect = lambda payload: queue.Queue()
        svc.context = "这个改成"
        svc.last_commit = time.monotonic()
        svc.initials = {"m": [["妙", 0.1]]}
        old = queue.Queue()
        svc._prefetch = (svc._ctx_ver, old)
        for key, suffix in [(52, "4"), (96, "40"), (8, "4"), (32, "4 "), (8, "4")]:
            version = svc._ctx_ver
            self.assertFalse(svc.filterKeyDown(_KeyEvent(key)))
            self.assertGreater(svc._ctx_ver, version)
            self.assertFalse(svc.initials)
            self.assertIsNone(svc.pending)
            svc.predict.submit.assert_called_with({"context": "这个改成" + suffix, "prefetch": True})
        old.put({"initials": {"m": [["妙", 0.1]]}})
        svc._prefetch[1].put({"initials": {"m": [["秒", 0.9]]}})
        svc._poll_prefetch()
        self.assertEqual(svc.initials["m"][0][0], "秒")
        for ch in "MIAO":
            svc.onKeyDown(_KeyEvent(ord(ch)))
        request = svc.predict.submit.call_args.args[0]
        self.assertEqual((request["context"], request["spelling"]), ("这个改成4", "miao"))
        svc.onDeactivate()

    def test_numeric_literal_and_delayed_bridge(self):
        svc = self._make_svc()
        svc.sync = lambda: None
        svc.predict = Mock(spec=ime_mod.Bridge)
        svc.predict.ready = Mock()
        svc.predict.ready.is_set.return_value = False
        svc.context = "改成"
        svc.last_commit = time.monotonic()
        svc.pending = queue.Queue()
        key = _KeyEvent(52)
        self.assertTrue(svc.filterKeyDown(key))
        self.assertTrue(svc.onKeyDown(key))
        self.assertEqual(svc._commit, "4")
        svc.predict.submit.assert_not_called()
        svc.predict.ready.is_set.return_value = True
        svc._maybe_recover_prefetch()
        svc.predict.submit.assert_called_once_with({"context": "改成4", "prefetch": True})
        svc.commit_literal(".", 110)
        svc.predict.submit.assert_called_with({"context": "改成4.", "prefetch": True})
        svc.last_commit -= ime_mod.CONTEXT_TIMEOUT + 1
        svc.filterKeyDown(_KeyEvent(8))
        self.assertEqual(svc.context, "")
        self.assertIsNone(svc._prefetch)
        svc.onDeactivate()

    def test_enter_lowercase_matches_digit_pick_context(self):
        # Path A: 加到 -> mlp + Enter -> 里
        svc_a = self._make_svc()
        svc_a.context = "加到"
        svc_a.last_commit = time.monotonic()
        for ch in "mlp":
            svc_a.onKeyDown(_KeyEvent(ord(ch.upper())))
        svc_a._commit = ""
        svc_a.onKeyDown(_KeyEvent(13))  # VK_RETURN
        self.assertEqual(svc_a._commit, "mlp")
        self.assertEqual(svc_a.context, "加到mlp")
        self.assertIsNone(svc_a.pending)  # does not force popup association

        # Commit '里' via mock rime page
        svc_a.onKeyDown(_KeyEvent(ord("L")))
        svc_a.onKeyDown(_KeyEvent(ord("I")))
        li_idx = svc_a.words.index("里")
        svc_a._commit = ""
        svc_a.onKeyDown(_KeyEvent(49 + li_idx))
        self.assertEqual(svc_a._commit, "里")
        self.assertEqual(svc_a.context, "加到mlp里")
        self.assertEqual(svc_a.predict.calls[-1], "加到mlp里")
        svc_a.onDeactivate()

        # Path B: uppercase MLP (eng_mode) + Enter
        svc_b = self._make_svc()
        svc_b.context = "加到"
        svc_b.last_commit = time.monotonic()
        svc_b.onKeyDown(_KeyEvent(ord("M"), shift=True))
        svc_b.onKeyDown(_KeyEvent(ord("L"), shift=True))
        svc_b.onKeyDown(_KeyEvent(ord("P"), shift=True))
        svc_b._commit = ""
        svc_b.onKeyDown(_KeyEvent(13))
        self.assertEqual(svc_b._commit, "MLP")
        self.assertEqual(svc_b.context, "加到MLP")
        svc_b.onDeactivate()

    def test_empty_code_enter_clears_and_timeout_does_not_glue(self):
        svc = self._make_svc()
        svc.context = "加到"
        svc.last_commit = time.monotonic()
        svc.onKeyDown(_KeyEvent(13))  # empty-code Enter
        self.assertEqual(svc.context, "")

        # Expired context should NOT be glued back
        svc.context = "过期句子"
        svc.last_commit = time.monotonic() - (ime_mod.CONTEXT_TIMEOUT + 5.0)
        for ch in "mlp":
            svc.onKeyDown(_KeyEvent(ord(ch.upper())))
        svc._commit = ""
        svc.onKeyDown(_KeyEvent(13))
        self.assertEqual(svc._commit, "mlp")
        self.assertEqual(svc.context, "mlp")
        svc.onDeactivate()

    def test_enter_skips_selection_learning(self):
        svc = self._make_svc()
        svc.options["learning"] = 1
        svc.context = "加到"
        svc.last_commit = time.monotonic()
        for ch in "mlp":
            svc.onKeyDown(_KeyEvent(ord(ch.upper())))
        svc.onKeyDown(_KeyEvent(13))
        self.assertEqual(svc.context, "加到mlp")
        self.assertIsNone(svc._last_commit_op)
        self.assertIsNone(svc._pending_disk_commit)
        self.assertEqual(len(svc.memory.entries), 0)
        svc.onDeactivate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
