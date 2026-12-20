import sys, unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suixie-ime/python"))
from input_methods.suixie.growing_page import GrowingPage, sentence_segments
from sentence_search import SentenceSearch


class _FakeDirect:
    def __init__(self, by_opening, by_abbr, char_pinyins):
        self.by_opening = by_opening
        self.by_abbr = by_abbr
        self.char_pinyins = char_pinyins


class _FakeIndex:
    def __init__(self, words):
        self.words = words


class AppendTests(unittest.TestCase):
    def test_idle_prefix_budget_and_reuse(self):
        direct = _FakeDirect({"xieyi": [(2, "协议"), (3, "谢意")]}, {},
                             {"写": ("xie",), "协": ("xie",), "谢": ("xie",),
                              "议": ("yi",), "意": ("yi",)})
        search = SentenceSearch(_FakeIndex({1: "写"}), direct)
        calls = []
        dist = ([0, .6, .3, .1], 1.)
        engine = SimpleNamespace(distribution=dist, continuation_distribution=lambda c, ids:
                                 calls.append((c, ids[0])) or dist)
        session = SimpleNamespace(engine=engine, cached_context="你", opening_key=1)
        search.warm(session, "他", ["xie"], lambda: False)
        search.warm(session, "你", ["xie"], lambda: False)
        search.warm(session, "你", ["xie", "yi"], lambda: len(calls) >= 2)
        self.assertEqual(calls, [("你", 1), ("你", 2)])
        search.warm(session, "你", ["xie", "yi"], lambda: False)
        self.assertIs(search._get_continuation(session, "你", [3]), dist)
        self.assertEqual(calls, [("你", 1), ("你", 2), ("你", 3)])

    def test_initial_display_and_refresh(self):
        from unittest.mock import patch
        from test_enter_context import ime_mod

        service = ime_mod.SuixieTextService
        base = ["些一段", "协议", "谢意", "写意", "谢"]
        for code, count in [("xie yi duan", 3), ("xie yi duan ne", 1)]:
            with self.subTest(code=code):
                callbacks = []
                view = SimpleNamespace(
                    code=code, client=None, options={"count": 5}, rime_page=base,
                    _rime_page_size=5, _inc_meta={}, _last_mlp_page=None,
                    _shadow=SimpleNamespace(enabled=False), eng_mode=False,
                    _popup_gen=0, _hidden_ime_hwnds=[],
                    predict=SimpleNamespace(submit_background=lambda req, on_done:
                                            callbacks.append(on_done) or True),
                )
                view.display = service.display.__get__(view)
                view.setCandidateList = lambda rows: setattr(view, "candidateList", rows)
                view.setCompositionString = view.setCompositionCursor = lambda _: None
                view.setCandidateCursor = view.setShowCandidates = view._snapshot_page0 = lambda _: None
                with patch.object(ime_mod, "native_refresh", return_value=None):
                    service._begin_growth(view, base, "你", sentence_segments(code))
                self.assertEqual(view.words, base[:count])
                self.assertEqual(view.candidateList, base[:count] + ["…"] * (5 - count))
                callbacks.pop()(dict(beam=[], words=[dict(text="写一段", full_cover=True)]))
                service._append_ready(view)
                self.assertEqual(view.candidateList, view.words)
                self.assertEqual(view.words[:count], base[:count])
                if count == 3:
                    self.assertEqual(view.words[3], "写一段")

    def test_short_and_long(self):
        for pre in ["sheng c", "wang xia", "zhong guo", "sy", "English", "我 men yi qi"]:
            self.assertFalse(sentence_segments(pre), msg=f"expected False for {pre!r}")
        # 3-syllable C2 inputs are now enabled (including short 3-char initials)
        self.assertEqual(sentence_segments("zhao yi xia"), ["zhao", "yi", "xia"])
        self.assertEqual(sentence_segments("xie hui fu"), ["xie", "hui", "fu"])
        self.assertEqual(sentence_segments("s y x"), ["s", "y", "x"])
        self.assertEqual(sentence_segments("shf"), ["s", "h", "f"])
        # 4+ syllable inputs remain unchanged
        self.assertEqual(sentence_segments("w m y g z m c l"), list("wmygzmcl"))
        self.assertEqual(sentence_segments("wo xiang zhi dao"), ["wo", "xiang", "zhi", "dao"])

    def test_3syl_c2_fixed_top3_and_backfill(self):
        base = ["些一段", "协议", "谢意", "写意", "解意", "谢", "写", "看"]
        p = GrowingPage(base, ["xie", "yi", "duan"], "你", 8)
        jobs = []
        bridge = SimpleNamespace(submit_background=lambda req, on_done: jobs.append((req, on_done)) or True)
        p.start(bridge)
        # Slots 1-3 fixed immediately
        self.assertEqual(p.snapshot[0], base[:3])
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0][0]["depth"], 2)

        # Duplicate of slot 1 ("些一段") and partial ("写意" w/ full_cover=False) must be skipped;
        # only up to 2 full_cover combos enter slots 4-5; slots 6-8 backfill from base.
        _, cb = jobs.pop()
        cb(
            dict(
                beam=[],
                words=[
                    dict(text="些一段", score=-1.0, full_cover=True, depth=2, consumed_len=9),
                    dict(text="写意", score=-1.1, full_cover=False, depth=2, consumed_len=5),
                    dict(text="写一段", score=-2.0, full_cover=True, depth=2, consumed_len=9),
                    dict(text="鞋一段", score=-2.5, full_cover=True, depth=2, consumed_len=9),
                    dict(text="泄一段", score=-3.0, full_cover=True, depth=2, consumed_len=9),
                ],
            )
        )
        rows, meta = p.snapshot
        self.assertEqual(rows[:3], ["些一段", "协议", "谢意"])
        self.assertEqual(rows[3:5], ["写一段", "鞋一段"])
        self.assertEqual(rows[5:8], ["写意", "解意", "谢"])
        self.assertEqual(meta["写一段"]["depth"], 2)
        self.assertEqual(meta["写一段"]["consumed_len"], 9)
        self.assertNotIn("泄一段", rows)
        self.assertTrue(p.done.is_set())
        self.assertFalse(jobs)

    def test_3syl_c2_and_4syl_shared_cache_reuse(self):
        # Vocab: 写(1), 一段(2), 呢(3), 写一(4), 段(5)
        index = _FakeIndex({1: "写", 2: "一段", 3: "呢", 4: "写一", 5: "段"})
        char_py = {"写": ("xie",), "一": ("yi",), "段": ("duan",), "呢": ("ne",)}
        direct = _FakeDirect(
            by_opening={"xieyi": [(4, "写一")], "yiduan": [(2, "一段")]},
            by_abbr={"xy": [(4, "写一")], "yd": [(2, "一段")]},
            char_pinyins=char_py,
        )
        ss = SentenceSearch(index, direct)

        calls = []

        class _FakeEngine:
            distribution = ([0.0, 0.4, 0.0, 0.0, 0.3, 0.0], 1.0)

            def continuation_distribution(self, ctx, ids):
                calls.append((ctx, tuple(ids)))
                if ids == [1]:
                    return ([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], 1.0)
                if ids == [4]:
                    return ([0.0, 0.0, 0.0, 0.0, 0.0, 0.4], 1.0)
                if ids == [1, 2]:
                    return ([0.0, 0.0, 0.0, 0.6, 0.0, 0.0], 1.0)
                return ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0)

        class _FakeCancel:
            def is_set(self):
                return False

        session = SimpleNamespace(
            engine=_FakeEngine(),
            opening_key="lora_v1",
            cached_context="你",
            opening=None,
            bg_cancel=_FakeCancel(),
        )

        # 3-syl C2 request: expands [1] (1+2) and [4] (2+1)
        res3 = ss.expand(session, dict(context="你", segments=["xie", "yi", "duan"], depth=2))
        self.assertEqual(res3["beam"], [])
        self.assertEqual([w["text"] for w in res3["words"]], ["写一段", "写一段"][:1])
        self.assertEqual(res3["words"][0]["depth"], 2)
        self.assertEqual(res3["words"][0]["consumed_len"], 9)
        self.assertTrue(res3["words"][0]["full_cover"])
        self.assertEqual(ss.cache_misses, 2)
        self.assertEqual(ss.cache_hits, 0)

        # 3-syl rejects depth != 2
        self.assertEqual(ss.expand(session, dict(context="你", segments=["xie", "yi", "duan"], depth=3)), {})

        # 4-syl B request sharing same adapter/context/prefix [1], [4] must hit the LRU cache
        res4 = ss.expand(session, dict(context="你", segments=["xie", "yi", "duan", "ne"], depth=2))
        self.assertGreaterEqual(ss.cache_hits, 2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(w["text"] == "写一段" for w in res4["words"]))

        # Different adapter_key must isolate cache
        session.opening_key = "lora_v2"
        ss.expand(session, dict(context="你", segments=["xie", "yi", "duan"], depth=2))
        self.assertEqual(len(calls), 4)

    def test_stable_append(self):
        base = [["我们", 0.3], "文明", "外面", "文盲", "网民", "未免", "王明", "完美"]
        p = GrowingPage(base, list("wmygzmcl"), "", 8)
        jobs = []
        bridge = SimpleNamespace(submit_background=lambda req, on_done: jobs.append(on_done) or True)
        p.start(bridge)
        self.assertEqual(p.snapshot[0], base[:1])
        for i, word in enumerate(["我们应该", "我们应该怎么", "我们应该怎么处理"], 2):
            old = p.snapshot[0]
            jobs.pop()(
                dict(
                    words=[dict(text="我们"), dict(text=word, depth=i, consumed_len=len(word))],
                    beam=[1] if i < 4 else [],
                )
            )
            self.assertEqual(p.snapshot[0][: len(old)], old)
            self.assertEqual(len(p.snapshot[0]), 2 * i)
            self.assertEqual(p.snapshot[1][word]["consumed_len"], len(word))
        self.assertTrue(p.done.is_set())
        self.assertFalse(jobs)

    def test_cancel_and_fallback(self):
        for stop in (True, False):
            p = GrowingPage(["首", "次", "末"], list("abcdef"), "", 3)
            if stop:
                p.stop()
            p.append(2, dict(cancelled=True))
            self.assertEqual(len(p.snapshot[0]), 1 if stop else 3)


if __name__ == "__main__":
    unittest.main()
