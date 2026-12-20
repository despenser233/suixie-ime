"""Compare equal eight-slot pages with real Rime and the same frozen model outputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_two_4060 import load, bench, pickle, plugin, rank, value, inc, clock
from input_methods.suixie import rime_engine
from input_methods.suixie.growing_page import GrowingPage, sentence_segments, text
from collections import Counter, defaultdict
import json


def main():
    steps = pickle.loads((bench / "append_steps.pkl").read_bytes())
    raw, _ = pickle.loads((bench / "two_4060.pkl").read_bytes())
    s = plugin()
    rime = rime_engine.Engine(ephemeral=True)
    stats = defaultdict(Counter)
    last = None
    typed = ""
    for e in load():
        if e["id"] not in steps:
            continue
        record = e["group"], e["record"]
        if record != last or not e["code"].startswith(typed):
            rime.step("clear")
            typed = ""
        for ch in e["code"][len(typed) :]:
            _, s.code, s.rime_page = rime.step(ord(ch), 2, 8, False)
        last = record
        typed = e["code"]
        if s.code != e["preedit"]:
            stats["checks"]["different_preedit"] += 1
            continue
        s.context = e["ctx"]
        s.last_commit = clock()
        r = raw[e["id"], True]
        base = s.mixed_candidates(r["items"], e["syllable"])
        e["rime_page"] = s.rime_page
        a, _ = rank(e, r, base)
        orig = [w for w, l, n in a]
        orig.extend(text(w).lstrip() for w in base if text(w).lstrip() not in orig)
        orig = orig[:8]
        if not orig:
            continue
        page = GrowingPage(orig, sentence_segments(s.code), s.context, 8)
        for depth, res in steps[e["id"]]:
            prev = page.snapshot[0]
            page.append(depth, res)
            assert page.snapshot[0][: len(prev)] == prev
        words, meta = page.snapshot

        def item(w):
            if w in meta:
                return w, meta[w]["consumed_len"], meta[w]["depth"]
            if w in orig[:4]:
                return a[orig.index(w)]
            lens = inc.match_word_prefixes(w, inc.normalize_code(e["code"]))
            return w, max(lens) if lens and w in s.rime_page else len(e["code"]), 0

        b = list(map(item, words))
        prior = list(map(item, orig))
        assert prior[0] == b[0]
        for k in (1, 4, 8):
            x = value(e, prior[:k])[1]
            y = value(e, b[:k])[1]
            for g in ("all", e["group"], e["mode"].split("_")[0]):
                stats[g + str(k)].update(
                    n=1,
                    a=int(x > 0),
                    b=int(y > 0),
                    gain=int(x == 0 < y),
                    loss=int(y == 0 < x),
                    chars_a=x,
                    chars_b=y,
                    longer=int(y > x),
                    shorter=int(x > y),
                )
    rime.close()
    print(dict(stats))
    (bench / "append_eight.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
