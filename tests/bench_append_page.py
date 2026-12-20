"""Offline replay for the staged sentence search. Reports aggregates only."""

from bench_two_4060 import Model, load, bench, pickle, clock, ms, quant, value, inc
from input_methods.suixie.growing_page import sentence_segments, GrowingPage, text
from sentence_search import SentenceSearch
from collections import defaultdict, Counter
import json


def main():
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    model = Model()
    search = SentenceSearch(model.idx, model.di)
    stats = defaultdict(Counter)
    timings = defaultdict(list)
    rows = []
    steps = {}
    try:
        for e in sorted(load(), key=lambda x: (x["ctx"], x["record"], x["L"])):
            segments = sentence_segments(e["preedit"])
            if not segments:
                continue
            model.prepare(e["ctx"])
            base, a, _ = pages[e["id"], True]
            atext = [item[0] for item in a]
            original = atext + [text(w).lstrip() for w in base if text(w).lstrip() not in atext]
            if not original:
                continue
            page = GrowingPage(original, segments, e["ctx"], 8)
            beam = None
            steps[e["id"]] = []
            start = clock()
            times = []
            before = original[:1]
            for depth in [2, 3, 4]:
                result = search.expand(
                    model.session, dict(context=e["ctx"], segments=segments, depth=depth, beam=beam)
                )
                steps[e["id"]].append((depth, result))
                page.append(depth, result)
                elapsed = ms(start)
                timings[depth].append(elapsed)
                times.append(elapsed)
                now = page.snapshot[0]
                assert now[: len(before)] == before and len(now) == len(set(now))
                before = now
                if page.done.is_set():
                    break
                beam = result["beam"]
            words, meta = page.snapshot

            def item(w):
                if w in meta:
                    return w, meta[w]["consumed_len"], meta[w]["depth"]
                if w in atext:
                    return a[atext.index(w)]
                lengths = inc.match_word_prefixes(w, inc.normalize_code(e["code"]))
                return w, max(lengths) if lengths and w in e["rime_page"] else len(e["code"]), 0

            b = list(map(item, words))
            orig = list(map(item, original))
            lengths = [value(e, seq)[1] for seq in [a[:1], a, b[:4], orig[:8], b]]
            for group in [e["group"], e["mode"].split("_")[0], "all"]:
                c = stats[group]
                c["events"] += 1
                for tag, v in zip(["one", "a4", "b4", "a8", "b8"], lengths):
                    c[tag] += int(v > 0)
                    c[tag + "chars"] += v
                for k, i in [("4", 1), ("8", 3)]:
                    c[k + "gain"] += int(lengths[i] == 0 < lengths[i + 1])
                    c[k + "loss"] += int(lengths[i + 1] == 0 < lengths[i])
                c["longer"] += int(lengths[4] > lengths[3])
                c["shorter"] += int(lengths[4] < lengths[3])
            rows.append((e["id"], times, lengths, len(words)))
            if len(rows) % 250 == 0:
                print("events", len(rows), flush=True)
    finally:
        model.eng.close()
    (bench / "append_steps.pkl").write_bytes(pickle.dumps(steps))
    output = dict(stats=stats, times={k: quant(v) for k, v in timings.items()}, rows=rows)
    (bench / "append_replay.json").write_text(json.dumps(output))
    print(output["times"], dict(stats))


if __name__ == "__main__":
    main()
