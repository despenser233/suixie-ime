"""Local two-token experiment. Run with qwen35-env, use --plugin for PIME Python."""

import os, sys, json, time, math, pickle, collections, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bench = Path(os.environ["LOCALAPPDATA"]) / "SuixieIME" / "bench"
sys.path[:0] = [str(root), str(root / "suixie-ime/python")]
from input_methods.suixie import incremental_decode as inc

clock = time.perf_counter


def ms(t):
    return (clock() - t) * 1000


def events():
    for group, file in [("old", "first_token"), ("new", "new_sample")]:
        for i, e in enumerate(pickle.loads((bench / (file + "_events_v1.pkl")).read_bytes())["events"]):
            yield dict(e, group=group, id=group + str(i))


def quant(vals):
    vals = sorted(vals)
    return (
        [
            len(vals),
            *(round(vals[math.ceil(len(vals) * p) - 1], 3) for p in (0.5, 0.95)),
            sum(v <= 30 for v in vals),
        ]
        if vals
        else []
    )


class Model:
    def __init__(self):
        import numpy as np, ime_worker, preferences
        from native_predict import Predictor
        from initial_index import InitialIndex

        self.np = np
        self.eng = Predictor(2)
        self.idx = InitialIndex(self.eng)
        self.session = ime_worker.WorkerSession(self.eng, self.idx, preferences.read(), matcher=object())
        self.di = self.session.direct_abbr_index
        self.single = collections.defaultdict(list)
        for tid, raw in self.idx.words.items():
            w = raw.lstrip()
            if len(w) == 1:
                for py in self.di.char_pinyins.get(w, ()):
                    for k in {py, py[0]}:
                        self.single[k].append((tid, w))
        self.cache = {}
        self.context = None

    def prepare(self, ctx):
        if self.context == ctx:
            return
        self.eng.reset()
        self.eng.capture_distribution = True
        self.eng.predict(ctx)
        self.session.cached_context = self.context = ctx
        self.cache.clear()
        self.ids = list(self.eng.ids)
        self.slot = self.eng._snapshot_ctx(self.ids)

    def next_dist(self, tid):
        if tid not in self.cache:
            eng = self.eng
            import native_predict as lib

            try:
                buf = (lib.I * 1)(tid)
                if eng.decode(eng.ctx, eng.batch(buf, 1)):
                    raise RuntimeError("decode")
                scores = self.np.ctypeslib.as_array(eng.logits(eng.ctx, -1), shape=(eng.n,))
                weights = self.np.exp(scores - scores.max())
                self.cache[tid] = (weights, float(weights.sum()))
            finally:
                eng._restore_ctx(self.slot, self.ids)
        return self.cache[tid]

    def candidates(self, code, pre, dist, current, second=False):
        weights, total = dist
        out = {}
        vowel = bool(set(code) & inc._VOWELS)
        segs = pre.replace("'", " ").split() if vowel else list(code)
        end = 0
        for i, seg in enumerate(segs, 1):
            end += len(seg)
            if end > len(code) or (not second and end == len(code)):
                break
            sub = code[:end]
            if not second and (end < 2 or (end < 4 and set(sub) & inc._VOWELS)):
                continue
            floor = inc._opening_floor(segs, i) if current and not second else 0
            for bucket in (
                self.di.by_abbr.get(sub, ()),
                self.di.by_opening.get(sub, ()),
                self.single.get(sub, ()) if second else (),
            ):
                for tid, w in bucket:
                    if len(w) > i:
                        continue
                    raw = float(weights[tid])
                    if raw <= 0 or raw < floor * total:
                        continue
                    if (
                        current
                        and vowel
                        and not inc._matches_opening_segments(w, segs[:i], self.di.char_pinyins)
                    ):
                        continue
                    lp = math.log(raw / float(total))
                    if w not in out or lp > out[w][0]:
                        out[w] = (lp, int(tid), end, i, w)
        return sorted(out.values(), key=lambda z: -z[0])[:2]

    def run(self, code, pre, current, limit=2, budget=None, early=None):
        start = clock()
        res = self.session.handle_request(
            dict(
                context=self.context,
                spelling=code,
                preedit=pre,
                mode=2,
                count=8,
                mixed=True,
                learning=1,
                first_token_direct=0,
            )
        )
        first = self.candidates(code, pre, self.eng.distribution, current)[:limit]
        if early:
            early(
                dict(
                    items=res["items"],
                    first=first,
                    pairs=[],
                    late=True,
                    syllable=res["syllable"],
                    hits=sum(tid in self.cache for _, tid, *_ in first),
                    total=ms(start),
                )
            )
        combos = {}
        hits = 0
        gpu = 0
        late = False
        for lp, tid, l, i, w in first:
            hit = tid in self.cache
            if budget and not hit and ms(start) + budget[0] > budget[1]:
                late = True
                break
            hits += hit
            t = clock()
            dist = self.next_dist(tid)
            gpu += ms(t)
            tail = (
                " ".join(pre.replace("'", " ").split()[i:])
                if set(code) & inc._VOWELS
                else " ".join(code[l:])
            )
            for lp2, tid2, l2, _, v in self.candidates(code[l:], tail, dist, current, True):
                pair = (lp + lp2, tid, tid2, l, l2, w + v, lp, lp2)
                if w + v not in combos or pair[0] > combos[w + v][0]:
                    combos[w + v] = pair
        best = sorted(combos.values(), key=lambda a: -a[0])[:2]
        return dict(
            first=first, pairs=best, gpu=gpu, total=ms(start), hits=hits, late=late, items=res["items"]
        )


def offline():
    t = clock()
    m = Model()
    print("init ms", ms(t), flush=True)
    data = list(events())
    out = {}
    timings = collections.defaultdict(list)
    for e in sorted(data, key=lambda e: e["ctx"]):
        m.prepare(e["ctx"])
        code, pre = e["code"], e["preedit"]
        for current in (False, True):
            result = m.run(code, pre, current)
            out[e["id"], current] = result
            if not current and len(result["first"]) == 2 and len(timings["miss"]) < 65:
                saved = m.cache.copy()
                for label, limit in [("one", 1), ("miss", 2), ("hit", 2)]:
                    if label != "hit":
                        m.cache.clear()
                    r = m.run(code, pre, current, limit)
                    timings[label].append((r["gpu"], r["total"]))
                m.cache = saved
                if len(timings["miss"]) in (15, 65):
                    print(
                        {
                            k: [quant(x[0] for x in a[5:]), quant(x[1] for x in a[5:])]
                            for k, a in timings.items()
                        },
                        flush=True,
                    )
    (bench / "two_4060.pkl").write_bytes(pickle.dumps((out, timings)))
    print("done", len(out), ms(t))
    m.eng.close()


if __name__ == "__main__" and len(sys.argv) == 1:
    offline()


def rank(e, r, base):
    code = e["code"]

    def native(w):
        text = (w[0] if isinstance(w, (tuple, list)) else w).lstrip()
        lengths = inc.match_word_prefixes(text, inc.normalize_code(code))
        return text, (max(lengths) if lengths and text in e["rime_page"] else len(code)), 0

    original = list(map(native, base))
    protect = max(
        [float(w[1]) for w in base if isinstance(w, (tuple, list)) and isinstance(w[1], (float, int))]
        + [0]
    )
    candidates = [(lp, w, l, 1) for lp, tid, l, i, w in r["first"] if math.exp(lp) >= protect]
    doubles = [
        (lp / 2, w, l + m, 2) for lp, a, b, l, m, w, p, q in r["pairs"] if math.exp(lp / 2) >= protect
    ]

    def merge(extra):
        seen = set()
        result = []
        for item in [(w, l, n) for _, w, l, n in sorted(extra, key=lambda x: -x[0])] + original:
            if item[0] not in seen:
                seen.add(item[0])
                result.append(item)
            if len(result) == 4:
                break
        return result

    return merge(candidates[:1]), merge(candidates + doubles)


def value(e, page):
    def score(item):
        w, l, n = item
        target = e["target"]
        full = e["full"]
        if not target.startswith(w) or l not in inc.match_word_prefixes(w, full):
            return 0
        tail = target[len(w) :]
        if tail and len(full) - l not in inc.match_word_prefixes(tail, full[l:]):
            return 0
        if not tail and len(full) != l:
            return 0
        return len(w)

    numbers = list(map(score, page)) or [0]
    return numbers[0], max(numbers)


def row(e, a, b):
    x, u = value(e, a)
    y, v = value(e, b)
    return [
        int(x > 0),
        int(y > 0),
        x,
        y,
        u,
        v,
        int(not x and y > 0),
        int(x > 0 and not y),
        int(x > y > 0),
        int(y > x > 0),
        int(bool(b and b[0][2] == 2 and (not a or b[0][:2] != a[0][:2]))),
    ]


def load():
    data = list(events())
    full = {(e["group"], e["record"]): inc.normalize_code(e["code"]) for e in data}
    for e in data:
        e["full"] = full[e["group"], e["record"]]
    return data


def plugin():
    from input_methods.suixie import ime

    s = ime.SuixieTextService(object())
    s.options = json.loads((root / "settings.json").read_text())
    s._shadow.offline.maybe_reload()
    assert s._shadow.offline.loaded
    s._user_words.sync_to_memory(s.memory)
    s._restore_habits()
    s.flush_restore()
    return s


def summary(samples):
    sums = [sum(col) for col in zip(*samples)]
    return [len(samples), *sums[:2], *[round(z / len(samples), 4) for z in sums[2:6]], *sums[6:]]


def replay():
    s = plugin()
    data = load()
    raw, _ = pickle.loads((bench / "two_4060.pkl").read_bytes())
    stats = collections.defaultdict(list)
    macro = collections.defaultdict(lambda: collections.defaultdict(list))
    pages = {}
    for e in data:
        s.code = e["preedit"]
        s.context = e["ctx"]
        s.last_commit = clock()
        s.rime_page = e["rime_page"]
        base = s.mixed_candidates(raw[e["id"], True]["items"], e["syllable"])
        for current in (False, True):
            r = raw[e["id"], current]
            a, b = rank(e, r, base)
            pages[e["id"], current] = (base, a, b)
            key = str(int(current)) + e["group"]
            result = row(e, a, b)
            macro[key][e["target"]].append(result)
            for tag in ["all", e["mode"].split("_")[0]] + (["four"] if e["first_word_len"] == 4 else []):
                stats[key + tag].append(result)
    for k, v in stats.items():
        print(k, summary(v))
    for k, v in macro.items():
        print(
            "macro",
            k,
            len(v),
            [
                round(statistics.mean(statistics.mean(col) for col in subset), 5)
                for subset in zip(*(list(zip(*z))[:6] for z in v.values()))
            ],
        )
    (bench / "two_pages.pkl").write_bytes(pickle.dumps(pages))


if __name__ == "__main__" and "--replay" in sys.argv:
    replay()


def worker():
    import ime_worker

    m = Model()

    class Server:
        bg_cancel = m.session.bg_cancel
        fg_cancel = m.session.fg_cancel

        def handle_request(self, req, **kw):
            if "prepare" in req:
                m.prepare(req["prepare"])
                m.cache.clear()
                return True
            if "spelling" not in req or len(req["spelling"]) < 6:
                return m.session.handle_request(req, **kw)
            if not req["trial"]:
                result = m.session.handle_request(req, **kw)
                if not req["current"]:
                    result["first"] = m.candidates(
                        req["spelling"], req["preedit"], m.eng.distribution, False
                    )
                    result.update(late=True, pairs=[])
                return result

            def early(r):
                print(json.dumps(dict(early=r)), flush=True)

            r = m.run(req["spelling"], req["preedit"], req["current"], budget=(21, 27), early=early)
            r["syllable"] = req["spelling"] in m.idx.syllables
            return r

    print("ready", flush=True)
    ime_worker.serve(Server(), sys.stdin, sys.stdout)


def timed():
    import subprocess, tempfile, queue
    from input_methods.suixie import ime, rime_engine

    s = plugin()
    s.isActivated = True
    s.keyboardOpen = False
    s.stamp = ime.SETTINGS.stat().st_mtime_ns
    s.rime = rime_engine.Engine(ephemeral=True)

    class Link(ime.Bridge):
        def run(self):
            with subprocess.Popen(
                [
                    str(root / "qwen35-env/Scripts/python.exe"),
                    "-B",
                    "-X",
                    "utf8",
                    "-u",
                    __file__,
                    "--worker",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=open(bench / "two_stderr.log", "w"),
                encoding="utf8",
                creationflags=subprocess.CREATE_NO_WINDOW,
            ) as proc:
                if proc.stdout.readline().strip() != "ready":
                    return
                self.ready.set()
                while True:
                    req, q = self.requests.get()
                    if req is None:
                        break
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    message = json.loads(proc.stdout.readline())
                    q.put(message)
                    if isinstance(message, dict) and "early" in message:
                        q.put(json.loads(proc.stdout.readline()))
                proc.stdin.close()

        def __init__(self):
            self.requests = queue.Queue()
            super().__init__()

        def submit(self, req):
            if "spelling" in req:
                req.update(
                    trial=trial,
                    current=current,
                    preedit=s.code,
                    first_token_direct=int(current and not trial),
                )
            q = queue.Queue()
            self.requests.put((req, q))
            self.last = q
            return q

        def submit_background(self, *a, **kw):
            return False

    t = clock()
    link = s.predict = Link()
    assert link.ready.wait(50)
    print("cold worker ms", ms(t), flush=True)
    data = load()
    groups = collections.defaultdict(list)
    for e in data:
        groups[e["group"], e["record"]].append(e)
    raw, _ = pickle.loads((bench / "two_4060.pkl").read_bytes())
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    chosen = []
    for group in ("old", "new"):
        for mode in ("abbr", "mix", "full"):
            seqs = [v for (g, k), v in groups.items() if g == group and v[0]["mode"].startswith(mode)]
            chosen += sorted(
                seqs, key=lambda v: -sum(len(raw[e["id"], False]["first"]) == 2 for e in v)
            )[:3]
    original = s.mixed_candidates
    state = {}

    def mixed(items, syllable=False):
        base = original(items, syllable)
        if len(inc.normalize_code(s.code)) < 6:
            return base
        r = state.get("r")
        if not r or "first" not in r:
            return base
        a, b = rank(dict(code=inc.normalize_code(s.code), rime_page=s.rime_page), r, base)
        state["ab"] = (a, b)
        return [[w, 0.0] if n else w for w, l, n in (a if r["late"] else b)]

    s.mixed_candidates = mixed

    def key(k):
        return s.handleRequest(
            dict(
                method="onKeyDown",
                seqNum=1,
                charCode=0,
                keyCode=k,
                repeatCount=1,
                scanCode=0,
                isExtended=False,
                keyStates=[0] * 256,
            )
        )

    orig_submit = link.submit

    def submit(req):
        sent = clock()
        q = orig_submit(req)
        if "spelling" not in req:
            return q
        get = q.get

        def take(*a, **kw):
            start = sent
            r = get(*a, **kw)
            if isinstance(r, dict) and "early" in r:
                fallback = r["early"]
                try:
                    r = get(timeout=max(0, 0.029 - (clock() - start)))
                    if ms(start) > 30:
                        r = fallback
                except queue.Empty:
                    r = fallback
            state["reply_ms"] = ms(sent)
            state["r"] = r
            return r

        q.get = take
        return q

    link.submit = submit
    log = []
    for current in (False, True):
        for gap in (0, 0.07):
            for trial in (False, True):
                for seq in chosen:
                    s.clear()
                    s.context = seq[0]["ctx"]
                    s.last_commit = clock()
                    link.submit({"prepare": s.context}).get(timeout=5)
                    s.initials = {"_": []}
                    for pos, ch in enumerate(seq[-1]["code"]):
                        state.clear()
                        t = clock()
                        key(ord(ch.upper()))
                        elapsed = ms(t)
                        if pos >= 5:
                            e = seq[pos - 5]
                            r = state.get("r") or {}
                            a, b = pages[e["id"], current][1:]
                            ready = bool(r.get("pairs") and not r.get("late") and "ab" in state)
                            log.append(
                                (
                                    current,
                                    gap,
                                    trial,
                                    e["id"],
                                    elapsed,
                                    ready,
                                    len(r.get("first", [])),
                                    r.get("hits", 0),
                                    row(e, a, b if ready else a),
                                    bool(r),
                                    r.get("total"),
                                    r.get("late"),
                                    r.get("pairs", []),
                                    state.get("reply_ms"),
                                    r.get("first", []),
                                )
                            )
                        if gap:
                            time.sleep(gap)
                batch = [v for v in log if v[:3] == (current, gap, trial)]
                print(
                    current,
                    gap,
                    trial,
                    quant(v[4] for v in batch),
                    "ready/hits/branches/timeouts",
                    *[sum(v[i] for v in batch) for i in (5, 7, 6)],
                    sum(not v[9] for v in batch),
                    summary([v[8] for v in batch]),
                    flush=True,
                )
                (bench / "two_staged.pkl").write_bytes(pickle.dumps(log))
    link.requests.put((None, None))
    s.rime.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    worker()
if __name__ == "__main__" and "--timed" in sys.argv:
    timed()


def selections():
    from input_methods.suixie import ime, rime_engine

    s = ime.SuixieTextService(object())
    s.options = dict(json.loads(ime.SETTINGS.read_text()), learning=0, ai=0, sentences=0)
    s.stamp = ime.SETTINGS.stat().st_mtime_ns
    s.isActivated = True
    s.keyboardOpen = False
    s.rime = rime_engine.Engine(ephemeral=True)
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    counts = collections.Counter()
    data = load()

    def press(k):
        return s.handleRequest(
            dict(
                method="onKeyDown",
                seqNum=1,
                charCode=0,
                keyCode=k,
                repeatCount=1,
                scanCode=0,
                isExtended=False,
                keyStates=[0] * 256,
            )
        )

    for e in data:
        page = pages[e["id"], False][2]
        for k in [32, 49, 50, 51, 52]:
            j = 0 if k == 32 else k - 49
            if j >= len(page):
                continue
            w, l, n = page[j]
            tag = (k, n, l == len(e["code"]))
            if n == 0 or counts[tag] >= 3:
                continue
            s.clear()
            for ch in e["code"]:
                _, s.code, s.rime_page = s.rime.step(ord(ch), 2, 8, False)
            if inc.normalize_code(s.code) != inc.normalize_code(e["code"]):
                continue
            s._rime_page_size = 8
            s._inc_meta = {word: dict(consumed_len=length) for word, length, kind in page if kind}
            s.display([[word, 0.01] if kind else word for word, length, kind in page])
            ref = s._selected_ref(j)
            result = press(k)
            ok = result.get("commitString") == w and inc.normalize_code(s.code) == inc.normalize_code(
                e["code"][l:]
            )
            if not ok:
                counts[
                    "composition",
                    s.code.startswith(w),
                    inc.normalize_code(s.code[len(w) :]) == inc.normalize_code(e["code"][l:]),
                ] += 1
                counts[
                    "failure", k, n, l == len(e["code"]), bool(result.get("commitString")), bool(s.code)
                ] += 1
            counts[tag] += 1
            counts["ok" if ok else "fail", ref[0]] += 1
    s.clear()
    for ch in "wangxia":
        _, pre, words = s.rime.step(ord(ch), 2, 8, False)
    print(
        "wangxia",
        pre,
        words[:1],
        inc.first_token_pick("wangxia", [dict(text="完工", consumed_len=4, ai_prob=0.99)], preedit=pre),
    )
    print(counts, flush=True)
    s.rime.close()


if __name__ == "__main__" and "--select" in sys.argv:
    selections()


def audit():
    from input_methods.suixie import rime_engine

    engine = rime_engine.Engine(ephemeral=True)
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    path = bench / "two_native.pkl"
    check = pickle.loads(path.read_bytes()) if path.exists() and "--resume" in sys.argv else {}
    counts = collections.Counter()
    for e in load():
        choices = set()
        for cur in (False, True):
            for page in pages[e["id"], cur][1:]:
                choices.update(w for w, l, n in page if w in e["rime_page"])
        for w in choices:
            if (e["id"], w) in check:
                continue
            engine.step("clear")
            for c in e["code"]:
                _, pre, words = engine.step(ord(c), 2, 8, False)
            if w not in words:
                counts["absent"] += 1
                continue
            commit, pre, _ = engine.step(49 + words.index(w), 2, 8, False)
            check[e["id"], w] = commit == w and not pre
            counts[commit == w and not pre] += 1
    engine.close()
    print("native", counts)
    (bench / "two_native.pkl").write_bytes(pickle.dumps(check))


if __name__ == "__main__" and "--audit" in sys.argv:
    audit()


def report():
    data = load()
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    log = pickle.loads((bench / "two_staged.pkl").read_bytes())
    audit_file = bench / "two_native.pkl"
    native = pickle.loads(audit_file.read_bytes()) if audit_file.exists() else {}
    report_lines = []

    def table(title, header, rows):
        report_lines.extend(
            ["", "## " + title, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        )
        for values in rows:
            report_lines.append("| " + " | ".join(map(str, values)) + " |")

    def fmt(results):
        n, a, b, x, y, u, v, rescue, hurt, short, long, changed = summary(results)
        return [
            n,
            f"{a} → {b}",
            f"{x:.3f} → {y:.3f}",
            f"{u:.3f} → {v:.3f}",
            f"{rescue} / {hurt}",
            f"{short} / {long}",
            changed,
        ]

    title = [
        "样本",
        "键数",
        "整项正确 A → B",
        "正确字数/键",
        "前四最长/键",
        "救回 / 误伤",
        "缩短 / 变长",
        "双步换首选",
    ]
    ids = {e["id"]: e for e in data}

    def calc(e, cur, ready=True, physical=False):
        a, b = pages[e["id"], cur][1:]
        if physical:

            def convert(page):
                return [(w, l, n) if native.get((e["id"], w), True) else ("#", l, n) for w, l, n in page]

            a, b = convert(a), convert(b)
        return row(e, a, b if ready else a)

    assert len(log) == 1760 and len(log[0]) == 15
    raw, timings = pickle.loads((bench / "two_4060.pkl").read_bytes())
    rows = []
    for kind, tag in [("one", "单路现算"), ("miss", "两路现算"), ("hit", "两路复用")]:
        batch = timings[kind][5:]
        gpu = quant(x[0] for x in batch)
        wall = quant(x[1] for x in batch)
        rows.append([tag, len(batch), *gpu[1:3], *wall[1:]])
    table(
        "热机 worker 分解（ms）",
        ["情形", "次数", "增量 P50", "增量 P95", "总 P50", "总 P95", "总耗时 ≤30 ms"],
        rows,
    )
    for current in (False, True):
        name = "当前修正版" if current else "任务原规则"
        rows = []
        for g, lab in [("old", "旧"), ("new", "新")]:
            batch = [e for e in data if e["group"] == g]
            for mode, tag in [
                ("", "全部"),
                ("abbr", "简拼"),
                ("full", "全拼"),
                ("mix", "混拼"),
                ("four", "四字开头"),
            ]:
                selected = [
                    e
                    for e in batch
                    if (e["first_word_len"] == 4 if mode == "four" else e["mode"].startswith(mode))
                ]
                rows.append([lab + tag, *fmt([calc(e, current) for e in selected])])
        table(name + " · 全及时离线参考", title, rows)
        failures = []
        for g in ("old", "new"):
            errs = collections.Counter()
            for e in data:
                if e["group"] != g:
                    continue
                a, b = pages[e["id"], current][1:]
                if b and b[0][2] == 2:
                    errs["full" if b[0][1] == len(e["code"]) else "partial"] += 1
                if calc(e, current)[7]:
                    errs["wrong" if not e["target"].startswith(b[0][0]) else "length"] += 1
                    errs["same" if b[0][0].startswith(a[0][0]) else "other"] += 1
            failures.append(
                [g, *[errs[k] for k in ("wrong", "length", "same", "other", "full", "partial")]]
            )
        table(
            name + " · 误伤分解和双步首选覆盖",
            ["批次", "错字", "码长错", "沿原首选续错", "改选其他开头", "双步吃完", "双步有余码"],
            failures,
        )
        rows = []
        for g in ["old", "new"]:
            groups = collections.defaultdict(list)
            for e in data:
                if e["group"] == g:
                    groups[e["target"]].append(calc(e, current))
            vals = [
                statistics.mean(statistics.mean(col) for col in subset)
                for subset in zip(*(list(zip(*z))[:6] for z in groups.values()))
            ]
            rows.append([g, len(groups), *[f"{vals[i]:.4f} → {vals[i+1]:.4f}" for i in (0, 2, 4)]])
        table(name + " · 每句等权", ["批次", "句数", "整项正确率", "平均正确字数", "前四最长"], rows)
        if native:
            table(
                name + " · 仅计能立即上屏的候选",
                title,
                [
                    [g, *fmt([calc(e, current, physical=True) for e in data if e["group"] == g])]
                    for g in ["old", "new"]
                ],
            )
        rows = []
        timed_rows = []
        for gap in (0, 0.07):
            samples = [x for x in log if x[:2] == (current, gap)]
            b = [x for x in samples if x[2]]
            ready = lambda x: x[5] and x[13] <= 30
            tag = "快打" if not gap else "70 ms"
            rows.append(
                [
                    tag,
                    *[
                        " / ".join(map(str, quant(x[4] for x in samples if x[2] == trial)[1:3]))
                        for trial in (False, True)
                    ],
                    sum(map(ready, b)),
                    sum(not ready(x) and bool(x[6]) for x in b),
                    sum(not x[9] for x in b),
                    sum(x[9] and not x[6] for x in b),
                    f"{sum(x[7] for x in b)}/{sum(x[6] for x in b)}",
                ]
            )
            for g in ["old", "new"]:
                timed_rows.append(
                    [
                        tag + g,
                        *fmt([calc(ids[x[3]], current, ready(x)) for x in b if x[3].startswith(g)]),
                    ]
                )
        table(
            name + " · 每档 220 键，插件耗时 ms",
            [
                "节奏",
                "A P50 / P95",
                "B P50 / P95",
                "及时参与",
                "有分支回退",
                "首包未到",
                "无分支",
                "分支缓存命中",
            ],
            rows,
        )
        table(name + " · 按实测时序回退 A", title, timed_rows)
        if native:
            rows = []
            for gap in (0, 0.07):
                for g in ("old", "new"):
                    batch = [x for x in log if x[:3] == (current, gap, True) and x[3].startswith(g)]
                    rows.append(
                        [
                            str(gap) + " " + g,
                            *fmt([calc(ids[x[3]], current, ready(x), True) for x in batch]),
                        ]
                    )
            table(name + " · 按时序且仅计立即上屏", title, rows)
    (bench / "two_tables.md").write_text("\n".join(report_lines) + "\n", encoding="utf8")


if __name__ == "__main__" and "--report" in sys.argv:
    report()


def verify():
    import hashlib, types

    src = (bench / "two_reference.py").read_bytes()
    assert (
        hashlib.sha256(src).hexdigest()
        == "3780adffa7a0b1afff0cb011276fc98a52e37421a47f70e5af5cc7bd1bb6480c"
    )
    old = types.ModuleType("reference")
    old.__package__ = inc.__package__
    exec(compile(src, "two_reference.py", "exec"), old.__dict__)
    m = Model()
    prior = old.DirectAbbrIndex(m.idx)
    pages = pickle.loads((bench / "two_pages.pkl").read_bytes())
    raw, _ = pickle.loads((bench / "two_4060.pkl").read_bytes())
    stats = collections.Counter()
    for e in sorted(load(), key=lambda e: e["ctx"]):
        m.prepare(e["ctx"])
        for cur, mod, index in [(False, old, prior), (True, inc, m.di)]:
            dp, _ = index.pick(e["code"], m.eng.distribution, preedit=e["preedit"])
            base, a, b = pages[e["id"], cur]
            page, picked = mod.apply_first_token_direct(
                e["code"], base, [dp] if dp else [], count=8, preedit=e["preedit"]
            )
            top = [(x[0] if isinstance(x, (list, tuple)) else x).lstrip() for x in page[:4]]
            stats[cur, top == [w for w, l, n in a]] += 1
            if dp:
                first = raw[e["id"], cur]["first"]
                if not first or (first[0][-1], first[0][2]) != (dp["text"], dp["consumed_len"]):
                    stats[cur, "different branch"] += 1

    print(stats)
    m.eng.close()


if __name__ == "__main__" and "--verify" in sys.argv:
    verify()
