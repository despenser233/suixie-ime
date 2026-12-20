"""Exercise installed x86 PIME, real 64-bit worker and Win32 candidate tail, isolated Rime."""

import ctypes as c
from ctypes import wintypes as wt
import json, os, sys, shutil, tempfile, time, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
pime = Path(os.environ["ProgramFiles(x86)"]) / "PIME/python"
sys.path[:0] = [str(root / "suixie-ime/python" if "--source" in sys.argv else pime), str(root)]
tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
tmp = Path(tmpdir.name)
(tmp / "ime_worker.py").touch()
os.environ.update(SUIXIE_ROOT=str(tmp), SUIXIE_RIME_USER_DIR=str(tmp / "rime"))
opts = json.loads((root / "settings.json").read_text(encoding="utf8"))
opts.update(learning=0, sentences=0)
(tmp / "settings.json").write_text(json.dumps(opts))
shutil.copy(root / "ranker_weights.json", tmp)
from input_methods.suixie import ime, paths

paths.resolve_root = lambda: root
svc = ime.SuixieTextService(object())
svc.isActivated = True
svc.keyboardOpen = True
svc.onActivate()
assert svc.predict.ready.wait(45)
print("ready", ime.__file__, flush=True)
# Drive the same RPC without generating keyboard input outside the test.
ime.native_refresh = lambda page: lambda: page.updated.set()
clock = time.perf_counter


def key(k, method='onKeyDown', shift=False, caps=False):
    states = [0] * 256
    states[16] = 128 if shift else 0
    states[20] = int(caps)
    return svc.handleRequest(
        dict(
            method=method,
            seqNum=1,
            charCode=0,
            keyCode=k,
            repeatCount=1,
            scanCode=0,
            isExtended=False,
            keyStates=states,
        )
    )


def plain(item):
    return item[0] if isinstance(item, list) else item


def wait_page(t):
    page = svc._growing
    assert page
    previous = page.visible[0]
    times = {}
    while clock() - t < 2:
        if page.updated.wait(.002):
            page.updated.clear()
            before = svc.candidateList[:len(svc.words)]
            key(0xfc, 'onKeyUp')
            assert len(svc.candidateList) == page.limit
            assert svc.candidateList[:len(before)] == before
        rows = page.visible[0]
        assert rows[: len(previous)] == previous
        if len(rows) > len(previous):
            times[len(rows)] = (clock() - t) * 1000
        previous = rows
        if page.done.is_set() and page.visible is page.snapshot:
            return times, page
        time.sleep(0.002)
    raise RuntimeError(("timeout", len(page.snapshot[0]), len(page.visible[0]), page.done.is_set()))


try:
    if "--mixed" in sys.argv:
        for caps, force_now in ((False, False), (False, True), (True, True)):
            svc.clear()
            for ch in "WOXIANGZHIDAO":
                key(ord(ch))
            assert key(32).get("commitString") == "我想知道"
            time.sleep(.35)
            key(ord("X"))
            if force_now:
                # Make the reported prediction reproducible across user dictionaries.
                svc.words[0] = "现在"
            before = svc.words[:1]
            reply = key(ord("Q"), shift=not caps, caps=caps)
            print(before, reply.get("commitString"), svc.code, svc.words[:1])
            if caps:
                assert reply.get("commitString") == "xQ"
            else:
                assert not reply.get("commitString") and svc.code == "xQ"
                assert key(13).get("commitString") == "xQ"
        sys.exit(0)
    latencies = []
    for run in range(0 if "--navigation" in sys.argv else 6):
        for code in (
            "wmygzmcl",
            "woxiangzhidao",
            "zhonghuarenmingongheguo",
            "wjdzyg",
            "zhaoyixia",
            "shengc",
        ):
            svc.clear()
            for ch in code:
                time.sleep(0.025)
                t = clock()
                reply = key(ord(ch.upper()))
                first = (clock() - t) * 1000
            if code in ("zhaoyixia", "shengc"):
                assert not svc._growing and len(svc.words) > 1
                continue
            assert len(svc.words) == 1
            assert reply["candidateList"][1:] == ["…"] * (svc._growing.limit - 1)
            times, page = wait_page(t)
            rows, meta = page.visible
            print(
                code,
                round(first, 1),
                {k: round(v, 1) for k, v in times.items()},
                [plain(w) for w in rows],
                flush=True,
            )
            latencies.append(
                [
                    first,
                    *[next((v for k, v in times.items() if k >= limit), None) for limit in [2, 5, 7]],
                    list(times.values())[-1],
                ]
            )
            choices = [i for i, w in enumerate(rows) if i and plain(w) in meta]
            choice = choices[(run - 1) % len(choices)] if run and choices else 0
            w = plain(rows[choice])
            consumed = meta.get(w, svc._inc_meta.get(w, {})).get("consumed_len", len(code))
            ref = key(32 if not choice else 49 + choice)
            if choice:
                assert ref.get("commitString") == w and svc.code.replace(" ", "") == code[consumed:], (
                    w,
                    ref.get("commitString"),
                    svc.code,
                )
            assert page.closed.is_set()
    for x in zip(*latencies):
        a = sorted(n for n in x if n is not None)
        if a:
            print("n,p50,p95", len(a), statistics.median(a), a[int(0.95 * len(a))])
    svc.clear()
    for ch in "WMYGZMCL":
        key(ord(ch))
    old = svc._growing
    assert not key(50).get("commitString") and svc._growing is old
    key(8)
    assert old.closed.is_set()
    t = clock()
    key(ord("L"))
    times, page = wait_page(t)
    assert page is not old
    visible = [plain(w) for w in page.visible[0]]
    key(0x22)
    assert page.closed.is_set()
    frozen = list(svc.words)
    time.sleep(.25)
    assert frozen == svc.words and frozen != visible
    key(0x21)
    assert [plain(w) for w in svc.words] == visible, (svc.words, visible)
    print("rapid input, backspace and paging passed")
finally:
    svc.rime.close()
