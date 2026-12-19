"""Regression harness for Codex P0 pagination bugs.

Runs the real 32-bit Suixie plugin and real Rime against an isolated test root.
AI is either disabled or supplied by a deterministic in-process Bridge stub for
the page-mixing test (all other paths remain the real plugin/Rime).  It checks
visible-page selection identity, first-page duplicate exclusion, native
candidate preservation, aliases, arrows, last-page behavior, backspace, Esc and
partial-selection remainder handling.  Aggregate output only; no personal data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('PIME_TEST_ROOT', r'E:\AI\suixie_pime_p0_old_root')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pime_direct_timing as pdt  # noqa: E402

from input_methods.suixie import ime, rime_engine  # noqa: E402

BASE = dict(pdt.BASE_OPTS)
PLUGIN_IME = pdt.PLUGIN_SRC / 'input_methods' / 'suixie' / 'ime.py'
IME_SHA = hashlib.sha256(PLUGIN_IME.read_bytes()).hexdigest()
BENCH = pdt.BENCH

PAGE_DOWN = 0x22
PAGE_UP = 0x21
EQUALS = 0xbb
MINUS = 0xbd
SPACE = 0x20
BACKSPACE = 0x08
ESC = 0x1b
DOWN = 0x28


def keymsg(kcode, method='onKeyDown', seq=1):
    return {
        'method': method, 'seqNum': seq, 'charCode': 0, 'keyCode': kcode,
        'repeatCount': 1, 'scanCode': 0, 'isExtended': False,
        'keyStates': [0] * 256,
    }


def write_options(ai, rerank=0):
    opts = dict(BASE)
    opts.update(
        ai=1 if ai else 0, learning=0, count=8, mode=2, probability=0,
        rerank=1 if rerank else 0, mlp_rerank=0,
        first_token_direct=0, first_token_guide=0, segment_predict=0,
    )
    opts.pop('first_token_guide', None)
    opts.pop('segment_predict', None)
    pdt.SETTINGS.write_text(json.dumps(opts, ensure_ascii=False, indent=2), encoding='utf8')


class FakeBridge(ime.Bridge):
    """Deterministic AI response stub; only spelling results are customised."""

    def __init__(self, items_by_code):
        self.ready = threading.Event()
        self.ready.set()
        self._closed = False
        self._cv = threading.Condition()
        self.items_by_code = items_by_code

    def submit(self, payload):
        q = queue.Queue(maxsize=1)
        if isinstance(payload, dict) and 'spelling' in payload:
            code = payload.get('spelling') or ''
            q.put({'items': list(self.items_by_code.get(code, [])), 'syllable': False})
        else:
            q.put({'words': [], 'initials': {}})
        return q

    def submit_background(self, payload, on_done=None):
        if on_done:
            on_done({'scores': {}})


def make_service(ai, fake_items=None, rerank=0):
    write_options(ai, rerank=rerank)
    ime._worker = FakeBridge(fake_items) if ai else None
    svc = ime.SuixieTextService(object())
    svc.isActivated = True
    svc.keyboardOpen = False
    svc.onActivate()
    svc.options.update(
        ai=1 if ai else 0, learning=0, count=8, mode=2, probability=0,
        rerank=1 if rerank else 0, mlp_rerank=0,
        first_token_direct=0, first_token_guide=0, segment_predict=0,
    )
    return svc


def compose(svc, code, page_steps=0, down_key=PAGE_DOWN):
    svc.clear()
    svc.last_commit = 0.0
    for ch in code:
        svc.handleRequest(keymsg(ord(ch.upper())))
    for _ in range(page_steps):
        svc.handleRequest(keymsg(down_key))


def words_now(svc):
    return [w for w in (svc.words or []) if w]


def collect_pages(svc, code, down_key=PAGE_DOWN, max_steps=20):
    compose(svc, code)
    pages = [words_now(svc)]
    for _ in range(max_steps):
        svc.handleRequest(keymsg(down_key))
        nxt = words_now(svc)
        if not nxt or nxt == pages[-1]:
            break
        pages.append(nxt)
    return pages


_native_cache = {}


def native_pages(code):
    if code in _native_cache:
        return _native_cache[code]
    pages = []
    eng = rime_engine.Engine()
    try:
        for ch in code:
            _, _, words = eng.step(ord(ch), 2, 8, False)
        pages.append([w for w in (words or []) if w])
        for _ in range(20):
            _, _, words = eng.step(0xff56, 2, 8, False)
            nxt = [w for w in (words or []) if w]
            if not nxt or nxt == pages[-1]:
                break
            pages.append(nxt)
    finally:
        eng.close()
    _native_cache[code] = pages
    return pages


class Report:
    def __init__(self):
        self.data = {
            'ime_sha256': IME_SHA,
            'test_root': str(pdt.TEST_ROOT),
            'selection_total': 0, 'selection_wrong': 0,
            'space_arrow_total': 0, 'space_arrow_wrong': 0,
            'duplicate_first_page': 0,
            'missing_native': 0,
            'alias_mismatch': 0,
            'alias_checks': 0,
            'roundtrip_failures': 0,
            'up_at_first_failures': 0,
            'backspace_failures': 0,
            'esc_failures': 0,
            'remainder_errors': 0,
            'remainder_checks': 0,
            'scenarios': {},
            'failure_paths': [],
        }

    def fail(self, scenario, what, **detail):
        if len(self.data['failure_paths']) < 80:
            self.data['failure_paths'].append(dict(scenario=scenario, check=what, **detail))


def select_with_digit(svc, code, steps, pos):
    compose(svc, code, page_steps=steps)
    words = words_now(svc)
    if pos >= len(words):
        return None, words, None
    reply = svc.handleRequest(keymsg(49 + pos))
    return reply.get('commitString'), words, reply


def select_with_space(svc, code, steps, move=0):
    compose(svc, code, page_steps=steps)
    words = words_now(svc)
    if not words:
        return None, words, None
    for _ in range(move):
        svc.handleRequest(keymsg(DOWN))
    reply = svc.handleRequest(keymsg(SPACE))
    return reply.get('commitString'), words, reply


def selection_checks(rep, svc, scenario, code, pages):
    steps_list = list(range(len(pages) + 1))  # one extra page at the end
    for steps in steps_list:
        compose(svc, code, page_steps=steps)
        page = words_now(svc)
        if not page:
            continue
        # Every visible position uses the digit that is actually shown for it.
        for pos, expected in enumerate(page[:8]):
            compose(svc, code, page_steps=steps)
            if pos >= len(words_now(svc)):
                continue
            reply = svc.handleRequest(keymsg(49 + pos))
            got = reply.get('commitString')
            rep.data['selection_total'] += 1
            if got != expected:
                rep.data['selection_wrong'] += 1
                rep.fail(scenario, 'digit_mismatch', code=code, page=steps, pos=pos + 1,
                         expected=expected, got=got)
        # Space and arrow+Space use the currently displayed order.
        for pos, move in ((0, 0), (1, 1)):
            compose(svc, code, page_steps=steps)
            page = words_now(svc)
            if pos >= len(page):
                continue
            for _ in range(move):
                svc.handleRequest(keymsg(DOWN))
            shown = words_now(svc)
            reply = svc.handleRequest(keymsg(SPACE))
            got = reply.get('commitString')
            rep.data['space_arrow_total'] += 1
            if got != shown[pos]:
                rep.data['space_arrow_wrong'] += 1
                rep.fail(scenario, 'space/arrow_mismatch', code=code, page=steps,
                         pos=pos + 1, expected=shown[pos], got=got)


def selection_after_pageup(rep, svc, scenario, code, pages):
    """Return from a later page with PageUp, then validate its digit mapping."""
    if len(pages) < 2:
        return
    down_steps = 2 if len(pages) >= 3 else 1
    compose(svc, code, page_steps=down_steps)
    svc.handleRequest(keymsg(PAGE_UP))
    page = words_now(svc)
    for pos, expected in enumerate(page[:8]):
        compose(svc, code, page_steps=down_steps)
        svc.handleRequest(keymsg(PAGE_UP))
        if pos >= len(words_now(svc)):
            continue
        reply = svc.handleRequest(keymsg(49 + pos))
        got = reply.get('commitString')
        rep.data['selection_total'] += 1
        if got != expected:
            rep.data['selection_wrong'] += 1
            rep.fail(scenario, 'pageup_digit_mismatch', code=code,
                     down_steps=down_steps, pos=pos + 1,
                     expected=expected, got=got)


def run_scenario(rep, name, ai, code, fake_items=None, rerank=0, native_third=None,
                 promote_word=None):
    svc = make_service(ai, fake_items, rerank=rerank)
    try:
        pages = collect_pages(svc, code)
        first = pages[0] if pages else []
        first_set = set(first)
        native = native_pages(code)
        native_union = {w for page in native for w in page}
        later_union = {w for page in pages[1:] for w in page}
        dup = sum(1 for page in pages[1:] for w in page if w in first_set)
        missing = sorted(native_union - first_set - later_union)
        rep.data['duplicate_first_page'] += dup
        rep.data['missing_native'] += len(missing)
        if dup:
            rep.fail(name, 'first_page_duplicate', count=dup)
        if missing:
            rep.fail(name, 'native_missing', count=len(missing), sample=missing[:4])
        if native_third is not None and len(pages) > 1:
            got_third = pages[1][2] if len(pages[1]) > 2 else None
            if got_third != native_third:
                rep.fail(name, 'native_third', expected=native_third, got=got_third)
        if promote_word is not None:
            if promote_word not in first_set:
                rep.fail(name, 'deep_word_not_promoted', word=promote_word)
            if any(promote_word in page for page in pages[1:]):
                rep.fail(name, 'promoted_word_repeated', word=promote_word)
        # PageDown vs '=' and PageUp vs '-' must produce the same page lists and
        # restore the first page order on return.
        pages_eq = collect_pages(svc, code, down_key=EQUALS)
        rep.data['alias_checks'] += 1
        if pages_eq != pages:
            rep.data['alias_mismatch'] += 1
            rep.fail(name, 'equal_alias_sequence')
        for up_key in (PAGE_UP, MINUS):
            compose(svc, code, page_steps=max(0, len(pages) - 1))
            for _ in range(max(0, len(pages) - 1)):
                svc.handleRequest(keymsg(up_key))
            if words_now(svc) != first:
                rep.data['roundtrip_failures'] += 1
                rep.fail(name, 'roundtrip_first_page', up_key=up_key)
        compose(svc, code)
        svc.handleRequest(keymsg(PAGE_UP))
        if words_now(svc) != first:
            rep.data['up_at_first_failures'] += 1
            rep.fail(name, 'pageup_on_first_page_changed')
        # Selection mapping for every visible item on every reachable page,
        # including one extra PageDown after the last page.
        selection_checks(rep, svc, name, code, pages)
        selection_after_pageup(rep, svc, name, code, pages)
        # Backspace and Esc reset composition/paging state.
        compose(svc, code, page_steps=1)
        svc.handleRequest(keymsg(BACKSPACE))
        back_code = svc.code
        back_words = words_now(svc)
        prefix = code[:-1]
        compose(svc, prefix)
        expected_prefix = words_now(svc)
        if back_code != prefix or back_words != expected_prefix:
            rep.data['backspace_failures'] += 1
            rep.fail(name, 'backspace_reset', code=back_code)
        compose(svc, code, page_steps=1)
        svc.handleRequest(keymsg(ESC))
        if svc.code or words_now(svc):
            rep.data['esc_failures'] += 1
            rep.fail(name, 'esc_clear')
        compose(svc, code)
        after_esc = words_now(svc)
        if after_esc != first:
            rep.data['esc_failures'] += 1
            rep.fail(name, 'esc_retype_first_page')
        # Native partial selection after a round trip to the first page.
        if code == 'nihaoma':
            compose(svc, 'nihaoma')
            first_n = words_now(svc)
            if '你好' in first_n:
                idx = first_n.index('你好')
                compose(svc, 'nihaoma', page_steps=1)
                svc.handleRequest(keymsg(PAGE_UP))
                shown = words_now(svc)
                if '你好' in shown:
                    idx = shown.index('你好')
                    r1 = svc.handleRequest(keymsg(49 + idx))
                    first_commit = r1.get('commitString') or ''
                    r2 = svc.handleRequest(keymsg(SPACE))
                    final = r2.get('commitString') or ''
                    rep.data['remainder_checks'] += 1
                    if first_commit or final != '你好吗':
                        rep.data['remainder_errors'] += 1
                        rep.fail(name, 'native_partial_remainder',
                                 first_commit=first_commit, final=final)
        rep.data['scenarios'][name] = {
            'ai': bool(ai), 'code': code, 'pages': pages,
            'native_pages': native, 'duplicate_first': dup,
            'missing_native': missing,
            'first_page_has_deep_promoted': bool(
                promote_word and promote_word in first_set),
        }
    finally:
        try:
            svc.onDeactivate()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-out', default=str(BENCH / 'pime_page_regression.json'))
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    rep = Report()
    # AI off; observed failure case. Proper-English insertion stays enabled.
    if not args.only or args.only in ('hai', 'all'):
        run_scenario(rep, 'ai_off_hai', 0, 'hai')
    # Fixed native-page index test: disable proper-English insertion so the
    # real first Rime page contains all eight native words; page 2 then starts
    # with 咳、嗐、氦, and digit 3 must commit 氦.
    if not args.only or args.only in ('native', 'all'):
        old_lookup = ime.en_dict.lookup_proper
        ime.en_dict.lookup_proper = lambda *a, **k: []
        try:
            run_scenario(rep, 'ai_off_hai_native_third', 0, 'hai', native_third='氦')
        finally:
            ime.en_dict.lookup_proper = old_lookup
    # A three-page native code (last page has only three candidates).
    if not args.only or args.only in ('zhong', 'all'):
        run_scenario(rep, 'ai_off_zhong', 0, 'zhong')
    # AI mixed first page: inject a deterministic AI result that promotes a
    # deep Rime-page word (氦) into the first page; it must not repeat later.
    if not args.only or args.only in ('ai', 'all'):
        ai_items = {
            'hai': [['氦', 0.99], ['还', 0.9], ['海', 0.8], ['孩', 0.7],
                    ['害', 0.6], ['骇', 0.5], ['嗨', 0.4], ['骸', 0.3]],
        }
        run_scenario(rep, 'ai_on_hai_deep_promoted', 1, 'hai', fake_items=ai_items,
                     rerank=0, promote_word='氦')
    # Native partial selection (nihaoma: choosing 你好 leaves 吗; final 你好吗).
    if not args.only or args.only in ('remainder', 'all'):
        svc = make_service(0)
        try:
            compose(svc, 'nihaoma')
            words = words_now(svc)
            if '你好' not in words:
                rep.fail('native_partial', '你好 not on first page', words=words)
            else:
                idx = words.index('你好')
                r1 = svc.handleRequest(keymsg(49 + idx))
                first_commit = r1.get('commitString') or ''
                # The partial pick leaves a composition such as 你好ma.
                r2 = svc.handleRequest(keymsg(SPACE))
                final = r2.get('commitString') or ''
                rep.data['remainder_checks'] += 1
                rep.data['remainder_errors'] += int(first_commit != '' or final != '你好吗')
        finally:
            try:
                svc.onDeactivate()
            except Exception:
                pass
    out = Path(args.json_out)
    out.write_text(json.dumps(rep.data, ensure_ascii=False, indent=2), encoding='utf8')
    keys = ('selection_total', 'selection_wrong', 'space_arrow_total', 'space_arrow_wrong',
            'duplicate_first_page', 'missing_native', 'alias_checks', 'alias_mismatch',
            'roundtrip_failures', 'up_at_first_failures', 'backspace_failures',
            'esc_failures', 'remainder_checks', 'remainder_errors')
    print('[page-regression]', {k: rep.data[k] for k in keys}, flush=True)
    print('[page-regression] ime_sha256=', IME_SHA, 'json=', out, flush=True)
    return 0 if all(rep.data[k] == 0 for k in (
        'selection_wrong', 'space_arrow_wrong', 'duplicate_first_page', 'missing_native',
        'alias_mismatch', 'roundtrip_failures', 'up_at_first_failures',
        'backspace_failures', 'esc_failures', 'remainder_errors')) else 1


if __name__ == '__main__':
    raise SystemExit(main())
