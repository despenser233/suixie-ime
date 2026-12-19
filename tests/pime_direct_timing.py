"""Real 32-bit plugin + 64-bit worker timing for Codex first_token_direct trial.

Runs the source Suixie plugin inside the 32-bit PIME Python, with the real
64-bit worker (real 2B distribution and real Rime engine via the 32-bit PIME
library).  The timing endpoint is the plugin's handleRequest return (the
candidateList / visible candidate state sent to the TSF client).  It does NOT
include TSF client / PIMELauncher IPC or window painting.

This is a test harness, not production code.  It uses an isolated test root
(SUIXIE_ROOT) and an isolated Rime user directory so it cannot alter the live
IME settings or personal data.  Output is aggregate-only.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import queue
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PIME = r'C:\Program Files (x86)\PIME\python'
TEST_ROOT = Path(os.environ.get('PIME_TEST_ROOT') or r'E:\AI\suixie_pime_bench_root')
PLUGIN_SRC = TEST_ROOT / 'suixie-ime' / 'python'
BENCH = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / 'SuixieIME' / 'bench'
EVENTS_DESIGN = BENCH / 'first_token_events_v1.pkl'
EVENTS_NEW = BENCH / 'new_sample_events_v1.pkl'

# Set test-root data paths before importing any plugin/root module.
os.environ['SUIXIE_ROOT'] = str(TEST_ROOT)
os.environ['SUIXIE_RIME_USER_DIR'] = str(BENCH / 'rime_timing_user')
os.environ['SUIXIE_CACHE_DIR'] = str(BENCH / 'timing_index_cache')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

sys.path.insert(0, str(PLUGIN_SRC))
sys.path.append(PIME)

from input_methods.suixie import ime  # noqa: E402
from textService import KeyEvent  # noqa: E402
from input_methods.suixie import incremental_decode  # noqa: E402
from input_methods.suixie import rime_engine  # noqa: E402

SETTINGS = TEST_ROOT / 'settings.json'
BASE_OPTS = json.loads(SETTINGS.read_text(encoding='utf8'))


def write_settings(direct):
    opts = dict(BASE_OPTS)
    opts['first_token_direct'] = 1 if direct else 0
    # Keep the other experimental switches off in both plugin and worker.
    opts.pop('first_token_guide', None)
    opts.pop('segment_predict', None)
    tmp = SETTINGS.with_suffix('.tmp')
    payload = json.dumps(opts, ensure_ascii=False, indent=2)
    tmp.write_text(payload, encoding='utf8')
    for _ in range(20):
        try:
            tmp.replace(SETTINGS)
            return
        except PermissionError:
            time.sleep(0.025)
    # A concurrent reader can hold settings.json without delete sharing on
    # Windows.  The test root is private, so a direct write is safe here.
    SETTINGS.write_text(payload, encoding='utf8')


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def normalize(code):
    return (code or '').lower().replace(' ', '').replace("'", '')


def first_top_word(svc):
    if not svc.words:
        return ''
    w = svc.words[0]
    if isinstance(w, (list, tuple)):
        w = w[0]
    return (w or '').lstrip()


def direct_pick_event(code, ft):
    if len(code) < 6 or (set(code) & set('aeiouv')):
        return None
    elig = (
        x for x in (ft or ())
        if isinstance(x, dict) and x.get('ai_prob') is not None
        and 2 <= len((x.get('text') or '').lstrip()) == int(x.get('consumed_len', 0)) < len(code)
    )
    return max(elig, key=lambda x: float(x['ai_prob']), default=None)


def load_seq_records(path, source):
    data = pickle.loads(Path(path).read_bytes())
    events = data['events']
    by_rec = defaultdict(list)
    for e in events:
        by_rec[e['record']].append(e)
    out = []
    for rid, es in by_rec.items():
        es = sorted(es, key=lambda x: int(x['L']))
        full = es[-1]
        target = full['target']
        fw_len = int(full['first_word_len'])
        outcomes = []
        for e in es:
            base = e.get('base_top5') or []
            a_top = base[0].lstrip() if base else ''
            p = direct_pick_event(e['code'], e.get('ft_candidates') or [])
            d_top = (p.get('text') or '').lstrip() if p else a_top
            a_fw = bool(a_top) and lcp_len(a_top, target) >= fw_len
            d_fw = bool(d_top) and lcp_len(d_top, target) >= fw_len
            outcomes.append({
                'L': int(e['L']), 'code': e['code'], 'pick_len': len(p['text']) if p else 0,
                'a_fw': a_fw, 'd_fw': d_fw, 'rescue': (not a_fw) and d_fw,
                'hurt': a_fw and (not d_fw),
            })
        out.append({
            'label_source': source, 'record': rid, 'mode': full['mode'],
            'full_code': full['code'], 'target': target, 'ctx': full['ctx'],
            'fw_len': fw_len, 'events': outcomes,
        })
    return out


def choose_sequences():
    design = load_seq_records(EVENTS_DESIGN, 'design')
    fresh = load_seq_records(EVENTS_NEW, 'new')
    seqs = []

    def add(label, rec, code=None, ctx=None, profiles=None):
        code = code if code is not None else rec['full_code']
        seqs.append({
            'label': label, 'mode': rec['mode'], 'fully_code': rec['full_code'],
            'code': code, 'target': rec['target'], 'fw_len': rec['fw_len'],
            'ctx': rec['ctx'] if ctx is None else ctx,
            'profiles': profiles or ['fast', 'normal', 'pause', 'backspace'],
        })

    # 1) Prefer the new-sample 4-char first-word hurt case (2-char candidate replacement).
    hurt = [r for r in fresh for ev in r['events']
            if ev['hurt'] and r['fw_len'] == 4 and ev['pick_len'] == 2]
    if hurt:
        add('hurt4_new', hurt[0], profiles=['normal', 'fast', 'backspace'])
    # fallback design hurt
    if not hurt:
        dh = [r for r in design for ev in r['events'] if ev['hurt']]
        if dh:
            add('hurt_design', dh[0], profiles=['normal', 'fast'])
    # 2) Rescue long abbr (shortest full code for faster runs).
    ras = [r for r in design if r['mode'] == 'abbr' and any(e['rescue'] for e in r['events'])]
    if ras:
        ras.sort(key=lambda r: (len(r['full_code']), r['record']))
        add('rescue_abbr', ras[0])
    # 3) Rescue mix_last (vowels appear later; direct works only while prefix has no vowel).
    rms = [r for r in design if r['mode'] == 'mix_last' and any(e['rescue'] for e in r['events'])]
    if rms:
        rms.sort(key=lambda r: (len(r['full_code']), r['record']))
        add('rescue_mixlast', rms[0])
    # 4) Vowel-containing full-pinyin control.
    fulls = [r for r in design if r['mode'] == 'full' and (set(r['full_code']) & set('aeiouv'))]
    if fulls:
        fulls.sort(key=lambda r: (len(r['full_code']), r['record']))
        add('control_vowel_full', fulls[0], profiles=['normal'])
    # 5) Short-code gate control: 4-letter prefix of a trigger input.
    if ras:
        add('control_short4', ras[0], code=ras[0]['full_code'][:4],
            profiles=['normal'])
    return seqs


PROFILES = {
    'fast': {'gap': 0.0, 'wait': 0.0, 'pause_after': None, 'backspace_at': None},
    'normal': {'gap': 0.07, 'wait': 0.12, 'pause_after': None, 'backspace_at': None},
    'pause': {'gap': 0.07, 'wait': 0.45, 'pause_after': 3, 'backspace_at': None},
    'backspace': {'gap': 0.07, 'wait': 0.12, 'pause_after': None, 'backspace_at': 3},
    # Cross grid: prefetch wait x inter-key gap. No other profile effects.
    'g_w0g0': {'gap': 0.0, 'wait': 0.0, 'pause_after': None, 'backspace_at': None},
    'g_w120g0': {'gap': 0.0, 'wait': 0.12, 'pause_after': None, 'backspace_at': None},
    'g_w0g40': {'gap': 0.04, 'wait': 0.0, 'pause_after': None, 'backspace_at': None},
    'g_w120g40': {'gap': 0.04, 'wait': 0.12, 'pause_after': None, 'backspace_at': None},
}


class TimedQueue:
    def __init__(self, q, payload, probe):
        self.q = q
        self.payload = payload
        self.probe = probe
        self.is_spelling = isinstance(payload, dict) and 'spelling' in payload

    def get(self, timeout=None):
        t0 = time.perf_counter()
        try:
            data = self.q.get(timeout=timeout)
        except queue.Empty:
            cur = self.probe.get('cur')
            if cur is not None and self.is_spelling:
                cur['spelling_timeouts'] += 1
            raise
        if self.is_spelling:
            cur = self.probe.get('cur')
            if cur is not None:
                cur['spelling_returns'] += 1
                cur['worker_get_ms'].append((time.perf_counter() - t0) * 1000.0)
                if isinstance(data, dict) and 'items' in data:
                    cur['dist_ready'] += 1
                if isinstance(data, dict) and data.get('direct_pick') is not None:
                    cur['direct_pick_returned'] += 1
        return data

    def get_nowait(self):
        data = self.q.get_nowait()
        if isinstance(self.payload, dict) and self.payload.get('prefetch'):
            info = self.probe.get('prefetch')
            if info is not None and info.get('queue') is self:
                info['consumed_ts'] = time.perf_counter()
        return data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cold-on', action='store_true',
                    help='one first-plan sequence, direct ON only, for a cold-start measurement')
    ap.add_argument('--grid', action='store_true',
                    help='prefetch-wait x inter-key-gap cross replay on trigger sequences')
    ap.add_argument('--partial', action='store_true',
                    help='test direct partial commit -> remaining code -> immediate next key')
    ap.add_argument('--json-out', default=str(BENCH / 'pime_direct_timing.json'))
    args = ap.parse_args(argv)

    seqs = choose_sequences()
    if not seqs:
        raise SystemExit('no sequences selected')
    print('[timing] selected sequences: ' + ', '.join(
        f"{s['label']}({s['mode']},{len(s['code'])} keys,ctx={'yes' if s['ctx'] else 'no'})"
        for s in seqs), flush=True)

    probe = {'cur': None, 'timeouts': 0, 'prefetch': None}

    orig_submit = ime.Bridge.submit

    def patched_submit(self, text):
        q = orig_submit(self, text)
        if q is None:
            cur = probe.get('cur')
            if cur is not None and isinstance(text, dict) and 'spelling' in text:
                cur['no_submit'] += 1
            return None
        cur = probe.get('cur')
        if cur is not None and isinstance(text, dict) and 'spelling' in text:
            cur['spelling_submits'] += 1
        tq = TimedQueue(q, text, probe)
        if isinstance(text, dict) and text.get('prefetch'):
            probe['prefetch'] = {
                'queue': tq, 'submit_ts': time.perf_counter(),
                'arrival_ts': None, 'consumed_ts': None, 'payload': text,
            }
        return tq

    ime.Bridge.submit = patched_submit

    orig_apply = incremental_decode.apply_first_token_direct

    def patched_apply(code, base_words, ft_candidates, count=5):
        out, picked = orig_apply(code, base_words, ft_candidates, count=count)
        cur = probe.get('cur')
        if cur is not None:
            cur['apply_calls'] += 1
            if picked is not None:
                cur['direct_applied'] += 1
        return out, picked

    incremental_decode.apply_first_token_direct = patched_apply

    orig_rime_step = rime_engine.Engine.step

    def patched_rime_step(self, *a, **k):
        t0 = time.perf_counter()
        res = orig_rime_step(self, *a, **k)
        cur = probe.get('cur')
        if cur is not None:
            cur['rime_ms'].append((time.perf_counter() - t0) * 1000.0)
        return res

    rime_engine.Engine.step = patched_rime_step

    # Activate with direct off initially; worker starts in parallel with Rime init.
    write_settings(False)
    svc = ime.SuixieTextService(object())
    svc.isActivated = True
    svc.keyboardOpen = False
    t_act = time.perf_counter()
    svc.onActivate()
    activation_ms = (time.perf_counter() - t_act) * 1000.0
    print(f'[timing] activation_ms={activation_ms:.1f} worker={type(svc.predict).__name__} rime={bool(svc.rime)}', flush=True)
    t_wait = time.perf_counter()
    while not (svc.predict is not None and svc.predict.ready.is_set()):
        if time.perf_counter() - t_wait > 180:
            raise SystemExit('worker did not become ready')
        time.sleep(0.05)
    worker_wait_ms = (time.perf_counter() - t_wait) * 1000.0
    print(f'[timing] worker_ready_ms_after_activation={worker_wait_ms:.1f}', flush=True)

    def make_cur(label, key_i, target, fw_len, full_code):
        return {
            'label': label, 'profile': 'partial', 'direct': True,
            'plan_idx': -1, 'key_i': key_i, 'kind': 'char', 'target': target,
            'fw_len': fw_len, 'full_code': full_code,
            'prefetch_ready': False, 'prefetch_ms': 0.0,
            'initials_before': False, 'prefetch_waiting_before': False,
            'spelling_submits': 0, 'spelling_returns': 0, 'spelling_timeouts': 0,
            'dist_ready': 0, 'direct_pick_returned': 0, 'apply_calls': 0,
            'direct_applied': 0, 'no_submit': 0, 'worker_get_ms': [], 'rime_ms': [],
        }

    def key_msg(kcode, seqnum=1):
        return {
            'method': 'onKeyDown', 'seqNum': seqnum, 'charCode': 0,
            'keyCode': kcode, 'repeatCount': 1, 'scanCode': 0,
            'isExtended': False, 'keyStates': [0] * 256,
        }

    if args.partial:
        candidates = [s for s in seqs if s['label'] in ('hurt4_new', 'rescue_abbr')]
        print('[partial] candidates:', [s['label'] for s in candidates], flush=True)
        result = None
        for seq in candidates:
            write_settings(True)
            svc.clear()
            svc.sync(True)
            svc.options['first_token_guide'] = 0
            svc.options['segment_predict'] = 0
            svc.context = ''
            svc.last_commit = 0.0
            probe['prefetch'] = None
            svc.context = seq['ctx']
            svc.last_commit = time.monotonic()
            svc._ctx_ver += 1
            svc._start_prefetch(seq['ctx'], svc._ctx_ver)
            deadline = time.perf_counter() + 0.8
            while time.perf_counter() < deadline and not svc.initials:
                svc._poll_prefetch()
                time.sleep(0.005)
            svc._poll_prefetch()
            direct_applied = 0
            for i, ch in enumerate(seq['code']):
                cur = make_cur(seq['label'], i, seq['target'], seq['fw_len'], seq['fully_code'])
                probe['cur'] = cur
                svc.handleRequest(key_msg(ord(ch.upper()), i + 1))
                direct_applied += cur['direct_applied']
                probe['cur'] = None
                time.sleep(0.07)
            top = first_top_word(svc)
            commit_code = normalize(svc.code)
            meta = svc._inc_meta.get(top.lstrip()) if top else None
            partial_ok = bool(
                direct_applied > 0 and meta and
                0 < int(meta.get('consumed_len', 0)) < len(commit_code) and
                svc.initial_menu and svc.native_indices and svc.native_indices[0] is None and
                not svc._selection_frozen
            )
            print('[partial]', {'seq': seq['label'], 'direct_applied': direct_applied,
                                'meta_present': bool(meta), 'partial_ok': partial_ok,
                                'prefetch_ready_before_type': bool(svc.initials)}, flush=True)
            if not partial_ok:
                svc.clear()
                continue
            consumed = int(meta.get('consumed_len', 0))
            before = {
                'code_len': len(commit_code), 'top_meta_len': len((meta.get('text') or '').strip()),
                'consumed_len': consumed,
            }
            # Select Top-1 with space: this enters the direct partial-commit branch.
            probe['cur'] = make_cur(seq['label'] + '/select', 0, seq['target'], seq['fw_len'], seq['fully_code'])
            svc.handleRequest(key_msg(32, 99))
            probe['cur'] = None
            after_select = {
                'code_len': len(normalize(svc.code)),
                'context_len': len(svc.context),
                'prefetch_inflight': svc._prefetch is not None,
                'need_ready_prefetch': bool(svc._need_ready_prefetch),
                'initials_len': len(svc.initials),
                'words_len': len(svc.words),
                'rime_page_len': len(svc.rime_page),
            }
            # Immediate next key while the remainder is still in composition.
            cur = make_cur(seq['label'] + '/next', 0, seq['target'], seq['fw_len'], seq['fully_code'])
            probe['cur'] = cur
            t0 = time.perf_counter()
            svc.handleRequest(key_msg(ord('W'), 100))
            dt = (time.perf_counter() - t0) * 1000.0
            probe['cur'] = None
            immediate = {
                'latency_ms': dt,
                'spelling_submits': cur['spelling_submits'],
                'timeouts': cur['spelling_timeouts'],
                'dist_ready': cur['dist_ready'],
                'prefetch_inflight_after': svc._prefetch is not None,
                'initials_len_after': len(svc.initials),
                'code_len_after': len(normalize(svc.code)),
            }
            # Give a late prefetch a short chance, then type another key.
            time.sleep(0.20)
            svc._poll_prefetch()
            late = {
                'prefetch_inflight': svc._prefetch is not None,
                'initials_len': len(svc.initials),
            }
            cur2 = make_cur(seq['label'] + '/next2', 1, seq['target'], seq['fw_len'], seq['fully_code'])
            probe['cur'] = cur2
            svc.handleRequest(key_msg(ord('W'), 101))
            probe['cur'] = None
            late['spelling_submits'] = cur2['spelling_submits']
            late['timeouts'] = cur2['spelling_timeouts']
            late['dist_ready'] = cur2['dist_ready']
            result = {'seq': seq['label'], 'before': before, 'after_select': after_select,
                      'immediate': immediate, 'after_wait': late}
            svc.clear()
            break
        print('[partial] result:', result, flush=True)
        return 0

    runs = []
    record_rows = []
    if args.grid:
        # Warm Rime and the worker path before the measured grid.  The cold-start
        # first run was measured separately; without this, early key latencies can
        # hide the prefetch race we are trying to isolate.
        warm = next((s for s in seqs if s['label'] == 'rescue_abbr'), seqs[0])
        write_settings(True)
        svc.clear()
        svc.sync(True)
        svc.options['first_token_guide'] = 0
        svc.options['segment_predict'] = 0
        svc.context = ''
        svc.last_commit = 0.0
        svc.context = warm['ctx']
        svc.last_commit = time.monotonic()
        svc._ctx_ver += 1
        svc._start_prefetch(warm['ctx'], svc._ctx_ver)
        deadline = time.perf_counter() + 0.5
        while time.perf_counter() < deadline and not svc.initials:
            svc._poll_prefetch()
            time.sleep(0.005)
        svc._poll_prefetch()
        for ch in warm['code']:
            msg = {
                'method': 'onKeyDown', 'seqNum': 1, 'charCode': 0,
                'keyCode': ord(ch.upper()), 'repeatCount': 1, 'scanCode': 0,
                'isExtended': False, 'keyStates': [0] * 256,
            }
            svc.handleRequest(msg)
            time.sleep(0.07)
        svc.clear()
        time.sleep(0.30)
        print('[timing] warmup done', flush=True)

    if args.cold_on:
        plan = [(seqs[0], 'normal')]
    elif args.grid:
        trigger_labels = {'hurt4_new', 'rescue_abbr', 'rescue_mixlast'}
        grid_profiles = ['g_w0g0', 'g_w120g0', 'g_w0g40', 'g_w120g40', 'normal']
        plan = [(s, p) for s in seqs if s['label'] in trigger_labels for p in grid_profiles]
    elif args.smoke:
        plan = []
        for s in seqs:
            if s['label'] == 'rescue_abbr':
                plan.append((s, 'normal'))
                break
        if not plan:
            plan = [(seqs[0], 'normal')]
    else:
        plan = []
        for s in seqs:
            for p in s['profiles']:
                plan.append((s, p))

    # Alternate off/on order by plan index to reduce thermal/cache bias.
    for idx, (seq, prof) in enumerate(plan):
        order = (True,) if args.cold_on else ((False, True) if idx % 2 == 0 else (True, False))
        for direct in order:
            write_settings(direct)
            svc.clear()
            svc.sync(True)
            svc.options['first_token_guide'] = 0
            svc.options['segment_predict'] = 0
            svc.context = ''
            svc.last_commit = 0.0
            probe['prefetch'] = None
            ctx_t0 = None
            initials_ready_ts = None

            def sample_prefetch_arrival():
                info = probe.get('prefetch')
                if info is not None and info.get('arrival_ts') is None:
                    try:
                        if info['queue'].q.qsize() > 0:
                            info['arrival_ts'] = time.perf_counter()
                    except Exception:
                        pass

            def prefetch_waiting():
                info = probe.get('prefetch')
                if info is None:
                    return False
                try:
                    return info['queue'].q.qsize() > 0
                except Exception:
                    return False

            # Activate the recent-context distribution if this sequence has context.
            prefetch_ms = 0.0
            prefetch_ready = False
            ctx = seq['ctx']
            if ctx:
                svc.context = ctx
                svc.last_commit = time.monotonic()
                svc._ctx_ver += 1
                ctx_t0 = time.perf_counter()
                svc._start_prefetch(ctx, svc._ctx_ver)
                wait_s = PROFILES[prof]['wait'] if not args.smoke else 0.25
                deadline = time.perf_counter() + wait_s
                while time.perf_counter() < deadline:
                    sample_prefetch_arrival()
                    svc._poll_prefetch()
                    if svc.initials:
                        if initials_ready_ts is None:
                            initials_ready_ts = time.perf_counter()
                        break
                    time.sleep(0.005)
                sample_prefetch_arrival()
                svc._poll_prefetch()
                if svc.initials and initials_ready_ts is None:
                    initials_ready_ts = time.perf_counter()
                prefetch_ms = (time.perf_counter() - ctx_t0) * 1000.0
                prefetch_ready = bool(svc.initials)

            cfg = PROFILES[prof]
            code = seq['code']
            operations = []
            bs_at = cfg['backspace_at']
            if bs_at is not None and len(code) > bs_at:
                operations = [('char', c) for c in code[:bs_at]]
                operations.append(('char', 'x'))
                operations.append(('key', 8))  # VK_BACK
                operations = operations + [('char', c) for c in code[bs_at:]]
            else:
                operations = [('char', c) for c in code]
            run_start = time.perf_counter()
            run_events = []
            for key_i, (kind, ch) in enumerate(operations):
                if kind == 'char':
                    kcode = ord(ch.upper())
                else:
                    kcode = int(ch)
                msg = {
                    'method': 'onKeyDown', 'seqNum': key_i + 1,
                    'charCode': 0, 'keyCode': kcode, 'repeatCount': 1,
                    'scanCode': 0, 'isExtended': False, 'keyStates': [0] * 256,
                }
                sample_prefetch_arrival()
                initials_before = bool(svc.initials)
                waiting_before = prefetch_waiting()
                cur = {
                    'label': seq['label'], 'profile': prof, 'direct': direct,
                    'plan_idx': idx, 'key_i': key_i, 'kind': kind, 'target': seq['target'],
                    'fw_len': seq['fw_len'], 'full_code': seq['fully_code'],
                    'prefetch_ready': prefetch_ready, 'prefetch_ms': prefetch_ms,
                    'initials_before': initials_before,
                    'prefetch_waiting_before': waiting_before,
                    'spelling_submits': 0, 'spelling_returns': 0, 'spelling_timeouts': 0,
                    'dist_ready': 0, 'direct_pick_returned': 0, 'apply_calls': 0,
                    'direct_applied': 0, 'no_submit': 0,
                    'worker_get_ms': [], 'rime_ms': [],
                }
                probe['cur'] = cur
                t_key = time.perf_counter()
                try:
                    svc.handleRequest(msg)
                except Exception as e:
                    cur['exception'] = type(e).__name__
                elapsed_ms = (time.perf_counter() - t_key) * 1000.0
                probe['cur'] = None
                sample_prefetch_arrival()
                top1 = first_top_word(svc)
                code_now = normalize(svc.code)
                valid_key = bool(code_now) and seq['fully_code'].startswith(code_now)
                hit = bool(top1) and lcp_len(top1, seq['target']) >= seq['fw_len']
                usable = bool(top1) and seq['target'].startswith(top1)
                lcp = lcp_len(top1, seq['target'])
                if svc.initials and initials_ready_ts is None:
                    initials_ready_ts = time.perf_counter()
                key_row = dict(cur)
                key_row.update({
                    'elapsed_ms': elapsed_ms, 'top1_len': len(top1), 'lcp': lcp,
                    'first_word_hit': bool(hit), 'usable': bool(usable),
                    'exact_target': bool(top1) and top1 == seq['target'],
                    'usable_chars': len(top1) if usable else 0,
                    'direct_applicable': bool(incremental_decode.is_direct_first_token_code(code_now)),
                    'final_key': key_i == len(operations) - 1,
                    'code_len': len(code_now), 'valid_prefix': bool(valid_key),
                    'initials_after': bool(svc.initials),
                    'prefetch_waiting_after': prefetch_waiting(),
                    't_from_ctx_ms': ((t_key - ctx_t0) * 1000.0) if ctx_t0 is not None else None,
                    'worker_get_sum_ms': sum(cur['worker_get_ms']),
                    'rime_sum_ms': sum(cur['rime_ms']),
                    'first_overall': False,
                })
                run_events.append(key_row)
                # Inter-key timing and the occasional mid-run pause.
                if cfg['gap']:
                    time.sleep(cfg['gap'])
                if cfg['pause_after'] is not None and key_i == cfg['pause_after']:
                    time.sleep(0.30)
            # clean up composition
            svc.clear()
            sample_prefetch_arrival()
            info = probe.get('prefetch')
            timeline = {}
            if ctx_t0 is not None:
                if info is not None:
                    timeline['prefetch_submit_ms'] = (info['submit_ts'] - ctx_t0) * 1000.0
                    timeline['prefetch_arrival_ms'] = (
                        (info['arrival_ts'] - ctx_t0) * 1000.0 if info.get('arrival_ts') else None)
                    timeline['prefetch_consumed_ms'] = (
                        (info['consumed_ts'] - ctx_t0) * 1000.0 if info.get('consumed_ts') else None)
                else:
                    timeline['prefetch_submit_ms'] = None
                    timeline['prefetch_arrival_ms'] = None
                    timeline['prefetch_consumed_ms'] = None
                timeline['initials_ready_ms'] = (
                    (initials_ready_ts - ctx_t0) * 1000.0 if initials_ready_ts else None)
                fa = [e['t_from_ctx_ms'] for e in run_events if e.get('direct_applicable')]
                fd = [e['t_from_ctx_ms'] for e in run_events if e.get('direct_applied')]
                timeline['first_applicable_ms'] = fa[0] if fa else None
                timeline['first_direct_ms'] = fd[0] if fd else None
            runs.append({
                'label': seq['label'], 'mode': seq['mode'], 'profile': prof, 'direct': direct,
                'plan_idx': idx,
                'prefetch_ready': prefetch_ready, 'prefetch_ms': prefetch_ms,
                'run_ms': (time.perf_counter() - run_start) * 1000.0,
                'prefetch_emitted': info is not None,
                **timeline,
                'events': run_events,
            })
            record_rows.extend(run_events)
        print(f'[timing] {idx + 1}/{len(plan)} {seq["label"]}/{prof} runs_done={len(runs)}', flush=True)

    if record_rows:
        record_rows[0]['first_overall'] = True

    # ----- aggregate helpers -----
    def qstats(vals, q):
        if not vals:
            return 0.0
        vals = sorted(vals)
        if q == 50:
            return statistics.median(vals)
        pos = (len(vals) - 1) * q / 100.0
        lo = int(pos)
        hi = min(len(vals) - 1, lo + 1)
        if lo == hi:
            return vals[lo]
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    def summarize(rows):
        n = len(rows)
        valid = [r for r in rows if r['valid_prefix']]
        final = [r for r in rows if r.get('final_key') and r['valid_prefix']]
        app = [r for r in rows if r.get('direct_applicable')]
        lat = [r['elapsed_ms'] for r in rows]
        wlat = [r['worker_get_ms'][0] for r in rows if r['worker_get_ms']]
        return {
            'keys': n,
            'valid_keys': len(valid),
            'top1_fw_hits': sum(1 for r in valid if r['first_word_hit']),
            'usable_hits': sum(1 for r in valid if r['usable']),
            'usable_chars': sum(r['usable_chars'] for r in valid),
            'lcp_chars': sum(r['lcp'] for r in valid),
            'final_keys': len(final),
            'final_exact_hits': sum(1 for r in final if r['exact_target']),
            'final_usable_hits': sum(1 for r in final if r['usable']),
            'spelling_submits': sum(r['spelling_submits'] for r in rows),
            'spelling_returns': sum(r['spelling_returns'] for r in rows),
            'spelling_timeouts': sum(r['spelling_timeouts'] for r in rows),
            'dist_ready': sum(r['dist_ready'] for r in rows),
            'direct_applicable_keys': len(app),
            'direct_pick_returned': sum(r['direct_pick_returned'] for r in rows),
            'direct_applied': sum(r['direct_applied'] for r in rows),
            'no_submit': sum(r['no_submit'] for r in rows),
            'app_initials_ready': sum(1 for r in app if r.get('initials_before')),
            'app_dist_ready': sum(1 for r in app if r['dist_ready'] > 0),
            'app_no_submit': sum(1 for r in app if r['spelling_submits'] == 0),
            'app_no_submit_initials_ready': sum(
                1 for r in app if r['spelling_submits'] == 0 and r.get('initials_before')),
            'app_no_submit_reply_waiting': sum(
                1 for r in app if r['spelling_submits'] == 0 and not r.get('initials_before')
                and r.get('prefetch_waiting_before')),
            'app_no_submit_still_unknown': sum(
                1 for r in app if r['spelling_submits'] == 0 and not r.get('initials_before')
                and not r.get('prefetch_waiting_before')),
            'app_timeout_keys': sum(1 for r in app if r['spelling_timeouts'] > 0),
            'app_submitted_no_pick': sum(
                1 for r in app if r['spelling_submits'] > 0 and r['direct_pick_returned'] == 0),
            'lat_p50': qstats(lat, 50), 'lat_p95': qstats(lat, 95), 'lat_p99': qstats(lat, 99),
            'lat_max': max(lat) if lat else 0.0,
            'worker_p50': qstats(wlat, 50), 'worker_p95': qstats(wlat, 95),
            'rime_sum_mean': statistics.mean([r['rime_sum_ms'] for r in rows]) if rows else 0.0,
            'worker_get_sum_mean': statistics.mean([r['worker_get_sum_ms'] for r in rows]) if rows else 0.0,
        }

    print('\n=== aggregate by toggle (all measured keys) ===')
    all_summary = {}
    for direct in (False, True):
        rows = [r for r in record_rows if r['direct'] == direct]
        s = summarize(rows)
        all_summary['on' if direct else 'off'] = s
        print(('ON ' if direct else 'OFF'), s)
    print('\n=== aggregate by label/profile/toggle ===')
    groups = defaultdict(list)
    for r in record_rows:
        groups[(r['label'], r['profile'], r['direct'])].append(r)
    for key in sorted(groups):
        s = summarize(groups[key])
        print(key, s)
    print('\n=== prefetch timeline per run (median ms from context commit; runs with values) ===')
    run_groups = defaultdict(list)
    for r in runs:
        run_groups[(r['label'], r['profile'], r['direct'])].append(r)

    def med(vals):
        vals = [v for v in vals if v is not None]
        return round(statistics.median(vals), 2) if vals else None

    for key in sorted(run_groups):
        rs = run_groups[key]
        print(key,
              'emitted', sum(1 for r in rs if r.get('prefetch_emitted')),
              'ready_at_start', sum(1 for r in rs if r.get('prefetch_ready')),
              'submit_ms', med([r.get('prefetch_submit_ms') for r in rs]),
              'arrival_ms', med([r.get('prefetch_arrival_ms') for r in rs]),
              'consumed_ms', med([r.get('prefetch_consumed_ms') for r in rs]),
              'initials_ms', med([r.get('initials_ready_ms') for r in rs]),
              'first_applicable_ms', med([r.get('first_applicable_ms') for r in rs]),
              'first_direct_ms', med([r.get('first_direct_ms') for r in rs]))
    print('\n=== first key vs warm (all toggles) ===')
    first_rows = [r for r in record_rows if r['first_overall']]
    warm_rows = [r for r in record_rows if not r['first_overall']]
    print('first_key_ms', first_rows[0]['elapsed_ms'] if first_rows else None,
          'first_key_direct', first_rows[0]['direct'] if first_rows else None,
          'first_key_prefetch_ready', first_rows[0]['prefetch_ready'] if first_rows else None)
    print('warm_after_first_key', summarize(warm_rows))
    print('\n=== first plan pair vs warm (exclude first plan pair) ===')
    first_plan_rows = [r for r in record_rows if r.get('plan_idx') == 0]
    warm_plan_rows = [r for r in record_rows if r.get('plan_idx', 0) > 0]
    print('first_plan_off', summarize([r for r in first_plan_rows if not r['direct']]))
    print('first_plan_on', summarize([r for r in first_plan_rows if r['direct']]))
    print('warm_off', summarize([r for r in warm_plan_rows if not r['direct']]))
    print('warm_on', summarize([r for r in warm_plan_rows if r['direct']]))

    if args.json_out:
        payload = {
            'activation_ms': activation_ms,
            'worker_wait_ms': worker_wait_ms,
            'prefetch_policy': {k: v for k, v in PROFILES.items()},
            'sequences': [[s['label'], s['mode'], len(s['code']), bool(s['ctx']), s['profiles']] for s in seqs],
            'summary_all': all_summary,
            'summary_groups': {f'{k[0]}/{k[1]}/{"on" if k[2] else "off"}': summarize(v)
                               for k, v in groups.items()},
            'runs': [
                {'label': r['label'], 'mode': r['mode'], 'profile': r['profile'],
                 'direct': r['direct'], 'plan_idx': r['plan_idx'],
                 'prefetch_ready': r['prefetch_ready'],
                 'prefetch_emitted': r.get('prefetch_emitted'),
                 'prefetch_submit_ms': r.get('prefetch_submit_ms'),
                 'prefetch_arrival_ms': r.get('prefetch_arrival_ms'),
                 'prefetch_consumed_ms': r.get('prefetch_consumed_ms'),
                 'initials_ready_ms': r.get('initials_ready_ms'),
                 'first_applicable_ms': r.get('first_applicable_ms'),
                 'first_direct_ms': r.get('first_direct_ms'),
                 'prefetch_ms': round(r['prefetch_ms'], 2), 'run_ms': round(r['run_ms'], 2),
                 'events': [
                     {k: v for k, v in e.items() if k not in ('target', 'full_code')}
                     for e in r['events']
                 ]}
                for r in runs
            ],
            'endpoint': 'plugin handleRequest return (candidateList/visible candidate state); excludes TSF/PIMELauncher IPC and painting',
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding='utf8')
        print('json:', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
