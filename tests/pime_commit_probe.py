"""Probe fast typing immediately after a real normal commit (space + keyUp).

Runs inside the 32-bit PIME Python with the isolated test root.  It commits
a short word, lets the normal commit keyUp consume pending prediction (if
present), then types a trigger long-abbr sequence at 0 ms gap and reports
whether direct candidates appear and how prefetch/initial state evolves.
Aggregate-only output.
"""
import os, sys, time

os.environ.setdefault('PIME_TEST_ROOT', r'E:\AI\suixie_pime_fast_root')
sys.path.insert(0, r'E:\AI\local\tests')
import pime_direct_timing as pdt


def keymsg(kcode, method='onKeyDown', seq=1):
    return {
        'method': method, 'seqNum': seq, 'charCode': 0, 'keyCode': kcode,
        'repeatCount': 1, 'scanCode': 0, 'isExtended': False,
        'keyStates': [0] * 256,
    }


def main():
    pdt.write_settings(True)
    svc = pdt.ime.SuixieTextService(object())
    svc.isActivated = True
    svc.keyboardOpen = False
    svc.onActivate()
    t = time.time()
    while not (svc.predict is not None and svc.predict.ready.is_set()):
        if time.time() - t > 120:
            raise SystemExit('worker not ready')
        time.sleep(0.05)
    svc.options['first_token_guide'] = 0
    svc.options['segment_predict'] = 0
    seqs = [s for s in pdt.choose_sequences() if s['label'] == 'hurt4_new']
    if not seqs:
        raise SystemExit('no hurt4_new sequence')
    seq = seqs[0]

    def clear_svc():
        svc.clear()
        svc.sync(True)
        svc.options['first_token_guide'] = 0
        svc.options['segment_predict'] = 0

    def type_keys(chars, gap=0.0, with_keyup=False):
        outs = []
        for i, ch in enumerate(chars):
            kc = ord(ch.upper())
            t0 = time.perf_counter()
            svc.handleRequest(keymsg(kc, 'onKeyDown', i + 1))
            dt = (time.perf_counter() - t0) * 1000.0
            meta = dict(svc._inc_meta)
            top = pdt.first_top_word(svc)
            outs.append({
                'ms': dt, 'code_len': len(pdt.normalize(svc.code)),
                'direct_meta': bool(meta), 'spelling_submits': None,
                'initials': len(svc.initials), 'prefetch': svc._prefetch is not None,
            })
            if with_keyup:
                svc.handleRequest(keymsg(kc, 'onKeyUp', i + 1))
            if gap:
                time.sleep(gap)
        return outs

    results = []
    for with_keyup in (True, False):
        clear_svc()
        svc.context = ''
        svc.last_commit = 0.0
        # commit the first candidate of 'wo' (normal, not direct: len<6)
        type_keys('wo', gap=0.07, with_keyup=False)
        t0 = time.perf_counter()
        svc.handleRequest(keymsg(32, 'onKeyDown', 98))
        commit_ms = (time.perf_counter() - t0) * 1000.0
        state_after_commit = {
            'code_len': len(pdt.normalize(svc.code)),
            'context_len': len(svc.context),
            'pending': svc.pending is not None,
            'prefetch': svc._prefetch is not None,
            'initials': len(svc.initials),
        }
        ku_ms = None
        if with_keyup:
            t0 = time.perf_counter()
            svc.handleRequest(keymsg(32, 'onKeyUp', 98))
            ku_ms = (time.perf_counter() - t0) * 1000.0
        state_after_keyup = {
            'pending': svc.pending is not None,
            'prefetch': svc._prefetch is not None,
            'initials': len(svc.initials),
        }
        # fast target sequence, no waits, no keyups between (worst-case fast typing)
        keys = type_keys(seq['code'], gap=0.0, with_keyup=False)
        direct_keys = sum(1 for k in keys if k['direct_meta'])
        results.append({
            'with_keyup': with_keyup,
            'commit_ms': commit_ms,
            'keyup_ms': ku_ms,
            'after_commit': state_after_commit,
            'after_keyup': state_after_keyup,
            'target_keys': len(keys),
            'direct_meta_keys': direct_keys,
            'target_ms': [round(k['ms'], 2) for k in keys],
            'target_initials': [k['initials'] for k in keys],
            'target_prefetch': [k['prefetch'] for k in keys],
        })
        svc.clear()
    print('[normal-commit-probe]', results, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
