"""Build a small validation cache from sentences added after the design snapshot.

New sentences = live learning_samples.txt lines not present in the frozen
2026-12-19 01:31 snapshot. Only long-phrase cases are cached (the same five
code modes as the design benchmark). History/memory is taken from the fixed
design cache so the only change is the target sentences.

This command does real Rime + 2B context-distribution work (small N only);
it is separate from the L2 cached replay.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IME_PY = ROOT / 'suixie-ime' / 'python'
_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(IME_PY), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_long_phrase as blp
from input_methods.suixie import habits


def read_lines(path):
    p = Path(path)
    if not p.exists():
        return []
    return [x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--live-corpus', default=str(ROOT / 'learning_samples.txt'))
    ap.add_argument('--snapshot', default=str(blp.BENCH_DIR / 'learning_samples_20261219_0131.txt'))
    ap.add_argument('--design-cache', default=str(blp.DEFAULT_CACHE))
    ap.add_argument('--out', default=str(blp.BENCH_DIR / 'new_sample_cache_v1.pkl'))
    ap.add_argument('--model', type=int, default=2)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    live = read_lines(args.live_corpus)
    snapshot = set(read_lines(args.snapshot))
    new_sents = [s for s in live if s not in snapshot]
    if not new_sents:
        raise SystemExit('no new sentences beyond the design snapshot')
    with open(args.design_cache, 'rb') as f:
        design = pickle.load(f)
    hist_sents = design.get('hist_sents') or []
    print(f'[new-sample] new_sents={len(new_sents)} history_sents={len(hist_sents)}', flush=True)

    from input_methods.suixie import habits as _habits  # noqa: F401
    word_readings, char_readings = blp.load_dict_readings()
    vocab = set(habits.vocabulary())
    cases = [c for c in blp.build_cases(new_sents, word_readings, char_readings, vocab)
             if c['group'] == 'phrase']
    if not cases:
        raise SystemExit('no long-phrase cases in new sentences')
    print(f'[new-sample] phrase_cases={len(cases)} targets={len({c["target"] for c in cases})}', flush=True)

    _, _, _, now_ts = blp.build_history_index(hist_sents, word_readings, char_readings, vocab)

    import numpy as np
    import native_predict as npred
    from initial_index import InitialIndex
    eng = npred.Predictor(model=args.model)
    npred.bind('set_embeddings', None, npred.P, npred.B)(eng.ctx, False)
    idx = InitialIndex(eng)
    contexts = sorted({c['ctx'] for c in cases if c['ctx']})
    print(f'[new-sample] precomputing {len(contexts)} 2B contexts...', flush=True)
    ctx_dists = {}
    last = None
    for ctx in contexts:
        if last is None or not ctx.startswith(last):
            eng.reset()
        eng.distribution = None
        eng.capture_distribution = True
        eng.predict(ctx)
        w_arr, tot = eng.distribution
        ctx_dists[ctx] = (w_arr.astype(np.float32, copy=True), float(tot))
        last = ctx

    rime = blp.RimeClient()
    records = []
    try:
        for case in cases:
            ctx = case['ctx']
            code = case['code']
            target = case['target']
            preedit, rime20 = rime.query(code, max_k=20)
            dist = ctx_dists.get(ctx)
            if dist is not None:
                w_arr, tot = dist
                raw_ai = idx.spelling(code, w_arr, tot, 5, 2)
                ai_raw_items = [[w, float(p)] for w, p in raw_ai]
            else:
                ai_raw_items = []
            records.append({
                'group': 'phrase', 'n_words': case['n_words'], 'mode': case['mode'],
                'code_len': len(code), 'target_len': len(target),
                'ctx': ctx, 'code': code, 'target': target, 'preedit': preedit,
                'rime20': rime20, 'ai_raw_items': ai_raw_items,
            })
    finally:
        rime.close()
        eng.close()

    cache = {
        'format_version': blp.CACHE_VERSION,
        'records': records,
        'ctx_top_zh': {},
        'now_ts': now_ts,
        'hist_sents': hist_sents,
        'meta': {
            'source': 'new sentences after design snapshot',
            'new_sentence_count': len(new_sents),
            'new_sentence_digest': hashlib.sha256('\n'.join(new_sents).encode('utf8')).hexdigest(),
            'history_sents': len(hist_sents),
            'case_counts': dict(Counter((r['group'], r['mode']) for r in records)),
            'sample_digest': blp.sample_digest(records),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    print(f'[new-sample] wrote {out} records={len(records)} elapsed={time.perf_counter() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
