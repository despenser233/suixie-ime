import collections
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / 'suixie-ime' / 'python')):
    if p not in sys.path:
        sys.path.insert(0, p)

from input_methods.suixie import incremental_decode as inc

p = os.path.join(os.environ['LOCALAPPDATA'], 'SuixieIME', 'bench', 'first_token_events_v1.pkl')
events = pickle.load(open(p, 'rb'))['events']
stat = collections.Counter()
examples = {}
for e in events:
    code = inc.normalize_code(e['code'])
    pre = e['preedit']
    accepted = []
    if len(code) >= 6:
        if pre and (set(code) & inc._VOWELS):
            bounds = dict(inc.preedit_syllable_boundaries(pre, len(code) - 1))
            segs = pre.replace("'", ' ').split()
            for x in e.get('ft_candidates') or []:
                t = (x.get('text') or '').strip()
                l = int(x.get('consumed_len') or 0)
                pr = x.get('ai_prob')
                if not t or pr is None or len(t) < 2 or not (2 <= l < len(code)) or l not in bounds:
                    continue
                if len(t) > bounds[l]:
                    continue
                if not (l >= 4 or not (set(code[:l]) & inc._VOWELS)):
                    continue
                if float(pr) < inc._opening_floor(segs, bounds[l]):
                    continue
                accepted.append((t, l, pr))
        elif not (set(code) & inc._VOWELS):
            for x in e.get('ft_candidates') or []:
                t = (x.get('text') or '').strip()
                l = int(x.get('consumed_len') or 0)
                pr = x.get('ai_prob')
                if t and pr is not None and 2 <= len(t) == l < len(code):
                    accepted.append((t, l, pr))
    best = {}
    for t, l, pr in accepted:
        if t not in best or pr > best[t][1]:
            best[t] = (l, pr)
    n = len(best)
    stat[(e['mode'], 'events')] += 1
    stat[(e['mode'], 'ge1')] += n >= 1
    stat[(e['mode'], 'ge2')] += n >= 2
    if n >= 2 and e['mode'] not in examples:
        examples[e['mode']] = (e, best)
print({k: v for k, v in stat.items() if k[1] in ('events', 'ge1', 'ge2')})
for m, (e, best) in examples.items():
    print('example', m, 'code_len', len(e['code']), 'preedit', e['preedit'], 'branches', list(best.items())[:4])
