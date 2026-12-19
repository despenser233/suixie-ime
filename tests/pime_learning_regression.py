"""Learning-persistence regression harness (Codex 14:14).

Each cross-process step runs in a fresh 32-bit Python process.  The parent only
orchestrates isolated files; children load the real 32-bit plugin + real Rime
and, for AI-normal tests, the real 64-bit worker.  Stores are synthetic and
isolated under PIME_TEST_ROOT; no live personal vocabulary is written.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_ROOT = r'E:\AI\suixie_pime_learn_base_root'


def read_disk_pref(root: Path, code: str, word: str):
    path = root / 'personal_vocab.json'
    if not path.exists():
        return {'count': 0, 'explicit': False}
    data = json.loads(path.read_text(encoding='utf8'))
    key = f'{code}\t{word}'
    return {
        'count': int((data.get('code_prefs') or {}).get(key, 0)),
        'explicit': key in (data.get('explicit_code_prefs') or {}),
    }


def reset_store(root: Path, code: str, word: str, hits: int = 5, legacy_hai_he: int | None = None):
    store = {
        'version': 1,
        'counts': {},
        'code_prefs': {f'{code}\t{word}': hits},
        'explicit_code_prefs': {},
        'user_words': {},
        'en_words': [],
        'phrases': {},
        'phrase_candidates': {},
    }
    (root / 'personal_vocab.json').write_text(
        json.dumps(store, ensure_ascii=False, indent=2), encoding='utf8')
    for name in ('code_prefs.json', 'phrase_counts.json', 'user_words.json',
                 'my_phrases.json', 'phrase_candidates.json', 'user_en_words.txt'):
        try:
            (root / name).unlink()
        except FileNotFoundError:
            pass
    if legacy_hai_he is not None:
        (root / 'code_prefs.json').write_text(
            json.dumps({f'{code}\t氦': legacy_hai_he}, ensure_ascii=False), encoding='utf8')


def _clear_legacy(root: Path):
    for name in ('code_prefs.json', 'phrase_counts.json', 'user_words.json',
                 'my_phrases.json', 'phrase_candidates.json', 'user_en_words.txt'):
        try:
            (root / name).unlink()
        except FileNotFoundError:
            pass


def reset_empty_store(root: Path):
    store = {
        'version': 1, 'counts': {}, 'code_prefs': {}, 'explicit_code_prefs': {},
        'user_words': {}, 'en_words': [], 'phrases': {}, 'phrase_candidates': {},
    }
    (root / 'personal_vocab.json').write_text(
        json.dumps(store, ensure_ascii=False, indent=2), encoding='utf8')
    _clear_legacy(root)


def reset_store_with(root: Path, code_prefs: dict, legacy_hai_he: int | None = None):
    store = {
        'version': 1, 'counts': {}, 'code_prefs': dict(code_prefs),
        'explicit_code_prefs': {}, 'user_words': {}, 'en_words': [],
        'phrases': {}, 'phrase_candidates': {},
    }
    (root / 'personal_vocab.json').write_text(
        json.dumps(store, ensure_ascii=False, indent=2), encoding='utf8')
    _clear_legacy(root)
    if legacy_hai_he is not None:
        (root / 'code_prefs.json').write_text(
            json.dumps({'hai\t氦': legacy_hai_he}, ensure_ascii=False), encoding='utf8')


# --------------------------------------------------------------------------
# Child process
# --------------------------------------------------------------------------

def child_main(args):
    os.environ.setdefault('PIME_TEST_ROOT', DEFAULT_ROOT)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pime_direct_timing as pdt
    from input_methods.suixie import ime

    settings = dict(pdt.BASE_OPTS)
    ai = args.ai != 'off'
    settings.update(ai=1 if ai else 0, learning=1 if args.learning else 0, count=8,
                    mode=2, probability=0, rerank=1, mlp_rerank=1,
                    first_token_direct=0, first_token_guide=0, segment_predict=0)
    settings.pop('first_token_guide', None)
    settings.pop('segment_predict', None)
    pdt.SETTINGS.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf8')

    class FakeBridge(ime.Bridge):
        def __init__(self, ready=True):
            self.ready = threading.Event()
            if ready:
                self.ready.set()
            self._closed = False
            self._cv = threading.Condition()

        def submit(self, payload):
            q = queue.Queue(maxsize=1)
            if isinstance(payload, dict) and 'spelling' in payload:
                q.put({'items': [], 'syllable': False})
            else:
                q.put({'words': [], 'initials': {}})
            return q

        def submit_background(self, payload, on_done=None):
            if on_done:
                on_done({'scores': {}})

    if args.ai == 'real':
        ime._worker = None
    elif args.ai == 'fake':
        ime._worker = FakeBridge(ready=True)
    elif args.ai == 'notready':
        ime._worker = FakeBridge(ready=False)
    else:
        ime._worker = None
    svc = ime.SuixieTextService(object())
    svc.isActivated = True
    # The real TSF backend handles filterKeyDown while the keyboard is open;
    # undo via Backspace is observed through that path.
    svc.keyboardOpen = True
    svc.onActivate()
    if args.ai == 'real':
        deadline = time.time() + 120
        while not (svc.predict is not None and svc.predict.ready.is_set()):
            if time.time() > deadline:
                raise RuntimeError('worker not ready')
            time.sleep(0.05)
    svc.options.update(ai=1 if ai else 0, learning=1 if args.learning else 0, count=8,
                       mode=2, probability=0, rerank=1, mlp_rerank=1,
                       first_token_direct=0, first_token_guide=0, segment_predict=0)

    def key(kcode):
        return {'method': 'onKeyDown', 'seqNum': 1, 'charCode': 0, 'keyCode': kcode,
                'repeatCount': 1, 'scanCode': 0, 'isExtended': False,
                'keyStates': [0] * 256}

    def words():
        return list(svc.words or [])

    def type_code(code):
        for ch in code:
            svc.handleRequest(key(ord(ch.upper())))

    def filter_key(kcode):
        msg = key(kcode)
        msg['method'] = 'filterKeyDown'
        return svc.handleRequest(msg)

    def first_rank(code, target):
        type_code(code)
        w = words()
        return (w.index(target) + 1 if target in w else None), w

    def page_to_target(code, target, max_pages=12):
        if not svc.code:
            type_code(code)
        for p in range(max_pages):
            w = words()
            if target in w:
                return p, w.index(target), w
            svc.handleRequest(key(0x22))
        return None, None, words()

    def target_memory():
        rec = svc.memory.entries.get((args.code, args.target))
        recalled = svc.memory.recall(args.code, min_hits=1, limit=10)
        return {
            'hits': rec[0] if rec else 0,
            'recalled': args.target in (recalled or []),
            'explicit': (args.code, args.target) in getattr(svc.memory, 'explicit_keys', set()),
            'recent': getattr(svc.memory, 'recent_explicit', {}).get(args.code),
        }

    out = {'mode': args.child, 'code': args.code, 'target': args.target,
           'ai': args.ai, 'learning': bool(args.learning)}
    try:
        if args.child == 'select':
            if args.ai == 'real':
                # One throw-away composition so the worker/model is warm.
                type_code('a')
                svc.handleRequest(key(0x1b))
            out['initial_mem'] = target_memory()
            type_code(args.code)
            out['initial_page'] = words()
            page, pos, page_words = page_to_target(args.code, args.target)
            out['select_page'] = page
            if pos is None:
                out['error'] = 'target not found'
                return 1
            reply = svc.handleRequest(key(49 + pos))
            out['selected_word'] = out['target']
            out['commit'] = reply.get('commitString')
            out['mem_after_select'] = target_memory()
            # Immediate re-input in the same instance.
            type_code(args.code)
            first = words()
            out['immediate_page'] = first
            out['immediate_rank'] = first.index(args.target) + 1 if args.target in first else None
            out['immediate_mem'] = target_memory()
        elif args.child == 'check':
            rank, first = first_rank(args.code, args.target)
            out['first_page'] = first
            out['first_rank'] = rank
            out['check_mem'] = target_memory()
        elif args.child == 'space':
            type_code(args.code)
            first = words()
            first_word = first[0] if first else ''
            reply = svc.handleRequest(key(0x20))
            out['first_word'] = first_word
            out['commit'] = reply.get('commitString')
            type_code(args.code)
            immediate = words()
            out['immediate_rank'] = immediate.index(out['commit']) + 1 if out['commit'] in immediate else None
        elif args.child == 'undo':
            type_code(args.code)
            page, pos, page_words = page_to_target(args.code, args.target)
            out['select_page'] = page
            if pos is None:
                out['error'] = 'target not found'
                return 1
            reply = svc.handleRequest(key(49 + pos))
            out['wrong_commit'] = reply.get('commitString')
            out['mem_after_wrong'] = target_memory()
            # In the real IME, Backspace with no composition is observed through
            # filterKeyDown; this marks the committed word's durable write undone.
            filter_key(0x08)
            out['op_undone'] = bool(svc._last_commit_op and svc._last_commit_op.get('undone'))
            type_code(args.code)
            current = words()
            if args.correct not in current:
                for _ in range(12):
                    svc.handleRequest(key(0x22))
                    current = words()
                    if args.correct in current:
                        break
            if args.correct not in current:
                out['error'] = 'corrective word not found'
                return 1
            out['correct_page_rank'] = current.index(args.correct) + 1
            reply2 = svc.handleRequest(key(49 + current.index(args.correct)))
            out['correct_commit'] = reply2.get('commitString')
            out['mem_after_correct'] = target_memory()
        else:
            raise RuntimeError('unknown child mode')
    except Exception as exc:
        out['error'] = repr(exc)
        out['success'] = False
    else:
        out['success'] = True
    finally:
        try:
            svc.onDeactivate()
        except Exception:
            pass
    path = Path(args.out)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: v for k, v in out.items() if k not in ('initial_page', 'immediate_page', 'first_page')},
                     ensure_ascii=False), flush=True)
    return 0 if out.get('success') else 1


# --------------------------------------------------------------------------
# Parent orchestration
# --------------------------------------------------------------------------

def run_child(root: Path, mode: str, code: str, target: str, ai: str = 'real',
              learning: bool = True, timeout: int = 300, correct: str = '孩'):
    out = root / f'_learn_{mode}_{ai}_{time.time_ns()}.json'
    env = os.environ.copy()
    env['PIME_TEST_ROOT'] = str(root)
    env['PYTHONIOENCODING'] = 'utf-8'
    env.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    cmd = [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()),
           '--child', mode, '--code', code, '--target', target, '--ai', ai,
           '--out', str(out)]
    if not learning:
        cmd.append('--no-learning')
    if mode == 'undo':
        cmd += ['--correct', correct]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    data = json.loads(out.read_text(encoding='utf8')) if out.exists() else {}
    out.unlink(missing_ok=True)
    return {'rc': proc.returncode, 'data': data,
            'stdout': proc.stdout.strip().splitlines()[-1:] if proc.stdout.strip() else [],
            'stderr_tail': proc.stderr.strip().splitlines()[-3:] if proc.stderr.strip() else []}


def parent_main(args):
    root = Path(os.environ.get('PIME_TEST_ROOT') or DEFAULT_ROOT)
    summary = {'root': str(root), 'steps': {}, 'checks': {}}
    reset_store(root, 'hai', '孩', 5)
    steps = [
        ('select1', 'select', 'real'),
        ('check1', 'check', 'real'),
        ('check1_off', 'check', 'off'),
        ('check1_notready', 'check', 'notready'),
        ('select2', 'select', 'real'),
        ('check2', 'check', 'real'),
    ]
    for name, mode, ai in steps:
        res = run_child(root, mode, 'hai', '氦', ai=ai, learning=True)
        summary['steps'][name] = res
        summary['checks'][name] = {
            'rc': res['rc'],
            'success': res['data'].get('success'),
            'commit': res['data'].get('commit'),
            'initial_rank': (res['data'].get('initial_page') or []).index('氦') + 1
            if '氦' in (res['data'].get('initial_page') or []) else None,
            'immediate_rank': res['data'].get('immediate_rank'),
            'first_rank': res['data'].get('first_rank'),
            'mem_after_select': res['data'].get('mem_after_select'),
            'immediate_mem': res['data'].get('immediate_mem'),
            'check_mem': res['data'].get('check_mem'),
            'disk': read_disk_pref(root, 'hai', '氦'),
        }
    summary['disk_after'] = read_disk_pref(root, 'hai', '氦')

    # A second code/target (zhong -> 螽) with the same deep-page flow.
    reset_store(root, 'zhong', '中', 5)
    summary['other'] = {}
    for name, mode, ai in (('select', 'select', 'fake'), ('check', 'check', 'fake')):
        res = run_child(root, mode, 'zhong', '螽', ai=ai, learning=True)
        summary['other'][name] = {
            'rc': res['rc'], 'success': res['data'].get('success'),
            'commit': res['data'].get('commit'),
            'immediate_rank': res['data'].get('immediate_rank'),
            'first_rank': res['data'].get('first_rank'),
            'mem_after_select': res['data'].get('mem_after_select'),
            'check_mem': res['data'].get('check_mem'),
            'disk': read_disk_pref(root, 'zhong', '螽'),
        }

    # Learning OFF: one deep pick must not persist or promote.
    reset_store(root, 'hai', '孩', 5)
    res = run_child(root, 'select', 'hai', '氦', ai='fake', learning=False)
    summary['learning_off'] = {
        'rc': res['rc'], 'commit': res['data'].get('commit'),
        'immediate_rank': res['data'].get('immediate_rank'),
        'disk': read_disk_pref(root, 'hai', '氦'),
    }

    # Normal page-0 single Space accept must not become an explicit preference.
    reset_empty_store(root)
    res = run_child(root, 'space', 'hai', '氦', ai='fake', learning=True)
    summary['normal_space'] = {
        'rc': res['rc'], 'commit': res['data'].get('commit'),
        'first_word': res['data'].get('first_word'),
        'immediate_rank': res['data'].get('immediate_rank'),
        'disk': read_disk_pref(root, 'hai', res['data'].get('commit') or ''),
    }

    # Wrong explicit pick -> delete -> corrective pick must undo the wrong pick.
    reset_store(root, 'hai', '孩', 5)
    res = run_child(root, 'undo', 'hai', '氦', ai='fake', learning=True, correct='孩')
    summary['undo'] = {
        'rc': res['rc'], 'wrong_commit': res['data'].get('wrong_commit'),
        'op_undone': res['data'].get('op_undone'),
        'correct_commit': res['data'].get('correct_commit'),
        'target_disk': read_disk_pref(root, 'hai', '氦'),
        'correct_disk': read_disk_pref(root, 'hai', '孩'),
        'mem_after_wrong': res['data'].get('mem_after_wrong'),
        'mem_after_correct': res['data'].get('mem_after_correct'),
    }

    # Legacy code_prefs backfill: run migration twice and verify no accumulation.
    summary['migration'] = {}
    for label, current_prefs, legacy in (
        ('missing', {'hai\t孩': 5}, 2),
        ('lower', {'hai\t孩': 5, 'hai\t氦': 1}, 2),
        ('higher', {'hai\t孩': 5, 'hai\t氦': 3}, 2),
    ):
        reset_store_with(root, current_prefs, legacy_hai_he=legacy)
        runs = []
        for _ in range(2):
            res = run_child(root, 'check', 'hai', '氦', ai='fake', learning=True)
            runs.append({
                'rc': res['rc'], 'first_rank': res['data'].get('first_rank'),
                'target_disk': read_disk_pref(root, 'hai', '氦'),
                'kid_disk': read_disk_pref(root, 'hai', '孩'),
            })
        summary['migration'][label] = runs

    out = root / '_learn_summary.json'
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: summary[k] for k in ('root', 'checks', 'disk_after')},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--child', choices=('select', 'check', 'space', 'undo'))
    ap.add_argument('--code', default='hai')
    ap.add_argument('--target', default='氦')
    ap.add_argument('--ai', choices=('real', 'fake', 'notready', 'off'), default='real')
    ap.add_argument('--learning', dest='learning', action='store_true', default=True)
    ap.add_argument('--no-learning', dest='learning', action='store_false')
    ap.add_argument('--out', default='')
    ap.add_argument('--correct', default='孩')
    args = ap.parse_args()
    if args.child:
        return child_main(args)
    return parent_main(args)


if __name__ == '__main__':
    raise SystemExit(main())
