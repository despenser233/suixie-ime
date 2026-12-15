"""One PIME process, one model. Only a committed word enters the worker."""
from collections import OrderedDict, deque
import json, sys, threading, time
import associations
import completions, context_sample, learning, preferences

MAX_BG_CANDIDATES = 4
MAX_BG_TOKENS = 6
BG_BUDGET_MS = 60.0
MAX_BG_STEPS = 16
MT_CACHE_MAX = 256


def opening_distribution(engine, opts):
    """Synthetic prompts stay local to this cache, outside user context and learning."""
    try:
        engine.adapter(learning.model_for(opts['model']) if opts.get('lora') else None)
    except (OSError, RuntimeError):
        engine.adapter(None)
    opening = 0.0
    for seed, ratio in [('用户：', .75), ('。', .25)]:
        engine.capture_distribution = True
        engine.predict(seed)
        weights, total = engine.distribution
        opening += weights * (ratio / total)
    engine.reset()
    engine.distribution = None
    return opening, 1.0


class WorkerSession:
    """Single-engine worker state with foreground-priority handling and bounded multi-token cache."""

    def __init__(self, engine, index, opts, matcher=None, index_factory=None):
        self.engine = engine
        self.index = index
        self.opts = opts
        self.model = opts['model']
        self.matcher = matcher if matcher is not None else associations.Matcher()
        self.index_factory = index_factory
        self.opening = opening_distribution(engine, opts)
        self.opening_key = getattr(engine, 'adapter_key', None)
        self.cached_context = None
        self.mt_cache = OrderedDict()
        self.bg_cancel = threading.Event()
        self.fg_cancel = threading.Event()

    def _cache_get(self, context, word):
        key = (context, word)
        val = self.mt_cache.get(key)
        if val is not None:
            self.mt_cache.move_to_end(key)
        return val

    def _cache_put(self, context, word, prob):
        key = (context, word)
        if key in self.mt_cache:
            self.mt_cache[key] = prob
            self.mt_cache.move_to_end(key)
            return
        if len(self.mt_cache) >= MT_CACHE_MAX:
            self.mt_cache.popitem(last=False)
        self.mt_cache[key] = prob

    def _handle_bg(self, request):
        context = request.get('context', '')
        candidates = request.get('candidates') or []
        gen = request.get('gen')
        if (not self.opts.get('multitoken', 1) or not self.opts.get('ai', 1)
                or not self.opts.get('rerank', 1) or not context or not candidates
                or self.bg_cancel.is_set()):
            return {'scores': {}, 'cancelled': self.bg_cancel.is_set(), 'gen': gen}

        scores = {}
        uncached = []
        for w in candidates[:MAX_BG_CANDIDATES]:
            cached = self._cache_get(context, w)
            if cached is not None:
                scores[w] = cached
            else:
                uncached.append(w)

        error = False
        if uncached and not self.bg_cancel.is_set():
            dist = self.engine.distribution if context == self.cached_context else None
            try:
                computed = self.engine.score_candidates(
                    context, uncached,
                    max_tokens=MAX_BG_TOKENS,
                    budget_ms=BG_BUDGET_MS,
                    max_steps=MAX_BG_STEPS,
                    cancel=self.bg_cancel,
                    distribution=dist,
                )
            except (RuntimeError, ValueError, OSError):
                computed = {}
                error = True
            for w, p in computed.items():
                self._cache_put(context, w, p)
                scores[w] = p

        out = {'scores': scores, 'cancelled': self.bg_cancel.is_set(), 'gen': gen}
        if error:
            out['error'] = True
        return out

    def handle_request(self, request, read_opts=None, enqueued_at=None):
        initials = isinstance(request, dict)
        word = request['context'] if initials else request
        if initials and request.get('bg'):
            return self._handle_bg(request)

        if initials and 'spelling' in request:
            reply = []
            distribution = (self.opening if not word
                            else self.engine.distribution if word == self.cached_context else None)
            if distribution is not None:
                code = request['spelling']
                count = request.get('count', self.opts['count'])
                reply = self.index.spelling(code, *distribution, count, request.get('mode', 2))
                if 'learning' in request:
                    learning_on = bool(request['learning'])
                elif read_opts is not None:
                    learning_on = bool(read_opts().get('learning', 0))
                else:
                    learning_on = bool(self.opts.get('learning', 0))
                if learning_on and len(code) >= 2 and code.isascii() and code.isalpha():
                    seen = {w.lstrip().lower() for w, _ in reply}
                    mode = request.get('mode', 2)
                    phrase_matches = getattr(self.index, 'phrase_matches', None)
                    extra = [
                        (w, min(0.5, 0.05 + hits * 0.02))
                        for w, hits in sorted(completions.phrases().items(), key=lambda x: -x[1])
                        if w.lstrip().lower() not in seen and (
                            (w.isascii() and w.isalpha() and w.lower().startswith(code))
                            or (phrase_matches is not None and phrase_matches(w, code, mode))
                        )
                    ]
                    if extra:
                        reply = sorted(list(reply) + extra, key=lambda x: -x[1])[:count]
                if request.get('mixed'):
                    reply = dict(items=reply, syllable=request['spelling'] in self.index.syllables)
            return reply

        prefetch = bool(initials and request.get('prefetch'))
        self.cached_context = None
        opts = read_opts() if read_opts is not None else preferences.read()
        self.opts = opts
        if not prefetch:
            context_sample.offer(word, opts)
        if opts['model'] != self.model:
            self.engine.close()
            self.model = opts['model']
            if self.index_factory is not None:
                self.engine, self.index = self.index_factory(self.model)
            else:
                from native_predict import Predictor
                from initial_index import InitialIndex
                self.engine = Predictor(self.model)
                self.index = InitialIndex(self.engine)
            self.opening_key = False
            self.mt_cache.clear()
        adapter = learning.model_for(self.model)
        expected = (adapter, adapter.stat().st_mtime_ns) if opts.get('lora') and adapter.exists() else None
        if expected != self.opening_key:
            self.opening = opening_distribution(self.engine, opts)
            self.opening_key = getattr(self.engine, 'adapter_key', None)
            self.mt_cache.clear()
        hint = None
        if not prefetch:
            try:
                hint = self.matcher.update(word, opts)
            except (ValueError, OSError):
                hint = None
        self.engine.distribution = None
        self.engine.capture_distribution = initials
        start_ts = enqueued_at if enqueued_at is not None else time.monotonic()
        run_opts = dict(opts, short=0, personal=0) if prefetch else opts
        deadline = None if prefetch else (start_ts + completions.SHORT_STEP2_BUDGET_S)
        result = completions.complete(self.engine, word, run_opts, self.fg_cancel, deadline=deadline)
        if hint:
            result = [(hint, '关联')] + [x for x in result if x[0] != hint]
        reply = [] if prefetch else result[:opts['count']]
        if initials:
            if self.engine.distribution is None:
                self.engine.predict(word)
            self.cached_context = word
            reply = dict(words=reply, initials=self.index.rank(*self.engine.distribution, opts['count']))
        return reply


def serve(session, stdin, stdout, read_opts=None):
    """Run foreground-priority single-engine worker loop over stdin/stdout streams."""
    cond = threading.Condition()
    fg_queue = deque()
    pending_bg = None
    eof = False
    write_lock = threading.Lock()

    def write_reply(req_id, data):
        out = {'id': req_id, 'data': data} if req_id is not None else data
        with write_lock:
            stdout.write(json.dumps(out) + '\n')
            stdout.flush()

    def reader():
        nonlocal pending_bg, eof
        try:
            for line in stdin:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if isinstance(msg, dict) and 'id' in msg and 'payload' in msg:
                    req_id, payload = msg['id'], msg['payload']
                else:
                    req_id, payload = None, msg
                with cond:
                    if isinstance(payload, dict) and payload.get('bg'):
                        if pending_bg is not None and pending_bg[0] is not None:
                            write_reply(pending_bg[0], {'scores': {}, 'cancelled': True})
                        pending_bg = (req_id, payload)
                    else:
                        session.bg_cancel.set()
                        session.fg_cancel.set()
                        # Supersede queued spelling requests if a newer foreground request arrives.
                        while fg_queue and isinstance(fg_queue[-1][1], dict) and 'spelling' in fg_queue[-1][1]:
                            old_id, _, _ = fg_queue.pop()
                            if old_id is not None:
                                write_reply(old_id, [])
                        fg_queue.append((req_id, payload, time.monotonic()))
                    cond.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with cond:
                eof = True
                session.bg_cancel.set()
                session.fg_cancel.set()
                cond.notify_all()

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    while True:
        enqueued_at = None
        with cond:
            while not fg_queue and pending_bg is None and not eof:
                cond.wait()
            if fg_queue:
                req_id, payload, enqueued_at = fg_queue.popleft()
                if not fg_queue:
                    session.fg_cancel.clear()
            elif pending_bg is not None:
                req_id, payload = pending_bg
                pending_bg = None
                session.bg_cancel.clear()
            elif eof:
                break
            else:
                continue
        reply = session.handle_request(payload, read_opts=read_opts, enqueued_at=enqueued_at)
        write_reply(req_id, reply)
    t.join(timeout=1.0)


def main():
    from native_predict import Predictor
    from initial_index import InitialIndex
    import popup_position

    opts = preferences.read()
    engine = Predictor(opts['model'])
    session = None
    try:
        context_sample.start()
        popup_position.start()
        index = InitialIndex(engine)
        session = WorkerSession(engine, index, opts, matcher=associations.Matcher())
        print('ready', flush=True)
        serve(session, sys.stdin, sys.stdout)
    finally:
        (session.engine if session is not None else engine).close()


if __name__ == '__main__':
    main()

