"""Idle, bounded training on numeric candidate pages. Never call Rime or the predictor."""
import sys
import ctypes
import json
from pathlib import Path
import os
import threading
import time
import uuid
from collections import deque

# The embedded 32-bit PIME interpreter cannot use the desktop 64-bit NumPy.
if sys.maxsize == 2**31 - 1 and sys.version_info[:2] == (3, 15):
    sys.path.append(str(Path(__file__).with_name('vendor') / 'np315'))

np = None


def _load_numpy():
    global np
    import numpy
    np = numpy


# Keep the first keystroke responsive during PIME startup.
if Path(sys.argv[0]).name.lower() == 'server.py':
    threading.Thread(target=_load_numpy, daemon=True, name='MLP-import').start()
else:
    _load_numpy()


def step(model, rows, target, rate):
    """One FP32 softmax update. The common output bias cancels in softmax."""
    matrix, bias, output = (np.asarray(model[k], dtype=np.float32)
                            for k in ('mlp_W1', 'mlp_b1', 'mlp_w2'))
    x = np.asarray(rows, dtype=np.float32)
    hidden = np.tanh(x @ matrix + bias)
    logits = hidden @ output
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    probs[target] -= np.float32(1)
    delta = -np.float32(rate) * probs
    dz = (delta[:, None] * output) * (np.float32(1) - hidden * hidden)
    model['mlp_w2'] = (output + hidden.T @ delta).tolist()
    model['mlp_b1'] = (bias + dz.sum(axis=0)).tolist()
    model['mlp_W1'] = (matrix + x.T @ dz).tolist()


# Single source of truth for online MLP learning rates by user-visible pick tier.
TIER_RATES = {
    'top1': 0.00005,
    'home_other': 0.010,
    'paged': 0.015,
}


class IdleTrainer:
    def __init__(self, path, schema, delay=4.0, settings=None, factory=None):
        self.path, self.schema, self.delay = path, schema, delay
        self.settings, self.factory = settings, factory
        self.ready = None
        self.pending = deque(maxlen=64)
        self.wake = threading.Event()
        self.thread = None
        self.deadline = self.generation = self.revision = 0
        self.error = None

    def activity(self):
        self.deadline = time.monotonic() + self.delay

    def cancel(self):
        self.generation += 1
        self.pending.clear()
        self.ready = None

    def enqueue(self, event, replaces, rows, target, default, pick_tier=None):
        self.activity()
        if replaces:
            for item in tuple(self.pending):
                if item[0] == replaces:
                    item[1] = False
        if target is None or len(rows) < 2:
            return
        tier = pick_tier if pick_tier in TIER_RATES else ('top1' if default else 'home_other')
        rate = TIER_RATES[tier]
        self.pending.append([event, True, rows, target, rate])
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True, name='MLP-idle')
            self.thread.start()
        self.wake.set()

    def run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            while self.pending:
                wait = self.deadline - time.monotonic()
                if wait > 0:
                    self.wake.wait(wait)
                    self.wake.clear()
                    continue
                try:
                    self.batch()
                except Exception as exc:
                    self.error = type(exc).__name__
                    self.cancel()

    def batch(self):
        generation = self.generation
        items = tuple(self.pending)[:8]
        if not items:
            return
        if self.settings and self.settings.exists():
            opts = json.loads(self.settings.read_text(encoding='utf8'))
            if not opts.get('learning', 0) or not opts.get('mlp_rerank', 1):
                self.cancel()
                return
        stamp = self.path.stat().st_mtime_ns
        model = json.loads(self.path.read_text(encoding='utf8'))
        dim = model.get('dim')
        if (model.get('feature_schema') != self.schema
                or dim != len(model.get('mlp_W1', ()))
                or any(len(row) != dim for _, valid, rows, _, _ in items if valid for row in rows)):
            self.cancel()
            return
        count = 0
        for _, valid, rows, target, rate in items:
            if generation != self.generation or time.monotonic() < self.deadline:
                return
            if valid:
                step(model, rows, target, rate)
                count += 1
                time.sleep(0)  # release the GIL between pages
        if count:
            model['online_pages'] = model.get('online_pages', 0) + count
            model['online_precision'] = 'fp32'
            model['mlp_b2'] = float(np.float32(model.get('mlp_b2', 0)))
            model['linear_w'] = np.asarray(model['linear_w'], dtype=np.float32).tolist()
            model['trained_at'] = int(time.time())
            tmp = self.path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            try:
                tmp.write_text(json.dumps(model, allow_nan=False, separators=(',', ':')), encoding='utf8')
                if (generation != self.generation or time.monotonic() < self.deadline
                        or self.path.stat().st_mtime_ns != stamp):
                    return
                # ReplaceFile requires an existing destination. Never recreate cleared data.
                if os.name == 'nt':
                    if not ctypes.windll.kernel32.ReplaceFileW(str(self.path), str(tmp), None, 0, None, None):
                        raise ctypes.WinError()
                else:
                    os.replace(tmp, self.path)
                if self.factory:
                    bundle = self.factory(self.path)
                    if bundle.maybe_reload() and generation == self.generation:
                        self.ready = bundle
                self.revision += 1
                self.error = None
            finally:
                if tmp.exists():
                    tmp.unlink()
        for item in items:
            if self.pending and self.pending[0] is item:
                self.pending.popleft()
