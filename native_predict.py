"""Windows x64 bindings for llama.cpp b13171, text completion only."""
import ctypes as c
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
from candidate_filter import allowed

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'vulkan'
if hashlib.sha256((BIN/'llama.dll').read_bytes()).hexdigest() != '487bdf111f932819f892907f4b66c0dac21a4bb8380374ed1f42b931cecd10c2':
    raise RuntimeError('Expected llama.cpp b13171 Vulkan x64 DLL')
directory = os.add_dll_directory(str(BIN))
lib = c.CDLL(str(BIN/'llama.dll'))
ggml = c.CDLL(str(BIN/'ggml.dll'))
I, P, B = c.c_int32, c.c_void_p, c.c_bool

# Leave trailing fields at their library defaults. Layout from b13171/include/llama.h.
class Model(c.Structure):
    _fields_ = [('devices', P), ('overrides', P), ('layers', I), ('tail', c.c_byte*60)]

class Context(c.Structure):
    _fields_ = [('size', I), ('batch', I), ('ubatch', I), ('seq', I),
                ('rollback', I), ('tail', c.c_byte*156)]

class Batch(c.Structure):
    _fields_ = [('count', I), ('tokens', P), ('embd', P), ('pos', P),
                ('nseq', P), ('seq', P), ('logits', P)]

def bind(name, result, *args):
    f = getattr(lib, 'llama_'+name)
    f.restype, f.argtypes = result, args
    return f

class Predictor:
    def __init__(self,model=0):
        ggml.ggml_backend_load_all_from_path.argtypes = [c.c_char_p]
        ggml.ggml_backend_load_all_from_path(os.fsencode(BIN))
        bind('backend_init', None)()
        mp = bind('model_default_params', Model)()
        mp.layers = 99
        models = ('Qwen3.5-0.8B-Base.gguf', 'Qwen3.5-0.8B-Base-Q4_K_M.gguf', 'Qwen3.5-2B-Base-Q4_K_M.gguf')
        self.model_path = ROOT / models[model]
        self.model = bind('model_load_from_file', P, c.c_char_p, Model)(
            os.fsencode(self.model_path), mp)
        if not self.model:
            raise RuntimeError('Cannot load Base GGUF')
        cp = bind('context_default_params', Context)()
        cp.size, cp.seq, cp.rollback = 8192, 4, 0
        cp.batch = cp.ubatch = 512
        self.ctx = bind('init_from_model', P, P, Context)(self.model, cp)
        if not self.ctx:
            raise RuntimeError('Cannot initialize llama context')
        self.mem = bind('get_memory', P, P)(self.ctx)
        self.vocab = bind('model_get_vocab', P, P)(self.model)
        self.n = bind('vocab_n_tokens', I, P)(self.vocab)
        self.tokenize = bind('tokenize', I, P, c.c_char_p, I, P, I, B, B)
        self.piece = bind('token_to_piece', I, P, I, P, I, I, B)
        self.clear = bind('memory_clear', None, P, B)
        self.remove = bind('memory_seq_rm', B, P, I, I, I)
        self.copy = bind('memory_seq_cp', None, P, I, I, I, I)
        self.saved = {}
        self.batch = bind('batch_get_one', Batch, P, I)
        self.decode = bind('decode', I, P, Batch)
        self.logits = bind('get_logits_ith', c.POINTER(c.c_float), P, I)
        self.ids = []
        self._logits_valid = False

    def adapter(self,path):
        key = (path,path.stat().st_mtime_ns) if path and path.exists() else None
        if key == getattr(self,'adapter_key',None):
            return
        obj = bind('adapter_lora_init',P,P,c.c_char_p)(self.model,os.fsencode(path)) if key else None
        if key and not obj:
            raise RuntimeError('LoRA load failed')
        apply = bind('set_adapters_lora',I,P,P,c.c_size_t,P)
        release = bind('adapter_lora_free',None,P)
        if apply(self.ctx,(P*1)(obj),int(bool(obj)),(c.c_float*1)(1.0)):
            if obj: release(obj)
            raise RuntimeError('LoRA activation failed')
        if getattr(self,'active_lora',None): release(self.active_lora)
        self.active_lora,self.adapter_key = obj,key
        self.reset()

    def reset(self):
        self.clear(self.mem, True)
        self.saved.clear()
        self.ids = []
        self._logits_valid = False

    def _tokenize_text(self, text, add_special=True):
        raw = text.encode('utf8')
        buf = (I * 2048)()
        count = self.tokenize(self.vocab, raw, len(raw), buf, len(buf), add_special, False)
        if count <= 0:
            return None
        return buf[:count]

    def _decode_tokens(self, ids, keep_last_logits=True):
        count = len(ids)
        keep = 0
        for a, b in zip(self.ids, ids):
            if a != b:
                break
            keep += 1
        if keep_last_logits:
            keep = min(keep, count - 1)
        if keep < len(self.ids):
            keep, source = max(
                ((len(old), slot) for slot, old in self.saved.items()
                 if len(old) < count and ids[:len(old)] == old),
                default=(0, None),
            )
            self.remove(self.mem, 0, 0, -1)
            self._logits_valid = False
            if source:
                self.copy(self.mem, source, 0, 0, -1)
        elif keep and keep < count:
            slot = next((i for i in range(1, 4) if i not in self.saved), None)
            if slot is None:
                slot = next(iter(self.saved))
                del self.saved[slot]
                self.remove(self.mem, slot, 0, -1)
            self.copy(self.mem, 0, slot, 0, -1)
            self.saved[slot] = list(self.ids)
        self.processed = count - keep
        if keep < count:
            buf = (I * count)(*ids)
            for offset in range(keep, count, 512):
                batch = self.batch(c.byref(buf, offset * c.sizeof(I)), min(512, count - offset))
                if self.decode(self.ctx, batch):
                    self.reset()
                    raise RuntimeError('llama_decode failed')
            self._logits_valid = True
        self.ids = list(ids)

    def _snapshot_ctx(self, ctx_ids):
        slot = next((s for s, old in self.saved.items() if old == ctx_ids), None)
        if slot is not None:
            return slot
        slot = next((i for i in range(1, 4) if i not in self.saved), None)
        if slot is None:
            slot = next(iter(self.saved))
            del self.saved[slot]
            self.remove(self.mem, slot, 0, -1)
        self.copy(self.mem, 0, slot, 0, -1)
        self.saved[slot] = list(ctx_ids)
        return slot

    def _restore_ctx(self, slot, ctx_ids):
        self.remove(self.mem, 0, 0, -1)
        self.copy(self.mem, slot, 0, 0, -1)
        self.ids = list(ctx_ids)
        self._logits_valid = False

    def _token_log_prob(self, token_id):
        scores = np.ctypeslib.as_array(self.logits(self.ctx, -1), shape=(self.n,))
        m = float(scores.max())
        lse = m + math.log(float(np.exp(scores - m).sum()))
        return float(scores[token_id]) - lse

    def score_candidates(self, context, candidates, max_tokens=6, min_tokens=2,
                         budget_ms=60.0, max_steps=16, cancel=None, distribution=None):
        """Compute bounded conditional probabilities for multi-token candidates without mutating distribution cache."""
        if not context or not candidates:
            return {}
        if cancel is not None and cancel.is_set():
            return {}
        ctx_ids = self._tokenize_text(context, add_special=True)
        if not ctx_ids or len(ctx_ids) + max_tokens >= 8192:
            return {}
        ctx_count = len(ctx_ids)

        tokenized = []
        for word in candidates:
            if not word:
                continue
            full_ids = self._tokenize_text(context + word, add_special=True)
            if full_ids and len(full_ids) > ctx_count and full_ids[:ctx_count] == ctx_ids:
                cand_ids = full_ids[ctx_count:]
            else:
                cand_ids = self._tokenize_text(word, add_special=False) or []
            if min_tokens <= len(cand_ids) <= max_tokens:
                tokenized.append((word, cand_ids))
        if not tokenized:
            return {}

        step0_logp = {}
        need_ctx_logits = False
        if distribution is not None and self.ids == ctx_ids:
            weights, total = distribution
            tot = float(total)
            if tot > 0.0:
                kept = []
                for word, cand_ids in tokenized:
                    w0 = float(weights[cand_ids[0]])
                    if w0 > 0.0:
                        step0_logp[word] = math.log(w0 / tot)
                        kept.append((word, cand_ids))
                tokenized = kept
                if not tokenized:
                    return {}
            else:
                need_ctx_logits = True
        else:
            need_ctx_logits = True

        if self.ids != ctx_ids or (need_ctx_logits and not self._logits_valid):
            self._decode_tokens(ctx_ids, keep_last_logits=need_ctx_logits)
        if need_ctx_logits:
            scores0 = np.ctypeslib.as_array(self.logits(self.ctx, -1), shape=(self.n,))
            m0 = float(scores0.max())
            lse0 = m0 + math.log(float(np.exp(scores0 - m0).sum()))
            for word, cand_ids in tokenized:
                if word not in step0_logp:
                    step0_logp[word] = float(scores0[cand_ids[0]]) - lse0

        ctx_slot = self._snapshot_ctx(ctx_ids)
        deadline = time.perf_counter() + (budget_ms / 1000.0)
        steps_used = 0
        results = {}
        dirty = False
        tok_buf = (I * 1)()
        try:
            for word, cand_ids in tokenized:
                if cancel is not None and cancel.is_set():
                    break
                if time.perf_counter() >= deadline or steps_used + len(cand_ids) - 1 > max_steps:
                    break
                if dirty:
                    self._restore_ctx(ctx_slot, ctx_ids)
                    dirty = False
                total_logp = step0_logp[word]
                completed = True
                for j in range(len(cand_ids) - 1):
                    if (cancel is not None and cancel.is_set()) or time.perf_counter() >= deadline or steps_used >= max_steps:
                        completed = False
                        break
                    tok_buf[0] = cand_ids[j]
                    batch = self.batch(tok_buf, 1)
                    if self.decode(self.ctx, batch):
                        self.reset()
                        return results
                    dirty = True
                    steps_used += 1
                    self.ids.append(cand_ids[j])
                    self._logits_valid = True
                    total_logp += self._token_log_prob(cand_ids[j + 1])
                if completed:
                    results[word] = float(math.exp(total_logp))
        finally:
            if dirty and ctx_slot in self.saved:
                self._restore_ctx(ctx_slot, ctx_ids)
        return results

    def continuation_distribution(self, context, token_ids):
        """Score a temporary exact token path, restoring the formal KV state."""
        ids = self._tokenize_text(context, add_special=True)
        if not ids or not token_ids:
            raise ValueError('Expected context and a nonempty path')
        previous = list(self.ids)
        slot = self._snapshot_ctx(previous) if previous else None
        try:
            if previous != ids:
                # Do not evict the saved slot while evaluating a speculative path.
                self.remove(self.mem, 0, 0, -1)
                self.ids = []
                self._decode_tokens(ids)
            buf = (I * len(token_ids))(*token_ids)
            if self.decode(self.ctx, self.batch(buf, len(token_ids))):
                raise RuntimeError('continuation decode failed')
            scores = np.ctypeslib.as_array(self.logits(self.ctx, -1), shape=(self.n,))
            weights = np.exp(scores - scores.max())
            return weights, float(weights.sum())
        finally:
            if slot is not None:
                self._restore_ctx(slot, previous)
            else:
                self.remove(self.mem, 0, 0, -1)
                self.ids = []
                self._logits_valid = False

    def predict(self, text):
        ids = self._tokenize_text(text, add_special=True)
        if not ids:
            raise ValueError('Empty or oversized input')
        self._decode_tokens(ids, keep_last_logits=True)
        scores = np.ctypeslib.as_array(self.logits(self.ctx,-1),shape=(self.n,))
        top = np.argpartition(scores,-32)[-32:]
        weights = np.exp(scores-scores[top].max())
        total = weights.sum()
        if getattr(self,'capture_distribution',False):
            self.distribution=(weights,total)
            self.capture_distribution=False
        result = []
        word = c.create_string_buffer(512)
        for token in top[np.argsort(scores[top])[::-1]]:
            size = self.piece(self.vocab,int(token),word,len(word),0,False)
            if size <= 0: continue
            try:
                s = word.raw[:size].decode()
            except UnicodeDecodeError:
                continue
            if allowed(text, s):
                result.append((s,float(weights[token]/total)))
            if len(result)==8: break
        return result

    def close(self):
        bind('free', None, P)(self.ctx)
        bind('model_free', None, P)(self.model)
        bind('backend_free', None)()

if __name__ == '__main__':
    import sys
    from functools import lru_cache
    from predict_ui import run
    print('Loading native Qwen Base...',flush=True)
    engine = Predictor()
    try:
        run(lru_cache(maxsize=128)(engine.predict), '--test' in sys.argv)
    finally:
        engine.close()
