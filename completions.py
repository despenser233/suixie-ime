"""Local phrase matching and bounded 2-token high-confidence continuation."""
import re
import time
import learning
from pathlib import Path
import json
from threading import Lock
from candidate_filter import allowed

SHORT_P1_MIN = 0.12
SHORT_P2_MIN = 0.15
SHORT_JOINT_MIN = 0.025
SHORT_STEP2_BUDGET_S = 0.085

FILE = Path(__file__).with_name('my_phrases.json')
CANDIDATES_FILE = Path(__file__).with_name('phrase_candidates.json')
_DEFAULT_FILE = FILE
_DEFAULT_CAND_FILE = CANDIDATES_FILE
AUTO_PHRASE_THRESHOLD = 3


def _personal_vocab_mod():
    import sys
    p = str(Path(__file__).resolve().parent / 'suixie-ime' / 'python')
    if p not in sys.path:
        sys.path.insert(0, p)
    from input_methods.suixie import personal_vocab
    return personal_vocab


def _use_unified():
    return FILE == _DEFAULT_FILE and CANDIDATES_FILE == _DEFAULT_CAND_FILE
_SENSITIVE_WORD = re.compile(r'^(?:token|password|secret|passcode|otp|cvv|cvc|pin|payment|checkout)$', re.I)
_SENSITIVE_ZH = re.compile(r'密码|验证|校验|银行|支付|账号|口令|密钥|转账|收款|医疗|身份证|信用卡|安全码|动态码')

def _load_json(path):
    try:
        data=json.loads(path.read_text(encoding='utf8'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):
        return {}

def _save_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)

_phrase_lock = Lock()

def learn_phrases(text,threshold=AUTO_PHRASE_THRESHOLD,include_zh=False,known_zh=None):
    # Concurrent commits must not race through the same temporary file.
    with _phrase_lock:
        return _learn_phrases(text,threshold,include_zh,known_zh)

def filter_phrase_words(text,include_zh=False,known_zh=None):
    words=re.findall(r'(?<![A-Za-z0-9_])[A-Za-z]{3,32}(?![A-Za-z0-9_])',text or '')
    words=[w for w in words if allowed('',w) and not _SENSITIVE_WORD.match(w)]
    if include_zh:
        s=(text or '').strip()
        if re.fullmatch(r'[\u4e00-\u9fff]{2,12}',s) and allowed('',s) and not _SENSITIVE_ZH.search(s):
            if known_zh is None or s not in known_zh:
                words.append(s)
    return words

def apply_phrases_to_store(store, words, threshold=AUTO_PHRASE_THRESHOLD):
    """Apply each filtered observation to one counter, including legacy overlaps."""
    book = store['phrases']
    pending = store['phrase_candidates']
    promoted = []
    for word in words:
        coded = store.get('user_words', {}).get(word) if store.get('version') == 2 else None
        if coded:
            _personal_vocab_mod().learn_coded_word(store, word, coded['codes'])
        elif word in book:
            book[word] += 1
        else:
            pending[word] = pending.get(word, 0) + 1
            if pending[word] >= threshold:
                book[word] = pending.pop(word)
                promoted.append(word)
    return promoted, bool(words)


def _learn_phrases(text,threshold,include_zh=False,known_zh=None):
    words=filter_phrase_words(text,include_zh=include_zh,known_zh=known_zh)
    if not words: return []
    if _use_unified():
        pv = _personal_vocab_mod()
        promoted = []
        def _up(store):
            prom, changed = apply_phrases_to_store(store, words, threshold=threshold)
            promoted.extend(prom)
            return changed
        pv.update(_up)
        return promoted
    book=phrases()
    cand={k:v for k,v in _load_json(CANDIDATES_FILE).items()
          if isinstance(k,str) and 2<=len(k)<=32 and isinstance(v,int) and v>0}
    book_dirty=False
    cand_dirty=False
    promoted=[]
    for w in words:
        if w in book:
            book[w]+=1
            book_dirty=True
        else:
            cand[w]=cand.get(w,0)+1
            cand_dirty=True
            if cand[w]>=threshold:
                book[w]=cand.pop(w)
                book_dirty=True
                promoted.append(w)
    if book_dirty: save(book)
    if cand_dirty: _save_json(CANDIDATES_FILE,cand)
    return promoted

def phrases():
    if _use_unified():
        try:
            data = _personal_vocab_mod().get_section('phrases')
            return {s: n for s, n in data.items() if isinstance(s, str) and 2 <= len(s) <= 64
                    and allowed('', s) and isinstance(n, int) and n >= 0}
        except (OSError, ValueError, AttributeError):
            return {}
    try:
        data=json.loads(FILE.read_text(encoding='utf8'))
        return {s:n for s,n in data.items() if isinstance(s,str) and 2<=len(s)<=64
                and allowed('',s) and isinstance(n,int) and n>=0}
    except (OSError,ValueError,AttributeError):
        return {}

def save(data):
    if _use_unified():
        _personal_vocab_mod().set_section('phrases', dict(data))
        return
    tmp=FILE.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(FILE)

def matches(text,book):
    found=[]
    for phrase,hits in book.items():
        for size in range(min(len(text),len(phrase)-1),1,-1):
            rest=phrase[size:]
            if text.endswith(phrase[:size]) and len(rest)<=24 and allowed(text,rest):
                found.append((size,hits,rest,phrase))
                break
    return sorted(found,key=lambda v:(-v[0],-v[1]))

def accepted(text,word):
    book=phrases()
    for _,_,tail,key in matches(text,book):
        if tail==word:
            book[key]+=1
            save(book)
            return

def _is_zh_token(s):
    return bool(s) and 1 <= len(s) <= 6 and all('\u4e00' <= ch <= '\u9fff' for ch in s)


def _strict_boundary_ok(engine, text, t1):
    """Ensure text + t1 appends exactly one token without BPE boundary re-tokenization."""
    tok_fn = getattr(engine, '_tokenize_text', None)
    base_ids = getattr(engine, 'ids', None)
    if tok_fn is None or not base_ids:
        return True
    ext_ids = tok_fn(text + t1, add_special=True)
    if not ext_ids:
        return False
    n = len(base_ids)
    return len(ext_ids) == n + 1 and list(ext_ids[:n]) == list(base_ids)


def complete(engine, text, opts, cancel, deadline=None):
    try:
        engine.adapter(learning.model_for(opts.get('model', 0)) if opts.get('lora') else None)
    except (OSError, RuntimeError):
        engine.adapter(None)
        print('个人模型加载失败，已恢复基础模型', file=__import__('sys').stderr, flush=True)
    count = opts.get('count', 5)
    result = {}
    if opts.get('personal'):
        for _, _, tail, _ in matches(text, phrases())[:2]:
            result[tail] = '常用'
    if len(result) >= count:
        return list(result.items())
    tokens = engine.predict(text)
    for word, p in tokens:
        result.setdefault(word, p)
    items = list(result.items())
    if (opts.get('short') and tokens and count >= 2
            and (cancel is None or not cancel.is_set())
            and (deadline is None or time.monotonic() < deadline)):
        t1, p1 = tokens[0]
        t1_pos = next((i for i, (w, _) in enumerate(items) if w == t1), None)
        if (t1_pos is not None and t1_pos < count - 1
                and isinstance(p1, (int, float)) and p1 >= SHORT_P1_MIN
                and _is_zh_token(t1) and _strict_boundary_ok(engine, text, t1)
                and (cancel is None or not cancel.is_set())
                and (deadline is None or time.monotonic() < deadline)):
            prev_cap = getattr(engine, 'capture_distribution', False)
            try:
                engine.capture_distribution = False
                more = engine.predict(text + t1)
            except (RuntimeError, ValueError, OSError):
                more = []
            finally:
                engine.capture_distribution = prev_cap
            if more and (cancel is None or not cancel.is_set()):
                t2, p2 = more[0]
                phrase = t1 + t2
                if (isinstance(p2, (int, float)) and p2 >= SHORT_P2_MIN
                        and (p1 * p2) >= SHORT_JOINT_MIN
                        and _is_zh_token(t2) and t2 != t1
                        and 2 <= len(phrase) <= 8
                        and phrase not in result
                        and allowed(text, phrase)):
                    items.insert(t1_pos + 1, (phrase, '短语'))
    return items
