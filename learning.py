from pathlib import Path
import re
import private_store,associations,completions
from candidate_filter import allowed
ROOT=Path(__file__).resolve().parent
import sys
sys.path.append(str(ROOT/'suixie-ime'/'python'))
from input_methods.suixie import habits, en_dict, personal_vocab
DATA=ROOT/'learning_samples.txt'
LEGACY_DATA=ROOT/'learning_samples.dpapi'
MODEL=ROOT/'personal.gguf'

def model_for(model_idx=0):
    return MODEL.with_name('personal-2b.gguf') if model_idx==2 else MODEL

def clean(text):
    out=[]
    for s in text.splitlines():
        s=s.strip()
        if re.search(r'(?:\d[ -]?){5}|(?:验证码|校验码|安全码|支付|PIN|OTP|CVC|2FA|口令|动态码)|(?<!\d)\d{4}(?!\d)|@|://|密码|口令|密钥|验证码|支付|银行卡|信用卡|身份证|转账|收款|动态码|token|password|secret|passcode|otp|cvv|payment|checkout|api[_ -]?key|[a-z0-9_-]{24}',s,re.I): continue
        if not allowed('',s) or not re.search(r'[a-zA-Z\u3400-\u9fff]',s): continue
        while len(s)>160:
            cut=max((s.rfind(c,75,155) for c in '。！？；，,.!? '),default=-1)+1 or 150
            out.append(s[:cut])
            s=s[cut:].strip()
        if len(s)>=5: out.append(s)
    return list(dict.fromkeys(out))[-1000:]

def read():
    if DATA.exists():
        try:
            return DATA.read_text(encoding='utf-8-sig')
        except OSError:
            return ''
    if DATA==ROOT/'learning_samples.txt' and LEGACY_DATA.exists():
        return private_store.read(LEGACY_DATA)
    return ''

def _write_locked(text):
    content=''.join(s+'\n' for s in clean(text))
    tmp=DATA.with_name(DATA.name+'.tmp')
    tmp.write_text(content,encoding='utf8')
    tmp.replace(DATA)
    if DATA==ROOT/'learning_samples.txt' and LEGACY_DATA.exists():
        LEGACY_DATA.unlink(missing_ok=True)
    return content

def capture(text):
    lines=clean(text)
    if not lines: return '没有合适样本，请检查长度或敏感信息'
    with personal_vocab._cross_process_lock(DATA):
        old=clean(read())
        new=[s for s in lines if s not in old]
        if not new: return '已有相同样本'
        content=_write_locked('\n'.join(old+new))
    if DATA==ROOT/'learning_samples.txt':
        en_dict.promote_from_text(content,min_hits=2)
    return f'已收录 {len(new)} 条样本'

def save(text):
    with personal_vocab._cross_process_lock(DATA):
        content=_write_locked(text)
    if DATA==ROOT/'learning_samples.txt':
        en_dict.promote_from_text(content,min_hits=2)

def remember(ids):
    private_store.write(HISTORY,'\n'.join(sorted(ids)))

import hashlib
import time
INBOX=ROOT/'已提交正文'
HISTORY=ROOT/'trained_samples.dpapi'
THRESHOLD=1000

def fingerprints():
    return {hashlib.sha256(s.encode()).hexdigest() for s in clean(read())}

def pending():
    old=set(private_store.read(HISTORY).splitlines())
    return sum(len(s) for s in clean(read()) if hashlib.sha256(s.encode()).hexdigest() not in old)

def variety():
    return len(clean(read()))

class Inbox:
    """Explicit submission from cooperating apps. Never scan general documents."""
    def __init__(self):
        self.since=time.time_ns()
        self.seen={}
        self.stable={}

    def poll(self):
        if not INBOX.exists():
            INBOX.mkdir()
        if INBOX.resolve()!=INBOX: return
        for f in INBOX.glob('*.final.txt'):
            try:
                st=f.lstat()
                key=(st.st_mtime_ns,st.st_size)
                if max(st.st_ctime_ns,st.st_mtime_ns)<self.since or self.seen.get(f)==key: continue
                if st.st_file_attributes & 0x400 or st.st_nlink!=1 or not f.is_file() or not 0<st.st_size<=256000: continue
                if self.stable.get(f)!=key:
                    self.stable[f]=key
                    continue
                text=f.read_text(encoding='utf-8-sig')
                if f.stat().st_mtime_ns!=key[0]: continue
                result=capture(text)
                self.seen[f]=key
                return result
            except (FileNotFoundError,PermissionError,UnicodeError):
                continue

LINK=ROOT/'learning_document.dpapi'

def linked():
    return private_store.read(LINK)

def link(path):
    if not path:
        LINK.unlink(missing_ok=True)
        return
    document(path)
    private_store.write(LINK,str(path))

def document(path):
    if path.suffix.lower() not in ('.txt','.md') or path.resolve()!=path or path==DATA:
        raise ValueError('unsupported document')
    if str(path).startswith(chr(92)*2) or path.stat().st_size>1000000:
        raise ValueError('unsupported location or size')
    return set(hashlib.sha256(line.encode()).digest() for line in path.read_text(encoding='utf-8-sig').splitlines())

class SavedDocument:
    def __init__(self):
        self.path=Path(linked())
        self.previous=document(self.path)
        self.stamp=self.path.stat().st_mtime_ns
        self.waiting=None

    def poll(self):
        path=self.path
        stamp=path.stat().st_mtime_ns
        if stamp==self.stamp: return
        if self.waiting!=stamp:
            self.waiting=stamp
            return
        current=document(path)
        text=path.read_text(encoding='utf-8-sig')
        if path.stat().st_mtime_ns!=stamp: return
        delta=[s for s in text.splitlines() if hashlib.sha256(s.encode()).digest() not in self.previous]
        result=capture('\n'.join(delta)) if delta else None
        self.stamp,self.previous=stamp,current
        return result
