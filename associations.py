"""Bounded counts of public prefix / public completion IDs. No event log."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,time,ctypes
import private_store
FILE=Path(__file__).with_name('associations.dpapi')

@lru_cache(None)
def prefixes():
    starts='我觉得 我认为 我想 我发现 我最近发现 我想知道 我感觉 我还是觉得 有没有 能不能 可不可以 我们可以 你觉得 这个 那个 其实 目前 如果 所以'.split()
    mids=['','这个','那个','现在','还是','可以','有没有','能不能','应该','是不是','可能','应该可以','可以再','还可以','有没有办法']
    ends=['','方案','功能','问题','方法','模型','输入法','工具','软件','产品','系统','设计','实现','尝试','优化','考虑','使用','办法']
    base={a+b+d for a in starts for b in mids for d in ends if len(a+b+d)<=16}

    return base | {p+tail for p in base for tail in ('还可以','还可以再','能不能','有没有办法','是不是可以','应该可以','可以再') if len(p+tail)<=16}

def ident(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]

def counts():
    return json.loads(private_store.read(FILE) or '{}')

def ranked():
    data=counts()
    if not data: return []
    from learning import habits
    keys={k for pair in data for k in pair.split('.')}
    names={v:w for w,v in habits.vocabulary().items() if v in keys}
    names.update({ident(w):w for w in prefixes() if ident(w) in keys})
    rows=[]
    for pair,n in data.items():
        a,b=pair.split('.')
        if a in names and b in names: rows.append((names[a],names[b],n))
    return sorted(rows,key=lambda r:-r[2])

class Matcher:
    def __init__(self):
        self.previous=''
        self.last=0
        self.window=None
    def update(self,text,opts):
        import learning
        now=time.monotonic()
        window=ctypes.windll.user32.GetForegroundWindow()
        prev=self.previous if now-self.last<8 and window==self.window else ''
        self.window,self.last=window,now
        self.previous=''
        if not all(opts.get(k) for k in ('learning','associations','ai')): return None
        self.previous=text
        vocab=learning.habits.vocabulary()
        data=counts()
        def suffixes(s):
            for i in range(min(16,len(s)),1,-1):
                p=s[-i:]
                if p in prefixes() or p in vocab: yield ident(p)
        if prev and text.startswith(prev):
            word=text[len(prev):]
            key=vocab.get(word)
            a=next(suffixes(prev),None)
            if a and key and 2<=len(word)<=8 and learning.clean(word.ljust(5,'。')):
                pair=a+'.'+key
                if pair in data or len(data)<2000:
                    data[pair]=min(1000000,data.get(pair,0)+1)
                    private_store.write(FILE,json.dumps(data))
        for a in suffixes(text):
            hits=[(n,k[25:]) for k,n in data.items() if n>=2 and k.startswith(a+'.')]
            if hits:
                target=max(hits)[1]
                return next((w for w,v in vocab.items() if v==target),None)
