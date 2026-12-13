"""Rank Chinese pinyin and English prefixes using the same next-token distribution."""
import ctypes
from bisect import bisect_left
from itertools import product,islice
from pathlib import Path
import re
import numpy as np

def fallback_readings(word, readings):
    """Use a known phrase's reading for 的, otherwise treat it as the particle."""
    choices=[]
    for i,char in enumerate(word):
        if char!='的':
            choices.append([r[0] for r in readings.get(char,())])
            continue
        # Prefer the longest dictionary phrase containing this occurrence.
        matches=( (readings[word[start:start+size]],i-start)
                  for size in range(len(word)-1,1,-1)
                  for start in range(max(0,i-size+1),min(i,len(word)-size)+1)
                  if word[start:start+size] in readings )
        variants,offset=next(matches,([('de',)],0))
        choices.append(list(dict.fromkeys(r[offset] for r in variants)))
    return islice(product(*choices),32)

class InitialIndex:
    def __init__(self,engine):
        dictionary=Path(__file__).parent/'suixie-ime/python/input_methods/suixie/rime_core/data/pinyin_simp.dict.yaml'
        readings={}
        with dictionary.open(encoding='utf8') as f:
            for line in f:
                key,_,code=line.partition('\t')
                if len(key)>4: continue
                if code and 'a'<=code[0]<='z':
                    syllables=tuple(code.split('\t',1)[0].split())
                    if len(syllables)==len(key):
                        readings.setdefault(key,[]).append(syllables)
        groups={}
        full=set()
        abbreviated=set()
        self.syllables={p[0] for w,rs in readings.items() if len(w)==1 for p in rs}
        self.words={}
        buf=ctypes.create_string_buffer(512)
        for t in range(engine.n):
            n=engine.piece(engine.vocab,t,buf,len(buf),0,False)
            if not 1<=n<=len(buf): continue
            try: word=buf.raw[:n].decode()
            except UnicodeDecodeError: continue
            if re.fullmatch(r' ?[A-Za-z]+',word):
                # Match without the tokenizer's space, but commit the actual piece.
                key=word.lstrip().lower()
                groups.setdefault(key[0],set()).add(t)
                full.add((key,t))
                self.words[t]=word
                continue
            if not re.fullmatch('[一-龥]+',word): continue
            variants=readings.get(word)
            if not variants:
                # Bound combinations for rare pieces containing several polyphones.
                variants=fallback_readings(word,readings)
            for syllables in variants:
                groups.setdefault(syllables[0][0],set()).add(t)
                full.add((''.join(syllables),t))
                abbreviated.add((''.join(s[0] for s in syllables),t))
                self.words[t]=word
        self.full=sorted(full)
        self.abbreviated=sorted(abbreviated)
        self.groups={k:np.array(sorted(v),dtype=np.int32) for k,v in groups.items()}
        self.readings=readings
        self._phrase_codes={}

    def phrase_matches(self,phrase,code,mode=2):
        if not phrase or not all('\u4e00'<=c<='\u9fff' for c in phrase):
            return False
        cached=self._phrase_codes.get(phrase)
        if cached is None:
            variants=self.readings.get(phrase) or list(fallback_readings(phrase,self.readings))
            full=tuple(''.join(s) for s in variants)
            abbr=tuple(''.join(p[0] for p in s) for s in variants)
            cached=(full,abbr)
            self._phrase_codes[phrase]=cached
        full,abbr=cached
        if any(f.startswith(code) for f in full):
            return True
        if mode and code not in self.syllables and (mode==2 or not set(code)&set('aeiouv')):
            return any(a.startswith(code) for a in abbr)
        return False

    def spelling(self,code,weights,total,count,mode=2):
        if code in self.groups:
            return self._best(self.groups[code],weights,total,count)
        if not re.fullmatch('[a-z]{2,96}',code): return []
        def matches(entries):
            lo=bisect_left(entries,(code,))
            hi=bisect_left(entries,(code+'{',))
            return {t for _,t in entries[lo:hi]}
        ids=matches(self.full)
        if mode and code not in self.syllables and (mode==2 or not set(code)&set('aeiouv')):
            ids.update(matches(self.abbreviated))
        return self._best(np.fromiter(ids,dtype=np.int32),weights,total,count)

    def _best(self,ids,weights,total,count):
        if not len(ids): return []
        probs=weights[ids]
        # At most two pieces per visible spelling (with or without a space).
        limit=min(len(ids),2*count)
        best=np.argpartition(probs,-limit)[-limit:]
        result=[]
        seen=set()
        for i in best[np.argsort(probs[best])[::-1]]:
            word=self.words[ids[i]]
            key=word.lstrip()
            if key in seen or probs[i]<=0: continue
            seen.add(key)
            result.append((word,float(probs[i]/total)))
            if len(result)==count: break
        return result

    def rank(self,weights,total,count):
        result={}
        for k,ids in self.groups.items():
            result[k]=self._best(ids,weights,total,count)
        return result
