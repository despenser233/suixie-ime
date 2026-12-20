"""Rank Chinese pinyin and English prefixes using the same next-token distribution."""
import ctypes
from bisect import bisect_left
import hashlib
from itertools import product,islice
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import numpy as np

CACHE_VERSION=2
CACHE_MAX_FILE_BYTES=64*1024*1024
CACHE_MAX_JSON_BYTES=48*1024*1024
_DIGRAPH_INITIALS=frozenset(('zh','ch','sh'))


def _cache_dir():
    env_dir=os.environ.get('SUIXIE_CACHE_DIR')
    if env_dir:
        return Path(env_dir)
    local_app=os.environ.get('LOCALAPPDATA')
    return (Path(local_app) if local_app else Path(tempfile.gettempdir()))/'SuixieIME'/'cache'


def _cache_fingerprint(engine,dictionary):
    model_path=getattr(engine,'model_path',None)
    if not model_path:
        return None
    try:
        mp=Path(model_path).resolve()
        dp=Path(dictionary).resolve()
        mst=mp.stat()
        dst=dp.stat()
    except OSError:
        return None
    return {
        'v':CACHE_VERSION,
        'model_path':str(mp),
        'model_name':mp.name,
        'model_size':mst.st_size,
        'model_mtime_ns':mst.st_mtime_ns,
        'dict_path':str(dp),
        'dict_size':dst.st_size,
        'dict_mtime_ns':dst.st_mtime_ns,
        'vocab_n':int(engine.n),
    }


def _cache_file_for(meta):
    key=json.dumps([meta['v'],meta['model_path'],meta['dict_path']],ensure_ascii=False,separators=(',',':'))
    digest=hashlib.sha256(key.encode('utf8')).hexdigest()[:16]
    return _cache_dir()/f'initial_index_v{CACHE_VERSION}_{digest}.npz'


def _readings_db_for(meta):
    key=json.dumps([meta['v'],meta['dict_path'],meta['dict_size'],meta['dict_mtime_ns']],ensure_ascii=False,separators=(',',':'))
    digest=hashlib.sha256(key.encode('utf8')).hexdigest()[:16]
    return _cache_dir()/f'readings_v{CACHE_VERSION}_{digest}.sqlite'


class _LazyReadings:
    """Single-char readings in RAM + on-demand SQLite lookup for multi-char phrases."""

    def __init__(self,single_chars,db_path):
        self._mem=dict(single_chars)
        self._missing=set()
        self._db_path=Path(db_path)
        self._conn=None

    def _ensure_conn(self):
        if self._conn is None and self._db_path.exists():
            try:
                uri=f'file:{self._db_path.as_posix()}?mode=ro'
                self._conn=sqlite3.connect(uri,uri=True,check_same_thread=False)
            except sqlite3.Error:
                self._conn=None
        return self._conn

    def get(self,key,default=None):
        val=self._mem.get(key)
        if val is not None:
            return val
        if not key or len(key)==1 or key in self._missing:
            return default
        conn=self._ensure_conn()
        if conn is None:
            return default
        try:
            row=conn.execute('SELECT val FROM readings WHERE word=?',(key,)).fetchone()
        except sqlite3.Error:
            return default
        if row is None:
            self._missing.add(key)
            return default
        parsed=[tuple(part.split(' ')) for part in row[0].split('|')]
        self._mem[key]=parsed
        return parsed

    def __contains__(self,key):
        return self.get(key) is not None

    def __getitem__(self,key):
        val=self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn=None

    def __del__(self):
        self.close()


def _save_readings_db(db_path,meta,readings):
    if _verify_readings_db(db_path,meta):
        return True
    tmp_path=None
    try:
        db_path.parent.mkdir(parents=True,exist_ok=True)
        tmp_path=db_path.parent/f'.{db_path.name}.{os.getpid()}.{threading.get_ident()}.tmp'
        conn=sqlite3.connect(str(tmp_path))
        try:
            conn.execute('PRAGMA synchronous=OFF')
            conn.execute('PRAGMA journal_mode=OFF')
            conn.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, val TEXT NOT NULL)')
            conn.execute('CREATE TABLE readings (word TEXT PRIMARY KEY, val TEXT NOT NULL) WITHOUT ROWID')
            sig=f"{meta['v']}:{meta['dict_size']}:{meta['dict_mtime_ns']}"
            conn.execute('INSERT INTO meta(key,val) VALUES ("sig",?)',(sig,))
            rows=((w,'|'.join(' '.join(s) for s in vs)) for w,vs in readings.items() if len(w)>1)
            conn.executemany('INSERT INTO readings(word,val) VALUES (?,?)',rows)
            conn.commit()
        finally:
            conn.close()
        os.replace(tmp_path,db_path)
        tmp_path=None
        return True
    except (OSError,sqlite3.Error):
        return False
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _verify_readings_db(db_path,meta):
    if not db_path.exists():
        return False
    conn=None
    try:
        uri=f'file:{db_path.as_posix()}?mode=ro'
        conn=sqlite3.connect(uri,uri=True)
        row=conn.execute('SELECT val FROM meta WHERE key="sig"').fetchone()
        expected=f"{meta['v']}:{meta['dict_size']}:{meta['dict_mtime_ns']}"
        return bool(row and row[0]==expected)
    except sqlite3.Error:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _is_sorted_pairs(pairs):
    prev=None
    for item in pairs:
        if prev is not None and item<prev:
            return False
        prev=item
    return True


def _load_index_cache(cache_path,db_path,expected_meta):
    try:
        if not _verify_readings_db(db_path,expected_meta):
            return None
        st=cache_path.stat()
        if st.st_size<=0 or st.st_size>CACHE_MAX_FILE_BYTES:
            return None
        with np.load(cache_path,allow_pickle=False) as npz:
            if 'meta_json' not in npz.files:
                return None
            raw_arr=npz['meta_json']
            if raw_arr.ndim!=1 or raw_arr.dtype!=np.uint8 or raw_arr.size<=0 or raw_arr.size>CACHE_MAX_JSON_BYTES:
                return None
            payload=json.loads(raw_arr.tobytes().decode('utf8'))
            if not isinstance(payload,dict) or payload.get('meta')!=expected_meta:
                return None
            vocab_n=expected_meta['vocab_n']
            raw_syllables=payload.get('syllables')
            raw_words=payload.get('words')
            raw_full=payload.get('full')
            raw_abbr=payload.get('abbreviated')
            raw_single=payload.get('single_readings')
            if not (isinstance(raw_syllables,list) and isinstance(raw_words,list)
                    and isinstance(raw_full,list) and isinstance(raw_abbr,list)
                    and isinstance(raw_single,dict)):
                return None
            syllables=set()
            for s in raw_syllables:
                if not isinstance(s,str) or not s:
                    return None
                syllables.add(s)
            words={}
            for pair in raw_words:
                if not isinstance(pair,list) or len(pair)!=2:
                    return None
                tid,w=pair
                if not (isinstance(tid,int) and not isinstance(tid,bool) and 0<=tid<vocab_n and isinstance(w,str) and w):
                    return None
                words[tid]=w
            full=[]
            for pair in raw_full:
                if not isinstance(pair,list) or len(pair)!=2:
                    return None
                code,tid=pair
                if not (isinstance(code,str) and code and isinstance(tid,int) and not isinstance(tid,bool) and tid in words):
                    return None
                full.append((code,tid))
            if not _is_sorted_pairs(full):
                return None
            abbreviated=[]
            for pair in raw_abbr:
                if not isinstance(pair,list) or len(pair)!=2:
                    return None
                code,tid=pair
                if not (isinstance(code,str) and code and isinstance(tid,int) and not isinstance(tid,bool) and tid in words):
                    return None
                abbreviated.append((code,tid))
            if not _is_sorted_pairs(abbreviated):
                return None
            groups={}
            for name in npz.files:
                if not name.startswith('group_'):
                    continue
                letter=name[6:]
                if len(letter)!=1 or not ('a'<=letter<='z'):
                    return None
                arr=npz[name]
                if arr.ndim!=1 or arr.dtype!=np.int32 or arr.size==0:
                    return None
                if arr.size>1 and bool(np.any(arr[1:]<arr[:-1])):
                    return None
                if int(arr[0])<0 or int(arr[-1])>=vocab_n:
                    return None
                if not all(t in words for t in arr.tolist()):
                    return None
                groups[letter]=arr.copy()
            single_readings={}
            for word_key,variants in raw_single.items():
                if not isinstance(word_key,str) or len(word_key)!=1 or not isinstance(variants,list) or not variants:
                    return None
                parsed=[]
                for v in variants:
                    if not isinstance(v,str) or not v:
                        return None
                    parsed.append((v,))
                single_readings[word_key]=parsed
            return syllables,words,full,abbreviated,groups,_LazyReadings(single_readings,db_path)
    except (OSError,ValueError,UnicodeDecodeError,KeyError,TypeError,sqlite3.Error):
        return None


def _save_index_cache(cache_path,db_path,meta,syllables,words,full,abbreviated,groups,readings):
    if not _save_readings_db(db_path,meta,readings):
        return
    tmp_path=None
    try:
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        single_readings={k:[v[0] for v in vs] for k,vs in readings.items() if len(k)==1}
        payload={
            'meta':meta,
            'syllables':sorted(syllables),
            'words':[[tid,w] for tid,w in words.items()],
            'full':[[code,tid] for code,tid in full],
            'abbreviated':[[code,tid] for code,tid in abbreviated],
            'single_readings':single_readings,
        }
        raw_bytes=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode('utf8')
        arrays={'meta_json':np.frombuffer(raw_bytes,dtype=np.uint8)}
        for k,arr in groups.items():
            arrays[f'group_{k}']=np.asarray(arr,dtype=np.int32)
        tmp_path=cache_path.parent/f'.{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp_path,'wb') as fh:
            np.savez(fh,**arrays)
        os.replace(tmp_path,cache_path)
        tmp_path=None
    except OSError:
        pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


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
    def __init__(self,engine,dictionary=None):
        dictionary=Path(dictionary) if dictionary is not None else (
            Path(__file__).parent/'suixie-ime/python/input_methods/suixie/rime_core/data/pinyin_simp.dict.yaml'
        )
        self._phrase_codes={}
        self.loaded_from_cache=False
        meta=_cache_fingerprint(engine,dictionary)
        cache_path=_cache_file_for(meta) if meta is not None else None
        db_path=_readings_db_for(meta) if meta is not None else None
        if cache_path is not None and db_path is not None:
            cached=_load_index_cache(cache_path,db_path,meta)
            if cached is not None:
                self.syllables,self.words,self.full,self.abbreviated,self.groups,self.readings=cached
                self.loaded_from_cache=True
                return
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
        if cache_path is not None and db_path is not None and meta is not None:
            _save_index_cache(cache_path,db_path,meta,self.syllables,self.words,self.full,self.abbreviated,self.groups,self.readings)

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
            if code in _DIGRAPH_INITIALS:
                return any(a==code for a in abbr)
            return any(a.startswith(code) for a in abbr)
        return False

    def spelling(self,code,weights,total,count,mode=2):
        if code in self.groups:
            return self._best(self.groups[code],weights,total,count)
        if not re.fullmatch('[a-z]{2,96}',code): return []
        def matches(entries,exact=False):
            lo=bisect_left(entries,(code,))
            if exact:
                res=set()
                while lo<len(entries) and entries[lo][0]==code:
                    res.add(entries[lo][1])
                    lo+=1
                return res
            hi=bisect_left(entries,(code+'{',))
            return {t for _,t in entries[lo:hi]}
        ids=matches(self.full)
        if mode and code not in self.syllables and (mode==2 or not set(code)&set('aeiouv')):
            ids.update(matches(self.abbreviated,exact=(code in _DIGRAPH_INITIALS)))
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
