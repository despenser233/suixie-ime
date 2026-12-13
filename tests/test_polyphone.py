"""Regression checks against the installed model and Rime dictionary."""
import _paths
_paths.setup()
from native_predict import Predictor
from initial_index import InitialIndex

def test_readings():
    engine=Predictor()
    try:
        index=InitialIndex(engine)
        codes=set(index.full)
        ids={word:t for t,word in index.words.items()}
        for word in ['的一个','的一段','的一句话','的一些','的意思','的意思是']:
            if word not in ids: continue
            spellings=[code for code,t in codes if t==ids[word]]
            assert spellings and all(s.startswith('de') for s in spellings),word
        assert ('deyige',ids['的一个']) in codes
        for word,code in [('第一','diyi'),('目的','mudi'),('的确','dique')]:
            assert (code,ids[word]) in codes
        engine.capture_distribution=True
        engine.predict('我现在输入')
        for key in ['diyi','deyi','di','wjd']:
            words=[w for w,_ in index.spelling(key,*engine.distribution,8)]
            print(key,words)
            if key=='diyi':
                assert '第一' in words and not any(w.startswith('的') for w in words)
            if key=='deyi': assert '的一个' in words
    finally:
        engine.close()

if __name__=='__main__': test_readings()
