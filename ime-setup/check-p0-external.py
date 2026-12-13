import sys, tempfile, queue, json, time, threading
from pathlib import Path
sys.path[:0]=[str(Path.cwd()/'suixie-ime/python'),str(Path.cwd())]
from input_methods.suixie import ime,habits,rerank
import preferences
class Timeout(ime.Bridge):
 def __init__(self):
  self.ready=threading.Event()
  self.ready.set()
  self.queries=[]
 def submit(self,payload):
  q=queue.Queue()
  if isinstance(payload,dict) and 'spelling' in payload:self.queries.append(q)
  else:q.put([])
  return q
with tempfile.TemporaryDirectory() as tmp:
 habits.FILE=Path(tmp)/'freq'
 ime.SETTINGS=Path(tmp)/'cfg'
 ime.SETTINGS.write_text(json.dumps(dict(learning=1,sentences=0,ai=1,rerank=1)))
 ime._worker=b=Timeout()
 s=ime.SuixieTextService(object())
 s.handleRequest(dict(method='onActivate',isKeyboardOpen=True))
 def press(k):
  def req(m):
   return s.handleRequest(dict(method=m,keyCode=k,charCode=0,repeatCount=1,scanCode=0,isExtended=False,keyStates=[0]*256))
  if req('filterKeyDown')['return']:req('onKeyDown')
  if req('filterKeyUp')['return']:req('onKeyUp')
 t=time.perf_counter()
 for k in b'WJD':press(k)
 print('timeout calls/time ms',len(b.queries),round((time.perf_counter()-t)*1000,1),s.words[:1])
 for q in b.queries:q.put([['迟到',1.0]])
 assert s.words[0]=='我觉得'
 press(32)
 print('before',len(s.memory.entries))
 press(13)
 print('after',len(s.memory.entries))
 print('off de',rerank.rerank([['Dear',0.001]],['的','得','地'],'de',True))
 print('rerank setting',preferences.clean({'rerank':0}).get('rerank'))
 s.onDeactivate()
 time.sleep(.6)
