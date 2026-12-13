import os,sys,json,time
from pathlib import Path
base=Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()
sys.path.insert(0,str(base))
from serviceManager import TextServiceManager
manager=TextServiceManager()
manager.load(str(base))
s=manager.createService(object(),json.loads((base/'input_methods/suixie/ime.json').read_text(encoding='utf8'))['guid'])
assert s
import tempfile
from input_methods.suixie import habits
tmp=tempfile.TemporaryDirectory()
habits.FILE=Path(tmp.name)/'counts.dpapi'
ui=s.handleRequest(dict(method='onActivate',isKeyboardOpen=True))
assert s.predict.ready.wait(15)
def run(method,key):
 return s.handleRequest(dict(method=method,keyCode=key,charCode=key,repeatCount=1,scanCode=0,isExtended=False,keyStates=[0]*256))
def down(k):
 if run('filterKeyDown',k)['return']: return run('onKeyDown',k)
def up(k):
 if run('filterKeyUp',k)['return']: return run('onKeyUp',k)
def typecode(code):
 for key in code.upper().encode():
  assert down(key)['return']
  up(key)
def commit(k):
 reply=down(k)
 assert not reply['showCandidates']
 s.handleRequest(dict(method='onCompositionTerminated',forced=False))
 result=up(k)
 assert result['showCandidates'] and 'AI' in result['candidateList'][0],result
 return reply['commitString']
for code in ['wjd','wojd','wjued','wojuede']:
 typecode(code)
 assert s.words[0]=='我觉得'
 assert commit(32)=='我觉得'
 print(code,s.words[:2])
 assert down(40)['candidateCursor']==1
 expected=s.words[1]
 assert commit(9)==expected
 assert not down(8)
 assert up(8)['showCandidates']==False and not s.words
typecode('nh')
down(49)
typecode('w')
assert not up(49) and s.code=='w'
down(27)
typecode('srf')
assert commit(49)=='输入法'
expected=s.words[1]
assert commit(50)==expected
typecode('rgzn')
assert commit(32)=='人工智能'
s.handleRequest(dict(method='onCompositionTerminated',forced=True))
assert not s.words and not s.context
print('PASS')

if s.options.get('learning'): assert dict(habits.ranked()).get('我觉得')==4
