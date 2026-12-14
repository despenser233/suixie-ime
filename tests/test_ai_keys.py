import sys,tempfile,queue
from pathlib import Path
import _paths
_paths.setup(sys.argv[1] if len(sys.argv) > 1 else None)
from input_methods.suixie import ime
tmp=tempfile.TemporaryDirectory()
ime.SETTINGS=Path(tmp.name)/'cfg'
ime.SETTINGS.write_text('{"learning":0,"probability":1}')
class Mock:
    def submit(self,text):
        q=queue.Queue()
        q.put([['一',.3],['二',.2],['三',.1],['四',.08],['五',.05]])
        return q
ime._worker=Mock()
s=ime.SuixieTextService(object())
s.handleRequest(dict(method='onActivate',isKeyboardOpen=True))
def press(k,ch='',shift=False,ctrl=False,up=True):
 st=[0]*256
 if shift:st[16]=128
 if ctrl:st[17]=128
 def run(m):
  return s.handleRequest(dict(method=m,keyCode=k,charCode=ord(ch) if ch else 0,repeatCount=1,scanCode=0,isExtended=False,keyStates=st))
 if not run('filterKeyDown')['return']:
  if up and run('filterKeyUp')['return']: run('onKeyUp')
  return None
 r=run('onKeyDown')
 if r.get('commitString'):s.handleRequest(dict(method='onCompositionTerminated',forced=False))
 if up and run('filterKeyUp')['return']: run('onKeyUp')
 return r.get('commitString')
def spell():
 for c in b'WJD':press(c)
spell()
assert press(32)=='我觉得'
for i,word in enumerate('一二三四五'):
 assert press(49+i)==word and len(s.words)==5
for k,ch,shift,out in [(188,',',0,'，'),(190,'.',0,'。'),(49,'!',1,'！'),(191,'?',1,'？'),(186,':',1,'：'),(186,';',0,'；'),(222,'"',1,'“'),(222,'"',1,'”'),(54,'6',0,'6'),(97,'1',0,'1')]:
 s.display(['甲','乙'])
 assert press(k,ch,shift)==out,(k,ch)
 if out in '，、：；':
  assert len(s.words)==5 and not s.pending and s.refresh_key is None
 else:
  assert not s.words and not s.pending and s.refresh_key is None
spell()
assert press(188,',')=='我觉得，' and len(s.words)==5
spell()
assert press(32,up=False)=='我觉得'
assert press(190,'.')=='。' and not s.words and not s.pending
assert not press(51,'3')
assert press(190,'.')=='.'
assert not press(49,'1',ctrl=True)
s.options['count']=8
s.display([['一',.3],['二',.2],['三',.1],['四',.08],['五',.06],['六',.05],['七',.04],['八',.03]])
assert len(s.words)==8 and press(56,'8')=='八'
press(ord('W'))
assert len(s.words)==8
assert press(27) is None
s.options['count']=3
press(ord('W'))
assert len(s.words)==3
assert press(27) is None
s.clear()
spell()
assert press(32)=='我觉得'
assert press(188,',')=='，'
assert s.context=='我觉得，'
press(8)
assert s.context=='我觉得'
s.last_commit-=20
spell()
assert press(32)=='我觉得'
assert s.context=='我觉得我觉得'
assert press(13) is None
assert s.context==''
for c in b'ZAI': press(c)
assert press(65,'A',shift=True)=='在' and s.eng_mode and s.code=='A'
assert press(73,'I',shift=True) is None and s.code=='AI'
assert press(32)=='AI' and s.context=='在AI'
s.display(['甲','乙'])
assert press(17,ctrl=True,up=False) is None
assert press(65,'a',ctrl=True,up=True) is None
assert not s.showCandidates and not s.words
s.display(['甲','乙'])
def enter_request(method):
 return s.handleRequest(dict(method=method,keyCode=13,charCode=13,repeatCount=1,
     scanCode=0,isExtended=False,keyStates=[0]*256))
assert enter_request('filterKeyDown')['return']
reply=enter_request('onKeyDown')
assert reply['return'] is False and reply['showCandidates'] is False
assert not reply.get('commitString') and not s.words and not s.showCandidates
assert not enter_request('filterKeyUp')['return']
assert not enter_request('filterKeyDown')['return']
spell()
assert press(13,up=False)=='wjd'
spell()
assert press(32,up=False)=='我觉得'
assert press(13,up=False) is None
assert not s.pending and not s.showCandidates
s.display(['甲','乙'])
assert press(13,shift=True,up=False) is None and not s.showCandidates
s.display(['甲','乙'])
assert press(27) is None and not s.showCandidates
print('PASS 1-5, next predictions, symbols, numpad, decimals, late replies and shortcut')
s.onDeactivate()
