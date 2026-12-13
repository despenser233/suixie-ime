import sys,tempfile,queue
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()))
from input_methods.suixie import ime
tmp=tempfile.TemporaryDirectory()
ime.SETTINGS=Path(tmp.name)/'cfg'
ime.SETTINGS.write_text('{"learning":0,"probability":1}')
class Mock:
    def submit(self,text):
        q=queue.Queue()
        q.put(dict(words=[['是',.3]],initials={'w':[['我们',.30],['我要',.20],['问题',.10]]}))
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
def initial():
 press(87)
 assert s.initial_menu and s.words[:3]==['我们','我要','问题'] and '我' in s.words,(s.code,s.words)
initial()
assert press(50)=='我要'
initial()
assert press(32)=='我们'
initial()
press(40)
assert press(9)=='我要'
initial()
press(79)
assert not s.initial_menu and '我' in s.words
press(8)
assert s.initial_menu
press(74)
press(68)
assert press(32)=='我觉得'
initial()
press(40)
assert press(188,',')=='我要，'
press(87)
assert not s.initial_menu
s.clear()
def mixed():
 press(68)
 press(69)
 assert s.rime_page[0]=='的'
 s.display(s.mixed_candidates([['的时候',.01],['的',.002],['的状态',.00001]],True))
 assert s.words[:3]==['的','的时候',s.rime_page[1]]
 assert '的状态' not in s.words
mixed()
assert press(50)=='的时候'
mixed()
expected=s.words[2]
assert press(51)==expected
mixed()
assert press(188,',')=='的，'
s.onDeactivate()
print('PASS initial selection, Tab, punctuation, full spelling, backspace, wjd, no context')
