import sys,tempfile,queue
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()))
from input_methods.suixie import ime
tmp=tempfile.TemporaryDirectory()
ime.SETTINGS=Path(tmp.name)/'cfg'
ime.SETTINGS.write_text('{"learning":0,"probability":1}')
import time
bridge=ime.Bridge()
assert bridge.ready.wait(30)
ime._worker=bridge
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

def reset():
 s.clear()
 s.context='下一步'
 s.last_commit=time.monotonic()
 s.initials=initials
def spell(code):
 for k in code.upper().encode():press(k)
for key in ['ceyx','ceyix','ceyxia','ceyixia','ceyan']:
 s.clear()
 spell(key)
 expected='测验' if key=='ceyan' else '测一下'
 print(key,s.code,s.words)
 assert s.words[0]==expected
 s.predict=None
 assert press(32)==expected
 s.predict=bridge
for key in ['w','wo','wjd','de','pyth']:
 s.clear()
 start=time.perf_counter()
 spell(key)
 print('opening',key,s.words,round(1000*(time.perf_counter()-start),2),'ms')
 assert not s.context
 if key in ('w','pyth'): assert s.initial_menu
 else: assert s.initial_menu or s.words==s.rime_page[:len(s.words)]
 if key in ('wo','de','wjd'):
  assert s.words[0]=={'wo':'我','de':'的','wjd':'我觉得'}[key]
s.clear()
s.options['ai']=0
spell('w')
assert not s.initial_menu
s.clear()
s.options['ai']=1
s.context='过期前文'
s.last_commit=time.monotonic()-(ime.CONTEXT_TIMEOUT+2)
spell('wjd')
assert s.words[0]=='我觉得'
s.clear()
s.context='我现在输入正常输入法'
s.last_commit=time.monotonic()
s.initials=bridge.submit(dict(context=s.context)).get(timeout=5)['initials']
spell('de')
print('de',s.words,s.native_indices)
assert s.words[0]=='的' and s.words.count('的')==1
s.predict=None
assert press(32)=='的'
s.predict=bridge
for context,code in [('我平时使用的编程语言是','pyth'),('Hello,','wor'),('这个项目使用','git')]:
 s.clear()
 s.context=context
 s.last_commit=time.monotonic()
 reply=bridge.submit(dict(context=context)).get(timeout=5)
 s.initials=reply['initials']
 spell(code)
 print(code,s.code,s.words)
 assert s.initial_menu and all(w.lstrip().lower().startswith(code) for w in s.words)
 assert len(set(w.lstrip() for w in s.words))==len(s.words)
 if code=='pyth': assert any(w.lstrip()=='Python' for w in s.words)
 target=s.words[0]
 s.predict=None
 assert press(32)==target
 s.predict=bridge
reply=bridge.submit(dict(context='下一步')).get(timeout=4)
initials=reply['initials']
for code in ['wo','wj','wjd','wojue','wojuede','wenti']:
 reset()
 spell(code)
 print(code,s.code,s.initial_menu,s.words,flush=True)
 if code in ('wo','wjd','wojuede'):
  assert s.initial_menu or s.words==s.rime_page[:len(s.words)]
  assert ('我' if code=='wo' else '我觉得') in s.words
reset()
spell('wjd')
press(189,'-')
assert not s.initial_menu and '我觉得' in s.words
reset()
spell('wo')
press(8)
assert s.initial_menu and s.code=='w'
reset()
spell('wjd')
target=s.words[0]
s.predict=None
assert press(32)==target
s.onDeactivate()
print('PASS')
