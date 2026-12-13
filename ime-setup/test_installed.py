import os,sys,json,time
from pathlib import Path
base=Path('C:/Program Files (x86)/PIME/python').resolve()
sys.path.insert(0,str(base))
from serviceManager import TextServiceManager
manager=TextServiceManager()
manager.load(str(base))
s=manager.createService(object(),json.loads((base/'input_methods/suixie/ime.json').read_text(encoding='utf8'))['guid'])
assert s
s.handleRequest(dict(method='onActivate',isKeyboardOpen=True))
assert s.predict.ready.wait(15)
for char in 'NIHAO ':
 event=dict(keyCode=ord(char),charCode=ord(char.lower()),repeatCount=1,scanCode=0,isExtended=False,keyStates=[0]*256)
 assert s.handleRequest(dict(event,method='filterKeyDown'))['return']
 reply=s.handleRequest(dict(event,method='onKeyDown'))
print(reply)
assert reply['commitString']=='你好' and reply['candidateList']

assert reply['candidateList'][0].startswith('AI  ')
expected=s.words[0]
end=s.handleRequest(dict(method='onCompositionTerminated',forced=False))
assert 'showCandidates' not in end and s.words
assert s.handleRequest(dict(event,method='filterKeyUp'))['return']
shown=s.handleRequest(dict(event,method='onKeyUp'))
assert shown['showCandidates'] and 'commitString' not in shown
event.update(keyCode=9,charCode=9)
assert s.handleRequest(dict(event,method='filterKeyDown'))['return']
result=s.handleRequest(dict(event,method='onKeyDown'))
assert result['commitString']==expected
s.handleRequest(dict(method='onCompositionTerminated',forced=True))
assert not s.words
print('commit, normal end, Tab, forced end OK')

