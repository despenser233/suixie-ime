import os,sys,json,time
from pathlib import Path
base=Path('ime-setup/stage/python').resolve()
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
print('PIME x86 OK',len(reply.get('candidateList',[])))
assert reply['commitString']=='你好' and reply['candidateList']

