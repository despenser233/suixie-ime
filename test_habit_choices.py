import sys,time,tempfile,json,queue
from pathlib import Path
base=Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()
sys.path.insert(0,str(base))
from input_methods.suixie import ime,habits
class Mock:
    answer=[]
    def submit(self,text):
        q=queue.Queue()
        q.put(self.answer)
        return q
with tempfile.TemporaryDirectory() as tmp:
    habits.FILE=Path(tmp)/'freq'
    habits.CODE_FILE=Path(tmp)/'code_prefs'
    ime.SETTINGS=Path(tmp)/'opts'
    ime._worker=Mock()
    s=ime.SuixieTextService(object())
    def opt(ai,enabled=True):
        ime.SETTINGS.write_text(json.dumps(dict(learning=enabled,ai=ai)))
        s.sync(True)
    opt(True)
    s.handleRequest(dict(method='onActivate',isKeyboardOpen=True))
    def press(k):
        event=dict(keyCode=k,charCode=k,repeatCount=1,scanCode=0,isExtended=False,keyStates=[0]*256)
        def dispatch(method):return s.handleRequest(dict(event,method=method))
        if dispatch('filterKeyDown')['return']: dispatch('onKeyDown')
        if dispatch('filterKeyUp')['return']:dispatch('onKeyUp')
    def choose():
        for k in b'WJD ': press(k)
    s.display(['人工智能'])
    choose()
    assert s._habits.flush(10.0)
    assert habits.ranked()==[('我觉得',1)]
    choose()
    assert s._habits.flush(2.0)
    assert habits.ranked()==[('我觉得',2)]
    opt(False)
    start=time.perf_counter()
    choose()
    print('single commit ms',round((time.perf_counter()-start)*1000))
    assert s._habits.flush(2.0)
    assert habits.ranked()==[('我觉得',3)]
    opt(True)
    s.display(['我觉得'])
    press(9)
    assert s._habits.flush(2.0)
    assert habits.ranked()==[('我觉得',4)]
    opt(True,False)
    choose()
    assert s._habits.flush(2.0)
    assert habits.ranked()==[('我觉得',4)]
    print('PASS wrong prediction, no prediction, AI off, AI accepted, learning off')
