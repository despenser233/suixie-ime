import _paths
_paths.setup()
from ime_trial import *
from PySide6.QtGui import QKeyEvent
import time
app=QApplication([])
w=Trial()
def key(k,char=''):
    app.sendEvent(w.edit,QKeyEvent(QEvent.KeyPress,k,Qt.NoModifier,char))
def wait_until(test):
    end=time.monotonic()+15
    while not test() and time.monotonic()<end:
        app.processEvents()
        time.sleep(.02)
    assert test()
try:
    wait_until(lambda:w.loading is None)
    assert w.engine
    for c in 'wojuede': key(ord(c.upper()),c)
    assert w.ime.words[0]=='我觉得'
    key(32,' ')
    wait_until(lambda:bool(w.ime.words))
    print(w.edit.toPlainText(),w.ime.words)
    key(Qt.Key_Down)
    word=w.ime.words[1]
    key(Qt.Key_Tab,'\t')
    assert w.edit.toPlainText()=='我觉得'+word,w.edit.toPlainText()
    key(49,'1')
    assert w.edit.toPlainText().endswith('1')
    print('PASS')
finally:w.close()
