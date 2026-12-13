import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path
from predict_ui import run, TITLE

def restore():
    user = ctypes.windll.user32
    user.FindWindowW.restype = ctypes.c_void_p
    handle = user.FindWindowW('TkTopLevel', TITLE)
    if not handle:
        return False
    h = ctypes.c_void_p(handle)
    user.ShowWindowAsync(h, 9)
    user.SetWindowPos(h, -1, 0, 0, 0, 0, 3)
    user.SetWindowPos(h, -2, 0, 0, 0, 0, 3)
    user.SetForegroundWindow(h)
    print('Switched to the existing prediction window.')
    return True

def main():
    testing = '--test' in sys.argv
    if not testing and restore():
        return
    engine = None
    @lru_cache(maxsize=128)
    def predict(prefix):
        nonlocal engine
        if engine is None:
            from native_predict import Predictor
            engine = Predictor()
        return engine.predict(prefix)

    print('Opening prediction window...', flush=True)
    log = Path(__file__).with_name('predict-test.log' if testing else 'predict-native.log')
    with log.open('w', encoding='utf8') as out:
        os.dup2(out.fileno(), 2)
    try:
        run(predict, testing)
    except Exception:
        print('Startup failed. See', log)
        raise
    finally:
        if engine is not None:
            engine.close()

if __name__ == '__main__':
    main()
