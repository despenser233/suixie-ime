import ctypes as c
import _paths
_paths.setup()
import popup_position as p
from unittest.mock import patch
from types import SimpleNamespace

def test():
    assert p.position((586,973,19),(51,121),(0,0,1920,1160))==(586,992)
    assert p.position((-8,990,19),(51,121),(-1920,0,0,1000))==(-51,869)
    user=p.u
    moves=[]
    rect=[0,0,51,121]
    def get_rect(h,r):
        r._obj.left,r._obj.top,r._obj.right,r._obj.bottom=rect
        return True
    def name(h,buf,n): buf.value='LibImeWindow'
    mock=SimpleNamespace(GetForegroundWindow=lambda:42,GetWindow=lambda h,k:42,
        IsWindowVisible=lambda h:True,GetWindowRect=get_rect,GetClassNameW=name,
        MonitorFromPoint=user.MonitorFromPoint,GetMonitorInfoW=user.GetMonitorInfoW,
        SetWindowPos=lambda *args:moves.append(args) or True)
    with patch.object(p,'u',mock):
        assert p.repair(5,42,lambda:(200,200,20))
        assert moves[0][2:4]==(200,220)
        assert not p.repair(5,43,lambda:(200,200,20))
        assert not p.repair(5,42,lambda:None)
        def delayed():
            rect[0]=100
            return 200,200,20
        assert not p.repair(5,42,delayed)
        assert not p.repair(5,42,lambda:1/0)
        assert len(moves)==1
    print('PASS placement, monitor clamps, inactive owner, unavailable caret, late TSF updates')

if __name__=='__main__': test()
