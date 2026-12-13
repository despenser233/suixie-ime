import tempfile,runpy,sys
from pathlib import Path
import _paths
_paths.setup()
import learning as L
with tempfile.TemporaryDirectory() as t:
 d=Path(t)
 L.habits.FILE=d/'habits.dpapi'
 L.DATA=d/'data.dpapi'
 L.MODEL=d/'personal.gguf'
 L.HISTORY=d/'trained.dpapi'
 assert L.THRESHOLD==1000
 for i in range(10): L.habits.selected('我觉得')
 assert L.pending()==0 and L.variety()==0
 lines=[f'我觉得这个项目还可以再试试第{i}种方案。' for i in range(10)]
 L.capture('\n'.join(lines))
 assert L.pending()==sum(len(s) for s in lines) and L.variety()==10
 ids=L.fingerprints()
 sys.argv=['train_personal.py','--model','0']
 runpy.run_path(str(_paths.ROOT / 'train_personal.py'),run_name='__main__')
 L.remember(ids)
 assert L.pending()==0
 sample='我想再测试一下新的句子收录效果。'
 L.capture(sample)
 assert L.pending()==len(sample)
 print('PASS',L.MODEL.stat().st_size)
