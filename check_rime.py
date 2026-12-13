import sys,pathlib
sys.path.insert(0,str(pathlib.Path('suixie-ime/python').resolve()))
from input_methods.suixie.rime_engine import session
e=session()
for mode in (0,1,2):
 for code in ['wojd','wjd','nihao2','nihao21','wozaixuexi','xuexi','xuex']:
  e.step('clear')
  for c in code: v=e.step(ord(c),mode)
  print(mode,code,v)
e.close()
