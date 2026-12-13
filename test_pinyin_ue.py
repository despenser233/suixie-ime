import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()))
from input_methods.suixie.pinyin import convert
tests={'xuexi':'学习','xvexi':'学习','xue':'学','xuexiao':'学校','xuesheng':'学生','yinyue':'音乐','yue':'月','yueliang':'月亮','jueding':'决定','queding':'确定','ganjue':'感觉','wozaixuexi':'我在学习','woxiangxuexi':'我想学习','xuexijihua':'学习计划','wojuede':'我觉得','nihao':'你好','shurufa':'输入法','lve':'略','lue':'略'}
for mode in range(3):
 for k,w in tests.items():
  assert convert(k,mode)[0]==w,(k,mode,convert(k,mode))
assert '需恶习' not in convert('xuexi')
assert convert('xuex')[0]=='学习' and convert('wjd')[0]=='我觉得'
print('PASS',len(tests)*3+3)
