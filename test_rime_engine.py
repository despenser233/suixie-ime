import sys,pathlib
base=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'suixie-ime/python').resolve()
sys.path.insert(0,str(base))
from input_methods.suixie.rime_engine import session
from input_methods.suixie import habits
e=session()
def enter(code,mode=2):
 e.step('clear')
 for c in code:
  result=e.step(ord(c),mode)
 return result
cases={'xuexi':'学习','xuexiao':'学校','xuesheng':'学生','wozaixuexi':'我在学习','yinyue':'音乐','queding':'确定','ganjue':'感觉','jueding':'决定','nihao':'你好','shurufa':'输入法','rengongzhineng':'人工智能','wojuede':'我觉得','jintiantianqizhenhao':'今天天气真好','wojuedezhegefangankeyi':'我觉得这个方案可以'}
for code,word in cases.items():
 for mode in range(3):
  v=enter(code,mode)
  assert v[2][0]==word,(mode,code,v)
for code,word in {'m':'吗','n':'那','ma':'吗','mei':'没','my':'没有','nm':'你们','xuex':'学习','wjd':'我觉得','wojd':'我觉得','wjued':'我觉得','nh':'女孩','rgzn':'人工智能','srf':'输入法'}.items():
 v=enter(code)
 assert word in v[2][:2],(code,v)
assert not enter('wjd',0)[2]
assert enter('wjd',1)[2][0]=='我觉得'
cands=enter('nihao')[2]
assert e.step(49+cands.index('你'))[1]=='你hao'
assert e.step(49)[0]=='你好'
page=enter('shi')[2]
assert e.step(0xff56)[2]!=page
assert e.step(0xff55)[2]==page
enter('xuexii')
assert e.step(0xff08)[2][0]=='学习'
assert '学习' in habits.vocabulary()
e.close()
print('PASS Rime full, short, mixed, long sentences, partial commit, paging, backspace, learning vocabulary')

