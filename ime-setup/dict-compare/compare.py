import sys,time,shutil,tempfile,unicodedata as ud
from pathlib import Path
base=Path('suixie-ime/python').resolve()
sys.path.insert(0,str(base))
from input_methods.suixie import rime_engine as r
here=Path(__file__).parent
samples="""ceyx 测一下
ceyix 测一下
cyx 测一下
chayx 查一下
gaiyx 改一下
shiyx 试一下
csyx 测试一下
yhyx 优化一下
kanyx 看一下
byx 比一下
bangwkyx 帮我看一下
xiangyx 想一下
tiaoyx 调一下
wjd 我觉得
wojd 我觉得
wxiang 我想
nengbn 能不能
yymyou 有没有
kyma 可以吗
xianzai 现在
zenmb 怎么办
weishm 为什么
xuexi 学习
srf 输入法
rengongzn 人工智能
dilamx 大语言模型
dayuyanmx 大语言模型
yuyanmoxing 语言模型
shenduxx 深度学习
jqrxx 机器人学习
jqxx 机器学习
daming 大名
shougetoken 首个
shuruyu ce
shuruyuce 输入预测
yucix 预测
yuce 预测
shangxiawen 上下文
weitao 微调
weitiao 微调
xiancheng 线程
xiancun 显存
xian ka
xianka 显卡
diyi 第一
de 的
wo 我
ceyan 测验
wenti 问题
xuex 学习
zhinengshurufa 智能输入法
dazisudu 打字速度"""
skip='dilamx shougetoken shuruyu yucix weitao xian yymyou'.split()
cases=[s.split() for s in samples.splitlines() if s.split()[0] not in skip]
cases.append(('youmy','有没有'))
which=sys.argv[1]
with tempfile.TemporaryDirectory() as temp:
 d=Path(temp)/'rime_core/data'
 shutil.copytree(base/'input_methods/suixie/rime_core/data',d)
 r.__file__=str(Path(temp)/'rime_engine.py')
 dest=d/'pinyin_simp.dict.yaml'
 known={s.split('\t')[0] for s in dest.read_text(encoding='utf8').splitlines() if '\t' in s}
 added=0
 with dest.open('a',encoding='utf8') as out:
  for f in sys.argv[2:]:
   for line in (here/(f+'.yaml')).open(encoding='utf8'):
    a=line.strip().split('\t')
    if len(a)!=3 or a[0] in known or not a[2].isdigit() or not a[0] or a[0][0]=='#': continue
    if which.startswith('lite') and int(a[2])<int(which[4:]):continue
    if f.startswith('wx'):
     a[1]=ud.normalize('NFD',a[1]).replace('u\u0308','v').encode('ascii','ignore').decode()
    if not a[1].replace(' ','').isalpha() or not a[1].isascii():continue
    out.write('\t'.join(a)+'\n')
    added+=1
 t=time.perf_counter()
 e=r.session()
 rows=[]
 for code,word in cases:
  e.step('clear')
  for c in code:res=e.step(ord(c),2,8)
  words=res[2]
  if not rows: elapsed=time.perf_counter()-t
  rows.append((code,word,words.index(word)+1 if word in words else 0,words[:2]))
 e.close()
 print(which,added,round(elapsed,2),len(rows),sum(v[2]==1 for v in rows),sum(v[2]>0 for v in rows))
 print(' '.join(k+'='+','.join(w) for k,_,i,w in rows if i!=1))
