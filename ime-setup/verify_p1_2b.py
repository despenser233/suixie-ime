import sys,threading,time
sys.path[:0]=['.','C:\\Program Files (x86)\\PIME\\python']
from input_methods.suixie import ime
print(ime.__file__)
b=ime.Bridge()
assert b.ready.wait(50)
ctx='我想知道怎么'
req=dict(context=ctx,spelling='yh',mixed=True,count=8)
base=b.submit(dict(context=ctx)).get(timeout=15)
orig=b.submit(req).get(timeout=2)
def bg():
 q=__import__('queue').Queue()
 assert b.submit_background(dict(context=ctx,candidates=['优化输入速度','优化一下','优化模型','优化设置'],bg=True,gen=3),on_done=q.put)
 return q
q=bg()
reply=q.get(timeout=4)
print('scores',reply)
assert reply['scores']
assert b.submit(req).get(timeout=2)==orig
assert bg().get(timeout=2)['scores'].items()>=reply['scores'].items()
ts=[]
for i in range(25):
 q=__import__('queue').Queue()
 b.submit_background(dict(context=ctx,candidates=['优化输入速度'+str(i)],bg=True,gen=4),on_done=q.put)
 time.sleep(.003)
 t=time.perf_counter()
 assert b.submit(req).get(timeout=2)==orig
 ts.append((time.perf_counter()-t)*1000)
 q.get(timeout=2)
print('25 queries ms median, p95, over15',sorted(ts)[12],sorted(ts)[23],sum(x>15 for x in ts))
assert b.submit(dict(context=ctx+'优化')).get(timeout=5)['words']
print('PASS bridge')
