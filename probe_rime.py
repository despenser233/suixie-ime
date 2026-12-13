import sys,pathlib,time
root=pathlib.Path('suixie-ime/python').resolve()
sys.path.insert(0,str(root))
from input_methods.suixie.rime_core import rime,rimeInit,RimeContext
dest=pathlib.Path('ime-setup/rime-profile').resolve()
dest.mkdir(exist_ok=True)
rimeInit(str(root/'input_methods/suixie/rime_core/data'),str(dest),True)
sid=rime.create_session()
print('loaded',rime.select_schema(sid,b'pinyin_simp'),flush=True)
for s in 'xuexi wojuede wjd wojd wjued zhgg shurufa rgzn srf nh nihao wozaixuexi yinyue queding ganjue woxiangxuexi jintiantianqizhenhao wojuedezhegefangankeyi shijie'.split():
 rime.clear_composition(sid)
 for c in s:rime.process_key(sid,ord(c),0)
 ctx=RimeContext()
 if rime.get_context(sid,ctx):
  print(s,ctx.composition.preedit.decode() if ctx.composition.preedit else '-', [ctx.menu.candidates[i].text.decode() for i in range(ctx.menu.num_candidates)][:5],flush=True)
  rime.free_context(ctx)
rime.destroy_session(sid)
rime.finalize()
