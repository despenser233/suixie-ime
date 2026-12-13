"""Run worker-backed checks without loading user's settings, phrases or LoRA."""
from pathlib import Path
import os,sys,tempfile,runpy,subprocess
sys.path.insert(0,str(Path.cwd()))
if '--child' in sys.argv:
    import preferences,completions,context_sample,popup_position
    preferences.read=lambda: preferences.clean(dict(model=2,ai=1,learning=0,personal=0,lora=0,count=5))
    completions.phrases=lambda:{}
    context_sample.start=popup_position.start=lambda:None
    runpy.run_path('ime_worker.py',run_name='__main__')
else:
    old=subprocess.Popen
    def launch(args,*a,**kw):
        if isinstance(args,list) and str(args[-1]).endswith('ime_worker.py'):
            args=[*args[:-1],str(Path(__file__).resolve()),'--child']
        return old(args,*a,**kw)
    subprocess.Popen=launch
    sys.argv=[sys.argv[1] if len(sys.argv)>1 else 'test_spelling.py']
    runpy.run_path(sys.argv[0],run_name='__main__')
