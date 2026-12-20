from pathlib import Path
import json

FILE = Path(__file__).with_name('settings.json')
LIMITS = {'count': (1,8,8), 'delay': (100,1500,500), 'context': (4,128,128),
          'size': (12,22,14), 'idle': (0,1,1), 'probability': (0,1,1), 'short': (0,1,0), 'personal': (0,1,0), 'learning': (0,1,1), 'lora': (0,1,1)}

LIMITS.update(dict(associations=(0,1,0),sentences=(0,1,1),mode=(0,2,2), ai=(0,1,1), rerank=(0,1,1),
                   dynamic_rerank=(0,1,1), multitoken=(0,1,1), model=(0,2,2),
                   length=(2,2,2), layout=(0,1,0), font=(0,2,0),
                   theme=(0,2,0), radius=(0,16,9), opacity=(65,100,100), accept=(0,1,1),
                   first_token_direct=(0,1,0)))

def clean(data):
    return {k: max(low,min(high,int(data.get(k,default))))
            for k,(low,high,default) in LIMITS.items()}

def read():
    try:
        return clean(json.loads(FILE.read_text(encoding='utf8')))
    except (OSError,ValueError,TypeError,AttributeError):
        return clean({})

def save(data):
    tmp = FILE.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(data),indent=2),encoding='utf8')
    tmp.replace(FILE)
