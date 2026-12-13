import sys,random,os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import learning as L, preferences
test='--demo' in sys.argv
model_idx=int(sys.argv[sys.argv.index('--model')+1]) if '--model' in sys.argv else (0 if test else preferences.read().get('model',0))
lines=['我觉得这个项目还可以再试试'+s for s in ['慢慢调整','新的方法','原来的方案','这个方向','不同的参数','新的思路','改进细节','新的功能']] if test else L.clean(L.read())
if len(lines)<8: raise SystemExit(2)
import torch
from torch import nn
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
sys.path.insert(0,str(L.ROOT/'llama.cpp-b13171'/'gguf-py'))
import gguf
torch.manual_seed(42)
random.seed(42)
path=L.ROOT/('Qwen3.5-2B-Base' if model_idx==2 else 'Qwen3.5-0.8B-Base')
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
model=Qwen3_5ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map='cuda',use_kernels=False,attn_implementation='sdpa')
model.requires_grad_(False).eval()
rank=8
class Delta(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,rank,bias=False,device='cuda')
        self.b=nn.Linear(rank,base.out_features,bias=False,device='cuda')
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+self.b(self.a(x.float())).to(x.dtype)

layers={}
n_layers=len(model.model.layers)
for i in range(n_layers-4,n_layers):
    mlp=model.model.layers[i].mlp
    layers[i]=mlp.down_proj=Delta(mlp.down_proj)
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001 if test else .0003)
pad_id=tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
batch_size=4
def loss(batch):
    if isinstance(batch[0],int): batch=[batch]
    m=max(len(x) for x in batch)
    ids=torch.full((len(batch),m),pad_id,dtype=torch.long,device='cuda')
    mask=torch.zeros((len(batch),m),dtype=torch.long,device='cuda')
    labels=torch.full((len(batch),m),-100,dtype=torch.long,device='cuda')
    for r,seq in enumerate(batch):
        n=len(seq)
        t=torch.tensor(seq,dtype=torch.long,device='cuda')
        ids[r,:n]=t
        mask[r,:n]=1
        labels[r,:n]=t
    return model(input_ids=ids,attention_mask=mask,labels=labels,use_cache=False).loss
encoded=[tok.encode(s,add_special_tokens=False) for s in lines]
encoded=[ids for ids in encoded if len(ids)>=3]
if len(encoded)<8: raise SystemExit(2)
# Overlap by one token to supervise the first prediction across each boundary.
lines=[ids[i:i+80] for ids in encoded for i in range(0,len(ids)-1,79)]
random.shuffle(lines)
with torch.no_grad(): before=loss(lines[0]).item()
schedule=(lines if len(lines)>400 else (lines*2)[:400])[:1000]
steps=0
for start in range(0,len(schedule),batch_size):
    opt.zero_grad(set_to_none=True)
    v=loss(schedule[start:start+batch_size])
    if not torch.isfinite(v): raise ValueError('loss')
    v.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    steps+=1
with torch.no_grad(): after=loss(lines[0]).item()
print('steps',steps,'batch',batch_size,'samples',len(schedule),'first sample loss',before,after,flush=True)
out=L.ROOT/'demo-lora.gguf' if test else L.model_for(model_idx)
if '--gui' in sys.argv: out=out.with_suffix('.staged')
tmp=out.with_suffix('.partial')
w=gguf.GGUFWriter(tmp,'qwen35')
w.add_type('adapter')
w.add_string('adapter.type','lora')
w.add_float32('adapter.lora.alpha',float(rank))
for i,m in layers.items():
    for k,layer in [('a',m.a),('b',m.b)]:
        w.add_tensor(f'blk.{i}.ffn_down.weight.lora_{k}',layer.weight.detach().cpu().half().numpy())
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
tmp.replace(out)

