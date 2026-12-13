from pathlib import Path
from time import perf_counter
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

path = Path(__file__).resolve().parent / 'Qwen3.5-0.8B-Base'
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float16, local_files_only=True).to('cuda').eval()
inputs = tokenizer('春天来了，', return_tensors='pt').to('cuda')
with torch.inference_mode():
    model.generate(**inputs, max_new_tokens=8, do_sample=False)
    for i in range(3):
        torch.cuda.synchronize()
        start = perf_counter()
        output = model.generate(**inputs, min_new_tokens=128, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        count = output.shape[1] - inputs['input_ids'].shape[1]
        print(f'run={i+1} tokens={count} seconds={elapsed:.3f} tokens_per_second={count/elapsed:.2f}', flush=True)
