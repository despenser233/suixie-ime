from pathlib import Path
from time import perf_counter
import statistics
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

path = Path(__file__).resolve().parent / 'Qwen3.5-0.8B-Base'
started = perf_counter()
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float16, local_files_only=True).to('cuda').eval()
torch.cuda.synchronize()
print(f'load_seconds={(perf_counter()-started):.3f}', flush=True)
for prompt in ['额', '你好，请继续写一段关于春天的文字。', '额']:
    durations = []
    for _ in range(6):
        torch.cuda.synchronize()
        start = perf_counter()
        inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        token = tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        durations.append((perf_counter() - start) * 1000)
    print(f'prompt={prompt!r} token={token!r} ms={[round(x,1) for x in durations]} median_warm={statistics.median(durations[1:]):.1f}', flush=True)
