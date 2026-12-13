import time

def measure(generate):
    for i in range(4):
        times = []
        start = time.perf_counter()
        generate("请写一篇关于春天的长篇故事，主角叫" + "小甲乙丙"[i], times)
        print('first ms',round((times[0]-start)*1000,1),flush=True)
        if __name__ == '__main__':
            print('tok/s',round((len(times)-1)/(times[-1]-times[0]),1))

if __name__ == '__main__':
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    class Timer:
        def put(self, value):
            if self.started:
                times.append(time.perf_counter())
            self.started = True
        started = False
        def end(self): pass
    for path in ['Qwen3.5-0.8B-Base','Qwen3.5-0.8B']:
        print(path,flush=True)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForImageTextToText.from_pretrained(path,dtype=torch.float16).cuda().eval()
        @torch.inference_mode()
        def run(prompt, ts):
            global times
            times = ts
            if not path.endswith('Base'):
                prompt = tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            model.generate(**tok(prompt,return_tensors='pt').to('cuda'),streamer=Timer(),do_sample=False,min_new_tokens=64,max_new_tokens=64)
        measure(run)
        del model
        torch.cuda.empty_cache()
