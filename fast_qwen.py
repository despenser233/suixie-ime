import argparse, json, socket, subprocess, time, urllib.request, secrets
from pathlib import Path
from compare_qwen import measure

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--base', action='store_true')
parser.add_argument('--predict', action='store_true')
parser.add_argument('--test-predict', action='store_true')
parser.add_argument('--bench', action='store_true')
parser.add_argument('--thinking', action='store_true')
parser.add_argument('--max-new-tokens', type=int)
args = parser.parse_args()
if args.predict or args.test_predict:
    args.base = True
name = 'Qwen3.5-0.8B' + ('-Base' if args.base else '')
with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
url = f'http://127.0.0.1:{port}'
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
key = secrets.token_hex(24)
client.addheaders = [('Authorization','Bearer '+key), ('Content-Type','application/json')]
history = []

def generate(prompt, times=None):
    bench = times is not None
    if not args.base:
        turn = f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n'
        prompt = ''.join(history) + turn + '<think>\n'
        if not args.thinking:
            prompt += '\n</think>\n\n'
    data = dict(prompt=prompt, stream=True, cache_prompt=not bench,
                n_predict=64 if bench else args.max_new_tokens or (128 if args.base else 512),
                temperature=0 if bench or args.base else 1, top_k=20, top_p=.95 if args.thinking else 1,
                ignore_eos=bench, repeat_penalty=1.0)
    answer = ''
    with client.open(url+'/completion', json.dumps(data).encode(), timeout=120) as response:
        for line in response:
            if not line.startswith(b'data: '): continue
            event = json.loads(line[6:])
            if event.get('stop'):
                if args.bench:
                    print('engine tokens, tok/s:',event['timings']['predicted_n'],round(event['timings']['predicted_per_second'],1))
                break
            if bench:
                if event['content']: times.append(time.perf_counter())
            else:
                answer += event['content']
                print(event['content'], end='', flush=True)
    if not bench:
        print()
        if not args.base:
            history.append(turn + answer.split('</think>')[-1].strip() + '<|im_end|>\n')

predicting = args.predict or args.test_predict
log = root / ('predict-server.log' if predicting else f'{name}-fast.log')
extra = ['--ctx-checkpoints','6','-lv','2'] if predicting else ['-lv','4']
print('Loading',name,flush=True)
with log.open('w') as out:
    proc = subprocess.Popen([root/'vulkan'/'llama-server.exe','-m',root/(name+'.gguf'),
        '--host','127.0.0.1','--port',str(port),'--api-key',key,'-ngl','all','-c','4096','-np','1','--no-ui',*extra],
        stdout=out,stderr=out,stdin=subprocess.DEVNULL)
try:
    for _ in range(600):
        if proc.poll() is not None: raise RuntimeError(log.read_text(errors='replace')[-900:])
        try:
            with client.open(url+'/health',timeout=1): break
        except OSError: time.sleep(.1)
    else: raise TimeoutError(log)
    if args.predict or args.test_predict:
        from predict_ui import start
        start(port, key, args.test_predict)
    elif args.bench:
        measure(generate)
    else:
        # Warm up both prompt processing and decoding before accepting input.
        generate('请写一篇关于春天的长篇故事，主角叫小', [])
        print('Ready. /clear resets history, /exit quits.')
        while True:
            prompt = input('Prompt> ' if args.base else 'You> ').strip()
            if prompt == '/exit': break
            if prompt == '/clear': history.clear()
            elif prompt: generate(prompt)
except (KeyboardInterrupt, EOFError):
    print()
finally:
    proc.terminate()
    proc.wait()
