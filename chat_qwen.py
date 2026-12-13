from pathlib import Path
import argparse
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, TextStreamer

parser = argparse.ArgumentParser(description='Qwen3.5-0.8B local chat')
parser.add_argument('--max-new-tokens', type=int, default=512)
parser.add_argument('--thinking', action='store_true')
args = parser.parse_args()
path = Path(__file__).resolve().parent / 'Qwen3.5-0.8B'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Loading model on {device}...', flush=True)
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float16 if device == 'cuda' else torch.float32, local_files_only=True).to(device).eval()
print('Warming up...', flush=True)
with torch.inference_mode():
    model.generate(**tokenizer('Hello', return_tensors='pt').to(device), max_new_tokens=1, do_sample=False)
history = []
print('Chat ready. Type /clear to reset history; Ctrl+C to exit.', flush=True)
try:
    while True:
        prompt = input('\nYou> ').strip()
        if not prompt:
            continue
        if prompt == '/clear':
            history.clear()
            print('History cleared.')
            continue
        messages = history + [{'role': 'user', 'content': prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
        inputs = tokenizer(text, return_tensors='pt').to(device)
        print('Assistant> ', end='', flush=True)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0 if not args.thinking else 0.95, top_k=20, streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True))
        answer = tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        history = messages + [{'role': 'assistant', 'content': answer}]
except (KeyboardInterrupt, EOFError):
    print()
