import json
from candidate_filter import allowed
import math
import time
import tkinter as tk
from http.client import HTTPConnection, HTTPException
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

EXAMPLE = '我最近发现，很多人工智能产品虽然功能很强大，但是实际使用过程中'
TITLE = '随写  ·  本地输入预测'


def start(port, key, testing=False):
    conn = HTTPConnection('127.0.0.1', port, timeout=15)
    headers = {'Authorization':'Bearer '+key, 'Content-Type':'application/json'}

    @lru_cache(maxsize=128)
    def predict(prefix):
        data = dict(prompt=prefix, n_predict=1, n_probs=32, cache_prompt=True,
                    temperature=0, top_k=1, post_sampling_probs=False)
        for attempt in range(2):
            try:
                conn.request('POST','/completion',json.dumps(data).encode(),headers)
                r = conn.getresponse()
                payload = json.loads(r.read())
                if r.status != 200:
                    raise ValueError(payload.get('error', r.status))
                break
            except (OSError, HTTPException):
                conn.close()
                if attempt: raise
        top = payload['completion_probabilities'][0]['top_logprobs']
        choices = []
        for item in top:
            try:
                word = bytes(item['bytes']).decode()
            except UnicodeDecodeError:
                continue
            if allowed(prefix, word):
                choices.append((word, math.exp(item['logprob'])))
            if len(choices) == 5:
                break
        return choices

    try:
        run(predict, testing)
    finally:
        conn.close()


def run(predict, testing=False):
    def timed(prefix):
        t = time.perf_counter()
        result = predict(prefix)
        return result, (time.perf_counter()-t)*1000

    win = tk.Tk()
    win.title(TITLE)
    win.geometry('900x440')
    win.minsize(780, 350)
    win.configure(bg='#f0f4f8')
    def label(text, size):
        widget = tk.Label(win, text=text, bg='#f0f4f8', fg='#233957',
                          font=('Microsoft YaHei UI',size))
        widget.pack(anchor='w', padx=24, pady=8)
        return widget
    label('随写    /    Qwen3.5  0.8B  Base', 14)
    status = label('正在加载本地模型，可以先输入文字…', 10)
    row = tk.Frame(win, bg='#f0f4f8')
    row.pack(side='bottom', fill='x', padx=20, pady=20)
    edit = tk.Text(win, font=('Microsoft YaHei UI',15), wrap='char', undo=True,
                   relief='flat', padx=16, pady=14, spacing2=6, fg='#152943')
    edit.pack(fill='both', expand=True, padx=24)
    # A separate widget keeps the suggestion out of the buffer and undo stack.
    ghost = tk.Label(edit, font=edit['font'], fg='#9199a5', bg=edit['bg'],
                     bd=0, highlightthickness=0, padx=0, pady=0, anchor='w')
    hint = tk.Label(win, font=('Microsoft YaHei UI', 11), fg='#717b8a', bg='#f0f4f8')
    hint.pack(before=row, side='bottom', anchor='w', padx=24)

    def preview(*_):
        if not choices or context() != previous:
            ghost.place_forget()
            hint.configure(text='')
            return
        word = choices[0][0]
        box = edit.bbox('insert')
        # Use the hint line in the middle of text or at the right margin.
        if box and edit.compare('insert','==','insert lineend'):
            x, y, _, height = box
            ghost.configure(text=word)
            if x+2+ghost.winfo_reqwidth() <= edit.winfo_width()-16:
                hint.configure(text='')
                ghost.place(x=x+2, y=y, height=height, bordermode='ignore')
                return
        ghost.place_forget()
        hint.configure(text='Tab  →  '+word)

    edit.configure(yscrollcommand=preview)
    edit.bind('<Configure>', lambda e: win.after_idle(preview))
    if testing:
        edit.insert('1.0', EXAMPLE)
        edit.edit_reset()
    edit.focus_set()
    buttons = []
    choices = []
    previous = future = pending = None
    due = submitted = 0
    def context():
        # Move the left edge in blocks so long documents retain a shared token prefix.
        length = int(edit.count('1.0','insert','chars')[0]) if edit.compare('insert','>','1.0') else 0
        window = length if length <= 384 else 321 + (length-385) % 64
        return edit.index('insert'), edit.get(f'insert - {window} chars','insert'), bool(edit.tag_ranges('sel'))

    def clear():
        choices.clear()
        preview()
        for b in buttons:
            b.configure(text='—', state='disabled')

    def accept(i):
        if context() == previous and i < len(choices):
            edit.edit_separator()
            edit.insert('insert',choices[i][0])
            edit.edit_separator()
            edit.see('insert')
            clear()
        edit.focus_set()
        return 'break'

    for i in range(5):
        b = tk.Button(row, font=('Microsoft YaHei UI',10), relief='flat', bg='#dceafb',
                      fg='#174877', pady=12, command=lambda i=i: accept(i), takefocus=False)
        row.columnconfigure(i, weight=1, uniform='candidate')
        b.grid(row=0,column=i,sticky='ew',padx=4)
        buttons.append(b)
        edit.bind(f'<Alt-KeyPress-{i+1}>', lambda e,i=i: accept(i))
    edit.bind('<Tab>', lambda e: accept(0))
    ghost.bind('<Button-1>', lambda e: accept(0))
    edit.bind('<Control-a>', lambda e: (edit.tag_add('sel','1.0','end-1c'),'break')[1])
    pool = ThreadPoolExecutor(max_workers=1)
    clear()
    def warmup():
        for sample in ('预热输入预测', '预热输入预测。'):
            predict(sample)
    loading = pool.submit(warmup)
    def ready():
        if not loading.done():
            win.after(50, ready)
            return
        try:
            loading.result()
        except Exception as err:
            import traceback
            traceback.print_exc()
            status.configure(text=f'模型加载失败：{err}。可改用 predict-http.bat', wraplength=730)
            return
        tick()
    def tick():
        nonlocal previous, future, pending, due, submitted
        now = context()
        if now != previous:
            previous = now
            clear()
            due = time.monotonic() if now[1].strip() and not now[2] else 0
            status.configure(text='正在预测…' if due else '输入文字开始预测')
        if future and future.done():
            if pending == now and not due:
                try:
                    result, elapsed = future.result()
                    choices.extend(result)
                    preview()
                    for i,(word,p) in enumerate(result):
                        buttons[i].configure(text=f'{word}  {p:.1%}', state='normal')
                    total = (time.monotonic()-submitted)*1000
                    status.configure(text=f'Tab 采纳首项    ·    Alt + 1–5 选词    ·    请求 {elapsed:.0f} ms    ·    候选更新 {total:.0f} ms')
                except Exception as err:
                    status.configure(text=f'预测失败  {err}')
            future = None
        if not future and due and time.monotonic() >= due:
            submitted = due
            due = 0
            pending = now
            future = pool.submit(timed, now[1])
        win.after(4 if future else 10,tick)
    try:
        if testing:
            win.withdraw()
            loading.result(timeout=90)
            for prefix in [EXAMPLE, EXAMPLE+'却', EXAMPLE+'却很', EXAMPLE+'却很难', EXAMPLE+'却很难让']:
                result, elapsed = timed(prefix)
                print(prefix[-6:],result, round(elapsed,1))
                assert len(result)==5
            ready()
            deadline=time.monotonic()+5
            while not choices and time.monotonic()<deadline:
                win.update()
            assert choices, status.cget('text')
            first=choices[0][0]
            buttons[0].invoke()
            assert context()[1]==EXAMPLE+first
            print('cached ms', timed(EXAMPLE)[1])
            prefix = EXAMPLE
            for ch in '却很难让用户真正感到方便和轻松。':
                time.sleep(.65 if ch in '用户和' else .16)
                prefix += ch
                print(ch,round(timed(prefix)[1],1))
            deadline=time.monotonic()+5
            while not choices and time.monotonic()<deadline:
                win.update()
            assert choices, status.cget('text')
            print(status.cget('text'))
            return
        win.after(50,ready)
        win.after(100,win.lift)
        win.mainloop()
    finally:
        pool.shutdown()
        if testing:
            win.destroy()
