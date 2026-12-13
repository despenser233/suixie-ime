import ctypes
from ctypes import wintypes
import json
import queue
import sys
import tempfile
from unittest.mock import patch
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path('suixie-ime/python').resolve()))
import learning
import preferences
from input_methods.suixie import habits, ime, rerank


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
    ]


def rss_mb():
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024)


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) - 1) * p)))
    return s[idx]


def build_cases():
    """Build >= 200 isolated synthetic benchmark cases covering full/abbrev/mixed/single/context/English/timeout."""
    cases = []
    seen = set()

    def add(ctx, code, expected, ai_items, syllable=False):
        key = (ctx, code)
        if key in seen:
            return
        seen.add(key)
        cases.append((ctx, code, expected, ai_items, syllable))

    # 1. Single-letter initials (without and with context)
    singles = [
        ('', 'w', '我', [['我', 0.12], ['为', 0.04], ['无', 0.02]]),
        ('', 'd', '的', [['的', 0.18], ['Dear', 0.02], ['大', 0.03]]),
        ('', 'z', '在', [['在', 0.10], ['这', 0.08], ['中', 0.04]]),
        ('', 's', '是', [['是', 0.15], ['上', 0.05], ['时', 0.03]]),
        ('', 'n', '你', [['你', 0.11], ['能', 0.05], ['年', 0.03]]),
        ('', 't', '他', [['他', 0.10], ['她', 0.04], ['天', 0.03]]),
        ('', 'y', '有', [['有', 0.12], ['一', 0.08], ['也', 0.05]]),
        ('', 'h', '好', [['好', 0.10], ['和', 0.08], ['还', 0.05]]),
        ('', 'k', '可', [['可', 0.09], ['看', 0.06], ['开', 0.04]]),
        ('', 'm', '吗', [['吗', 0.09], ['没', 0.07], ['们', 0.04]]),
        ('我', 'x', '想', [['想', 0.25], ['先', 0.04], ['下', 0.02]]),
        ('你', 'h', '好', [['好', 0.30], ['还', 0.05], ['会', 0.03]]),
        ('请', 'w', '问', [['问', 0.28], ['我', 0.06], ['为', 0.02]]),
        ('非', 'c', '常', [['常', 0.35], ['此', 0.02], ['出', 0.01]]),
        ('没', 'g', '关系', [['关系', 0.26], ['干', 0.03], ['个', 0.02]]),
        ('不', 'z', '知道', [['知道', 0.24], ['在', 0.04], ['做', 0.03]]),
        ('今', 't', '天', [['天', 0.35], ['头', 0.02], ['同', 0.01]]),
        ('明', 't', '天', [['天', 0.35], ['年', 0.02], ['白', 0.01]]),
        ('人', 'g', '工', [['工', 0.28], ['个', 0.04], ['给', 0.02]]),
        ('真', 'h', '好', [['好', 0.22], ['很', 0.05], ['会', 0.02]]),
    ]
    for item in singles:
        add(*item, syllable=False)

    # 2. Complete single syllables (including Dear distractor on 'de')
    syllables = [
        ('de', '的', [['Dear', 0.05], ['的时候', 0.01], ['的', 0.004]]),
        ('wo', '我', [['我', 0.14], ['我们', 0.03], ['word', 0.005]]),
        ('ni', '你', [['你', 0.14], ['你们', 0.04], ['nice', 0.004]]),
        ('ta', '他', [['他', 0.10], ['他们', 0.03]]),
        ('shi', '是', [['是', 0.16], ['是不是', 0.02]]),
        ('bu', '不', [['不', 0.12], ['不是', 0.03], ['but', 0.005]]),
        ('zai', '在', [['在', 0.12], ['再见', 0.02]]),
        ('you', '有', [['有', 0.12], ['有没有', 0.02], ['you', 0.006]]),
        ('zhe', '这', [['这', 0.11], ['这个', 0.04]]),
        ('le', '了', [['了', 0.15], ['let', 0.003]]),
        ('ma', '吗', [['吗', 0.11], ['make', 0.004]]),
        ('hen', '很', [['很', 0.12], ['很好', 0.03]]),
        ('hao', '好', [['好', 0.13], ['好的', 0.04]]),
        ('dui', '对', [['对', 0.10], ['对不起', 0.02]]),
        ('shuo', '说', [['说', 0.11], ['说明', 0.02]]),
        ('kan', '看', [['看', 0.11], ['可以', 0.01]]),
        ('xiang', '想', [['想', 0.12], ['现在', 0.01]]),
        ('zuo', '做', [['做', 0.10], ['昨天', 0.01]]),
        ('qu', '去', [['去', 0.11], ['确定', 0.01]]),
        ('lai', '来', [['来', 0.11], ['来自', 0.02]]),
        ('dao', '到', [['到', 0.10], ['data', 0.004]]),
        ('gei', '给', [['给', 0.10], ['给我们', 0.02]]),
        ('ba', '把', [['把', 0.09], ['back', 0.004]]),
        ('he', '和', [['和', 0.12], ['hello', 0.004]]),
        ('wei', '为', [['为', 0.10], ['为什么', 0.02]]),
    ]
    for code, exp, ai in syllables:
        add('', code, exp, ai, syllable=True)

    # 3. Multi-character Chinese phrases across full, abbreviated, and mixed pinyin
    phrases = [
        (('wo', 'jue', 'de'), '我觉得'),
        (('shu', 'ru', 'fa'), '输入法'),
        (('ren', 'gong', 'zhi', 'neng'), '人工智能'),
        (('mei', 'guan', 'xi'), '没关系'),
        (('bu', 'zhi', 'dao'), '不知道'),
        (('zen', 'me', 'yang'), '怎么样'),
        (('you', 'mei', 'you'), '有没有'),
        (('shi', 'bu', 'shi'), '是不是'),
        (('dui', 'bu', 'qi'), '对不起'),
        (('da', 'jia', 'hao'), '大家好'),
        (('deng', 'yi', 'xia'), '等一下'),
        (('wei', 'shen', 'me'), '为什么'),
        (('jin', 'tian'), '今天'),
        (('ming', 'tian'), '明天'),
        (('xian', 'zai'), '现在'),
        (('yi', 'jing'), '已经'),
        (('ke', 'yi'), '可以'),
        (('mei', 'you'), '没有'),
        (('zhe', 'yang'), '这样'),
        (('peng', 'you'), '朋友'),
        (('dian', 'nao'), '电脑'),
        (('zhong', 'guo'), '中国'),
        (('xie', 'xie'), '谢谢'),
        (('zhe', 'ge'), '这个'),
        (('wen', 'ti'), '问题'),
        (('gong', 'neng'), '功能'),
        (('chu', 'li'), '处理'),
        (('kai', 'shi'), '开始'),
        (('xu', 'yao'), '需要'),
        (('shi', 'yong'), '使用'),
        (('ruan', 'jian'), '软件'),
        (('xi', 'tong'), '系统'),
        (('ce', 'shi'), '测试'),
        (('gong', 'zuo'), '工作'),
        (('xue', 'xi'), '学习'),
        (('sheng', 'huo'), '生活'),
        (('shi', 'jian'), '时间'),
        (('di', 'fang'), '地方'),
        (('dong', 'xi'), '东西'),
        (('fang', 'fa'), '方法'),
        (('jie', 'guo'), '结果'),
        (('shu', 'ju'), '数据'),
        (('mo', 'xing'), '模型'),
        (('cheng', 'xu'), '程序'),
        (('ce', 'yi', 'xia'), '测一下'),
    ]
    for syls, word in phrases:
        full_code = ''.join(syls)
        abbr_code = ''.join(s[0] for s in syls)
        mix1 = syls[0] + ''.join(s[0] for s in syls[1:])
        mix2 = ''.join(s[0] for s in syls[:-1]) + syls[-1]
        mix3 = ''.join(syls[:-1]) + syls[-1][0]
        variants = [full_code, abbr_code, mix1, mix2, mix3]
        for v in variants:
            if len(v) < 2:
                continue
            add('', v, word, [[word, 0.08], ['苹果', 0.003]], syllable=False)

    # 4. Context-disambiguated pairs (learning_on=True learns intended target)
    ctx_pairs = [
        ('人工智能', 'mx', '模型', [['明显', 0.05], ['模型', 0.02]]),
        ('这个问题很', 'mx', '明显', [['明显', 0.05], ['模型', 0.02]]),
        ('打开电脑', 'rj', '软件', [['日记', 0.04], ['软件', 0.02]]),
        ('每天写', 'rj', '日记', [['日记', 0.04], ['软件', 0.02]]),
        ('项目进入', 'cs', '测试', [['超时', 0.04], ['测试', 0.02]]),
        ('网络请求', 'cs', '超时', [['超时', 0.04], ['测试', 0.02]]),
        ('保存当前', 'wj', '文件', [['忘记', 0.04], ['文件', 0.02]]),
        ('请不要', 'wj', '忘记', [['忘记', 0.04], ['文件', 0.02]]),
        ('分析一下', 'sj', '数据', [['时间', 0.04], ['数据', 0.02]]),
        ('安排好', 'sj', '时间', [['时间', 0.04], ['数据', 0.02]]),
        ('提升代码', 'zl', '质量', [['资料', 0.04], ['质量', 0.02]]),
        ('整理相关', 'zl', '资料', [['资料', 0.04], ['质量', 0.02]]),
        ('检查网络', 'lj', '连接', [['理解', 0.04], ['连接', 0.02]]),
        ('深入', 'lj', '理解', [['理解', 0.04], ['连接', 0.02]]),
        ('提交新的', 'dm', '代码', [['动漫', 0.04], ['代码', 0.02]]),
        ('喜欢看', 'dm', '动漫', [['动漫', 0.04], ['代码', 0.02]]),
        ('优化系统', 'xn', '性能', [['虚拟', 0.04], ['性能', 0.02]]),
        ('创建一个', 'xn', '虚拟', [['虚拟', 0.04], ['性能', 0.02]]),
        ('继续完善', 'fa', '方案', [['发生', 0.04], ['方案', 0.02]]),
        ('突然', 'fa', '发生', [['发生', 0.04], ['方案', 0.02]]),
    ]
    for ctx, code, exp, ai in ctx_pairs:
        add(ctx, code, exp, ai, syllable=False)

    # 5. English / ASCII prefixes
    eng = [
        ('', 'pyth', 'Python'), ('', 'git', 'git'), ('', 'json', 'JSON'),
        ('', 'http', 'HTTP'), ('', 'rust', 'Rust'), ('', 'java', 'Java'),
        ('', 'dock', 'Docker'), ('', 'yaml', 'YAML'), ('', 'html', 'HTML'),
        ('', 'node', 'Node'), ('', 'bash', 'bash'), ('', 'linux', 'Linux'),
        ('', 'test', 'test'), ('', 'code', 'code'), ('', 'async', 'async'),
        ('', 'await', 'await'), ('', 'print', 'print'), ('', 'class', 'class'),
        ('', 'import', 'import'), ('', 'return', 'return'),
        ('编程语言', 'pyth', 'Python'), ('配置文件', 'json', 'JSON'),
        ('版本控制', 'git', 'git'), ('容器部署', 'dock', 'Docker'),
        ('网络协议', 'http', 'HTTP'),
    ]
    for ctx, code, word in eng:
        add(ctx, code, word, [[word, 0.12], [word.lower() + 's', 0.02]], syllable=False)

    assert len(cases) >= 200, f'expected >=200 cases, got {len(cases)}'
    return cases


class MockBridge(ime.Bridge):
    """Deterministic isolated mock bridge with optional timeout simulation."""

    def __init__(self, cases, timeout_spelling=False):
        self.jobs = queue.Queue(maxsize=1)
        self.submit_lock = threading.Lock()
        self.ready = threading.Event()
        self.ready.set()
        self.timeout_spelling = timeout_spelling
        self.by_ctx_code = {}
        self.by_code = {}
        self.initials_by_ctx = {}
        self.timeout_calls = 0
        for ctx, code, expected, ai_items, syl in cases:
            payload = {'items': ai_items, 'syllable': syl}
            self.by_ctx_code[(ctx, code)] = payload
            self.by_code.setdefault(code, payload)
            if len(code) == 1:
                self.initials_by_ctx.setdefault(ctx, {})[code] = ai_items
            elif ctx:
                self.initials_by_ctx.setdefault(ctx, {}).setdefault(code[0], [])

    def submit(self, payload):
        q = queue.Queue(maxsize=1)
        if isinstance(payload, dict) and 'spelling' in payload:
            if self.timeout_spelling:
                self.timeout_calls += 1
                return q  # unpopulated -> triggers 15ms timeout fallback
            ctx = payload.get('context', '')
            code = payload['spelling']
            reply = self.by_ctx_code.get((ctx, code)) or self.by_code.get(code)
            if reply is None:
                # Prefix intermediate spelling while user is still typing
                reply = {'items': [], 'syllable': False}
            q.put(reply)
            return q
        ctx = payload.get('context', '') if isinstance(payload, dict) else str(payload)
        q.put({'words': [], 'initials': self.initials_by_ctx.get(ctx, {})})
        return q


@patch('completions.learn_phrases', new=lambda *_: [])
def run_mode(cases, rerank_on, learning_on, timeout_spelling):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        habits.FILE = d / 'habits.dpapi'
        preferences.FILE = d / 'prefs.json'
        learning.DATA = d / 'learning_samples.dpapi'
        learning.HISTORY = d / 'trained_samples.dpapi'
        learning.LINK = d / 'learning_document.dpapi'
        ime.SETTINGS = d / 'cfg.json'
        ime.SETTINGS.write_text(json.dumps(dict(
            learning=learning_on, sentences=0, lora=0, ai=1, model=2, count=5,
            mode=2, probability=1, english=0, trigger=0, accept=1, rerank=rerank_on
        )))
        bridge = MockBridge(cases, timeout_spelling=timeout_spelling)
        ime._worker = bridge
        s = ime.SuixieTextService(object())
        s.handleRequest(dict(method='onActivate', isKeyboardOpen=True))

        try:
            def press(k, ch='', up=True):
                st = [0] * 256
                def run(m):
                    return s.handleRequest(dict(
                        method=m, keyCode=k, charCode=ord(ch) if ch else 0,
                        repeatCount=1, scanCode=0, isExtended=False, keyStates=st
                    ))
                t_start = time.perf_counter()
                if not run('filterKeyDown')['return']:
                    if up and run('filterKeyUp')['return']:
                        run('onKeyUp')
                    return None, (time.perf_counter() - t_start) * 1000
                r = run('onKeyDown')
                if r.get('commitString'):
                    s.handleRequest(dict(method='onCompositionTerminated', forced=False))
                if up and run('filterKeyUp')['return']:
                    run('onKeyUp')
                return r.get('commitString'), (time.perf_counter() - t_start) * 1000

            def spell(code):
                lat = []
                for c in code.upper().encode():
                    _, dt = press(c)
                    lat.append(dt)
                return lat

            spell('wo')
            press(32)
            s.clear()

            rss_before = rss_mb()
            key_latencies = []
            commit_latencies = []
            rounds = 2 if learning_on and not timeout_spelling else 1
            eval_round = rounds - 1
            top1 = 0
            top5 = 0
            total_cases = 0

            for round_i in range(rounds):
                for ctx, code, expected, _, _ in cases:
                    s.clear()
                    if ctx:
                        s.context = ctx
                        s.last_commit = time.monotonic()
                        s.initials = bridge.initials_by_ctx.get(ctx, {})
                    key_latencies.extend(spell(code))
                    cands = [w.lstrip() for w in s.words]
                    if round_i == eval_round:
                        total_cases += 1
                        if cands and cands[0] == expected:
                            top1 += 1
                        if expected in cands[:5]:
                            top5 += 1
                    pick_key = 32
                    if learning_on and expected in cands[:5]:
                        pick_key = ord('1') + cands[:5].index(expected)
                    _, dt_commit = press(pick_key)
                    commit_latencies.append(dt_commit)

            s._habits.flush(2.0)
            rss_after = rss_mb()
            return dict(
                rerank=rerank_on,
                learning=learning_on,
                timeout=int(timeout_spelling),
                timeout_calls=bridge.timeout_calls,
                keypresses=len(key_latencies),
                key_p50=pct(key_latencies, 0.50),
                key_p95=pct(key_latencies, 0.95),
                key_p99=pct(key_latencies, 0.99),
                commit_n=len(commit_latencies),
                commit_p50=pct(commit_latencies, 0.50),
                commit_p95=pct(commit_latencies, 0.95),
                commit_p99=pct(commit_latencies, 0.99),
                top1=top1,
                top5=top5,
                total=total_cases,
                extra_rss_mb=rss_after - rss_before,
            )
        finally:
            s.onDeactivate()


if __name__ == '__main__':
    orig_habits_file = habits.FILE
    orig_settings = ime.SETTINGS
    orig_pref_file = preferences.FILE
    orig_learn_data = learning.DATA
    orig_learn_hist = learning.HISTORY
    orig_learn_link = learning.LINK
    orig_worker = ime._worker
    try:
        t0 = time.perf_counter()
        cases = build_cases()
        prep_ms = (time.perf_counter() - t0) * 1000
        print(f'isolated_cases={len(cases)} prep_ms={prep_ms:.1f}')
        modes = [
            (0, 0, False),
            (1, 0, False),
            (1, 1, False),
            (1, 1, True),
        ]
        for rerank_on, learning_on, timeout_flag in modes:
            res = run_mode(cases, rerank_on, learning_on, timeout_flag)
            print(json.dumps(res, ensure_ascii=False))
    finally:
        habits.FILE = orig_habits_file
        ime.SETTINGS = orig_settings
        preferences.FILE = orig_pref_file
        learning.DATA = orig_learn_data
        learning.HISTORY = orig_learn_hist
        learning.LINK = orig_learn_link
        ime._worker = orig_worker
