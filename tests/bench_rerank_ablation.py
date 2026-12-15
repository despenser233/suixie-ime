"""Paired ablation benchmark for rerank.py rules (following Claude & Codex protocol).

Measures per-rule and paired-group ablation against the all-on baseline:
  - fired: how many cases the rule actually fired in baseline
  - changed_t1 / changed_t5: cases where top-1 / top-5 changed
  - b: wrong -> right when rule is turned OFF (rule hurt)
  - c: right -> wrong when rule is turned OFF (rule helped)
  - net (c - b) + concrete regression list ("学坏清单") + P95 latency
"""
import math
import time

import _paths
_paths.setup()
from input_methods.suixie import rerank
import test_context_correction as tcc


def _build_cases():
    """Build deterministic grouped cases covering all 6 rule surfaces (synthetic only)."""
    cases = []

    # 1. Context-scoped correction + unilateral preservation (18 cases)
    # Build a pre-trained memory reproducing 1 undo-corrected pick in context A + 1 pick in context B.
    mem_ctx = rerank.PersonalMemory()
    t = 1000.0
    for code, page, (a1, a2, wa), (b1, b2, wb) in tcc.AMBIGUOUS_PAIRS:
        mem_ctx.record(code, page[0], a1, now=t)
        mem_ctx.unrecord(code, page[0], a1)
        mem_ctx.record(code, wa, a1, now=t + 0.5)
        mem_ctx.record(code, wb, b1, now=t + 2.0)
        t += 15.0
    # Unilateral 3x correction case
    mem_uni = rerank.PersonalMemory()
    t_u = 3000.0
    for _ in range(3):
        mem_uni.record('mx', '模型', '这个问题很', now=t_u)
        mem_uni.unrecord('mx', '模型', '这个问题很')
        mem_uni.record('mx', '明显', '这个问题很', now=t_u + 0.5)
        t_u += 10.0

    for code, page, (a1, a2, wa), (b1, b2, wb) in tcc.AMBIGUOUS_PAIRS:
        pre = ' '.join(code)
        cases.append(('ctx_corr', code, [], page, False, a2, mem_ctx, True, t, pre, wa))
        cases.append(('ctx_corr', code, [], page, False, b2, mem_ctx, True, t, pre, wb))
    uni_page = ['模型', '明显', '面向', '描写', '民心']
    cases.append(('ctx_corr', 'mx', [], uni_page, False, '你看这个问题很', mem_uni, True, t_u, 'm x', '明显'))
    cases.append(('ctx_corr', 'mx', [], uni_page, False, '最近在研究人工智能', mem_uni, True, t_u, 'm x', '模型'))

    # 2. Single-initial 'd'/'w'/'s' (9 cases)
    mem_d = rerank.PersonalMemory()
    mem_d.restore_code_counts([('d', '的', 41)])
    rime_d = ['的', '到', '大', '地', '但', '得', '对', '多']
    cases.append(('single_init', 'd', [['打', 0.048], ['打的', 0.015], ['的', 0.005]], rime_d, False, '你', mem_d, True, t, 'd', '的'))
    cases.append(('single_init', 'd', [['都', 0.25], ['的', 0.01], ['对', 0.10]], rime_d, False, '我觉得这个', mem_d, True, t, 'd', '的'))
    cases.append(('single_init', 'd', [['都', 0.40], ['的', 0.01], ['对', 0.10]], rime_d, False, '我觉得这个', mem_d, True, t, 'd', '都'))
    cases.append(('single_init', 'd', [['对', 0.35], ['大', 0.05]], rime_d, False, '我觉得', None, False, t, 'd', '对'))
    cases.append(('single_init', 'd', [['的时候', 0.05], ['的', 0.002]], rime_d, False, '这是我', None, False, t, 'd', '的'))
    cases.append(('single_init', 'd', [[' do', 0.03]], rime_d, False, '这是我', None, False, t, 'd', '的'))
    cases.append(('single_init', 'w', [[' wo', 0.03]], ['我', '为', '无', '问', '完'], False, '这是我', None, False, t, 'w', '我'))
    cases.append(('single_init', 's', [[' so', 0.03]], ['是', '说', '上', '时', '所'], False, '这是我', None, False, t, 's', '是'))
    cases.append(('single_init', 'd', [[' do', 0.03]], rime_d, False, 'I want to ', None, False, t, 'd', 'do'))

    # 3. Low-confidence abbreviated pinyin (triggers low_conf_fallback < 0.10 and rime_top5_guard < 0.35) (10 cases)
    low_noise_ai = [['完全无关', 0.0002], ['噪声甲', 0.00018], ['噪声乙', 0.00017], ['噪声丙', 0.00016], ['噪声丁', 0.00015]]
    for code, rime_page, target in [
        ('wjd', ['我觉得', '文具店', '文件袋', '我家都', '未决定'], '我觉得'),
        ('sm', ['什么', '说明', '生命', '上面', '扫码'], '什么'),
        ('ky', ['可以', '开源', '考验', '科研', '可用'], '可以'),
        ('xz', ['现在', '选择', '下载', '新增', '校长'], '现在'),
        ('rgzn', ['人工智能', '如果只能', '人格尊严', '人各自然', '人工指南'], '人工智能'),
    ]:
        cases.append(('low_conf', code, low_noise_ai, rime_page, False, '今天讨论一下', None, False, t, ' '.join(code), target))

    # Medium-low confidence (0.10 < conf < 0.35) where AI pushes 5 other matching words above Rime #1
    mid_low_cases = [
        ('wjd', [['文具店', 0.003], ['文件袋', 0.0028], ['未决定', 0.0026], ['我家都', 0.0025], ['挖掘到', 0.0024]],
         ['我觉得', '文具店', '文件袋', '未决定', '我家都'], '我觉得'),
        ('sm', [['说明', 0.003], ['生命', 0.0028], ['上面', 0.0026], ['扫码', 0.0025], ['书面', 0.0024]],
         ['什么', '说明', '生命', '上面', '扫码'], '什么'),
        ('ky', [['开源', 0.003], ['考验', 0.0028], ['科研', 0.0026], ['可用', 0.0025], ['跨越', 0.0024]],
         ['可以', '开源', '考验', '科研', '可用'], '可以'),
        ('xz', [['选择', 0.003], ['下载', 0.0028], ['新增', 0.0026], ['校长', 0.0025], ['限制', 0.0024]],
         ['现在', '选择', '下载', '新增', '校长'], '现在'),
        ('js', [['介绍', 0.003], ['计算', 0.0028], ['角色', 0.0026], ['结束', 0.0025], ['建设', 0.0024]],
         ['技术', '介绍', '计算', '角色', '结束'], '技术'),
    ]
    for code, ai_items, rime_page, target in mid_low_cases:
        cases.append(('top5_guard', code, ai_items, rime_page, False, '我觉得', None, False, t, ' '.join(code), target))

    # 4. Proper noun paired conflict (same code: user wants Chinese vs user wants English proper noun) (12 cases)
    proper_pairs = [
        ('qwen', 'q wen', ['请问', '全文', '趣味', '气温', '权威'], '请问', 'Qwen'),
        ('gpt', 'g p t', ['高频头', '高平台', '供配电', '钢平台', '广电厅'], '高频头', 'GPT'),
        ('glm', 'g l m', ['管理模式', '规律吗', '过来看', '高灵敏', '隔离门'], '管理模式', 'GLM'),
        ('rtx', 'r t x', ['任天行', '热塑性', '人体学', '润肤霜', '软通信'], '任天行', 'RTX'),
        ('git', 'g i t', ['给他', '固体', '个体', '钢铁', '沟通'], '给他', 'Git'),
        ('cuda', 'cu da', ['粗大', '促达', '猝打', '醋大', '粗打'], '粗大', 'CUDA'),
    ]
    for code, pre, rime_page, zh_target, en_target in proper_pairs:
        # Pair A: user wants Chinese (target must stay #1, not evicted)
        cases.append(('proper_zh', code, [], rime_page, False, '今天我们聊', None, False, t, pre, zh_target))
        # Pair B: user wants English proper noun (target must appear in Top-5 / Top-2)
        cases.append(('proper_en', code, [], rime_page, False, '我觉得这个', None, False, t, pre, en_target))

    # 5. EN-ZH switching (8 cases)
    for ctx, code, rime_page, ai_items, target in [
        ('这个 API ', 'de', ['的', '得', '地'], [['the', 0.04], ['的', 0.05]], '的'),
        ('用 Python ', 'shi', ['是', '时', '使'], [['is', 0.04], ['是', 0.06]], '是'),
        ('看 GitHub ', 'shang', ['上', '商', '伤'], [['上', 0.08]], '上'),
        ('训练 LoRA ', 'de', ['的', '得', '地'], [['的', 0.05]], '的'),
        ('I want to ', 'go', ['过', '国', '果'], [['go', 0.30]], 'go'),
        ('I want to ', 'he', ['和', '很', '河'], [['he', 0.25]], 'he'),
        ('Hello, ', 'my', ['没有', '满意', '美元'], [['my', 0.28]], 'my'),
        ('use Python ', 'to', ['头', '投', '透'], [['to', 0.35]], 'to'),
    ]:
        cases.append(('en_zh', code, ai_items, rime_page, False, ctx, None, False, t, code, target))

    # 6. Daily Chinese full/syllable (6 cases)
    for code, rime_page, ai_items, syl, target in [
        ('de', ['的', '地', '得', '德', '底'], [['Dear', 0.12]], True, '的'),
        ('wo', ['我', '握', '窝', '卧', '喔'], [['work', 0.10]], True, '我'),
        ('ni', ['你', '拟', '泥', '逆', '妮'], [['nice', 0.08], ['你', 0.06]], True, '你'),
        ('shi', ['是', '时', '事', '实', '市'], [['是', 0.18], ['事', 0.05]], True, '是'),
        ('bu', ['不', '步', '部', '布', '补'], [['不', 0.22], ['部', 0.04]], True, '不'),
        ('zhe', ['这', '着', '者', '折', '哲'], [['这', 0.15], ['着', 0.04]], True, '这'),
    ]:
        cases.append(('daily_zh', code, ai_items, rime_page, syl, '我觉得', None, False, t, code, target))

    return cases


def _eval_config(cases, rules=None):
    stats = {}
    results = []
    latencies = []
    for grp, code, ai_items, rime_page, syl, ctx, mem, learn, now, pre, target in cases:
        t0 = time.perf_counter()
        out = rerank.rerank(
            ai_items, rime_page, code=code, syllable=syl, count=5,
            context=ctx, memory=mem, learning_on=learn, now=now,
            dynamic=True, preedit=pre, rules=rules, stats=stats,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        words = [x[0].lstrip() if isinstance(x, list) else x.lstrip() for x in out]
        results.append((grp, code, ctx, target, words))
    p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
    return results, stats, p95


def main():
    cases = _build_cases()
    base_res, base_stats, base_p95 = _eval_config(cases, rules=None)
    base_t1 = sum(1 for _, _, _, tgt, ws in base_res if ws and ws[0] == tgt)
    base_t5 = sum(1 for _, _, _, tgt, ws in base_res if tgt in ws[:5])
    print(f"BASELINE (N={len(cases)}): Top1={base_t1}/{len(cases)} ({base_t1/len(cases):.1%}), Top5={base_t5}/{len(cases)} ({base_t5/len(cases):.1%}), P95={base_p95:.4f}ms")
    print(f"BASELINE rule firings: {base_stats}\n")

    ablations = [
        ('off: ctx_bonus', {'ctx_bonus': False}, 'ctx_bonus'),
        ('off: ctx_bonus+ctx_base', {'ctx_bonus': False, 'ctx_base': False}, 'ctx_bonus'),
        ('off: low_conf_fallback', {'low_conf_fallback': False}, 'low_conf_fallback'),
        ('off: rime_top5_guard', {'rime_top5_guard': False}, 'rime_top5_guard'),
        ('off: low_conf+top5_guard', {'low_conf_fallback': False, 'rime_top5_guard': False}, 'low_conf_fallback'),
        ('off: proper_insert', {'proper_insert': False}, 'proper_insert'),
        ('on:  simple_conf', {'simple_conf': True}, None),
    ]

    header = f"{'Experiment':<26} | {'Fired':>5} | {'ChgT1':>5} | {'b1':>3} | {'c1':>3} | {'NetT1':>5} | {'b5':>3} | {'c5':>3} | {'NetT5':>5} | {'P95ms':>6}"
    print(header)
    print('-' * len(header))

    for name, cfg, stat_key in ablations:
        res, _, p95 = _eval_config(cases, rules=cfg)
        fired = base_stats.get(stat_key, 0) if stat_key else len(cases)
        chg_t1 = 0
        b1 = c1 = b5 = c5 = 0
        bad_list = []
        for (grp, code, ctx, tgt, b_ws), (_, _, _, _, a_ws) in zip(base_res, res):
            b_top = b_ws[0] if b_ws else ''
            a_top = a_ws[0] if a_ws else ''
            if b_top != a_top:
                chg_t1 += 1
            b_ok1, a_ok1 = (b_top == tgt), (a_top == tgt)
            if not b_ok1 and a_ok1:
                b1 += 1
            elif b_ok1 and not a_ok1:
                c1 += 1
                bad_list.append((grp, code, tgt, a_top, 'Top1'))
            b_ok5, a_ok5 = (tgt in b_ws[:5]), (tgt in a_ws[:5])
            if not b_ok5 and a_ok5:
                b5 += 1
            elif b_ok5 and not a_ok5:
                c5 += 1
                bad_list.append((grp, code, tgt, a_ws[:3], 'Top5'))
        print(f"{name:<26} | {fired:>5} | {chg_t1:>5} | {b1:>3} | {c1:>3} | {c1-b1:>+5} | {b5:>3} | {c5:>3} | {c5-b5:>+5} | {p95:>6.4f}")
        if bad_list:
            sample = ', '.join(f"{g}:{cd}({t}->{w}[{k}])" for g, cd, t, w, k in bad_list[:4])
            print(f"   regressions({len(bad_list)}): {sample}")


if __name__ == '__main__':
    main()
