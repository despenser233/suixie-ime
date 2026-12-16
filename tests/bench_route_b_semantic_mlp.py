"""Route B offline prototype: Lightweight 2-layer Semantic MLP Preference Head.

Tests Codex's exact 4-way ablation protocol:
  1. Same-suffix (2/4/6-char identical tail), different-meaning contexts:
     PersonalMemory collides on the identical tail, while a semantic head reading
     previous words' representations can disambiguate unseen test contexts.
  2. Novel unseen collocations (zero PersonalMemory suffix match):
     Tests domain/semantic generalization to completely new sentences.
  3. Separately compares TWO representations from real Qwen3.5-0.8B-Base:
     - Frozen Static Token Embeddings (mean of last k context tokens, no transformer forward)
     - Contextualized Hidden States (last-layer hidden state h_t from forward pass)
  4. 4-way matrix (5 random seeds for MLP):
     (1) Memory OFF + Semantic OFF
     (2) Memory ON  + Semantic OFF
     (3) Memory OFF + Semantic ON
     (4) Memory ON  + Semantic ON  (must beat #2 to justify integration!)
"""
import math
import os
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

import numpy as np

import _paths
_paths.setup()
from input_methods.suixie import rerank

ROOT = Path(__file__).resolve().parent.parent


# Group 1: Identical 6-char tail, opposite meanings (8 ambiguous codes x 2 meanings = 16 pairs).
# Train sentences and test sentences have COMPLETELY DIFFERENT prefixes, but share the EXACT same 6-char tail!
SAME_SUFFIX_PAIRS = [
    # (code, page, suffix, (train_a_list, test_a, word_a), (train_b_list, test_b, word_b))
    ('mx', ['明显', '模型', '冒险', '梦想', '明星'], '现在看这个',
     (['我用显卡微调本地大语言，现在看这个', '刚把量化参数加载进显存，现在看这个'],
      '昨天训练完的神经网络权重，现在看这个', '模型'),
     (['这件白衬衫上的油渍太重，现在看这个', '路口路灯坏了以后非常黑，现在看这个'],
      '墙面掉漆留下的色差很大，现在看这个', '明显')),
    ('sj', ['时间', '数据', '设计', '世界', '手机'], '一定要先看',
     (['排查线上数据库慢查询，一定要先看', '训练之前清洗标注样本，一定要先看'],
      '分析接口监控报表和日志，一定要先看', '数据'),
     (['明天早上九点要赶高铁，一定要先看', '安排好本周会议和日程，一定要先看'],
      '预约挂号和电影开场前，一定要先看', '时间')),
    ('js', ['结束', '技术', '介绍', '计算', '角色'], '最重要的还是',
     (['做底层编译器和内核开发，最重要的还是', '攻克芯片光刻和算法难题，最重要的还是'],
      '打磨分布式系统架构能力，最重要的还是', '技术'),
     (['整场足球决赛踢到加时，最重要的还是', '这次漫长的谈判快要收尾，最重要的还是'],
      '晚会压轴节目唱完之后，最重要的还是', '结束')),
    ('gj', ['工具', '关键', '感觉', '国家', '改进'], '大家都在找',
     (['定位线上崩溃核心根因，大家都在找', '这道数学压轴题的突破口，大家都在找'],
      '决定比赛胜负的核心节点，大家都在找', '关键'),
     (['写脚本自动化批量处理，大家都在找', '修电脑拆机和装系统时，大家都在找'],
      '提升日常办公效率的软件，大家都在找', '工具')),
    ('xx', ['消息', '学习', '信息', '谢谢', '详细'], '每天都需要',
     (['备考研究生刷真题笔记，每天都需要', '搞强化训练和课程复习，每天都需要'],
      '看论文练代码提升专业课，每天都需要', '学习'),
     (['打开微信和邮件看通知，每天都需要', '群里同事发来最新动态，每天都需要'],
      '刷手机回复朋友发来的新，每天都需要', '消息')),
    ('cl', ['材料', '策略', '处理', '成立', '车辆'], '提前准备好',
     (['做量化交易和博弈对局，提前准备好', '优化搜索排序和召回方案，提前准备好'],
      '应对市场波动的防守打法，提前准备好', '策略'),
     (['去银行办签证和报销单，提前准备好', '木工装修买板材和水泥，提前准备好'],
      '实验室采购耗材和试剂前，提前准备好', '材料')),
    ('jc', ['基础', '检查', '进程', '坚持', '集成'], '上线之前要',
     (['写完代码跑单测和巡检，上线之前要', '飞机起飞前排查安全隐患，上线之前要'],
      '核对配置清单和异常日志，上线之前要', '检查'),
     (['学高数和数据结构入门，上线之前要', '盖高楼打地基不能偷懒，上线之前要'],
      '把底层原理和基本功打牢，上线之前要', '基础')),
    ('fg', ['风格', '分工', '覆盖', '返工', '风光'], '最好先统一',
     (['五个人协作开发大项目，最好先统一', '明确前后端和测试职责，最好先统一'],
      '团队排期和各自负责模块，最好先统一', '分工'),
     (['做海报排版和界面配色，最好先统一', '全屋装修选北欧或极简，最好先统一'],
      '文章语气和视觉设计调性，最好先统一', '风格')),
]

# Group 2: Novel unseen collocations (different suffixes at test time, zero PersonalMemory context hit!)
NOVEL_COLLOCATION_TESTS = [
    # (code, page, test_ctx, target)
    ('mx', ['明显', '模型', '冒险', '梦想', '明星'], '刚下载了开源权重准备部署本地', '模型'),
    ('mx', ['明显', '模型', '冒险', '梦想', '明星'], '擦完眼镜之后视野清晰多了非常', '明显'),
    ('sj', ['时间', '数据', '设计', '世界', '手机'], '导出表格统计每个月的用户留存', '数据'),
    ('sj', ['时间', '数据', '设计', '世界', '手机'], '定个闹钟提醒我下午三点准时看', '时间'),
    ('js', ['结束', '技术', '介绍', '计算', '角色'], '这家实验室长期深耕人工智能核心', '技术'),
    ('js', ['结束', '技术', '介绍', '计算', '角色'], '铃声响起大家收拾书包准备放学', '结束'),
    ('gj', ['工具', '关键', '感觉', '国家', '改进'], '找到故障源头才是解决问题的最', '关键'),
    ('gj', ['工具', '关键', '感觉', '国家', '改进'], '推荐几款好用的截图和录屏小', '工具'),
    ('xx', ['消息', '学习', '信息', '谢谢', '详细'], '暑假报名了英语口语班打算认真', '学习'),
    ('xx', ['消息', '学习', '信息', '谢谢', '详细'], '刚才手机震动了一下收到一条新', '消息'),
    ('cl', ['材料', '策略', '处理', '成立', '车辆'], '制定下一阶段的增长和投放运营', '策略'),
    ('cl', ['材料', '策略', '处理', '成立', '车辆'], '去政务大厅办户口记得带齐复印', '材料'),
]


def _l2_norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _extract_representations(model_dir, texts, words, static_window=8):
    """Extract both frozen static token embeddings (last k tokens) and contextualized hidden states."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16,
        device_map='cuda', use_kernels=False, attn_implementation='sdpa',
    )
    model.eval()
    emb_table = model.get_input_embeddings().weight.detach().float().cpu().numpy()

    def _static_vec(text, window=static_window):
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            return np.zeros(emb_table.shape[1], dtype=np.float32)
        ids = ids[-window:]
        # Linearly decaying recency weights over last k tokens
        w = np.linspace(0.5, 1.0, len(ids), dtype=np.float32)
        v = (emb_table[ids] * w[:, None]).sum(axis=0) / w.sum()
        return _l2_norm(v.astype(np.float32))

    word_embs = {w: _static_vec(w, window=4) for w in words}
    ctx_static = {t: _static_vec(t, window=static_window) for t in texts}

    ctx_hidden = {}
    with torch.no_grad():
        for t in texts:
            ids = tok.encode(t, add_special_tokens=True)
            inp = torch.tensor([ids], dtype=torch.long, device='cuda')
            out = model.model(input_ids=inp, use_cache=False)
            h = out.last_hidden_state[0, -1].float().cpu().numpy()
            ctx_hidden[t] = _l2_norm(h.astype(np.float32))

    del model
    torch.cuda.empty_cache()
    return ctx_static, ctx_hidden, word_embs


class SemanticMLPHead:
    """Bilinear 2-layer MLP preference head: delta(h_ctx, e_w) = (W2 @ tanh(W1 @ h_ctx)) . (P @ e_w).

    Why multiplicative/bilinear instead of additive tanh(Wc h_ctx + Ww e_w)?
    With small weights near 0, an additive MLP is nearly linear so h_ctx cancels out in
    pairwise differences s(h_ctx, e+) - s(h_ctx, e-). Projecting h_ctx through a 2-layer MLP
    into the candidate embedding subspace and taking dot product preserves context interaction
    from step 1, while keeping W2 zero-initialized (starts at exact 0.0 delta).
    """

    def __init__(self, dim, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.hidden = hidden
        self.proj_dim = proj_dim
        self.lr = lr
        self.l2 = l2
        self.max_delta = max_delta
        # Random orthogonal-ish Johnson-Lindenstrauss projection for candidate embeddings (frozen)
        self.P = (rng.normal(0.0, 1.0 / math.sqrt(proj_dim), size=(proj_dim, dim))).astype(np.float32)
        # 2-layer MLP mapping h_ctx -> predicted candidate vector in proj_dim
        self.w1 = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(hidden, dim)).astype(np.float32)
        self.w1_0 = self.w1.copy()
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = np.zeros((proj_dim, hidden), dtype=np.float32)

    def _predict_vec(self, h_ctx):
        z = np.tanh(self.w1 @ h_ctx + self.b1)  # (H,)
        pred = self.w2 @ z  # (P,)
        return pred, z

    def score_page(self, h_ctx, word_vecs):
        pred, _ = self._predict_vec(h_ctx)  # (P,) computed ONCE per page
        E = np.stack(word_vecs, axis=0)  # (C, D)
        V = E @ self.P.T  # (C, P)
        s = V @ pred  # (C,)
        return np.clip(s, -self.max_delta, self.max_delta)

    def update(self, h_ctx, e_pos, e_neg, weight=1.0):
        pred, z = self._predict_vec(h_ctx)
        v_diff = self.P @ (e_pos - e_neg)  # (P,)
        margin = float(pred @ v_diff)
        sig = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, margin))))
        coef = self.lr * weight * sig

        old_w2 = self.w2.copy()
        # d(margin)/d(w2) = outer(v_diff, z)
        dw2 = np.clip(coef * np.outer(v_diff, z) - self.lr * self.l2 * self.w2, -0.08, 0.08)
        self.w2 += dw2

        # Backprop to w1, b1
        dz = (old_w2.T @ v_diff) * (1.0 - z * z)  # (H,)
        self.b1 += np.clip(coef * dz - self.lr * self.l2 * self.b1, -0.05, 0.05)
        self.w1 += np.clip(coef * np.outer(dz, h_ctx) - self.lr * self.l2 * (self.w1 - self.w1_0), -0.05, 0.05)


def _train_memory_and_head(ctx_vecs, word_embs, seed=0, epochs=12):
    """Train both PersonalMemory and SemanticMLPHead on the exact same 32 training events."""
    mem = rerank.PersonalMemory()
    dim = next(iter(ctx_vecs.values())).shape[0]
    head = SemanticMLPHead(dim=dim, hidden=64, proj_dim=64, lr=0.25, l2=0.005, max_delta=0.35, seed=seed)

    # Record training pairs into PersonalMemory once (realistic single-pass typing history)
    t = 1000.0
    train_events = []
    for code, page, _suf, (tr_a, _te_a, wa), (tr_b, _te_b, wb) in SAME_SUFFIX_PAIRS:
        for ctx_a in tr_a:
            mem.record(code, wa, ctx_a, now=t)
            train_events.append((ctx_a, wa, wb))
            t += 5.0
        for ctx_b in tr_b:
            mem.record(code, wb, ctx_b, now=t)
            train_events.append((ctx_b, wb, wa))
            t += 5.0

    # Train lightweight MLP head on the 32 preference pairs (offline / mini-replay)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(train_events))
        for idx in order:
            ctx, w_pos, w_neg = train_events[idx]
            head.update(ctx_vecs[ctx], word_embs[w_pos], word_embs[w_neg], weight=1.0)

    return mem, head, t + 10.0


def _eval_4way(test_cases, mem, head, ctx_vecs, word_embs, now, use_mem, use_sem):
    t1 = t5 = 0
    latencies = []
    for code, page, ctx, target in test_cases:
        out = rerank.rerank(
            [], page, code=code, syllable=False, count=5,
            context=ctx, memory=(mem if use_mem else None),
            learning_on=use_mem, now=now, dynamic=True, preedit=' '.join(code),
        )
        cands = [x[0].lstrip() if isinstance(x, list) else x.lstrip() for x in out]
        base_scores = [1.0 - 0.12 * i for i in range(len(cands))]

        t0 = time.perf_counter()
        if use_sem and head is not None and cands:
            wvecs = [word_embs[w] for w in cands]
            deltas = head.score_page(ctx_vecs[ctx], wvecs)
            scores = [b + float(d) for b, d in zip(base_scores, deltas)]
            order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
            ranked = [cands[i] for i in order]
        else:
            ranked = cands
        latencies.append((time.perf_counter() - t0) * 1000.0)

        if ranked and ranked[0] == target:
            t1 += 1
        if target in ranked[:5]:
            t5 += 1

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    return t1, t5, len(test_cases), p50, p95


def main():
    model_dir = ROOT / 'Qwen3.5-0.8B-Base'
    all_texts = set()
    all_words = set()
    same_suffix_tests = []
    for code, page, _suf, (tr_a, te_a, wa), (tr_b, te_b, wb) in SAME_SUFFIX_PAIRS:
        all_texts.update(tr_a)
        all_texts.update(tr_b)
        all_texts.add(te_a)
        all_texts.add(te_b)
        all_words.update(page)
        same_suffix_tests.append((code, page, te_a, wa))
        same_suffix_tests.append((code, page, te_b, wb))
    for code, page, te_ctx, tgt in NOVEL_COLLOCATION_TESTS:
        all_texts.add(te_ctx)
        all_words.update(page)

    print(f"Extracting Qwen3.5-0.8B-Base static embeddings & hidden states for {len(all_texts)} texts, {len(all_words)} words...", flush=True)
    t0 = time.perf_counter()
    ctx_static, ctx_hidden, word_embs = _extract_representations(model_dir, sorted(all_texts), sorted(all_words))
    print(f"Done in {time.perf_counter() - t0:.2f}s (dim={next(iter(word_embs.values())).shape[0]}).\n", flush=True)

    seeds = [0, 1, 2, 3, 4]
    for rep_name, ctx_vecs in [
        ('Frozen Static Embeddings (last 8 tokens, NO transformer forward)', ctx_static),
        ('Contextualized Hidden State (Qwen3.5-0.8B last layer h_t)', ctx_hidden),
    ]:
        print(f"=== Representation: {rep_name} ===")
        for suite_name, suite in [
            ('Group 1: Same-6char-Suffix Unseen Contexts (N=16)', same_suffix_tests),
            ('Group 2: Novel Unseen Collocations (N=12)', NOVEL_COLLOCATION_TESTS),
        ]:
            print(f"\n  [{suite_name}]")
            hdr = f"  {'Config':<34} | {'Top1 (5-seed)':<22} | {'Med T1':>8} | {'P50ms':>6} | {'P95ms':>6}"
            print(hdr)
            print('  ' + '-' * (len(hdr) - 2))
            for cfg_name, u_mem, u_sem in [
                ('(1) Memory OFF + Semantic OFF', False, False),
                ('(2) Memory ON  + Semantic OFF', True, False),
                ('(3) Memory OFF + Semantic ON', False, True),
                ('(4) Memory ON  + Semantic ON', True, True),
            ]:
                t1s = []
                p50s = []
                p95s = []
                n = len(suite)
                for s in seeds:
                    mem, head, now = _train_memory_and_head(ctx_vecs, word_embs, seed=s)
                    t1, _t5, n, p50, p95 = _eval_4way(suite, mem, head, ctx_vecs, word_embs, now, u_mem, u_sem)
                    t1s.append(t1)
                    p50s.append(p50)
                    p95s.append(p95)
                t1s_sorted = sorted(t1s)
                med = t1s_sorted[len(t1s_sorted) // 2]
                print(f"  {cfg_name:<34} | {str(t1s_sorted):<22} | {med:>2}/{n:<2} ({med/n:>3.0%}) | {sorted(p50s)[2]:>6.3f} | {sorted(p95s)[2]:>6.3f}")
        print()


if __name__ == '__main__':
    main()
