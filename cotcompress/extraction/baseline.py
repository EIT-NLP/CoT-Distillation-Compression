"""Single-trace random baseline from cot_prune_random.py."""

from __future__ import annotations
from typing import List, Optional, Tuple

import random
import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class StepScore:
    def __init__(self, index: int, step: str, score: float):
        self.index = index
        self.step = step
        self.score = score


def random_compress_cot_by_steps(
    step_scores: List[StepScore],
    prune_ratio: float,
    keep_head_tail: bool = True,
    random_seed: Optional[int] = None,
    *,
    keep_first: Optional[bool] = None,
    keep_last: Optional[bool] = None,
) -> str:
    """
    随机选择步骤进行剪枝，而不是基于分数
    """
    if random_seed is not None:
        random.seed(random_seed)

    if not step_scores:
        return ""

    n_steps = len(step_scores)
    n_keep = max(1, int(n_steps * (1 - prune_ratio)))

    if keep_first is not None or keep_last is not None:
        default = keep_head_tail and n_steps > 2
        force_first = default if keep_first is None else keep_first
        force_last = default if keep_last is None else keep_last
        forced = set()
        if force_first:
            forced.add(0)
        if force_last:
            forced.add(n_steps - 1)
        pool = [i for i in range(n_steps) if i not in forced]
        count = max(0, n_keep - len(forced))
        chosen = pool if count >= len(pool) else random.sample(pool, count)
        kept_steps = [step_scores[i] for i in sorted(forced.union(chosen))]
    elif keep_head_tail and n_steps > 2:
        # 保留首尾，随机选择中间步骤
        middle_steps = step_scores[1:-1]
        n_keep_middle = max(0, n_keep - 2)

        if n_keep_middle >= len(middle_steps):
            selected_middle = middle_steps
        else:
            selected_middle = random.sample(middle_steps, n_keep_middle)

        # 按原始顺序排序
        selected_middle.sort(key=lambda x: x.index)
        kept_steps = [step_scores[0]] + selected_middle + [step_scores[-1]]
    else:
        # 完全随机选择
        if n_keep >= n_steps:
            kept_steps = step_scores
        else:
            kept_steps = random.sample(step_scores, n_keep)
            kept_steps.sort(key=lambda x: x.index)

    return "\n\n".join(step.step for step in kept_steps)


def random_compress_cot_by_tokens(
    full_text: str,
    cot_span: Tuple[int, int],
    prune_ratio: float,
    replacement: str = "",
    random_seed: Optional[int] = None,
) -> str:
    """
    随机选择token进行剪枝
    """
    if random_seed is not None:
        random.seed(random_seed)

    start_char, end_char = cot_span
    prefix = full_text[: start_char + len(THINK_OPEN) + 1]  # 包含 <think>\n
    cot_content = full_text[start_char + len(THINK_OPEN) + 1 : end_char - 1]  # 不包含标签
    suffix = full_text[end_char - 1 :]  # 包含 \n</think>

    # 简单按空格分词（你可以根据需要改用更精确的tokenizer）
    tokens = cot_content.split()
    if not tokens:
        return full_text

    n_tokens = len(tokens)
    n_keep = max(1, int(n_tokens * (1 - prune_ratio)))

    if n_keep >= n_tokens:
        return full_text

    # 随机选择要保留的token索引
    keep_indices = sorted(random.sample(range(n_tokens), n_keep))

    # 构建新的token序列
    new_tokens = []
    for i in keep_indices:
        if new_tokens and replacement:
            # 如果有间隔且有替换符，添加替换符
            if i > keep_indices[keep_indices.index(i) - 1] + 1:
                new_tokens.append(replacement)
        new_tokens.append(tokens[i])

    new_cot_content = " ".join(new_tokens)
    return prefix + new_cot_content + suffix


def find_think_span(full_text: str) -> Tuple[int, int]:
    """
    返回 (<think> … </think>) 内部内容的字符起止下标（左闭右开）。
    若未找到，则返回 (0, len(full_text))。
    """
    m = re.search(r"(?is)<think>(.*?)</think>", full_text)
    if not m:
        return (0, len(full_text))
    return (m.start(1), m.end(1))


def build_full_text(
    question: str, cot_think: Optional[str], cot_full: Optional[str]
) -> Tuple[str, Tuple[int, int]]:
    """
    返回 full_text 以及 CoT 内容的字符范围（仅限 <think>…</think> 内部）
    - 优先使用 cot_full（若已包含 <think>…</think>）
    - 否则用 question + <think>\n + cot_think + \n</think> 拼装
    """
    if cot_full and THINK_OPEN in cot_full and THINK_CLOSE in cot_full:
        full = f"{question}\n{cot_full}"
        span = find_think_span(full)
        return full, span
    elif cot_think is not None:
        cot_block = f"{THINK_OPEN}\n{cot_think}\n{THINK_CLOSE}"
        full = f"{question}\n{cot_block}"
        # 计算 span：将 cot_block 拼到末尾，think-span 落在 question 后
        offset = len(f"{question}\n{THINK_OPEN}\n")
        span = (len(question) + 1 + len(THINK_OPEN) + 1, len(full) - len(THINK_CLOSE))
        # 更稳妥：直接正则
        span = find_think_span(full)
        return full, span
    else:
        # 没有 CoT，只返回问题整个作为“CoT”（兜底）
        return question, (0, len(question))


def split_steps(cot_text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    在原始 cot_text 上按空行分段，返回 (steps, spans_in_original_cot_text)
    spans 是相对于“原始 cot_text”的 [start, end)。
    """
    steps, spans = [], []
    i = 0
    n = len(cot_text)
    cur_start = None
    while i < n:
        # 找一行
        j = i
        while j < n and cot_text[j] != "\n":
            j += 1
        line = cot_text[i:j]
        newline_len = 1 if j < n and cot_text[j] == "\n" else 0

        # 判空行：只含空白
        if line.strip() == "":
            # 结束一个段落
            if cur_start is not None:
                steps.append(cot_text[cur_start:i].strip())
                spans.append((cur_start, i))
                cur_start = None
        else:
            if cur_start is None:
                cur_start = i
        i = j + newline_len

    if cur_start is not None:
        steps.append(cot_text[cur_start:n].strip())
        spans.append((cur_start, n))

    # 兜底
    steps = [s for s in steps if s]
    spans = [sp for s, sp in zip(steps, spans) if s]
    if not steps and cot_text.strip():
        return [cot_text.strip()], [(0, len(cot_text.strip()))]
    return steps, spans


def process_one_random(
    question: str,
    cot_think: Optional[str],
    cot_full: Optional[str],
    prune_ratio: float = 0.8,
    granularity: str = "step",
    token_replacement: str = "",
    prune_ratios_multi: Optional[List[float]] = None,
    random_seed: Optional[int] = None,
    *,
    keep_first: Optional[bool] = None,
    keep_last: Optional[bool] = None,
) -> dict:
    """
    随机剪枝版本的 process_one 函数
    """
    # 复用你的 build_full_text 逻辑
    full_text, cot_span = build_full_text(question, cot_think, cot_full)
    cot_text = full_text[cot_span[0] : cot_span[1]]

    if granularity == "step":
        # 切分步骤
        steps, spans = split_steps(cot_text)

        # 创建带随机分数的 StepScore 对象
        if random_seed is not None:
            random.seed(random_seed)

        step_scores = []
        for i, step in enumerate(steps):
            random_score = random.random()  # 0-1之间的随机分数
            step_scores.append(StepScore(index=i, step=step, score=random_score))

        def compress_with_ratio_step(ratio: float) -> str:
            return random_compress_cot_by_steps(
                step_scores,
                prune_ratio=ratio,
                random_seed=random_seed,
                keep_first=keep_first,
                keep_last=keep_last,
            )

        if prune_ratios_multi and len(prune_ratios_multi) > 0:
            uniq_sorted = sorted(set(prune_ratios_multi))
            compressed_multi = []
            for r in uniq_sorted:
                compressed = compress_with_ratio_step(r)
                compressed_multi.append(
                    {"ratio": float(r), "compressed_cot": f"{THINK_OPEN}\n{compressed}\n{THINK_CLOSE}"}
                )

            out = {
                "question": question,
                "cot_think": cot_text,
                "step_random_scores": [
                    {"index": ss.index, "step": ss.step, "score": ss.score} for ss in step_scores
                ],
                "compressed_cot_multi": compressed_multi,
            }
            return out
        else:
            compressed = compress_with_ratio_step(prune_ratio)
            out = {
                "question": question,
                "cot_think": cot_text,
                "step_random_scores": [
                    {"index": ss.index, "step": ss.step, "score": ss.score} for ss in step_scores
                ],
                "compressed_cot": f"{THINK_OPEN}\n{compressed}\n{THINK_CLOSE}",
            }
            return out

    elif granularity == "token":

        def compress_with_ratio_token(ratio: float) -> str:
            return random_compress_cot_by_tokens(
                full_text,
                cot_span,
                prune_ratio=ratio,
                replacement=token_replacement,
                random_seed=random_seed,
            )

        # 为了保持输出格式一致，也生成一些步骤信息
        steps, spans = split_steps(cot_text)
        if random_seed is not None:
            random.seed(random_seed)

        step_scores = []
        for i, step in enumerate(steps):
            random_score = random.random()
            step_scores.append(StepScore(index=i, step=step, score=random_score))

        if prune_ratios_multi and len(prune_ratios_multi) > 0:
            uniq_sorted = sorted(set(prune_ratios_multi))
            compressed_multi = []
            for r in uniq_sorted:
                compressed_full = compress_with_ratio_token(r)
                cot_part = compressed_full[
                    compressed_full.find(THINK_OPEN) : compressed_full.find(THINK_CLOSE)
                    + len(THINK_CLOSE)
                ]
                compressed_multi.append({"ratio": float(r), "compressed_cot": cot_part})

            out = {
                "question": question,
                "cot_think": cot_text,
                "step_random_scores": [
                    {"index": ss.index, "step": ss.step, "score": ss.score} for ss in step_scores
                ],
                "compressed_cot_multi": compressed_multi,
            }
            return out
        else:
            compressed_full = compress_with_ratio_token(prune_ratio)
            cot_part = compressed_full[
                compressed_full.find(THINK_OPEN) : compressed_full.find(THINK_CLOSE) + len(THINK_CLOSE)
            ]
            out = {
                "question": question,
                "cot_think": cot_text,
                "step_random_scores": [
                    {"index": ss.index, "step": ss.step, "score": ss.score} for ss in step_scores
                ],
                "compressed_cot": cot_part,
            }
            return out
    else:
        raise ValueError("granularity must be 'step' or 'token'")
