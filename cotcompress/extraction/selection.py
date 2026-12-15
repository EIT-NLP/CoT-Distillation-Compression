"""Original step selection, answer boundaries and protection rules."""

from __future__ import annotations
from typing import Iterable, List, Set, Tuple

import re
import numpy as np
from dataclasses import dataclass


@dataclass
class StepScore:
    index: int
    step: str
    score: float


@dataclass
class TokenInfo:
    span: Tuple[int, int]
    score: float
    token_id: int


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


def find_last_sentence_span_in_cot(cot_text: str, tokenizer=None) -> tuple[int, int]:
    """
    在 CoT 文本中，返回最后一句的字符区间 [start,end)（尽量保守）。
    规则：优先按中文/英文句末标点切分，其次按换行；都没有就保护最后 32 个 token。
    """
    text = cot_text.rstrip()
    if not text:
        return (0, 0)

    # 优先句末标点
    m = list(re.finditer(r"[。！？!?.](?=\s*$)", text))
    if m:
        last_punc = m[-1].start()
        prev = list(re.finditer(r"[。！？!?.]", text[:last_punc]))
        start = prev[-1].end() if prev else 0
        return (start, len(text))

    # # 再按换行
    # last_nl = text.rfind("\n")
    # if last_nl != -1:
    #     return (last_nl+1, len(text))

    # 兜底：保护最后 32 个 token（或 5%，取较大者）
    if tokenizer is None:
        # 没有 tokenizer 就保护最后 1/4
        return (len(text) * 3 // 4, len(text))

    tokens = tokenizer.encode(text, add_special_tokens=False)
    keep_count = max(32, int(len(tokens) * 0.05))
    keep_count = min(keep_count, len(tokens))

    if keep_count >= len(tokens):
        return (0, len(text))

    last_tokens = tokens[-keep_count:]
    last_text = tokenizer.decode(last_tokens, skip_special_tokens=True)
    start_pos = text.rfind(last_text)

    if start_pos == -1:
        return (len(text) * 3 // 4, len(text))

    return (start_pos, len(text))


def build_protected_spans(full_text: str, cot_span: tuple[int, int]) -> list[tuple[int, int]]:
    """
    在 <think>…</think> 区间内扫描，返回要保护的字符区间（相对 full_text 的 [start,end)）。
    保护项：
      - \boxed{...}
      - $...$ 或 $$...$$（若数据存在 TeX 数学包围符号）
      - 常见 LaTeX 宏：\frac, \sqrt, \cdot, \times, \le, \ge, \neq, \sum, \prod, \int, \lim, \sin, \cos, \tan, \log, \ln, \exp, \pi 等
      - 数字（含小数）
      - 算符/括号/常见数学符号
      - 最后一句（答案句）
    """
    s0, e0 = cot_span
    cot_text = full_text[s0:e0]
    spans = []

    # 1) \boxed{...}
    for m in re.finditer(r"\\boxed\s*\{[^}]*\}", cot_text):
        spans.append((s0 + m.start(), s0 + m.end()))

    # 2) $...$ 和 $$...$$（可选：若你的数据没有 $ 符号，可以注释此段）
    for m in re.finditer(r"\$\$.*?\$\$|\$.*?\$", cot_text, flags=re.S):
        spans.append((s0 + m.start(), s0 + m.end()))

    # 3) 常见 LaTeX 宏
    for m in re.finditer(
        r"\\(frac|sqrt|cdot|times|pm|div|le|ge|neq|approx|sum|prod|int|lim|sin|cos|tan|log|ln|exp|pi|alpha|beta|gamma|ldots|cdots)\b",
        cot_text,
    ):
        spans.append((s0 + m.start(), s0 + m.end()))

    # 4) 数字（含小数/科学计数法的简化匹配）
    for m in re.finditer(r"\d+(?:\.\d+)?", cot_text):
        spans.append((s0 + m.start(), s0 + m.end()))

    # 5) 运算符/括号/常见数学符号（可根据数据再扩充）
    op_chars = r"=+\-*/^_%(){}\[\]<>×÷≤≥≠≈·⋅∑∏∫√∞π"
    for m in re.finditer(rf"[{re.escape(op_chars)}]", cot_text):
        spans.append((s0 + m.start(), s0 + m.end()))

    # 6) 最后一句（作为“答案句”保护）
    a, b = find_last_sentence_span_in_cot(cot_text)
    if b > a:
        spans.append((s0 + a, s0 + b))

    # 合并区间，减少碎片
    if not spans:
        return []
    spans.sort()
    merged = []
    cs, ce = spans[0]
    for s, e in spans[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged


def interval_hits(span: Tuple[int, int], intervals: List[Tuple[int, int]]) -> bool:
    s, e = span
    if not intervals:
        return False
    for a, b in intervals:
        if b <= s:
            continue
        if e <= a:
            break
        return True
    return False


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    sorted_spans = sorted(intervals)
    if not sorted_spans:
        return []
    merged = [list(sorted_spans[0])]
    for s, e in sorted_spans[1:]:
        last = merged[-1]
        if s <= last[1]:
            last[1] = max(last[1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]


def select_steps_with_percentile(
    steps: List[str],
    step_spans: List[Tuple[int, int]],
    cot_span: Tuple[int, int],
    step_scores: List[StepScore],
    prune_ratio: float,
    keep_head_tail: bool = True,
    protected_spans: Iterable[Tuple[int, int]] = (),
    *,
    keep_first: bool = False,
    keep_last: bool | None = None,
) -> Set[int]:
    n = len(steps)
    if n == 0:
        return set()
    reduce_rate = min(max(prune_ratio * 100.0, 0.0), 100.0)
    protected_set: Set[int] = set()
    s0, _ = cot_span
    merged_protection = merge_intervals(protected_spans)
    for idx, (a, b) in enumerate(step_spans):
        abs_span = (s0 + a, s0 + b)
        if interval_hits(abs_span, merged_protection):
            protected_set.add(idx)
    base_values = [ss.score for ss in step_scores if ss.index not in protected_set]
    if not base_values:
        threshold = float("-inf")
    else:
        threshold = np.percentile(base_values, reduce_rate + 1.0)
    keep: Set[int] = set(protected_set)
    # The historical positional flag forced only the last step, after scoring.
    if keep_first:
        keep.add(0)
    if keep_last is None:
        keep_last = keep_head_tail and n >= 2
    if keep_last:
        keep.add(n - 1)
    for ss in step_scores:
        if ss.index in keep:
            continue
        if ss.score > threshold:
            keep.add(ss.index)
    if not keep:
        keep.add(int(np.argmax([ss.score for ss in step_scores])))
    return keep


def find_last_sentence_span_by_line(cot_text: str) -> Tuple[int, int]:
    t = cot_text.rstrip()
    if not t:
        return (0, 0)
    m = list(re.finditer(r"[。！？!?](?=\s*$)", t))
    if m:
        last_p = m[-1].start()
        prev = list(re.finditer(r"[。！？!?]", t[:last_p]))
        start = prev[-1].end() if prev else 0
        return (start, len(t))
    last_nl = t.rfind("\n")
    if last_nl != -1:
        return (last_nl + 1, len(t))
    return (0, len(t))
