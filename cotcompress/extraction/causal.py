"""Teacher-forced scores and token-to-step alignment from cot_prune_extraction_base."""

from __future__ import annotations
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from .selection import StepScore


def encode_text(tok, text: str):
    return tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)


@torch.no_grad()
def token_scores_entropy_or_surprisal(model, tok, full_text: str, scoring: str = "entropy"):
    """
    对 full_text 做一次前向，返回每个 label 位置的 token 分数（[L-1] tensor）与对应的 offsets（对齐 labels，即 token[1:]）
    scoring: "entropy"（真·Shannon 熵）或 "surprisal"
    """
    enc = encode_text(tok, full_text)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    offsets = enc["offset_mapping"][0].tolist()  # 对应 input_ids 的每个 token

    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits[:, :-1, :]  # 预测下一个 token 的分布，对齐 labels=input_ids[:,1:]
    log_probs = F.log_softmax(logits, dim=-1)

    if scoring == "entropy":
        # H = -sum(p log p)
        probs = torch.exp(log_probs)
        scores = (torch.logsumexp(logits, dim=-1) - (probs * logits).sum(dim=-1)).squeeze(0)
    elif scoring == "surprisal":
        labels = input_ids[:, 1:]
        scores = (-log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)).squeeze(0)
    else:
        raise ValueError("scoring must be 'entropy' or 'surprisal'")

    # labels 对齐的 offsets 是 token[1:] 的 offsets
    label_offsets = offsets[1:]
    return scores, label_offsets, enc


def map_token_scores_to_cot_steps(
    scores: torch.Tensor,
    label_offsets: List[Tuple[int, int]],
    full_text: str,
    cot_char_span: Tuple[int, int],
    steps: List[str],
    step_spans_in_cot: List[Tuple[int, int]],
) -> List[StepScore]:
    """
    将 token 分数（对齐 labels）映射到 CoT 步骤：每步取该步内 token 分数的均值
    """

    def _overlap(a0, a1, b0, b1):
        return not (a1 <= b0 or b1 <= a0)

    def locate_step(center: int, spans: List[Tuple[int, int]]) -> int:
        for k, (a, b) in enumerate(spans):
            if a <= center < b:
                return k
        return 0 if center < spans[0][0] else len(spans) - 1

    start_char, end_char = cot_char_span
    # 取落在 CoT 内的 label 索引, 筛选cot范围内的token
    idx_in_cot = []
    rel_offsets = []
    for i, (s, e) in enumerate(label_offsets):
        if s == e:  # 可能是特殊 token
            continue
        if _overlap(s, e, start_char, end_char):
            idx_in_cot.append(i)
            rel_offsets.append((max(0, s - start_char), min(e - start_char, end_char - start_char)))

    # 若没对齐上，兜底：把全段都看作 CoT（保守）
    if not idx_in_cot:
        idx_in_cot = list(range(len(label_offsets)))
        rel_offsets = [(s, e) for (s, e) in label_offsets]

    # # 为每个 token 找它属于哪个步（基于字符相对偏移）
    # def locate_step(rel_s: int, spans: List[Tuple[int,int]]) -> int:
    #     for k, (a, b) in enumerate(spans):
    #         if rel_s >= a and rel_s < b:
    #             return k
    #     # 边界情况：落在空白或边缘，尽量归到最近一步
    #     if rel_s < spans[0][0]:
    #         return 0
    #     return len(spans) - 1

    step_vals: List[List[float]] = [[] for _ in steps] if steps else [[]]
    for li, (rel_s, rel_e) in zip(idx_in_cot, rel_offsets):
        if steps:
            center = (rel_s + rel_e) // 2
            k = locate_step(center, step_spans_in_cot)
        else:
            k = 0
        val = float(scores[li].item())
        step_vals[k].append(val)

    step_scores: List[StepScore] = []
    if not steps:
        # 若没有切出步，直接把整段 CoT 当作一步
        whole = full_text[start_char:end_char].strip()
        mean_score = float(np.mean(step_vals[0])) if step_vals[0] else 0.0
        step_scores.append(StepScore(index=0, step=whole, score=mean_score))
        return step_scores

    for i, s in enumerate(steps):
        vals = step_vals[i]
        global_med = float(np.median([v for arr in step_vals for v in arr])) if any(step_vals) else 0.0
        score = float(np.mean(vals)) if vals else global_med
        # score = float(np.mean(vals)) if vals else 0.0
        step_scores.append(StepScore(index=i, step=s, score=score))

    return step_scores
