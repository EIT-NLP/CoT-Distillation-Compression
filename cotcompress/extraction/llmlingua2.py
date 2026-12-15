"""Original LLMLingua-2 window packing, classification and aggregation."""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from dataclasses import dataclass
import torch


@dataclass
class WordScore:
    span: Tuple[int, int]  # full_text 里的字符跨度
    p_keep: float


@dataclass
class TokenInfo:
    span: Tuple[int, int]
    score: float
    token_id: int


def score_words_in_span_windowed(
    full_text: str,
    span: Tuple[int, int],
    tok,
    model,
    max_length: Optional[int] = None,
    stride: int = 128,
    # NEW: 对齐 LLMLingua 的分段/打包
    chunk_end_tokens: Optional[List[str]] = None,  # 例如 ['.', '\\n']
    pad_allowance: int = 16,  # 预留 special tokens
    pool: str = "mean",  # 跨窗聚合: 'mean' 或 'max'
) -> Tuple[List[WordScore], List[TokenInfo]]:
    """
    只对 <think> 内文本做编码；先按 chunk_end_tokens 切“最小句段”，
    再贪心打包到不超 max_length-pad_allowance；单段过长时再 overflow+stride 做滑窗。
    对每个 chunk 前向，拿到 token 的 p(preserve)，聚合到 full_text 的绝对字符坐标，
    再按空白分词聚合为“词”并返回每词的 p_keep。
    """
    import re
    from collections import defaultdict

    assert hasattr(tok, "is_fast") and tok.is_fast, "请使用 fast tokenizer (use_fast=True)"
    s0, e0 = span
    cot_text = full_text[s0:e0]

    # 1) 设定窗口长度
    ml = max_length or getattr(tok, "model_max_length", 512)
    if ml is None or ml > 8192:
        ml = 512

    # 2) 按结束符切“最小句段”（包含结束符本身）
    def _split_min_segments_by_ends(text: str, ends: List[str]) -> List[Tuple[int, int]]:
        if not ends:
            return [(0, len(text))]
        ends = [("\n" if t == "\\n" else t) for t in ends]
        endset = set(ends)
        segs, start, i, L = [], 0, 0, len(text)
        while i < L:
            hit = False
            for tok in endset:
                if tok and text.startswith(tok, i):
                    segs.append((start, i + len(tok)))
                    start = i + len(tok)
                    i = start
                    hit = True
                    break
            if not hit:
                i += 1
        if start < L:
            segs.append((start, L))
        return segs

    min_segs_rel = _split_min_segments_by_ends(cot_text, chunk_end_tokens or [".", "\\n"])
    min_segs_abs = [(s0 + a, s0 + b) for (a, b) in min_segs_rel]

    # 3) 贪心打包最小句段到 chunk；单段过长时回退 overflow+stride
    def _enc_len(a, b):
        return len(tok(full_text[a:b], add_special_tokens=True).input_ids)

    chunks = []  # [("plain",(s,e))] 或 [("overflow", [(s,e),...])]
    cur = None
    limit = max(8, ml - pad_allowance)
    i = 0
    while i < len(min_segs_abs):
        s, e = min_segs_abs[i]
        seg_len = _enc_len(s, e)
        if seg_len > limit:
            # 段本身超长：overflow + stride
            enc = tok(
                full_text[s:e],
                return_offsets_mapping=True,
                add_special_tokens=True,
                truncation=True,
                max_length=ml,
                stride=min(stride, max(32, ml // 4)),
                return_overflowing_tokens=True,
            )
            subspans = []
            for k in range(len(enc["input_ids"])):
                offs = enc["offset_mapping"][k]
                valid = [(a, b) for (a, b) in offs if b > a]
                if not valid:
                    continue
                rs = min(a for a, b in valid)
                re_ = max(b for a, b in valid)
                subspans.append((s + rs, s + re_))
            if subspans:
                chunks.append(("overflow", subspans))
            i += 1
            continue
        # 贪心合并
        if cur is None:
            cur = [s, e]
        else:
            cand_s, cand_e = cur[0], e
            if _enc_len(cand_s, cand_e) <= limit:
                cur[1] = e
            else:
                chunks.append(("plain", tuple(cur)))
                cur = [s, e]
        i += 1
    if cur is not None:
        chunks.append(("plain", tuple(cur)))

    # 4) 对每个 chunk 前向，收集 token 级 (abs_span -> p_keep)
    id2label = getattr(model.config, "id2label", {0: "LABEL_0", 1: "LABEL_1"})
    idx_preserve = 1
    if isinstance(id2label, dict):
        for i, lab in id2label.items():
            if isinstance(lab, str) and "preserve" in lab.lower():
                idx_preserve = int(i)
                break

    token_map: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    token_id_map: Dict[Tuple[int, int], int] = {}

    def _forward_span(a, b):
        enc = tok(full_text[a:b], return_offsets_mapping=True, add_special_tokens=True)
        input_ids = torch.tensor([enc["input_ids"]], device=model.device)
        attn_mask = torch.tensor([enc["attention_mask"]], device=model.device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            p_keep = torch.softmax(out.logits, dim=-1)[0][:, idx_preserve].tolist()
        input_id_list = enc["input_ids"]
        for idx, ((os_, oe_), pk) in enumerate(zip(enc["offset_mapping"], p_keep)):
            if oe_ <= os_:  # special/空 token
                continue
            abs_s, abs_e = a + os_, a + oe_
            # clip 到 <think> 范围
            if abs_e <= s0 or abs_s >= e0:
                continue
            abs_s = max(abs_s, s0)
            abs_e = min(abs_e, e0)
            if abs_e > abs_s:
                token_map[(abs_s, abs_e)].append(float(pk))
                token_id_map.setdefault((abs_s, abs_e), int(input_id_list[idx]))

    for kind, payload in chunks:
        if kind == "plain":
            s, e = payload
            _forward_span(s, e)
        else:  # overflow
            for s, e in payload:
                _forward_span(s, e)

    if not token_map:
        return []

    # 5) 跨窗聚合同一 token：mean / max
    def _agg(vs):
        return sum(vs) / len(vs) if pool == "mean" else max(vs)

    token_entries_raw: List[Tuple[int, int, float, int]] = []
    for (s, e), vs in sorted(token_map.items(), key=lambda kv: kv[0][0]):
        score = _agg(vs)
        token_id = token_id_map.get((s, e))
        if token_id is None:
            continue
        token_entries_raw.append((s, e, score, token_id))

    tokens_for_words = [(s, e, sc) for (s, e, sc, _) in token_entries_raw]

    # 6) token -> “词” 聚合（空白分界，标点默认跟前词）
    words: List[WordScore] = []
    cur_s = cur_e = None
    cur_ps: List[float] = []
    prev_end = None
    for s, e, pk in tokens_for_words:
        start_new = False
        if prev_end is not None and s > prev_end:
            if re.search(r"\s", full_text[prev_end:s]):
                start_new = True
        if cur_s is None or start_new:
            if cur_s is not None:
                words.append(WordScore(span=(cur_s, cur_e), p_keep=sum(cur_ps) / len(cur_ps)))
            cur_s, cur_e, cur_ps = s, e, [pk]
        else:
            cur_e = e
            cur_ps.append(pk)
        prev_end = e
    if cur_s is not None:
        words.append(WordScore(span=(cur_s, cur_e), p_keep=sum(cur_ps) / len(cur_ps)))

    token_infos = [
        TokenInfo(span=(s, e), score=sc, token_id=tid) for (s, e, sc, tid) in token_entries_raw
    ]

    return words, token_infos
