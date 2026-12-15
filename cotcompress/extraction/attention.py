"""Periodic summary attention from the base script and its offset utilities."""

from __future__ import annotations

import bisect
import re
import torch

SUMM_PROMPT = "Time is up. Given the time I've spent and the approaches I've tried, I should stop thinking and now write summarization in one sentence.</think>"


def insert_periodic_summaries(
    question: str,
    steps: list[str],
    insert_every: int = 1,
    tsumm: str = SUMM_PROMPT,
    reopen_think: bool = True,
    force_final_trigger: bool = True,
):
    """
    将 CoT 的 steps 每隔 insert_every 个插入一次 tsumm（末尾含 </think>）。
    为了继续后续推理，立即重开 <think>（reopen_think=True）。
    返回：
      full_text: 可直接前向的文本
      trigger_char_spans: 每个插入的 </think> 在 full_text 里的字符区间 [(s,e), ...]
      step_abs_spans: 每个 step 在 full_text 的绝对字符区间（便于对齐到 token）
    """
    parts = []
    trigger_char_spans = []
    step_abs_spans = []

    # 头：question + 开启 <think>
    parts.append(question.rstrip() + "\n<think>\n")
    cursor = len("".join(parts))

    # 辅助：记录 tsumm 里 </think> 的相对位置
    def find_close_span_in_tsumm(ts: str) -> tuple[int, int]:
        m = re.search(r"</think>", ts, flags=re.IGNORECASE)
        if not m:
            return None
        return (m.start(), m.end())

    close_rel = find_close_span_in_tsumm(tsumm)

    # 逐步拼接 step，并按间隔插入触发器
    for i, s in enumerate(steps):
        s_text = s.strip()
        start = cursor
        parts.append(s_text + "\n\n")  # 你的分句逻辑是按“双换行”
        cursor += len(s_text) + 2
        end = cursor - 2
        step_abs_spans.append((start, end))

        # 周期性触发器（非最后一步也可进来；最后一步先不插，留给 final trigger）
        if insert_every > 0 and (i + 1) % insert_every == 0 and (i + 1) < len(steps):
            # 插入 tsumm（里面包含 </think>）
            ts_start = cursor
            parts.append(tsumm + "\n")
            cursor += len(tsumm) + 1

            if close_rel is not None:
                cs, ce = close_rel
                trigger_char_spans.append((ts_start + cs, ts_start + ce))

            # 若需要继续生成，重开 <think>
            if reopen_think:
                parts.append("<think>\n")
                cursor += len("<think>\n")

    # 所有 step 完成后，强制插入“最终触发器”
    if force_final_trigger:
        ts_start = cursor
        parts.append(tsumm + "\n")
        cursor += len(tsumm) + 1
        if close_rel is not None:
            cs, ce = close_rel
            trigger_char_spans.append((ts_start + cs, ts_start + ce))

        # 注意：final trigger 之后**不再**重开 <think>

    # 尾：总的关闭 </think>
    parts.append("</think>")
    cursor += len("</think>")

    full_text = "".join(parts)
    return full_text, trigger_char_spans, step_abs_spans


def build_insertion_char_spans(trigger_char_spans, tsumm, reopen_think=True):
    m = re.search(r"</think>", tsumm, flags=re.IGNORECASE)
    assert m, "tsumm 必须包含 </think>"
    cs, ce = m.span()

    spans = []
    n = len(trigger_char_spans)
    for i, (t_start, t_end) in enumerate(trigger_char_spans):
        is_final = i == n - 1
        ts_start = t_start - cs
        ts_end = ts_start + len(tsumm) + 1 + (len("<think>\n") if (reopen_think and not is_final) else 0)
        spans.append((ts_start, ts_end))
    # 合并重叠区间
    spans.sort()
    merged = []
    for s, e in spans:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return [(s, e) for s, e in merged]


def map_offsets_to_original_fixed(token_offsets, insertion_char_spans):
    """
    修复版本：正确处理跨越插入边界的token
    """
    # 预计算"到某个位置为止累计插入总长"
    ends, cum = [], 0
    for s, e in insertion_char_spans:
        cum += e - s
        ends.append((e, cum))
    end_pos = [e for e, _ in ends]
    cum_vals = [c for _, c in ends]

    def cum_insert_before(pos: int) -> int:
        i = bisect.bisect_right(end_pos, pos)
        return cum_vals[i - 1] if i > 0 else 0

    def overlapped(a, b, s, e):
        return not (b <= s or a >= e)

    mapped = []
    for a, b in token_offsets:
        if a < 0 or b <= a:
            mapped.append((-1, -1))
            continue

        # 检查是否与插入块重叠
        if any(overlapped(a, b, s, e) for s, e in insertion_char_spans):
            mapped.append((-1, -1))
            continue

        # === 关键修复：确保映射后仍然 a' <= b' ===
        a_mapped = a - cum_insert_before(a)
        b_mapped = b - cum_insert_before(b)

        # 如果映射后出现反转，说明token跨越了插入边界
        if a_mapped > b_mapped:
            # 策略1：标记为无效
            mapped.append((-1, -1))

            # 或者策略2：使用一致的偏移量（取较小的那个）
            # consistent_offset = min(cum_insert_before(a), cum_insert_before(b))
            # mapped.append((a - consistent_offset, b - consistent_offset))

            # 或者策略3：交换回来（但可能不准确）
            # mapped.append((b_mapped, a_mapped))
        else:
            mapped.append((a_mapped, b_mapped))

    return mapped


def mask_scores_for_invalid_offsets(token_scores, token_offsets):
    ts = list(token_scores)
    for i, (a, b) in enumerate(token_offsets):
        if a < 0 or b <= a:
            ts[i] = 0.0
    return ts


@torch.no_grad()
def periodic_summary_attn_scores(
    model,
    tok,
    question: str,
    cot_text: str,
    steps: list[str],
    step_spans_in_cot: list[tuple[int, int]],
    insert_every: int = 8,
    tsumm: str = SUMM_PROMPT,
    last_k_layers: int = 1,
    agg_within_step: str = "mean",  # "mean" 或 "sum"
    combine_triggers: str = "nearest",  # "nearest" | "mean" | "max"
    scope: str = "local",  # "local" | "global"
    win_size: int = 1024,  # 512,#1024,#1024,               # 固定窗口长度（token）
    min_tokens_per_step: int = 5,  # 用于 "mean" 时的最小可见 token 数门槛
):
    """
    窗口化注意力打分（避免 OOM）：
    - 对每个 trigger 独立前向；窗口 = [max(local_start_tok, trg-(win_size-1)), trg]（含触发 token）
    - 仅统计 trigger 之前 token；scope=local 时仅最近一次 <think> 之后的 token
    - 行归一；step 内聚合（mean/sum）；不做 coverage 修正
    - 跨触发点聚合保持与原逻辑一致（默认 "nearest"）
    返回: step_rows [{index, score_attn}], dbg
    """
    import re, numpy as np, torch

    # 1) 插入触发点，得到 full_text / triggers / steps 的绝对字符区间（基于 full_text）
    full_text, trigger_char_spans, step_abs_spans = insert_periodic_summaries(
        question,
        steps,
        insert_every=insert_every,
        tsumm=tsumm,
        reopen_think=True,
        force_final_trigger=True,
    )

    # 2) 编码一次（保持 offsets 对齐）
    enc = tok(full_text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    offsets = enc["offset_mapping"][0].tolist()  # [(char_s, char_e), ...]

    T = input_ids.size(1)

    # 工具
    def overlaps(a, b):
        # 字符区间重叠判定
        return not (a[1] <= b[0] or a[0] >= b[1])

    # 3) token -> step 映射（有重叠即归属，稳健）[0 0 0 1 1 1 2 2 3]
    token2step = [-1] * T
    for si, (sa, sb) in enumerate(step_abs_spans):
        for ti, (ta, tb) in enumerate(offsets):
            if overlaps((ta, tb), (sa, sb)):
                token2step[ti] = si

    # 4) <think> 标签的字符区间（用于过滤标签本身 token） 标记think的位置区间，后续用于排除
    think_open_spans = [
        (m.start(), m.end()) for m in re.finditer(r"<think>", full_text, flags=re.IGNORECASE)
    ]
    think_close_spans = [
        (m.start(), m.end()) for m in re.finditer(r"</think>", full_text, flags=re.IGNORECASE)
    ]
    # 也过滤触发提示文本（tsumm 中的显式标记）——可按需扩展
    trigger_words = ("</think>",)  # 已经显式过滤 close，本行作为示例
    trig_text_spans = []
    for w in trigger_words:
        for m in re.finditer(re.escape(w), full_text, flags=re.IGNORECASE):
            trig_text_spans.append((m.start(), m.end()))

    def is_in_any_span(char_s, char_e, spans):
        for s, e in spans:
            if not (char_e <= s or char_s >= e):
                return True
        return False

    # 5) 返回最近一次 <think> 结束的字符位置（local 起点）
    def last_local_start_char(before_char_idx: int) -> int:
        cand = 0
        for s, e in think_open_spans:
            if e <= before_char_idx:
                cand = e
            else:
                break
        return cand

    # 6) 触发点 token 位置 + local 起点（字符与 token）
    trigger_pos_list, trigger_local_start_chars = [], []
    for cs, ce in trigger_char_spans:
        trg = None
        # 优先取完全包含的 token
        for ti, (ta, tb) in enumerate(offsets):
            if ta >= cs and tb <= ce:
                trg = ti
        if trg is None:
            # 退化：取有重叠的 token
            for ti, (ta, tb) in enumerate(offsets):
                if overlaps((ta, tb), (cs, ce)):
                    trg = ti
        if trg is None:
            continue
        trigger_pos_list.append(trg)
        trigger_local_start_chars.append(last_local_start_char(cs))

    def char_to_first_tok(char_idx: int) -> int:
        for ti, (ta, tb) in enumerate(offsets):
            if ta >= char_idx:
                return ti
        return len(offsets) - 1

    trigger_local_start_toks = [char_to_first_tok(c) for c in trigger_local_start_chars]

    # 7) 局部窗口前向：返回 CPU 上的 [t,t]（last_k_layers head-mean）
    def attn_in_window(ws: int, we: int):
        out = model(
            input_ids=input_ids[:, ws:we],
            attention_mask=attn_mask[:, ws:we],
            output_attentions=True,  # 仅此处临时打开
            use_cache=False,
            return_dict=True,
        )
        atts = out.attentions  # list[L] of [1,H,t,t]
        chosen = atts[-last_k_layers:] if last_k_layers > 0 else atts
        A = None
        for a in chosen:
            ah = a.mean(dim=1).squeeze(0).to(torch.float32)  # [t,t]
            if A is None:
                A = ah.detach().cpu()
            else:
                A.add_(ah.detach().cpu())
            del ah
        A.div_(max(len(chosen), 1))
        del out, atts, chosen
        torch.cuda.empty_cache()
        return A  # CPU tensor [t,t]

    # 8) 每个 trigger 独立前向，得到 step 分数（不做 coverage 修正）
    # 初始化容器
    per_trigger_token_scores = []  # token级: list of np.array shape [T]
    per_trigger_step_scores = []  # step级: list of [len(steps)]

    for _ in trigger_pos_list:
        per_trigger_token_scores.append(np.zeros(T, dtype=np.float32))
        per_trigger_step_scores.append(np.zeros(len(steps), dtype=np.float64))

    # 每个 trigger 独立前向，同时累计到 token 和 step 级别
    for t_idx, (trg_pos, local_start_tok, local_start_char) in enumerate(
        zip(trigger_pos_list, trigger_local_start_toks, trigger_local_start_chars)
    ):
        # ws = max(local_start_tok if scope == "local" else 0, trg_pos - (win_size - 1))
        ws = max(0, trg_pos - win_size + 1)
        we = trg_pos + 1
        if ws >= we:
            ws = max(0, we - min(win_size, we))  # 兜底

        t = we - ws
        A = attn_in_window(ws, we)  # CPU [t,t]
        row = A[-1].numpy()  # 触发行在窗口末尾
        denom = row.sum()
        if denom > 0:
            row = row / denom  # 行和归一化

        # 获取当前触发点的容器
        token_tgt = per_trigger_token_scores[t_idx]
        step_tgt = per_trigger_step_scores[t_idx]
        step_cnt = np.zeros(len(steps), dtype=np.float64)  # 用于step内mean聚合

        # # 聚合到 step
        # if agg_within_step not in ("mean", "sum"):
        #     raise ValueError("agg_within_step must be 'mean' or 'sum'")

        # step_num = len(steps)
        # step_acc = np.zeros(step_num, dtype=np.float64)
        # step_cnt = np.zeros(step_num, dtype=np.float64)

        for lti in range(t):
            gti = ws + lti
            if gti >= trg_pos:
                continue  # 只看触发点之前
            si = token2step[gti]
            # if si == -1:
            #     continue

            ta, tb = offsets[gti]
            # 跳过 <think> 标签 & 触发提示文本
            if (
                is_in_any_span(ta, tb, think_open_spans)
                or is_in_any_span(ta, tb, think_close_spans)
                or is_in_any_span(ta, tb, trig_text_spans)
            ):
                continue
            # local 作用域过滤，只看最近一次think token之后的step
            if scope == "local" and ta < local_start_char:
                continue

            weight = float(row[lti])

            # 1) Token级别：直接累计
            token_tgt[gti] += weight

            # 2) Step级别：按step聚合
            if si != -1:  # 有效step
                if agg_within_step == "sum":
                    step_tgt[si] += weight
                else:  # mean
                    step_tgt[si] += weight
                    step_cnt[si] += 1.0
            # if agg_within_step == "sum":
            #     step_acc[si] += w
            # else:  # mean
            #     step_acc[si] += w
            #     step_cnt[si] += 1.0

        # 完成当前触发点的step聚合
        if agg_within_step == "mean":
            ok = step_cnt >= float(min_tokens_per_step)
            final_step_scores = np.zeros(len(steps), dtype=np.float64)
            final_step_scores[ok] = step_tgt[ok] / np.maximum(step_cnt[ok], 1e-8)
            per_trigger_step_scores[t_idx] = final_step_scores
        # 如果是sum，step_tgt已经是最终结果

        # per_trigger_scores.append(out_scores.tolist())

        del A
        torch.cuda.empty_cache()

    # 9) 跨触发点聚合（保持原风格）
    # Token级聚合
    if not per_trigger_token_scores:
        final_token_scores = np.zeros(T, dtype=np.float32)
    else:
        S_token = np.stack(per_trigger_token_scores, axis=0)  # [num_triggers, T]
        if combine_triggers == "mean":
            final_token_scores = S_token.mean(axis=0)
        elif combine_triggers == "max":
            final_token_scores = S_token.max(axis=0)
        else:  # "nearest"
            trigger_start_chars = [cs for (cs, ce) in trigger_char_spans]
            tok_nearest = np.zeros(T, dtype=np.int32)
            for ti, (ta, tb) in enumerate(offsets):
                ni = len(trigger_start_chars) - 1
                for idx, cs in enumerate(trigger_start_chars):
                    if cs >= tb:
                        ni = idx
                        break
                tok_nearest[ti] = ni
            final_token_scores = S_token[tok_nearest, np.arange(T)]
    # Step级聚合
    if not per_trigger_step_scores:
        final_step_scores = [0.0] * len(steps)
    else:
        if combine_triggers == "mean":
            final_step_scores = np.mean(np.asarray(per_trigger_step_scores), axis=0).tolist()
        elif combine_triggers == "max":
            final_step_scores = np.max(np.asarray(per_trigger_step_scores), axis=0).tolist()
        else:  # "nearest"

            def nearest_trigger_after(step_end_char: int) -> int:
                for idx, (cs, ce) in enumerate(trigger_char_spans):
                    if cs >= step_end_char:
                        return idx
                return len(trigger_char_spans) - 1

            finals = []
            for si, (sa, sb) in enumerate(step_abs_spans):
                t_idx = nearest_trigger_after(sb)
                score = (
                    float(per_trigger_step_scores[t_idx][si])
                    if t_idx < len(per_trigger_step_scores)
                    else 0.0
                )
                finals.append(score)
            final_step_scores = finals

    # Step级输出
    step_rows = [{"index": i, "score_attn": float(final_step_scores[i])} for i in range(len(steps))]

    insertion_char_spans = build_insertion_char_spans(trigger_char_spans, tsumm, reopen_think=True)

    # Token级输出 - 直接返回数组格式
    token_scores = final_token_scores.tolist()  # 转为Python list
    token_offsets = [
        offsets[i].tolist() if hasattr(offsets[i], "tolist") else list(offsets[i]) for i in range(T)
    ]

    # 2. 映射坐标并过滤
    mapped_offsets = map_offsets_to_original_fixed(token_offsets, insertion_char_spans)
    masked_scores = mask_scores_for_invalid_offsets(token_scores, mapped_offsets)

    # 3. 可选：完全移除无效token
    valid_indices = [i for i, (a, b) in enumerate(mapped_offsets) if a >= 0]
    final_scores = [masked_scores[i] for i in valid_indices]
    final_offsets = [mapped_offsets[i] for i in valid_indices]

    token_scores = final_scores
    token_offsets = final_offsets

    dbg = {
        "num_triggers": len(trigger_pos_list),
        "win_size": win_size,
        "last_k_layers": last_k_layers,
        "scope": scope,
        "combine_triggers": combine_triggers,
    }
    return step_rows, token_scores, token_offsets, dbg
