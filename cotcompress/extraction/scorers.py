"""Original unified extraction entry points. Imports are package-relative."""

from __future__ import annotations
from typing import Callable, Dict, List, Optional, Tuple

import torch
import re
from transformers import AutoModelForCausalLM, AutoModelForTokenClassification, AutoTokenizer
from .selection import (
    TokenInfo,
    split_steps,
    select_steps_with_percentile,
    find_last_sentence_span_in_cot,
    build_protected_spans,
)
from .words import (
    ForceTokenHelper,
    TokenEntry,
    build_force_helper,
    build_word_entries,
    compress_token_span,
    decode_kept_tokens,
    format_cot_output,
    gather_token_entries,
    select_keep_tokens_via_words,
)
from .causal import token_scores_entropy_or_surprisal, map_token_scores_to_cot_steps
from .attention import periodic_summary_attn_scores

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def safe_torch_device():
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def build_full_text(
    question: str,
    cot_think: Optional[str],
    cot_full: Optional[str],
    input_mode: str = "question_cot",
    wrap_with_think: bool = True,
) -> Tuple[str, Tuple[int, int]]:
    """
    Assemble the string fed to the scorer plus the absolute character span
    covering the CoT portion.

    input_mode:
        - "question_cot": prepend question then CoT.
        - "cot_only": only use CoT text.
    wrap_with_think:
        - If True and cot_full lacks <think>, wrap cot_think with tags.
    """
    question = question or ""

    if cot_full and THINK_OPEN in cot_full and THINK_CLOSE in cot_full:
        if input_mode == "cot_only":
            span_start = cot_full.find(THINK_OPEN) + len(THINK_OPEN)
            span_end = cot_full.find(THINK_CLOSE, span_start)
            span = (span_start, span_end)
            return cot_full, span
        full = f"{question}\n{cot_full}" if question else cot_full
        span = re_find_think_span(full)
        return full, span

    cot_text = cot_think or ""
    if wrap_with_think:
        cot_block = f"{THINK_OPEN}\n{cot_text}\n{THINK_CLOSE}"
    else:
        cot_block = cot_text

    if input_mode == "cot_only":
        span = (0, len(cot_block))
        return cot_block, span

    prefix = question.rstrip("\n")
    if prefix:
        full = prefix + "\n" + cot_block
        span_offset = len(prefix) + 1 if wrap_with_think else len(prefix) + 1
        if wrap_with_think:
            span_start, span_end = re_find_think_span(full)
            return full, (span_start, span_end)
        return full, (span_offset, span_offset + len(cot_text))
    # Question empty → treat as CoT only.
    if wrap_with_think:
        return cot_block, (len(THINK_OPEN) + 1, len(cot_block) - (len(THINK_CLOSE) + 1))
    return cot_block, (0, len(cot_block))


def re_find_think_span(full_text: str) -> Tuple[int, int]:
    m = re.search(r"(?is)<think>(.*?)</think>", full_text)
    if not m:
        return (0, len(full_text))
    return (m.start(1), m.end(1))


def collect_token_infos_for_scoring(
    full_text: str,
    cot_span: Tuple[int, int],
    model,
    tokenizer,
    args,
) -> Tuple[List[TokenInfo], Callable[[float], float]]:
    """
    Produce TokenInfo list aligned with the requested scoring mode plus a callable
    that converts raw scores into the "importance" signal used by downstream
    selection logic (larger => more important to keep).
    """
    if args.scoring in {"entropy", "surprisal"}:
        scores, label_offsets, enc = token_scores_entropy_or_surprisal(
            model,
            tokenizer,
            full_text,
            scoring=args.scoring,
        )
        input_ids = enc["input_ids"][0].tolist()
        label_input_ids = input_ids[1 : 1 + len(label_offsets)]
        token_infos: List[TokenInfo] = []
        for idx, (s, e) in enumerate(label_offsets):
            if idx >= len(scores) or idx >= len(label_input_ids):
                break
            token_infos.append(
                TokenInfo(
                    span=(s, e),
                    score=float(scores[idx]),
                    token_id=int(label_input_ids[idx]),
                )
            )
        # Align token-level behavior with step-level: keep high-entropy/surprisal.
        # Previously we used -value to prefer low-entropy tokens; switch to identity.
        return token_infos, (lambda value: float(value))
    if args.scoring == "llmlingua":
        try:
            from .llmlingua2 import (  # noqa: E402
                score_words_in_span_windowed,
            )
        except ImportError as exc:  # pragma: no cover - surface clear hint to user
            raise ImportError(
                "LLMLingua scoring requires extraction_llmlingua2 package to be importable."
            ) from exc

        _, raw_token_infos = score_words_in_span_windowed(
            full_text,
            cot_span,
            tokenizer,
            model,
            max_length=None,
            stride=128,
            chunk_end_tokens=[".", "\\n"],
            pad_allowance=16,
            pool="mean",
        )
        token_infos = []
        for info in raw_token_infos:
            span = getattr(info, "span", None)
            score = getattr(info, "score", None)
            token_id = getattr(info, "token_id", None)
            if span is None or score is None or token_id is None:
                continue
            token_infos.append(
                TokenInfo(
                    span=(int(span[0]), int(span[1])),
                    score=float(score),
                    token_id=int(token_id),
                )
            )
        return token_infos, (lambda value: float(value))

    raise ValueError(f"Unsupported scoring mode: {args.scoring}")


def process_record_entropy_surprisal(
    rec: Dict,
    model,
    tokenizer,
    args,
    force_helper: ForceTokenHelper,
) -> Dict:
    question = rec.get("instruction") or rec.get("prompt") or ""
    cot_think = rec.get("output")
    cot_full = rec.get("cot_full") or rec.get("cot")

    full_text, cot_span = build_full_text(
        question,
        cot_think,
        cot_full,
        input_mode=args.input_mode,
        wrap_with_think=args.wrap_with_think,
    )
    s0, e0 = cot_span
    cot_text = full_text[s0:e0]

    token_infos, importance_transform = collect_token_infos_for_scoring(
        full_text,
        cot_span,
        model,
        tokenizer,
        args,
    )

    protected_spans: List[Tuple[int, int]] = []
    if args.protect_last_sentence:
        ls_start, ls_end = find_last_sentence_span_in_cot(cot_text, tokenizer)
        if ls_end > ls_start:
            protected_spans.append((s0 + ls_start, s0 + ls_end))
    if args.protect_math_spans:
        protected_spans.extend(build_protected_spans(full_text, cot_span))

    entries = gather_token_entries(
        full_text,
        cot_span,
        token_infos,
        tokenizer,
        protected_spans,
        force_helper,
        importance_transform,
    )
    word_entries = build_word_entries(entries, full_text, tokenizer)

    results = {
        "question": question,
        "cot_think": cot_text,
    }

    ratios = args.prune_ratios if args.prune_ratios else [args.prune_ratio]

    if args.granularity == "token":
        compressed_multi = []
        for ratio in ratios:
            keep_indices, _, keep_word_indices = select_keep_tokens_via_words(
                entries,
                word_entries,
                prune_ratio=ratio,
                force_helper=force_helper,
                minimum_keep=args.min_tokens_keep,
                threshold_population=getattr(args, "threshold_population", "word_weighted"),
            )
            if args.token_detok:
                decoded = decode_kept_tokens(entries, keep_indices, tokenizer)
                compressed_multi.append({"ratio": float(ratio), "compressed_cot": decoded})
                # results["token_keep"] = [
                #     {"span": entries[idx].span, "score": entries[idx].score}
                #     for idx in sorted(keep_indices)
                # ]
            else:
                compressed = compress_token_span(
                    full_text,
                    cot_span,
                    entries,
                    keep_indices,
                    replacement=args.token_replacement,
                    word_entries=word_entries,
                    keep_word_indices=keep_word_indices,
                )
                compressed_multi.append(
                    {
                        "ratio": float(ratio),
                        "compressed_cot": compressed[
                            compressed.find(THINK_OPEN) : compressed.find(THINK_CLOSE) + len(THINK_CLOSE)
                        ],
                    }
                )
        if len(compressed_multi) == 1:
            results["compressed_cot"] = compressed_multi[0]["compressed_cot"]
        else:
            results["compressed_cot_multi"] = compressed_multi
    elif args.granularity == "step":
        steps, step_spans = split_steps(cot_text)
        step_scores = map_token_scores_to_cot_steps(
            torch.tensor([entry.score for entry in entries]),
            [(entry.span[0], entry.span[1]) for entry in entries],
            full_text,
            cot_span,
            steps,
            step_spans,
        )
        # results["id"] = rec.get("id")
        # # Expose raw step texts and their scores for downstream consumers.
        # results["steps"] = steps
        # results["score"] = [float(ss.score) for ss in step_scores]
        results["step_entropy_dict1"] = [
            {"index": ss.index, "step": ss.step, "score": ss.score} for ss in step_scores
        ]
        compressed_multi = []
        for ratio in ratios:
            keep_steps = select_steps_with_percentile(
                steps,
                step_spans,
                cot_span,
                step_scores,
                prune_ratio=ratio,
                keep_first=args.keep_first,
                keep_last=args.keep_last,
                protected_spans=protected_spans,
            )
            parts = [steps[i] for i in sorted(keep_steps)]
            inner = "\n\n".join(parts)
            compressed_multi.append(
                {
                    "ratio": float(ratio),
                    "compressed_cot": format_cot_output(inner, args.wrap_with_think),
                }
            )
        if len(compressed_multi) == 1:
            results["compressed_cot"] = compressed_multi[0]["compressed_cot"]
        else:
            results["compressed_cot_multi"] = compressed_multi
    else:
        raise ValueError("granularity must be 'token' or 'step'")

    for k in ["answer", "expected_answer", "id"]:
        if k in rec:
            results[k] = rec[k]
    return results


def process_record_attention(
    rec: Dict,
    model,
    tokenizer,
    args,
) -> Dict:
    question = rec.get("instruction") or rec.get("prompt") or ""
    cot_think = rec.get("output")
    cot_full = rec.get("cot_full") or rec.get("cot")
    full_text, cot_span = build_full_text(
        question,
        cot_think,
        cot_full,
        input_mode=args.input_mode,
        wrap_with_think=args.wrap_with_think,
    )
    s0, e0 = cot_span
    cot_text = full_text[s0:e0]

    steps, spans = split_steps(cot_text)
    attn_rows, token_scores, token_offsets, _ = periodic_summary_attn_scores(
        model,
        tokenizer,
        question=question,
        cot_text=cot_text,
        steps=steps,
        step_spans_in_cot=spans,
        insert_every=4,
        tsumm="Time is up. Summarise.</think>",
        last_k_layers=1,
        agg_within_step="mean",
        combine_triggers="nearest",
    )
    ratios = args.prune_ratios if args.prune_ratios else [args.prune_ratio]
    base = {
        "question": question,
        "cot_think": cot_text,
        "step_score_dict1": attn_rows,
    }
    if args.granularity == "step":
        order = sorted(range(len(attn_rows)), key=lambda i: (attn_rows[i]["score_attn"], i))
        n = len(steps)
        compressed_multi = []
        for ratio in ratios:
            prune = int(round(n * ratio))
            keep = set(range(n)) - set(order[:prune])
            if n and (args.keep_first if args.keep_first is not None else n >= 2):
                keep.add(0)
            if n and (args.keep_last if args.keep_last is not None else n >= 2):
                keep.add(n - 1)
            parts = [steps[i] for i in sorted(keep)]
            inner = "\n\n".join(parts)
            compressed_multi.append(
                {
                    "ratio": float(ratio),
                    "compressed_cot": format_cot_output(inner, args.wrap_with_think),
                }
            )
        if len(compressed_multi) == 1:
            base["compressed_cot"] = compressed_multi[0]["compressed_cot"]
        else:
            base["compressed_cot_multi"] = compressed_multi
        return base
    else:
        entries = []
        for (s, e), score in zip(token_offsets, token_scores):
            entries.append(
                TokenEntry(
                    span=(s, e),
                    token_id=0,
                    score=float(score),
                    importance=float(score),
                    text=full_text[s:e],
                )
            )
        helper = build_force_helper(tokenizer, args)
        word_entries = build_word_entries(entries, full_text, tokenizer)
        compressed_multi = []
        for ratio in ratios:
            keep_indices, _, keep_word_indices = select_keep_tokens_via_words(
                entries,
                word_entries,
                prune_ratio=ratio,
                force_helper=helper,
                minimum_keep=args.min_tokens_keep,
                threshold_population=getattr(args, "threshold_population", "word_weighted"),
            )
            compressed = compress_token_span(
                full_text,
                cot_span,
                entries,
                keep_indices,
                replacement=args.token_replacement,
                word_entries=word_entries,
                keep_word_indices=keep_word_indices,
            )
            compressed_multi.append(
                {
                    "ratio": float(ratio),
                    "compressed_cot": compressed[
                        compressed.find(THINK_OPEN) : compressed.find(THINK_CLOSE) + len(THINK_CLOSE)
                    ],
                }
            )
        if len(compressed_multi) == 1:
            base["compressed_cot"] = compressed_multi[0]["compressed_cot"]
        else:
            base["compressed_cot_multi"] = compressed_multi
        return base


def load_model_and_tokenizer(model_name: str, dtype: str, scoring: str):
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[dtype]
    if scoring == "attention":
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation="eager",
        )
        model.eval()
        return model, tok
    if scoring == "llmlingua":
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
        )
        device = safe_torch_device()
        model.to(device)
        model.eval()
        return model, tok
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    return model, tok
