"""Shared options from cot_prune_extraction_main.py."""

from __future__ import annotations
import argparse


def add_step_options(ap):
    for edge in ("first", "last"):
        ap.add_argument(
            f"--keep-{edge}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Force the {edge} step to survive step pruning (default: method-specific).",
        )


def parser():
    ap = argparse.ArgumentParser("LLMLingua-aligned CoT compressor (entropy/surprisal)")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument(
        "--scoring",
        type=str,
        default="entropy",
        choices=["entropy", "surprisal", "attention", "llmlingua"],
    )
    ap.add_argument("--prune-ratio", type=float, default=0.5)
    ap.add_argument("--granularity", type=str, default="token", choices=["token", "step"])
    ap.add_argument("--token-replacement", type=str, default="")
    ap.add_argument("--token-detok", action="store_true")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument(
        "--input-mode", type=str, default="question_cot", choices=["question_cot", "cot_only"]
    )
    ap.add_argument("--wrap-with-think", action="store_true", default=True)
    ap.add_argument("--no-wrap-with-think", dest="wrap_with_think", action="store_false")
    ap.add_argument(
        "--enable-llmlingua-force", dest="enable_llmlingua_force", action="store_true", default=True
    )
    ap.add_argument("--disable-llmlingua-force", dest="enable_llmlingua_force", action="store_false")
    ap.add_argument("--force-tokens", type=str, default="")
    ap.add_argument("--drop-consecutive", action="store_true", default=True)
    ap.add_argument("--no-drop-consecutive", dest="drop_consecutive", action="store_false")
    ap.add_argument("--force-reserve-digit", action="store_true", default=True)
    ap.add_argument("--no-force-reserve-digit", dest="force_reserve_digit", action="store_false")
    ap.add_argument(
        "--prune-ratios", type=str, default="", help="Comma-separated ratios (overrides --prune-ratio)."
    )
    ap.add_argument("--protect-last-sentence", action="store_true", default=True)
    ap.add_argument("--no-protect-last-sentence", dest="protect_last_sentence", action="store_false")
    ap.add_argument("--protect-math-spans", dest="protect_math_spans", action="store_true", default=True)
    ap.add_argument("--no-protect-math-spans", dest="protect_math_spans", action="store_false")
    ap.add_argument("--min-tokens-keep", type=int, default=1)
    ap.add_argument(
        "--threshold-population",
        type=str,
        default="word_weighted",
        choices=["token_raw", "word_weighted", "word_unweighted"],
        help="How to build the percentile population: token_raw (legacy), word_weighted (default), word_unweighted.",
    )
    add_step_options(ap)
    return ap
