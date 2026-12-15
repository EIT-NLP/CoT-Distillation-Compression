from __future__ import annotations
from typing import Iterable, Dict
import os, sys, random, json, argparse

from .extraction.options import add_step_options, parser


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, records: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None):
    args = parser().parse_args(argv)
    from tqdm import tqdm
    from .extraction.scorers import (
        load_model_and_tokenizer,
        safe_torch_device,
        process_record_attention,
        process_record_entropy_surprisal,
    )
    from .extraction.words import build_force_helper

    if args.prune_ratios:
        try:
            args.prune_ratios = [float(x) for x in args.prune_ratios.split(",") if x.strip()]
        except ValueError as exc:
            raise ValueError("Invalid --prune-ratios. Use comma-separated floats.") from exc
    else:
        args.prune_ratios = []
    device = safe_torch_device()
    model, tokenizer = load_model_and_tokenizer(args.model, args.dtype, args.scoring)
    force_helper = build_force_helper(tokenizer, args)

    outputs = []
    for rec in tqdm(read_jsonl(args.input), desc="Compressing"):
        try:
            if args.scoring == "attention":
                out = process_record_attention(rec, model, tokenizer, args)
            else:
                out = process_record_entropy_surprisal(rec, model, tokenizer, args, force_helper)
            outputs.append(out)
        except Exception as exc:
            sys.stderr.write(f"[WARN] failed on record: {exc}\n")
            continue
    write_jsonl(args.output, outputs)
    print(f"Done. {len(outputs)} samples -> {args.output}")


def random_main(argv=None):
    ap = argparse.ArgumentParser("Random CoT Pruner (Control Group)")
    ap.add_argument("--input", type=str, required=True, help="input JSONL")
    ap.add_argument("--output", type=str, required=True, help="output JSONL with random pruning")
    ap.add_argument("--prune-ratio", type=float, default=0.8, help="ratio of content to prune")
    ap.add_argument(
        "--prune-ratios",
        type=str,
        default="",
        help="Comma-separated list like '0.1,0.2,0.3'. Overrides --prune-ratio if provided.",
    )
    ap.add_argument(
        "--granularity",
        type=str,
        default="step",
        choices=["step", "token"],
        help="prune at step-level or token-level",
    )
    ap.add_argument(
        "--token-replacement", type=str, default="", help="what to insert for pruned token spans"
    )
    add_step_options(ap)
    ap.add_argument("--random-seed", type=int, default=42, help="random seed for reproducibility")
    args = ap.parse_args(argv)
    import numpy as np
    import traceback
    from tqdm import tqdm
    from .extraction.baseline import process_one_random

    # 解析多比例列表
    multi_ratios = None
    if args.prune_ratios.strip():
        try:
            multi_ratios = [float(x) for x in args.prune_ratios.split(",") if x.strip() != ""]
        except ValueError:
            raise ValueError("Invalid --prune-ratios. Use comma-separated floats.")

    # 设置全局随机种子
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_in, n_ok = 0, 0

    with (
        open(args.input, "r", encoding="utf-8") as fin,
        open(args.output, "w", encoding="utf-8") as fout,
    ):
        for line in tqdm(fin, desc="Random pruning"):
            if not line.strip():
                continue
            n_in += 1
            rec = json.loads(line)

            # 提取字段（与原代码保持一致）
            q = rec.get("instruction") or rec.get("prompt") or ""
            cot_think = rec.get("cot_output")
            cot_full = rec.get("cot_full") or rec.get("cot")
            solution_output = rec.get("solution_output")

            try:
                out = process_one_random(
                    q,
                    cot_think,
                    cot_full,
                    prune_ratio=args.prune_ratio,
                    granularity=args.granularity,
                    keep_first=args.keep_first,
                    keep_last=args.keep_last,
                    token_replacement=args.token_replacement,
                    prune_ratios_multi=multi_ratios,
                    random_seed=args.random_seed + n_in,  # 每个样本不同的种子
                )

                # 透传其他字段
                for k in ["solution_output", "system"]:
                    if k in rec:
                        out[k] = rec[k]

                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_ok += 1

            except Exception as e:
                sys.stderr.write(f"[WARN] failed on sample {n_in}: {e}\n")
                sys.stderr.write(traceback.format_exc())
                continue

    print(f"Done. {n_ok}/{n_in} samples processed → {args.output}")
