"""Object interface to the research scripts. The original functions own the algorithms."""

from __future__ import annotations

from argparse import Namespace
from .options import parser


class Extractor:
    """Load once and invoke the original per-record function. prune_ratio denotes the fraction to remove."""

    def __init__(
        self,
        method="entropy",
        model=None,
        *,
        granularity=None,
        random_seed=None,
        keep_first=None,
        keep_last=None,
        **options,
    ):
        self.method = {"nll": "surprisal", "llmlingua2": "llmlingua"}.get(method, method)
        self.random_seed = random_seed
        self.granularity = granularity
        self.keep_first = keep_first
        self.keep_last = keep_last
        if self.method == "random":
            if options or model is not None:
                raise TypeError("Random extraction accepts granularity, random_seed, keep_first and keep_last")
            return
        if self.method not in {"entropy", "surprisal", "llmlingua", "attention"}:
            raise ValueError("Unknown extraction method")
        if not model:
            raise ValueError("Supply a model identifier or local directory")
        if random_seed is not None:
            raise TypeError("random_seed applies only to random extraction")
        self.args = parser().parse_args(
            ["--model", str(model), "--input", "-", "--output", "-", "--scoring", self.method]
        )
        if granularity is not None:
            self.args.granularity = granularity
        valid = set(vars(self.args)) - {
            "model",
            "input",
            "output",
            "scoring",
            "prune_ratio",
            "prune_ratios",
        }
        if options.keys() - valid:
            raise TypeError(f"Unknown extraction options: {sorted(options.keys() - valid)}")
        vars(self.args).update(options, keep_first=keep_first, keep_last=keep_last)
        from .scorers import load_model_and_tokenizer

        self.model, self.tokenizer = load_model_and_tokenizer(
            self.args.model, self.args.dtype, self.method
        )

    def process_record(self, record, *, prune_ratio=None, prune_ratios=None):
        """Accept original instruction/output or prompt/cot_full fields, return the full result."""
        if self.method == "random":
            from .baseline import process_one_random

            kwargs = {}
            if self.granularity is not None:
                kwargs["granularity"] = self.granularity
            if prune_ratio is not None:
                kwargs["prune_ratio"] = prune_ratio
            return process_one_random(
                record.get("instruction") or record.get("prompt") or "",
                record.get("cot_output", record.get("output")),
                record.get("cot_full") or record.get("cot"),
                prune_ratios_multi=prune_ratios,
                random_seed=self.random_seed,
                keep_first=self.keep_first,
                keep_last=self.keep_last,
                **kwargs,
            )
        from .scorers import process_record_attention, process_record_entropy_surprisal
        from .words import build_force_helper

        args = Namespace(**vars(self.args))
        if prune_ratio is not None:
            args.prune_ratio = prune_ratio
        args.prune_ratios = prune_ratios or []
        if self.method == "attention":
            return process_record_attention(record, self.model, self.tokenizer, args)
        helper = build_force_helper(self.tokenizer, args)
        return process_record_entropy_surprisal(record, self.model, self.tokenizer, args, helper)

    def compress(self, question, cot, *, prune_ratio=None):
        """Return the original compressed_cot, including tags produced by the selected script."""
        return self.process_record({"instruction": question, "output": cot}, prune_ratio=prune_ratio)[
            "compressed_cot"
        ]
