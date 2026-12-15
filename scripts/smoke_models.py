"""Optional CPU runtime checks with tiny random local models; no downloads."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/model-smoke.json"))
    args = parser.parse_args()
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (
        BertConfig,
        BertForTokenClassification,
        GPT2Config,
        GPT2LMHeadModel,
        PreTrainedTokenizerFast,
    )
    from cotcompress import Extractor

    torch.manual_seed(42)
    corpus = [
        "A rectangle is 3 by 4.\n\nIts area is 3 times 4.\n\nThe answer is 12.",
        "Time is up. Summarise. </think> <think>",
        "What is the area?",
    ]
    checks = []
    with tempfile.TemporaryDirectory(prefix="cot-tiny-model-") as temporary:
        root = Path(temporary)
        backend = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]"]))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", model_max_length=128
        )
        causal, classifier = root / "causal", root / "classifier"
        tokenizer.save_pretrained(causal)
        tokenizer.save_pretrained(classifier)
        GPT2LMHeadModel(
            GPT2Config(vocab_size=len(tokenizer), n_positions=256, n_embd=16, n_layer=1, n_head=2)
        ).save_pretrained(causal)
        BertForTokenClassification(
            BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=128,
                id2label={0: "drop", 1: "preserve"},
            )
        ).save_pretrained(classifier)
        for method in ["entropy", "nll", "llmlingua2", "attention"]:
            for granularity in ("step", "token"):
                extractor = Extractor(
                    method,
                    str(classifier if method == "llmlingua2" else causal),
                    granularity=granularity,
                    dtype="float32",
                    wrap_with_think=False,
                    token_detok=True,
                    protect_math_spans=False,
                )
                row = {"instruction": corpus[2], "output": corpus[0]}
                result = extractor.process_record(row, prune_ratios=[0.3, 0.5])
                text = result["compressed_cot_multi"][1]["compressed_cot"]
                assert text and text == extractor.compress(corpus[2], corpus[0], prune_ratio=0.5)
                checks.append({"method": method, "granularity": granularity})
        # Test the base function separately with its own unchanged default prompt.
        from cotcompress.extraction.attention import periodic_summary_attn_scores
        from cotcompress.extraction.selection import split_steps
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(causal, attn_implementation="eager").eval()
        steps, spans = split_steps(corpus[0])
        rows, _, _, debug = periodic_summary_attn_scores(
            model, tokenizer, corpus[2], corpus[0], steps, spans
        )
        assert len(rows) == 3 and debug["num_triggers"] > 0
        checks.append({"method": "attention", "entry": "base function"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "status": "pass",
                "model_weights": "randomly_initialized_local_fixtures",
                "network_calls": 0,
                "purpose": "Runtime integration, not benchmark performance",
                "checks": checks,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Model checks passed (unified and base attention); report: {args.output}")


if __name__ == "__main__":
    main()
