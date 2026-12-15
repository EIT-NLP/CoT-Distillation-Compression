# Data and batch commands

The [synthetic examples](../examples/toy.jsonl) contain `instruction` and `output` for the unified extractor and summary scripts. The random batch script reads `cot_output` instead of `output`. The file includes both names for this reason. The unified extractor also accepts `prompt` and a tagged `cot_full`. Preserve the original wrapping choices.

## Extract

```bash
python -m cotcompress prune --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --input examples/toy.jsonl --output outputs/entropy.jsonl \
  --scoring entropy --granularity step --prune-ratios 0.1,0.3,0.5 \
  --no-wrap-with-think --token-detok --disable-llmlingua-force \
  --no-protect-math-spans --protect-last-sentence
```

For step pruning, combine `--keep-first` or `--no-keep-first` with `--keep-last` or `--no-keep-last`. Omit either to use its [method default](modules.md).

Multiple budgets produce `compressed_cot_multi` with one entry per ratio. A single budget produces `compressed_cot`. The original batch extractor logs and skips record failures. Compare input and output counts before training. Use new output paths to avoid overwriting existing runs.

## Rewrite

```bash
python -m cotcompress rewrite --script long --input examples/toy.jsonl --dry-run
```

For a live run, replace `--dry-run` with `--output outputs/long.jsonl` and configure the SDK credentials. The dry run prints the first formatted prompt only. The original scripts append results and resume by line number. Use a fresh path if the order, inputs, prompt or model changes. Inspect errors and empty responses separately. Provider calls can incur charges. Do not publish prompts, logs or credentials.

Keep `outputs/long.jsonl.prompt.json` with the result. Reusing a path with a different template, script, model or ratio stops before generation. Nonempty legacy outputs without a snapshot also require a fresh path. See [resume and failure handling](modules.md#resume-a-batch).
