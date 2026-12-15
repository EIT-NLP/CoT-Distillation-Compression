# Compression implementation

## Extraction

[The unified caller](../cotcompress/extraction/scorers.py) prepares the question and trace, scores once, and loops over deletion fractions. The causal path uses full logits for entropy or observed-token surprisal. The [LLMLingua-2 scorer](../cotcompress/extraction/llmlingua2.py) uses the preserve class and re-encodes overflow spans. It pools probabilities at repeated offsets. The caller requests stride 128 and an allowance of 16 tokens.

[Step selection](../cotcompress/extraction/selection.py) splits at blank lines. Scores are assigned by token center and averaged per step. An empty step uses the global median when available. The unified selector excludes protected steps from its percentile population, applies the percentile at `100 * prune_ratio + 1`, and keeps strict exceedances and protected steps. By default the historical flag adds only the last step when there are at least two steps. The two optional endpoint overrides apply after threshold estimation. See the [defaults by method](modules.md). Use the study settings 0.1, 0.3 or 0.5. The original percentile expression can exceed 100 for extreme inputs.

[Word selection](../cotcompress/extraction/words.py) gives each word the mean importance of its tokens. The default percentile population repeats each unprotected word mean by its token count. Protected tokens are excluded from the deletion budget. Whole words are restored in descending score order if too few tokens remain. Optional force-token handling and duplicate removal follow the original source. Decoding retained token IDs and deleting spans take different reconstruction paths.

## Attention

The [base function](../cotcompress/extraction/attention.py) uses a summary prompt containing a closing think marker, aggregates attention from a local window and applies a five-token minimum for mean step pooling. The released unified caller passes `Time is up. Summarise.</think>` every four steps and at the end. Eager attention makes layer weights available. For an inserted block `[s, e)`, a token ending at `s` stays in place, overlaps are masked and a token starting at `e` shifts back by the full insertion length. These offsets reference the reconstructed text with normalized step separators. Preserve the original question, wrapping and whitespace when comparing token positions.

## Summary

See the [source template guide](modules.md). Fixed targets use `max(15, int(len(answer.split()) * ratio))`. In the free-budget script the computed limit is metadata and is omitted during prompt formatting. The workers retain output formatting, including word-count lines. Actual compression ratios in those scripts use tokenizer lengths. See [paper metrics](experiments.md) for the definitions used in the study.
