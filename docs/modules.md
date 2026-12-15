# Extraction and Summary

Copy the entire `cotcompress/` folder next to your script. To use one module independently, copy `cotcompress/extraction/` and import `from extraction import Extractor`, or copy `cotcompress/summary/` including its prompts and import `from summary import make_prompt, summarize`. Keep the accompanying license and third-party notices.

## Extraction

```python
from cotcompress import Extractor

q = "What is the area?"
cot = "Sides are 3 and 4.\n\nMultiply them.\n\nThe area is 12."
random_control = Extractor("random", granularity="step", random_seed=42)
print(random_control.compress(q, cot, prune_ratio=0.3))
```

The model methods use `entropy`, `surprisal` (alias `nll`), `llmlingua` (alias `llmlingua2`) or `attention`. The unified script defaults to token selection, wrapping, mathematical protection, last-sentence protection, forced tokens and duplicate handling. Use the original argument names as Python keywords. Keep the actual run flags with your results.

```python
def extract(rows, checkpoint):
    model = Extractor(
        "entropy", checkpoint, granularity="step",
        wrap_with_think=False, token_detok=True,
        enable_llmlingua_force=False, protect_math_spans=False,
        protect_last_sentence=True,
    )
    for row in rows:
        yield model.process_record(row, prune_ratios=[0.1, 0.3, 0.5])
```

Supply `instruction` and `output` for plain question/trace pairs. The original unified caller accepts a tagged trace in `cot_full`. The deletion ratios above correspond to nominal retention of 90%, 70% and 50%. Model scoring uses NumPy, PyTorch and Transformers with a fast tokenizer. The causal loader enables remote model code, so use a trusted source. Optional LLMLingua word helpers affect segmentation. The attention loader uses eager attention to request attention matrices. The unified short trigger now ends in `</think>`.

### Control the first and last steps

```python
extractor = Extractor("random", granularity="step", random_seed=42,
                      keep_first=True, keep_last=False)
print(extractor.compress(q, cot, prune_ratio=0.8))
```

Each flag can be omitted independently. Set it to `True` to guarantee inclusion or `False` to let ordinary scoring, sampling and protection decide. The flags only affect step extraction. Last-sentence and math protection can still preserve the final step. The percentile population stays the same.

| Method | Default forced steps |
| --- | --- |
| Entropy, NLL, LLMLingua-2 | Last for two or more steps |
| Attention | First and last for two or more steps |
| Random | First and last for three or more steps |

For percentile selection, the study uses deletion fractions 0.1, 0.3 and 0.5. With eligible candidates, `100 * prune_ratio + 1` can exceed 100 above 0.99. At zero, step selection can still discard the minimum. Word selection keeps all tokens at zero. Use the input directly for an uncompressed reference.

## Summary

The four fixed-budget templates are literal assignments from `summary_prompt.py` at lines 46, 71, 103 and 181. Choose `sp`, `se`, `sf` or `fr`. Two free-budget templates from the same collection are `sp_free` and `sf_free`. No template is synthesized for missing combinations.

```python
from cotcompress import make_prompt, summarize

print(make_prompt(q, cot, "se", 0.7))
print(make_prompt(q, cot, "sf_free"))

def compress_with(generate):
    return summarize(q, cot, level="se", retain_ratio=0.7, generate=generate)
```

A generator receives one prompt and returns a string. For a coroutine, use `await asummarize(...)`. These single-call helpers preserve the returned text after the original whitespace trimming. The following modules also retain their own script-specific prompt literals and generation loops.

| Script module | Model in snapshot | Budget | Concurrent requests |
| --- | --- | --- | ---: |
| short | gemini-2.5-flash | 0.9 | 30 |
| long | gemini-2.5-flash | 0.5 | 8 |
| short_free | gemini-2.5-flash | Self-determined, 0.7 recorded for metadata | 30 |
| short_gpt | gpt-5-mini | 0.7 | 8 |

```python
from cotcompress.summary import short

async def run_one(gemini_model, tokenizer, sample):
    process_sample = short.bind(gemini_model)
    return await process_sample(sample, 1, tokenizer)
```

The Gemini worker expects a client with `generate_content_async`. The long worker additionally takes an asyncio semaphore. The GPT worker takes a line number, sample, tokenizer and writable output stream. Live calls send your data to the chosen provider and may incur charges. The original workers can print prompts or errors, so protect logs.

## Resume a batch

Pass the worker returned by `bind` directly to `run`. Keep the output and its companion `.prompt.json` together. Each snapshot records the literal template before formatting, its SHA-256 digest, the script, configured model and ratio. A different template or setting, or a nonempty result without a snapshot, requires a new output path. Keep the input and line order unchanged. The snapshot does not identify individual inputs.

Gemini retries 429, DNS and 500 failures after 60 and 120 seconds, then returns `None` on the third failure. Batch output records this as JSON `null`. A later run may retry it. An error object with a line number still counts as processed. Check successful rows before downstream use.
