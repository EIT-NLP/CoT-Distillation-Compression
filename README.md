<h2 align="center">When Compression Helps and When It Hurts:<br>Condition-Aware Analysis of Chain-of-Thought Distillation</h2>

<p align="center">
  <a href="https://aclanthology.org/2026.emnlp-main.1543/"><img src="assets/badge-paper.svg" alt="Paper: ACL Anthology"></a>
  <a href="docs/poster.pdf"><img src="assets/badge-poster.svg" alt="Poster: PDF"></a>
  <a href="https://aclanthology.org/2026.emnlp-main.1543/"><img src="assets/badge-venue.svg" alt="EMNLP 2026 Main Conference"></a>
  <a href="#citation"><img src="assets/badge-citation.svg" alt="Citation: BibTeX"></a>
</p>

<p align="center">
  <a href="#extraction">Extraction</a> · <a href="#summary">Summary</a> · <a href="#key-findings">Key findings</a> · <a href="#study-design">Study design</a> · <a href="#citation">Citation</a> · <a href="README_zh.md">中文</a>
</p>

## Introduction

Distilling reasoning traces into smaller models can reduce deployment costs. Yet redundant steps in teacher traces consume extra training tokens and may encourage verbose reasoning at inference time. **CoT compression** aims to shorten these traces while preserving the information needed for effective distillation.

**Extraction** retains selected tokens or steps from the original trace in their original order. **Summary** generates a shorter rationale by paraphrasing, merging steps, or regenerating the reasoning.

We study how the **importance criterion** interacts with the granularity of extraction (tokens or steps) and how **restructuring level** affects accuracy at a fixed target retention ratio. To guide the choice of **compression budget**, we distinguish target retention, realized training retention, and actual inference cost. Our experiments span two student model families, Math and General tasks, and Short-CoT and Long-CoT supervision.

<p align="center">
  <img src="assets/overview.png" width="490" alt="CoT compression pipeline: teacher reasoning is compressed through extraction or summarization, then used to fine-tune a smaller student.">
</p>

*Compression pipeline from Figure 1 of the paper. This repository collects the paper, poster, findings, and research resources.*

## Quick start

Use [`cotcompress/`](cotcompress/) from the repository root or copy it next to your script. Both modules work without installing the project.

| Method | What it does | Start here |
| --- | --- | --- |
| [Extraction](#extraction) | Keep selected tokens or steps in their original order. | [Scoring](cotcompress/extraction/scorers.py) · [Step selection](cotcompress/extraction/selection.py) · [Word grouping](cotcompress/extraction/words.py) |
| [Summary](#summary) | Rewrite a trace with control over how much its structure changes. | [Templates](cotcompress/summary/prompts/) · [Rewriting API](cotcompress/summary/compressor.py) |

Run these examples from the repository root with Python 3.10+. The first samples steps using the random baseline. The second previews a rewriting prompt. Both run offline without model weights or API keys.

```bash
python -m examples.extraction_demo
python -m examples.summary_demo --level se
```

For a **70% retention target**, use `prune_ratio=0.3` in Extraction and `retain_ratio=0.7` in Summary. The first specifies how much to remove. The second sets a word budget for the rewrite. Actual lengths vary.

## Extraction

Choose `entropy`, `nll` or `llmlingua2` to score a trace. Set `granularity="step"` to select whole steps or `"token"` for token-level extraction. [Figure 2](#key-findings) shows when the scoring method matters most.

```python
from cotcompress import Extractor

question = "What is the area of a 3 by 4 rectangle?"
cot = "Use width times length.\n\nCheck the dimensions again.\n\n3 × 4 = 12."

extractor = Extractor("random", granularity="step", random_seed=42)
print(extractor.compress(question, cot, prune_ratio=0.3))
```

<details>
<summary>Score once with entropy and extract at three budgets</summary>

For model scoring, install the [relevant dependencies](docs/installation.md) and use a trusted checkpoint. The following example uses the step-entropy flags from the research script and scores once for three budgets.

```python
extractor = Extractor(
    "entropy", model="meta-llama/Meta-Llama-3.1-8B-Instruct",
    granularity="step", wrap_with_think=False, token_detok=True,
    enable_llmlingua_force=False, protect_math_spans=False,
    protect_last_sentence=True,
)
row = extractor.process_record(
    {"instruction": question, "output": cot}, prune_ratios=[0.1, 0.3, 0.5]
)
print(row["step_entropy_dict1"])
print(row["compressed_cot_multi"])
```

</details>

<details>
<summary>How the scoring and selection rules work</summary>


- [Entropy and surprisal (NLL)](cotcompress/extraction/causal.py) align each prediction with its observed next token. Token centers determine step membership. Each step receives the arithmetic mean of its token scores.
- [LLMLingua-2](cotcompress/extraction/llmlingua2.py) packs the trace into windows and aggregates preserve probabilities at original offsets.
- [Step selection](cotcompress/extraction/selection.py) computes a percentile over unprotected steps and retains scores strictly above the threshold. Entropy, NLL and LLMLingua-2 force the last step by default for multi-step inputs. Set `keep_first` and `keep_last` independently in step mode. See [examples and ratio limits](docs/modules.md).
- [Token selection](cotcompress/extraction/words.py) forms word groups, sets a deletion budget over unprotected tokens and restores whole words to satisfy the minimum. The flags control mathematical spans, digits, forced tokens and repeated markers.
- [Periodic attention](cotcompress/extraction/attention.py) and the [random control](cotcompress/extraction/baseline.py) are separate research paths. The unified attention trigger now ends in `</think>`. The [implementation notes](docs/methods.md) describe the insertion boundary correction.

</details>

## Summary

Choose how closely the rewrite should follow the original reasoning. Fixed budgets use whitespace-separated words with a 15-word minimum. [Figure 3](assets/restructuring.png) compares the four levels across domains.

| Paper label | Source label | Instruction |
| --- | --- | --- |
| [SP](cotcompress/summary/prompts/sp.txt) | Strong | Remove redundant tokens while preserving the sequence of logical steps. |
| [SE](cotcompress/summary/prompts/se.txt) | Medium | Keep, delete, shorten or merge adjacent steps. |
| [SF](cotcompress/summary/prompts/sf.txt) | Light | Retain the key information needed to solve the question. |
| [FR](cotcompress/summary/prompts/fr.txt) | None | Construct a replacement solution using a complexity-dependent framework. |

```python
from cotcompress import make_prompt, summarize

question = "What is the area of a 3 by 4 rectangle?"
cot = "Use width times length.\n\nCheck the dimensions again.\n\n3 × 4 = 12."

print(make_prompt(question, cot, level="se", retain_ratio=0.7))

def rewrite_with(generate):
    return summarize(question, cot, level="se", retain_ratio=0.7, generate=generate)
```

Pass a function that takes one prompt and returns text. See [single-trace examples](docs/modules.md) and [batch processing](docs/data.md) for the original [short](cotcompress/summary/short.py), [long](cotcompress/summary/long.py), [free-budget](cotcompress/summary/short_free.py) and [GPT](cotcompress/summary/short_gpt.py) workers.

## Key findings

### 1. Granularity changes which scores work best

At the step level, different scoring methods often retain a common reasoning backbone. At the token level, preserving operators and numbers becomes critical as compression increases.

<details>
<summary>Figure 2 and analysis</summary>

At the **step level**, the paper's overlap analysis shows that different criteria can preserve a shared reasoning backbone, reducing sensitivity to criterion choice. At the **token level**, criterion choice becomes critical at high compression levels: symbol-aware criteria such as LLMLingua-2 better preserve the logical core, while unprotected entropy/NLL heuristics risk removing operators, numbers, and intermediate values.

[![Accuracy across Math/General and Short-/Long-CoT settings for step- and token-level LLMLingua-2, entropy, and NLL extraction.](assets/importance-and-granularity.png)](assets/importance-and-granularity.png)

*Figure 2: Accuracy comparisons across importance signals, granularities, domains, and supervision regimes. The shared-backbone analysis is reported in Section 4.3; token-deletion and symbol-protection evidence is provided in Section 4.2 and Appendix G.*

</details>

### 2. Math and general reasoning favor different rewrites

Math generally benefits from preserving the order of a derivation. On some general reasoning tasks, merging or restructuring steps can improve accuracy.

<details>
<summary>Figure 3 and analysis</summary>

**Math generally favors preserving the original reasoning structure.** Aggressive restructuring can disrupt the dependencies needed for a valid derivation; this penalty is especially clear in the Short-CoT results. On **General tasks**, stronger rewriting can instead act as a denoiser, with semantic fusion and framework replacement matching or exceeding structure-preserving baselines in several settings.

We examine four levels, from least to most restructuring: **structural preservation (SP)**, **structural editing (SE)**, **semantic fusion (SF)**, and **framework replacement (FR)**.

[![Accuracy and token ratios across four restructuring levels, two student model families, and Math/General and Short-/Long-CoT settings.](assets/restructuring.png)](assets/restructuring.png)

*Figure 3: Bars show accuracy; orange lines show inference token ratios. “Structure Strong / Medium / Light / None” describe decreasing structural fidelity, corresponding to SP / SE / SF / FR. The four panels compare Math and General tasks under Short-CoT and Long-CoT supervision.*

</details>

### 3. Shorter training traces do not guarantee proportional inference savings

With short traces, inference length tracks training retention more closely. With long traces, students can still produce verbose answers after learning from compressed supervision.

<details>
<summary>Figure 5 and analysis</summary>

As the compression budget shrinks, accuracy follows a **plateau-then-drop** pattern, with tolerance shaped by the task domain and source-CoT regime. Math is generally more sensitive to compression, while Long-CoT supervision supports a wider compression range.

Whether training compression translates into deployment savings also depends on the regime. Under **Short-CoT supervision**, students learn concise reasoning patterns, and inference token ratios closely track realized training retention. Under **Long-CoT supervision**, verbose habits persist despite concise supervision, leaving inference cost substantially above the training retention ratio. **The training ratio is therefore an optimistic lower bound, rather than a precise predictor of deployment cost, in the Long-CoT regime.**

<p align="center">
  <a href="assets/training-vs-inference.png"><img src="assets/training-vs-inference.png" width="620" alt="Inference token ratio versus realized training retention: Short-CoT points follow the diagonal more closely, while Long-CoT settings show an efficiency gap."></a>
</p>

*Figure 5 of the paper. A training retention ratio of 0.5 means half the teacher-trace length; it does not imply half the inference cost.*

</details>

See [Appendix E, Tables 7–9](docs/paper.pdf) for full numerical results.

## Study design

We compare three importance signals, four rewriting levels and target retention of 90%, 70% and 50% under both short and long supervision.

<details>
<summary>Models, datasets, evaluation tasks and metrics</summary>

- **Extraction** (Appendix D.1, *Extraction-based Pruning*) — LLMLingua-2, entropy, and NLL importance signals, compared at token and step granularities.
- **Summary** (Appendix D.2, *Summarization-based Rewriting*) — four restructuring levels using Gemini 2.5 Flash; a cross-rewriter check with GPT-4o-mini is reported in Appendix D.4.
- **Budgets:** target retention ratios of 0.9, 0.7, and 0.5, plus free-ratio rewriting settings. Actual retention is measured separately.
- **Supervision:** a 5,000-example NaturalReasoning subset for Short-CoT, and LIMO for Long-CoT.
- **Students:** LLaMA-3.1-8B-Instruct, with Qwen2.5 models used for cross-family and scale checks.
- **Math evaluation:** GSM8K and MATH500 for Short-CoT; MATH500, AMC23, and AIME24 for Long-CoT.
- **General evaluation:** GPQA Diamond and MMLU-Pro for both regimes.
- **Metrics:** answer accuracy, realized training retention, and inference token ratio relative to the corresponding uncompressed baseline.

</details>

## Training and evaluation

[Three LoRA configurations](configs/train/) and [six benchmark presets](configs/eval/) document representative settings. See [evaluation notes](docs/evaluation.md) for the MMLU-Pro prompt change and [verification scope](docs/validation.md) for the checks performed. Processed training data, checkpoints and evaluation code are excluded.

## Resources and release status

- **Paper and poster** · [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1543/) · [Paper PDF](docs/paper.pdf) · [Poster PDF](docs/poster.pdf) · [BibTeX](CITATION.bib)
- **Compression tools** · [Extraction](cotcompress/extraction/) · [Summary](cotcompress/summary/) · [Examples](examples/) · [Dependencies](docs/installation.md)
- **Study materials** · [Experimental settings](docs/experiments.md) · [Prompt archive](docs/historical-prompts/) · [Implementation sources](docs/provenance.md) · [Reproduction notes](docs/reproduction.md)

## Citation

```bibtex
@inproceedings{lyu-etal-2026-compression,
  title = {When Compression Helps and When It Hurts: Condition-Aware Analysis of Chain-of-Thought Distillation},
  author = {Lyu, Siyang and Chen, Xinghao and Sun, Zhijing and Liu, Tong and Zhu, Dawei and Shen, Xiaoyu},
  editor = {Lee, Hung-Yi and Dev, Sunipa and Li, Jessy and Elliott, Desmond},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  month = oct,
  year = {2026},
  address = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2026.emnlp-main.1543/},
  pages = {35204--35231},
  ISBN = {979-8-89176-459-0}
}
```

## Acknowledgments

We thank the contributors to [LLMLingua](https://github.com/microsoft/LLMLingua) and [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory), as well as the authors of the datasets and models used in this study.

We adapted our evaluation code from [AStar-Thought](https://github.com/AI9Stars/AStar-Thought). We thank its authors and the teams behind [SkyThought](https://github.com/NovaSky-AI/SkyThought), which AStar-Thought builds on for evaluation, and [Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math), which informed its mathematical answer parser.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and license boundaries. Software in this release is MIT-licensed; paper, figures, poster, external software, datasets, and models retain their respective terms.
