<h2 align="center">When Compression Helps and When It Hurts:<br>Condition-Aware Analysis of Chain-of-Thought Distillation</h2>

<p align="center">
  <a href="https://aclanthology.org/2026.emnlp-main.1543/"><img src="assets/badge-paper.svg" alt="Paper: ACL Anthology"></a>
  <a href="docs/poster.pdf"><img src="assets/badge-poster.svg" alt="Poster: PDF"></a>
  <a href="https://aclanthology.org/2026.emnlp-main.1543/"><img src="assets/badge-venue.svg" alt="EMNLP 2026 Main Conference"></a>
</p>

<p align="center">
  <a href="#key-findings">💡 Key Findings</a> · <a href="#study-design">🧪 Study Design</a> · <a href="#resources-and-release-status">📦 Resources</a> · <a href="#citation">📝 Citation</a>
</p>

## Introduction

Distilling the reasoning traces of large reasoning models into smaller students offers an alternative to costly direct deployment. However, teacher traces often contain redundant verification, speculative detours, and repeated reformulations. These verbose traces increase training-token consumption and may teach students to generate unnecessarily long reasoning at inference time. **CoT compression aims to shorten reasoning supervision while preserving the information needed for effective distillation.**

Existing methods follow two main routes: **selective pruning**, which deletes parts of the original trace, and **generative rewriting**, which produces shorter rationales through paraphrasing, step fusion, or structured regeneration. Yet three factors remain insufficiently understood: pruning granularity is often entangled with the importance criterion; restructuring is rarely isolated from compression ratio; and compression budgets are not systematically evaluated across task domains and reasoning regimes.

We reframe CoT compression as a controlled design problem along three dimensions: **importance criterion**, which determines what content is retained; **restructuring level**, which describes how strongly the original reasoning organization is changed; and **compression budget**, which separates target retention, realized training retention, and actual inference cost. We study these dimensions across **two student model families, Math and General domains, and Short-CoT and Long-CoT supervision**, deriving condition-aware guidance for matching compression to the task and deployment setting.

<p align="center">
  <img src="assets/overview.png" width="490" alt="CoT compression pipeline: teacher reasoning is selectively pruned or rewritten, then used to fine-tune a smaller student.">
</p>

*Compression pipeline from Figure 1 of the paper. This repository collects the paper, poster, findings, and research resources.*

## Key findings

### 1. Importance criterion utility is governed by granularity

At the **step level**, the paper's overlap analysis shows that different criteria can preserve a shared reasoning backbone, reducing sensitivity to criterion choice. At the **token level**, criterion choice becomes critical under aggressive pruning: symbol-aware criteria such as LLMLingua-2 better preserve the logical core, while unprotected entropy/NLL heuristics risk removing operators, numbers, and intermediate values.

[![Accuracy across Math/General and Short-/Long-CoT settings for step- and token-level LLMLingua-2, entropy, and NLL pruning.](assets/importance-and-granularity.png)](assets/importance-and-granularity.png)

*Figure 2: Accuracy comparisons across importance signals, granularities, domains, and supervision regimes. The shared-backbone analysis is reported in Section 4.3; token-deletion and symbol-protection evidence is provided in Section 4.2 and Appendix G.*

### 2. The effect of restructuring inverts across domains

**Math generally favors preserving the original reasoning structure.** Aggressive restructuring can disrupt the dependencies needed for a valid derivation; this penalty is especially clear in the Short-CoT results. On **General tasks**, stronger rewriting can instead act as a denoiser, with semantic fusion and framework replacement matching or exceeding structure-preserving baselines in several settings.

We examine four levels, from least to most restructuring: **structural preservation (SP)**, **structural editing (SE)**, **semantic fusion (SF)**, and **framework replacement (FR)**.

[![Accuracy and token ratios across four restructuring levels, two student model families, and Math/General and Short-/Long-CoT settings.](assets/restructuring.png)](assets/restructuring.png)

*Figure 3: Bars show accuracy; orange lines show inference token ratios. “Structure Strong / Medium / Light / None” describe decreasing structural fidelity, corresponding to SP / SE / SF / FR. The four panels compare Math and General tasks under Short-CoT and Long-CoT supervision.*

### 3. Training compression does not guarantee proportional inference savings

As the compression budget shrinks, accuracy follows a **plateau-then-drop** pattern, with tolerance shaped by the task domain and source-CoT regime. Math is generally more sensitive to compression, while Long-CoT supervision supports a wider compression range.

Whether training compression translates into deployment savings also depends on the regime. Under **Short-CoT supervision**, students learn concise reasoning patterns, and inference token ratios closely track realized training retention. Under **Long-CoT supervision**, verbose habits persist despite concise supervision, leaving inference cost substantially above the training retention ratio. **The training ratio is therefore an optimistic lower bound, rather than a precise predictor of deployment cost, in the Long-CoT regime.**

<p align="center">
  <a href="assets/training-vs-inference.png"><img src="assets/training-vs-inference.png" width="620" alt="Inference token ratio versus realized training retention: Short-CoT points follow the diagonal more closely, while Long-CoT settings show an efficiency gap."></a>
</p>

*Figure 5 of the paper. A training retention ratio of 0.5 means half the teacher-trace length; it does not imply half the inference cost.*

Full numerical results are provided in **Tables 7–9, Appendix E** of the [paper](docs/paper.pdf).

## Study design

- **Selective pruning:** LLMLingua-2, entropy, and NLL importance signals, compared at token and step granularities.
- **Generative rewriting:** four restructuring levels using Gemini 2.5 Flash; a cross-rewriter check with GPT-4o-mini is reported in Appendix D.4.
- **Budgets:** target retention ratios of 0.9, 0.7, and 0.5, plus free-ratio rewriting settings. Actual retention is measured separately.
- **Supervision:** a 5,000-example NaturalReasoning subset for Short-CoT, and LIMO for Long-CoT.
- **Students:** LLaMA-3.1-8B-Instruct, with Qwen2.5 models used for cross-family and scale checks.
- **Math evaluation:** GSM8K and MATH500 for Short-CoT; MATH500, AMC23, and AIME24 for Long-CoT.
- **General evaluation:** GPQA Diamond and MMLU-Pro for both regimes.
- **Metrics:** answer accuracy, realized training retention, and inference token ratio relative to the corresponding uncompressed baseline.

See [experimental details and notation](docs/experiments.md). Full prompts, settings, and numerical results are in the [paper and appendices](docs/paper.pdf).

## Resources and release status

- **Available:** [formal publication record](https://aclanthology.org/2026.emnlp-main.1543/), [paper PDF](docs/paper.pdf), [poster PDF](docs/poster.pdf), paper figures, and [BibTeX](CITATION.bib).
- **Available in the paper:** rewriting prompts (Appendix A), a condition-aware decision guide (Appendix B), training/evaluation details (Appendix C), compression definitions (Appendix D), and full numerical results (Appendix E).
- **Compression toolkit — being prepared:** reusable extraction and rewriting tools are being organized for a separate repository under [Siyang Lyu’s GitHub account](https://github.com/IamLeon2022). A direct repository link will be added here when the release is public.
- **Not yet released here:** processed training datasets, model checkpoints, and executable training/evaluation configurations.

This is the **paper’s research-resource repository**. The software release will be linked from this page; the current repository does not yet provide an executable reproduction pipeline.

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
