# Experimental scope and notation

This page summarizes the published study. The authoritative settings and results are in the [paper](paper.pdf). For running the source modules, see the [repository README](../README.md); for the historical/release compatibility boundary, see [reproduction notes](reproduction.md).

## Compression methods

**Extraction** (*Extraction-based Pruning*, Appendix D.1) scores the original reasoning trace and removes low-scoring units while retaining the order of the remaining text. The paper compares LLMLingua-2, entropy, and NLL, at token and step granularities. Token-level scores are aggregated over word units for selection (Appendix D.1).

**Summary** (*Summarization-based Rewriting*, Appendix D.2) uses a model to produce shorter reasoning under one of four structural constraints:

1. **SP — structural preservation:** trim surface redundancy while preserving the original logical sequence.
2. **SE — structural editing:** edit individual steps while retaining a similar reasoning path.
3. **SF — semantic fusion:** merge the information in multiple steps into more abstract statements.
4. **FR — framework replacement:** regenerate the rationale under a new predefined structure.

The original figure labels “Structure Strong / Medium / Light / None” refer to decreasing preservation of the original structure, not increasing restructuring. They correspond to SP / SE / SF / FR. Prompt templates are provided in Appendix A.

## Data, models, and evaluation

- **Short-CoT supervision:** 5,000 sampled NaturalReasoning instances.
- **Long-CoT supervision:** LIMO.
- **Primary student:** LLaMA-3.1-8B-Instruct; Qwen2.5 models provide cross-family and scale checks in Appendix E.
- **Fine-tuning:** LoRA using LLaMA-Factory; hyperparameters are listed in Appendix C, Table 5.
- **Math / Short-CoT:** GSM8K and MATH500.
- **Math / Long-CoT:** MATH500, AMC23, and AIME24.
- **General / both regimes:** GPQA Diamond and MMLU-Pro.
- **Main rewriter:** Gemini 2.5 Flash. GPT-4o-mini provides a cross-rewriter check in Appendix D.4.

Dataset names identify the source corpora, not a claim that processed subsets are hosted in this repository. The processed training datasets and checkpoints are not part of the present release.

## Ratios and metrics

The distinction between target compression, achieved compression, and deployment cost is central to the study.

- **Target training retention** is the intended kept fraction of the teacher rationale. A target of **0.7 means retaining 70%**, or nominally deleting 30%. The fixed targets studied are 0.9, 0.7, and 0.5.
- **Realized training retention** is the actual compressed-to-original trace-length ratio, averaged across training examples (Appendix D.3, Equation 11). Structural constraints and protection rules can make it differ from the target.
- **Inference token ratio** is the ratio of mean generated response lengths for the compressed-supervision student and its corresponding uncompressed baseline, including reasoning and final answer (Equation 12). **100% means baseline inference length; smaller values indicate fewer generated tokens.**
- **Accuracy** is the percentage of benchmark problems answered correctly. Token savings and accuracy must be assessed together.

Some paper figures use the label “Prune Ratio” for displayed compression settings. Use the paper’s retained-fraction definitions and surrounding experimental context when interpreting those axes. Original figure labels have been preserved in this repository.

Extraction takes the fraction to delete (`--prune-ratio 0.3`). Fixed-budget summary scripts multiply the original word count by the target fraction to keep (0.7 in this example). The two parameters point in opposite directions.

## Where to find the evidence

- **Sections 4–6:** importance criteria, restructuring, and compression budget.
- **Appendix A:** rewriting prompts.
- **Appendix B:** condition-aware decision guide.
- **Appendix C:** fine-tuning and evaluation details.
- **Appendix D:** scoring, pruning, and metric definitions.
- **Appendix E, Tables 7–9:** full numerical results.
- **Appendices F–L:** targeted ablations, diagnostic analyses, and examples.

Full numerical results are provided in Tables 7–9, Appendix E of the [paper](paper.pdf).
