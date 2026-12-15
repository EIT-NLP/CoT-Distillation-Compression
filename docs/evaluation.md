# Evaluation settings

The [configuration files](../configs/eval/) record dataset identifiers, task handlers, question and answer fields, prompt templates and generation settings. The release includes these for reference. For reported scores and experimental details, see the [paper](paper.pdf), including Appendix C.

| Training data | Math benchmarks | General benchmarks |
| --- | --- | --- |
| NaturalReasoning (short CoT) | [GSM8K](../configs/eval/gsm8k.json), [MATH500](../configs/eval/math500.json) | [GPQA Diamond](../configs/eval/gpqa_diamond.json), [MMLU-Pro](../configs/eval/mmlu_pro.json) |
| LIMO (long CoT) | [MATH500](../configs/eval/math500.json), [AMC23](../configs/eval/amc23.json), [AIME24](../configs/eval/aime24.json) | GPQA Diamond, MMLU-Pro |

**MMLU-Pro.** The [archived prompt](../configs/eval/mmlu_pro.legacy-template.txt) lists A–D. The release configuration lists A–J. This is a change made during packaging. The configuration alone cannot establish which prompt produced a historical score.

## Sources

Our experiments adapted [AStar-Thought](https://github.com/AI9Stars/AStar-Thought/tree/66033191e73298204824c717e0b736011cb52fe3/astarthought/evals) for evaluation with vLLM. AStar-Thought builds on [SkyThought](https://github.com/NovaSky-AI/SkyThought) and credits [Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math) for mathematical answer parsing. The release omits inference and scoring code.
