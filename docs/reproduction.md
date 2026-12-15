# Scope of the release

The [paper](paper.pdf) reports experiments across reasoning regimes and model families. This release exposes the research functions through package imports. The source snapshot contains multiple scripts and template assignments. It does not identify every historical command, environment, tokenizer revision or checkpoint.

- Keep scorer, input wrapping, granularity, answer boundaries, math protection, tokenizer and decoding flags with the output. The extracted unified caller follows its own defaults. The earlier LLMLingua-2 last-line helper is available by its distinct function name. No automatic dataset-based rule switching is applied.
- The four summary workers use their own active literals. The [prompt collection](historical-prompts/) also preserves other assignments. The GPT worker specifies gpt-5-mini, while the paper materials describe a GPT-4o-mini check. The snapshot alone cannot resolve that mapping.
- The attention trigger and insertion boundaries include release fixes documented in [methods](methods.md).
- Training uses portable templates and external LLaMA-Factory. The [evaluation configurations](evaluation.md) document the six tasks. The evaluation code is external. Processed training data and model checkpoints are excluded.

See [validation](validation.md) for the tests and their limits.
