# Sources and license boundaries

This release provides compression tools and experiment configurations. It does not claim authorship of upstream scoring models, training frameworks, evaluation task implementations, or datasets.

- **LLMLingua / LLMLingua-2**, Microsoft, MIT: <https://github.com/microsoft/LLMLingua>. Used as a model/algorithm dependency. The release uses Hugging Face token-classification inference and project-specific CoT selection; upstream implementation is not vendored. Model weights retain their model-card terms.
- **LLaMA-Factory**, hiyouga and contributors, Apache-2.0: <https://github.com/hiyouga/LlamaFactory>. Training framework. This release includes three representative YAML configurations. The framework is available separately. Local reference commit: `42afe1ddd51508efad7f37fbbb3c08d05d993b45`.
- **AStar-Thought**, AI9Stars: <https://github.com/AI9Stars/AStar-Thought>. The local research evaluation was adapted from this project. The reference checkout for the task settings is `66033191e73298204824c717e0b736011cb52fe3`. A project-level license file was not found in that local snapshot; this release assigns no license to upstream material and does not redistribute it.
- **SkyThought**, NovaSky-AI, Apache-2.0: <https://github.com/NovaSky-AI/SkyThought>. Source of the AStar evaluation subsystem, evidenced by its retained README and code references. Consult upstream notices when obtaining that implementation.
- **Qwen2.5-Math**, QwenLM: <https://github.com/QwenLM/Qwen2.5-Math>. The external AStar mathematics parsing file explicitly credits this source. No parser code is copied into this package.
- **CoT Compression via Step Entropy**: <https://github.com/staymylove/COT_Compresstion_via_Step_entropy>. The local extraction folder retained this project's README and citation. The release credits this research lineage; it does not infer exact code authorship from that README alone.
- **vLLM**, Hugging Face Transformers/Datasets, PyTorch, Google Generative AI SDK, and OpenAI Python SDK are installed separately and retain their own licenses.

NaturalReasoning, LIMO, GSM8K, MATH500, GPQA, MMLU-Pro, AIME/AMC datasets, and LLaMA/Qwen models retain their source terms and access requirements. Full processed data and model checkpoints are excluded. `examples/toy.jsonl` is project-created synthetic material.

Published paper/figure attribution and the poster's provenance are in [docs/asset-sources.md](docs/asset-sources.md). The software license does not replace those terms.
