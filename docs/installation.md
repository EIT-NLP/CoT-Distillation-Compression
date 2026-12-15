# Environments

Run the Python examples from the repository root, or copy the [source folder](../cotcompress/) including its prompt files. The single-example random control and prompt preview need only Python 3.10+. The batch random control also uses NumPy and tqdm.

- **Models.** Use NumPy, tqdm, PyTorch, Transformers, Accelerate and a compatible fast tokenizer. Optional `llmlingua.utils` provides the original tokenizer-specific word helpers. Without these helpers the source falls back to whitespace boundaries. Record which environment was used. The causal loader retains `trust_remote_code=True` from the research code. Use only trusted model sources.
- **Summary.** The Gemini scripts use `google-generativeai` and `GEMINI_API_KEY`. The GPT script uses the OpenAI async client and `OPENAI_API_KEY`. Batch token counts use Transformers. Prompt previews need no SDK, account or model. Keep prompts, logs and keys private.
- **Optional setup.** The [project metadata](../pyproject.toml) lists dependency groups for full checkouts. The importable modules do not require installation of this project.

## Training environment

`scripts/bootstrap_upstream.py llamafactory` clones the exact local reference commit into `external/LLaMA-Factory`. It never updates another checkout. Follow the upstream installation instructions for the appropriate CUDA/PyTorch build, then install `external/LLaMA-Factory[torch,metrics]` and PyYAML in that environment. Long-CoT LLaMA recipes request FlashAttention-2 and DeepSpeed ZeRO-2, which need their own compatible installations; the Qwen recipe does not request DeepSpeed. Before training, register your data with LLaMA-Factory and set `dataset`, `dataset_dir` and `output_dir` in your copy of the selected [configuration](../configs/train/).

## Development and package checks

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/check_release.py
python -m build
```

Core CI uses Python 3.10 and 3.12 without API keys, GPU jobs, or model downloads. Optional scorer tests use tiny mocked tensors if PyTorch is present; they skip otherwise. See [validation status](validation.md) for what was actually checked in preparing this release.
