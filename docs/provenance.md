# Implementation sources

The original extraction functions are grouped by responsibility. Each summary worker receives its client from the caller so the code can be imported without credentials.

| Original source | Public modules |
| --- | --- |
| `cot_prune_extraction_main.py` | [Unified caller](../cotcompress/extraction/scorers.py), [word selection](../cotcompress/extraction/words.py), [step selection](../cotcompress/extraction/selection.py), [arguments](../cotcompress/extraction/options.py) |
| `cot_prune_extraction_base.py`, `utils.py` | [Causal scoring](../cotcompress/extraction/causal.py), [answer and math protection](../cotcompress/extraction/selection.py), [attention and offsets](../cotcompress/extraction/attention.py) |
| `cot_step_llmlingua2_prune_window_new.py` | [Window scorer](../cotcompress/extraction/llmlingua2.py), last-line boundary helper |
| `cot_prune_random.py` | [Random control](../cotcompress/extraction/baseline.py) |
| `summary_for_short.py`, `summary_for_long.py`, `summary_for_short_free.py`, `summary_for_short_gpt.py` | [Per-script workers and templates](../cotcompress/summary/) |
| `summary_prompt.py` | [Original assignment snapshots](historical-prompts/manifest.json) and [template guide](modules.md) |

- `configs/train/`: YAML settings extracted from the local LLaMA-Factory configuration directories. Framework source remains external.
- `configs/eval/`: task data and prompt presets derived from project settings. MMLU-Pro choices are explicitly corrected for the release and the old prompt is preserved.
- `docs/paper.pdf`, `docs/poster.pdf`, `assets/`, `CITATION.bib`: copied from the existing paper-resource release; attribution retained in `asset-sources.md`.

## Frozen upstream references

- AStar-Thought: `66033191e73298204824c717e0b736011cb52fe3`.
- LLaMA-Factory: `42afe1ddd51508efad7f37fbbb3c08d05d993b45`.

These are the inspected local base commits. They are distinct from the current upstream default branch. Optional dependency ranges describe compatibility families, not a complete historical environment lockfile.

The local `extraction/README.md` carried the Step Entropy project's text and citation. That establishes a documentation/research lineage, but not enough evidence to assign every local function's authorship to an upstream project. The release therefore credits the lineage and records the actual inspected source map rather than inventing a complete authorship history.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for licensing boundaries and [reproduction notes](reproduction.md) for behavior changes.
