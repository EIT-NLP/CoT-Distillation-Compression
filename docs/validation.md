# Verification scope

The extraction definitions were compared with their source syntax trees, accounting for package-relative imports, parser wiring and one name collision between answer-boundary helpers. The four summary workers and the source template text were checked separately.

The release adds step endpoint controls, fixes the unified attention trigger and offset mapping, and uses eager attention. Batch summary adds template checks and shorter Gemini retry schedules.

A local replay used saved step scores, the original selector and group-specific boundary settings inferred from archived outputs. These were chosen after inspecting the data. One LLMLingua-2 group used a proxy tokenizer for the answer boundary. This check isolates selection and cannot identify the original launch commands or establish end-to-end equivalence. The public runner does not infer these settings from a filename.

Run `python -m pytest -q`, `python scripts/check_release.py` and `bash scripts/demo.sh` for offline checks. With model dependencies installed, `python -m scripts.smoke_models` exercises entropy, NLL and LLMLingua-2 on small randomly initialized CPU models. Attention runs through both the unified step and token paths and the base function. See [known limitations](methods.md).

No paid API requests, full training runs or paper-scale GPU evaluations were performed during packaging.
