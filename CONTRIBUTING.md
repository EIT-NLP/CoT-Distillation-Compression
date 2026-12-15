# Contributing

Install the core package with `python -m pip install -e '.[dev]'`, then run `python -m pytest -q` and `python scripts/check_release.py`.

For algorithm changes, explain the retention unit, preservation policy, model/tokenizer revisions, and differences from the historical scripts. Keep paid API and GPU tests opt-in. Do not silently change benchmark scoring, exclude timeout cases from denominators, or mix prompts between resumed runs.

Bug reports should include the command, package/Python versions, a synthetic minimal input, expected versus observed behavior, and a redacted traceback. Keep credentials, private source data, and checkpoints out of issues and pull requests.

Source references and third-party notices belong with new integrations. Changes intended to reproduce a published setting should identify the frozen configuration and data provenance.
