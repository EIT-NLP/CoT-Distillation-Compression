"""Run the original random control on one synthetic trace, without model weights."""

import json
from pathlib import Path

from cotcompress import Extractor

if __name__ == "__main__":
    row = json.loads(Path(__file__).with_name("toy.jsonl").read_text().splitlines()[0])
    extractor = Extractor("random", granularity="step", random_seed=42)
    print(row["instruction"])
    print(row["output"])
    for ratio in (0.1, 0.5):
        print(f"\nRequested deletion {ratio:.0%}")
        print(extractor.compress(row["instruction"], row["output"], prune_ratio=ratio))
