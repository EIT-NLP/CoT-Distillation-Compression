"""Print a prompt from the original template collection. No network requests."""

import argparse
import json
from pathlib import Path

from cotcompress import make_prompt
from cotcompress.summary import LEVELS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=LEVELS, default="se")
    parser.add_argument("--retain-ratio", type=float, default=0.7)
    args = parser.parse_args()
    row = json.loads(Path(__file__).with_name("toy.jsonl").read_text().splitlines()[0])
    print(make_prompt(row["instruction"], row["output"], args.level, args.retain_ratio))
