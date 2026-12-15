"""Bind source scripts to caller-supplied paths and clients."""

import argparse
import asyncio
import importlib
import json
from pathlib import Path

from .summary import SCRIPTS, make_prompt
from .summary.providers import client_for
from .summary.snapshot import check_prompt, prompt_settings


async def run(args):
    script = importlib.import_module(f".summary.{args.script}", __package__)
    if args.dry_run:
        with args.input.open(encoding="utf-8") as stream:
            sample = json.loads(next(stream))
        ratio = None if args.script == "short_free" else script.PRUNE_RATIO
        print(make_prompt(sample["instruction"], sample["output"], args.script, ratio))
        return
    if not args.output:
        raise ValueError("Supply --output or use --dry-run")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Use different input and output paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = prompt_settings(
        script.__name__, script.MODEL_NAME, script.PRUNE_RATIO, script.PROMPT_TEMPLATE
    )
    check_prompt(args.output, settings, create=False)
    client = client_for(args.script)
    try:
        worker = script.bind(
            client, PRUNE_RATIO=script.PRUNE_RATIO, PROMPT_TEMPLATE=script.PROMPT_TEMPLATE
        )
        await script.run(str(args.input), str(args.output.resolve()), worker)
    finally:
        if args.script == "short_gpt":
            await client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, choices=SCRIPTS)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the first prompt offline")
    asyncio.run(run(parser.parse_args(argv)))
