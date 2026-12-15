"""Entry points for the original research scripts."""

from __future__ import annotations

import argparse
import sys
from . import __version__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m cotcompress", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", choices=["prune", "random", "rewrite"])
    args = parser.parse_args(argv[:1])
    if args.command == "prune":
        from .prune import main as run
    elif args.command == "random":
        from .prune import random_main as run
    elif args.command == "rewrite":
        from .rewrite import main as run
    run(argv[1:])
    return 0
