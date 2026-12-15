"""Prepare pinned external dependencies without changing existing checkouts."""
import argparse
import subprocess
from pathlib import Path

PINS = {"astar": ("https://github.com/AI9Stars/AStar-Thought.git", "66033191e73298204824c717e0b736011cb52fe3", "AStar-Thought"),
        "llamafactory": ("https://github.com/hiyouga/LLaMA-Factory.git", "42afe1ddd51508efad7f37fbbb3c08d05d993b45", "LLaMA-Factory")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=PINS)
    parser.add_argument("--destination", type=Path, default=Path("external"))
    parser.add_argument("--source", type=Path, help="Optional existing Git checkout used as a read-only local clone source")
    args = parser.parse_args()
    url, commit, name = PINS[args.component]
    target = args.destination.resolve() / name
    if target.exists(): raise SystemExit(f"Refusing to overwrite existing directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-hardlinks", str(args.source.resolve()) if args.source else url, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", commit], check=True)
    print(f"Prepared {name} at {commit}: {target}")


if __name__ == "__main__": main()
