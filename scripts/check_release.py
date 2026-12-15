"""Offline source, configuration, local-link and credential checks."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "external", "outputs", "build", "dist", "upload", "__pycache__", ".pytest_cache", ".mypy_cache"}
TEXT = {".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".cff", ".toml", ".txt", ".sh", ".slurm", ".bib", ".in"}


CREDENTIALS = re.compile(
    rb"AIza[A-Za-z0-9_-]{25,}|\bsk-[A-Za-z0-9_-]{25,}|\bhf_[A-Za-z0-9]{25,}|\bgh[pousr]_[A-Za-z0-9]{25,}"
    rb"""|(?i:(?:api[_-]?key|hf_token|access_token)["'\]]*\s*[:=]\s*["'][^"'\n]{16,}["'])"""
)


def main():
    import yaml
    errors, counts = [], {"python": 0, "json": 0, "yaml": 0, "local_links": 0, "text_files_scanned": 0}
    files = [p for p in ROOT.rglob("*") if p.is_file() and not any(part in SKIP or part.endswith(".egg-info") for part in p.relative_to(ROOT).parts)]
    for path in files:
        rel = str(path.relative_to(ROOT))
        if path.name == ".DS_Store" or path.suffix in {".safetensors", ".bin", ".pt", ".pth", ".log"}:
            errors.append(f"Unexpected private/generated artifact: {rel}")
        if path.suffix not in TEXT and path.name not in {"LICENSE", ".env.example"}: continue
        text = path.read_text(encoding="utf-8")
        counts["text_files_scanned"] += 1
        if CREDENTIALS.search(text.encode("utf-8")): errors.append(f"Possible credential in {rel}")
        # This scanner contains the patterns by necessity; do not treat their
        # declarations as leaked source-machine paths.
        if path.name != "check_release.py" and any(value in text for value in ["/Users/", "/scratch1/", "/content/drive/"]):
            errors.append(f"Non-portable source-machine path in {rel}")
        try:
            if path.suffix == ".py": ast.parse(text); counts["python"] += 1
            elif path.suffix == ".json": json.loads(text); counts["json"] += 1
            elif path.suffix in {".yaml", ".yml", ".cff"}: yaml.safe_load(text); counts["yaml"] += 1
        except Exception as exc: errors.append(f"Parse failure in {rel}: {type(exc).__name__}")
        if path.suffix == ".md":
            links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
            links += re.findall(r'(?:src|href)="([^"]+)"', text)
            for target in links:
                target = target.strip("<>")
                if target.startswith(("https://", "http://", "mailto:", "#")): continue
                target = unquote(target.split("#", 1)[0])
                if not target: continue
                counts["local_links"] += 1
                if not (path.parent / target).exists(): errors.append(f"Broken link: {rel} -> {target}")
    report = {"status": "pass" if not errors else "fail", "counts": counts, "errors": errors,
              "scope": "Offline static checks; external URLs, model downloads, live API/GPU jobs are not exercised."}
    destination = ROOT / "release_checks/static_checks.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__": raise SystemExit(main())
