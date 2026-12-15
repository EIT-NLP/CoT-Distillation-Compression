"""Build a public research repository and a standalone compression source ZIP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from .check_release import CREDENTIALS
else:
    from check_release import CREDENTIALS

ROOT = Path(__file__).resolve().parents[1]
# Include only release materials. Local reports, registries and historical
# training configurations stay in the maintenance checkout.
SOURCE = (
    "cotcompress/__init__.py",
    "cotcompress/providers.py",
    "cotcompress/scorers.py",
    "cotcompress/selection.py",
    "cotcompress/extraction/*.py",
    "cotcompress/summary/*.py",
    "cotcompress/summary/prompts/*.txt",
    "examples/*.py",
    "examples/toy.jsonl",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "docs/asset-sources.md",
    "CITATION.bib",
)
PUBLIC = SOURCE + (
    "cotcompress/*.py",
    "assets/*.svg",
    "assets/*.png",
    "configs/train/*.yaml",
    "configs/eval/*.json",
    "configs/eval/*.txt",
    "docs/*.md",
    "docs/*.pdf",
    "docs/historical-prompts/*.txt",
    "docs/historical-prompts/manifest.json",
    "tests/test_*.py",
    "scripts/*.sh",
    "scripts/bootstrap_upstream.py",
    "scripts/check_release.py",
    "scripts/package_release.py",
    "scripts/smoke_models.py",
    ".github/workflows/tests.yml",
    ".env.example",
    ".gitignore",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "MANIFEST.in",
    "Makefile",
    "README.md",
    "README_zh.md",
    "pyproject.toml",
)


def build(archive: Path, patterns: tuple[str, ...], *, standalone: bool = False):
    members = {}
    for pattern in patterns:
        files = list(ROOT.glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        for path in files:
            members[path.relative_to(ROOT).as_posix()] = path
    if standalone:
        members["README.md"] = ROOT / "docs/modules.md"
    # Check the exact bytes before opening an existing release for writing.
    contents = {}
    for name, path in sorted(members.items()):
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unexpected link: {name}")
        payload = path.read_bytes()
        if CREDENTIALS.search(payload):
            raise ValueError(f"Possible credential in {name}")
        contents[name] = payload
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for name, payload in contents.items():
            info = ZipInfo.from_file(members[name], name)
            bundle.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError(f"Archive integrity failure: {archive.name}")
    return {
        "archive": archive.name,
        "file_count": len(members),
        "size_bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }


def main():
    destination = ROOT / "upload"
    destination.mkdir(exist_ok=True)
    metadata = build(destination / "CoT-Distillation-Compression.zip", PUBLIC)
    metadata["standalone"] = build(destination / "cotcompress-source.zip", SOURCE, standalone=True)
    report = json.dumps(metadata, indent=2)
    (destination / "archive.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
