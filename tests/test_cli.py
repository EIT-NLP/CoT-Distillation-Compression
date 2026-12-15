import json
from pathlib import Path
from cotcompress.cli import main
from cotcompress.summary import make_prompt
from cotcompress.extraction.options import parser

TOY = Path(__file__).resolve().parents[1] / "examples/toy.jsonl"


def test_original_cli_defaults():
    args = parser().parse_args(["--model", "m", "--input", "i", "--output", "o"])
    assert args.granularity == "token" and args.prune_ratio == 0.5
    assert args.protect_math_spans and args.force_reserve_digit and args.drop_consecutive
    assert args.threshold_population == "word_weighted"


def test_random_batch_budgets(tmp_path):
    path = tmp_path / "batch.jsonl"
    main(["random", "--input", str(TOY), "--output", str(path), "--prune-ratios", "0.3,0.5"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3
    for row in rows:
        assert [entry["ratio"] for entry in row["compressed_cot_multi"]] == [0.3, 0.5]


def test_preview(capsys):
    main(["rewrite", "--input", str(TOY), "--script", "short", "--dry-run"])
    row = json.loads(TOY.read_text().splitlines()[0])
    assert capsys.readouterr().out == make_prompt(row["instruction"], row["output"], "short", 0.9) + "\n"


def test_boundary_options(tmp_path):
    args = parser().parse_args(
        ["--model", "m", "--input", "i", "--output", "o", "--keep-first", "--no-keep-last"]
    )
    assert args.keep_first and args.keep_last is False
    data = tmp_path / "in.jsonl"
    data.write_text(json.dumps({"instruction": "Q", "cot_output": "A\n\nB\n\nC"}) + "\n")
    out = tmp_path / "out.jsonl"
    main(
        [
            "random",
            "--input",
            str(data),
            "--output",
            str(out),
            "--granularity",
            "step",
            "--prune-ratio",
            "0.9",
            "--no-keep-first",
            "--keep-last",
        ]
    )
    text = json.loads(out.read_text())["compressed_cot"]
    assert "C" in text and "A" not in text


def test_package_rejects_credentials_before_writing(tmp_path, monkeypatch):
    import pytest
    from scripts import package_release

    monkeypatch.setattr(package_release, "ROOT", tmp_path)
    src = tmp_path / "example.py"
    src.write_text("# " + "AIza" + "x" * 35)
    archive = tmp_path / "release.zip"
    archive.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Possible credential"):
        package_release.build(archive, ("example.py",))
    assert archive.read_bytes() == b"previous"
