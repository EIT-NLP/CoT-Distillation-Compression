from pathlib import Path
import asyncio, importlib, io, json
from types import SimpleNamespace
import pytest
from cotcompress.summary import SCRIPTS, make_prompt, template

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/historical-prompts"


@pytest.mark.parametrize(
    "name,line", [("sp", 46), ("se", 71), ("sf", 103), ("fr", 181), ("sp_free", 282), ("sf_free", 125)]
)
def test_source_literal(name, line):
    raw = (ARCHIVE / f"summary_prompt-line-{line}.txt").read_text()
    assert template(name) == raw
    for n in (5, 33, 129):
        answer = " ".join(["word"] * n)
        ratio = None if name.endswith("_free") else 0.6
        expected = raw.format(question="Q", answer=answer, word_limit=max(15, int(n * 0.6)))
        assert make_prompt("Q", answer, name, ratio) == expected


@pytest.mark.parametrize("name", SCRIPTS)
def test_original_worker(name, monkeypatch):
    module = importlib.import_module("cotcompress.summary." + name)
    assert module.PROMPT_TEMPLATE == next(ARCHIVE.glob(f"summary_for_{name}-line-*.txt")).read_text()
    prompts = []

    async def generate(prompt):
        prompts.append(prompt)
        return SimpleNamespace(text="Answer.\nWords: 1")

    async def create(**kwargs):
        assert kwargs["model"] == "gpt-5-mini" and kwargs["reasoning"] == {"effort": "medium"}
        prompts.append(kwargs["input"])
        return SimpleNamespace(output_text="Answer.\nWords: 1")

    async def sleep(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", sleep)
    client = SimpleNamespace(generate_content_async=generate, responses=SimpleNamespace(create=create))
    tok = SimpleNamespace(encode=lambda text, **kw: text.split())
    sample = {"instruction": "Q", "output": "word " * 33}

    async def invoke():
        fn = module.bind(client)
        if name == "short_gpt":
            stream = io.StringIO()
            await fn(1, sample, tok, stream)
            return json.loads(stream.getvalue())
        if name == "long":
            return await fn(sample, 1, tok, asyncio.Semaphore(1))
        return await fn(sample, 1, tok)

    result = asyncio.run(invoke())
    assert result["word_limit"] == max(15, int(33 * module.PRUNE_RATIO))
    assert result["simplified_cot"] == "Answer.\nWords: 1"
    ratio = None if name == "short_free" else module.PRUNE_RATIO
    assert prompts == [make_prompt("Q", sample["output"], name, ratio)]


@pytest.mark.parametrize("name", SCRIPTS)
def test_snapshot_checks_before_resume(name, tmp_path):
    from cotcompress.summary.snapshot import check_prompt

    module = importlib.import_module("cotcompress.summary." + name)
    output = tmp_path / "out.jsonl"
    worker = module.bind(None)
    check_prompt(output, worker.settings)
    output.write_text('{"line_num":1}\n')
    saved = json.loads((tmp_path / "out.jsonl.prompt.json").read_text())
    assert saved["template"] == template(name) and saved["script"] == name
    check_prompt(output, worker.settings)
    for options in [{"PROMPT_TEMPLATE": "changed"}, {"PRUNE_RATIO": 0.21}]:
        with pytest.raises(ValueError, match="differ"):
            asyncio.run(module.run("unused", str(output), module.bind(None, **options)))
    assert output.read_text() == '{"line_num":1}\n'


def test_mixed_script_and_missing_snapshot(tmp_path, monkeypatch):
    from cotcompress import rewrite
    from cotcompress.summary import short
    from cotcompress.summary.snapshot import check_prompt

    monkeypatch.setattr(rewrite, "client_for", lambda *a: pytest.fail("client should not start"))
    output = tmp_path / "out.jsonl"
    args = SimpleNamespace(script="long", input=tmp_path / "in", output=output, dry_run=False)
    output.write_text("{}\n")
    with pytest.raises(ValueError, match="Missing"):
        asyncio.run(rewrite.run(args))
    output.write_text("")
    check_prompt(output, short.bind(None).settings)
    with pytest.raises(ValueError, match="differ"):
        asyncio.run(rewrite.run(args))


@pytest.mark.parametrize("name", ["short", "short_free", "long"])
def test_gemini_failure_schedule(name, monkeypatch):
    module = importlib.import_module("cotcompress.summary." + name)
    delays, requests = [], []

    async def generate(prompt):
        requests.append(prompt)
        raise RuntimeError("429")

    async def sleep(seconds):
        if seconds >= 1:
            delays.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    fn = module.bind(SimpleNamespace(generate_content_async=generate))
    tok = SimpleNamespace(encode=lambda text, **kw: [0])
    extra = [asyncio.Semaphore(1)] if name == "long" else []
    assert asyncio.run(fn({"instruction": "Q", "output": "A"}, 1, tok, *extra)) is None
    assert delays == [60, 120] and len(requests) == 3


@pytest.mark.parametrize("name", SCRIPTS)
def test_worker_batch_resume_offline(name, monkeypatch, tmp_path):
    import sys
    module = importlib.import_module("cotcompress.summary." + name)
    tok = SimpleNamespace(encode=lambda text, **kw: text.split())
    fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args: tok))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    prompts = []

    async def generate(prompt):
        prompts.append(prompt)
        return SimpleNamespace(text="Done")

    async def create(**kwargs):
        prompts.append(kwargs["input"])
        return SimpleNamespace(output_text="Done")

    async def sleep(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", sleep)
    client = SimpleNamespace(generate_content_async=generate, responses=SimpleNamespace(create=create))
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text(json.dumps({"instruction": "Q", "output": "A"}) + "\n")
    for _ in range(2):
        asyncio.run(module.run(str(src), str(dst), module.bind(client)))
    assert len(prompts) == 1
    assert json.loads(dst.read_text())["line_num"] == 1
    assert json.loads((tmp_path / "out.jsonl.prompt.json").read_text())["template"] == template(name)
