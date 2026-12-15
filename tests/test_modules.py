import shutil
import subprocess
import sys
from pathlib import Path
import pytest

from cotcompress import Extractor, summarize, asummarize
from cotcompress.extraction.baseline import process_one_random
from cotcompress.summary import make_prompt
import asyncio

ROOT = Path(__file__).resolve().parents[1]
Q = "Area?"
COT = "One.\n\nTwo.\n\nThree.\n\nFour."


@pytest.mark.parametrize("mode", ["step", "token"])
def test_random_uses_original_sampling(mode):
    expected = process_one_random(Q, COT, None, prune_ratio=0.3, granularity=mode, random_seed=42)
    tools = Extractor("random", granularity=mode, random_seed=42)
    assert tools.compress(Q, COT, prune_ratio=0.3) == expected["compressed_cot"]


@pytest.mark.parametrize(
    "module,code",
    [
        (
            "extraction",
            "from extraction import Extractor; assert 'A' in Extractor('random').compress('Q','A')",
        ),
        (
            "summary",
            "from summary import make_prompt; assert 'Trace' in make_prompt('Q','Trace','se',0.7)",
        ),
    ],
)
def test_standalone(module, code, tmp_path):
    shutil.copytree(ROOT / "cotcompress" / module, tmp_path / module)
    subprocess.run([sys.executable, "-ES", "-c", code], cwd=tmp_path, check=True)


@pytest.mark.parametrize("name", ["extraction_demo", "summary_demo"])
def test_offline_demos(name):
    subprocess.run([sys.executable, "-ES", "-m", f"examples.{name}"], cwd=ROOT, check=True)


def test_keep_original_word_count_line():
    def generate(prompt):
        assert prompt == make_prompt(Q, COT, "se", 0.5)
        return " Result.\nWords: 1 "

    async def agenerate(prompt):
        return generate(prompt)

    assert summarize(Q, COT, generate=generate, level="se", retain_ratio=0.5) == "Result.\nWords: 1"
    assert (
        asyncio.run(asummarize(Q, COT, generate=agenerate, level="se", retain_ratio=0.5))
        == "Result.\nWords: 1"
    )


def test_random_endpoints():
    def prune(cot=COT, **flags):
        return Extractor("random", random_seed=42, **flags).compress(Q, cot, prune_ratio=0.9)

    assert "Four." in prune() and "One." in prune()
    assert "Four." not in prune(keep_first=True, keep_last=False)
    assert "One." not in prune(keep_first=False, keep_last=True)
    assert "Four." not in prune(keep_first=False, keep_last=False)
    assert "Two." not in prune("One.\n\nTwo.")
    assert "Two." in prune("One.\n\nTwo.", keep_last=True)
    assert prune("One.", keep_first=True, keep_last=True).count("One.") == 1
