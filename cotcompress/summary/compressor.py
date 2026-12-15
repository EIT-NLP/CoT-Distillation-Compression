"""Prompt-only or single-generation access to the original summary templates."""

from __future__ import annotations

from importlib.resources import files
from typing import Callable, Awaitable

LEVELS = {
    "sp": "Structural Preservation",
    "se": "Structural Editing",
    "sf": "Semantic Fusion",
    "fr": "Framework Replacement",
}
SCRIPTS = ("short", "long", "short_free", "short_gpt")
TEMPLATES = (*LEVELS, "sp_free", "sf_free", *SCRIPTS)


def template(name: str) -> str:
    if name not in TEMPLATES:
        raise ValueError(f"Unknown source template: {name}")
    return files(__package__).joinpath("prompts", name + ".txt").read_text(encoding="utf-8")


def make_prompt(question: str, cot: str, level: str, retain_ratio: float | None = None) -> str:
    """Render a source template. Free-budget prompts receive only question and answer."""
    prompt = template(level)
    question, answer = question.strip(), cot.strip()
    if "{word_limit}" not in prompt:
        if retain_ratio is not None:
            raise ValueError("Free-budget templates do not take a target ratio")
        return prompt.format(question=question, answer=answer)
    if retain_ratio is None:
        raise ValueError("Supply retain_ratio for a fixed-budget template")
    word_count = len(answer.split())
    word_limit = max(15, int(word_count * retain_ratio))
    return prompt.format(question=question, answer=answer, word_limit=word_limit)


def summarize(
    question: str,
    cot: str,
    *,
    generate: Callable[[str], str],
    level: str,
    retain_ratio: float | None = None,
) -> str:
    """Pass the original prompt to a caller-supplied text generator."""
    return generate(make_prompt(question, cot, level, retain_ratio)).strip()


async def asummarize(
    question: str,
    cot: str,
    *,
    generate: Callable[[str], Awaitable[str]],
    level: str,
    retain_ratio: float | None = None,
) -> str:
    return (await generate(make_prompt(question, cot, level, retain_ratio))).strip()
