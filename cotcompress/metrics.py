"""Offline length, lexical reuse, and answer diagnostics."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

FILLERS = ("hmm", "wait", "so", "okay", "ok", "first", "let me think", "let me see")


def normalized_words(text: str) -> list[str]:
    text = text.lower()
    pattern = "|".join(re.escape(value) for value in sorted(FILLERS, key=len, reverse=True))
    text = re.sub(r"(^|(?<=[.!?\n]))\s*(?:(?:" + pattern + r")\b[\s,:;.!-]*)+", " ", text)
    return re.findall(r"\w+(?:['’-]\w+)*", text, re.UNICODE)


def copy_rate(original: str, compressed: str, min_block: int = 5) -> float:
    a, b = normalized_words(original), normalized_words(compressed)
    if not b: return 0.0
    matched = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(block.size for block in matched if block.size >= min_block) / len(b)


def boxed_answer(text: str) -> str | None:
    result = None
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth == 0: result = text[match.end():end - 1].strip()
    return result


def diagnostics(original: str, compressed: str, tokenizer=None) -> dict:
    before, after = len(original.split()), len(compressed.split())
    a, b = boxed_answer(original), boxed_answer(compressed)
    result = {"original_words": before, "compressed_words": after,
              "word_retention": after / before if before else None,
              "character_retention": len(compressed) / len(original) if original else None,
              "copy_rate": copy_rate(original, compressed),
              "boxed_answer_exact_match": (a == b) if a is not None and b is not None else None}
    if tokenizer is not None:
        before_t = len(tokenizer.encode(original, add_special_tokens=False))
        after_t = len(tokenizer.encode(compressed, add_special_tokens=False))
        result.update(original_tokens=before_t, compressed_tokens=after_t,
                      token_retention=after_t / before_t if before_t else None,
                      tokenizer=getattr(tokenizer, "name_or_path", type(tokenizer).__name__))
    return result
