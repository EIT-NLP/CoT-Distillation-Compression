import pytest
from cotcompress.extraction.selection import (
    split_steps,
    StepScore,
    build_protected_spans,
    find_last_sentence_span_by_line,
    find_last_sentence_span_in_cot,
    select_steps_with_percentile,
)
from cotcompress.extraction.words import ForceTokenHelper, WordEntry, select_keep_tokens_via_words


def choose(values, protected=()):
    cot = "\n\n".join("Step " + str(i) for i in range(len(values)))
    parts, spans = split_steps(cot)
    scored = [StepScore(i, t, v) for i, (t, v) in enumerate(zip(parts, values))]
    return select_steps_with_percentile(
        parts, spans, (0, len(cot)), scored, 0.5, True, [spans[i] for i in protected]
    )


def test_percentile_and_tail():
    assert choose([0, 1, 2, 3, 4, 0]) == {2, 3, 4, 5}
    assert choose([1, 1, 1, 1]) == {3}
    assert choose([0, 1, 2, 3, 4, 0], [5]) == {3, 4, 5}


def test_word_budget_excludes_protected_tokens():
    words = [
        WordEntry(
            indices=[i],
            span=(2 * i, 2 * i + 1),
            importance=4 - i,
            token_count=1,
            is_manual_protected=i >= 2,
        )
        for i in range(4)
    ]
    ids, threshold, _ = select_keep_tokens_via_words([None] * 4, words, 0.5, ForceTokenHelper(None))
    assert ids == {0, 2, 3}
    assert threshold == pytest.approx(3.51)


@pytest.mark.parametrize(
    "symbol", [r"\alpha", r"\beta", r"\gamma", r"\ldots", r"\cdots", "·", "⋅", "∑", "∏", "∫", "∞"]
)
def test_original_math(symbol):
    text = symbol + " appears here. Last."
    assert any(a == 0 for a, b in build_protected_spans(text, (0, len(text))))


def test_answer_boundaries():
    text = "First. Final."
    assert find_last_sentence_span_by_line(text) == (0, len(text))
    assert find_last_sentence_span_in_cot(text) == (6, len(text))


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("last", [False, True])
def test_independent_step_flags(first, last):
    parts, spans = split_steps("A\n\nB\n\nC\n\nD")
    scores = [StepScore(i, t, v) for i, (t, v) in enumerate(zip(parts, [0, 3, 4, 0]))]
    keep = select_steps_with_percentile(
        parts, spans, (0, 10), scores, 0.5, keep_first=first, keep_last=last
    )
    assert keep == {1, 2} | ({0} if first else set()) | ({3} if last else set())
    keep = select_steps_with_percentile(
        parts, spans, (0, 10), scores, 0.5, protected_spans=[spans[-1]], keep_first=first, keep_last=last
    )
    assert 3 in keep


def test_original_percentile_limits():
    parts, spans = split_steps("A\n\nB")
    scores = [StepScore(i, t, i) for i, t in enumerate(parts)]
    assert select_steps_with_percentile(parts, spans, (0, 4), scores, 0) == {1}
    assert select_steps_with_percentile(parts, spans, (0, 4), scores, 0.99) == {1}
    with pytest.raises(ValueError):
        select_steps_with_percentile(parts, spans, (0, 4), scores, 1)
