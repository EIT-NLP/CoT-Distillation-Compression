from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from cotcompress.extraction.causal import (
    token_scores_entropy_or_surprisal,
    map_token_scores_to_cot_steps,
)
from cotcompress.extraction.selection import split_steps
from cotcompress.extraction.attention import insert_periodic_summaries, build_insertion_char_spans


@pytest.mark.parametrize("mode", ["entropy", "surprisal"])
def test_next_token(mode):
    def tokenizer(text, **kwargs):
        return {
            "input_ids": torch.tensor([[0, 2, 1]]),
            "attention_mask": torch.ones(1, 3),
            "offset_mapping": torch.tensor([[[0, 1], [1, 2], [2, 3]]]),
        }

    class Model:
        device = "cpu"

        def __call__(self, **kwargs):
            return SimpleNamespace(
                logits=torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
            )

    scores, spans, _ = token_scores_entropy_or_surprisal(Model(), tokenizer, "abc", mode)
    assert [tuple(x) for x in spans] == [(1, 2), (2, 3)]
    p = torch.tensor([0.0, 0.0, 1.0]).softmax(0)
    expected = -(p * p.log()).sum() if mode == "entropy" else -p[2].log()
    assert torch.allclose(scores, expected.expand(2))


def test_equal_token_weight():
    text = "abcdx\n\ny"
    parts, spans = split_steps(text)
    values = map_token_scores_to_cot_steps(
        torch.tensor([0.1, 0.9, 0.4]), [(0, 4), (4, 5), (7, 8)], text, (0, len(text)), parts, spans
    )
    assert [v.score for v in values] == pytest.approx([0.5, 0.4])


def test_original_attention_marker_constraint():
    _, triggers, _ = insert_periodic_summaries("Q", ["a", "b"], 4, "Time is up. Summarise.")
    assert not triggers
    with pytest.raises(AssertionError):
        build_insertion_char_spans(triggers, "Time is up. Summarise.")
    _, triggers, _ = insert_periodic_summaries("Q", ["a", "b"], 4)
    assert len(triggers) == 1


def test_half_open_attention_boundaries():
    from cotcompress.extraction.attention import map_offsets_to_original_fixed

    offsets = [(1, 2), (1, 3), (2, 5), (4, 6), (5, 6), (6, 7), (9, 10), (9, 9)]
    invalid = (-1, -1)
    assert map_offsets_to_original_fixed(offsets, [(2, 5), (7, 9)]) == [
        (1, 2),
        invalid,
        invalid,
        invalid,
        (2, 3),
        (3, 4),
        (4, 5),
        invalid,
    ]


def test_unified_attention_trigger_and_edges(monkeypatch):
    pytest.importorskip("transformers")
    from cotcompress.extraction import scorers
    from cotcompress.extraction.options import parser
    from cotcompress.extraction.attention import map_offsets_to_original_fixed

    def score(model, tok, *, question, steps, insert_every, tsumm, **kw):
        assert tsumm == "Time is up. Summarise.</think>"
        text, triggers, spans = insert_periodic_summaries(question, steps, insert_every, tsumm)
        assert len(triggers) == 3
        blocks = build_insertion_char_spans(triggers, tsumm)
        assert blocks[0][1] == spans[4][0] and blocks[1][1] == spans[8][0]
        mapped = map_offsets_to_original_fixed(spans, blocks)
        original = question + "\n<think>\n" + "\n\n".join(steps)
        assert [original[a:b] for a, b in mapped] == steps
        return [{"score_attn": int(i not in (0, 8))} for i in range(9)], [], [], {}

    monkeypatch.setattr(scorers, "periodic_summary_attn_scores", score)
    args = parser().parse_args(
        ["--model", "m", "--input", "i", "--output", "o", "--granularity", "step"]
    )
    args.prune_ratio = 0.25
    row = {"instruction": "Q", "output": "\n\n".join("ABCDEFGHI")}

    def result():
        return scorers.process_record_attention(row, None, None, args)["compressed_cot"]

    assert "A" in result() and "I" in result()
    args.keep_first = False
    assert "A" not in result() and "I" in result()
    args.keep_first, args.keep_last = True, False
    assert "A" in result() and "I" not in result()
