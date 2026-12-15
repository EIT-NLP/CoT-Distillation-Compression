import json

import pytest

from cotcompress.data import Journal, Record, digest, latest_successes, load_records


def record(identifier="one", cot="A first step.\n\nThe answer is 7."):
    return Record.from_dict({"id": identifier, "question": "What?", "cot": cot})


def test_input_schemas_and_wrapped_final_answer():
    canonical = Record.from_dict({"question": "Q", "cot": "Reason.\nAnswer."})
    alpaca = Record.from_dict({"instruction": "Q", "output": "Reason.\nAnswer."})
    share = Record.from_dict({"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "Reason.\nAnswer."}]})
    assert canonical == alpaca == share
    wrapped = Record.from_dict({"question": "Q", "cot": "<think>Reason.</think>Final answer."})
    assert "Reason." in wrapped.cot and "Final answer." in wrapped.cot and "<think>" not in wrapped.cot


@pytest.mark.parametrize("obj", [{"question": "Q", "cot": ""}, {"question": "", "cot": "C"},
    {"question": "Q", "cot": "<think>bad"}, {"messages": [{"role": "user", "content": "Q"}]}])
def test_invalid_inputs_are_rejected(obj):
    with pytest.raises(ValueError): Record.from_dict(obj)


def test_duplicate_ids_fail_before_work(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text('\n'.join(json.dumps({"id": "same", "question": "Q", "cot": text}) for text in ["A", "B"]))
    with pytest.raises(ValueError, match="Duplicate"): load_records(path)


def test_journal_failed_items_retry_and_successes_skip(tmp_path):
    one = record(); path = tmp_path / "run.jsonl"
    with Journal(path, "run", [one], False) as journal:
        journal.append({"id": one.id, "input_hash": one.input_hash, "run_id": "run", "status": "error"})
    with Journal(path, "run", [one], True) as journal:
        assert not journal.done(one)
        journal.append(one.output("A shorter step.", "run", {}))
    with Journal(path, "run", [one], True) as journal: assert journal.done(one)
    assert len(latest_successes(path)) == 1


def test_resume_checks_configuration_and_content(tmp_path):
    one = record(); path = tmp_path / "run.jsonl"
    with Journal(path, "run", [one], False) as journal: journal.append(one.output("C", "run", {}))
    with pytest.raises(ValueError, match="configuration"): Journal(path, "other", [one], True)
    with pytest.raises(ValueError, match="mismatch"): Journal(path, "run", [record(cot="Changed")], True)
    with pytest.raises(ValueError, match="exists"): Journal(path, "run", [one], False)


def test_partial_tail_recovery_preserves_prior_success(tmp_path):
    one = record(); path = tmp_path / "run.jsonl"
    with Journal(path, "run", [one], False) as journal: journal.append(one.output("C", "run", {}))
    with path.open("ab") as stream: stream.write(b'{"interrupted":')
    with Journal(path, "run", [one], True) as journal: assert journal.done(one)
    assert len(latest_successes(path)) == 1


def test_complete_corrupt_line_is_not_silently_removed(tmp_path):
    path = tmp_path / "bad.jsonl"; path.write_text("not-json\n")
    with pytest.raises(ValueError, match="Corrupt"): Journal(path, "run", [record()], True)


def test_digest_independent_of_dict_key_order():
    assert digest({"b": 2, "a": 1}) == digest({"a": 1, "b": 2})
