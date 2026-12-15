"""Explicit data adapters and content-addressed JSONL journals."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SYSTEM_PROMPT = "You are a helpful reasoning assistant. Please reason step by step. After your reasoning, provide a clear and final answer."


def digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def read_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected an object, got {type(obj).__name__}")
            yield obj


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@dataclass(frozen=True)
class Record:
    id: str
    question: str
    cot: str
    answer: str | None
    input_hash: str

    @classmethod
    def from_dict(cls, obj: dict) -> "Record":
        if "status" in obj and obj["status"] != "success":
            raise ValueError("Cannot use an unsuccessful journal record as input")
        question = obj.get("question") or obj.get("instruction") or obj.get("prompt")
        cot = next((obj[key] for key in ["cot", "cot_think", "original_cot", "output"] if isinstance(obj.get(key), str)), None)
        messages = obj.get("messages") or obj.get("conversations")
        if messages is not None:
            if not isinstance(messages, list):
                raise ValueError("messages/conversations must be a list")
            users, assistants = [], []
            for message in messages:
                role = message.get("role", message.get("from"))
                content = message.get("content", message.get("value"))
                if role in {"user", "human"}: users.append(content)
                elif role in {"assistant", "gpt"}: assistants.append(content)
            if len(users) != 1 or len(assistants) != 1:
                raise ValueError("Expected exactly one user/assistant turn; select a turn explicitly for multi-turn data")
            question, cot = users[0], assistants[0]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Missing non-empty question/instruction/user message")
        if not isinstance(cot, str) or not cot.strip():
            raise ValueError("Missing non-empty cot/output/assistant message")
        if "<think>" in cot or "</think>" in cot:
            if cot.count("<think>") != 1 or cot.count("</think>") != 1:
                raise ValueError("Expected a single balanced <think> block")
            start, end = cot.find("<think>"), cot.find("</think>")
            if end < start:
                raise ValueError("Invalid <think> tag order")
            # Keep a final answer following </think> in the supervision text.
            cot = cot[:start] + cot[start + 7:end] + cot[end + 8:]
        question, cot = question.strip(), cot.strip()
        answer = obj.get("answer", obj.get("expected_answer"))
        answer = str(answer) if answer is not None else None
        fingerprint = digest({"question": question, "cot": cot, "answer": answer})
        identifier = str(obj["id"]) if obj.get("id") is not None else fingerprint[:24]
        return cls(identifier, question, cot, answer, fingerprint)

    def output(self, compressed: str, run_id: str, metadata: dict) -> dict:
        return {"id": self.id, "input_hash": self.input_hash, "run_id": run_id,
                "status": "success", "question": self.question, "answer": self.answer,
                "original_cot": self.cot, "compressed_cot": compressed, "metadata": metadata}


def load_records(path: str | Path) -> list[Record]:
    records, seen = [], set()
    for index, obj in enumerate(read_jsonl(path), 1):
        try:
            record = Record.from_dict(obj)
        except ValueError as exc:
            raise ValueError(f"Input record {index}: {exc}") from exc
        if record.id in seen:
            raise ValueError(f"Duplicate input id {record.id}; provide distinct stable IDs")
        seen.add(record.id)
        records.append(record)
    if not records:
        raise ValueError("Input dataset is empty")
    return records


class Journal:
    """Append-only output; only success with matching content/config is resumed.

    One process may own a journal. Async callers serialize append with a lock.
    An incomplete final write is truncated only when explicitly resuming.
    """
    def __init__(self, path: str | Path, run_id: str, records: list[Record], resume: bool):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.latest: dict[str, dict] = {}
        expected = {r.id: r.input_hash for r in records}
        if self.path.exists() and self.path.stat().st_size:
            if not resume:
                raise ValueError(f"Output exists: {path}; use --resume or choose a new output")
            raw = self.path.read_bytes()
            offset = 0
            lines = raw.splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if index != len(lines) - 1 or line.endswith(b"\n"):
                        raise ValueError(f"Corrupt journal at line {index + 1}; refusing silent recovery")
                    with self.path.open("r+b") as stream: stream.truncate(offset)
                    break
                if not isinstance(obj, dict) or obj.get("run_id") != run_id:
                    raise ValueError("Output belongs to another configuration; choose a new file")
                identifier = obj.get("id")
                if identifier not in expected or obj.get("input_hash") != expected[identifier]:
                    raise ValueError("Output/input content mismatch; choose a new file")
                self.latest[identifier] = obj
                offset += len(line)
            if self.path.stat().st_size and not self.path.read_bytes().endswith(b"\n"):
                with self.path.open("ab") as stream: stream.write(b"\n")
        self.stream = self.path.open("a", encoding="utf-8")

    def done(self, record: Record) -> bool:
        entry = self.latest.get(record.id, {})
        return entry.get("status") == "success" and isinstance(entry.get("compressed_cot"), str)

    def append(self, obj: dict) -> None:
        self.stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.latest[obj["id"]] = obj

    def close(self):
        self.stream.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def latest_successes(path: str | Path) -> list[dict]:
    latest, run_ids = {}, set()
    for obj in read_jsonl(path):
        if not obj.get("id") or not obj.get("run_id"):
            raise ValueError("Expected a cot-compress output journal")
        latest[obj["id"]] = obj
        run_ids.add(obj["run_id"])
    if len(run_ids) > 1:
        raise ValueError("Mixed runs in output journal")
    return [obj for obj in latest.values() if obj.get("status") == "success"]
