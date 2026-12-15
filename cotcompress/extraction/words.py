"""Word grouping, force-token handling and percentile selection from the unified entry point."""

from __future__ import annotations
from typing import Callable, List, Optional, Sequence, Set, Tuple

from dataclasses import dataclass, field
import re
import numpy as np
from .selection import TokenInfo, interval_hits, merge_intervals

try:
    from llmlingua.utils import get_pure_token, is_begin_of_new_word
except Exception:
    get_pure_token = None
    is_begin_of_new_word = None
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass
class TokenEntry:
    span: Tuple[int, int]
    token_id: int
    score: float
    importance: float
    text: str
    token_str: str = ""
    is_force: bool = False
    is_digit_protected: bool = False
    is_manual_protected: bool = False
    force_key: Optional[str] = None


@dataclass
class WordEntry:
    indices: List[int]
    span: Tuple[int, int]
    importance: float
    token_importances: List[float] = field(default_factory=list)
    token_count: int = 0
    is_force: bool = False
    is_digit_protected: bool = False
    is_manual_protected: bool = False
    force_key: Optional[str] = None
    text: str = ""


class ForceTokenHelper:
    def __init__(
        self,
        tokenizer,
        force_tokens: Optional[Sequence[str]] = None,
        force_reserve_digit: bool = True,
        drop_consecutive: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.force_reserve_digit = force_reserve_digit
        self.drop_consecutive = drop_consecutive
        normalized = []
        if force_tokens:
            for token in force_tokens:
                if token is None:
                    continue
                normalized.append(self._normalize_force_token(token))
        self.force_tokens = set(normalized)

    def _normalize_force_token(self, token: str) -> str:
        if token == "\n":
            return "\\n"
        return token.strip()

    def match_force(self, token_text: str, char_segment: str) -> Tuple[bool, Optional[str]]:
        candidates = set()
        if token_text:
            candidates.add(self._normalize_force_token(token_text))
        if char_segment:
            candidates.add(self._normalize_force_token(char_segment))
        if "\n" in char_segment:
            candidates.add("\\n")
        for key in candidates:
            if key in self.force_tokens:
                return True, key
        return False, None

    def apply_drop_consecutive(
        self,
        entries: List[TokenEntry],
        keep_set: Set[int],
        importance_threshold: float,
    ) -> None:
        if not self.drop_consecutive:
            return
        prev_force_key: Optional[str] = None
        between_high = False
        for idx, entry in enumerate(entries):
            if entry.is_force:
                key = entry.force_key or ""
                if prev_force_key == key and not between_high:
                    keep_set.discard(idx)
                prev_force_key = key
                between_high = False
                continue
            if entry.importance > importance_threshold and idx in keep_set:
                between_high = True

    def apply_drop_consecutive_words(
        self,
        words: List[WordEntry],
        keep_set: Set[int],
        importance_threshold: float,
    ) -> None:
        if not self.drop_consecutive:
            return
        prev_force_key: Optional[str] = None
        between_high = False
        for idx, word in enumerate(words):
            if word.is_force:
                key = word.force_key or ""
                if prev_force_key == key and not between_high:
                    keep_set.discard(idx)
                prev_force_key = key
                between_high = False
                continue
            if word.importance > importance_threshold and idx in keep_set:
                between_high = True


def gather_token_entries(
    full_text: str,
    cot_span: Tuple[int, int],
    token_infos: List[TokenInfo],
    tokenizer,
    protected_spans: List[Tuple[int, int]],
    force_helper: ForceTokenHelper,
    importance_transform: Callable[[float], float],
) -> List[TokenEntry]:
    protected_intervals = merge_intervals(protected_spans)
    cot_start, cot_end = cot_span
    entries: List[TokenEntry] = []
    for info in token_infos:
        s, e = info.span
        if e <= s:
            continue
        if e <= cot_start or s >= cot_end:
            continue
        raw_sub = full_text[s:e]
        decoded = tokenizer.decode([info.token_id], skip_special_tokens=True)
        if not decoded:
            decoded = raw_sub
        token_str_list = tokenizer.convert_ids_to_tokens([info.token_id])
        token_str = token_str_list[0] if token_str_list else decoded
        is_force, force_key = force_helper.match_force(decoded, raw_sub)
        has_digit = force_helper.force_reserve_digit and bool(re.search(r"\d", raw_sub))
        is_manual = interval_hits((s, e), protected_intervals)
        try:
            importance = float(importance_transform(float(info.score)))
        except Exception:
            importance = float("-inf")
        entry = TokenEntry(
            span=(s, e),
            token_id=info.token_id,
            score=float(info.score),
            importance=importance,
            text=decoded or raw_sub,
            token_str=token_str,
            is_force=is_force,
            is_digit_protected=has_digit,
            is_manual_protected=is_manual,
            force_key=force_key,
        )
        entries.append(entry)
    return entries


def build_word_entries(
    entries: List[TokenEntry],
    full_text: str,
    tokenizer=None,
) -> List[WordEntry]:
    if not entries:
        return []

    def _fallback_build() -> List[WordEntry]:
        sorted_indices = sorted(range(len(entries)), key=lambda i: entries[i].span[0])
        words: List[WordEntry] = []
        current: List[int] = [sorted_indices[0]]
        prev_end = entries[sorted_indices[0]].span[1]
        for idx in sorted_indices[1:]:
            entry = entries[idx]
            gap = full_text[prev_end : entry.span[0]]
            token_text = entry.text or full_text[entry.span[0] : entry.span[1]]
            starts_with_whitespace = bool(token_text) and token_text[0].isspace()
            if (gap and any(ch.isspace() for ch in gap)) or starts_with_whitespace:
                words.append(_create_word_entry(current, entries, full_text, tokenizer))
                current = [idx]
            else:
                current.append(idx)
            prev_end = entry.span[1]
        if current:
            words.append(_create_word_entry(current, entries, full_text, tokenizer))
        return words

    if tokenizer is None or not getattr(tokenizer, "is_fast", False):
        return _fallback_build()
    model_name = getattr(tokenizer, "name_or_path", "")
    # Only apply LLMLingua-style segmentation for supported models.
    if is_begin_of_new_word is None:
        return _fallback_build()
    try:
        sorted_indices = sorted(range(len(entries)), key=lambda i: entries[i].span[0])
        words: List[WordEntry] = []
        current: List[int] = []
        specials = set(tokenizer.all_special_tokens) if tokenizer else set()
        for idx in sorted_indices:
            entry = entries[idx]
            token_str = entry.token_str or entry.text
            if token_str in specials:
                continue
            begin_new = False
            if not current:
                begin_new = True
            else:
                begin_new = is_begin_of_new_word(
                    token_str,
                    model_name,
                    [],
                    {},
                )
            if begin_new and current:
                words.append(_create_word_entry(current, entries, full_text, tokenizer))
                current = []
            current.append(idx)
        if current:
            words.append(_create_word_entry(current, entries, full_text, tokenizer))
        if words:
            return words
    except NotImplementedError:
        pass
    return _fallback_build()


def _create_word_entry(
    token_indices: List[int],
    entries: List[TokenEntry],
    full_text: str,
    tokenizer=None,
) -> WordEntry:
    token_indices = sorted(token_indices)
    first = entries[token_indices[0]]
    last = entries[token_indices[-1]]
    span = (first.span[0], last.span[1])
    token_importances = [entries[i].importance for i in token_indices]
    importance = float(np.mean(token_importances)) if token_importances else float("-inf")
    is_force = any(entries[i].is_force for i in token_indices)
    is_digit = any(entries[i].is_digit_protected for i in token_indices)
    is_manual = any(entries[i].is_manual_protected for i in token_indices)
    force_key = None
    if is_force:
        for i in token_indices:
            if entries[i].is_force:
                force_key = entries[i].force_key
                if force_key:
                    break
    if tokenizer is not None and getattr(tokenizer, "is_fast", False):
        model_name = getattr(tokenizer, "name_or_path", "")
        token_strs: List[str] = []
        for i in token_indices:
            tok = entries[i].token_str or entries[i].text
            if get_pure_token and model_name:
                try:
                    tok = get_pure_token(tok, model_name)
                except NotImplementedError:
                    pass
            token_strs.append(tok)
        try:
            text = tokenizer.convert_tokens_to_string(token_strs)
        except Exception:
            text = full_text[span[0] : span[1]]
    else:
        text = full_text[span[0] : span[1]]
    return WordEntry(
        indices=token_indices,
        span=span,
        importance=importance,
        token_importances=token_importances,
        token_count=len(token_indices),
        is_force=is_force,
        is_digit_protected=is_digit,
        is_manual_protected=is_manual,
        force_key=force_key,
        text=text,
    )


def select_keep_tokens_via_words(
    entries: List[TokenEntry],
    words: List[WordEntry],
    prune_ratio: float,
    force_helper: ForceTokenHelper,
    minimum_keep: int = 1,
    threshold_population: str = "word_weighted",
) -> Tuple[Set[int], float, Optional[Set[int]]]:
    if not entries:
        return set(), 0.0, None
    if not words:
        # fallback: keep everything
        all_indices = set(range(len(entries)))
        return all_indices, float("inf"), None
    if prune_ratio <= 0:
        all_indices = set(range(len(entries)))
        return all_indices, float("inf"), set(range(len(words)))

    reduce_rate = min(max(prune_ratio * 100.0, 0.0), 100.0)
    drop_fraction = min(max(prune_ratio, 0.0), 1.0)
    total_tokens = sum(len(word.indices) for word in words)
    protected_tokens = sum(
        len(word.indices)
        for word in words
        if word.is_force or word.is_digit_protected or word.is_manual_protected
    )
    candidate_tokens = max(0, total_tokens - protected_tokens)
    candidate_drop_tokens = int(round(candidate_tokens * drop_fraction))
    token_budget = max(
        protected_tokens, total_tokens - candidate_drop_tokens
    )  # total tokens we attempt to keep overall

    base_values: List[float] = []
    # Build threshold population with configurable strategy:
    # - token_raw: use raw token importances (legacy behavior)
    # - word_weighted: replicate each word's mean importance by its token_count (default)
    # - word_unweighted: use per-word mean importance once per word
    pop_mode = (threshold_population or "word_weighted").lower()
    for word in words:
        if word.is_force or word.is_digit_protected or word.is_manual_protected:
            continue
        if pop_mode == "token_raw":
            if word.token_importances:
                base_values.extend(word.token_importances)
            else:
                base_values.append(word.importance)
        elif pop_mode == "word_unweighted":
            base_values.append(word.importance)
        else:  # "word_weighted" (default)
            count = max(1, int(word.token_count))
            base_values.extend([word.importance] * count)
    threshold = float("-inf") if not base_values else np.percentile(base_values, reduce_rate + 1.0)

    keep_words: Set[int] = set()
    for idx, word in enumerate(words):
        if word.is_force or word.is_digit_protected or word.is_manual_protected:
            keep_words.add(idx)
        elif word.importance > threshold:
            keep_words.add(idx)

    if not keep_words:
        top_word = int(np.argmax([word.importance for word in words]))
        keep_words.add(top_word)

    required_tokens = max(token_budget, minimum_keep)
    if total_tokens:
        required_tokens = min(required_tokens, total_tokens)
    kept_tokens = sum(len(words[idx].indices) for idx in keep_words)
    if kept_tokens < required_tokens:
        # add highest-importance words until token budget satisfied
        sorted_word_idx = np.argsort([-word.importance for word in words])
        for idx in sorted_word_idx:
            if int(idx) in keep_words:
                continue
            keep_words.add(int(idx))
            kept_tokens += len(words[int(idx)].indices)
            if kept_tokens >= required_tokens:
                break

    force_helper.apply_drop_consecutive_words(words, keep_words, threshold)

    keep_token_indices: Set[int] = set()
    for w_idx in keep_words:
        keep_token_indices.update(words[w_idx].indices)

    return keep_token_indices, threshold, keep_words


def delete_spans_from_text(
    text: str, relative_spans: List[Tuple[int, int]], replacement: str = ""
) -> str:
    if not relative_spans:
        return text
    out = []
    cursor = 0
    for s, e in relative_spans:
        if s > cursor:
            out.append(text[cursor:s])
        if replacement and (not out or out[-1] != replacement):
            out.append(replacement)
        cursor = e
    if cursor < len(text):
        out.append(text[cursor:])
    return "".join(out)


def compress_token_span(
    full_text: str,
    cot_span: Tuple[int, int],
    entries: List[TokenEntry],
    keep_indices: Set[int],
    replacement: str = "",
    word_entries: Optional[List[WordEntry]] = None,
    keep_word_indices: Optional[Set[int]] = None,
) -> str:
    s0, e0 = cot_span
    cot_text = full_text[s0:e0]
    drop_spans: List[Tuple[int, int]] = []
    if word_entries and keep_word_indices is not None:
        for idx, word in enumerate(word_entries):
            if idx in keep_word_indices:
                continue
            rel_s = max(0, word.span[0] - s0)
            rel_e = min(len(cot_text), word.span[1] - s0)
            if rel_e <= rel_s:
                continue
            drop_spans.append((rel_s, rel_e))
    else:
        for idx, entry in enumerate(entries):
            rel_s = max(0, entry.span[0] - s0)
            rel_e = min(len(cot_text), entry.span[1] - s0)
            if rel_e <= rel_s:
                continue
            if idx not in keep_indices:
                drop_spans.append((rel_s, rel_e))
    drop_spans.sort()
    merged = merge_intervals(drop_spans)
    new_cot = delete_spans_from_text(cot_text, merged, replacement=replacement)
    return full_text[:s0] + rebuild_think_block(new_cot) + full_text[e0:]


def rebuild_think_block(inner: str) -> str:
    inner = inner.strip("\n")
    return f"{THINK_OPEN}\n{inner}\n{THINK_CLOSE}"


def format_cot_output(inner: str, wrap_with_think: bool) -> str:
    inner = inner.strip("\n")
    if wrap_with_think:
        return rebuild_think_block(inner)
    return inner


def decode_kept_tokens(entries: List[TokenEntry], keep_indices: Set[int], tokenizer) -> str:
    if not keep_indices:
        return ""
    kept_ids = [entries[idx].token_id for idx in sorted(keep_indices)]
    token_strs = tokenizer.convert_ids_to_tokens(kept_ids)
    try:
        decoded = tokenizer.convert_tokens_to_string(token_strs)
    except Exception:
        decoded = tokenizer.decode(kept_ids, skip_special_tokens=True)
    return decoded.strip()


def build_force_helper(tokenizer, args) -> ForceTokenHelper:
    supplied = [tok for tok in args.force_tokens.split(",") if tok.strip()] if args.force_tokens else []
    if not args.enable_llmlingua_force:
        return ForceTokenHelper(
            tokenizer,
            force_tokens=supplied,
            force_reserve_digit=False,
            drop_consecutive=False,
        )
    defaults = {"\\n", ".", "?", "!"}
    force_tokens = list(defaults.union(set(supplied)))
    return ForceTokenHelper(
        tokenizer,
        force_tokens=force_tokens,
        force_reserve_digit=args.force_reserve_digit,
        drop_consecutive=args.drop_consecutive,
    )
