"""Answer extraction and grading."""

from __future__ import annotations

import re


def strip_thinking(text: str) -> tuple[str, bool]:
    """Returns (final answer section, finished_thinking). Qwen3 emits <think> ... </think> answer."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1], True
    return text, "<think>" not in text


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k].strip()
    return None


def _norm_int(s: str):
    s = s.replace(",", "").replace("$", "").replace("\\!", "").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
    try:
        return int(s)
    except ValueError:
        return None


def grade_math(text: str, gold: str) -> bool:
    ans, done = strip_thinking(text)
    if not done:
        return False
    pred = last_boxed(ans)
    if pred is None:
        return False
    gi, pi = _norm_int(gold), _norm_int(pred)
    if gi is not None and pi is not None:
        return gi == pi
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gold}$"), parse(f"\\boxed{{{pred}}}")))
    except Exception:
        return pred.replace(" ", "") == gold.replace(" ", "")


_LETTER_PATTERNS = [
    r"[Aa]nswer\s*(?:is|:)?\s*\(?\**([A-J])\b",
    # [ \t]* not \s*: with re.M, \s* spans newlines and backtracks cubically on degenerate outputs
    # that are tens of thousands of blank lines (hung grading for 9h+ on random-pruned models).
    r"^[ \t]*\(?([A-J])\)?[ \t]*$",
]


def extract_letter(text: str, letters: str = "ABCDEFGHIJ") -> str | None:
    b = last_boxed(text)
    if b is not None:
        b = re.sub(r"\\text\{(.*?)\}", r"\1", b).strip().strip("()").strip()
        if b and b[0] in letters and (len(b) == 1 or not b[1].isalpha()):
            return b[0]
    for pat in _LETTER_PATTERNS:
        m = re.findall(pat, text, flags=re.M)
        if m:
            return m[-1]
    return None


def grade_mcq(text: str, gold: str) -> bool:
    ans, done = strip_thinking(text)
    if not done:
        return False
    return extract_letter(ans) == gold


def grade(item: dict, text: str) -> bool | None:
    if item["kind"] == "math":
        return grade_math(text, item["answer"])
    if item["kind"] == "mcq":
        return grade_mcq(text, item["answer"])
    return None  # code: graded by execution harness (phase 2)
