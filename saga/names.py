"""Exact catalog matches shared by prose indexing and plan edits."""

import re
from functools import lru_cache
from typing import Literal

type MentionRule = Literal["legacy", "script"]

_HAN = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ee5f\U00030000-\U0003347f"
_UNSPACED = _HAN + "\u3041-\u30ff\u31f0-\u31ff\uff66-\uff9f\u0e01-\u0e4e"
_WORD = rf"[^\W{_UNSPACED}]"
_UNSPACED_LETTER = re.compile(f"[{_UNSPACED}]")


def _literal(name: str) -> str:
    literal = re.escape(name)
    # A single ideograph inside an unlisted compound is too ambiguous to replace.
    if len(name) == 1 and re.fullmatch(f"[{_HAN}]", name):
        return rf"(?<![{_HAN}]){literal}(?![{_HAN}])"
    left = "" if _UNSPACED_LETTER.match(name[0]) else rf"(?<!{_WORD})"
    right = "" if _UNSPACED_LETTER.match(name[-1]) else rf"(?!{_WORD})"
    return left + literal + right


@lru_cache(maxsize=32)
def name_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    """Prefer the longest valid catalog entry at each position."""
    ordered = sorted(filter(bool, names), key=len, reverse=True)
    return re.compile("|".join(map(_literal, ordered)) or r"(?!)")


def mentions(names: list[str], text: str, rule: MentionRule) -> list[str]:
    if rule == "legacy":
        return [name for name in names if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)]
    found = set(name_pattern(tuple(names)).findall(text))
    return [name for name in names if name in found]
