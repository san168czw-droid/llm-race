"""Token counting helpers used when a provider omits usage metadata."""

from __future__ import annotations

import re

_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_WORD = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Approximate token count without a tokenizer dependency.

    CJK characters are counted individually. Remaining text is estimated at
    roughly four characters per token, with a floor of one token per word.
    """
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    remainder = _CJK.sub(" ", text)
    words = _WORD.findall(remainder)
    if not words:
        return cjk
    char_estimate = max(1, (len(remainder.replace(" ", "")) + 3) // 4)
    word_estimate = len(words)
    return cjk + max(char_estimate, word_estimate)
