"""
Language-aware tokenisation for the text metrics.

Strings containing CJK are tokenised character by character with whitespace
dropped; all other strings are lowercased and split on whitespace.

Two entry points:
  * ``tokenize(text)``    -> list[str] of tokens
  * ``retokenize(text)``  -> the same tokens joined by single spaces, for
    libraries that split on whitespace internally.
"""

from __future__ import annotations

import os
import re
from typing import List
from eeg2x import roots





NLTK_DATA_CANDIDATES = (str(roots.nltk_data()),)


def ensure_nltk() -> None:
    """Make the known NLTK data directories visible to `nltk.data.find`."""
    import nltk
    for path in NLTK_DATA_CANDIDATES:
        if path and os.path.isdir(path) and path not in nltk.data.path:
            nltk.data.path.insert(0, path)




_CJK = re.compile(
    r'[\u4e00-\u9fff'
    r'\u3400-\u4dbf'
    r'\u3040-\u30ff'
    r'\uac00-\ud7af'
    r'\uff00-\uffef'
    r'\u3000-\u303f]'
)


def contains_cjk(text: str) -> bool:
    """True when the string contains a CJK character."""
    return bool(_CJK.search(text or ""))


def tokenize(text: str) -> List[str]:
    """Tokens for one string.

    CJK text -> one token per non-space character.
    Other text -> lowercased whitespace split.
    """
    text = "" if text is None else str(text)
    if contains_cjk(text):


        return [ch for ch in text.strip().lower() if not ch.isspace()]
    return text.strip().lower().split()


def retokenize(text: str) -> str:
    """`tokenize(text)` re-joined with single spaces.

    Use this when handing text to a library that will split on whitespace
    itself -- the library then recovers exactly `tokenize(text)`.
    """
    return " ".join(tokenize(text))
