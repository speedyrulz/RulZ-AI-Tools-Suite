"""How many tokens the CLIP tokenizer (SDXL's text encoders) makes of a caption, estimated without its vocabulary.

The splitting rules are CLIP's own: lower case, the endings 's 't 're 've 'm 'll 'd, runs of letters, each digit
on its own and runs of punctuation. Which words its vocabulary then cuts in pieces can only be guessed, from the
length of a word, letter pairs English does not use (made-up trigger words) and characters outside ASCII, which
it stores byte by byte. The guess leans upwards: better to flag a caption a little early than to have its end
dropped in training. The 2 tokens for start and end are not included.

Compared with the real tokenizer (openai/clip-vit-large-patch14, 2026-12-24), estimate minus real:
- 77 captions the weights were tuned on (prose, tags, long and made-up words, numbers, punctuation, accents,
  Chinese, Cyrillic): 13 % (2.5 tokens) off on average, 9 % high on balance; worst 6 tokens low, 9 high.
- 18 captions of 47 to 114 tokens (four of the above joined): 8 % (6 tokens) off on average, 6 % high on
  balance; worst 10 tokens low, 19 high (web addresses and file names count high).
- 20 English captions not used for tuning: 10 % (2 tokens) off on average, 8 % high; worst 2 tokens low.
"""
import math
import re
import unicodedata
from functools import lru_cache

_PIECE = re.compile(r"['’](?:s|t|re|ve|m|ll|d)(?![^\W\d_])|\d|[^\W\d_]+|(?:[^\w\s]|_)+")
# a word no vocabulary holds whole: no vowel at all, or a pair of letters English words don't have
_ODD = re.compile(r"^[^aeiouy]{3,}$|q[^u]|[qxz][bcdfgjkmnpqvwxz]|[bcdfgjkmvwz][qxz]")


def _letter(c):
    """What one character outside ASCII costs: an accent splits its word, and CLIP counts bytes, so other
    scripts cost more per character, Chinese and Japanese most of all."""
    n = ord(c)
    if n < 0x250:  # accented Latin
        return 1.5
    if n < 0x2000:  # Greek, Cyrillic, Hebrew, Arabic…
        return 1.25
    return 2.5


@lru_cache(maxsize=50_000)  # captions repeat their words: 20,000 captions cost little more than their vocabulary
def _cost(piece):
    """The tokens of one piece, as a fraction where only some words of that kind are cut."""
    if piece[0] in "'’" and len(piece) > 1 and piece[1:].isalpha():
        return 1.0 if piece[0] == "'" else 3.0  # a curly apostrophe is three bytes, two tokens of its own
    if piece.isdigit():
        return 1.0
    plain = "".join(c for c in piece if c < "\x80")
    other = sum(_letter(c) for c in piece if c >= "\x80")
    n = len(plain)
    if not n:
        return other
    if not (piece[0].isalpha() or not piece[0].isascii()):  # punctuation: "...", "?!" and ',"' are one token
        groups = sum(1 for i, c in enumerate(plain) if not i or c != plain[i - 1])
        return (groups + 1) // 2 + n // 8 + other
    if n >= 3 and _ODD.search(plain):
        return max(2, math.ceil(n * 0.6)) + other
    return 1.0 + max(0, n - 4) * 0.13 + max(0, n - 12) * 0.25 + other


def estimate(text):
    """About how many tokens CLIP makes of `text`, without the start and end tokens. 0 for blank text."""
    if not text:
        return 0
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    return math.ceil(sum(map(_cost, _PIECE.findall(text.lower()))) - 1e-9)
