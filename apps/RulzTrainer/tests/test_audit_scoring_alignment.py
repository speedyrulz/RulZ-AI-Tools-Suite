"""Alignment bug found by the audit: trigger positions in a caption whose lower case is longer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import alignment as A  # noqa: E402


def test_trigger_positions_after_a_letter_that_lowers_to_two():
    text = "\u0130\u0130\u0130\u0130 a photo of ohwx man"  # the Turkish dotted capital I: two characters in lower case
    offsets, at = [], 0
    for word in text.split(" "):
        offsets.append((at, at + len(word)))
        at += len(word) + 1
    assert [text[slice(*offsets[i])] for i in A.token_positions(text, offsets, ["OHWX"])] == ["ohwx"]
    assert A.token_positions("photo of \u0130pek", [(0, 5), (6, 8), (9, 13)], ["\u0130pek"]) == [2]


def test_a_greek_trigger_in_capitals_is_found_in_a_lower_case_caption():
    text = "\u03bd\u03b9\u03ba\u03bf\u03c2 here"  # nikos with the final sigma, which no capital sigma alone lowers to
    assert A.token_positions(text, [(0, 5), (6, 10)], ["\u039d\u0399\u039a\u039f\u03a3"]) == [0]
