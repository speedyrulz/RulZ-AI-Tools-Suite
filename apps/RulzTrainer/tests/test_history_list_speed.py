"""The first list of the run history: a record is searched for numbers that are not finite with cheap looks
(history._not_finite) instead of one slow pattern, and answers for every text what that pattern did."""
import json
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history  # noqa: E402

ONE_PATTERN = re.compile(r"NaN|Infinity|[eE]\+?\d{3}|\d{200}")  # what every record was searched with before


def _record(**more) -> dict:
    return {"id": "r1", "job": "ein lauf ä", "started": 5.0, "step": 10, "total": 20, "updated": 6.0, "identity": {},
            "probes": {"face": [[0, 1.5], [10, 2.5e-07]], "body": []}, "config": {"seed": 1234567890123456789}, **more}


@pytest.mark.parametrize("text", [
    "", "e", "1e99", "1e-999", "1e100", "1E+100", "1e+99", "1e 100", "e1000", "Nan", "NaN", "-Infinity", "infinity", "Inf",
    "the100 pictures", "stage100", "9" * 199, "9" * 200, "x" + "9" * 200, "9" * 199 + " " + "9" * 199,
    ("9" * 199 + ",") * 20, "\u0661" * 200, "9" * 5000, "0." + "3" * 60, "\u00e9100"])
def test_the_looks_answer_as_the_one_pattern(text):
    for pad in range(12):  # 200 digits in a row are found wherever they start
        t = "a" * pad + text + "b" * pad
        assert history._not_finite(t) is (ONE_PATTERN.search(t) is not None)


def test_the_looks_answer_as_the_one_pattern_on_random_texts():
    rng, parts = random.Random(5), ["NaN", "Infinity", "e", "E", "+", "-", ".", ",", " ", "1", "23", "456", "7" * 90, "7" * 120]
    hits = 0
    for _ in range(4000):
        t = "".join(rng.choice(parts[rng.randrange(3):]) for _ in range(rng.randrange(1, 9)))
        want = ONE_PATTERN.search(t) is not None
        hits += want
        assert history._not_finite(t) is want, t
    assert 500 < hits < 3500


def test_an_ordinary_record_is_not_searched_for_200_digits(tmp_path, monkeypatch):
    """The search that cost the most (a digit starts it at every number) runs only where every tenth character already
    shows a long number."""
    class Never:
        def search(self, text):
            raise AssertionError("searched")

    monkeypatch.setattr(history, "_LONG_NUMBER", Never())
    path = tmp_path / "r1.json"
    path.write_text(json.dumps(_record()), encoding="utf-8")
    assert history._read_run(path) == _record()


@pytest.mark.parametrize("value, want", [("NaN", None), ("-Infinity", None), ("1e999", None), ("1" + "0" * 400, None),
                                         ("1e+300", 1e300), ("1" + "0" * 250, 10 ** 250), ("7", 7)])
def test_a_record_with_a_number_that_is_not_finite_is_healed(tmp_path, value, want):
    text = json.dumps(_record(best="@@", total="@@")).replace('"@@"', value)
    (tmp_path / "r1.json").write_text(text, encoding="utf-8")
    (rec,) = history.list_runs(tmp_path)
    assert rec["best"] == want and rec["total"] == (0 if want is None else want)
    assert rec["probes"] == {"face": [[0, 1.5], [10, 2.5e-07]], "body": []} and rec["config"] == {"seed": 1234567890123456789}


def test_files_that_are_no_record_are_left_out(tmp_path):
    for name, text in (("a.json", ""), ("b.json", "[1]"), ("c.json", "{"), ("d.json", '{"id": "x"}'), ("_e.json", "NaN")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert history.list_runs(tmp_path) == [] == history.list_runs(tmp_path / "gone")
