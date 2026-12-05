"""rulzllm.multi.assign: the contiguous layer assignment of Split mode (M3 contract section 4). Pure arithmetic: no
torch, no GPU."""
from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import APP
from rulzllm.multi import assign
from rulzllm.multi.assign import SplitError, format_plan, format_ranges, split_layers

GiB = 1024 ** 3


def test_equal_layers_equal_budgets_split_in_half():
    a = split_layers([1.0] * 40, [100.0, 100.0])
    assert a == [0] * 20 + [1] * 20
    assert format_ranges(a) == ["0-19", "20-39"]


def test_shares_follow_the_budgets():
    a = split_layers([1.0] * 40, [30.0, 10.0])  # card 0 has three times the room
    assert a.count(0) == 30 and a.count(1) == 10
    b = split_layers([1.0] * 35, [14.0, 21.0])  # 2 : 3
    assert b.count(0) == 14 and b.count(1) == 21


def test_contiguous_card_zero_first_every_card_has_a_layer():
    a = split_layers([1.0] * 12, [1000.0, 1.0])  # the second card is tiny: still one layer
    assert a == [0] * 11 + [1]
    a = split_layers([1.0] * 12, [1.0, 1000.0])
    assert a == [0] + [1] * 11
    assert all(y >= x for x, y in zip(a, a[1:])) and a[0] == 0 and set(a) == {0, 1}


def test_uneven_layers_equalize_the_fill_not_the_count():
    layer = [4.0] * 10 + [1.0] * 30  # heavy layers first
    a = split_layers(layer, [40.0, 40.0])
    used = [sum(b for b, p in zip(layer, a) if p == c) for c in (0, 1)]
    assert abs(used[0] - used[1]) <= 4.0 and max(used) <= 40.0


def test_lopsided_budget_gives_the_big_card_most_layers():
    a = split_layers([1.0] * 40, [38.0, 4.0])
    assert a.count(1) >= 3 and a.count(0) >= 30  # fills 36/38 and 4/4 are about equal
    assert max(sum(1 for p in a if p == c) / (38.0 if c == 0 else 4.0) for c in (0, 1)) <= 1.0


def test_does_not_fit_raises_with_the_numbers():
    with pytest.raises(SplitError) as e:
        split_layers([GiB] * 40, [10.0 * GiB, 10.0 * GiB])
    msg = str(e.value)
    assert "do not fit" in msg and "40.00 GiB" in msg and "20.00 GiB" in msg and "10.00 GiB" in msg
    with pytest.raises(SplitError):
        split_layers([1.0] * 3, [1.0, 1.0, 1.0, 1.0])  # more cards than layers
    with pytest.raises(SplitError):
        split_layers([1.0] * 10, [0.0, 100.0])  # nothing left on the primary after its fixed parts


def test_balanced_cut_never_raises_and_shows_the_overflow():
    a = assign.balanced_cut([GiB] * 40, [10.0 * GiB, 10.0 * GiB])
    assert a == [0] * 20 + [1] * 20


def test_a_manual_plan_is_parsed_and_checked():
    a = split_layers([1.0] * 40, [100.0, 100.0], plan="cuda:0=0-17;cuda:1=18-39")
    assert a == [0] * 18 + [1] * 22
    assert split_layers([1.0] * 6, [10.0, 10.0], plan="cuda:0=0,1,2;cuda:1=3-5") == [0, 0, 0, 1, 1, 1]
    # cuda:N is a nvidia-smi index, mapped to the position through devices
    a = split_layers([1.0] * 6, [10.0, 10.0], plan="cuda:1=0-3;cuda:0=4-5", devices=[1, 0])
    assert a == [0, 0, 0, 0, 1, 1]
    assert format_plan(a, [1, 0]) == "cuda:1=0-3;cuda:0=4-5"
    assert format_plan([0, 0, 1], None) == "cuda:0=0-1;cuda:1=2"


@pytest.mark.parametrize("plan,words", [
    ("cuda:0=0-17", "unassigned"),
    ("cuda:0=0-20;cuda:1=18-39", "twice"),
    ("cuda:0=0-17;cuda:1=18-40", "outside"),
    ("cuda:0=0-39", "no layer"),
    ("cuda:0=20-39;cuda:1=0-19", "contiguous"),
    ("cuda:0=0-9,20-29;cuda:1=10-19,30-39", "contiguous"),
    ("cuda:0=0-17;cuda:2=18-39", "not one of the chosen"),
    ("gpu0=0-17;gpu1=18-39", "not a card"),
    ("cuda:0 0-17", "must look like"),
    ("cuda:0=a-b;cuda:1=1-39", "not a layer number"),
])
def test_bad_plans_raise_split_error(plan, words):
    with pytest.raises(SplitError, match=words):
        split_layers([1.0] * 40, [100.0, 100.0], plan=plan)


def test_a_plan_that_does_not_fit_raises():
    with pytest.raises(SplitError, match="do not fit"):
        split_layers([1.0] * 40, [10.0, 100.0], plan="cuda:0=0-19;cuda:1=20-39")


def test_format_ranges():
    assert format_ranges([0, 0, 0, 1, 1]) == ["0-2", "3-4"]
    assert format_ranges([0, 1, 1]) == ["0", "1-2"]
    assert format_ranges([0, 0], cards=2) == ["0-1", ""]
    assert format_ranges([]) == []


def test_assign_does_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from rulzllm.multi import assign; "
            "assign.split_layers([1.0] * 4, [10.0, 10.0]); print('torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code, str(APP)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip() == "False"
