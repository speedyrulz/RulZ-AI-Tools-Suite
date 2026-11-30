"""rulztrainer/configdiff.py: which settings differ between run configs (standard library only)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import configdiff  # noqa: E402


def test_equal_numbers_are_not_a_difference():
    assert configdiff.diff({"learning_rate": 1e-4, "steps": 2}, {"learning_rate": 0.0001, "steps": 2.0}) == []
    assert configdiff.diff({"steps": 2}, {"steps": 3}) == [("steps", 2, 3)]
    assert configdiff.diff({"a": 1.5}, {"a": 1.25}) == [("a", 1.5, 1.25)]


def test_a_bool_is_not_a_number():
    assert configdiff.diff({"dora": True}, {"dora": 1}) == [("dora", True, 1)]


def test_list_and_tuple_compare_as_lists_recursively():
    assert configdiff.diff({"r": [512, (1, 2.0)]}, {"r": (512.0, [1, 2])}) == []
    assert configdiff.diff({"r": [512, 768]}, {"r": [512, 1024]}) == [("r", [512, 768], [512, 1024])]


def test_nested_dicts_compare_recursively():
    a = {"x": {"lr": 1e-3, "inner": {"n": [1, 2]}}}
    b = {"x": {"lr": 0.001, "inner": {"n": (1, 2)}}}
    assert configdiff.diff(a, b) == []
    assert configdiff.diff(a, {"x": {"lr": 0.001, "inner": {"n": [1, 3]}}}) == [
        ("x", a["x"], {"lr": 0.001, "inner": {"n": [1, 3]}})]


def test_a_missing_key_reads_as_none_and_the_result_is_sorted():
    assert configdiff.diff({"b": 1}, {"a": 2}) == [("a", None, 2), ("b", 1, None)]
    assert configdiff.diff({"a": None}, {}) == []  # None and missing are the same


def test_ignore_defaults_to_the_job_name():
    assert configdiff.diff({"job_name": "x", "seed": 1}, {"job_name": "y", "seed": 2}) == [("seed", 1, 2)]
    assert configdiff.diff({"job_name": "x"}, {"job_name": "y"}, ignore=()) == [("job_name", "x", "y")]
    assert configdiff.diff({"seed": 1, "steps": 5}, {"seed": 2, "steps": 6}, ignore=("seed",)) == [("steps", 5, 6)]


def test_diff_many_lists_the_keys_not_all_equal():
    configs = [{"job_name": "a", "seed": 1, "lr": 1e-4, "same": [1, 2]},
               {"job_name": "b", "seed": 2, "lr": 0.0001, "same": (1, 2)},
               {"job_name": "c", "seed": 1, "lr": 2e-4, "same": [1, 2], "extra": True}]
    assert configdiff.diff_many(configs) == [("extra", [None, None, True]), ("lr", [1e-4, 1e-4, 2e-4]),
                                             ("seed", [1, 2, 1])]
    assert configdiff.diff_many(configs, ignore=("job_name", "seed", "lr", "extra")) == []
    assert configdiff.diff_many([{"a": 1}, {"a": 1.0}]) == []


def test_imports_nothing_heavy():
    code = ("import sys; sys.path.insert(0, %r); from rulztrainer import configdiff; "
            "bad = [m for m in ('torch', 'nicegui', 'yaml', 'rulztrainer.config') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)") % str(ROOT)
    assert subprocess.run([sys.executable, "-c", code], cwd=str(ROOT)).returncode == 0
