"""Race bugs found by the audit: the settings text of a configuration's row."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


@pytest.mark.parametrize("row, value", [("lora_blocks=12", "12"), ('lora_blocks="12"', "12"), ("selftrain_at=0.4", "0.4"),
                                        ("keel_band_weights=2", "2")])
def test_a_text_setting_typed_as_a_number_stays_text(row, value):
    over = R.parse_overrides(row)
    cfg = TrainConfig(race_configs=[{"name": "a", **over}, {"name": "b"}])
    _name, variant, changes = R.variant_configs(cfg)[0]
    assert getattr(variant, next(iter(over))) == value and list(changes.values()) == [value]


def test_one_block_in_a_race_row_trains_that_block():
    cfg = TrainConfig(race_configs=[{"name": "a", **R.parse_overrides("lora_blocks=12")}, {"name": "b"}])
    assert lora.parse_blocks(R.variant_configs(cfg)[0][1].lora_blocks, 30) == [12]


@pytest.mark.parametrize("value", [1.2345678e-4, 0.123456789, 1e-7, 2e-4, 1234567.5])
def test_a_row_s_number_keeps_its_digits_through_the_editor(value):
    assert R.parse_overrides(R.format_overrides({"learning_rate": value})) == {"learning_rate": value}
    assert R.format_overrides({"learning_rate": 2e-4}) == "learning_rate=0.0002"


def test_a_round_ended_by_hand_still_names_who_left_it_earlier():
    s = R.RaceSchedule(["a", "b", "c", "d"], 0, drop_lowest=False, patience=1, total_steps=1000)
    s.record(0, 50.0, 100, best=60.0, best_step=0, since_improve=1)  # a is out of patience
    s.record(1, 55.0, 100, best=55.0, since_improve=0)
    s.record(2, 54.0, 100, best=54.0, since_improve=0)
    s.drop(3)
    entry = s.history[-1]
    assert entry["left"] == {"a": "patience"} and entry["scores"] == {"a": 50.0, "b": 55.0, "c": 54.0}
    assert "a out after 1 probes without improvement" in R.describe_round(entry, s)
