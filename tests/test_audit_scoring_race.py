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
