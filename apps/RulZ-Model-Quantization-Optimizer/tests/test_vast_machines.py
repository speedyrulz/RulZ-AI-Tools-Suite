"""Ignored vast.ai machines in the engine's offer pick (docs/vast-ignore-contract.md, "Model Merger")."""
import sys
from pathlib import Path

try:
    import pytest
except ImportError:
    import unittest
    raise unittest.SkipTest("needs pytest") from None


from mqo.remote import vast  # noqa: E402


def offer(offer_id, machine_id, price, **extra):
    o = {"id": offer_id, "machine_id": machine_id, "gpu_name": "RTX 5090", "dph_total": price, "reliability": 0.99,
         "gpu_ram": 32607, "cpu_ram": 128000, "inet_down_cost": 0.001, "inet_up_cost": 0.001, "inet_down": 2000,
         "num_gpus": 1, "geolocation": "Texas, US", "disk_space": 500, "compute_cap": 1200, "cuda_max_good": 13.0,
         "verified": True, "rentable": True, "rented": False, "is_bid": False}
    o.update(extra)
    return o


def pick(monkeypatch, offers, job_extra=None):
    monkeypatch.setattr(vast, "_api", lambda *a, **k: {"offers": offers})
    job = {"vast": {"gpu_names": ["RTX 5090"], "max_dph": 5}}
    job.update(job_extra or {})
    return vast._offer(job, "key")


def test_cheapest_offer_without_ignore_key(monkeypatch):
    assert pick(monkeypatch, [offer(1, 10, 0.5), offer(2, 20, 0.4)])["id"] == 2


def test_ignored_machine_is_skipped(monkeypatch):
    chosen = pick(monkeypatch, [offer(1, 10, 0.5), offer(2, 20, 0.4)], {"ignore_machines": [20]})
    assert chosen["id"] == 1 and chosen["machine_id"] == 10


def test_every_offer_of_a_machine_is_skipped(monkeypatch):
    offers = [offer(1, 20, 0.1), offer(2, 20, 0.2), offer(3, 30, 0.9)]
    assert pick(monkeypatch, offers, {"ignore_machines": [20]})["id"] == 3


def test_ids_compare_as_integers(monkeypatch):
    offers = [offer(1, 20, 0.1), offer(2, "30", 0.2), offer(3, 40, 0.9)]
    assert pick(monkeypatch, offers, {"ignore_machines": ["20", 30]})["id"] == 3


def test_invalid_ignore_entries_never_match(monkeypatch):
    offers = [offer(1, 0, 0.1), offer(2, None, 0.2), offer(3, 40, 0.9)]
    chosen = pick(monkeypatch, offers, {"ignore_machines": [0, -1, "x", True, None, 1.5, 40.0 * 0]})
    assert chosen["id"] == 1


def test_all_ignored_gives_a_clear_message(monkeypatch):
    with pytest.raises(RuntimeError) as err:
        pick(monkeypatch, [offer(1, 10, 0.5), offer(2, 20, 0.4)], {"ignore_machines": [10, 20]})
    text = str(err.value)
    assert "ignored" in text and "No matching Vast offer" not in text


def test_no_offers_keeps_the_old_message(monkeypatch):
    with pytest.raises(RuntimeError, match="No matching Vast offer"):
        pick(monkeypatch, [], {"ignore_machines": [10]})


def test_favorite_within_margin_wins(monkeypatch):
    offers = [offer(1, 10, 1.00), offer(2, 20, 1.10)]
    assert pick(monkeypatch, offers, {"favorite_machines": [20]})["id"] == 2


def test_favorite_over_margin_loses(monkeypatch):
    offers = [offer(1, 10, 1.00), offer(2, 20, 1.20)]
    assert pick(monkeypatch, offers, {"favorite_machines": [20]})["id"] == 1


def test_cheapest_of_several_favorites_wins(monkeypatch):
    offers = [offer(1, 10, 1.00), offer(2, 20, 1.14), offer(3, 30, 1.05)]
    assert pick(monkeypatch, offers, {"favorite_machines": [20, 30]})["id"] == 3


def test_ignored_machine_is_never_the_favorite_or_the_base(monkeypatch):
    offers = [offer(1, 10, 0.50), offer(2, 20, 1.00), offer(3, 30, 0.55)]
    chosen = pick(monkeypatch, offers, {"ignore_machines": [10, 20], "favorite_machines": [20, 30]})
    assert chosen["id"] == 3


def test_favorite_margin_uses_the_base_after_ignoring(monkeypatch):
    # base becomes 1.00 once machine 10 is ignored, so a favorite at 1.10 is inside the margin
    offers = [offer(1, 10, 0.50), offer(2, 20, 1.00), offer(3, 30, 1.10)]
    assert pick(monkeypatch, offers, {"ignore_machines": [10], "favorite_machines": [30]})["id"] == 3


def test_missing_favorite_key_changes_nothing(monkeypatch):
    assert pick(monkeypatch, [offer(1, 10, 1.0), offer(2, 20, 1.05)])["id"] == 1


def test_base_zero_favorite_wins_only_on_equal_or_lower(monkeypatch):
    # prices of 0 are rejected by the filters, so exercise the rule directly
    cheap, fav_equal, fav_higher = offer(1, 10, 0.0), offer(2, 20, 0.0), offer(3, 30, 0.01)
    assert vast._pick_offer([cheap, fav_equal], {20})["id"] == 2
    assert vast._pick_offer([cheap, fav_higher], {30})["id"] == 1


def test_favorite_at_exactly_fifteen_percent_wins_despite_float_rounding(monkeypatch):
    # 0.10 * 1.15 is 0.11499999999999999 in floats; 0.115 must still count
    offers = [offer(1, 10, 0.10), offer(2, 20, 0.115)]
    assert pick(monkeypatch, offers, {"favorite_machines": [20]}, )["id"] == 2
    assert vast._pick_offer([offer(1, 10, 0.10), offer(2, 20, 0.115)], {20})["id"] == 2
    assert vast._pick_offer([offer(1, 10, 0.10), offer(2, 20, 0.1151)], {20})["id"] == 1


def test_leading_zero_string_ids_match(monkeypatch):
    offers = [offer(1, 12, 0.1), offer(2, 20, 0.5)]
    assert pick(monkeypatch, offers, {"ignore_machines": ["012"]})["id"] == 2
