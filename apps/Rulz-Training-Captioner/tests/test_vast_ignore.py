"""The shared ignored-machines list (docs/vast-ignore-contract.md) and the offer search that honours it."""
import json
import os
import time

import pytest

from captioner import vast, vast_ignore
from test_vast import M9, FakeApi, good_offer


@pytest.fixture(autouse=True)
def ignore_file(tmp_path, monkeypatch):
    f = tmp_path / "sub" / "vast-machines.json"
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(f))
    monkeypatch.setattr(vast_ignore, "RETRY", 0.01)
    return f


def doc(f):
    return json.loads(f.read_text(encoding="utf-8"))


def test_round_trip_and_format(ignore_file):
    assert vast_ignore.read() == ({}, "")
    vast_ignore.add(12345, "slow download", gpu="RTX 4090", host_id=678)
    raw = ignore_file.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b'\n  "version": 1' in raw
    e = doc(ignore_file)["ignored"]["12345"]
    assert e["note"] == "slow download" and e["app"] == "training-captioner" and e["gpu"] == "RTX 4090"
    assert e["host_id"] == 678 and e["added"].endswith("Z")
    assert vast_ignore.ids() == {12345}
    assert not list(ignore_file.parent.glob("*.lock")) and not list(ignore_file.parent.glob("*.tmp-*"))
    vast_ignore.remove(12345)
    assert vast_ignore.ids() == set() and doc(ignore_file)["ignored"] == {}


def test_unknown_fields_and_top_level_keys_kept(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text(json.dumps({"version": 1, "extra": [1], "ignored": {
        "7": {"added": "2026-01-01T00:00:00Z", "note": "a", "future": {"x": 1}},
        "oops": {"keep": True}, "0": {"keep": True}}}), encoding="utf-8")
    vast_ignore.add(8, "b")
    vast_ignore.remove(8)
    d = doc(ignore_file)
    assert d["extra"] == [1] and d["ignored"]["7"]["future"] == {"x": 1}
    assert d["ignored"]["oops"] == {"keep": True} and "0" in d["ignored"]
    assert vast_ignore.ids() == {7}  # invalid keys are never matched


@pytest.mark.parametrize("bad", [0, -3, None, "", "abc", 1.5, True, "1.5", []])
def test_invalid_ids_never_stored_or_matched(bad, ignore_file):
    assert vast_ignore.machine_key(bad) is None
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(bad)
    assert not ignore_file.exists()


def test_string_keys_are_ints_and_re_add_keeps_added(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text(json.dumps({"version": 1, "ignored": {"12345": {"added": "2020-01-01T00:00:00Z",
                                                                             "note": "old"}}}), encoding="utf-8")
    assert vast_ignore.machine_key("12345") == 12345 and vast_ignore.ids() == {12345}
    vast_ignore.add("12345", "")  # an empty note changes nothing
    assert doc(ignore_file)["ignored"]["12345"] == {"added": "2020-01-01T00:00:00Z", "note": "old"}
    vast_ignore.add(12345, "new note", gpu="X")
    e = doc(ignore_file)["ignored"]["12345"]
    assert e["note"] == "new note" and e["added"] == "2020-01-01T00:00:00Z" and "gpu" not in e


def test_note_limit(ignore_file):
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(5, "x" * 201)
    vast_ignore.add(5, "x" * 200)


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b'{"version": 2, "ignored": {"1": {}}}',
                                     b'{"version": 1, "ignored": []}', b"\xff\xfe\x00"])
def test_damaged_or_newer_file_reads_empty_with_error_and_write_refused(content, ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_bytes(content)
    machines, err = vast_ignore.read()
    assert machines == {} and err.startswith("The vast.ai machine list could not be read:")
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(9, "n")
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.remove(9)
    assert ignore_file.read_bytes() == content
    assert not list(ignore_file.parent.glob("*.lock")), "the lock is released after a refusal"


def test_stale_lock_taken_over_and_live_lock_times_out(ignore_file, monkeypatch):
    ignore_file.parent.mkdir(parents=True)
    lock = ignore_file.with_name(ignore_file.name + ".lock")
    lock.write_text("")
    old = time.time() - 60
    os.utime(lock, (old, old))
    vast_ignore.add(3)
    assert vast_ignore.ids() == {3} and not lock.exists()
    lock.write_text("")  # a fresh lock: another writer is working
    monkeypatch.setattr(vast_ignore, "LOCK_WAIT", 0.3)
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(4)
    assert lock.exists() and vast_ignore.ids() == {3}  # the other writer's lock is not ours to delete


def test_default_path_follows_platform(monkeypatch):
    monkeypatch.delenv("RULZ_VAST_MACHINES_FILE")
    p = vast_ignore.ignore_path()
    assert p.name == "vast-machines.json"
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", "   ")
    assert vast_ignore.ignore_path() == p


# --------------------------------------------------------------------------- the search
def test_search_drops_ignored_machines_and_returns_hidden(ignore_file):
    vast_ignore.add(100, "bad", gpu="RTX 4090")
    api = FakeApi([good_offer(id=1, machine_id=100, dph_total=0.2), good_offer(id=2, machine_id=200, dph_total=0.3),
                   good_offer(id=3, machine_id=100, num_gpus=2, dph_total=0.5), good_offer(id=4, dph_total=0.4)])
    found = vast.search_offers(api, M9, 4096, 4, 100)
    rows, hidden, err = found
    assert [r["id"] for r in rows] == [2, 4] and [r["id"] for r in hidden] == [1, 3] and err == ""
    assert rows[0]["machine_id"] == 200 and rows[1]["machine_id"] is None  # no machine id: never matched
    assert "machine_id" not in json.dumps(api.queries)  # filtered after the search, not by the API


def test_search_reads_the_list_fresh_each_time(ignore_file):
    api = FakeApi([good_offer(id=1, machine_id=100)])
    assert len(vast.search_offers(api, M9, 4096, 4, 100).rows) == 1
    vast_ignore.add(100)
    assert vast.search_offers(api, M9, 4096, 4, 100).hidden[0]["id"] == 1
    vast_ignore.remove(100)
    assert len(vast.search_offers(api, M9, 4096, 4, 100).rows) == 1


def test_search_with_damaged_list_hides_nothing_and_reports(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text("garbage")
    found = vast.search_offers(FakeApi([good_offer(id=1, machine_id=100)]), M9, 4096, 4, 100)
    assert len(found.rows) == 1 and found.hidden == [] and "could not be read" in found.error


def test_offer_row_carries_machine_and_host():
    r = vast.offer_row(good_offer(machine_id=55, host_id=7), M9, 100, 4)
    assert r["machine_id"] == 55 and r["host_id"] == 7


# --------------------------------------------------------------------------- the dialogs
def test_dialog_ignore_and_un_ignore_move_rows(ignore_file, monkeypatch, boxes):
    from captioner import ignore_ui
    from captioner.config import DEFAULT_SETTINGS
    from captioner.vast_dialog import VastDialog
    monkeypatch.setattr(ignore_ui, "ask_note", lambda parent, what: "too slow")
    d = VastDialog(dict(DEFAULT_SETTINGS), 0, 5)
    rows = [vast.offer_row(good_offer(id=i, machine_id=m, dph_total=0.1 * i), M9, 5, 4)
            for i, m in ((1, 100), (2, 200))]
    d._searched(rows, [], M9, "", "")
    assert d.table.rowCount() == 2 and not d.hidden_btn.isVisibleTo(d)
    d._ignore(d.rows[0])
    assert [r["id"] for r in d.rows] == [2] and d.hidden_btn.text() == "1 ignored \u00b7 Show"
    assert vast_ignore.read()[0][100]["note"] == "too slow"
    assert d.table.rowCount() == 1
    d._toggle_hidden()
    assert d.table.rowCount() == 2 and d.hidden_btn.text() == "1 ignored \u00b7 Hide"
    d.table.selectRow(1)
    assert d.selected_offer() is None  # a hidden row can't be rented
    d._un_ignore(d.hidden[0])
    assert [r["id"] for r in d.rows] == [1, 2] and not d.hidden and vast_ignore.ids() == set()


def test_settings_list_shows_and_removes(ignore_file):
    from captioner.ignore_ui import IgnoredList
    vast_ignore.add(42, "note here", gpu="RTX 4090")
    w = IgnoredList()
    assert w.table.rowCount() == 1 and w.table.item(0, 0).text() == "42" and w.table.item(0, 2).text() == "note here"
    w.table.cellWidget(0, 5).click()
    assert w.table.rowCount() == 0 and vast_ignore.ids() == set()


# --------------------------------------------------------------------------- favorites
def test_favorite_round_trip_with_dph(ignore_file):
    vast_ignore.add_favorite(23456, "fast", gpu="2x RTX 5090", host_id=910, dph=0.82)
    e = doc(ignore_file)["favorites"]["23456"]
    assert e["dph"] == 0.82 and e["gpu"] == "2x RTX 5090" and e["note"] == "fast" and e["host_id"] == 910
    assert vast_ignore.favorite_ids() == {23456} and vast_ignore.ids() == set()
    vast_ignore.add_favorite(23456, "newer note", dph=9.9)  # note updates; added and dph stay
    e2 = doc(ignore_file)["favorites"]["23456"]
    assert e2["note"] == "newer note" and e2["dph"] == 0.82 and e2["added"] == e["added"]
    vast_ignore.add_favorite(7, dph=0)  # a price that isn't positive is not stored
    assert "dph" not in doc(ignore_file)["favorites"]["7"]
    vast_ignore.remove_favorite(23456)
    assert vast_ignore.favorite_ids() == {7}


def test_a_machine_is_ignored_or_favorite_never_both(ignore_file):
    vast_ignore.add(5, "x")
    vast_ignore.add_favorite(5)
    d = doc(ignore_file)
    assert "5" in d["favorites"] and "5" not in d["ignored"]
    vast_ignore.add(5)
    d = doc(ignore_file)
    assert "5" in d["ignored"] and "5" not in d["favorites"]
    assert vast_ignore.favorite_ids() == set() and vast_ignore.ids() == {5}


def test_both_lists_means_ignored_on_read(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text(json.dumps({"version": 1, "ignored": {"9": {"added": "a"}},
                                       "favorites": {"9": {"added": "a"}, "10": {"added": "b"}}}), encoding="utf-8")
    ign, fav, err = vast_ignore.read_all()
    assert set(ign) == {9} and set(fav) == {10} and err == ""


def test_old_file_name_is_not_used(ignore_file, monkeypatch):
    monkeypatch.delenv("RULZ_VAST_MACHINES_FILE")
    monkeypatch.setenv("RULZ_VAST_IGNORE_FILE", str(ignore_file.with_name("old.json")))  # the old override: unused
    assert vast_ignore.ignore_path().name == "vast-machines.json"
    assert "ignored-machines" not in str(vast_ignore.ignore_path())


def test_search_pins_favorites_to_the_top_and_flags_them(ignore_file):
    vast_ignore.add_favorite(300)
    api = FakeApi([good_offer(id=1, machine_id=100, dph_total=0.2), good_offer(id=2, machine_id=300, dph_total=0.5),
                   good_offer(id=3, machine_id=200, dph_total=0.3), good_offer(id=4, machine_id=300, dph_total=0.6)])
    rows = vast.search_offers(api, M9, 4096, 4, 100).rows
    assert [r["id"] for r in rows] == [2, 4, 1, 3]  # favorites first, normal order inside each group
    assert [r["favorite"] for r in rows] == [True, True, False, False]


def _r(dph, fav=False, n=1):
    return {"dph": dph, "n": n, "favorite": fav}


def test_pick_rule_fifteen_percent():
    base = _r(1.0)
    assert vast_ignore.FAVORITE_PRICE_MARGIN == 0.15
    assert vast_ignore.pick([base, _r(1.10, True)])["dph"] == 1.10   # +10% wins
    assert vast_ignore.pick([base, _r(1.20, True)]) is base          # +20% loses
    assert vast_ignore.pick([base, _r(1.15, True)])["dph"] == 1.15   # the limit itself is allowed
    assert vast_ignore.pick([base, _r(1.14, True), _r(1.05, True)])["dph"] == 1.05  # cheapest favorite
    assert vast_ignore.pick([_r(1.0, True), _r(1.0)])["favorite"]
    assert vast_ignore.pick([]) is None


def test_pick_with_a_free_base_needs_an_equal_or_lower_price():
    free = _r(0.0)
    assert vast_ignore.pick([free, _r(0.0, True)])["favorite"]
    assert vast_ignore.pick([free, _r(0.01, True)]) is free


def test_dialog_star_toggles_favorite_and_keeps_it_on_top(ignore_file, monkeypatch, boxes):
    from captioner import ignore_ui
    from captioner.config import DEFAULT_SETTINGS
    from captioner.vast_dialog import VastDialog
    monkeypatch.setattr(ignore_ui, "ask_note", lambda parent, what, title="": "quick")
    d = VastDialog(dict(DEFAULT_SETTINGS), 0, 5)
    rows = [vast.offer_row(good_offer(id=i, machine_id=m, dph_total=0.1 * i), M9, 5, 4) for i, m in ((1, 100), (2, 200))]
    d._searched(vast_ignore.split(rows, set(), set())[0], [], M9, "", "")
    d._toggle_favorite(d.rows[1])
    assert [r["id"] for r in d.rows] == [2, 1] and d.rows[0]["favorite"]
    e = doc(ignore_file)["favorites"]["200"]
    assert e["note"] == "quick" and e["dph"] == pytest.approx(0.2) and e["gpu"] == "RTX 4090"
    assert d.table.cellWidget(0, 9).toolTip() == "Remove favorite"
    d._toggle_favorite(d.rows[0])
    assert [r["id"] for r in d.rows] == [1, 2] and vast_ignore.favorite_ids() == set()


def test_settings_lists_favorites_and_ignored(ignore_file):
    from captioner.ignore_ui import IgnoredList
    vast_ignore.add_favorite(42, "good", gpu="RTX 4090", dph=0.5)
    vast_ignore.add(43, "bad")
    w = IgnoredList()
    assert w.fav_table.item(0, 0).text() == "42" and w.fav_table.item(0, 2).text() == "$0.500"
    assert w.table.item(0, 0).text() == "43"
    w.fav_table.cellWidget(0, 6).click()
    assert w.fav_table.rowCount() == 0 and vast_ignore.favorite_ids() == set()


# --------------------------------------------------------------------------- review fixes
def test_stale_lock_is_taken_over_by_rename_not_deleted_by_name(ignore_file, monkeypatch):
    ignore_file.parent.mkdir(parents=True)
    lock = ignore_file.with_name(ignore_file.name + ".lock")
    lock.write_text("someone-else")
    old = time.time() - 60
    os.utime(lock, (old, old))
    renames = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: renames.append((str(a), str(b))) or real(a, b))
    vast_ignore.add(3)
    first = renames[0]
    assert first[0] == str(lock) and ".lock.stale-" in first[1]
    assert not list(ignore_file.parent.glob("*.stale-*")) and not lock.exists() and vast_ignore.ids() == {3}


def test_release_leaves_a_lock_that_is_not_ours(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    lock = ignore_file.with_name(ignore_file.name + ".lock")
    token = vast_ignore._take_lock(lock)
    assert lock.read_text() == token
    lock.write_text("another-programs-token")  # taken over after going stale
    vast_ignore._release(lock, token)
    assert lock.exists() and lock.read_text() == "another-programs-token"
    vast_ignore._release(lock, "another-programs-token")
    assert not lock.exists()


def test_failed_token_write_removes_the_lock(ignore_file, monkeypatch):
    ignore_file.parent.mkdir(parents=True)
    lock = ignore_file.with_name(ignore_file.name + ".lock")

    def boom(fd, *a, **k):
        os.close(fd)
        raise OSError("disk full")
    monkeypatch.setattr(os, "fdopen", boom)
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(3)
    assert not lock.exists() and not ignore_file.exists()


def test_non_object_values_are_skipped_and_kept(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text(json.dumps({"version": 1, "ignored": {"123": None, "124": {"added": "a"}},
                                       "favorites": {"123": {"added": "b"}, "125": 5}}), encoding="utf-8")
    ign, fav, err = vast_ignore.read_all()
    # a null ignored entry never hides and does not decide favorite-vs-ignored
    assert set(ign) == {124} and set(fav) == {123} and err == ""
    vast_ignore.add_favorite(200)  # another machine: the odd entries stay untouched
    d = doc(ignore_file)
    assert d["ignored"]["123"] is None and d["favorites"]["125"] == 5
    vast_ignore.add(123)  # marking that machine replaces its entries
    d = doc(ignore_file)
    assert d["ignored"]["123"]["added"] and "123" not in d["favorites"]


@pytest.mark.parametrize("key,expect", [("012", 12), (" 12", None), ("12 ", None), ("1_2", None), ("\u0661\u0662", None)])
def test_keys_are_ascii_digits_only(key, expect):
    assert vast_ignore.machine_key(key) == expect


def test_invalid_utf8_is_a_damaged_file(ignore_file):
    ignore_file.parent.mkdir(parents=True)
    raw = b'{"version": 1, "ignored": {"1": {"added": "a", "note": "x\xff"}}}'
    ignore_file.write_bytes(raw)
    assert vast_ignore.read()[1].startswith("The vast.ai machine list could not be read")
    with pytest.raises(vast_ignore.IgnoreError):
        vast_ignore.add(2)
    assert ignore_file.read_bytes() == raw


def test_pick_exactly_plus_fifteen_percent_wins_despite_float_rounding():
    base, fav = _r(0.10), _r(0.115, True)
    assert 0.10 * 1.15 < 0.115  # the plain comparison would lose
    assert vast_ignore.pick([base, fav]) is fav


def test_stale_lock_that_cannot_be_renamed_gives_up_after_the_wait(ignore_file, monkeypatch):
    ignore_file.parent.mkdir(parents=True)
    lock = ignore_file.with_name(ignore_file.name + ".lock")
    lock.write_text("someone-else")
    old = time.time() - 60
    os.utime(lock, (old, old))

    def replace(a, b):
        raise PermissionError("sharing violation")

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(vast_ignore, "LOCK_WAIT", 0.3)
    started = time.monotonic()
    with pytest.raises(vast_ignore.IgnoreError, match="another program"):
        vast_ignore.add(3)
    assert time.monotonic() - started < 5
    assert lock.read_text() == "someone-else"


def test_fresh_lock_that_replaced_the_stale_one_before_our_rename_is_put_back(ignore_file, monkeypatch):
    """We see the lock stale, but before our rename another program takes it over and makes its own fresh lock. Our
    rename then moves that live lock: it must go back under the lock name, and we must wait instead of writing."""
    ignore_file.parent.mkdir(parents=True)
    ignore_file.write_text(json.dumps({"version": 1}), encoding="utf-8")
    lock = ignore_file.with_name(ignore_file.name + ".lock")
    lock.write_text("dead-app")
    old = time.time() - 60
    os.utime(lock, (old, old))
    real = os.replace
    raced = []

    def replace(a, b):
        if not raced and ".stale-" in str(b):
            raced.append(True)
            os.remove(a)  # another program took the stale lock over first ...
            with open(a, "w", encoding="ascii") as f:  # ... and made its own fresh lock
                f.write("other-app")
        return real(a, b)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(vast_ignore, "LOCK_WAIT", 0.3)
    with pytest.raises(vast_ignore.IgnoreError, match="another program"):
        vast_ignore.add(3)
    assert raced
    assert lock.read_text() == "other-app"
    assert doc(ignore_file) == {"version": 1}
    assert not list(ignore_file.parent.glob("*.stale-*"))
