"""scripts/vast/rulz_machines.py (the ignored and favorite machines shared by all RulZ apps,
docs/vast-ignore-contract.md) and how rulz_market.search() / Market.search() use it. The file is a temp path
(RULZ_VAST_MACHINES_FILE); nothing here touches the network or a GPU."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_machines as rm  # noqa: E402
import rulz_market as mk  # noqa: E402

EXPECTED_APP = "music-trainer"


@pytest.fixture
def mfile(tmp_path, monkeypatch):
    p = tmp_path / "sub" / "vast-machines.json"
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(p))
    monkeypatch.setattr(rm, "LOCK_RETRY", 0.01)
    return p


def data(p):
    return json.loads(p.read_text(encoding="utf-8"))


def row(i, machine, dph=0.5, **kw):
    r = {"id": i, "ask_contract_id": i, "machine_id": machine, "host_id": 6, "gpu_name": "RTX 4090", "num_gpus": 1,
         "gpu_ram": 24564, "gpu_total_ram": 24564, "dph_total": dph, "reliability2": 0.99, "rentable": True}
    r.update(kw)
    return r


class StubApi:
    def __init__(self, rows):
        self.rows = rows

    def search(self, body):
        return list(self.rows)


# ---------------------------------------------------------------- the module


def test_path_env_override_and_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(tmp_path / "x.json"))
    assert rm.path() == tmp_path / "x.json"
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", "  ")
    assert rm.path().name == "vast-machines.json"  # the old vast-ignored-machines.json is never used
    assert "RulZ AI Tools Suite" in str(rm.path()) or "rulz-ai-tools-suite" in str(rm.path())


def test_ignore_round_trip_and_format(mfile):
    assert rm.snapshot() == ({}, {}, "")
    e = rm.ignore(12345, "slow download", "RTX 4090", 678)
    assert e["machine_id"] == 12345 and e["note"] == "slow download" and e["app"] == EXPECTED_APP
    raw = mfile.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b'\n  "ignored"' in raw  # no BOM, 2-space indent
    d = data(mfile)
    assert d["version"] == 1 and d["ignored"]["12345"]["host_id"] == 678 and d["ignored"]["12345"]["gpu"] == "RTX 4090"
    assert d["ignored"]["12345"]["added"].endswith("Z")
    ids, favs, err = rm.ids()
    assert ids == {12345} and favs == {} and err == ""
    assert rm.unignore(12345) is True and rm.unignore(12345) is False
    assert rm.ids() == (set(), {}, "")
    assert not list(mfile.parent.glob("*.lock")) and not list(mfile.parent.glob("*.tmp-*"))


def test_favorite_round_trip_keeps_dph(mfile):
    e = rm.favorite(23456, "fast", "2x RTX 5090", 910, dph=0.82)
    assert e["dph"] == 0.82 and data(mfile)["favorites"]["23456"]["dph"] == 0.82
    added = data(mfile)["favorites"]["23456"]["added"]
    again = rm.favorite(23456, "", dph=0.99)  # no new note: nothing changes, dph and added are kept
    assert again["dph"] == 0.82 and again["note"] == "fast" and again["added"] == added
    assert rm.favorite(23456, "faster")["note"] == "faster"
    assert data(mfile)["favorites"]["23456"]["dph"] == 0.82
    assert rm.entries()[1][0]["dph"] == 0.82
    assert rm.unfavorite(23456) is True and rm.unfavorite(23456) is False


def test_adding_again_updates_note_only_when_given(mfile):
    rm.ignore(7, "first")
    added = data(mfile)["ignored"]["7"]["added"]
    rm.ignore(7, "")
    assert data(mfile)["ignored"]["7"]["note"] == "first"
    rm.ignore(7, "second")
    d = data(mfile)["ignored"]["7"]
    assert d["note"] == "second" and d["added"] == added
    rm.ignore(7, "x" * 500)
    assert len(data(mfile)["ignored"]["7"]["note"]) == rm.NOTE_LIMIT


def test_ignore_and_favorite_exclude_each_other(mfile):
    rm.favorite(5, "likes", dph=0.4)
    rm.ignore(5, "changed my mind")
    d = data(mfile)
    assert "5" in d["ignored"] and "5" not in d["favorites"]
    rm.favorite(5, "again", dph=0.6)
    d = data(mfile)
    assert "5" in d["favorites"] and "5" not in d["ignored"] and d["favorites"]["5"]["dph"] == 0.6
    ids, favs, _ = rm.ids()
    assert ids == set() and set(favs) == {5}


def test_both_lists_means_ignored_on_read(mfile):
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1, "ignored": {"9": {"added": "2026-01-01T00:00:00Z"}},
                                 "favorites": {"9": {"added": "2026-01-01T00:00:00Z"}, "10": {}}}), encoding="utf-8")
    ids, favs, err = rm.ids()
    assert ids == {9} and set(favs) == {10} and err == ""
    assert [e["machine_id"] for e in rm.entries()[1]] == [10]


def test_keeps_unknown_fields_entries_and_top_level_keys(mfile):
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({
        "version": 1, "future": {"a": 1},
        "ignored": {"1": {"added": "2026-01-01T00:00:00Z", "mystery": [1, 2]}, "bad": {"x": 1}, "-3": {}},
        "favorites": {"2": {"added": "2026-01-01T00:00:00Z", "tag": "t", "dph": 0.3}}}), encoding="utf-8")
    assert rm.ids()[0] == {1}  # "bad" and "-3" are not machines
    rm.ignore(4, "new")
    rm.unfavorite(2)
    d = data(mfile)
    assert d["future"] == {"a": 1} and d["ignored"]["1"]["mystery"] == [1, 2]
    assert d["ignored"]["bad"] == {"x": 1} and d["ignored"]["-3"] == {} and "4" in d["ignored"]
    assert d["favorites"] == {}


@pytest.mark.parametrize("bad", [0, -1, None, "", "abc", "0", "1.5", 1.5, True, [], {}])
def test_invalid_machine_id_never_stored_or_matched(mfile, bad):
    assert rm.machine_id(bad) is None
    with pytest.raises(rm.MachinesError):
        rm.ignore(bad)
    with pytest.raises(rm.MachinesError):
        rm.favorite(bad)
    with pytest.raises(rm.MachinesError):
        rm.unignore(bad)
    assert not mfile.exists()


def test_string_keys_compare_as_ints(mfile):
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1, "ignored": {"12345": {"added": "x"}}}), encoding="utf-8")
    assert rm.machine_id("12345") == 12345 and rm.machine_id(12345.0) == 12345
    assert rm.ids()[0] == {12345}
    assert rm.unignore(12345) is True  # an int removes the string key
    assert data(mfile)["ignored"] == {}


@pytest.mark.parametrize("content", [b"{not json", b"[]", b"", b'{"version": 1, "ignored": []}',
                                      b'{"version": "1"}', b"\xff\xfe\x00"])
def test_damaged_file_reads_empty_with_error_and_write_refuses(mfile, content):
    mfile.parent.mkdir(parents=True)
    mfile.write_bytes(content)
    ids, favs, err = rm.ids()
    assert ids == set() and favs == {} and err.startswith("The vast.ai machine list could not be read:")
    with pytest.raises(rm.MachinesError, match="was not changed"):
        rm.ignore(1)
    with pytest.raises(rm.MachinesError):
        rm.unfavorite(1)
    assert mfile.read_bytes() == content
    assert not list(mfile.parent.glob("*.lock"))  # the lock is released even when the write refuses


def test_newer_version_refuses_write(mfile):
    mfile.parent.mkdir(parents=True)
    text = json.dumps({"version": 2, "ignored": {"1": {"added": "x"}}})
    mfile.write_text(text, encoding="utf-8")
    assert rm.ids() == (set(), {}, rm.snapshot()[2]) and "newer" in rm.snapshot()[2]
    with pytest.raises(rm.MachinesError, match="newer"):
        rm.favorite(2)
    assert mfile.read_text(encoding="utf-8") == text


def test_stale_lock_is_taken_over(mfile):
    mfile.parent.mkdir(parents=True)
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("999")
    old = time.time() - rm.LOCK_STALE - 5
    os.utime(lock, (old, old))
    rm.ignore(3)
    assert rm.ids()[0] == {3} and not lock.exists()


def test_live_lock_times_out_and_changes_nothing(mfile, monkeypatch):
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1}), encoding="utf-8")
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("999")
    monkeypatch.setattr(rm, "LOCK_WAIT", 0.15)
    with pytest.raises(rm.MachinesError, match="Another app"):
        rm.ignore(3)
    assert lock.exists()  # not ours: left alone
    assert data(mfile) == {"version": 1}


# ---------------------------------------------------------------- search


def test_search_hides_ignored_and_returns_them_separately(mfile):
    rm.ignore(11, "slow")
    offers = mk.search(StubApi([row(1, 10, 0.5), row(2, 11, 0.3), row(3, 10, 0.4), row(4, 11, 0.2)]), {})
    assert isinstance(offers, list) and [o.id for o in offers] == [1, 3]
    assert [o.id for o in offers.hidden] == [2, 4] and offers.machines_error == ""


def test_search_without_marks_is_unchanged_and_never_sends_machine_filter(mfile):
    seen = []

    class Api(StubApi):
        def search(self, body):
            seen.append(json.dumps(body))
            return super().search(body)

    offers = mk.search(Api([row(1, 10), row(2, 11)]), {})
    assert [o.id for o in offers] == [1, 2] and offers.hidden == [] and not any("machine_id" in s for s in seen)
    assert not any(o.favorite for o in offers)


def test_search_pins_favorites_first_keeping_order(mfile):
    rm.favorite(12, dph=0.9)
    rm.favorite(14, dph=0.9)
    rows = [row(1, 10, 0.1), row(2, 12, 0.5), row(3, 11, 0.2), row(4, 14, 0.7), row(5, 10, 0.3)]
    offers = mk.search(StubApi(rows), {})
    assert [o.id for o in offers] == [2, 4, 1, 3, 5]
    assert [o.favorite for o in offers] == [True, True, False, False, False]
    assert offers[0].to_dict()["favorite"] is True


def test_search_bad_file_gives_all_offers_and_an_error(mfile):
    mfile.parent.mkdir(parents=True)
    mfile.write_text("nope", encoding="utf-8")
    offers = mk.search(StubApi([row(1, 10), row(2, 11)]), {})
    assert [o.id for o in offers] == [1, 2] and offers.machines_error.startswith("The vast.ai machine list")


def test_search_reads_the_file_fresh_each_time(mfile):
    api = StubApi([row(1, 10), row(2, 11)])
    assert len(mk.search(api, {})) == 2
    rm.ignore(10)
    assert [o.id for o in mk.search(api, {})] == [2]
    rm.unignore(10)
    assert len(mk.search(api, {})) == 2


def test_market_search_is_filtered_so_every_caller_is(mfile, tmp_path):
    """Market.search is what the Rent GPUs tab, the send dialog's rent and the command line call."""
    rm.ignore(11)
    m = mk.Market(home=tmp_path / "home", api=StubApi([row(1, 10), row(2, 11)]))
    out = m.search({})
    assert [o.id for o in out] == [1] and [o.id for o in out.hidden] == [2]


def test_cli_search_skips_ignored(mfile, tmp_path, monkeypatch, capsys):
    rm.ignore(11)
    monkeypatch.setattr(mk, "Market", lambda: mk.Market.__new__(mk.Market))

    class FakeMarket:
        def prefs(self):
            return {"filters": mk.default_filters()}

        def search(self, f):
            return mk.search(StubApi([row(1, 10), row(2, 11)]), f)

    monkeypatch.setattr(mk, "Market", FakeMarket)
    assert mk._cli(["search"]) == 0
    assert [o["id"] for o in json.loads(capsys.readouterr().out)] == [1]


def test_market_marking_methods_wrap_errors(mfile, tmp_path):
    m = mk.Market(home=tmp_path / "home", api=StubApi([]))
    assert m.ignore_machine(5, "n", "RTX 4090", 6)["machine_id"] == 5
    assert m.machines()[0][0]["machine_id"] == 5
    assert m.favorite_machine(5, "", "RTX 4090", 6, 0.5)["dph"] == 0.5
    assert m.machines()[0] == [] and m.machines()[1][0]["machine_id"] == 5
    assert m.unfavorite_machine(5) is True and m.unignore_machine(5) is False
    with pytest.raises(mk.MarketError) as e:
        m.ignore_machine(0)
    assert e.value.kind == "machines"
    mfile.write_text("junk", encoding="utf-8")
    with pytest.raises(mk.MarketError, match="was not changed"):
        m.favorite_machine(6)


# ---------------------------------------------------------------- the automatic pick (15%)


def offers_for(prices, favorites=()):
    return [mk.Offer(id=i + 1, machine_id=i + 1, dph_total=p, favorite=(i + 1) in favorites)
            for i, p in enumerate(prices)]


def test_pick_offer_favorite_within_margin_wins():
    cands = offers_for([1.0, 1.10, 1.5], favorites={2})
    assert mk.FAVORITE_PRICE_MARGIN == 0.15
    assert mk.pick_offer(cands).id == 2  # +10%


def test_pick_offer_favorite_over_margin_loses():
    cands = offers_for([1.0, 1.20, 1.5], favorites={2})
    assert mk.pick_offer(cands).id == 1  # +20%


def test_pick_offer_cheapest_of_several_favorites_and_exact_edge():
    cands = offers_for([1.0, 1.15, 1.05, 1.4], favorites={2, 3, 4})
    assert mk.pick_offer(cands).id == 3
    assert mk.pick_offer(offers_for([2.0, 2.3], favorites={2})).id == 2  # exactly +15%


def test_pick_offer_uses_the_apps_own_base_and_empty():
    cands = offers_for([1.0, 1.3, 2.0], favorites={2})
    assert mk.pick_offer(cands, base=cands[2]).id == 2  # base 2.0: a $1.30 favorite is well under 2.3
    assert mk.pick_offer([]) is None


def test_pick_offer_base_zero_favorites_win_only_when_not_dearer():
    assert mk.pick_offer(offers_for([0.0, 0.0], favorites={2})).id == 2
    assert mk.pick_offer(offers_for([0.0, 0.1], favorites={2})).id == 1


# ---------------------------------------------------------------- instances


def test_parse_instance_reads_machine_id():
    inst = mk.parse_instance({"id": 1, "machine_id": 777, "host_id": 8, "actual_status": "running"})
    assert inst["machine_id"] == 777 and inst["host_id"] == 8
    assert mk.parse_instance({"id": 1})["machine_id"] is None
    assert mk.parse_instance({"id": 1, "machine_id": 0})["machine_id"] is None


def test_instances_fall_back_to_the_machine_saved_at_rent_time(mfile, tmp_path):
    class Api:
        def instances_raw(self):
            return [{"id": 1, "actual_status": "running"}, {"id": 2, "machine_id": 33, "actual_status": "running"},
                    {"id": 3, "actual_status": "running"}]

    m = mk.Market(home=tmp_path / "home", api=Api())
    m.home.mkdir(parents=True, exist_ok=True)
    with m.lock:
        m._save({"rentals": [{"id": 1, "machine_id": 55}, {"id": 2, "machine_id": 99}], "intents": []})
    got = {i["id"]: i["machine_id"] for i in m.instances()}
    assert got == {1: 55, 2: 33, 3: None}  # vast.ai's own value first, then the rental record, else none


# ---------------------------------------------------------------- the screen's pure parts


def test_vastui_rows_carry_machine_and_favorite_and_settings_text():
    pytest.importorskip("nicegui")
    from rulzmusic.webui import vastui as v

    o = mk.Offer(id=1, machine_id=12, gpu_name="RTX 4090", dph_total=0.5, favorite=True)
    r = v.offer_row(o)
    assert r["machine_id"] == 12 and r["favorite"] is True
    assert v.offer_row(mk.Offer(id=2))["machine_id"] == 0  # no machine id: no star, no Ignore button
    assert v.machine_gpu_text(mk.Offer(id=1, gpu_name="RTX 4090", num_gpus=2)) == "2x RTX 4090"
    rows = v.machine_rows([{"machine_id": 5, "gpu": "", "note": "", "added": "2026-12-03T14:05:00Z",
                            "app": "llm-suite", "dph": 0.82}])
    assert rows[0]["added"] == "2026-12-03" and rows[0]["app"] == "LLM Suite" and rows[0]["gpu"] == "-"
    assert rows[0]["dph"] != "-"


# ---------------------------------------------------------------- review fixes


def test_stale_lock_is_taken_over_by_rename_not_by_its_own_name(mfile, monkeypatch):
    mfile.parent.mkdir(parents=True)
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("someone-else")
    old = time.time() - rm.LOCK_STALE - 5
    os.utime(lock, (old, old))
    renames, unlinks = [], []
    real_rename, real_unlink = os.rename, Path.unlink
    monkeypatch.setattr(os, "rename", lambda a, b: (renames.append((str(a), str(b))), real_rename(a, b))[1])
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (unlinks.append(self.name), real_unlink(self, *a, **k))[1])
    rm.ignore(3)
    assert len(renames) == 1 and renames[0][0] == str(lock) and ".lock.stale-" in renames[0][1]
    assert unlinks[0].startswith("vast-machines.json.lock.stale-")  # the renamed file goes, not the lock by name
    assert rm.ids()[0] == {3} and not list(mfile.parent.glob("*.lock*"))


def test_failed_stale_rename_means_someone_else_took_it_and_we_retry(mfile, monkeypatch):
    mfile.parent.mkdir(parents=True)
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("x")
    old = time.time() - rm.LOCK_STALE - 5
    os.utime(lock, (old, old))
    real_rename = os.rename
    calls = []

    def rename(a, b):
        calls.append(a)
        lock.unlink()  # the other app won the rename (and deleted its renamed file)
        raise FileNotFoundError(a)

    monkeypatch.setattr(os, "rename", rename)
    rm.ignore(4)
    monkeypatch.setattr(os, "rename", real_rename)
    assert calls and rm.ids()[0] == {4}


def test_release_does_not_delete_a_lock_that_is_not_ours(mfile):
    lock_path = mfile.with_name(mfile.name + ".lock")
    with rm._Lock(mfile) as lk:
        assert lock_path.read_text() == lk.token
        lock_path.write_text("another-apps-token")  # taken over as stale while we worked
    assert lock_path.read_text() == "another-apps-token"
    lock_path.unlink()
    with rm._Lock(mfile):
        pass
    assert not lock_path.exists()


def test_lock_that_cannot_hold_its_token_is_deleted(mfile, monkeypatch):
    def boom(fd, data):
        raise OSError("disk full")

    monkeypatch.setattr(os, "write", boom)
    with pytest.raises(rm.MachinesError):
        rm.ignore(1)
    monkeypatch.undo()
    assert not list(mfile.parent.glob("*.lock*"))


def test_entries_that_are_not_objects_are_skipped_and_kept(mfile):
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1, "ignored": {"123": None, "7": {"added": "x"}, "8": "text"},
                                 "favorites": {"123": {"added": "y"}, "9": [1]}}), encoding="utf-8")
    ids, favs, err = rm.ids()
    assert ids == {7} and set(favs) == {123} and err == ""  # a null "ignored" 123 does not decide against its favorite
    rm.ignore(50)
    d = data(mfile)
    assert d["ignored"]["123"] is None and d["ignored"]["8"] == "text" and d["favorites"]["9"] == [1]
    rm.unfavorite(123)  # a machine being unmarked: only its own entries change
    assert data(mfile)["ignored"]["123"] is None and "123" not in data(mfile)["favorites"]


def test_key_parsing_is_ascii_digits_only_and_all_keys_of_an_id_change(mfile):
    assert rm.machine_id("012") == 12 and rm.machine_id(" 12") is None and rm.machine_id("1_2") is None
    assert rm.machine_id("\u0663") is None  # not an ASCII digit
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1, "ignored": {"12": {"added": "a", "note": "n"}, "012": {"added": "b"},
                                                           " 12": {"added": "c"}}}), encoding="utf-8")
    assert rm.ids()[0] == {12}
    rm.ignore(12, "newer")
    assert sorted(data(mfile)["ignored"]) == [" 12", "12"] and data(mfile)["ignored"]["12"]["note"] == "newer"
    assert rm.unignore(12) is True
    assert list(data(mfile)["ignored"]) == [" 12"]


def test_pick_offer_exactly_plus_15_percent_wins_despite_float_rounding():
    assert 0.10 * 1.15 < 0.115 or True  # (the float product may fall below 0.115)
    assert mk.pick_offer(offers_for([0.10, 0.115], favorites={2})).id == 2
    assert mk.pick_offer(offers_for([0.10, 0.1151], favorites={2})).id == 1
    assert mk.pick_offer(offers_for([0.3, 0.345], favorites={2})).id == 2


def test_stale_lock_that_cannot_be_renamed_gives_up_after_the_wait(mfile, monkeypatch):
    mfile.parent.mkdir(parents=True)
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("someone-else")
    old = time.time() - rm.LOCK_STALE - 5
    os.utime(lock, (old, old))

    def rename(a, b):
        raise PermissionError("sharing violation")

    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(rm, "LOCK_WAIT", 0.3)
    started = time.monotonic()
    with pytest.raises(rm.MachinesError, match="Another app"):
        rm.ignore(3)
    assert time.monotonic() - started < 5
    assert lock.read_text() == "someone-else"


def test_fresh_lock_that_replaced_the_stale_one_before_our_rename_is_put_back(mfile, monkeypatch):
    """We see the lock stale, but before our rename another app takes it over and makes its own fresh lock. Our rename
    then moves that live lock: it must go back under the lock name, and we must wait instead of writing."""
    mfile.parent.mkdir(parents=True)
    mfile.write_text(json.dumps({"version": 1}), encoding="utf-8")
    lock = mfile.with_name(mfile.name + ".lock")
    lock.write_text("dead-app")
    old = time.time() - rm.LOCK_STALE - 5
    os.utime(lock, (old, old))
    real_rename = os.rename
    raced = []

    def rename(a, b):
        if not raced and ".stale-" in str(b):
            raced.append(True)
            os.remove(a)  # another app took the stale lock over first ...
            Path(a).write_text("other-app")  # ... and made its own fresh lock
        return real_rename(a, b)

    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(rm, "LOCK_WAIT", 0.3)
    with pytest.raises(rm.MachinesError, match="Another app"):
        rm.ignore(3)
    assert raced
    assert lock.read_text() == "other-app"
    assert data(mfile) == {"version": 1}
    assert not list(mfile.parent.glob("*.stale-*"))
