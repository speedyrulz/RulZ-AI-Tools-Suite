"""Fleet watches on the music probe scores (RulZ Music Trainer 0.11): metrics_of reads the last probe set's numbers,
a watch on them fires, the instance filter holds, the `metrics` CLI lists them, and the Fleet tab's pure helpers
(labels, watch rows, event rows) are right. Fakes only: no network, no ssh, no GPU."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast", REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rulz_fleet as fleet_module  # noqa: E402
from test_vast_fleet import World  # noqa: E402

PROBE = {"step": 200, "drift": 0.12, "drift_spread": 0.01, "held_out": 0.55, "held_out_spread": 0.02,
         "wer_change": 0.04, "wer_change_spread": 0.0, "pq": 7.5, "pq_spread": 0.1,
         "flagged": [{"probe": "p", "seed": 1, "track": "t"}, {"probe": "q", "seed": 2, "track": "u"}]}

SNAP = {"disk_free_gb": 50.0, "job_running": True, "job": {"step": 5, "avg_loss": 0.3}}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, 1, 2)


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, 1, 2)
    monkeypatch.setattr(fleet_module, "Fleet", lambda **kw: w.fleet)

    def call(*argv):
        code = fleet_module.main(list(argv))
        out = capsys.readouterr()
        return code, (json.loads(out.out) if out.out.strip() else None), out.err

    return w, call


def test_the_probe_metrics_are_the_summarys_numbers():
    assert fleet_module.PROBE_METRICS == ("drift", "held_out", "wer_change", "pq", "flagged")
    assert all(m in fleet_module.METRICS for m in fleet_module.PROBE_METRICS)


def test_metrics_of_reads_the_last_probe_and_counts_the_flags():
    m = fleet_module.metrics_of({**SNAP, "job": {**SNAP["job"], "last_probe": PROBE}})
    assert m["drift"] == 0.12 and m["held_out"] == 0.55 and m["wer_change"] == 0.04 and m["pq"] == 7.5
    assert m["flagged"] == 2 and "drift_spread" not in m
    assert fleet_module.metrics_of({**SNAP, "job": {"last_probe": {"flagged": 3}}})["flagged"] == 3  # a number as is
    assert fleet_module.metrics_of({**SNAP, "job": {"last_probe": {"flagged": []}}})["flagged"] == 0  # none flagged


def test_a_number_the_run_has_not_produced_is_absent_never_zero():
    without = fleet_module.metrics_of(SNAP)
    assert not any(k in without for k in fleet_module.PROBE_METRICS)
    part = fleet_module.metrics_of({**SNAP, "job": {**SNAP["job"], "last_probe": {"drift": 0.2, "pq": None}}})
    assert part["drift"] == 0.2 and "pq" not in part and "held_out" not in part and "flagged" not in part
    assert not any(k in fleet_module.metrics_of({**SNAP, "job": {"last_probe": "nope"}})
                   for k in fleet_module.PROBE_METRICS)


def test_probe_numbers_are_read_only_while_a_run_runs():
    done = {**SNAP, "job_running": False, "job": {"last_probe": PROBE}}
    assert not any(k in fleet_module.metrics_of(done) for k in fleet_module.PROBE_METRICS)


def test_a_watch_on_drift_fires_once_above_the_value(world):
    world.fleet.add_watch("drift", "above", 0.1, note="drifting", by="test")
    machine = world.machines["1"]
    machine.run("a", last_probe={"step": 100, "drift": 0.05})
    world.tick()
    assert world.kinds("watch") == []
    machine.jobs["a"]["last_probe"] = {"step": 200, "drift": 0.2}
    world.tick()
    machine.jobs["a"]["last_probe"] = {"step": 300, "drift": 0.4}
    world.tick()
    fired = world.kinds("watch")
    assert len(fired) == 1
    assert {k: fired[0][k] for k in ("metric", "op", "value", "actual", "instance", "job", "note")} == {
        "metric": "drift", "op": "above", "value": 0.1, "actual": 0.2, "instance": 1, "job": "a",
        "note": "drifting"}
    assert world.fleet.overview()["watches"][0]["fired"] == 1


def test_a_watch_does_not_fire_on_a_probe_number_that_is_not_there(world):
    world.fleet.add_watch("pq", "below", 5.0)
    world.machines["1"].run("a")  # no probe yet: absent, not 0 (0 would be below 5)
    world.tick()
    assert world.kinds("watch") == []
    world.machines["1"].jobs["a"]["last_probe"] = {"pq": 4.0}
    world.tick()
    assert [e["metric"] for e in world.kinds("watch")] == ["pq"]


def test_a_flagged_watch_counts_the_hits(world):
    world.fleet.add_watch("flagged", "above", 0)
    world.machines["1"].run("a", last_probe={"drift": 0.0, "flagged": []})
    world.tick()
    assert world.kinds("watch") == []
    world.machines["1"].jobs["a"]["last_probe"] = PROBE
    world.tick()
    assert world.kinds("watch")[0]["actual"] == 2


def test_the_instance_filter_keeps_a_watch_to_its_instance(world):
    world.fleet.add_watch("held_out", "below", 0.6, instance=2)
    for iid, name in (("1", "a"), ("2", "b")):
        world.machines[iid].run(name, last_probe={"held_out": 0.5})
    world.tick()
    assert [(e["instance"], e["job"]) for e in world.kinds("watch")] == [(2, "b")]
    shown = world.fleet.overview()["watches"][0]
    assert shown["instance"] == 2 and "seen" not in shown


def test_the_cli_lists_the_probe_numbers_and_shows_them_for_a_running_run(cli):
    world, call = cli
    code, watch, _ = call("watch", "add", "wer_change", "above", "0.03", "--instance", "1")
    assert code == 0 and watch["metric"] == "wer_change" and watch["instance"] == 1
    world.machines["1"].run("a", last_probe=PROBE)
    world.tick()
    code, out, _ = call("metrics")
    assert code == 0
    assert out["metrics"]["last probe"] == ["drift", "held_out", "wer_change", "pq", "flagged"]
    assert out["now"]["1"]["drift"] == 0.12 and out["now"]["1"]["flagged"] == 2
    assert "drift" not in out["now"]["2"]
    assert call("events", "--kind", "watch")[1][0]["metric"] == "wer_change"


# ---------------------------------------------------------------- the Fleet tab's helpers


@pytest.fixture(scope="module")
def page():
    pytest.importorskip("nicegui")
    from rulzmusic.webui import fleet_page as fp

    return fp


def test_every_metric_has_a_plain_label_in_a_group(page):
    options = page.watch_metric_options(fleet_module.METRICS)
    assert list(options) == [m for group in page.WATCH_GROUPS.values() for m in group]
    assert set(options) == set(fleet_module.METRICS)
    assert options["drift"] == "Last probe: Style drift" and options["pq"] == "Last probe: Audio quality (PQ)"
    assert options["avg_loss"] == "Run: Average loss" and options["disk_free_gb"] == "Machine: Free disk (GB)"
    assert page.watch_metric_options(["loss", "mystery"]) == {"loss": "Run: Loss", "mystery": "Other: mystery"}
    assert page.watch_metric_label("flagged") == "Memorization flags" and page.watch_metric_label("x") == "x"


def test_a_watch_row_is_plain_text(page):
    watch = {"id": "ab", "metric": "wer_change", "op": "below", "value": 0.05, "job": "a*", "instance": 2,
             "repeat": True, "note": "lyrics", "fired": 3}
    assert page.watch_row(watch, {2: "spare"}) == {
        "number": "Lyric WER change", "direction": "goes below", "value": "0.05", "job": "a*", "instance": "spare",
        "note": "lyrics", "repeat": "fires every time", "fired": "fired 3x"}
    bare = page.watch_row({"id": "c", "metric": "drift", "op": "above", "value": 1})
    assert bare["job"] == "any job" and bare["instance"] == "any instance" and bare["fired"] == "has not fired"
    assert bare["repeat"] == "fires once per run"


def test_an_event_row_reads_a_watch_event_and_others(page):
    event = {"seq": 4, "time": 1_000_000.0, "kind": "watch", "metric": "drift", "op": "above", "value": 0.1,
             "actual": 0.2, "instance": 1, "job": "a", "step": 200.0, "note": "drifting"}
    row = page.watch_event_row(event, {1: "box"})
    assert row["text"] == "Style drift went above 0.1 (now 0.2) at step 200.0. drifting"
    assert (row["kind"], row["run"], row["instance"], row["bad"]) == ("watch", "a", "box", True)
    other = page.watch_event_row({"kind": "run_done", "instance": 3, "job": "b", "time": 1.0})
    assert other["kind"] == "run done" and other["instance"] == "3" and other["bad"] is False and other["text"] == ""
    assert page.watch_event_row({"kind": "run_failed", "error": "OOM"})["text"] == "OOM"


def test_the_looking_note_shows_only_when_nobody_looks(page):
    assert page.watches_looking_note({"looking": True}) == ""
    assert "only fire while something looks at the fleet" in page.watches_looking_note({"looking": False})
    assert page.watches_looking_note({})
