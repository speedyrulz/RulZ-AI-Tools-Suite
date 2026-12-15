"""The WebUI's Steps / Time switch (4.10.0): the pure helpers that remap chart series with a run's training clock, pick
the clock a line uses (plain run, race configuration, winner), leave out what has none, and word the notes."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import trainclock as TC  # noqa: E402


def clock(steps=10, dt=2.0, start=0, **flags):
    """A usable clock: step k at k * dt seconds, rows every step from `start`."""
    d = {"v": 1, "rows": [[s, round((s - start) * dt, 3), round((s - start) * dt * 1.5, 1)]
                          for s in range(start, start + steps + 1)], "every": 1, "partial": False, "shared": False}
    d.update(flags)
    return d


def test_pick_clock_plain_race_winner_and_unusable():
    plain = {"clock": clock()}
    assert webui.pick_clock(plain) is plain["clock"]
    assert webui.pick_clock(plain, "lora16") is None  # a plain run has no named groups
    race = {"clock_racers": {"a": clock(dt=1.0), "b": clock(dt=3.0)}, "clock_of": "b"}
    assert webui.pick_clock(race, "a")["rows"][1][1] == 1.0
    assert webui.pick_clock(race, "b")["rows"][1][1] == 3.0
    assert webui.pick_clock(race)["rows"][1][1] == 3.0  # the run's own lines: the one training now
    assert webui.pick_clock(race, "winner")["rows"][1][1] == 3.0  # the winner group: the survivor's
    assert webui.pick_clock(race, "nope") is None
    assert webui.pick_clock({"clock_racers": {"a": clock()}}) is None  # no clock_of
    assert webui.pick_clock({"clock": clock(partial=True)}) is None  # resumed from an older state
    assert webui.pick_clock({"clock": {"v": 1, "rows": [[0, 0.0, 0.0]]}}) is None  # one row: not yet usable
    assert webui.pick_clock({}) is None
    both = {"clock": clock(dt=9.0), "clock_racers": {"a": clock(dt=1.0)}, "clock_of": "a"}
    assert webui.pick_clock(both)["rows"][1][1] == 1.0  # a race's clocks win


def test_remap_series_moves_points_marks_and_reference_lines():
    c = clock(10, 2.0)
    series = [{"name": "raw", "data": [[1, 5.0], [4, None], [11, 3.0]]},
              {"name": "held-out", "data": [[2, 50.0], [8, 60.0]],
               "markPoint": {"symbol": "pin", "data": [{"coord": [8, 60.0]}]}},
              {"name": "clip limit", "data": [[1, 1.0], [11, 1.0]]},
              {"name": "off", "data": [[20, 1.0]], "markPoint": {"data": [{"coord": [20, 1.0]}]}}]
    out = webui.remap_series(series, c, flat=("clip limit",))
    assert out[0]["data"] == [[2.0, 5.0, 1], [8.0, None, 4]]  # step 11 is past the rows: dropped, never extrapolated
    assert out[1]["data"] == [[4.0, 50.0, 2], [16.0, 60.0, 8]]
    assert out[1]["markPoint"]["data"] == [{"coord": [16.0, 60.0]}]
    assert out[3]["data"] == [] and "markPoint" not in out[3]
    # the reference line's end at step 11 has no time, so it spans the drawn lines' x range
    assert out[2]["data"] == [[2.0, 1.0, None], [16.0, 1.0, None]]
    assert series[0]["data"][0] == [1, 5.0]  # the input is untouched
    both = webui.remap_series([{"name": "clip limit", "data": [[2, 1.0], [8, 1.0]]},
                               {"name": "raw", "data": [[1, 1.0]]}], c, flat=("clip limit",))
    assert both[0]["data"] == [[4.0, 1.0, 2], [16.0, 1.0, 8]]  # both ends through the clock
    assert webui.remap_series(series, None, flat=("clip limit",))[0]["data"] == []  # no clock: nothing


def test_remap_flat_without_anything_to_span():
    assert webui.remap_flat([[1, 2.0], [5, 2.0]], None, []) == []
    assert webui.remap_flat([], clock(), [[[1.0, 1.0]]]) == []


def test_apply_x_mode_swaps_axis_and_tooltip_in_place():
    chart = SimpleNamespace(options=webui.chart_options(webui._axis("step", min="dataMin"), webui._axis("y"), [], []))
    assert chart.options["xAxis"]["nameLocation"] == "middle"
    webui.apply_x_mode(chart, "step")
    assert ":formatter" not in chart.options["tooltip"] and ":formatter" not in chart.options["xAxis"]["axisLabel"]
    webui.apply_x_mode(chart, "time")
    assert chart.options["xAxis"]["name"] == "time"
    assert chart.options["xAxis"]["axisLabel"][":formatter"] == webui.TIME_AXIS_LABEL
    assert chart.options["tooltip"][":formatter"] == webui.TIME_TOOLTIP
    assert chart.options["xAxis"]["axisLabel"]["color"] == "#A1A1AA"  # the look's colours stay
    webui.apply_x_mode(chart, "step")  # ECharts merges: a formatter is switched off with null, not removed
    assert chart.options["xAxis"]["name"] == "step"
    assert chart.options["xAxis"]["axisLabel"][":formatter"] == "null" and chart.options["tooltip"][":formatter"] == "null"
    hist = SimpleNamespace(options=webui.chart_options(webui._axis("step", min="dataMin"), webui._axis("y"), [], []))
    webui.apply_x_mode(hist, "step", history=True)
    assert hist.options["tooltip"][":formatter"] == webui.HISTORY_TOOLTIP
    webui.apply_x_mode(hist, "time", history=True)
    assert hist.options["tooltip"][":formatter"] == webui.HISTORY_TIME_TOOLTIP
    webui.apply_x_mode(hist, "step", history=True)
    assert hist.options["tooltip"][":formatter"] == webui.HISTORY_TOOLTIP
    ids = SimpleNamespace(options=webui.chart_options(webui._axis("step", min="dataMin"), webui._axis("y"), [], []))
    webui.apply_x_mode(ids, "time", ids=True)
    assert ids.options["tooltip"][":formatter"] == webui.HISTORY_TIME_TOOLTIP


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_formatters_run(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(
        f"const axis = {webui.TIME_AXIS_LABEL}; const tip = {webui.TIME_TOOLTIP}; const htip = {webui.HISTORY_TIME_TOOLTIP};\n"
        "const out = [45, 720, 750, 3900, 7200].map(axis);\n"
        "const p = (v, id) => ({value: v, axisValue: v[0], marker: '*', seriesName: id, seriesId: id});\n"
        "out.push(tip([p([3900, 0.12345678, 12400], 'loss'), p([3890, 2, 12300], 'raw')]));\n"
        "out.push(htip(p([60, 61.234, 5], 'run A · face')));\n"
        "out.push(tip([]));\n"
        "console.log(JSON.stringify(out));\n", encoding="utf-8")
    got = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert got[:5] == ["45s", "12m", "12m 30s", "1h 05m", "2h 00m"]
    assert got[5].startswith("1h 05m · step 12,400<br>")
    assert "loss <b>0.12346</b>" in got[5] and "raw <b>2</b> (step 12,300)" in got[5]
    assert got[6] == "1m · step 5<br>*run A · face <b>61.2%</b>"
    assert got[7] == ""


def rec(rid, name, **kw):
    return {"id": rid, "label": name, "job": name, "started": 0, **kw}


def test_history_series_plain_run_by_its_clock_and_leaves_out_runs_without_one():
    ok = rec("1", "ok", clock=clock(), probes={"face": [[2, 50.0], [4, 60.0], [99, 1.0]], "body": [], "combined": []},
             identity={"face": [[2, 40.0]]})
    old = rec("2", "old", probes={"face": [[2, 55.0]]})
    resumed = rec("3", "resumed", clock=clock(partial=True), probes={"face": [[2, 55.0]]})
    left = {}
    series = webui.history_series([ok, old, resumed], "probes", ["face", "body"], "time", left)
    assert [s["id"] for s in series] == ["ok · face"]
    assert series[0]["data"] == [[4.0, 50.0, 2], [8.0, 60.0, 4]]  # step 99 is past the clock
    assert left == {"no_clock": ["old", "resumed"]}
    again = webui.history_series([ok], "identity", ["face"], "time")
    assert again[0]["data"] == [[4.0, 40.0, 2]]
    steps = webui.history_series([ok, old], "probes", ["face"])  # Steps mode: as it was
    assert steps[0]["data"] == [[2, 50.0], [4, 60.0], [99, 1.0]] and len(steps) == 2


def test_history_series_race_groups_use_their_own_clock_winner_the_survivors():
    probes = {"face": [], "racers": {"a": {"face": [[2, 10.0]]}, "b": {"face": [[2, 20.0]]},
                                     "winner": {"face": [[2, 30.0]]}}}
    r = rec("1", "race", probes=probes, identity={"face": [[2, 40.0]]},
            clock_racers={"a": clock(dt=1.0), "b": clock(dt=3.0)}, clock_of="b")
    left = {}
    series = {s["id"]: s["data"] for s in webui.history_series([r], "probes", ["face"], "time", left)}
    assert series == {"race a · face": [[2.0, 10.0, 2]], "race b · face": [[6.0, 20.0, 2]],
                      "race winner · face": [[6.0, 30.0, 2]]}
    assert left == {}
    # the identity chart of a race has no configuration to draw by: left out and named
    left = {}
    assert webui.history_series([r], "identity", ["face"], "time", left) == []
    assert left == {"race_identity": ["race"]}
    # a configuration with no clock of its own is left out, the others stay
    r2 = {**r, "clock_racers": {"a": clock(dt=1.0)}}
    left = {}
    got = [s["id"] for s in webui.history_series([r2], "probes", ["face"], "time", left)]
    assert got == ["race a · face"] and left == {"no_clock": ["race b", "race winner"]}
    # a race record whose probes were never split by configuration cannot be drawn by time
    unsplit = rec("2", "unsplit", probes={"face": [[2, 10.0]]}, clock_racers={"a": clock()}, clock_of="a")
    left = {}
    assert webui.history_series([unsplit], "probes", ["face"], "time", left) == []
    assert left == {"race_unsplit": ["unsplit"]}  # its own sentence: it does have clocks


def sweeps(region="subject"):
    return [{"step": 2, "train": {region: 0.5}, "held": {region: 0.25}},
            {"step": 6, "train": {region: 0.75}, "held": {region: 0.5}}]


def test_history_sweep_lines_time_mode():
    ok = rec("1", "ok", clock=clock(), sweeps=sweeps())
    race = rec("2", "race", clock_racers={"a": clock()}, clock_of="a", sweeps=sweeps())
    none = rec("3", "none", sweeps=sweeps())
    left = {}
    lines = webui.history_sweep_lines([ok, race, none], "subject", mode="time", left=left)
    assert [(s["id"], s["data"]) for s in lines] == [("ok · training", [[4.0, 50.0, 2], [12.0, 75.0, 6]]),
                                                     ("ok · held-out", [[4.0, 25.0, 2], [12.0, 50.0, 6]])]
    assert left == {"race_sweeps": ["race"], "no_clock": ["none"]}
    assert webui.history_sweep_lines([ok], "subject", shown=("held",), mode="time")[0]["id"] == "ok · held-out"
    steps = webui.history_sweep_lines([ok], "subject")
    assert steps[0]["data"] == [[2, 50.0], [6, 75.0]]  # Steps mode: as it was


def probe(step, **kw):
    return {"step": step, "face_norm_ema": 50.0 + step, "body_norm_ema": 40.0, "combined_ema": 45.0,
            "face_norm": 49.0, "body_norm": 39.0, **kw}


def test_probe_chart_series_time_mode_plain_and_race():
    probes = [probe(2), probe(4)]
    st = {"clock": clock()}
    series, legend = webui.probe_chart_series(probes, [], src=st)
    by = {s["name"]: s["data"] for s in series}
    assert by["face"] == [[4.0, 52.0, 2], [8.0, 54.0, 4]]
    assert by["face (probe)"] == [[4.0, 49.0, 2], [8.0, 49.0, 4]]
    left = {}
    series, _ = webui.probe_chart_series(probes, [], src={}, left=left)
    assert all(s["data"] == [] for s in series) and left == {"no_clock": ["this run"]}
    assert webui.probe_chart_series(probes, [])[0][0]["data"] == [[2, 52.0], [4, 54.0]]  # Steps mode: as it was
    # a race: a configuration's lines by its clock, the winner's probes (no racer in their image names) by the survivor's
    img = lambda n, step: [f"out/{n}_step{step:06d}_face_0.png"]  # noqa: E731
    rprobes = [probe(2, images=img("a", 2)), probe(2, images=img("b", 2)), probe(3)]
    rst = {"clock_racers": {"a": clock(dt=1.0), "b": clock(dt=3.0)}, "clock_of": "b"}
    series, legend = webui.probe_chart_series(rprobes, ["a", "b"], ("face",), src=rst)
    by = {s["name"]: s["data"] for s in series}
    assert by == {"a face": [[2.0, 52.0, 2]], "b face": [[6.0, 52.0, 2]], "winner face": [[9.0, 53.0, 3]]}
    assert legend == ["a face", "b face", "winner face"]


def test_race_sweep_gap_series_by_each_configurations_clock():
    cfg = lambda i, name: {"index": i, "config": name, "history": sweeps()}  # noqa: E731
    configs = [cfg(0, "a"), cfg(1, "b"), cfg(2, "c")]
    st = {"clock_racers": {"a": clock(dt=1.0), "b": clock(dt=3.0)}, "clock_of": "a"}
    left = {}
    series, legend = webui.race_sweep_gap_series(configs, src=st, left=left)
    assert {s["name"]: s["data"] for s in series} == {"a": [[2.0, 25.0, 2], [6.0, 25.0, 6]],
                                                       "b": [[6.0, 25.0, 2], [18.0, 25.0, 6]]}
    assert legend == ["a", "b"] and left == {"no_clock": ["c"]}
    assert webui.race_sweep_gap_series(configs)[0][0]["data"] == [[2, 25.0], [6, 25.0]]  # Steps mode
    left = {}
    series, legend = webui.race_sweep_held_series(configs, src=st, left=left)
    assert legend == ["a", "b"] and left == {"no_clock": ["c"]}
    assert [[p[0] for p in s["data"]] for s in series] == [[2.0, 6.0], [6.0, 18.0]]


def test_time_notes():
    plain = {"label": "ok", "clock": clock()}
    assert webui.time_notes([{}], [plain]) == ""
    text = webui.time_notes([{"no_clock": ["old", "x"]}, {"no_clock": ["old"], "race_identity": ["r"],
                                                          "race_sweeps": ["r"]}], [plain])
    lines = text.split("\n")
    assert lines[0] == webui.NO_CLOCK_NOTE + "old, x"
    assert "Identity similarity of a race" in lines[1] and lines[1].endswith(": r")
    assert "Region sweeps of a race" in lines[2] and len(lines) == 3
    both = webui.time_notes([{"race_unsplit": ["u"], "race_numbering": ["this race"]}], [plain])
    assert "not split by configuration" in both and "Loss and gradient norm of this race" in both
    relay = {"label": "rl", "config": {"race": True, "race_follow": True}, "clock_racers": {"a": clock()}}
    par = {"label": "pl", "config": {"race": True, "race_parallel": True}, "clock_racers": {"a": clock()}}
    shared = {"label": "sh", "clock_racers": {"a": clock(shared=True)}}
    turns = {"label": "tn", "config": {"race": True}, "clock_racers": {"a": clock()}}
    text = webui.time_notes([{}], [relay, par, shared, turns, plain])
    assert "Relay race (rl)" in text and "includes the turns of the leader" in text
    assert "Parallel race (pl, sh)" in text and "cannot be compared" in text
    assert "tn" not in text
    assert [webui.race_kind(x) for x in (plain, relay, par, shared, turns)] == ["", "relay", "parallel", "parallel", "turns"]
    assert webui.race_kind({"config": {"race": True}}) == "turns"


def test_fleet_run_clock_prefers_the_downloaded_status_then_the_record(tmp_path):
    rec_clock = clock(dt=5.0)
    record = {"clock": rec_clock, "clock_racers": None, "clock_of": None}
    assert webui.fleet_run_clock(None, record) == record
    assert webui.fleet_run_clock(tmp_path, record)["clock"] is rec_clock  # no status.json
    (tmp_path / "status.json").write_text(json.dumps({"step": 3}), encoding="utf-8")
    assert webui.fleet_run_clock(tmp_path, record)["clock"]["rows"][1][1] == 5.0  # a status without a clock
    (tmp_path / "status.json").write_text(json.dumps({"clock": clock(dt=2.0)}), encoding="utf-8")
    assert webui.fleet_run_clock(tmp_path, record)["clock"]["rows"][1][1] == 2.0
    (tmp_path / "status.json").write_text(json.dumps({"clock_racers": {"a": clock()}, "clock_of": "a"}),
                                          encoding="utf-8")
    got = webui.fleet_run_clock(tmp_path, record)
    assert got["clock"] is None and got["clock_of"] == "a" and list(got["clock_racers"]) == ["a"]
    (tmp_path / "status.json").write_text("{not json", encoding="utf-8")
    assert webui.fleet_run_clock(tmp_path, record)["clock"] is rec_clock
    assert webui.fleet_run_clock(tmp_path / "missing", {}) == {"clock": None, "clock_racers": None, "clock_of": None}


def test_fleet_compare_runs_carry_the_clock(tmp_path):
    folder = tmp_path / "run1"
    folder.mkdir()
    (folder / "status.json").write_text(json.dumps({"clock": clock(dt=2.0), "probes": []}), encoding="utf-8")
    recs = [{"key": "a/1", "job": "j", "instance": 1, "folder": str(folder), "clock": clock(dt=9.0),
             "losses": [[1, 0.5], [2, 0.4]]},
            {"key": "b/2", "job": "j", "instance": 2, "clock": clock(dt=4.0), "losses": [[1, 0.5], [2, 0.4]]},
            {"key": "c/3", "job": "j", "instance": 3, "losses": []}]
    runs = webui.fleet_compare_runs(recs)
    assert [webui.pick_clock(r)["rows"][1][1] if webui.pick_clock(r) else None for r in runs] == [2.0, 4.0, None]
    assert all(k in runs[0] for k in ("clock", "clock_racers", "clock_of"))
    left = {}
    series = webui.history_series(runs, "probes", ["face"], "time", left)
    assert series == [] and left == {}  # no probe lines at all: nothing to leave out


def test_time_axis_ticks_at_whole_time_units():
    def chart(name, xs):
        return SimpleNamespace(options={"xAxis": {"name": name, "interval": None},
                                        "series": [{"data": [[x, 1, 0] for x in xs]}]})

    c = chart("time", [0, 1650, 5100])  # 1h 25m: 15-minute ticks
    webui.fit_time_axis(c)
    assert c.options["xAxis"]["interval"] == 900
    c = chart("time", [0, 40])
    webui.fit_time_axis(c)
    assert c.options["xAxis"]["interval"] == 10
    c.options["xAxis"]["name"] = "step"  # back to Steps: automatic again
    webui.fit_time_axis(c)
    assert c.options["xAxis"]["interval"] is None
    empty = chart("time", [])
    webui.fit_time_axis(empty)
    assert empty.options["xAxis"]["interval"] is None


def test_a_clock_that_is_only_pending_is_not_a_missing_clock():
    first = {"v": 1, "rows": [[0, 0.0, 0.0]], "every": 1, "partial": False, "shared": False}
    st = {"clock": first}
    assert webui.clock_pending(st) and webui.pick_clock(st) is None
    left = {}
    series, _ = webui.probe_chart_series([probe(0)], [], src=st, left=left)  # the step-0 probe
    assert all(s["data"] == [] for s in series) and left == {}
    assert not webui.clock_pending({"clock": {**first, "rows": [[0.5, 0.0, 0.0]]}})  # a fractional step: malformed
    assert not webui.clock_pending({}) and not webui.clock_pending({"clock": {**first, "partial": True}})
    assert not webui.clock_pending({"clock": {"rows": [["x", 1, 2]]}}) and not webui.clock_pending({"clock": clock()})
    left = {}
    webui.probe_chart_series([probe(0)], [], src={"clock": {**first, "partial": True}}, left=left)
    assert left == {"no_clock": ["this run"]}
    left = {}
    webui.probe_chart_series([probe(0)], [], src={}, left=left)
    assert left == {"no_clock": ["this run"]}
    # the same for a race configuration, the region sweep gap, a record's lines and a Fleet loss
    rst = {"clock_racers": {"a": first}, "clock_of": "a"}
    configs = [{"index": 0, "config": "a", "history": sweeps()}]
    left = {}
    assert webui.race_sweep_gap_series(configs, src=rst, left=left)[0] == [] and left == {}
    left = {}
    webui.history_series([rec("1", "new", clock=first, probes={"face": [[0, 5.0]]})], "probes", ["face"], "time", left)
    webui.history_sweep_lines([rec("1", "new", clock=first, sweeps=sweeps())], "subject", mode="time", left=left)
    assert left == {}


def test_fleet_race_run_probes_are_split_by_configuration(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    probes = [{"step": 2, "face_norm_ema": 50.0, "combined_ema": 45.0, "images": ["out/a_step000002_face_0.png"]},
              {"step": 2, "face_norm_ema": 60.0, "combined_ema": 55.0, "images": ["out/b_step000002_face_0.png"]}]
    status = {"race": {"names": ["a", "b"]}, "probes": probes,
              "clock_racers": {"a": clock(dt=1.0), "b": clock(dt=3.0)}, "clock_of": "b"}
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    recs = [{"key": "k/1", "job": "j", "instance": 1, "folder": str(folder)}]
    run = webui.fleet_compare_runs(recs)[0]
    assert set(run["probes"]["racers"]) == {"a", "b"} and run["probe_raw"]["names"] == ["a", "b"]
    left = {}
    got = {s["id"]: s["data"] for s in webui.history_series([run], "probes", ["face"], "time", left)}
    assert got == {"j · instance 1 a · face": [[2.0, 50.0, 2]], "j · instance 1 b · face": [[6.0, 60.0, 2]]}
    assert left == {}
    # a record without a downloaded status keeps today's unsplit probes
    plain = webui.fleet_compare_runs([{"key": "k/2", "job": "j", "instance": 2, "probes": probes}])[0]
    assert "racers" not in plain["probes"]
