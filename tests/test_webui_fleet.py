"""The WebUI's Fleet tab: how it words an instance's card, an event and a past run, and its small chart."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))  # rulz_fleet and rulz_remote, also when this file runs alone
pytest.importorskip("nicegui")
pytest.importorskip("psutil")

import webui  # noqa: E402


def test_a_cards_run_line_says_progress_loss_time_left_and_cost():
    inst = {"job": {"job": "a", "running": True, "step": 1240, "total": 2000, "avg_loss": 0.2075, "eta": 640.0},
            "metrics": {"cost": 0.281}}
    assert webui.fleet_job_line(inst) == "step 1,240 / 2,000 · loss 0.2075 · 11 min left · $0.28 so far"
    ended = {"job": {"job": "a", "running": False, "step": 2000, "total": 2000, "done": True}}
    assert webui.fleet_job_line(ended) == "step 2,000 / 2,000 · finished"
    assert webui.fleet_job_line({"job": {"running": False, "step": 5, "total": 9, "error": "x"}}).endswith("failed")
    assert webui.fleet_job_line({"job": {"running": False, "step": 5, "total": 9}}).endswith("ended early")
    assert webui.fleet_job_line({}) == ""


def test_the_last_probe_reads_as_one_line():
    probe = {"step": 1200, "face_ema": 73.61, "body_ema": 48.2, "combined_ema": 47.0, "best": 50.0, "best_step": 1000}
    assert webui.fleet_probe_text(probe) == "step 1,200: face 73.6 · body 48.2 · combined 47.0 · best 50.0 at 1,000"
    assert webui.fleet_probe_text({"face_ema": 60.0}) == "face 60.0"
    assert webui.fleet_probe_text(None) == ""


def test_the_machine_line_names_disk_gpu_and_the_looks_age():
    inst = {"disk_free_gb": 80.2, "disk_total_gb": 200.0, "age": 12,
            "gpus": [{"utilization": 97, "temperature": 60, "memory_used_mb": 9216, "memory_total_mb": 32768}]}
    assert webui.fleet_machine_line(inst) == "disk 80 GB free of 200 · GPU 97% · 60°C · 9.0 / 32 GB · seen 12 s ago"
    assert webui.fleet_machine_line({"age": 600}) == "seen 10 min ago"
    # a reading that the machine does not give is left out, not shown as 0
    some = {"name": "RTX 3090", "temperature": 0, "memory_used_mb": 9216, "memory_total_mb": 24576}
    assert webui.fleet_machine_line({"gpus": [some]}) == "GPU 0°C · 9.0 / 24 GB"
    assert webui.fleet_machine_line({"gpus": [{"name": "RTX 3090", "memory_total_mb": 24576}]}) == "GPU RTX 3090"
    assert webui.lt_remote_gpus([{"name": "RTX 5090", "memory_total_mb": 32607}, {"name": "RTX 3090"}, None]) == [
        ("cuda:0", "GPU 0: RTX 5090, 32 GB"), ("cuda:1", "GPU 1: RTX 3090")]


def test_every_kind_of_event_reads_as_a_sentence():
    import rulz_fleet

    base = {"instance": 7, "job": "a", "error": "boom", "status": "exited", "step": 40}
    for kind in rulz_fleet.EVENT_KINDS:
        if kind != "watch":
            text = webui.fleet_event_text(dict(base, kind=kind))
            assert text and text != kind and "None" not in text, kind
    watch = {"kind": "watch", "metric": "avg_loss", "op": "above", "value": 0.5, "actual": 0.71, "instance": 7,
             "job": "a", "step": 120.0, "note": "diverging?"}
    assert webui.fleet_event_text(watch) == \
        "avg_loss went above 0.5: now 0.71 (a on instance 7, step 120) · diverging?"
    machine = {"kind": "watch", "metric": "disk_free_gb", "op": "below", "value": 15.0, "actual": 4.0, "instance": 7}
    assert webui.fleet_event_text(machine) == "disk_free_gb went below 15: now 4 (instance 7)"
    assert webui.fleet_event_text({"kind": "run_done", "job": "a", "instance": 7, "best": 55.52}) == \
        "a finished on instance 7, best likeness 55.5"


def test_past_runs_become_table_rows():
    rows = webui.fleet_run_rows([
        {"key": "7-a-1", "job": "a", "state": "done", "instance": 7, "gpu": "RTX 5090", "step": 2000, "total": 2000,
         "avg_loss": 0.2075, "best": 49.96, "elapsed": 1740.0, "cost": 0.4444, "ended": 1_000_000.0, "group": "r",
         "downloaded": ["logs", "probes"]},
        {"key": "7-b", "job": "b", "state": "running", "instance": 7}])
    assert rows[0] == dict(rows[0], job="a", state="done", where="7 · RTX 5090", steps="2,000 / 2,000", loss="0.2075",
                           best=50.0, time="29 min", cost="$0.44", group="r", files="logs, probes")
    assert rows[0]["ended"].startswith("1970-01-1")
    assert rows[1]["best"] is None and rows[1]["steps"] == "0 / 0" and rows[1]["cost"] == ""
    assert {c["field"] for c in webui.FLEET_RUN_COLUMNS} <= set(rows[0])


def test_the_download_dialog_ticks_the_kinds_a_run_has_rules_for():
    import rulz_fleet

    order = list(rulz_fleet.DOWNLOAD_KINDS)
    rules = {"logs": "during", "probes": "during", "samples": "end", "maps": "off", "best": "end", "loras": "off"}
    assert webui.fleet_download_defaults(order, rules) == ["logs", "probes", "samples", "best"]
    assert webui.fleet_download_defaults(order, rules, {"loras": "end", "logs": "off"}) == \
        ["probes", "samples", "best", "loras"]
    assert webui.fleet_download_defaults(order, {k: "off" for k in order}) == ["logs", "best"]
    assert webui.fleet_download_defaults(order, {k: "off" for k in order}, {"maps": "end"}) == ["maps"]


def test_a_card_downloads_its_running_run_or_else_its_newest():
    runs = [{"key": "7-new", "instance": 7, "state": "done"}, {"key": "7-live", "instance": 7, "state": "running"},
            {"key": "8-old", "instance": 8, "state": "error"}]
    assert webui.fleet_card_run(runs, 7)["key"] == "7-live"
    assert webui.fleet_card_run(runs[:1] + runs[2:], 7)["key"] == "7-new"
    assert webui.fleet_card_run(runs, "8")["key"] == "8-old"
    assert webui.fleet_card_run(runs, 9) is None


def test_the_small_chart_has_the_loss_and_the_likeness_on_its_own_axis():
    options = webui.fleet_spark({"losses": [[10, 0.5], [20, 0.4]],
                                 "probes": [{"step": 10, "combined_ema": 30.0}, {"step": 20, "combined": 35.0},
                                            {"step": 30}]})
    loss, likeness = options["series"]
    assert loss["data"] == [[10, 0.5], [20, 0.4]] and likeness["data"] == [[10, 30.0], [20, 35.0]]
    assert likeness["yAxisIndex"] == 1 and len(options["yAxis"]) == 2
    assert webui.fleet_spark(None)["series"][0]["data"] == []


def test_the_fleet_is_one_object_for_the_whole_webui(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "_FLEET", None)
    import rulz_remote

    monkeypatch.setattr(rulz_remote, "STATE", tmp_path)
    first = webui.fleet()
    assert webui.fleet() is first and first.home == tmp_path / "fleet"


def test_the_cards_version_line_says_what_runs_and_what_is_newer():
    trainer = {"version": "3.16.0", "commit": "1a2b3c4d5e"}
    assert webui.fleet_version_line({"trainer": trainer}) == "RulZ AI Trainer 3.16.0 (1a2b3c4d5e)"
    assert webui.fleet_version_line({"trainer": trainer, "newer": {"version": "3.17.0", "behind": 4}}) == \
        "RulZ AI Trainer 3.16.0 (1a2b3c4d5e) · 3.17.0 is out"
    assert webui.fleet_version_line({"trainer": trainer, "newer": {"version": "3.16.0", "behind": 1}}).endswith(
        "· 1 newer commit")
    assert webui.fleet_version_line({"trainer": trainer, "update": {"state": "running"}}).endswith("updating now")
    assert webui.fleet_version_line({"trainer": trainer, "update": {"state": "failed"}}).endswith("last update failed")
    assert webui.fleet_version_line({}) == ""


def test_the_update_dialog_says_versions_changes_and_whether_it_can_go():
    plan = {"checkout": True, "branch": "app/rulz-trainer", "current": {"version": "3.16.0", "commit": "aaa"},
            "latest": {"version": "3.17.0", "commit": "bbb"}, "behind": 3, "ahead": 0, "up_to_date": False,
            "changed": ["webui.py"], "changed_count": 1, "installs": True, "job_running": False}
    lines, can = webui.fleet_update_plan_text(plan)
    texts = [t for _, t in lines]
    assert can and texts[0] == "Installed: RulZ AI Trainer 3.16.0 (aaa)" and "3.17.0 (bbb)" in texts[1]
    assert "3 newer commits on the branch." in texts and any("requirements changed" in t for t in texts)
    assert ("warning", "1 file was changed on the instance (by rulz_remote.py sync?): webui.py. The update replaces "
                       "it with the newest release's.") in lines
    lines, can = webui.fleet_update_plan_text(dict(plan, job_running=True, job="a"))
    assert not can and lines[-1][0] == "warning" and lines[-1][1].startswith("a is running there")
    lines, can = webui.fleet_update_plan_text(dict(plan, up_to_date=True, changed=[], changed_count=0, behind=0))
    assert not can and "It already runs the newest RulZ AI Trainer." in [t for _, t in lines]
    lines, can = webui.fleet_update_plan_text(dict(plan, checkout=False, behind=None, changed=[], changed_count=0))
    assert can and any("not a git checkout" in t for _, t in lines)


def test_a_download_reads_as_one_line_with_a_bar_value_and_a_kind():
    going = {"run": "k", "job": "a", "instance": 7, "kinds": ["logs", "probes"], "state": "going", "files_done": 3,
             "files_total": 20, "bytes_done": 12_500_000, "bytes_total": 80_000_000, "speed": 2_500_000.0}
    text, value, kind = webui.fleet_download_line(going)
    assert kind == "going" and abs(value - 12.5 / 80) < 1e-9
    assert text == ("a · instance 7 · Logs and settings, Probe images · 12.5 / 80.0 MB · 3 / 20 files · 2.5 MB/s "
                    "· 27 s left".replace("27 s left", webui.eta_text(67.5e6 / 2.5e6) + " left"))
    listing = dict(going, files_total=0, bytes_total=0, bytes_done=0, files_done=0, speed=0.0)
    assert webui.fleet_download_line(listing) == ("a · instance 7 · Logs and settings, Probe images · listing the "
                                                  "files", 0.0, "going")
    done = {"run": "k", "job": "a", "instance": 7, "kinds": ["best"], "state": "done", "fetched": 2, "mb": 12.5}
    assert webui.fleet_download_line(done) == ("a · instance 7 · Best LoRA · 2 files, 12.5 MB", 1.0, "done")
    assert webui.fleet_download_line(dict(done, fetched=0))[0].endswith("nothing new to fetch")
    failed = {"run": "k", "job": "a", "instance": 7, "kinds": ["maps"], "state": "failed", "error": "ssh timed out",
              "bytes_done": 5, "bytes_total": 10}
    assert webui.fleet_download_line(failed) == ("a · instance 7 · Training maps · ssh timed out", 0.5, "failed")
    assert webui.fleet_download_line({"state": "going", "files_total": 4, "files_done": 9})[1] == 1.0  # clamped


def test_open_folder_makes_the_folder_and_asks_the_system_to_show_it(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(webui.sys, "platform", "win32")
    monkeypatch.setattr(webui.os, "startfile", lambda p: calls.append(("startfile", p)), raising=False)
    target = tmp_path / "pulls" / "7"
    assert webui.open_folder(target) == str(target) and target.is_dir()
    assert calls == [("startfile", str(target))]
    monkeypatch.setattr(webui.sys, "platform", "linux")
    monkeypatch.setattr(webui.subprocess, "Popen", lambda cmd, **kw: calls.append(tuple(cmd)))
    webui.open_folder(target)
    monkeypatch.setattr(webui.sys, "platform", "darwin")
    webui.open_folder(target)
    assert calls[1:] == [("xdg-open", str(target)), ("open", str(target))]


def test_region_data_reads_a_downloaded_job_folder(tmp_path):
    import json

    assert webui.region_data(tmp_path) == {"rw": None, "ba": None, "rs": None, "race": []}
    assert webui.region_signature(tmp_path) == ()
    status = {"region_watch": {"epoch": 2, "step": 40, "frozen": False, "baseline": 3, "baseline_min": 8, "rows": []},
              "block_audit": {"step": 40, "line": "audit line"}}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    sweep = {"step": 20, "train": {"face": 0.5}, "held": {"face": 0.25}, "pictures": 4, "swept": 4, "seconds": 1.0}
    (tmp_path / "region_sweep.jsonl").write_text(json.dumps({"step": 10, "first": True}) + "\n" + json.dumps(sweep) +
                                                 "\n{torn", encoding="utf-8")
    data = webui.region_data(tmp_path)
    assert data["rw"]["epoch"] == 2 and data["ba"]["line"] == "audit line"
    assert data["rs"]["step"] == 20 and data["rs"]["line"].startswith("training pictures learned face 50%")
    assert [n for n, *_ in webui.region_signature(tmp_path)] == ["status.json", "region_sweep.jsonl"]
    # a status without region work falls back to the saved region watch state
    (tmp_path / "status.json").write_text("{}", encoding="utf-8")
    (tmp_path / "region_watch.json").write_text(json.dumps(
        {"epoch": 3, "frozen": True, "history": [{"step": 60, "learned": {"face": 0.4}, "contrast": {}}]}),
        encoding="utf-8")
    data = webui.region_data(tmp_path)
    assert data["rw"]["step"] == 60 and data["ba"] is None
    assert "face 40%" in webui.region_watch_line(data["rw"])


def test_downloaded_probe_images_become_comparison_entries(tmp_path):
    probes = tmp_path / "probes"
    probes.mkdir()
    for name in ("step000200_face_0.png", "step000200_body_1.png", "lora16_step000400_face_0.png",
                 "x_audit-g1-s000600_face_0.png", "notes.txt"):
        (probes / name).write_bytes(b"x")
    # the fleet's own record keeps the agent's probe columns only: no normalised face or body, no image names
    trimmed = [{"step": 200, "face": 61.0, "body": 40.0, "combined": 52.0, "face_ema": 60.0, "body_ema": 39.0,
                "combined_ema": 51.0, "face_norm_ema": 66.0, "body_norm_ema": 44.0, "best": 52.0, "best_step": 200}]
    entries = webui.fleet_probe_entries(tmp_path, trimmed)
    assert [(e["step"], e["kind"], e["seed"], e["racer"]) for e in entries] == [
        (400, "face", 0, "lora16"), (200, "body", 1, ""), (200, "face", 0, "")]
    assert entries[2]["combined"] == 52.0 and entries[2]["face"] is None and entries[2]["body"] is None  # not raw
    # a status.json record (full=True) shows what the history shows: normalised where it has them, else raw
    full = [dict(trimmed[0], face_norm=70.0, body_norm=45.0), {"step": 400, "face": 30.0, "body": 20.0}]
    entries = webui.fleet_probe_entries(tmp_path, full, full=True)
    assert entries[2]["face"] == 70.0 and entries[2]["body"] == 45.0 and entries[0]["face"] == 30.0
    assert webui.fleet_probe_entries(tmp_path / "none", trimmed) == [] and webui.fleet_probe_entries(None) == []
    rec = {"key": "k", "job": "a", "instance": 7, "folder": str(tmp_path), "probes": trimmed}
    runs = webui.fleet_compare_runs([rec])
    assert [g[0] for g in webui.probe_image_groups(runs)] == ["a · instance 7 lora16", "a · instance 7 winner"]
    assert runs[0]["probes"]["face"] == [[200, 66.0]]  # the *_norm_ema column, as history.probe_series reads it
    import json

    (tmp_path / "status.json").write_text(json.dumps({"probes": full}), encoding="utf-8")
    runs = webui.fleet_compare_runs([rec])  # the downloaded status.json's records win
    assert runs[0]["probe_images"][2]["face"] == 70.0 and runs[0]["probe_raw"]["records"][0]["face"] == 61.0


def test_compared_runs_carry_their_downloaded_region_sweeps(tmp_path):
    import json

    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (a, b, c):
        d.mkdir()
    # a: only region_sweep.jsonl (a half-written last line is skipped)
    (a / "region_sweep.jsonl").write_text(
        json.dumps({"step": 100, "train": {"face": 0.2}, "held": {"face": 0.1}}) + "\n"
        + json.dumps({"step": 200, "train": {"face": 0.4}, "held": {"face": 0.25}}) + "\n{\"step\": 3", encoding="utf-8")
    # b: the status.json's sweep history wins over the jsonl
    (b / "status.json").write_text(json.dumps({"region_sweep": {"history": [
        {"step": 50, "train": {"face": 0.5, "hair": 0.3}, "held": {}}]}}), encoding="utf-8")
    (b / "region_sweep.jsonl").write_text(json.dumps({"step": 999, "train": {"face": 0.9}}) + "\n", encoding="utf-8")
    runs = webui.fleet_compare_runs([{"key": "a", "job": "ja", "instance": 1, "folder": str(a)},
                                     {"key": "b", "job": "jb", "instance": 2, "folder": str(b)},
                                     {"key": "c", "job": "jc", "instance": 3, "folder": str(c)},
                                     {"key": "d", "job": "jd", "instance": 4}])
    assert [e["step"] for e in runs[0]["sweeps"]] == [100, 200]
    assert runs[1]["sweeps"] == [{"step": 50, "train": {"face": 0.5, "hair": 0.3}, "held": {}}]
    assert runs[2]["sweeps"] == [] and runs[3]["sweeps"] == []

    lines = webui.history_sweep_lines(runs, "face")
    assert [s["id"] for s in lines] == ["ja · instance 1 · training", "ja · instance 1 · held-out",
                                        "jb · instance 2 · training"]
    assert lines[0]["data"] == [[100, 20.0], [200, 40.0]] and lines[1]["lineStyle"]["type"] == "dashed"
    assert [s["id"] for s in webui.history_sweep_lines(runs, "face", ("held",))] == ["ja · instance 1 · held-out"]

    # a new sweep row is read on the next draw (the cache follows the file)
    with open(a / "region_sweep.jsonl", "a", encoding="utf-8") as f:
        f.write("00}\n" + json.dumps({"step": 300, "train": {"face": 0.5}}) + "\n")
    assert [e["step"] for e in webui.fleet_sweeps(a)][-1] == 300
    # outside the downloads folder nothing is read
    assert webui.fleet_compare_runs([{"key": "a", "job": "ja", "instance": 1, "folder": str(a)}],
                                    tmp_path / "pulls")[0]["sweeps"] == []


def test_the_page_only_follows_folders_inside_the_downloads_folder(tmp_path):
    root = tmp_path / "pulls"
    inside = root / "7" / "job"
    inside.mkdir(parents=True)
    assert webui.fleet_folder({"folder": str(inside)}, root) == inside.resolve()
    assert webui.fleet_folder({"folder": str(root)}, root) is None
    assert webui.fleet_folder({"folder": str(tmp_path)}, root) is None
    assert webui.fleet_folder({"folder": str(inside / ".." / ".." / "..")}, root) is None
    assert webui.fleet_folder({}, root) is None
    runs = webui.fleet_compare_runs([{"key": "k", "job": "a", "instance": 7, "folder": str(tmp_path)}], root)
    assert runs[0]["probe_images"] == []


def test_compared_runs_get_history_shaped_series_and_unique_labels():
    probes = [{"step": 0, "face": 10.0, "body": 5.0, "face_ema": 10.0, "body_ema": 5.0, "combined_ema": 8.0},
              {"step": 100, "face": 30.0, "body": 9.0, "face_ema": 20.0, "body_ema": 7.0, "combined_ema": 15.0}, {}]
    runs = webui.fleet_compare_runs([
        {"key": "a", "job": "j", "instance": 7, "probes": probes, "losses": [[1, 0.5], [2, 0.4]], "config": {"x": 1}},
        {"key": "b", "job": "j", "instance": 7}])
    assert [r["label"] for r in runs] == ["j · instance 7", "j · instance 7 (2)"]
    assert runs[0]["probes"]["combined"] == [[0, 8.0], [100, 15.0]] and runs[0]["loss"] == [[1, 0.5], [2, 0.4]]
    assert runs[1]["probes"]["combined"] == [] and runs[1]["probe_images"] == []
    series = webui.history_series(runs, "probes", ["combined"])
    assert [s["name"] for s in series] == ["j · instance 7"]


def test_a_chart_added_after_the_page_was_drawn_takes_the_pages_look():
    class Chart:
        def __init__(self):
            self.options = webui.chart_options({"type": "value"}, {"type": "value"}, [], [])
            self.updates = 0

        def update(self):
            self.updates += 1

    look = {"light": False}
    charts = webui.ChartList(look)
    dark = Chart()
    charts.append(dark)
    assert not getattr(dark, "_rz_light", False) and dark.updates == 0  # dark is how charts are built
    look["light"] = True
    light = Chart()
    charts.append(light)
    assert light._rz_light and light.updates == 1 and list(charts) == [dark, light]

    light.options["series"] = [{"name": "x", "itemStyle": {"color": "#F4F4F5"}, "lineStyle": {"color": "#60A5FA"},
                                "data": [[1, "#F4F4F5"]]}]
    before = light.updates
    charts.restyle(light)  # series set after the chart joined the list: dark colours, swapped now
    assert light.options["series"][0]["itemStyle"]["color"] == "#1C1C21"
    assert light.options["series"][0]["lineStyle"]["color"] == "#2563EB"
    assert light.options["series"][0]["data"] == [[1, "#F4F4F5"]] and light.updates == before + 1
    look["light"] = False
    dark.options["series"] = [{"itemStyle": {"color": "#F4F4F5"}}]
    charts.restyle(dark)
    assert dark.options["series"][0]["itemStyle"]["color"] == "#F4F4F5"
    charts.discard([light])
    assert list(charts) == [dark]


def test_a_chart_in_an_instance_card_makes_room_for_its_legends_second_row():
    class Chart:
        def __init__(self):
            self.options = webui.chart_options(webui._axis("step"), webui._axis("training minus held-out (points)"),
                                               [], ["face", "hair", "skin", "clothes", "background", "subject"])
            self.classes, self._rz_width = ["w-full", "h-72"], 1280

        def style(self, replace=""):
            self.height = replace

    wide, card = Chart(), Chart()
    card._rz_box = webui.FLEET_CARD_PLOT
    webui.fit_chart(wide)
    webui.fit_chart(card)
    assert wide.options["grid"]["top"] == 25 + 34  # one legend row across the page
    assert card.options["grid"]["top"] == 2 * 25 + 34 and card.height == "height: 313px"  # two rows in a card



def _report_folder(root, logs=False, probes=False, maps=False):
    folder = root / "7" / "job"
    folder.mkdir(parents=True, exist_ok=True)
    if logs:
        (folder / "config.yaml").write_text("training_maps: true\n", encoding="utf-8")
        (folder / "status.json").write_text("{}", encoding="utf-8")
    if probes:
        (folder / "probes").mkdir(exist_ok=True)
        (folder / "probes" / "step000100_face_1.png").write_bytes(b"x")
    if maps:
        (folder / "training_maps").mkdir(exist_ok=True)
        (folder / "training_maps" / "maps.jsonl").write_text("{}\n", encoding="utf-8")
    return folder


def test_a_report_downloads_only_the_kinds_the_folder_lacks(tmp_path):
    assert webui.fleet_report_kinds(None) == ["logs", "probes"]
    assert webui.fleet_report_kinds(tmp_path / "nope", {"config": {"training_maps": True}}) == \
        ["logs", "probes", "maps"]
    empty = _report_folder(tmp_path / "a")
    assert webui.fleet_report_kinds(empty) == ["logs", "probes"]
    logs_only = _report_folder(tmp_path / "b", logs=True)  # its config.yaml says the run had training maps
    assert webui.fleet_report_kinds(logs_only) == ["logs", "probes", "maps"]
    assert webui.fleet_report_missing(logs_only) == ["probes", "maps"]
    both = _report_folder(tmp_path / "c", logs=True, probes=True)
    assert webui.fleet_report_kinds(both) == ["logs", "maps"]
    plain = _report_folder(tmp_path / "d", probes=True)
    (plain / "config.yaml").write_text("training_maps: false\n", encoding="utf-8")
    (plain / "status.json").write_text("{}", encoding="utf-8")
    assert webui.fleet_report_kinds(plain) == ["logs"]  # logs always; nothing else is lacking
    assert webui.fleet_report_missing(plain) == []
    full = _report_folder(tmp_path / "e", logs=True, probes=True, maps=True)
    assert webui.fleet_report_missing(full) == []


class _ReportPage:
    """The page side of fleet_make_report: what it was told, downloaded and sent."""

    def __init__(self, pull_result, files=("report.png", "report.pdf"), fail=None, fill=None):
        self.pulls, self.notes, self.sent, self.made = [], [], [], []
        self.pull_result, self.files, self.fail, self.fill = pull_result, files, fail, fill

    async def pull(self, key, kinds):
        self.pulls.append((key, list(kinds)))
        if self.fill:
            self.fill()
        return self.pull_result

    async def make(self, folder):
        self.made.append(folder)
        if self.fail:
            raise self.fail
        return {p.split(".")[-1]: folder / "report" / p for p in self.files}

    def run(self, rec, root):
        import asyncio

        return asyncio.run(webui.fleet_make_report(rec, root, self.pull, self.make,
                                                   lambda text, kind: self.notes.append((kind, text)),
                                                   self.sent.append))


def test_a_report_downloads_then_makes_the_files_and_sends_them(tmp_path):
    root = tmp_path / "pulls"
    folder = root / "7" / "job"
    page = _ReportPage({"fetched": 3, "mb": 1.0}, fill=lambda: _report_folder(root, logs=True, probes=True))
    rec = {"key": "7/job", "instance": 7, "job": "job"}
    where = page.run(rec, root)
    # the folder did not exist yet; the downloaded config.yaml then said training maps, so they are fetched too
    assert page.pulls == [("7/job", ["logs", "probes"]), ("7/job", ["maps"])]
    assert page.made == [folder.resolve()] and where == folder.resolve() / "report"
    assert [p.name for p in page.sent] == ["report.png", "report.pdf"]
    kind, text = page.notes[-1]
    assert kind == "warning" and "missing: maps" in text  # its config.yaml says training maps, none came
    done = _ReportPage({"fetched": 0, "mb": 0})
    _report_folder(tmp_path / "x", logs=True, probes=True, maps=True)
    done.run({"key": "7/job", "instance": 7, "job": "job", "folder": str(tmp_path / "x" / "7" / "job")},
             tmp_path / "x")
    assert done.notes[-1][0] == "positive" and done.pulls[0][1] == ["logs"]


def test_a_report_of_a_gone_instance_is_made_from_what_is_there(tmp_path):
    root = tmp_path / "pulls"
    _report_folder(root, logs=True)
    page = _ReportPage({"error": "Instance 7 is gone: its files can no longer be downloaded."})
    rec = {"key": "7/job", "instance": 7, "job": "job", "config": {"training_maps": True}}
    assert page.run(rec, root) is not None
    assert len(page.made) == 1 and len(page.sent) == 2
    kind, text = page.notes[-1]
    assert kind == "warning" and "missing: probes, maps" in text and "is gone" in text


def test_a_report_without_any_folder_says_so_and_makes_nothing(tmp_path):
    page = _ReportPage({"error": "Instance 7 is gone: its files can no longer be downloaded."})
    assert page.run({"key": "7/job", "instance": 7, "job": "job"}, tmp_path / "pulls") is None
    assert page.made == [] and page.sent == []
    kind, text = page.notes[-1]
    assert kind == "warning" and "no downloaded folder" in text and "is gone" in text


def test_a_report_that_cannot_be_made_is_a_notice_not_a_crash(tmp_path):
    root = tmp_path / "pulls"
    _report_folder(root, logs=True, probes=True, maps=True)
    page = _ReportPage({"fetched": 0, "mb": 0}, fail=RuntimeError("matplotlib missing"))
    assert page.run({"key": "7/job", "instance": 7, "job": "job"}, root) is None
    assert page.sent == [] and page.notes[-1][0] == "negative" and "matplotlib missing" in page.notes[-1][1]


def test_a_failed_download_of_a_complete_folder_is_a_warning_with_the_reason(tmp_path):
    root = tmp_path / "pulls"
    _report_folder(root, logs=True, probes=True, maps=True)
    page = _ReportPage({"error": "Instance 7 is gone: its files can no longer be downloaded."})
    assert page.run({"key": "7/job", "instance": 7, "job": "job"}, root) is not None
    kind, text = page.notes[-1]
    assert kind == "warning" and "download failed" in text and "is gone" in text and "missing" not in text


def test_a_download_that_raises_still_gets_the_report_from_what_is_there(tmp_path):
    root = tmp_path / "pulls"
    _report_folder(root, logs=True, probes=True, maps=True)
    page = _ReportPage(None)

    async def boom(key, kinds):
        raise ValueError("odd failure")

    page.pull = boom
    assert page.run({"key": "7/job", "instance": 7, "job": "job"}, root) is not None
    assert len(page.made) == 1 and len(page.sent) == 2
    kind, text = page.notes[-1]
    assert kind == "warning" and "odd failure" in text


def test_the_report_guard_is_shared_by_every_page():
    assert isinstance(webui._REPORT_BUSY, set)  # module level: two browser pages see the same set
    import inspect

    assert "_REPORT_BUSY" in inspect.getsource(webui.build_fleet_tab) and "report_busy" not in         inspect.getsource(webui.build_fleet_tab)


def test_remove_plan_lists_runs_with_their_megabytes_and_skips_the_busy_ones(tmp_path):
    root = tmp_path / "pulls"
    folder = root / "7" / "done"
    folder.mkdir(parents=True)
    (folder / "f.bin").write_bytes(b"x" * 2_500_000)
    recs = [{"key": "k1", "job": "done", "instance": 7, "state": "ended", "folder": str(folder)},
            {"key": "k2", "job": "live", "instance": 7, "state": "running", "folder": str(folder)},
            {"key": "k3", "job": "pulling", "instance": 8, "state": "ended"},
            {"key": "k4", "job": "bare", "instance": 8, "state": "ended"},
            {"key": "k5", "job": "away", "instance": 8, "state": "ended", "folder": str(tmp_path)}]
    plan = webui.fleet_remove_plan(recs, root, lambda key: key == "k3")
    assert [p["skip"] for p in plan] == ["", "still going", "a download of it is going", "", ""]
    assert plan[0]["text"] == "done · instance 7: 2.5 MB downloaded" and plan[0]["mb"] == 2.5
    assert plan[1]["mb"] == 0.0 and "skipped, still going" in plan[1]["text"]
    assert plan[3]["text"].endswith("no downloaded files") and plan[4]["mb"] == 0.0  # outside the root: not measured


def test_remove_summary_names_the_megabytes_and_the_failures():
    done = [{"mb": 2.5, "folder": "a", "binned": True}, {"mb": 1.0, "folder": None, "binned": False}]
    assert webui.fleet_remove_summary(done, []) == "2 runs removed, 2.5 MB moved to the Recycle Bin."
    text = webui.fleet_remove_summary(done[:1], ["x · instance 1: still going"])
    assert text.startswith("1 run removed") and "Not removed: x · instance 1: still going" in text
    assert "no Recycle Bin" in webui.fleet_remove_summary([{"mb": 3.0, "folder": "a", "binned": False}], [])


def test_a_cards_machine_mark_comes_from_the_shared_machine_list():
    rows = [{"id": 7, "machine_id": 100}, {"id": "8", "machine_id": 200}, {"id": 9, "machine_id": 300},
            {"id": 10, "machine_id": None}, {"machine_id": 400}]
    marks = webui.fleet_machine_marks(rows, ignored={200}, favorites={100})
    assert marks == {7: {"machine_id": 100, "mark": "favorite"}, 8: {"machine_id": 200, "mark": "ignored"},
                     9: {"machine_id": 300, "mark": ""}}  # an instance whose machine vast.ai does not name: no entry
    assert webui.FLEET_MACHINE_BADGES["favorite"] == "Favorite machine"
    assert webui.fleet_machine_menu_text("") == ("Favorite this machine…", "Ignore this machine…")
    assert webui.fleet_machine_menu_text("favorite") == ("Remove the machine's favorite", "Ignore this machine…")
    assert webui.fleet_machine_menu_text("ignored") == ("Favorite this machine…", "Stop ignoring this machine")


class _FakeVast:
    """The VastUI calls a Fleet card's machine items make, recorded (the dialogs and the list file are vastui's)."""

    def __init__(self, ignored=(), favorites=(), listed=None, fails=False):
        self.marks, self.listed, self.fails, self.calls = (set(ignored), set(favorites)), listed, fails, []

    def market_instance(self, iid):
        self.calls.append(("market_instance", iid))
        if self.fails:
            raise RuntimeError("no key")
        return self.listed

    def machine_marks(self):
        return self.marks

    async def favorite_machine(self, mid, gpu="", host_id=None, dph=None):
        self.calls.append(("favorite", mid, gpu, host_id, dph))
        return True

    async def unfavorite_machine(self, mid):
        self.calls.append(("unfavorite", mid))
        return True

    async def ignore_machine(self, mid, gpu="", host_id=None):
        self.calls.append(("ignore", mid, gpu, host_id))
        return True

    async def unignore_machine(self, mid):
        self.calls.append(("unignore", mid))
        return True


def _mark(vast, iid, kind, rows):
    import asyncio

    async def io(fn, *args):
        return fn(*args)

    warned = []
    done = asyncio.run(webui.fleet_mark_machine(vast, iid, kind, rows, warned.append, io=io))
    return done, warned


def test_favorite_and_ignore_on_a_fleet_card_mark_the_instances_machine():
    row = {"id": 7, "machine_id": 100, "gpu_name": "RTX 5090", "num_gpus": 2, "host_id": 55, "dph_total": 1.25}
    vast = _FakeVast()
    assert _mark(vast, 7, "favorite", [row]) == (True, [])
    assert vast.calls == [("favorite", 100, "2x RTX 5090", 55, 1.25)]  # from the snapshot: vast.ai is not asked
    vast = _FakeVast()
    assert _mark(vast, 7, "ignore", [row])[0] and vast.calls == [("ignore", 100, "2x RTX 5090", 55)]
    vast = _FakeVast(favorites={100})  # on the list already: the item takes it off
    _mark(vast, 7, "favorite", [row])
    assert vast.calls == [("unfavorite", 100)]
    vast = _FakeVast(ignored={100})
    _mark(vast, 7, "ignore", [row])
    assert vast.calls == [("unignore", 100)]


def test_a_card_whose_machine_the_snapshot_lacks_asks_vast_once_or_says_why_not():
    vast = _FakeVast(listed={"id": 7, "machine_id": 100, "gpu_name": "A100", "num_gpus": 1})
    assert _mark(vast, 7, "ignore", [{"id": 7, "machine_id": None}])[0]
    assert vast.calls == [("market_instance", 7), ("ignore", 100, "1x A100", None)]
    done, warned = _mark(_FakeVast(listed=None), 7, "favorite", [])
    assert not done and "not on your account" in warned[0]
    done, warned = _mark(_FakeVast(listed={"id": 7, "machine_id": None}), 7, "favorite", [])
    assert not done and warned == ["vast.ai does not say which machine instance 7 runs on."]
    done, warned = _mark(_FakeVast(fails=True), 7, "ignore", [])
    assert not done and len(warned) == 1


def test_the_fleet_tab_gets_the_pages_vast_panel_for_its_machine_items():
    import inspect

    src = inspect.getsource(webui.build_fleet_tab)
    assert 'mark_machine(i, "favorite")' in src and 'mark_machine(i, "ignore")' in src
    assert "paint_machine_marks(force=force or drew)" in src
    assert "goto=goto, vast=vast_ui)" in inspect.getsource(webui.build_page)


# ---------------------------------------------------------------- Add to the fleet queue: files of this computer


def test_the_upload_dialog_lists_each_path_in_full_with_its_size_and_the_total():
    lines, total = webui.fleet_upload_lines([{"path": "C:/Users/me/Downloads/a.safetensors", "size": 2048, "kind": "file"},
                                             {"path": "C:/sets/reg", "size": 5, "kind": "folder"}])
    assert lines == ["C:/Users/me/Downloads/a.safetensors · 2.0 KB", "C:/sets/reg · folder, 5 B"]
    assert total == "2 items, 2.0 KB in all"
    assert webui.fleet_upload_lines([{"path": "x", "size": 0}])[1] == "1 item, 0 B in all"


def _queue_flow_fleet(tmp_path):
    import rulz_fleet

    fl = rulz_fleet.Fleet(home=tmp_path / "fleet", list_instances=lambda: [])
    lora = tmp_path / "Downloads" / "x.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(b"lora")
    planned, asked, committed = [], [], []

    def plan_with(config, local, sets=()):
        async def plan():
            try:
                entries = fl.plan("q", config, sets=list(sets), local=local)
            except rulz_fleet.Refused:
                return None  # (the page's act() shows the refusal and answers None)
            planned.append(entries)
            return entries, rulz_fleet.uploads_of(entries)
        return plan

    def answer(yes):
        async def confirm(rows):
            asked.append(rows)
            return yes
        return confirm

    async def commit(entries, uploads):
        committed.append(entries)
        fl.enqueue(entries=entries)
        return []

    return fl, lora, plan_with, answer, commit, planned, asked, committed


def test_a_cancelled_upload_dialog_queues_nothing_and_a_yes_queues_what_it_showed(tmp_path):
    import asyncio

    fl, lora, plan_with, answer, commit, planned, asked, committed = _queue_flow_fleet(tmp_path)
    config = {"steps": 1, "sample_lora": str(lora)}
    assert asyncio.run(webui.fleet_queue_add_flow(plan_with(config, "upload"), answer(False), commit)) is False
    assert [r["path"] for r in asked[0]] == [str(lora.resolve())] and committed == []
    assert fl.read()["queue"]["waiting"] == [] and fl.read()["sent_files"] == {}
    assert asyncio.run(webui.fleet_queue_add_flow(plan_with(config, "upload"), answer(True), commit)) == []
    assert committed == [planned[-1]] and committed[0] is planned[-1]  # the entries shown, never planned again
    assert [e["job"] for e in fl.read()["queue"]["waiting"]] == ["q"]


def test_a_past_runs_settings_naming_a_file_here_stop_before_the_dialog(tmp_path):
    """Settings from: Past run plans with local="refuse": a record naming a file of this computer is refused (nothing
    asked, nothing queued); what the person types under Changes still goes, after the dialog."""
    import asyncio

    fl, lora, plan_with, answer, commit, planned, asked, committed = _queue_flow_fleet(tmp_path)
    record = {"steps": 1, "sample_lora": str(lora)}
    assert asyncio.run(webui.fleet_queue_add_flow(plan_with(record, "refuse"), answer(True), commit)) is None
    assert asked == [] and committed == [] and fl.read()["queue"]["waiting"] == []
    typed = plan_with({"steps": 1}, "refuse", sets=[f"turbo_lora={lora}"])
    assert asyncio.run(webui.fleet_queue_add_flow(typed, answer(False), commit)) is False
    assert [r["path"] for r in asked[0]] == [str(lora.resolve())] and fl.read()["queue"]["waiting"] == []
    asked.clear()
    plain = plan_with({"steps": 1}, "refuse")
    assert asyncio.run(webui.fleet_queue_add_flow(plain, answer(False), commit)) == []  # nothing to upload: not asked
    assert asked == [] and len(fl.read()["queue"]["waiting"]) == 1


def test_the_fleet_tab_and_history_plan_a_past_runs_settings_with_refuse():
    import inspect

    src = inspect.getsource(webui.build_fleet_tab)
    assert 'local = "refuse" if q_source.value == "run" else "upload"' in src
    assert "fleet_queue_add_flow(" in src and "confirm_fleet_uploads" in src
    assert "local=local,\n                          take_known=True)" in src  # (listed for the confirm)
    history = inspect.getsource(webui.build_history_tab)
    # Queue again on the Fleet: planned with refuse, a known file listed, queued only after the same confirm
    assert "fleet_again_flow(fl, job, config, confirm_fleet_uploads, run.io_bound)" in history
    assert 'fl.plan(job, config, local="refuse", take_known=True)' in inspect.getsource(webui.fleet_again_flow)
    assert "fleet_queue_add_flow(" in inspect.getsource(webui.fleet_again_flow)
    # since stage 3c the checks live in module functions the History tab's buttons call (and the new UI's routes):
    # Queue again's per-run checks in again_variant (This PC through queue_again_here, the Fleet in the closure),
    # Open in Train's in run_again_config
    again = inspect.getsource(webui.again_variant)
    opened = inspect.getsource(webui.run_again_config)
    assert "again_variant(rec, job, config, busy, fleet=True)" in history
    assert "again_variant(rec, job, config, busy)" in inspect.getsource(webui.queue_again_here)
    assert "run_again_config(picked[0], state[\"runs\"])" in history
    # a vast.ai run's record only (the instance wrote it; a run of this computer's own is the person's): the job name
    # must be a plain name, and a network path in its settings is never looked up (SMB)
    assert again.count("if instance_record(rec):") == 1 and opened.count("if instance_record(rec):") == 1
    assert "checked_job_name(job)" in again
    assert "far = record_network_paths(config) if not fleet else []" in again
    assert ("out, resume = (record_lookup_paths(cfg.output_dir, cfg.resume_state, instance=True)\n"
            "                   if fleet else (cfg.output_dir, cfg.resume_state))") in again
    assert "job = free_job_name(job, busy, out, resume)" in again
    # Open in Train tab: the same name check, a network path refused, and a network output_dir / resume_state left out
    assert "checked_job_name(cfg.job_name)" in opened
    assert "far = [p for p in record_network_paths(data)" in opened
    assert "if network_path_text(getattr(cfg, key)):" in opened


@pytest.mark.parametrize("rec, expected", [
    ({"source": {"kind": "vast", "instance": 1}}, True), ({"source": {"kind": "local"}}, False), ({}, False),
    ({"source": "vast"}, False), ({"source": None}, False), (None, False), ("vast", False)], ids=repr)
def test_only_a_vast_runs_record_counts_as_written_by_an_instance(rec, expected):
    assert webui.instance_record(rec) is expected


def test_every_path_setting_of_a_record_is_checked_for_network_paths_by_its_text():
    """record_network_paths walks every path setting by its text alone: merge LoRA rows, ";"-joined pictures,
    datasets and their control folders, and the race configurations; a drive path or a relative one is not a network
    path."""
    share = "\\\\host\\share\\x.safetensors"
    config = {"sample_lora": share, "output_dir": "//host/out", "transformer_file": "C:/models/t.safetensors",
              "merge_loras": [{"path": "D:/a.safetensors", "strength": 1.0}, {"path": share, "strength": 0.5}],
              "sample_reference_images": [f"pics/a.png; {share}"],
              "datasets": [{"path": "datasets/anna", "control_dir": share}, share],
              "race": True, "race_configs": [{"name": "r", "turbo_lora": share}, "not a row"]}
    assert webui.record_network_paths(config) == [
        "output_dir (//host/out)", f"sample_lora ({share})", f"sample_reference_images ({share})",
        f"merge_loras ({share})", f"datasets[0].control_dir ({share})", f"datasets[1].path ({share})",
        f"race_configs[0].turbo_lora ({share})"]
    assert webui.record_network_paths({"sample_lora": "C:/x", "output_dir": "output"}) == []
    assert webui.record_network_paths(None) == [] and webui.record_network_paths({"datasets": "x"}) == []
    # settings no upload walks but the trainer reads and writes (RECORD_FOLDER_KEYS): compile_cache's folder
    assert webui.RECORD_FOLDER_KEYS == ("compile_cache",)
    assert webui.record_network_paths({"compile_cache": " //host/cache", "race_configs": [
        {"compile_cache": share}]}) == ["compile_cache (//host/cache)", f"race_configs[0].compile_cache ({share})"]
    assert webui.record_network_paths({"compile_cache": "auto"}) == []
    assert webui.record_network_paths({"compile_cache": "off"}) == []


@pytest.mark.parametrize("name", ["", " ", ".", "..", "a/b", "a\\b", "C:x", "C:\\out\\x", "//host/share/x",
                                  "\\\\host\\share\\x", "/etc/x", "x/"])
def test_a_recorded_job_name_that_is_a_path_is_refused(name):
    with pytest.raises(ValueError, match="is not a job name"):
        webui.checked_job_name(name)


def test_a_plain_recorded_job_name_passes():
    assert webui.checked_job_name("anna_v2.1 (s3)") == "anna_v2.1 (s3)"


def test_a_records_network_paths_are_left_out_of_what_this_computer_looks_at():
    import rulz_fleet

    import rulz_plan

    for value in ("\\\\host\\share\\out", "//host/share/out", "\\\\?\\C:\\out", "\\\\.\\pipe\\x", "/\\host\\x",
                  "C:/out", "output", "/workspace/out", "", "\\out", None, 5,
                  " \\\\host\\share\\out", "\t//host/share/out ", "  C:/out", " \\out", "   "):
        assert webui.network_path_text(value) == (isinstance(value, str) and rulz_fleet.network_path(value)), value
        assert rulz_plan.network_text(value) == webui.network_path_text(value), value
    # (judged after the surrounding spaces, as the Train form strips them)
    assert webui.network_path_text(" \\\\host\\share\\out") and rulz_fleet.network_path("\t//host/share/out ")
    assert not webui.network_path_text("  C:/out") and not webui.network_path_text(" \\out")
    assert webui.record_lookup_paths("\\\\host\\share\\out", "D:/states/s1") == ("", "D:/states/s1")
    assert webui.record_lookup_paths("output", "//host/s/state") == ("output", "")
    # bound for the Fleet: the instance reads them, so this computer looks up none of them (a relative one too: it
    # may lead through a link)
    for far in ("Z:\\out", "Z:out", "D:/states/s1", "/workspace/output", "\\out", "\\\\host\\share\\out",
                "../../elsewhere", "output\\..\\..\\x", "output/../../x", "output", "linked_share/output"):
        assert webui.record_lookup_paths(far, far, instance=True) == ("", "")
    assert webui.record_lookup_paths("output", "output/job/state_1") == ("output", "output/job/state_1")


def test_queue_again_on_the_fleet_asks_before_a_known_file_goes_along_again(tmp_path):
    """History's Queue again on the Fleet (fleet_again_flow): a record naming the models/sent place this computer
    sent a file to for the run takes that file along again only after the confirm; a no queues nothing; a run with
    nothing to upload is not asked about; a path of this computer in a record is refused before anything is asked."""
    import asyncio

    import rulz_fleet

    fl, lora, _plan, answer, _commit, _planned, asked, _committed = _queue_flow_fleet(tmp_path)
    [rec] = fl.plan("first", {"steps": 1, "sample_lora": str(lora)}, local="upload")[0]["files"]
    fl.remember_sent(rec["dest"], rec["path"])  # (what a send of that run wrote down)
    record = {"steps": 1, "sample_lora": rec["dest"]}

    async def io(func, *args):
        return func(*args)

    assert asyncio.run(webui.fleet_again_flow(fl, "q", record, answer(False), io)) is False
    assert [r["path"] for r in asked[0]] == [str(lora.resolve())] and fl.read()["queue"]["waiting"] == []
    assert asyncio.run(webui.fleet_again_flow(fl, "q", record, answer(True), io)) is True
    [queued] = fl.read()["queue"]["waiting"]
    assert queued["config"]["sample_lora"] == rec["dest"] and [f.get("optional") for f in queued["files"]] == [True]
    asked.clear()
    assert asyncio.run(webui.fleet_again_flow(fl, "p", {"steps": 1}, answer(False), io)) is True
    assert asked == [] and len(fl.read()["queue"]["waiting"]) == 2
    with pytest.raises(rulz_fleet.Refused):
        asyncio.run(webui.fleet_again_flow(fl, "r", {"steps": 1, "sample_lora": str(lora)}, answer(True), io))
    assert asked == [] and len(fl.read()["queue"]["waiting"]) == 2


# ---------------------------------------------------------------- round 5: Continue on this PC, ";" items


def test_continue_on_this_pc_refuses_a_fleet_records_network_paths():
    """Continue on this PC fills the form from the Fleet's record when no sends.json entry kept the config this
    computer sent: the instance wrote those settings, so a network path in them is reported (and the form is not
    filled). The config this computer sent (config_in) is its own; the record's resume_state is replaced by the
    pulled state, a folder this computer downloaded."""
    share = "\\\\host\\share\\x"
    pulled = [{"path": "C:/pulls/job/state_000400"}]
    record = {"job": "j", "config": {"dataset_dir": share, "resume_state": share, "compile_cache": f" {share}",
                                     "sample_lora": "C:/mine.safetensors"}, "states_pulled": pulled}
    assert webui.continue_pc_network_paths(record) == [f"dataset_dir ({share})", f"compile_cache ({share})"]
    assert webui.continue_pc_network_paths(dict(record, states_pulled=[])) == [
        f"dataset_dir ({share})", f"resume_state ({share})", f"compile_cache ({share})"]
    sent = {"job": "j", "config_in": {"dataset_dir": "D:/sets/anna"}}
    assert webui.continue_pc_network_paths(record, sent) == []  # (this computer's own config)
    assert webui.continue_pc_network_paths(record, {"job": "j", "config_in": {}}) != []  # (an empty one is none)
    assert webui.continue_pc_network_paths({"job": "j", "config": {"dataset_dir": "datasets/anna"}}) == []
    assert webui.continue_pc_network_paths({}) == [] and webui.continue_pc_network_paths({"config": "x"}) == []
    import inspect

    src = inspect.getsource(webui.continue_on_this_pc)
    # (since stage 2b B4 the load is Form.load_with_undo, the one load with a roll-back; since stage 3c the checks are
    # continue_here_config's, called before the form is touched)
    plan = inspect.getsource(webui.continue_here_config)
    assert "far = continue_pc_network_paths(record, send)" in plan and "if far:" in plan
    assert src.index("continue_here_config(record") < src.index("train_form.load_with_undo(plan[\"config\"])")


def test_the_hf_zip_refresh_reads_each_path_of_an_item_of_several():
    from rulztrainer import vastui

    config = {"sample_reference_images": ["a.png; datasets/one/b.png", "", "datasets/two/c.png"],
              "race_configs": [{"sample_reference_images": ["x.png;datasets/three/d.png"]}],
              "sample_lora": "datasets/one/l.safetensors;x"}
    assert vastui.hf_config_paths(config) == [
        "datasets/one/l.safetensors;x", "a.png", "datasets/one/b.png", "datasets/two/c.png", "x.png",
        "datasets/three/d.png"]
    assert vastui._JOINED_SETTINGS == ("sample_reference_images",)


# ---------------------------------------------------------------- Save now and Sample now on an instance's card

ASK_SCRIPT = '''
import asyncio, json, sys, threading
from pathlib import Path

root, home, out = sys.argv[1:]
sys.path[:0] = [root, str(Path(root) / "scripts" / "vast"), str(Path(root) / "tests")]
import test_vast_fleet as F
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

import webui
from rulztrainer import livereq
from rulztrainer.app import fleet as app_fleet

world = F.World(Path(home), 1, 2)
world.machines["2"].run("b")
world.tick()
app_fleet.HOLDER.fleet = world.fleet
go_on, there, asked, answers = threading.Event(), threading.Event(), [], [livereq.ASKED_FINETUNE, None]


def ask_run(name, what, job=""):
    """An ssh call that takes its time."""
    asked.append([name, what, job])
    there.set()
    assert go_on.wait(60)
    note = answers.pop(0)
    if note is None:
        raise F.remote.Unreachable(livereq.NO_ANSWER)
    return {"job": job, "asked": what, "note": note, "instance": 2}


world.fleet.ask_run = ask_run


async def main():
    got = {}
    async with user_simulation(root=lambda: webui.build_fleet_tab()) as user:
        await user.open("/")

        def buttons():
            """Save now and Sample now of the instance that trains (an idle one's are hidden)."""
            return [e for e in user.client.elements.values() if isinstance(e, ui.button) and e.visible
                    and e.text in ("Save now", "Sample now")]

        async def until(ready):
            for _ in range(400):
                if ready():
                    return True
                await asyncio.sleep(0.05)
            return False

        assert await until(lambda: len(buttons()) == 2)
        user.find("Sample now").click()
        assert await until(there.is_set)
        await asyncio.sleep(0.2)
        got["said"], got["on"] = list(user.notify.messages), [b.enabled for b in buttons()]
        for text in ("Sample now", "Save now"):
            user.find(text).click()
        world.fleet.set_instance(1, label="renamed")  # (every card is built anew)
        old = {b.id for b in buttons()}
        got["rebuilt"] = await until(lambda: buttons() and not old & {b.id for b in buttons()})
        got["on_rebuilt"] = [b.enabled for b in buttons()]
        user.find("Sample now").click()
        await asyncio.sleep(0.3)
        got["asked"] = list(asked)
        go_on.set()
        got["after"] = await until(lambda: [b.enabled for b in buttons()] == [True, True])
        got["answer"] = list(user.notify.messages)
        user.find("Save now").click()
        got["after_lost"] = await until(lambda: len(asked) == 2 and not answers
                                        and [b.enabled for b in buttons()] == [True, True])
        got["all"] = list(user.notify.messages)
    Path(out).write_text(json.dumps(got), encoding="utf-8")


asyncio.run(main())
'''


def test_a_card_asks_its_instance_once_at_a_time(tmp_path):
    """An ssh call takes seconds: a second click meanwhile was a second save or round of samples on a paid GPU."""
    from rulztrainer import livereq
    from test_audit_2026_12_23_ui import _run_page

    got, errors = _run_page(tmp_path, ASK_SCRIPT, str(tmp_path / "home"))
    assert got["said"] == ["Sample now: asking the instance."] and got["on"] == [False, False], errors
    assert got["rebuilt"] and got["on_rebuilt"] == [False, False] and got["asked"] == [["2", "sample", "b"]]
    assert got["after"] and got["answer"][-1] == livereq.ASKED_FINETUNE  # (the instance's own words)
    assert got["after_lost"] and got["all"][-2:] == ["Save now: asking the instance.", livereq.NO_ANSWER]
