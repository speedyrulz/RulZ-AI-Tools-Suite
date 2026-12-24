"""The Compare page's Runs tab: which runs share the chart, their colours, the settings that differ, the page."""
import asyncio
import json
import logging
import math
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml

from conftest import make_re_sample, write_jsonl
from rulzllm.data import build_dataset, held_out_key
from rulzllm.webui import compare_runs as cr
from rulzllm.webui import jobs, state, taskscores_page, theme

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


def config(name: str, **sections) -> dict:
    """A run's config.yaml as an old version wrote a short one: most keys left to their defaults."""
    raw = {"name": name, "output_dir": f"C:/out/{name}", "model": {"path": "Qwen/Qwen3-8B"},
           "data": {"sources": [{"path": "C:/d/train.jsonl"}]}}
    for key, value in sections.items():
        raw[key] = {**raw.get(key, {}), **value}
    return raw


def make_run(root: Path, name: str, *, key: str | None = "K", fingerprint: str | None = "F", held=None, cfg=None,
             named_key: bool = True, held_count: int = 3, **status) -> Path:
    """A run folder. `named_key=False` is a run from before status.json named its held-out set."""
    job = root / name
    job.mkdir(parents=True, exist_ok=True)
    data = {"held_out": held_count, **({"fingerprint": fingerprint} if fingerprint else {})}
    if named_key:
        data["held_out_key"] = key
    rows = [[0, 1.5], [10, 1.1], [20, 1.2]] if held is None else held
    write_status(job, {"state": "done", "step": 20, "steps": 40, "steps_per_epoch": 20, "held_out": rows,
                       "data": data, "held_out_samples": held_count, "started": 1.0, "updated": 2.0, **status})
    (job / "config.yaml").write_text(yaml.safe_dump(cfg or config(name)), encoding="utf-8")
    return job


def write_status(job: Path, status: dict) -> None:
    tmp = job / "status.json.tmp"
    tmp.write_text(json.dumps(status), encoding="utf-8")
    tmp.replace(job / "status.json")  # as the trainer writes it: a new file


def placed(*paths):
    runs = [cr.load_run(p) for p in paths]
    ref, off, words = cr.place_runs(runs)
    return (ref.name if ref else None), {Path(p).name: why for p, why in off.items()}, \
        {Path(p).name: w for p, w in words.items()}


# --------------------------------------------------------------------------------------------------------------------
# Colours, reading a run
# --------------------------------------------------------------------------------------------------------------------

def test_a_run_keeps_its_colour_when_another_is_added_or_removed():
    slots = cr.assign_slots({}, ["a", "b", "c"])
    assert slots == {"a": 0, "b": 1, "c": 2}
    slots = cr.assign_slots(slots, ["a", "c"])
    assert slots == {"a": 0, "c": 2}
    slots = cr.assign_slots(slots, ["a", "c", "d", "e", "f"])
    assert slots == {"a": 0, "c": 2, "d": 1, "e": 3, "f": 4}
    assert cr.assign_slots(slots, ["f", "a"]) == {"f": 4, "a": 0}  # the order picked does not recolour


def test_the_chart_colours_are_the_design_guides_and_each_has_its_own_dash():
    assert [theme.PALETTE["dark"][f"chart_{i}"] for i in range(1, 6)] == \
        ["#338ced", "#e76624", "#00a888", "#9887ef", "#d28e05"]
    assert [theme.PALETTE["light"][f"chart_{i}"] for i in range(1, 6)] == \
        ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600"]
    assert len(cr.DASHES) == cr.MAX_RUNS == len({svg for _, svg in cr.DASHES})


def test_losses_that_are_not_numbers_are_told_and_not_drawn(tmp_path):
    job = make_run(tmp_path, "a", held=[[20, float("nan")], [0, 1.5], [10, float("inf")], [5, None], ["x", 1]])
    r = cr.load_run(job)
    assert r.points == [(0, 1.5)] and r.not_numbers == 3 and math.isnan(r.last)
    assert r.best == (0, 1.5) and cr.loss_text(r.last) == "not a number" and cr.loss_text(None) == "-"
    none = cr.load_run(make_run(tmp_path, "b", held=[[0, float("nan")]]))
    assert none.best is None and placed(none.path)[1] == {"b": cr.NO_LOSS}


def test_a_run_that_is_gone_or_damaged_is_read_as_far_as_it_goes(tmp_path):
    gone = cr.load_run(tmp_path / "gone")
    assert not gone.readable and gone.config is None and gone.points == []
    job = make_run(tmp_path, "bad")
    (job / "status.json").write_text("{half", encoding="utf-8")
    (job / "config.yaml").write_text(": [", encoding="utf-8")
    bad = cr.load_run(job)
    assert not bad.readable and bad.config is None
    odd = cr.load_run(make_run(tmp_path, "odd", held="nonsense", step="?", data="nonsense"))
    assert odd.readable and odd.points == [] and odd.step == 0 and odd.fingerprint is None


def test_a_run_from_before_status_named_the_held_out_set_is_checked_from_its_data_cache(tmp_path, tiny_tokenizer):
    data = write_jsonl(tmp_path / "d.jsonl", [make_re_sample(f"s1-keygen-{i:03d}") for i in range(10)])
    job = tmp_path / "old"
    build = build_dataset({"sources": [{"path": str(data)}], "held_out": {"every": 3}}, tiny_tokenizer,
                          max_tokens=4096, cache_dir=job / "data_cache")
    want = held_out_key(build.held_out)
    assert want
    make_run(tmp_path, "old", named_key=False, fingerprint=build.fingerprint, held_count=len(build.held_out))
    old = cr.load_run(job)
    assert old.key == want and old.fingerprint == build.fingerprint
    new = make_run(tmp_path, "new", key=want, fingerprint="another")  # same held-out set, other training data
    assert placed(job, new)[1] == {} and placed(job, new)[2] == {"old": "Sets the group", "new": "Same"}

    shutil.rmtree(job / "data_cache")
    gone = cr.load_run(job)
    assert gone.key is None and not gone.nothing_held_out
    assert "cannot be checked" in placed(job, new)[1]["new"]
    twin = make_run(tmp_path, "twin", named_key=False, fingerprint=build.fingerprint)
    assert placed(job, twin)[1] == {}  # equal data fingerprints settle it without a cache


def test_a_cut_run_and_a_parts_run_share_the_chart(tmp_path, tiny_tokenizer):
    """Splitting long sessions into parts holds out the same samples, so the losses compare; the choice is a row of the
    settings table. With and without a status file that names the held-out set."""
    data = write_jsonl(tmp_path / "d.jsonl", [make_re_sample(f"s1-keygen-{i:03d}", turns=20) for i in range(10)])
    jobs_of = {}
    for mode in ("cut", "parts"):
        section = {"sources": [{"path": str(data)}], "max_tokens": 900, "long_sessions": mode,
                   "held_out": {"every": 3}}
        build = build_dataset(section, tiny_tokenizer, max_tokens=900, cache_dir=tmp_path / mode / "data_cache")
        assert any(s.cut == "later_part" for s in build.train) == (mode == "parts")
        for named in (True, False):
            name = mode if not named else f"{mode}-named"
            jobs_of[name] = make_run(tmp_path, name, key=held_out_key(build.held_out), named_key=named,
                                     fingerprint=build.fingerprint, held_count=len(build.held_out),
                                     cfg=config(name, data=section))
    for pair in (("cut-named", "parts-named"), ("parts-named", "cut-named"), ("cut", "parts"), ("parts", "cut-named")):
        first, off, words = placed(*(jobs_of[n] for n in pair))
        assert first == pair[0] and off == {} and words == {pair[0]: "Sets the group", pair[1]: "Same"}
    assert len({cr.load_run(jobs_of[n]).fingerprint for n in ("cut", "parts")}) == 2
    assert cr.setting_differences([cr.read_config(jobs_of[n]) for n in ("cut", "parts")]) == [
        ("Longer sessions", ["Cut at the last answer that fits", "Split into parts (trains the later turns too)"])]


# --------------------------------------------------------------------------------------------------------------------
# Which runs share the chart
# --------------------------------------------------------------------------------------------------------------------

def test_the_first_picked_run_sets_the_group_and_others_say_why_they_are_off(tmp_path):
    a = make_run(tmp_path, "a")
    same = make_run(tmp_path, "same", fingerprint="F2")
    other = make_run(tmp_path, "other", key="Z", fingerprint="G")
    nothing = make_run(tmp_path, "nothing", key=None, held=[], held_count=0)
    fresh = make_run(tmp_path, "fresh", held=[])
    starting = make_run(tmp_path, "starting", held=[], data={}, held_out_samples=None)
    old_same = make_run(tmp_path, "old-same", named_key=False, fingerprint="F2")  # matches "same", so matches a
    old_other = make_run(tmp_path, "old-other", named_key=False, fingerprint="G")  # matches "other"
    old_lost = make_run(tmp_path, "old-lost", named_key=False, fingerprint="H")
    ref, off, words = placed(a, same, other, nothing, fresh, starting, old_same, old_other, old_lost, tmp_path / "no")
    assert ref == "a"
    assert set(off) == {"other", "nothing", "fresh", "starting", "old-other", "old-lost", "no"}
    assert off["other"] == off["old-other"] \
        == "Its held-out data is not the same as in a, so the losses cannot be compared."
    assert off["nothing"] == cr.NOTHING_HELD_OUT and off["fresh"] == cr.NO_LOSS
    assert off["starting"] == cr.DATA_UNKNOWN and off["no"] == cr.UNREADABLE
    assert "cannot be checked" in off["old-lost"]
    assert words["old-same"] == "Same" and words["old-lost"] == "Not checked" and words["fresh"] == "Same"

    ref, off, _ = placed(other, a, same)
    assert ref == "other" and set(off) == {"a", "same"}
    ref, off, _ = placed(nothing, starting, other, a)  # neither of the first two can set it
    assert ref == "other" and set(off) == {"nothing", "starting", "a"}
    assert placed(nothing, starting)[0] is None


# --------------------------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------------------------

def test_only_the_settings_that_differ_with_missing_keys_at_their_defaults(tmp_path):
    a = config("a")
    b = config("b", train={"lr": "1e-4", "seed": 1234, "epochs": 2}, lora={"rank": 16},  # the defaults, spelled out
               model={"prepared_dir": "D:/prepared"}, export={"llama_cpp_dir": "D:/llama"},
               data={"sources": [{"path": "D:\\moved\\train.jsonl", "kind": "auto"}]})
    for name, raw in (("a", a), ("b", b)):
        make_run(tmp_path, name, cfg=raw)
    read = [cr.read_config(tmp_path / n) for n in ("a", "b")]
    assert cr.setting_differences(read) == []

    c = config("c", train={"lr": 3e-4}, model={"path": "Qwen/Qwen3-14B"}, memory={"activation_offload": False},
               data={"sources": [{"path": "C:/d/other.jsonl", "kind": "re"}], "detect": "all"},
               eval={"probes": "C:/p/probes.jsonl"})
    make_run(tmp_path, "c", cfg=c)
    rows = dict(cr.setting_differences([read[0], cr.read_config(tmp_path / "c")]))
    assert rows == {
        "Model": ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B"],
        "Data files": ["train.jsonl", "other.jsonl (re)"],
        "Search for task ids": ["First rows of each file", "Whole file"],
        "Learning rate": ["0.0001", "0.0003"],
        "Activation offload": ["on", "off"],
        "Probes file": ["not set", "probes.jsonl"],
    }


def test_where_a_run_started_is_a_difference(tmp_path):
    start = {"run": "D:\\out\\run-a", "step": 150}
    for name, raw in (("a", config("a")), ("b", config("b", start=start)),
                      ("c", config("c", start={"run": "D:/old/run-a", "step": 20, "data": "new", "unchecked": True}))):
        make_run(tmp_path, name, cfg=raw)
    a, b, c = (cr.read_config(tmp_path / n) for n in "abc")
    assert cr.setting_differences([a, b]) == [("Starts from", ["Base model", "run-a"]), ("At step", ["not set", "150"])]
    assert dict(cr.setting_differences([b, c])) == {
        "Starts from": ["out/run-a", "old/run-a"], "At step": ["150", "20"],
        "Rows to train": ["All rows", "Only new rows"], "Started without the data check": ["off", "on"]}
    assert cr.setting_differences([a, a]) == []


def test_other_data_under_the_same_file_name_is_a_difference():
    def of(path, probes="C:/p/probes.jsonl"):
        return {"data": {"sources": [{"path": path, "kind": "auto"}]}, "eval": {"probes": probes}}

    june, july = of("D:/exports/june/train.jsonl"), of("D:\\exports\\july\\train.jsonl", "C:/q/probes.jsonl")
    assert cr.setting_differences([june, july], True) == [("Data files", ["june/train.jsonl", "july/train.jsonl"]),
                                                          ("Probes file", ["p/probes.jsonl", "q/probes.jsonl"])]
    assert [label for label, _ in cr.setting_differences([june, july])] == ["Probes file"]  # the file may have moved

    def run(fingerprint):
        return cr.Run(path=str(fingerprint), name="r", readable=True, fingerprint=fingerprint)

    assert cr.data_difference([run("a" * 64), run("b" * 64), run(None)]) == [
        ("Data fingerprint", ["a" * 12, "b" * 12, "not known"])]
    assert cr.data_difference([run("a" * 64), run("a" * 64), run(None)]) == []


def test_a_config_that_cannot_be_read_gives_none(tmp_path):
    make_run(tmp_path, "a", cfg={"name": "a", "a_newer_key": 1})
    assert cr.read_config(tmp_path / "a") is None
    assert cr.read_config(tmp_path / "nowhere") is None


# --------------------------------------------------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------------------------------------------------

def test_chart_lines_carry_colour_dash_and_name_and_epochs_need_steps_per_epoch(tmp_path):
    a, b = cr.load_run(make_run(tmp_path, "a")), cr.load_run(make_run(tmp_path, "b", steps_per_epoch=10,
                                                                      held=[[10, 1.0]]))
    palette = theme.PALETTE["light"]
    options = cr.chart_options([a, b], {a.path: 0, b.path: 3}, palette)
    first, second = options["series"]
    assert first["name"] == "a" and first["data"] == [[0, 1.5], [10, 1.1], [20, 1.2]]
    assert first["lineStyle"]["color"] == "#257de0" and first["lineStyle"]["type"] == "solid"
    assert second["lineStyle"]["color"] == "#6a4ce2" and second["lineStyle"]["type"] == [2, 3]
    assert first["endLabel"]["show"] and first["endLabel"]["color"] == palette["muted"]
    assert first["symbol"] == "none" and second["symbol"] == "circle"  # one point alone would not be seen
    assert options["legend"]["textStyle"]["color"] == palette["text"] and options["xAxis"]["name"] == "step"
    assert cr.has_epochs([a, b])
    options = cr.chart_options([a, b], {a.path: 0, b.path: 1}, palette, "epoch")
    assert options["series"][0]["data"][1] == [0.5, 1.1] and options["series"][1]["data"] == [[1.0, 1.0]]
    assert "approximate" in options["xAxis"]["name"]
    old = cr.load_run(make_run(tmp_path, "c", steps_per_epoch=None))
    assert not cr.has_epochs([a, old]) and not cr.has_epochs([])


# --------------------------------------------------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------------------------------------------------

@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setattr(taskscores_page, "get_suite_client", lambda: taskscores_page._FallbackClient("offline"))
    monkeypatch.setattr(cr, "POLL_SECONDS", 0.2)
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path, command=lambda *a, **k: [sys.executable, FAKE])
    caplog.set_level(logging.ERROR)
    yield {"out": app_dir / "output"}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def element(user, mark):
    return user.find(marker=mark).elements.pop()


def texts(user, mark) -> list[str]:
    return [e.text for e in element(user, mark).descendants() if isinstance(e, ui.label)]


def series(user) -> list:
    return [(s["name"], s["lineStyle"]["color"]) for s in element(user, "runs-chart").options["series"]]


@pytest.mark.anyio
async def test_runs_tab_overlays_runs_updates_and_survives_a_deleted_run(env):
    out = env["out"]
    a = make_run(out, "a", cfg=config("a"))
    b = make_run(out, "b", cfg=config("b", train={"lr": 3e-4}), state="training")
    c = make_run(out, "c", key="Z", fingerprint="G", cfg=config("c"))
    dark = theme.PALETTE["dark"]
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Runs").click()
        await user.should_see("Pick at least two runs.")
        pick = element(user, "runs-pick")
        assert set(pick.options.values()) == {"a", "b", "c"}
        pick.set_value([str(a)])
        await user.should_see("Pick one more run.")

        pick.set_value([str(a), str(b), str(c)])
        await user.should_see("Its held-out data is not the same as in a")
        assert series(user) == [("a", dark["chart_1"]), ("b", dark["chart_2"])]
        assert "Learning rate" in texts(user, "runs-settings") and "Seed" not in texts(user, "runs-settings")
        results = texts(user, "runs-results")
        assert "Interrupted" in results and "1.1000" in results and "20 of 40" in results

        # the run goes on: the chart follows by itself
        status = json.loads((b / "status.json").read_text(encoding="utf-8"))
        status.update(step=30, held_out=status["held_out"] + [[30, 0.75]])
        write_status(b, status)
        assert await wait_until(lambda: "0.7500" in texts(user, "runs-results"))
        assert element(user, "runs-chart").options["series"][1]["data"][-1] == [30, 0.75]

        element(user, "runs-unit").set_value("epoch")
        assert element(user, "runs-chart").options["xAxis"]["name"] == "epoch (approximate)"
        await user.should_see("so they are approximate")

        # without the first run, the second keeps its colour and sets the group
        pick.set_value([str(b), str(c)])
        assert await wait_until(lambda: series(user) == [("b", dark["chart_2"])])

        shutil.rmtree(c)
        assert await wait_until(lambda: cr.UNREADABLE in texts(user, "runs-off"))
        assert str(c) in element(user, "runs-pick").value  # still picked, and listed
        await user.should_see("At least two runs with readable settings are needed.")


@pytest.mark.anyio
async def test_runs_tab_says_when_nothing_differs_and_when_there_are_no_runs(env):
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Runs").click()
        await user.should_see("No runs in the output folder yet.")
    a, b = make_run(env["out"], "a"), make_run(env["out"], "b")
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Runs").click()
        element(user, "runs-pick").set_value([str(a), str(b)])
        await user.should_see("The settings of these runs are the same.")
        assert not element(user, "runs-off").default_slot.children
