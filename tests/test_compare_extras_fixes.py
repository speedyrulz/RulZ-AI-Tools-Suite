"""Release 4d slice 1, review fixes: start keys after a start that broke, soup inputs checked before anything starts,
outputs never replaced across processes, the experiments lock with a short wait, checkpoint containment, network
paths in local records, leftover settings, step detection, the memory guard, and the small ones. CPU only, everything
under tmp_path (the demo of test_compare_extras)."""
# ruff: noqa: F811 - (`demo` is test_compare_extras' fixture, imported; each test takes it as an argument)
import json
import os
import threading
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from test_compare_extras import demo, folder_of, soup_keys, wait_job  # noqa: F401 - (demo: the fixture)

import webui
from rulztrainer import averaging, history
from rulztrainer.app import compareroutes


def ok_checks(d):
    d.hooks.blocking = lambda cfg: {"start": [], "queue": [], "warnings": []}


# ---------------------------------------------------------------- 1. a start that broke keeps its key


@pytest.mark.parametrize("how", ["now", "queue"])
def test_a_start_that_broke_is_kept_as_may_have_started(demo, how):
    ok_checks(demo)
    calls = []

    def broke(cfg):
        calls.append(cfg)
        raise RuntimeError("the lock file vanished")

    demo.hooks.start_run = broke
    demo.hooks.queue_add = broke
    body = {"files": soup_keys(demo), "rank": 16, "start": how, "start_key": f"broke-{how}-1", "confirm": True}
    r = demo.call("POST", "/compare/soup-run", body, ok=(502,)).json()
    assert r["error"] == "unknown" and r["started"] is None and "may have" in r["message"]
    again = demo.call("POST", "/compare/soup-run", body, ok=(502,)).json()
    assert again["repeat"] is True and len(calls) == 1  # never a second start


def test_a_start_answer_that_breaks_after_the_start_is_still_kept(demo, monkeypatch):
    ok_checks(demo)
    calls = []
    demo.hooks.start_run = lambda cfg: calls.append(cfg) or {"ok": True, "message": "Started.", "job_dir": "x"}
    monkeypatch.setattr(demo.ui.resolver, "local_id", lambda *a: (_ for _ in ()).throw(RuntimeError("odd")))
    body = {"files": soup_keys(demo), "start": "now", "start_key": "thin-answer-1", "confirm": True}
    assert demo.call("POST", "/compare/soup-run", body).json()["started"] is True
    assert demo.call("POST", "/compare/soup-run", body).json()["repeat"] is True and len(calls) == 1


# ---------------------------------------------------------------- 2. soup inputs checked before anything starts


def test_soup_inputs_are_checked_from_their_headers(demo):
    a = demo.arms["rank 16"][0]
    fa = folder_of(demo, a)
    keys = soup_keys(demo)
    save_file({"m.lora_up.weight": torch.zeros(2, 1), "m.lora_down.weight": torch.zeros(1, 2),
               "m.dora_scale": torch.zeros(2)}, str(fa / "dora.safetensors"))
    save_file({"m.oft_blocks": torch.zeros(2, 2, 2)}, str(fa / "oft.safetensors"))
    save_file({"m.lokr_w1": torch.zeros(2, 2), "m.lokr_w2": torch.zeros(2, 2)}, str(fa / "lokr.safetensors"))
    (fa / "junk.safetensors").write_bytes(b"not a file")
    ok_checks(demo)
    started = []
    demo.hooks.start_run = lambda cfg: started.append(cfg) or {"ok": True, "message": "x", "job_dir": None}
    for bad, word in (("dora", "DoRA"), ("oft", "OFT"), ("junk", "readable")):
        files = [keys[0], f"{a}::{bad}.safetensors"]
        out = demo.call("POST", "/compare/soup-run/check", {"files": files}).json()
        assert word in out["refusal"], out
        r = demo.call("POST", "/compare/soup-run", {"files": files, "start": "now", "start_key": f"bad-{bad}-01",
                                                    "confirm": True}, ok=(409,)).json()
        assert word in r["message"]
        demo.call("POST", "/compare/soup", {"files": files, "confirm": True}, ok=(409,))
    # an exact soup (rank 0) of a LoKr file
    out = demo.call("POST", "/compare/soup-run/check", {"files": [keys[0], f"{a}::lokr.safetensors"],
                                                        "rank": 0}).json()
    assert "exact soup" in out["refusal"]
    assert started == [] and not demo.ui.average_jobs.recent()


def test_files_of_different_models_are_refused(demo, monkeypatch):
    keys = soup_keys(demo)
    rec = demo.ui.resolver.resolve(demo.arms["rank 16"][1]).record
    monkeypatch.setitem(rec, "arch", "sdxl")
    other = demo.ui.resolver.resolve(demo.arms["rank 16"][0]).record
    monkeypatch.setitem(other, "arch", "flux1")
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert "different models" in out["refusal"] and "sdxl" in out["refusal"]
    demo.call("POST", "/compare/soup", {"files": keys[:2], "confirm": True}, ok=(409,))


def test_ingredient_refusal_reads_headers_only(tmp_path):
    f = tmp_path / "a.safetensors"
    save_file({"x.lora_A.weight": torch.zeros(1, 2), "x.lora_B.weight": torch.zeros(2, 1)}, str(f))
    assert averaging.ingredient_refusal([f, f], 0) is None
    g = tmp_path / "g.safetensors"
    save_file({f"y.{k}": torch.zeros(1) for k in ("a1.weight", "a2.weight", "b1.weight", "b2.weight")}, str(g))
    assert "GLoRA" in averaging.ingredient_refusal([f, g])


# ---------------------------------------------------------------- 3. outputs never replaced, across processes


def test_an_output_another_process_made_meanwhile_is_never_replaced(tmp_path, monkeypatch):
    out = tmp_path / "job_soup_plain.safetensors"
    real_free = averaging.free_output

    def racing_free(path, after=None):  # another process takes the name right after it was picked
        got = real_free(path, after)
        if after is None:
            got.write_bytes(b"theirs")
        return got

    monkeypatch.setattr(averaging, "free_output", racing_free)
    final = averaging._write_new(out, lambda p: Path(p).write_bytes(b"ours"))
    assert out.read_bytes() == b"theirs" and final.name == "job_soup_plain-2.safetensors"
    assert final.read_bytes() == b"ours" and not list(tmp_path.glob("*.partial"))


def test_partials_never_block_a_name_and_old_ones_are_cleared(tmp_path):
    out = tmp_path / "job_soup_plain.safetensors"
    stale = tmp_path / "job_soup_plain.safetensors.123-abcd.partial"
    fresh = tmp_path / "job_soup_plain.safetensors.partial"
    stale.write_bytes(b"x")
    fresh.write_bytes(b"x")
    old = time.time() - 2 * averaging.STALE_PARTIAL
    os.utime(stale, (old, old))
    assert averaging.free_output(out) == out  # (a partial file does not take the name)
    seen = []
    final = averaging._write_new(out, lambda p: seen.append(Path(p).name) or Path(p).write_bytes(b"ours"))
    assert final == out and seen[0].startswith(f"{out.name}.{os.getpid()}-") and seen[0].endswith(".partial")
    assert not stale.exists() and fresh.exists()  # (a fresh one may be another write's: left alone)


def test_a_failed_write_leaves_no_partial(tmp_path):
    def broken(p):
        Path(p).write_bytes(b"half")
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        averaging._write_new(tmp_path / "j_soup_plain.safetensors", broken)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- 4. the experiments lock: a short wait, then busy


def test_the_choices_route_refuses_a_held_lock_after_a_short_wait(demo, monkeypatch):
    monkeypatch.setattr(compareroutes, "EXPERIMENTS_WAIT", 0.3)
    root = demo.root / "history"
    lock = history._experiments_lock(root)
    held, release = threading.Event(), threading.Event()

    def holder():
        with lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        t0 = time.time()
        body = {"name": demo_name(demo), "metric": "face", "start": "half", "how": "mean", "baseline_arm": ""}
        r = demo.call("PUT", "/experiments/choices", body, ok=(409,)).json()
        assert r["error"] == "busy" and time.time() - t0 < 5
    finally:
        release.set()
        t.join(5)
    demo.call("PUT", "/experiments/choices", body)  # (free again)


def test_a_held_os_lock_from_another_holder_times_out(tmp_path):
    root = tmp_path / "hist"
    root.mkdir()
    # a second lock object on the same file stands for another process (its own OS lock)
    from rulztrainer.train_queue import QueueLock

    other = QueueLock(root / history.EXPERIMENTS_LOCK, strict=True)
    other.__enter__()
    try:
        with pytest.raises(history.ExperimentsBusy):
            history.save_experiment_ex("e1", {"metric": "face"}, root, wait=0.3)
    finally:
        other.__exit__(None, None, None)
    assert history.save_experiment_ex("e1", {"metric": "face"}, root, wait=0.3)[0] == {"metric": "face"}


def test_a_file_held_by_another_program_is_a_retry(demo, monkeypatch):
    def held(*a, **k):
        raise PermissionError("[WinError 32] in use")

    monkeypatch.setattr(history, "_write", held)
    body = {"name": demo_name(demo), "metric": "face", "start": "half", "how": "mean", "baseline_arm": ""}
    r = demo.call("PUT", "/experiments/choices", body, ok=(409,)).json()
    assert r["error"] == "busy" and "Try again" in r["message"]
    monkeypatch.setattr(history, "_can_write", lambda root: False)
    assert demo.call("PUT", "/experiments/choices", body, ok=(503,)).json()["error"] == "history"


def test_choices_on_an_unreadable_file_through_the_route(demo, monkeypatch):
    def locked(path):
        raise history.ExperimentsUnreadable(path, "locked")

    monkeypatch.setattr(history, "_read_experiments_for_write", locked)
    body = {"name": demo_name(demo), "metric": "face", "start": "half", "how": "mean", "baseline_arm": ""}
    r = demo.call("PUT", "/experiments/choices", body, ok=(409,)).json()
    assert r["error"] == "unreadable" and str(demo.root) not in r["message"]


def demo_name(d):
    return d.info["experiment"]["name"]


# ---------------------------------------------------------------- 5. EMA checkpoints stay inside the run folder


def test_a_checkpoint_link_pointing_outside_is_not_offered_or_used(demo, tmp_path):
    a = demo.arms["rank 32"][0]
    fa = folder_of(demo, a)
    outside = tmp_path / "elsewhere.safetensors"
    outside.write_bytes((fa / f"{fa.name}_000100.safetensors").read_bytes())
    link = fa / f"{fa.name}_000400.safetensors"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("this OS does not let the test make a link")
    opts = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    assert f"{a}::{link.name}" not in opts["checkpoints"]
    assert link.name not in {f["name"] for f in opts["files"]}
    job = demo.call("POST", f"/runs/{a}/ema", {"files": "checkpoints", "confirm": True}, ok=(202,)).json()["job"]
    assert wait_job(demo, job["id"])["result"]["report"]["steps"] == [100, 200, 300]
    demo.call("POST", f"/runs/{a}/ema", {"files": [f"{a}::{fa.name}_000100.safetensors", f"{a}::{link.name}"],
                                         "confirm": True}, ok=(404,))


# ---------------------------------------------------------------- 6-8. network paths, local HF folders, leftovers


def no_unc_lookups(monkeypatch):
    for name in ("exists", "is_file", "is_dir", "stat"):
        real = getattr(Path, name)

        def guard(self, *a, _real=real, **k):
            if webui.network_path_text(str(self)):
                raise AssertionError(f"a network path was looked up: {self}")
            return _real(self, *a, **k)

        monkeypatch.setattr(Path, name, guard)


def test_network_paths_in_a_local_record_are_never_looked_up(demo):
    keys = soup_keys(demo)
    rec = demo.ui.resolver.resolve(demo.arms["rank 16"][0]).record
    with pytest.MonkeyPatch.context() as mp:  # (its own: the demo fixture's patches stay)
        mp.setitem(rec["config_all"], "face_refs", ["\\\\nas\\share\\face.png"])
        no_unc_lookups(mp)
        out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
        assert "network path" in out["refusal"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(rec["config_all"], "output_dir", "//nas/share/out")
        no_unc_lookups(mp)
        out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
        assert "network path" in out["refusal"] and "output folder" in out["refusal"]


def test_a_file_resolving_outside_the_folder_is_not_offered_or_used(demo, monkeypatch):
    """contained() says no (as for a link or junction leading out): not listed, not averaged (no link needed)."""
    a = demo.arms["rank 32"][1]
    fa = folder_of(demo, a)
    out_name = f"{fa.name}_000200.safetensors"
    real = compareroutes.contained
    monkeypatch.setattr(compareroutes, "contained",
                        lambda root, rel, *x, **k: None if rel == out_name else real(root, rel, *x, **k))
    opts = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    assert f"{a}::{out_name}" not in opts["checkpoints"] and out_name not in {f["name"] for f in opts["files"]}
    job = demo.call("POST", f"/runs/{a}/ema", {"files": "checkpoints", "confirm": True}, ok=(202,)).json()["job"]
    assert wait_job(demo, job["id"])["result"]["report"]["steps"] == [100, 300]


def test_a_local_hugging_face_model_folder_must_be_there(demo, monkeypatch):
    keys = soup_keys(demo)
    rec = demo.ui.resolver.resolve(demo.arms["rank 16"][0]).record
    monkeypatch.setitem(rec["config_all"], "model_source", "hf")
    monkeypatch.setitem(rec["config_all"], "model_path", str(demo.root / "gone" / "model"))
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert "model_path" in out["refusal"] and "not on this PC" in out["refusal"]
    assert webui.local_model_path_text("C:\\models\\x") and webui.local_model_path_text("./x")
    assert not webui.local_model_path_text("black-forest-labs/FLUX.1-dev")


def test_leftover_settings_are_cleared_and_a_fine_tune_refused(demo, monkeypatch):
    src = demo.arms["rank 16"][0]
    run = demo.ui.resolver.resolve(src)
    recs = demo.ui.resolver.history_index().records
    files = [str(folder_of(demo, rid) / f"{folder_of(demo, rid).name}.safetensors") for rid in demo.arms["rank 16"]]
    monkeypatch.setitem(run.record["config_all"], "resume_from", files[0])
    monkeypatch.setitem(run.record["config_all"], "block_audit_every", 2)
    cfg = webui.soup_run_config(run.record, recs, files, 16, "1.0")["config"]
    assert cfg.resume_from == "" and cfg.block_audit_every == 0 and not cfg.race and cfg.sample_model_path == ""
    cfg.validate()  # (what the classic switch would have refused now passes)
    monkeypatch.setitem(run.record["config_all"], "finetune", True)
    with pytest.raises(webui.RunRefused, match="fine-tune"):
        webui.soup_run_config(run.record, recs, files, 16, "1.0")


# ---------------------------------------------------------------- 9. step detection by the record's job


def test_files_and_checkpoints_agree_in_a_renamed_folder(demo, monkeypatch):
    a = demo.arms["rank 16"][2]
    fa = folder_of(demo, a)
    renamed = fa.with_name(fa.name + "-copy")
    fa.rename(renamed)
    run = demo.ui.resolver.resolve(a)
    monkeypatch.setattr(run, "disk_folder", lambda: renamed, raising=False)
    real_resolve = demo.ui.resolver.resolve
    monkeypatch.setattr(demo.ui.resolver, "resolve", lambda rid: run if rid == a else real_resolve(rid))
    row = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    steps = {f["name"]: f["step"] for f in row["files"] if f["kind"] == "step"}
    assert sorted(steps.values()) == [100, 200, 300]
    assert sorted(k.split("::")[1] for k in row["checkpoints"]) == sorted(steps)


# ---------------------------------------------------------------- 10-11. memory guard, a report that breaks


def test_average_now_refuses_files_too_big_for_memory(demo, monkeypatch):
    monkeypatch.setattr(compareroutes, "MEMORY_SHARE", 1e-12)
    keys = soup_keys(demo)
    r = demo.call("POST", "/compare/soup", {"files": keys[:2], "confirm": True}, ok=(409,)).json()
    assert "memory" in r["message"] and not demo.ui.average_jobs.recent()
    a = demo.arms["rank 32"][0]
    demo.call("POST", f"/runs/{a}/ema", {"files": "checkpoints", "confirm": True}, ok=(409,))


def test_a_report_that_cannot_be_read_still_reports_the_file(demo, monkeypatch):
    from rulztrainer import soup

    monkeypatch.setattr(soup, "describe", lambda rep: (_ for _ in ()).throw(KeyError("agreement")))
    job = demo.call("POST", "/compare/soup", {"files": soup_keys(demo)[:2], "confirm": True}, ok=(202,)).json()["job"]
    job = wait_job(demo, job["id"])
    assert job["state"] == "done" and job["result"]["file"].endswith(".safetensors")
    assert "could not be read" in job["result"]["text"]


# ---------------------------------------------------------------- 12-13. the small ones and bad keys


def test_small_ones(demo, monkeypatch):
    body = {"name": demo_name(demo), "metric": "face", "start": 10 ** 30, "how": "mean", "baseline_arm": ""}
    demo.call("PUT", "/experiments/choices", body, ok=(400,))
    recs = demo.ui.resolver.history_index().records
    exp = [r for r in recs if history.experiment_of(r)[0] == demo_name(demo)]
    monkeypatch.setitem(exp[0], "started", "yesterday")
    assert demo.call("GET", "/experiments").json()["experiments"]
    # settings: a secret by its name is hidden, and a difference the scrub hides is said
    a, b = demo.arms["rank 16"][0], demo.arms["rank 32"][0]
    real = demo.hooks.record_config

    def with_secret(rec, recs_):
        data, notrec = real(rec, recs_)
        n = 1 if rec is demo.ui.resolver.resolve(a).record else 2
        return {**data, "hf_token": f"plain{n}", "note": "x" + "ab" * 20 + str(n) * 8}, notrec

    demo.hooks.record_config = with_secret
    rows = {r["setting"]: r for r in demo.call("GET", f"/compare/settings?runs={a},{b}").json()["rows"]}
    assert rows["hf_token"]["values"] == ["<hidden>", "<hidden>"] and rows["hf_token"]["hidden_difference"]
    assert "plain1" not in json.dumps(rows)


def test_bad_keys_and_a_run_without_a_record(demo, monkeypatch):
    a = demo.arms["rank 32"][1]
    fa = folder_of(demo, a)
    good = f"{a}::{fa.name}_000100.safetensors"
    for bad in (f"{a}::../x.safetensors", f"{a}::C:evil.safetensors", "C:\\x.safetensors"):
        demo.call("POST", "/compare/soup", {"files": [good, bad], "confirm": True}, ok=(400, 404))
        demo.call("POST", f"/runs/{a}/ema", {"files": [good, bad], "confirm": True}, ok=(400, 404))
    # an alias of the same run (its local id) naming the same file: the same file twice
    alias = demo.ui.resolver.local_id(fa)
    if alias and alias != a:
        demo.call("POST", "/compare/soup", {"files": [good, f"{alias}::{fa.name}_000100.safetensors"],
                                            "confirm": True}, ok=(400,))
    # settings of a run whose record is None: its config file instead, or left out
    b = demo.arms["rank 16"][0]
    run = demo.ui.resolver.resolve(b)
    real_resolve = demo.ui.resolver.resolve
    monkeypatch.setattr(run, "record", None, raising=False)
    monkeypatch.setattr(demo.ui.resolver, "resolve", lambda rid: run if rid == b else real_resolve(rid))
    out = demo.call("GET", f"/compare/settings?runs={a},{b}", ok=(200, 409)).json()
    assert "rows" in out or out.get("error") == "state"
