"""rulztrainer.app.estimates: the three lines under the Train summary (memory, time, disk) from made-up records, GPU
rows and run folders in a temporary folder. No GPU, no network, no real history."""
import copy
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from rulztrainer.app import estimates as E  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

GPU = [{"index": 0, "name": "Test GPU", "total": 24576}]
LEVELS = {"ok", "warn", "unknown"}


def cfg_of(**kw) -> TrainConfig:
    base = dict(job_name="est", steps=1000, device="cuda:0", output_dir="out")
    base.update(kw)
    return TrainConfig(**base)


def record(cfg: TrainConfig, *, seconds_per_step=2.0, wall_ratio=1.1, steps=400, job="done_run", folder=None, **over):
    full = cfg.to_dict()
    full.update(over)
    rec = {"id": job, "job": job, "arch": cfg.arch_name(), "state": "done", "config_all": full,
           "clock": {"rows": [[0, 0.0, 0.0], [steps, steps * seconds_per_step, steps * seconds_per_step * wall_ratio]]},
           "source": None}
    if folder is not None:
        rec["folder"] = str(folder)
    return rec


def shape_ok(out: dict) -> None:
    assert set(out) == {"vram", "time", "disk"}
    for line in out.values():
        assert set(line) == {"text", "level", "basis"} and line["level"] in LEVELS and isinstance(line["text"], str)


def test_time_uses_comparable_runs_only_and_gives_a_range():
    cfg = cfg_of()
    recs = [record(cfg, seconds_per_step=2.0, job="a"), record(cfg, seconds_per_step=3.0, job="b"),
            record(cfg_of(batch_size=4), seconds_per_step=9.0, job="other_batch"),
            record(cfg, seconds_per_step=1.0, job="short", steps=10)]  # (10 steps: too short a clock)
    out = E.estimate(cfg, None, records=recs, gpu_rows=GPU)
    shape_ok(out)
    t = out["time"]
    assert t["level"] == "ok" and "from 2 of your runs" in t["text"]
    # 1000 steps x 2.0 s x 1.1 = 2200 s = 37 min; x 3.0 s = 3300 s = 55 min
    assert "37 min to 55 min" in t["text"], t["text"]


def test_time_is_unknown_without_a_like_run_a_race_or_a_vast_record():
    cfg = cfg_of()
    assert E.estimate(cfg, None, records=[], gpu_rows=GPU)["time"]["level"] == "unknown"
    vast = record(cfg)
    vast["source"] = {"kind": "vast"}
    assert E.estimate(cfg, None, records=[vast], gpu_rows=GPU)["time"]["level"] == "unknown"
    racing = record(cfg)
    racing["clock_racers"] = ["a", "b"]
    assert E.estimate(cfg, None, records=[racing], gpu_rows=GPU)["time"]["level"] == "unknown"
    assert E.estimate(cfg_of(race=True), None, records=[record(cfg)], gpu_rows=GPU)["time"]["level"] == "unknown"


def test_time_covers_the_whole_run_set():
    cfg = cfg_of()
    recs = [record(cfg, seconds_per_step=2.0)]
    one = E.estimate(cfg, None, records=recs, gpu_rows=GPU)["time"]["text"]
    three = E.estimate(cfg, {"mode": "seeds", "seeds": "1-3"}, records=recs, gpu_rows=GPU)["time"]["text"]
    assert "37 min" in one and "1 h 50 min for 3 runs" in three, (one, three)


def test_memory_is_unknown_for_what_it_does_not_model_and_never_ok_from_the_table():
    for bad in (cfg_of(finetune=True), cfg_of(multi_gpu="data_parallel", devices=[0, 1]), cfg_of(race=True)):
        line = E.estimate(bad, None, records=[], gpu_rows=GPU)["vram"]
        assert line["level"] == "unknown", line
    assert E.estimate(cfg_of(), None, records=[], gpu_rows=[])["vram"]["level"] == "unknown"
    assert E.estimate(cfg_of(device="cpu"), None, records=[], gpu_rows=GPU)["vram"]["level"] == "unknown"
    assert E.estimate(cfg_of(device="cuda:3"), None, records=[], gpu_rows=GPU)["vram"]["level"] == "unknown"
    table = E.estimate(cfg_of(), None, records=[], gpu_rows=GPU)["vram"]
    assert table["level"] in ("unknown", "warn")  # (the Guide's table may warn, never says it fits)


def test_disk_sizes_come_from_a_like_runs_own_folder(tmp_path):
    cfg = cfg_of(steps=1000, save_every=250, keep_checkpoints=0, sample_every=0, save_state=False, output_dir=str(tmp_path))
    done = tmp_path / "old_run"
    done.mkdir()
    for step in (250, 500):
        (done / f"old_run_{step:06d}.safetensors").write_bytes(b"x" * 1000)
    (done / "old_run.safetensors").write_bytes(b"x" * 1000)
    rec = record(cfg, job="old_run")
    out = E.estimate(cfg, None, records=[rec], job_dir_of=lambda r, rs: done, gpu_rows=GPU,
                     free_bytes=lambda p: (10 * E.GIB, "T:"))
    d = out["disk"]
    assert d["level"] == "ok" and "5 checkpoints" in d["text"] and "10 GB free on T:" in d["text"], d
    # a run set of 3 is three times the size
    out3 = E.estimate(cfg, {"mode": "seeds", "seeds": "1-3"}, records=[rec], job_dir_of=lambda r, rs: done,
                      gpu_rows=GPU, free_bytes=lambda p: (10 * E.GIB, "T:"))
    assert "for 3 runs" in out3["disk"]["text"]


def test_disk_warns_above_80_percent_of_the_free_space(tmp_path):
    cfg = cfg_of(steps=100, save_every=50, sample_every=0, save_state=False, output_dir=str(tmp_path))
    done = tmp_path / "old_run"
    done.mkdir()
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1_000_000)
    rec = record(cfg, job="old_run")
    free = lambda p: (int(3 * 1_000_000 / 0.9), "T:")  # noqa: E731 - 3 files of 1 MB are 90% of it
    d = E.estimate(cfg, None, records=[rec], job_dir_of=lambda r, rs: done, gpu_rows=GPU, free_bytes=free)["disk"]
    assert d["level"] == "warn" and "80%" in d["text"], d


def test_disk_is_unknown_without_a_folder_to_measure(tmp_path):
    cfg = cfg_of(output_dir=str(tmp_path))
    d = E.estimate(cfg, None, records=[record(cfg)], job_dir_of=lambda r, rs: None, gpu_rows=GPU)["disk"]
    assert d["level"] == "unknown"


def test_estimate_never_raises():
    out = E.estimate(object(), {"mode": "seeds", "seeds": "x y"}, records=[{"config_all": 3}, 5, None],
                     job_dir_of=lambda r, rs: 1 / 0, gpu_rows=[None, 3])
    shape_ok(out)
    cfg = cfg_of()
    bad_records = [{"config_all": copy.deepcopy(cfg.to_dict()), "clock": {"rows": "nope"}, "arch": cfg.arch_name()}, {}]
    shape_ok(E.estimate(cfg, {"mode": "seeds", "seeds": "banana"}, records=bad_records, gpu_rows=GPU,
                        free_bytes=lambda p: 1 / 0))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def own_measured_record(tmp_path, monkeypatch):
    """The measured-run record is a temporary (empty) file: never the install's own."""
    from rulztrainer import measured

    monkeypatch.setattr(measured, "RECORD_FILE", tmp_path / "_vram_measured.json")


def test_a_failed_run_is_not_used_for_time_but_stopped_and_finished_are():
    cfg = cfg_of()
    for state, used in (("failed", False), ("error", False), ("stopped", True), ("finished", True), ("done", True)):
        rec = record(cfg, job="r")
        rec["state"] = state
        level = E.estimate(cfg, None, records=[rec], gpu_rows=GPU)["time"]["level"]
        assert (level == "ok") is used, state


def test_a_second_identical_request_reads_no_run_folder(tmp_path):
    cfg = cfg_of(steps=100, save_every=50, sample_every=0, save_state=False, output_dir=str(tmp_path))
    done = tmp_path / "old_run"
    done.mkdir()
    (done / "status.json").write_text("{}", encoding="utf-8")
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1000)
    rec = record(cfg, job="old_run")
    calls = []

    def resolver(r, rs):
        calls.append(r["id"])
        return done

    est, key = E.Estimator(), object()
    kw = dict(records=[rec], job_dir_of=resolver, gpu_rows=GPU, free_bytes=lambda p: (10 * E.GIB, "T:"),
              history_key=key)
    first = est.estimate(cfg, None, **kw)
    second = est.estimate(cfg, None, **kw)
    assert first == second and calls == ["old_run"]
    # a changed status.json is read again; so is a changed history (a new key)
    (done / "status.json").write_text('{"a": 1}', encoding="utf-8")
    import os
    st = (done / "status.json").stat()
    os.utime(done / "status.json", ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    est.estimate(cfg, None, **kw)
    assert calls == ["old_run", "old_run"]
    est.estimate(cfg, None, **{**kw, "history_key": object()})
    assert calls == ["old_run"] * 3
    # without a key nothing is kept
    est.estimate(cfg, None, **{**kw, "history_key": None})
    est.estimate(cfg, None, **{**kw, "history_key": None})
    assert len(calls) == 5


def test_the_measured_record_is_read_again_only_when_it_changed(tmp_path, monkeypatch):
    from rulztrainer import measured

    loads = []
    real = measured.load
    monkeypatch.setattr(measured, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    measured.RECORD_FILE.write_text("[]", encoding="utf-8")
    est = E.Estimator()
    est.measured()
    est.measured()
    assert len(loads) == 1
    measured.RECORD_FILE.write_text("[ ]  ", encoding="utf-8")  # (another size)
    est.measured()
    assert len(loads) == 2


def test_the_clock_is_measured_after_its_first_part():
    cfg = cfg_of()
    slow_start = record(cfg)
    slow_start["clock"] = {"rows": [[0, 0.0, 0.0], [20, 1000.0, 1100.0], [420, 1800.0, 2000.0]]}
    sps, ratio, steps = E.clock_rates(slow_start, 1000)  # (the whole clock would say 4.3 s a step)
    assert abs(sps - 2.0) < 0.01 and steps == 357 and 1.0 < ratio < 1.3
    smoke = record(cfg, steps=40)  # a 40-step smoke test measures nothing
    assert E.clock_rates(smoke, 1000) is None
    assert E.clock_rates(record(cfg, steps=200), 1000) is None  # 170 measured steps: under 200
    assert E.clock_rates(record(cfg, steps=400), 5000) is None  # 10% of a 5000-step run is 500 steps
    assert E.estimate(cfg, None, records=[smoke], gpu_rows=GPU)["time"]["level"] == "unknown"


def layered(cfg, **over):
    full = cfg.to_dict()
    full.update(over)
    return full


def test_disk_needs_the_same_trained_layers_and_a_finished_run(tmp_path):
    cfg = cfg_of(steps=100, save_every=50, sample_every=0, save_state=False, output_dir=str(tmp_path))
    done = tmp_path / "old_run"
    done.mkdir()
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1000)
    ask = dict(job_dir_of=lambda r, rs: done, gpu_rows=GPU, free_bytes=lambda p: (10 * E.GIB, "T:"))
    same = record(cfg, job="old_run")
    assert E.estimate(cfg, None, records=[same], **ask)["disk"]["level"] == "ok"
    for over in ({"lora_targets": ["attn"]}, {"lora_blocks": "0-5"}, {"still_lora_targets": ["ffn"]}):
        rec = record(cfg, job="old_run", **over)
        assert E.estimate(cfg, None, records=[rec], **ask)["disk"]["level"] == "unknown", over
    for state in ("failed", "error", "running"):
        rec = record(cfg, job="old_run")
        rec["state"] = state
        assert E.estimate(cfg, None, records=[rec], **ask)["disk"]["level"] == "unknown", state


def test_no_sample_prompts_means_no_sample_pictures(tmp_path):
    done = tmp_path / "old_run"
    (done / "samples").mkdir(parents=True)
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1000)
    (done / "samples" / "a.png").write_bytes(b"x" * 500)
    ask = dict(job_dir_of=lambda r, rs: done, gpu_rows=GPU, free_bytes=lambda p: (10 * E.GIB, "T:"))
    base = dict(steps=100, save_every=50, sample_every=50, save_state=False, output_dir=str(tmp_path))
    none = cfg_of(sample_prompts=[], **base)
    text = E.estimate(none, None, records=[record(none, job="old_run")], **ask)["disk"]["text"]
    assert "sample pictures" not in text
    some = cfg_of(sample_prompts=["a", "b"], **base)
    text = E.estimate(some, None, records=[record(some, job="old_run")], **ask)["disk"]["text"]
    assert "4 sample pictures" in text


def test_time_compares_the_sampling_probing_and_saving_overhead_and_layers():
    cfg = cfg_of(sample_prompts=["a"], sample_every=250, save_every=250, probe_every=0)
    ok = E.estimate(cfg, None, records=[record(cfg)], gpu_rows=GPU)["time"]["level"]
    assert ok == "ok"
    for over in ({"sample_prompts": []}, {"sample_every": 0}, {"sample_every": 25}, {"probe_every": 50},
                 {"save_every": 25}, {"lora_blocks": "0-5"}, {"lora_targets": ["attn"]}):
        level = E.estimate(cfg, None, records=[record(cfg, **over)], gpu_rows=GPU)["time"]["level"]
        assert level == "unknown", over
    near = record(cfg, sample_every=400, save_every=500)  # (within 2x)
    assert E.estimate(cfg, None, records=[near], gpu_rows=GPU)["time"]["level"] == "ok"


def test_a_dataset_without_resolutions_trains_at_the_runs_resolution():
    c = {"resolutions": [], "resolution": 1024, "datasets": [{"path": "a", "resolutions": [0.25]}, {"path": "b"}]}
    assert abs(E.largest_mp(c) - 1024 * 1024 / 1e6) < 1e-9
    c2 = {"resolutions": [0.5], "datasets": [{"path": "a", "resolutions": [0.25]}, {"path": "b"}]}
    assert E.largest_mp(c2) == 0.5


def test_seeds_text_that_does_not_parse_counts_as_one_run():
    """The seeds box holds any text (release 3b): text that does not parse is one run, the config still read."""
    cfg = cfg_of()
    recs = [record(cfg)]
    one = E.estimate(cfg, None, records=recs, gpu_rows=GPU)
    bad = E.estimate(cfg, {"mode": "seeds", "seeds": "1-"}, records=recs, gpu_rows=GPU)
    assert bad == one and one["time"]["level"] == "ok"
    three = E.estimate(cfg, {"mode": "seeds", "seeds": "1-3"}, records=recs, gpu_rows=GPU)
    assert three["time"]["text"] != one["time"]["text"]


def gpu_row(index: int, gb: int) -> dict:
    return {"index": index, "name": f"Test GPU {gb} GB", "util": 0, "used": 512.0, "total": float(gb * 1024)}


def test_the_guides_recommended_values_never_get_a_vram_warning():
    """A draft set up by the Guide on a fake GPU row (as tests/test_draft_guide.py does), every offer taken: the memory
    line never warns for each model the draft offers and each card size. No history, no measured rows: the Guide's
    table alone, which is what the Guide's own block swap comes from."""
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import webui

    from rulztrainer.app import draft as D

    problems = []
    for gb in (8, 12, 16, 24, 32, 48, 96):
        rows = [gpu_row(0, gb)]
        d = D.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda _l: None, gpus=lambda: ["cuda:0"],
                    gpu_stats=lambda rows=rows: copy.deepcopy(rows))
        presets = [v for v, _label in d.get()["fields"]["model_preset"]["options"]]
        for preset in presets:
            st, body = d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": preset}})
            assert st == 200, body
            st, body = d.guide_setup_checked(d.id, d.rev, "character", None)
            assert st == 200, body
            keys = [o["key"] for o in body["offers"] if not o["applied"]]
            if keys:
                st, body = d.guide_use_checked(d.id, d.rev, keys)
                assert st == 200, body
            try:
                cfg = d.config()
            except (TypeError, ValueError) as e:  # (measured 2026-12-11: none; a refusal here would hide a model)
                problems.append(f"{preset} on {gb} GB: the Guide's values give no config: {e}")
                continue
            line = E.estimate(cfg, None, gpu_rows=rows, measured_rows=lambda: [])["vram"]
            if line["level"] == "warn":
                problems.append(f"{preset} on {gb} GB: {line['text']} (block_swap {cfg.block_swap}, "
                                f"quant {cfg.transformer_quant})")
    assert not problems, "\n".join(problems)