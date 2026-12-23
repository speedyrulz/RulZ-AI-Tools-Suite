"""Speed fixes that must leave every answer as it was: what is kept is read again when its file changes, one decode or
one read serves several uses, and the WebUI starts from Python's compiled file. Counted (reads, parses, decodes,
waits), never timed."""
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_files as F  # noqa: E402
import rulz_fleet  # noqa: E402

import webui  # noqa: E402
from rulztrainer import config, dataset, idloss, ledger, pictures  # noqa: E402
from rulztrainer.app import jobs, runlist, runview  # noqa: E402


def counted(monkeypatch, owner, name):
    """Count the calls of owner.name, which still runs."""
    real, calls = getattr(owner, name), []

    def fn(*a, **k):
        calls.append(a)
        return real(*a, **k)

    monkeypatch.setattr(owner, name, fn)
    return calls


def replace(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- settings files


@pytest.mark.parametrize("text", ["a: 1\nb: [1, 2.5, yes, null]\n", "a: 'x\ty'\n", "", "- 1\n- b: 2\n",
                                  "when: 2026-12-01\nn: 1e-4\nm: 1.0e-4\n", yaml.safe_dump({"p": "caf\u00e9: #1"})])
def test_quick_yaml_reads_what_safe_load_reads(text):
    assert config.quick_yaml(text) == yaml.safe_load(text)


@pytest.mark.parametrize("text", ["a:\t1\n", "a: 1 \t# note\n", "a: [1", "\tb: 1", "a: b: c", "!!python/object:os.system x"])
def test_quick_yaml_refuses_what_safe_load_refuses(text):
    with pytest.raises(yaml.YAMLError):
        config.quick_yaml(text)


def test_a_runs_family_is_worked_out_once_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "_lt_archs", {})
    p = tmp_path / "config.yaml"
    p.write_text("model_arch: krea2\n", encoding="utf-8")
    parses = counted(monkeypatch, webui, "quick_yaml")
    assert webui._lt_config_arch(p) == webui._lt_config_arch(p) == config.TrainConfig.load(p).arch_name() == "krea2"
    assert len(parses) == 1
    replace(p, "model_arch: sdxl\n")
    assert webui._lt_config_arch(p) == "sdxl" and len(parses) == 2
    p.unlink()
    assert webui._lt_config_arch(p) == ""


# ---------------------------------------------------------------- the runs list


def test_folders_that_did_not_change_are_not_read_again(tmp_path, monkeypatch):
    res = SimpleNamespace(plain_local_id=lambda f: f"local:{Path(f).name}")
    lister = runlist.RunLister(res, SimpleNamespace(history_rows=None))
    folders = []
    for i in range(210):  # more than the whole settings kept at once
        d = tmp_path / f"job{i}"
        d.mkdir()
        (d / "config.yaml").write_text(f"job_name: job{i}\nmodel_arch: krea2\n", encoding="utf-8")
        (d / "status.json").write_text(json.dumps({"step": i, "total": 300, "done": True}), encoding="utf-8")
        folders.append(d)
    first = [lister.local_row(d, None, False) for d in folders]
    assert [r["step"] for r in first] == list(range(210))
    reads = counted(monkeypatch, jobs, "read_status")
    assert [lister.local_row(d, None, False) for d in folders] == first and not reads
    replace(folders[3] / "status.json", json.dumps({"step": 7, "total": 300, "done": True}))
    replace(folders[4] / "config.yaml", "job_name: other\nmodel_arch: krea2\n")
    again = [lister.local_row(d, None, False) for d in folders]
    assert again[3]["step"] == 7 and again[4]["job"] == "other" and len(reads) == 2
    lister.local_row(folders[5], folders[5], True)  # the live run is read each time
    lister.local_row(folders[5], folders[5], True)
    assert len(reads) == 4


def test_a_picture_with_a_clip_beside_it_is_still_a_clip(tmp_path, monkeypatch):
    d = tmp_path / "samples"
    d.mkdir()
    for n in ("step000010_0.png", "step000010_1.png", "step000010_1.webp", "step000010_2.png", "step000010_2.webp",
              "step000010_2.mp4"):
        (d / n).write_bytes(b"x")
    beside = runview._suffixes(tmp_path)
    assert {k: v for k, v in beside.items()} == {"step000010_0": 1, "step000010_1": 2, "step000010_2": 3}
    monkeypatch.setattr(runview, "_file_url", lambda run, rel: rel)
    asked = counted(monkeypatch, webui, "sample_media")
    hooks = SimpleNamespace(sample_media=lambda p: webui.sample_media(p))
    got = [runview._media(None, tmp_path, f"samples/step000010_{i}.png", hooks, beside) for i in range(3)]
    assert [(m["media"], Path(m["url"]).suffix) for m in got] == [("image", ".png"), ("clip", ".webp"), ("video", ".mp4")]
    assert len(asked) == 2  # the picture alone with its name is not looked up


# ---------------------------------------------------------------- a dataset's pictures


def test_the_picture_list_is_what_a_walk_with_pathlib_gives(tmp_path):
    root = tmp_path / "ds"
    names = ["a.jpg", "B.JPG", "b.png", "a b.webp", "a-1.png", ".hid.jpg", "noext", "v.mp4", "a/z.png", "a/b/c.png",
             "a-1/q.png", "ctl/a.jpg", "ctl/n/b.png", ".rulz_cache/t.png", "excluded_by_look/o.png",
             "a/.thumbs/x.png", "\u00e9.png", "sub.png/in.jpg", "a..png"]
    for n in names:
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_bytes(b"x")
    try:
        (tmp_path / "ext").mkdir()
        (tmp_path / "ext" / "far.png").write_bytes(b"x")
        os.symlink(tmp_path / "ext", root / "linkdir", target_is_directory=True)
        os.symlink(tmp_path / "ext" / "far.png", root / "link.png")
        os.symlink(tmp_path / "gone", root / "broken.png")
    except OSError:
        pass  # Windows without the right to make links

    def by_pathlib(control=None):
        return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in webui.IMAGE_EXTS
                and not dataset.skipped(p, root) and not (control and p.resolve().is_relative_to(control))]

    assert webui.list_dataset_images(str(root)) == by_pathlib()
    assert webui.list_dataset_images(str(root), "ctl") == by_pathlib((root / "ctl").resolve())


# ---------------------------------------------------------------- the classic page


def test_the_collector_is_as_it_was_after_a_page_is_built():
    assert gc.isenabled()
    with webui.collector_paused():
        assert not gc.isenabled()
    assert gc.isenabled()
    with pytest.raises(RuntimeError), webui.collector_paused():
        raise RuntimeError
    assert gc.isenabled()
    gc.disable()
    try:
        with webui.collector_paused():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_a_gallery_is_made_again_only_when_its_source_changes():
    g = webui.StepGallery.__new__(webui.StepGallery)
    g.source, sets, makes = None, [], []

    def set_(steps):
        g.source = None
        sets.append(steps)

    g.set = set_

    def make(samples, names):
        makes.append(samples)
        return {len(samples): ("", [])}

    g.follow((["a"], []), make)
    g.follow((["a"], []), make)  # another list, the same content
    assert len(makes) == 1
    g.follow((["a", "b"], []), make)
    assert len(makes) == 2 and sets[-1] == {2: ("", [])}
    g.set({})  # another run is shown: the same source draws again
    g.follow((["a", "b"], []), make)
    assert len(makes) == 3


def test_chart_points_reach_the_browser_as_the_same_json():
    pts = [[1, 0.5], [2, None]]
    assert json.dumps(webui.chart_points(pts)) == json.dumps(pts)


# ---------------------------------------------------------------- pictures


def test_a_picture_is_decoded_once_for_its_neighbouring_uses(tmp_path, monkeypatch):
    paths = []
    for i in range(5):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (40, 60, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    uses = [(p, s) for p in paths for s in ((32, 32), (48, 32))]
    plain = [np.asarray(dataset.load_image_fit(p, *s)) for p, s in uses]
    decodes = counted(monkeypatch, dataset, "upright_picture")
    shared = dataset.UprightPictures(p for p, _ in uses)
    for (p, s), want in zip(uses, plain):
        assert np.array_equal(np.asarray(dataset.load_image_fit(p, *s, None, shared)), want)
    assert len(decodes) == 5 and not shared.held  # nothing stays after the last use


def test_a_picture_that_cannot_be_read_fails_in_every_use(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(b"not a picture")
    shared = dataset.UprightPictures([p, p])
    for _ in range(2):
        with pytest.raises(OSError):
            shared.get(p)


def test_upright_keeps_a_picture_only_inside_the_block_and_never_a_changed_one(tmp_path, monkeypatch):
    p = tmp_path / "a.png"
    Image.new("RGB", (20, 10), (255, 0, 0)).save(p)
    opens = counted(monkeypatch, pictures.Image, "open")
    pictures.upright(p)
    pictures.upright(p)
    assert len(opens) == 2
    with pictures.keep_last():
        one = pictures.upright(p)
        one.paste((0, 0, 0), (0, 0, 20, 10))  # a caller may draw on its own
        assert pictures.upright(p).getpixel((0, 0)) == (255, 0, 0) and len(opens) == 3
        Image.new("RGB", (30, 10), (0, 0, 255)).save(p)
        os.utime(p, ns=(1, 1))
        assert pictures.upright(p).size == (30, 10) and len(opens) == 4
    pictures.upright(p)
    assert len(opens) == 5


def test_the_identity_loss_uses_the_landmarks_the_scorer_kept(monkeypatch):
    import torch

    seen, searched = [], []
    monkeypatch.setattr(idloss, "load_rgb", lambda p: p)
    monkeypatch.setattr(idloss, "embed_image", lambda e, im, kps: seen.append((im, kps)) or torch.ones(4))

    def faces(p):
        searched.append(p)
        return [SimpleNamespace(kps=f"kps-{p}")]

    refs = [("a", None), ("b", None)]
    idloss.reference_embeddings(None, SimpleNamespace(refs=refs, ref_kps=["kps-a", "kps-b"], faces=faces))
    assert not searched
    kept, seen[:] = list(seen), []
    idloss.reference_embeddings(None, SimpleNamespace(refs=refs, faces=faces))  # a scorer that kept none
    assert searched == ["a", "b"] and seen == kept


# ---------------------------------------------------------------- vast.ai


def test_the_looks_at_a_download_start_short_and_reach_the_poll(monkeypatch):
    waits, left = [], [6]

    class Remote:
        pass

    def ask(self, remote, verb, *a, **k):
        left[0] -= 1
        return None, {"state": "done" if left[0] < 0 else "running", "done": 0}

    monkeypatch.setattr(F._Retry, "ask", ask)
    F.fetch_signed(Remote(), lambda: "https://x", F.SENT + "/0123456789ab/f.bin", 10, "0" * 64, poll=5, sleep=waits.append)
    assert waits == [0.5, 1.0, 2.0, 4.0, 5, 5]


def test_a_folder_is_hashed_with_one_read_of_the_kept_sums(tmp_path, monkeypatch):
    d, home = tmp_path / "ds", tmp_path / "home"
    d.mkdir()
    home.mkdir()
    for i in range(12):
        (d / f"{i}.bin").write_bytes(bytes([i]) * 100)
    F.digest(d / "0.bin", home=home)
    reads, writes = counted(monkeypatch, F, "_read_cache"), counted(monkeypatch, F, "_write_cache")
    whole, files = F.tree_digest(d, home=home)
    assert len(reads) == 2 and len(writes) == 1
    assert len(json.loads(F.cache_path(home).read_text(encoding="utf-8"))) >= 12
    assert F.tree_digest(d, home=home)[0] == whole and len(writes) == 1
    assert [f["sha256"] for f in files] == [F.digest(f["path"], home=home) for f in files]


def test_a_cancelled_folder_keeps_what_was_hashed(tmp_path, monkeypatch):
    d, home = tmp_path / "ds", tmp_path / "home"
    d.mkdir()
    home.mkdir()
    for i in range(4):
        (d / f"{i}.bin").write_bytes(b"x" * 10)
    real, n = F.digest, []

    def digest(*a, **k):
        if len(n) == 2:
            raise F.Cancelled()
        n.append(1)
        return real(*a, **k)

    monkeypatch.setattr(F, "digest", digest)
    with pytest.raises(F.Cancelled):
        F.tree_digest(d, home=home)
    assert len(json.loads(F.cache_path(home).read_text(encoding="utf-8"))) == 2


def test_run_records_that_cannot_match_are_not_read_again(tmp_path, monkeypatch):
    fl = rulz_fleet.Fleet(tmp_path / "home")
    fl.runs_dir.mkdir(parents=True, exist_ok=True)
    old = time.time() - 60

    def put(i, **kw):
        p = fl.runs_dir / f"r{i}.json"
        replace(p, json.dumps({"key": f"r{i}", "instance": i % 2, "state": "done", "job": f"j{i}", **kw}))
        return p

    for i in range(10):
        os.utime(put(i), (old, old))
    want = {r["key"] for r in fl.runs(instance=1)}
    assert want == {f"r{i}" for i in range(1, 10, 2)}
    reads = counted(monkeypatch, fl, "_read_json")
    assert {r["key"] for r in fl.runs(instance=1)} == want and len(reads) == 5
    assert fl.runs(lost=True) == []
    os.utime(put(0, instance=1, lost_at=1, lost_intended="running"), (old + 5, old + 5))
    assert {r["key"] for r in fl.runs(instance=1)} == want | {"r0"}
    assert [r["key"] for r in fl.runs(lost=True)] == ["r0"]
    put(2, instance=1)  # written just now: never taken from memory
    assert "r2" in {r["key"] for r in fl.runs(instance=1)}
    put(2, instance=0)
    assert "r2" not in {r["key"] for r in fl.runs(instance=1)}


def test_a_kept_day_is_the_day_worked_out_afresh():
    days, t0 = ledger._Days(), time.mktime((2026, 3, 7, 12, 0, 0, 0, 0, -1))
    ts = [t0 + h * 1800 for h in range(400)]
    for t in ts + ts[::-7]:
        assert days.day(t) == ledger._day(t) and days.next_midnight(t) == ledger._next_midnight(t)


# ---------------------------------------------------------------- the start


def test_the_webuis_memory_plan_loads_no_torch_compile():
    code = ("import sys, rulztrainer.compiling as c; c.LAZY = {lazy}\n"
            "import rulztrainer.quant as q, torch\n"
            "print('torch._dynamo' in sys.modules, float(q.hadamard(4).abs().sum()))\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    out = [subprocess.run([sys.executable, "-c", code.format(lazy=lazy)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=300) for lazy in (True, False)]
    assert out[0].stdout.split()[0] == "False", out[0].stderr
    assert out[1].stdout.split()[0] == "True", out[1].stderr
    assert out[0].stdout.split()[1] == out[1].stdout.split()[1]


@pytest.mark.skipif(sys.platform != "win32", reason="run_webui.bat needs Windows")
@pytest.mark.parametrize("console", [True, False])
def test_run_webui_bat_starts_the_webui_module(tmp_path, console):
    """The real .bat in a folder of its own, with a stand-in webui.py: started as __main__ with its arguments, straight
    (--console) or through the real rulz_tray.py's command line."""
    app = tmp_path / "the app"
    app.mkdir()
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(app / "venv")], check=True, timeout=300)
    (app / "run_webui.bat").write_bytes((ROOT / "run_webui.bat").read_bytes())
    say = "import json, sys\nopen({!r}, 'w').write(json.dumps([__name__, sys.argv[1:]]))\n"
    (app / "webui.py").write_text(say.format("said.json"), encoding="utf-8")
    for stub in ("pystray", "PIL"):  # what the .bat looks for before it chooses the tray
        (app / f"{stub}.py").write_text("", encoding="utf-8")
    # the tray itself has its own tests (test_rulz_tray.py): here it only runs what it is given, as the real one does
    (app / "rulz_tray.py").write_text("import subprocess, sys\n"
                                      "subprocess.run(sys.argv[sys.argv.index('--') + 1:])\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("RULZ_CONSOLE", "PYTHONPATH")}
    subprocess.run(["cmd", "/c", "run_webui.bat", "7999", *(["--console"] if console else [])], cwd=app, env=env,
                   stdin=subprocess.DEVNULL, timeout=120)
    said = app / "said.json"
    end = time.monotonic() + 60
    while not (said.is_file() and said.stat().st_size) and time.monotonic() < end:
        time.sleep(0.2)
    name, argv = json.loads(said.read_text(encoding="utf-8"))
    assert name == "__main__" and argv == ["--port", "7999", "--open"]
    assert (app / "logs").is_dir() is not console  # the tray's way makes the log folder
