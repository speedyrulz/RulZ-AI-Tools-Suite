"""The picture and link of a run's end (notify_media.py): which picture is picked, what the small copy keeps, and when
they are attached. Temp folders and made-up pictures only: nothing goes to the network."""
import base64
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rulztrainer import notify as N
from rulztrainer import notify_media as M

PIL = pytest.importorskip("PIL")
from PIL import Image, PngImagePlugin  # noqa: E402


def put(folder, name, colour=(200, 10, 10), mtime=None, size=(8, 8)):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", size, colour).save(path)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def status(best_step, **kw):
    return {"likeness": {"best": 50.0, "best_step": best_step}, **kw}


def picked(job, *args, **kw):
    path = M.pick_picture(job, *args, **kw)
    return path.name if path else None


# ---- which picture

def test_the_best_probe_is_the_first_face_seed_of_the_best_step(tmp_path):
    for name in ("step000100_face_0.png", "step000200_face_1.png", "step000200_face_0.png", "step000200_body_0.png",
                 "step000200_check-hat_0.png", "step000300_face_0.png"):
        put(tmp_path / "probes", name)
    put(tmp_path / "samples", "step000300_0.png")
    assert picked(tmp_path, status(200)) == "step000200_face_0.png"
    (tmp_path / "status.json").write_text(json.dumps(status(100)), encoding="utf-8")
    assert picked(tmp_path) == "step000100_face_0.png"  # read from the folder when not given
    assert picked(tmp_path, status(100), best_step=300) == "step000300_face_0.png"  # the Fleet's newer record
    assert picked(tmp_path, status(100), best_step=999) == "step000100_face_0.png"  # not downloaded yet


def test_a_body_probe_stands_in_and_step_0_is_never_the_best(tmp_path):
    put(tmp_path / "probes", "step000200_body_0.png")
    put(tmp_path / "probes", "step000000_face_0.png")
    put(tmp_path / "samples", "step000200_0.png")
    assert picked(tmp_path, status(200)) == "step000200_body_0.png"
    assert picked(tmp_path, status(0)) == "step000200_0.png"  # step 0 is the model without the LoRA


def test_a_race_sends_the_winners_probe_never_another_configurations(tmp_path):
    for name in ("lr-low_step000200_face_0.png", "lr-high_step000200_face_0.png", "step000400_face_0.png"):
        put(tmp_path / "probes", name)
    put(tmp_path / "samples", "lr-low_step000200_0.png", mtime=1000)
    put(tmp_path / "samples", "lr-high_step000200_0.png", mtime=2000)
    assert picked(tmp_path, status(200, race={"winner": "lr-low"})) == "lr-low_step000200_face_0.png"
    assert picked(tmp_path, status(400, race={"winner": "lr-low"})) == "step000400_face_0.png"  # trained on alone
    by_score = {"winner": None, "best": {"lr-low": 41.0, "lr-high": 50.0}, "best_step": {"lr-low": 200, "lr-high": 200}}
    assert picked(tmp_path, status(200, race=by_score)) == "lr-high_step000200_face_0.png"
    # which configuration's it is cannot be told: no probe, the newest sample
    assert picked(tmp_path, status(200, race={})) == "lr-high_step000200_0.png"
    assert picked(tmp_path, status(200, race={"winner": "lr-low"}), best_step=999) == "lr-low_step000200_face_0.png"


def test_a_per_person_run_sends_a_persons_probe(tmp_path):
    put(tmp_path / "probes", "step000200_bob_face_0.png")
    put(tmp_path / "probes", "step000200_ann_face_0.png")
    assert picked(tmp_path, status(200)) == "step000200_ann_face_0.png"


def test_without_probes_it_is_the_first_prompt_of_the_newest_sample(tmp_path):
    put(tmp_path / "samples", "step000900_0.png", mtime=1000)  # an earlier run in the same folder
    put(tmp_path / "samples", "step000100_1.png", mtime=3000)
    put(tmp_path / "samples", "step000100_0.webp", mtime=2000)
    put(tmp_path / "samples", "step000100_0.png", mtime=2000)
    (tmp_path / "samples" / "step000100_0.mp4").write_bytes(b"clip")
    assert picked(tmp_path, {}) == "step000100_0.png"
    assert picked(tmp_path, status(100)) == "step000100_0.png"  # no probes at all


def test_a_video_only_run_and_an_empty_one_have_no_picture(tmp_path):
    (tmp_path / "video" / "samples").mkdir(parents=True)
    (tmp_path / "video" / "samples" / "step000100_0.mp4").write_bytes(b"clip")
    assert picked(tmp_path / "video", status(100)) is None
    assert picked(tmp_path / "gone", status(100)) is None
    assert M.picture_for(tmp_path / "gone") is None


def test_a_linked_file_is_never_sent(tmp_path):
    outside = put(tmp_path / "elsewhere", "private.png")
    (tmp_path / "job" / "samples").mkdir(parents=True)
    try:
        os.symlink(outside, tmp_path / "job" / "samples" / "step000100_0.png")
    except OSError:
        pytest.skip("no symlinks here")
    assert picked(tmp_path / "job", {}) is None


def test_an_edit_runs_prompt_sample_comes_before_its_edit_samples(tmp_path):
    for i, name in enumerate(("step000500_0.png", "step000500_1.png", "edit_IMG-kitchen_step000500_2.png",
                              "edit_IMG-hall_step000500_3.png")):  # written in this order: the edits are newest
        put(tmp_path / "samples", name, mtime=1000 + i)
    assert picked(tmp_path, {}) == "step000500_0.png"
    for i, name in enumerate(("lr-low_step000500_0.png", "lr-low_edit_IMG-hall_step000500_1.png",
                              "lr-high_step000500_0.png", "lr-high_edit_IMG-hall_step000500_1.png")):
        put(tmp_path / "race" / "samples", name, mtime=1000 + i)
    assert picked(tmp_path / "race", {"race": {"winner": "lr-low"}}) == "lr-low_step000500_0.png"
    # no sample prompts: the edit sample is the sample, and still only the winner's
    for i, name in enumerate(("lr-low_edit_a_step000500_0.png", "lr-high_edit_a_step000500_0.png")):
        put(tmp_path / "edits" / "samples", name, mtime=1000 + i)
    assert picked(tmp_path / "edits", {"race": {"winner": "lr-low"}}) == "lr-low_edit_a_step000500_0.png"


def sent_picture(got):
    """The colour of the picture local_media / fleet_media would send, None for none."""
    made = got["picture"]()
    return None if made is None else Image.open(io.BytesIO(made[1])).getpixel((0, 0))


def near(colour, want):
    return colour is not None and all(abs(a - b) < 8 for a, b in zip(colour, want))


OLD, NEW = (200, 10, 10), (10, 200, 10)


def test_a_run_that_rendered_nothing_never_sends_the_run_befores_picture(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    s = settings_with(f, send_pictures=True)
    job = tmp_path / "out" / "job"
    start = time.time() - 100
    put(job / "probes", "step000200_face_0.png", OLD, mtime=start - 3600)
    put(job / "samples", "step000200_0.png", OLD, mtime=start - 3600)
    (job / "status.json").write_text(json.dumps(status(200)), encoding="utf-8")
    os.utime(job / "status.json", (start - 3600, start - 3600))
    ended = {"kind": "run_failed", "source": "local", "job": "job"}
    # died before writing a status of its own
    assert sent_picture(M.local_media(s, f, ended, job, status(200), start)) is None
    (job / "status.json").write_text("{}", encoding="utf-8")  # wrote its own, rendered nothing
    assert sent_picture(M.local_media(s, f, ended, job, {}, start)) is None
    put(job / "samples", "step000100_0.png", NEW)
    assert near(sent_picture(M.local_media(s, f, ended, job, {}, start)), NEW)
    # carried on: its own status names a best probe rendered before the restart
    assert near(sent_picture(M.local_media(s, f, ended, job, status(200), start)), OLD)


def test_a_vast_run_never_sends_an_earlier_runs_files(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    s = settings_with(f, send_pictures=True)
    pulled = tmp_path / "pulls" / "4" / "job"
    start = time.time() - 100
    put(pulled / "probes", "step000200_face_0.png", OLD, mtime=start - 3600)
    put(pulled / "samples", "step000200_0.png", OLD, mtime=start - 3600)
    (pulled / "status.json").write_text(json.dumps(status(200, run_id="before")), encoding="utf-8")
    rec = {"key": "4-job", "run_id": "now", "started": start, "best_step": 200}
    fleet = SimpleNamespace(load_run=lambda key: rec, pull_folder=lambda r: pulled)
    ev = {"kind": "run_failed", "source": "fleet", "job": "job", "run": "4-job"}
    assert sent_picture(M.fleet_media(s, f, ev, lambda: fleet)) is None
    put(pulled / "samples", "step000100_0.png", NEW)
    assert near(sent_picture(M.fleet_media(s, f, ev, lambda: fleet)), NEW)


def test_nothing_of_a_path_on_this_pc_is_in_any_request(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    job = tmp_path / "SecretFolder" / "output" / "my_job"
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", str(job))
    (job / "samples").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(job / "samples" / "step000100_0.png", pnginfo=meta)
    M.set_address(f, "https://pc.tail0.ts.net:7870")
    channels = [{"id": k, "kind": k, "url": f"https://example.com/{k}", "events": ["run_finished"],
                 "send_pictures": True, "link": True} for k in ("ntfy", "discord", "webhook")]
    N.save(f, {"channels": channels})
    s = N.load(f)
    ev = N.run_end_event(job.name, {"done": True, "step": 5, "total": 5})  # as webui builds it
    sent = []
    opener = lambda req, timeout=None: sent.append(req) or SimpleNamespace(status=200, close=lambda: None)
    N.Notifier(lambda: s, opener=opener, threaded=False).post(ev, **M.local_media(s, f, ev, job, {}))
    assert len(sent) == 3
    for req in sent:
        everything = req.data + repr(req.header_items()).encode()
        if req.full_url.endswith("webhook"):
            everything += base64.b64decode(json.loads(req.data)["picture"]["base64"])
        for bad in ("SecretFolder", "output", tmp_path.name):
            assert bad.encode() not in everything


# ---- the small copy

def test_the_copy_is_a_small_upright_jpeg_without_any_metadata(tmp_path):
    im = Image.new("RGB", (3000, 1500), (10, 120, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # turn a quarter
    exif[0x010F] = "SecretCamera"
    src = tmp_path / "a.jpg"
    im.save(src, exif=exif, icc_profile=b"SecretProfile" * 4, comment=b"SecretComment")
    name, data, mime = M.prepare(src)
    assert (name, mime) == ("picture.jpg", "image/jpeg") and len(data) <= M.MAX_BYTES
    out = Image.open(io.BytesIO(data))
    assert out.format == "JPEG" and out.mode == "RGB" and out.size == (512, 1024)  # turned, longest side 1024
    assert not dict(out.getexif()) and not ({"exif", "icc_profile", "comment"} & set(out.info))
    assert b"Secret" not in data

    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "SecretPrompt")
    png = tmp_path / "b.png"
    Image.new("RGBA", (40, 20), (0, 0, 0, 0)).save(png, pnginfo=meta)
    data = M.prepare(png)[1]
    assert b"SecretPrompt" not in data
    out = Image.open(io.BytesIO(data))
    assert out.size == (40, 20) and min(out.getpixel((5, 5))) > 250  # clear pixels are white, not black


def test_the_copy_stays_under_the_size_cap(tmp_path, monkeypatch):
    src = tmp_path / "noise.png"
    Image.frombytes("RGB", (1200, 1200), os.urandom(1200 * 1200 * 3)).save(src)
    data = M.prepare(src)[1]
    assert len(data) <= M.MAX_BYTES
    monkeypatch.setattr(M, "MAX_BYTES", 100)
    assert M.prepare(src) is None


def test_a_broken_best_probe_falls_back_to_the_sample(tmp_path):
    (tmp_path / "probes").mkdir()
    (tmp_path / "probes" / "step000100_face_0.png").write_bytes(b"half a file")
    assert M.prepare(tmp_path / "probes" / "step000100_face_0.png") is None
    assert M.picture_for(tmp_path, status(100)) is None
    put(tmp_path / "samples", "step000100_0.png")
    assert M.picture_for(tmp_path, status(100))[0] == "picture.jpg"


# ---- when they are attached

def settings_with(path, **channel):
    N.save(path, {"channels": [{"id": "a", "kind": "ntfy", "url": "https://ntfy.sh/t", "events": list(N.EVENT_LABELS),
                                **channel}]})
    return N.load(path)


def test_the_link_needs_a_tailscale_address(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    assert M.run_link(f, "local:abc") == ""
    M.set_address(f, "https://pc.tail0.ts.net:7870/")
    assert M.run_link(f, "local:abc") == "https://pc.tail0.ts.net:7870/app/runs/local%3Aabc/pictures"
    assert M.run_link(f, "fleet:4242-a b").endswith("/app/runs/fleet%3A4242-a%20b/pictures")
    M.set_address(f, "")
    assert M.run_link(f, "local:abc") == ""
    N.write_key(f, M.URL_KEY, "https://pc.tail0.ts.net:7870")  # (no process to it: not a row)
    assert M.run_link(f, "local:abc") == ""


def test_the_link_goes_only_to_a_webui_that_still_runs(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    code = ("import sys; from rulztrainer import notify_media as M; "
            "M.set_address(sys.argv[1], 'https://other:7871'); print('up', flush=True); sys.stdin.readline()")
    other = subprocess.Popen([sys.executable, "-c", code, str(f)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, cwd=Path(__file__).resolve().parents[1])
    try:
        assert other.stdout.readline().strip() == "up"
        M.set_address(f, "https://mine:7870")
        assert M.run_link(f, "local:a").startswith("https://mine:7870/")
        M.set_address(f, "")  # this one stops: the other still serves
        assert M.run_link(f, "local:a").startswith("https://other:7871/")
    finally:
        other.communicate("\n", timeout=30)  # it ends without taking its address back, as a killed one does
    assert N.read_key(f, M.URL_KEY) and M.run_link(f, "local:a") == ""


def test_an_ended_webui_gets_no_link_while_its_start_time_can_still_be_read(tmp_path, monkeypatch):
    """Windows keeps that readable while a parent holds a handle to the process; only its exit code tells."""
    f = tmp_path / ".rulz_settings.json"
    M.set_address(f, "https://mine:7870")
    assert M.run_link(f, "local:a").startswith("https://mine:7870/")
    monkeypatch.setattr(M.storage, "pid_alive", lambda pid: False)
    assert M.run_link(f, "local:a") == ""


def test_a_local_run_gets_them_only_when_ticked_and_only_on_an_end(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    job = tmp_path / "out" / "job"
    put(job / "samples", "step000100_0.png")
    M.set_address(f, "https://pc.tail0.ts.net:7870")
    ended = {"kind": "run_finished", "source": "local", "job": "job"}
    assert M.local_media(settings_with(f), f, ended, job, {}) == {}
    s = settings_with(f, send_pictures=True, link=True)
    got = M.local_media(s, f, ended, job, {})
    assert got["picture"]()[2] == "image/jpeg"
    from rulztrainer.app import runs

    assert got["link"] == f"https://pc.tail0.ts.net:7870/app/runs/{runs.local_id(job).replace(':', '%3A')}/pictures"
    for kind in ("run_failed", "run_stopped"):
        assert set(M.local_media(s, f, {**ended, "kind": kind}, job, {})) == {"picture", "link"}
    for kind in ("run_slow", "queue_empty"):
        assert M.local_media(s, f, {**ended, "kind": kind}, job, {}) == {}
    assert M.local_media(settings_with(f, send_pictures=True, events=["queue_empty"]), f, ended, job, {}) == {}


def test_a_vast_run_sends_from_the_downloaded_files(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    M.set_address(f, "https://pc.tail0.ts.net:7870")
    pulled = tmp_path / "pulls" / "4" / "job"
    put(pulled / "probes", "step000300_face_0.png")
    (pulled / "status.json").write_text(json.dumps(status(200)), encoding="utf-8")  # (older than the record)
    fleet = SimpleNamespace(load_run=lambda key: {"key": key, "best_step": 300} if key == "4-job" else None,
                            pull_folder=lambda rec: pulled)
    s = settings_with(f, send_pictures=True, link=True)
    ev = {"kind": "run_done", "source": "fleet", "job": "job", "run": "4-job"}
    got = M.fleet_media(s, f, ev, lambda: fleet)
    assert got["picture"]()[0] == "picture.jpg"
    assert got["link"] == "https://pc.tail0.ts.net:7870/app/runs/fleet%3A4-job/pictures"
    assert M.fleet_media(s, f, {**ev, "run": "gone"}, lambda: fleet)["picture"]() is None
    for kind in ("run_lost", "run_started", "watch"):
        assert M.fleet_media(s, f, {**ev, "kind": kind}, lambda: fleet) == {}
    assert M.fleet_media(s, f, {"kind": "instance_down", "source": "fleet"}, lambda: fleet) == {}
    # an unreadable Fleet: the message still goes, without the picture
    sent = []
    n = N.Notifier(lambda: s, opener=lambda req, timeout=None: sent.append(req) or SimpleNamespace(status=200,
                   close=lambda: None), threaded=False)
    n.post(ev, **M.fleet_media(s, f, ev, lambda: 1 / 0))
    assert [r.get_method() for r in sent] == ["POST"]


def test_the_fleet_daemon_hands_the_same_media_to_its_notifier(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
    import rulz_fleet

    class Stop(SimpleNamespace):
        def sleep(self, _s):
            raise KeyboardInterrupt

    ev = {"seq": 2, "kind": "run_done", "source": "fleet", "job": "j", "run": "4-j", "instance": 4}
    posted = []
    monkeypatch.setattr(rulz_fleet, "time", Stop())
    monkeypatch.setattr(N, "load", lambda path: {"channels": [{"id": "a", "enabled": True, "events": ["fleet_run_done"],
                                                              "send_pictures": True}]})
    monkeypatch.setattr(N.Notifier, "post", lambda self, event, **media: posted.append((event["kind"], sorted(media))))
    monkeypatch.setattr(N, "FleetEventReader", lambda home: SimpleNamespace(poll=lambda: [ev]))
    fleet = SimpleNamespace(home=tmp_path, hold=lambda: True, release=lambda: None, step=lambda every: None,
                            events=lambda after=0: [], read=lambda: {"seq": 1, "settings": {"poll_every": 20}})
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(tmp_path / "no-launcher"))
    assert rulz_fleet.cmd_daemon(fleet, SimpleNamespace(every=None)) == 0
    assert posted == [("run_done", ["picture"])]
