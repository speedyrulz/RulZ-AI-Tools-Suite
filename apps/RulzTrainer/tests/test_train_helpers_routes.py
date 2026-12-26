"""The Train page's helper buttons (parity release 4.105.0, slices E and F; rulztrainer/app/helperroutes.py): the four
previews, Scan dataset, Download / verify model, Download now and the probe prompt presets, on a fresh FastAPI app whose
files all live in the test's temporary folder. Every classic function is a fake handed in through Hooks.classic: no model
is loaded, no GPU is touched, nothing leaves this machine."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer.app import api, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
HF_SOURCE = "Hugging Face repo / diffusers folder"
FILE_SOURCE = "Single safetensors files (ComfyUI)"


def jpg(path: Path, color=(200, 30, 30), size=(40, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")
    return path


class World:
    """The new UI mounted over fakes of the classic page's functions. `calls` records what each fake got."""

    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.root = tmp / "app"
        self.root.mkdir(parents=True, exist_ok=True)
        self.calls: list[tuple] = []
        self.claims: list[tuple] = []
        self.refuse_gpu: str | None = None
        self.gate = threading.Event()  # a fake that waits on it holds its job running
        self.gate.set()
        self.progress = {"text": "", "frac": None, "active": False}
        monkeypatch.setattr(webui, "PROBE_PRESETS_FILE", tmp / "probe_presets.json")
        self.fakes = {
            "ROOT": self.root, "_task_progress": self.progress,
            "analyse_and_preview": self.analyse, "face_preview": self.faces, "body_preview": self.body,
            "scan_dataset": self.scan, "download_model": self.dl_model, "download_files": self.dl_files,
            "hf_scrub": lambda t: str(t).replace("hf_SECRET", "<token>"),
            "look_gpu_claim": self.gpu_claim, "look_gpu_release": lambda tok: self.claims.append(("release", tok)),
            "load_probe_presets": webui.load_probe_presets, "save_probe_presets": webui.save_probe_presets,
        }
        self.app = FastAPI()
        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"), history_root=lambda: tmp / "history",
                          form_factory=webui.headless_form, draft_file=tmp / ".webui_draft.json",
                          gpus=lambda: ["cpu"], app_root=self.root, classic=lambda name: self.fakes.get(name))
        self.hooks = hooks
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names={"mypc"})
        self.client = TestClient(self.app, base_url=BASE, client=HERE)
        self.token = self.ui.tokens.issue()

    # ---- the fakes
    def gpu_claim(self, device):
        self.claims.append(("claim", device))
        if self.refuse_gpu:
            return self.refuse_gpu, None
        return None, f"tok-{device}"

    def analyse(self, cfg_dict, what):
        self.calls.append(("analyse", what, cfg_dict))
        self.gate.wait(5)
        folder = self.root / "output" / ("_regions" if what == "regions" else "_crops")
        name = "region" if what == "regions" else "crop"
        p0, p1 = jpg(folder / f"{name}_0.jpg"), jpg(folder / f"{name}_1.jpg", (30, 200, 30))
        return f"2 of 3 images have a face ({what}).", [(str(p0), "face_crop of a.png: x"), (str(p1), "bust_crop")]

    def faces(self, paths, provider, det_size, model):
        self.calls.append(("faces", list(paths), provider, det_size, model))
        folder = self.root / "output" / "_face_refs"
        return "1 of 2 reference images have a face.", [(str(jpg(folder / "ref_0.jpg")), "a.png: 1 face(s)"),
                                                         ("", "b.png: NO FACE FOUND")]

    def body(self, paths, backend, sam3, device, score, nlf):
        self.calls.append(("body", list(paths), backend, sam3, device, score, nlf))
        self.gate.wait(5)
        return f"{len(paths)} of {len(paths)} body references have a usable pose."

    def scan(self, cfg):
        self.calls.append(("scan", cfg.trigger_word))
        photo = jpg(self.tmp / "photos" / "p1.jpg", size=(800, 600))
        return "2 images. Buckets: {'1024x768': 2}. Images without caption: 1.", [(str(photo), "a woman"), (str(photo), "")]

    def dl_model(self, model_path, arch):
        self.calls.append(("dl_model", model_path, arch))
        return f"Ready: {self.tmp / 'models' / 'm'}"

    def dl_files(self, cfg):
        self.calls.append(("dl_files", cfg.model_source))
        return "Download failed: 401 with hf_SECRET at https://x.example/y"

    # ---- the calls
    def headers(self, token=True):
        h = {"content-type": "application/json"}
        if token:
            h[security.TOKEN_HEADER] = self.token
        return h

    def post(self, route, body=None, **kw):
        return self.client.post("/api/v1" + route, content=json.dumps({} if body is None else body).encode(),
                                headers={**self.headers(), **kw.get("headers", {})})

    def get(self, route):
        return self.client.get("/api/v1" + route)

    def change(self, changes: dict):
        d = self.ui.draft()
        r = self.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": changes},
                              headers={security.TOKEN_HEADER: self.token})
        assert r.status_code == 200, r.text
        return r.json()

    def wait(self, job_id, timeout=10):
        view = self.ui.helper_jobs().wait(job_id, timeout)
        assert view is not None and view["state"] != "running", view
        return view


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def start(w: World, route: str, body=None, status=200):
    r = w.post(route, body)
    assert r.status_code == status, r.text
    return r.json()


def finished(w: World, route: str, body=None):
    job = start(w, route, body)["job"]
    return w.wait(job["id"])


# ---------------------------------------------------------------- previews


def test_crops_preview_is_a_job_with_pictures_and_cleans_the_old_ones(w):
    stale = jpg(w.root / "output" / "_crops" / "crop_9.jpg")
    other = w.root / "output" / "_crops" / "notes.txt"
    other.write_text("keep", encoding="utf-8")
    w.change({"crop_augment": "face+bust"})
    job = finished(w, "/train/checks/previews/crops")
    assert job["state"] == "done" and job["kind"] == "crops"
    assert job["result"]["text"] == "2 of 3 images have a face (crops)."
    assert [p["caption"] for p in job["result"]["pictures"]] == ["face_crop of a.png: x", "bust_crop"]
    assert all(p["has"] for p in job["result"]["pictures"])
    assert w.calls[0][0:2] == ("analyse", "crops") and w.calls[0][2]["crop_augment"] == "face+bust"
    assert not stale.exists() and other.exists()  # (the older picture of the same family goes, nothing else)
    r = w.get(f"/train/checks/jobs/{job['id']}/picture/1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert Image.open(__import__("io").BytesIO(r.content)).size == (40, 30)


def test_region_preview_reads_the_drafts_weights_at_the_click(w):
    w.change({"face_loss_weight": 3.5, "region_weights": True})
    job = finished(w, "/train/checks/previews/regions")
    assert job["state"] == "done" and w.calls[0][1] == "regions"
    assert w.calls[0][2]["face_loss_weight"] == 3.5
    assert (w.root / "output" / "_regions" / "region_0.jpg").is_file()


def test_a_picture_outside_the_output_folder_has_no_number_to_fetch(w):
    outside = jpg(w.tmp / "elsewhere" / "crop_0.jpg")
    w.fakes["analyse_and_preview"] = lambda cfg, what: ("one", [(str(outside), "outside"), ("", "none")])
    job = finished(w, "/train/checks/previews/crops")
    assert [p["has"] for p in job["result"]["pictures"]] == [False, False]
    assert w.get(f"/train/checks/jobs/{job['id']}/picture/0").status_code == 404


def test_face_preview_needs_references_and_passes_the_face_settings(w):
    r = w.post("/train/checks/previews/faces")
    assert r.status_code == 409 and r.json()["error"] == "nothing" and r.json()["message"] == "No reference images listed."
    w.change({"face_refs": "a.png\nb.png", "face_det_size": 512, "face_model": "antelopev2"})
    job = finished(w, "/train/checks/previews/faces")
    assert job["state"] == "done" and w.calls[0] == ("faces", ["a.png", "b.png"], "cpu", 512, "antelopev2")
    assert [p["has"] for p in job["result"]["pictures"]] == [True, False]
    assert job["result"]["pictures"][1]["caption"] == "b.png: NO FACE FOUND"
    assert w.claims == []  # (the CPU provider needs no claim)


def test_body_check_needs_references_and_passes_the_body_settings(w):
    r = w.post("/train/checks/previews/body")
    assert r.status_code == 409 and r.json()["message"] == "No body reference images listed."
    w.change({"body_refs": "x.png", "body_score": "proportions", "body_backend": "mediapipe"})
    job = finished(w, "/train/checks/previews/body")
    assert job["result"]["text"] == "1 of 1 body references have a usable pose."
    assert w.calls[0] == ("body", ["x.png"], "mediapipe", "facebook/sam3", "cuda:0", "proportions", "")
    assert w.claims == []  # (the 2D skeleton on MediaPipe alone runs on the CPU)


def test_a_preview_that_raises_ends_failed_with_the_classic_error_text(w):
    def boom(cfg, what):
        raise RuntimeError("no face model: hf_SECRET")

    w.fakes["analyse_and_preview"] = boom
    job = finished(w, "/train/checks/previews/crops")
    assert job["state"] == "failed" and job["error"] == "Error: no face model: <token>"


def test_an_invalid_setting_is_refused_with_the_classic_words(w):
    w.change({"face_refs": "a.png"})

    def bad(_self=None):
        raise ValueError("lora_rank must be positive")

    w.ui.draft().config = bad
    r = w.post("/train/checks/previews/faces")
    assert r.status_code == 409 and r.json() == {"error": "invalid", "message": "A setting is invalid: lora_rank must be positive"}


def test_an_unknown_preview_and_a_body_with_content(w):
    assert w.post("/train/checks/previews/nope").status_code == 404
    assert w.post("/train/checks/previews/crops", {"x": 1}).status_code == 400


def test_the_progress_the_classic_function_reports_reaches_the_job(w):
    def slow(cfg, what):
        w.progress.update(text="Analysing faces 2/3", frac=2 / 3)
        w.gate.wait(5)
        return "done", []

    w.fakes["analyse_and_preview"] = slow
    w.gate.clear()
    job = start(w, "/train/checks/previews/crops")["job"]
    seen = None
    end = time.monotonic() + 5
    while time.monotonic() < end:
        seen = w.get(f"/train/checks/jobs/{job['id']}").json()["job"]
        if seen["text"] == "Analysing faces 2/3":
            break
        time.sleep(0.05)
    w.gate.set()
    assert seen["text"] == "Analysing faces 2/3" and seen["state"] == "running" and 0.6 < seen["progress"] < 0.7
    assert w.wait(job["id"])["state"] == "done"


# ---------------------------------------------------------------- the GPU


def test_a_gpu_face_provider_takes_the_classic_claim_and_lets_it_go(w):
    w.change({"face_refs": "a.png", "face_provider": "cuda"})
    job = finished(w, "/train/checks/previews/faces")
    assert job["state"] == "done"
    assert w.claims == [("claim", "cuda:0"), ("release", "tok-cuda:0")]


def test_which_gpu_the_settings_ask_for():
    from types import SimpleNamespace as NS

    from rulztrainer.app import helperroutes as h

    assert h.face_device(NS(face_provider="cpu")) is None
    assert h.face_device(NS(face_provider="cuda")) == "cuda:0"
    assert h.face_device(NS(face_provider="CUDA:1")) == "cuda:1"
    assert h.body_device(NS(body_device="cpu", body_score="appearance", body_backend="mediapipe")) is None
    for score in ("appearance", "anchored", "smplx", "smplx_ratio"):
        assert h.body_device(NS(body_device="cuda:1", body_score=score, body_backend="mediapipe")) == "cuda:1"
    assert h.body_device(NS(body_device="cuda", body_score="proportions", body_backend="mediapipe+sam3")) == "cuda:0"
    assert h.body_device(NS(body_device="cuda:1", body_score="proportions", body_backend="mediapipe")) is None
    assert h.body_device(NS(body_device="cuda:1", body_score="skeleton3d", body_backend="mediapipe+sam3")) is None


def test_a_busy_gpu_refuses_with_the_classic_text_and_runs_nothing(w):
    w.refuse_gpu = "Not started: cuda:0 is busy (training). Pick another GPU, or the CPU."
    w.change({"face_refs": "a.png", "face_provider": "cuda"})
    r = w.post("/train/checks/previews/faces")
    assert r.status_code == 409 and r.json() == {"error": "gpu_busy", "message": w.refuse_gpu}
    assert w.calls == [] and w.claims == [("claim", "cuda:0")]
    assert w.get("/train/checks/jobs").json()["jobs"] == []


def test_a_body_check_on_a_gpu_claims_it_when_the_score_uses_the_device(w):
    w.change({"body_refs": "x.png", "body_score": "appearance"})
    w.change({"body_device": "cuda:1"})
    job = finished(w, "/train/checks/previews/body")
    assert job["state"] == "done" and w.claims == [("claim", "cuda:1"), ("release", "tok-cuda:1")]


def test_a_body_check_that_runs_on_the_cpu_claims_nothing(w):
    w.change({"body_refs": "x.png", "body_score": "skeleton3d"})
    w.change({"body_device": "cuda:1"})
    assert finished(w, "/train/checks/previews/body")["state"] == "done"
    w.change({"body_score": "proportions", "body_backend": "mediapipe"})
    assert finished(w, "/train/checks/previews/body")["state"] == "done"
    assert w.claims == []


def test_a_failed_gpu_job_still_lets_the_claim_go(w):
    def boom(*a):
        raise RuntimeError("out of memory")

    w.fakes["face_preview"] = boom
    w.change({"face_refs": "a.png", "face_provider": "cuda"})
    job = finished(w, "/train/checks/previews/faces")
    assert job["state"] == "failed" and w.claims[-1] == ("release", "tok-cuda:0")


def test_a_failed_gpu_job_gives_the_memory_back_before_it_lets_the_claim_go(w):
    import gc
    import weakref

    class Scorer:  # (a stand-in for the face model)
        pass

    refs: list = []
    seen: list = []

    def boom(*a):
        scorer = Scorer()  # (a local of the failing frame: the traceback would keep it alive)
        refs.append(weakref.ref(scorer))
        raise RuntimeError("out of memory")

    def release(token):
        gc.collect()
        seen.append(refs[0]() is None)
        w.claims.append(("release", token))

    w.fakes["face_preview"] = boom
    w.fakes["look_gpu_release"] = release
    w.change({"face_refs": "a.png", "face_provider": "cuda"})
    job = finished(w, "/train/checks/previews/faces")
    assert job["state"] == "failed" and "out of memory" in job["error"]
    assert seen == [True]


def test_every_reference_face_is_listed_however_many_there_are(w):
    n = 40
    folder = w.root / "output" / "_face_refs"

    def many(paths, provider, det_size, model):
        return "40 reference images.", [(str(jpg(folder / f"ref_{i}.jpg")), f"r{i}.png: 1 face(s)") for i in range(n)]

    w.fakes["face_preview"] = many
    w.change({"face_refs": "a.png"})
    job = finished(w, "/train/checks/previews/faces")
    assert [p["caption"] for p in job["result"]["pictures"]] == [f"r{i}.png: 1 face(s)" for i in range(n)]
    assert all(p["has"] for p in job["result"]["pictures"])
    assert len(list(folder.glob("ref_*.jpg"))) == n  # (none of this run's own pictures is cleaned away)


def test_without_the_claim_functions_a_gpu_start_is_refused_not_run(w):
    w.fakes.pop("look_gpu_claim")
    w.change({"face_refs": "a.png", "face_provider": "cuda"})
    r = w.post("/train/checks/previews/faces")
    assert r.status_code == 503 and r.json()["error"] == "unavailable" and w.calls == []


def test_one_job_of_a_kind_at_a_time_and_a_refused_start_holds_no_gpu(w):
    w.change({"face_provider": "cuda"})
    w.gate.clear()
    first = start(w, "/train/checks/previews/crops")["job"]
    w.claims.clear()
    r = w.post("/train/checks/previews/crops")
    assert r.status_code == 409 and r.json()["error"] == "busy" and r.json()["job"]["id"] == first["id"]
    assert w.claims == []  # (refused before the claim)
    w.gate.set()
    assert w.wait(first["id"])["state"] == "done"
    assert finished(w, "/train/checks/previews/crops")["state"] == "done"  # (free again)


# ---------------------------------------------------------------- Scan dataset


def test_scan_dataset_gives_the_summary_and_small_pictures(w):
    w.change({"trigger_word": "sks"})
    job = finished(w, "/train/checks/scan")
    assert job["state"] == "done" and w.calls[0] == ("scan", "sks")
    assert job["result"]["text"].startswith("2 images. Buckets:")
    assert [p["caption"] for p in job["result"]["pictures"]] == ["a woman", "(no caption)"]
    r = w.get(f"/train/checks/jobs/{job['id']}/picture/0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert max(Image.open(__import__("io").BytesIO(r.content)).size) == 256  # (a thumbnail, not the 800 px photo)


def test_a_scan_picture_is_shown_as_training_reads_it(w):
    """The small pictures of Scan dataset are the dataset's own photos: a phone photo lay on its side, a cut-out PNG
    stood on black and a 16-bit scan had no picture at all."""
    import io

    import numpy as np

    exif = Image.Exif()
    exif[0x0112] = 6
    side, cut, grey = w.tmp / "side.jpg", w.tmp / "cut.png", w.tmp / "grey.png"
    Image.new("RGB", (1600, 1200), (200, 80, 40)).save(side, exif=exif)
    Image.new("RGBA", (800, 800), (0, 0, 0, 0)).save(cut)
    Image.fromarray(np.full((800, 1200), 0x8080, np.uint16)).save(grey)
    w.fakes["scan_dataset"] = lambda cfg: ("3 images", [(str(p), "x") for p in (side, cut, grey)])
    job = finished(w, "/train/checks/scan")
    answers = [w.get(f"/train/checks/jobs/{job['id']}/picture/{n}") for n in range(3)]
    got = [Image.open(io.BytesIO(r.content)).convert("RGB") if r.status_code == 200 else None for r in answers]
    assert [im and im.size for im in got] == [(192, 256), (256, 256), (256, 171)]
    assert np.asarray(got[1]).min() >= 250 and abs(int(np.asarray(got[2]).mean()) - 128) <= 2


def test_a_scan_picture_that_is_not_a_picture_is_not_served(w):
    secret = w.tmp / "notes.txt"
    secret.write_text("private", encoding="utf-8")
    w.fakes["scan_dataset"] = lambda cfg: ("1 image", [(str(secret), "x"), (str(w.tmp / "gone.png"), "y")])
    job = finished(w, "/train/checks/scan")
    for n in (0, 1):
        assert w.get(f"/train/checks/jobs/{job['id']}/picture/{n}").status_code == 404


def test_a_scan_of_a_missing_dataset_ends_failed(w):
    def missing(cfg):
        raise FileNotFoundError("Dataset dir not found: D:/nope")

    w.fakes["scan_dataset"] = missing
    job = finished(w, "/train/checks/scan")
    assert job["state"] == "failed" and job["error"] == "Error: Dataset dir not found: <path>"  # (no absolute path leaves the server)


# ---------------------------------------------------------------- downloads


def test_download_verify_runs_the_classic_function_on_the_models_family(w):
    w.change({"model_source": HF_SOURCE})
    job = finished(w, "/train/checks/download/model")
    assert job["state"] == "done" and job["result"]["ok"] is True and job["result"]["text"].startswith("Ready: ")
    assert w.calls[0][0] == "dl_model" and w.calls[0][1] == w.ui.draft().config().model_path and w.calls[0][2] == "moss_image"


def test_download_now_is_for_single_files_and_its_text_is_scrubbed(w):
    w.change({"model_source": HF_SOURCE})
    r = w.post("/train/checks/download/files")
    assert r.status_code == 409 and r.json()["error"] == "source"
    w.change({"model_source": FILE_SOURCE})
    job = finished(w, "/train/checks/download/files")
    assert job["state"] == "done" and job["result"]["ok"] is False
    assert job["result"]["text"] == "Download failed: 401 with <token> at https://x.example/y"
    assert "hf_SECRET" not in json.dumps(job)
    assert w.post("/train/checks/download/model").status_code == 409  # (the other button is for the repo source)


# ---------------------------------------------------------------- the jobs


def test_the_jobs_survive_a_reload_and_are_forgotten_after_ten_minutes(w):
    job = finished(w, "/train/checks/previews/crops")
    listed = w.get("/train/checks/jobs").json()
    assert listed["local"] is True and [j["id"] for j in listed["jobs"]] == [job["id"]]
    assert w.get(f"/train/checks/jobs/{job['id']}").json()["job"]["state"] == "done"
    assert w.get("/train/checks/jobs/nope").status_code == 404
    assert w.get(f"/train/checks/jobs/{job['id']}/picture/7").status_code == 404
    jobs = w.ui.helper_jobs()
    now = time.monotonic()
    jobs.clock = lambda: now + 601
    assert w.get(f"/train/checks/jobs/{job['id']}").status_code == 404


def test_the_reads_are_for_every_device_the_starts_are_this_pc_only(w):
    job = finished(w, "/train/checks/previews/crops")
    proxied = {"x-forwarded-for": "10.0.0.7"}
    assert w.client.get(f"/api/v1/train/checks/jobs/{job['id']}", headers=proxied).status_code == 200
    assert w.client.get("/api/v1/train/checks/jobs", headers=proxied).json()["local"] is False
    assert w.client.get(f"/api/v1/train/checks/jobs/{job['id']}/picture/0", headers=proxied).status_code == 200
    assert w.client.get("/api/v1/train/checks/probe-presets", headers=proxied).status_code == 200
    posts = ["/previews/crops", "/previews/regions", "/previews/faces", "/previews/body", "/scan", "/download/model",
             "/download/files", "/probe-presets", "/probe-presets/delete"]
    for route in posts:
        r = w.client.post("/api/v1/train/checks" + route, content=b"{}", headers={**w.headers(), **proxied})
        assert r.status_code == 403 and r.json()["error"] == "local_only", route
    registered = {p for m, p in security.LOCAL_ONLY_ROUTES if m == "POST" and p.startswith("/api/v1/train/checks")}
    assert registered == {"/api/v1/train/checks" + r for r in posts}


def test_a_start_needs_the_token(w):
    r = w.client.post("/api/v1/train/checks/scan", content=b"{}", headers={"content-type": "application/json"})
    assert r.status_code in (401, 403) and w.calls == []


def test_without_the_classic_functions_every_start_says_it_is_not_available(w):
    w.hooks.classic = None
    w.change({"face_refs": "a.png", "body_refs": "b.png", "model_source": HF_SOURCE})
    for route in ("/previews/crops", "/previews/faces", "/previews/body", "/scan", "/download/model"):
        r = w.post("/train/checks" + route)
        assert r.status_code == 503 and r.json()["error"] == "unavailable", route


# ---------------------------------------------------------------- probe prompt presets


def preset_keys(w, kind):
    return [(p["key"], p["mine"]) for p in w.get("/train/checks/probe-presets").json()["presets"][kind]]


def test_the_list_has_the_built_in_presets_then_your_own(w):
    keys = preset_keys(w, "face")
    assert ("portrait_plain", False) in keys and all(not m for _, m in keys)
    assert ("standing_plain", False) in preset_keys(w, "body")


def test_picking_a_preset_gives_the_prompt_with_the_drafts_trigger_and_subject(w):
    w.change({"trigger_word": "sks woman", "probe_subject": "a young woman"})
    r = w.post("/train/checks/probe-presets/apply", {"kind": "face", "key": "headshot_neutral"})
    assert r.status_code == 200
    assert r.json()["prompt"].startswith("sks woman, a close-up headshot of a young woman looking straight")
    assert r.json()["expect"] == "headshot"
    assert w.post("/train/checks/probe-presets/apply", {"kind": "body", "key": "headshot_neutral"}).status_code == 400
    assert w.post("/train/checks/probe-presets/apply", {"kind": "face", "key": "nope"}).status_code == 404


def test_save_replace_pick_and_delete_a_preset_of_your_own(w):
    w.change({"trigger_word": "sks", "probe_subject": "a woman", "probe_face_prompt": "sks, portrait of a woman, sunny",
              "probe_face_expect": "headshot"})
    r = w.post("/train/checks/probe-presets", {"kind": "face", "name": "  Sunny  day "})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["key"] == "my:face:Sunny day" and out["replaced"] is False
    assert out["template"] == "{trigger}, portrait of {subject}, sunny"
    assert out["message"] == "Saved the face probe preset 'Sunny day'"
    assert ("my:face:Sunny day", True) in [(p["key"], p["mine"]) for p in out["presets"]["face"]]
    saved = json.loads((w.tmp / "probe_presets.json").read_text(encoding="utf-8"))
    assert saved == [{"name": "Sunny day", "kind": "face", "template": "{trigger}, portrait of {subject}, sunny",
                      "expect": "headshot"}]
    # another trigger and subject: the preset fills in the new ones
    w.change({"trigger_word": "zed", "probe_subject": "a man"})
    got = w.post("/train/checks/probe-presets/apply", {"kind": "face", "key": "my:face:Sunny day"}).json()
    assert got == {"prompt": "zed, portrait of a man, sunny", "expect": "headshot"}
    # the same name again: replaced
    again = w.post("/train/checks/probe-presets", {"kind": "face", "name": "Sunny day"}).json()
    assert again["replaced"] is True and again["message"].startswith("Replaced the face probe preset")
    assert len(json.loads((w.tmp / "probe_presets.json").read_text(encoding="utf-8"))) == 1
    gone = w.post("/train/checks/probe-presets/delete", {"kind": "face", "key": "my:face:Sunny day"})
    assert gone.status_code == 200 and gone.json()["message"] == "Deleted the face probe preset 'Sunny day'"
    assert json.loads((w.tmp / "probe_presets.json").read_text(encoding="utf-8")) == []
    assert w.post("/train/checks/probe-presets/apply", {"kind": "face", "key": "my:face:Sunny day"}).status_code == 404


def test_preset_saves_are_checked(w):
    r = w.post("/train/checks/probe-presets", {"kind": "face", "name": "x"})  # no prompt written yet
    assert r.status_code == 409 and r.json()["message"] == "Write a face probe prompt first, then save it."
    w.change({"probe_face_prompt": "a photo"})
    assert w.post("/train/checks/probe-presets", {"kind": "face", "name": "  "}).status_code == 400
    assert w.post("/train/checks/probe-presets", {"kind": "face", "name": "n" * 81}).status_code == 400
    assert w.post("/train/checks/probe-presets", {"kind": "tail", "name": "n"}).status_code == 400
    assert w.post("/train/checks/probe-presets", {"kind": "face"}).status_code == 400
    assert w.post("/train/checks/probe-presets/delete", {"kind": "face", "key": "portrait_plain"}).status_code == 400
    assert w.post("/train/checks/probe-presets/delete", {"kind": "body", "key": "my:face:x"}).status_code == 400


def test_a_preset_file_that_cannot_be_written_is_said(w):
    w.change({"probe_face_prompt": "a photo"})
    w.fakes["save_probe_presets"] = lambda presets: False
    r = w.post("/train/checks/probe-presets", {"kind": "face", "name": "n"})
    assert r.status_code == 409 and r.json()["error"] == "save"


# ---------------------------------------------------------------- review fixes 2026-12-12


def test_no_absolute_path_leaves_the_server_in_a_job_text_or_error(w):
    spaced = w.tmp / "my app dir"
    w.root = spaced
    w.fakes["ROOT"] = spaced
    w.hooks.app_root = spaced
    outside = "C:\\Users\\Jane Doe\\models\\x"

    w.fakes["download_model"] = lambda model_path, arch: f"Ready: {spaced / 'models' / 'm'} (also {outside} and /home/jane doe/m/x)"
    w.change({"model_source": HF_SOURCE})
    job = finished(w, "/train/checks/download/model")
    text = job["result"]["text"]
    assert text.startswith("Ready: models") and str(spaced) not in text and "my app dir" not in text
    assert "Jane" not in text and "/home/jane" not in text and "<path>" in text
    # an error, with forward and back slashes, quoted and not, a folder with spaces, a POSIX one, a UNC one
    def boom(model_path, arch):
        # (an unquoted Windows path is taken to the end of its line: a folder name may hold spaces)
        raise RuntimeError(f"Failed: {str(spaced).replace(chr(92), '/')}/models/m is missing; see https://x.example/a/b\n"
                           f"'D:\\My Stuff\\a b' and /var/lib/x/y\n\\\\nas\\share\\x")

    w.fakes["download_model"] = boom
    job = finished(w, "/train/checks/download/model")
    assert job["state"] == "failed"
    for bad in ("my app dir", "My Stuff", "nas", "/var/lib", "D:", "C:"):
        assert bad not in job["error"], (bad, job["error"])
    assert "models/m is missing" in job["error"] and "https://x.example/a/b" in job["error"]
    # the listing and the single job say the same
    listed = w.get("/train/checks/jobs").json()["jobs"]
    assert all("my app dir" not in json.dumps(j) for j in listed)
    assert "my app dir" not in w.get(f"/train/checks/jobs/{job['id']}").text


def test_the_previews_and_the_scan_run_one_at_a_time_and_so_do_the_two_downloads(w):
    w.change({"face_refs": "a.png", "body_refs": "b.png"})
    w.gate.clear()
    first = start(w, "/train/checks/previews/crops")["job"]
    for route in ("/previews/regions", "/previews/faces", "/previews/body", "/scan", "/previews/crops"):
        r = w.post("/train/checks" + route)
        assert r.status_code == 409 and r.json()["error"] == "busy", route
        assert r.json()["job"]["id"] == first["id"] and r.json()["job"]["kind"] == "crops"
        assert "crops" in r.json()["message"]
    w.gate.set()
    assert w.wait(first["id"])["state"] == "done"
    assert finished(w, "/train/checks/previews/regions")["state"] == "done"  # (free again)
    # the downloads: one slot of their own, and not blocked by a preview
    w.change({"model_source": HF_SOURCE})
    hold = threading.Event()
    seen: list = []

    def slow_model(model_path, arch):
        seen.append(1)
        hold.wait(5)
        return "Ready: x"

    w.fakes["download_model"] = slow_model
    d1 = start(w, "/train/checks/download/model")["job"]
    w.change({"model_source": FILE_SOURCE})
    r = w.post("/train/checks/download/files")
    assert r.status_code == 409 and r.json()["job"]["id"] == d1["id"]
    assert finished(w, "/train/checks/scan")["state"] == "done"
    hold.set()
    assert w.wait(d1["id"])["state"] == "done"


def test_a_newer_preview_of_a_kind_takes_the_pictures_of_the_older_ones(w):
    old = finished(w, "/train/checks/previews/crops")
    assert len(old["result"]["pictures"]) == 2
    assert w.get(f"/train/checks/jobs/{old['id']}/picture/0").status_code == 200
    scan = finished(w, "/train/checks/scan")  # (another kind: not touched)
    new = finished(w, "/train/checks/previews/crops")
    again = w.get(f"/train/checks/jobs/{old['id']}").json()["job"]
    assert again["result"]["pictures"] == [] and again["result"]["note"] == "A newer preview replaced these pictures."
    assert again["result"]["text"] == old["result"]["text"]
    assert w.get(f"/train/checks/jobs/{old['id']}/picture/0").status_code == 404
    assert w.get(f"/train/checks/jobs/{new['id']}/picture/0").status_code == 200
    assert w.get(f"/train/checks/jobs/{scan['id']}/picture/0").status_code == 200
    # the regions pictures live in their own folder: a crops run leaves them alone
    reg = finished(w, "/train/checks/previews/regions")
    finished(w, "/train/checks/previews/crops")
    assert w.get(f"/train/checks/jobs/{reg['id']}/picture/0").status_code == 200


def test_two_saves_at_once_keep_both_presets(w):
    store: list = []
    guard = threading.Lock()

    def load():
        with guard:
            snapshot = [dict(p) for p in store]
        return snapshot

    def save(presets):
        time.sleep(0.15)  # (the classic writer is slow enough for the second request to read the old file)
        with guard:
            store[:] = [dict(p) for p in presets]
        return True

    w.fakes["load_probe_presets"], w.fakes["save_probe_presets"] = load, save
    w.change({"trigger_word": "sks", "probe_subject": "a woman", "probe_face_prompt": "sks, portrait of a woman",
              "probe_body_prompt": "sks, standing, a woman"})
    codes: list = []

    def go(kind, name):
        codes.append(w.post("/train/checks/probe-presets", {"kind": kind, "name": name}).status_code)

    threads = [threading.Thread(target=go, args=a) for a in (("face", "A"), ("body", "B"), ("face", "C"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert codes == [200, 200, 200]
    assert sorted((p["kind"], p["name"]) for p in store) == [("body", "B"), ("face", "A"), ("face", "C")]
    # deleting two at once keeps the rest
    codes.clear()
    ts = [threading.Thread(target=lambda k=k: codes.append(w.post("/train/checks/probe-presets/delete", {"kind": "face", "key": k}).status_code))
          for k in ("my:face:A", "my:face:C")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    assert codes == [200, 200] and [(p["kind"], p["name"]) for p in store] == [("body", "B")]