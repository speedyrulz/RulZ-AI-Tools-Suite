import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import core_helpers as H  # noqa: F401
import numpy as np
import torch
from PIL import Image

from mqo import compare as C

EXAMPLES = Path(H.PROJECT) / "examples" / "minimax-h3-ref2va"


def good_job(**over):
    job = {
        "schema": "mqo/1", "kind": "job", "name": "c", "workflow": "wf.json", "model_node": "1",
        "compare": {
            "steps": 4, "seed": 11, "trial_steps": 2, "repeat_baseline_scene": "s1", "lpips_every": 2,
            "models": [
                {"tag": "bf16", "label": "Stock", "source": "hf:o/r/bf16.safetensors"},
                {"tag": "a", "source": "hf:o/r/a.safetensors", "sha256": "A" * 64},
                {"tag": "b", "source": "hf:o/r/b.safetensors", "required": False},
            ],
            "scenes": [{"id": "s1", "prompt": "one", "set": {"4": {"image": "a.png"}}},
                       {"id": "s2", "prompt": "two"}],
        },
    }
    job.update(over)
    return job


def with_compare(**changes):
    job = good_job()
    for k, v in changes.items():
        if v is None:
            job["compare"].pop(k, None)
        else:
            job["compare"][k] = v
    return job


class TestValidate(unittest.TestCase):
    def test_normalised_plan(self):
        p = C.validate_compare(good_job())
        self.assertEqual((p["steps"], p["seed"], p["trial_steps"], p["lpips_every"]), (4, 11, 2, 2))
        self.assertEqual(p["repeat_baseline_scene"], "s1")
        self.assertEqual([m["tag"] for m in p["models"]], ["bf16", "a", "b"])
        self.assertEqual([m["required"] for m in p["models"]], [True, True, False])
        self.assertEqual(p["models"][1]["sha256"], "a" * 64)
        self.assertEqual(p["models"][2]["label"], "b")
        self.assertIsNone(p["models"][0]["name"])
        self.assertEqual(p["scenes"][1], {"id": "s2", "prompt": "two", "set": {}})
        self.assertEqual(C.clip_count(p), 3 * 2 + 1)
        j = with_compare(repeat_baseline_scene=None, trial_steps=None, lpips_every=None)
        p2 = C.validate_compare(j)
        self.assertEqual((p2["trial_steps"], p2["lpips_every"], p2["repeat_baseline_scene"]), (0, 4, None))
        self.assertEqual(C.clip_count(p2), 6)

    def test_baseline_is_always_required(self):
        j = good_job()
        j["compare"]["models"][0]["required"] = False
        self.assertTrue(C.validate_compare(j)["models"][0]["required"])

    def test_errors(self):
        def bad(job, text=None):
            with self.assertRaises(ValueError) as cm:
                C.validate_compare(job)
            if text:
                self.assertIn(text, str(cm.exception))

        j = good_job(build={"targets": []})
        bad(j, "build or recipe")
        bad(good_job(recipe="r.json"), "build or recipe")
        bad({"compare": "x"})
        bad(with_compare(models=[good_job()["compare"]["models"][0]]), "at least 2")
        bad(with_compare(steps=True), "steps")
        bad(with_compare(steps=0), "steps")
        bad(with_compare(seed="1"), "seed")
        bad(with_compare(trial_steps=-1), "trial_steps")
        bad(with_compare(lpips_every=0), "lpips_every")
        bad(with_compare(repeat_baseline_scene="nope"), "repeat_baseline_scene")
        bad(with_compare(scenes=[]), "scenes")
        for field, value, text in (("tag", "a b", "tag"), ("tag", "x" * 41, "tag"), ("tag", "BF16", "duplicate"),
                                   ("tag", "bf16_REPEAT", "reserved"), ("source", "", "source"),
                                   ("sha256", "abc", "sha256"), ("required", "yes", "required"),
                                   ("name", "a/b.safetensors", "name"), ("set", [], "set"),
                                   ("set", {"4": "x"}, "set"), ("set", {"4": {"x": object()}}, "JSON")):
            j = good_job()
            j["compare"]["models"][1][field] = value
            bad(j, text)
        for field, value, text in (("id", "s 1", "scene id"), ("id", "S1", "duplicate"), ("prompt", " ", "prompt"),
                                   ("set", [], "set"), ("set", {"4": "x"}, "set"), ("set", {"4": {"x": object()}}, "JSON")):
            j = good_job()
            j["compare"]["scenes"][1][field] = value
            bad(j, text)

    def test_floor_plan(self):
        p = C.validate_compare(good_job())
        self.assertEqual((p["floor_scene"], p["floor_seed"]), (None, None))
        p = C.validate_compare(with_compare(floor_scene="S2"))  # matched ignoring case, default seed + 1
        self.assertEqual((p["floor_scene"], p["floor_seed"]), ("s2", 12))
        p = C.validate_compare(with_compare(floor_scene="s1", floor_seed=-4))
        self.assertEqual(p["floor_seed"], -4)
        self.assertEqual(C.clip_count(p), 3 * 2 + 1 + 1)  # models x scenes + repeat + floor
        self.assertEqual(C.clip_count(C.validate_compare(with_compare(floor_scene="s1", repeat_baseline_scene=None))), 7)
        self.assertEqual(C.floor_tag(p), "bf16_floor")
        info = C.plan_info(good_job(), C.validate_compare(with_compare(floor_scene="s1")), "/nonexistent")
        self.assertEqual(info["clips"], 8)
        self.assertIn("bf16_floor", info["steps"][-1])

    def test_floor_errors(self):
        def bad(job, text):
            with self.assertRaises(ValueError) as cm:
                C.validate_compare(job)
            self.assertIn(text, str(cm.exception))

        bad(with_compare(floor_scene="nope"), "floor_scene")
        bad(with_compare(floor_scene=3), "floor_scene")
        bad(with_compare(floor_scene="s1", floor_seed=11), "differ")
        bad(with_compare(floor_scene="s1", floor_seed=True), "floor_seed")
        bad(with_compare(floor_scene="s1", floor_seed="12"), "floor_seed")
        bad(with_compare(floor_scene="s1", floor_seed=1.5), "floor_seed")
        j = good_job()
        j["compare"]["models"][1]["tag"] = "BF16_Floor"
        bad(j, "reserved")

    def test_job_model_must_match_first_source(self):
        C.validate_compare(good_job(model={"source": "hf:o/r/bf16.safetensors"}))
        with self.assertRaises(ValueError):
            C.validate_compare(good_job(model={"source": "hf:o/r/other.safetensors"}))

    def test_import_needs_no_torch(self):
        code = "import sys, mqo.compare as c; c.validate_compare; assert 'torch' not in sys.modules, 'torch imported'"
        r = subprocess.run([sys.executable, "-c", code], cwd=H.PROJECT, capture_output=True, text=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_unknown_set_node_is_an_error(self):
        wf = json.loads((EXAMPLES / "compare_workflow_api.json").read_text(encoding="utf-8"))
        j = good_job()
        j["compare"]["scenes"][0]["set"] = {"99": {"image": "x.png"}}
        with self.assertRaises(ValueError) as cm:
            C.check_workflow(C.validate_compare(j), wf, "1")
        self.assertIn("99", str(cm.exception))
        C.check_workflow(C.validate_compare(good_job()), wf, "1")


    def test_model_set(self):
        """A model's own inputs (its fitted LoRA, say) reach only its renders and win over the scene's."""
        wf = json.loads((EXAMPLES / "compare_workflow_api.json").read_text(encoding="utf-8"))
        j = good_job()
        j["compare"]["models"][1]["set"] = {"4": {"image": "mine.png"}, "7": {"sampler_name": "euler"}}
        p = C.validate_compare(j)
        C.check_workflow(p, wf, "1")
        scene = p["scenes"][0]
        self.assertIs(C.model_scene(p["models"][0], scene), scene)
        got = C.model_scene(p["models"][1], scene)
        self.assertEqual(got["set"], {"4": {"image": "mine.png"}, "7": {"sampler_name": "euler"}})
        self.assertEqual((got["id"], got["prompt"]), (scene["id"], scene["prompt"]))
        self.assertEqual(scene["set"], {"4": {"image": "a.png"}})  # untouched
        j["compare"]["models"][1]["set"] = {"98": {"x": 1}}
        with self.assertRaisesRegex(ValueError, "model a.*98"):
            C.check_workflow(C.validate_compare(j), wf, "1")


# --- metrics -------------------------------------------------------------------------------------------
def write_frames(d: Path, arrs) -> list[Path]:
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i, a in enumerate(arrs):
        p = d / f"f{i:03d}.png"
        Image.fromarray((np.clip(a, 0, 1) * 255).round().astype("uint8")).save(p)
        out.append(p)
    return out


def noise_frames(n=5, h=24, w=32, seed=0, amp=0.0, base=None):
    rs = np.random.RandomState(seed)
    arr = base if base is not None else rs.rand(n, h, w, 3) * 0.6 + 0.2
    return np.clip(arr + (np.random.RandomState(seed + 1).randn(*arr.shape) * amp if amp else 0), 0, 1), arr


def write_wav(path: Path, samples: np.ndarray, rate=16000) -> Path:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def tone(sec=0.5, rate=16000, amp=0.5, freq=440.0, noise=0.0, seed=0):
    t = np.arange(int(sec * rate)) / rate
    x = amp * np.sin(2 * np.pi * freq * t)
    if noise:
        x = x + np.random.RandomState(seed).randn(len(t)) * noise
    return x


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical_clips(self):
        a = write_frames(self.d / "a", noise_frames()[0])
        b = write_frames(self.d / "b", noise_frames()[0])
        m = C.video_metrics(a, b, lpips_fn=lambda x, y: 0.0, lpips_every=2)
        self.assertEqual(m["frames"], 5)
        self.assertEqual(m["ssim"]["mean"], 1.0)
        self.assertEqual(m["ssim"]["min"], 1.0)
        self.assertEqual(m["ssim"]["frames"], [1.0] * 5)
        self.assertEqual(m["psnr"]["mean"], 100.0)
        self.assertEqual(m["lpips"], {"mean": 0.0, "every": 2, "frames": 3})  # frames 0, 2, 4
        self.assertEqual(m["motion"]["ratio"], 1.0)
        self.assertEqual(m["sharpness"]["ratio"], 1.0)
        self.assertIsNone(C.video_metrics(a, b)["lpips"])

    def test_noisy_clip_scores_lower(self):
        clean, base = noise_frames()
        noisy, _ = noise_frames(base=base, amp=0.1)
        a, b = write_frames(self.d / "a", clean), write_frames(self.d / "b", noisy)
        m = C.video_metrics(a, b)
        self.assertLess(m["ssim"]["mean"], 0.95)
        self.assertLess(m["psnr"]["mean"], 40)
        self.assertGreater(m["sharpness"]["ratio"], 1.0)  # noise adds edges
        self.assertLessEqual(m["ssim"]["min"], m["ssim"]["mean"])

    def test_mismatch_is_an_error_not_a_crash(self):
        a = write_frames(self.d / "a", noise_frames(5)[0])
        b = write_frames(self.d / "b", noise_frames(4)[0])
        with self.assertRaises(ValueError):
            C.video_metrics(a, b)
        c = write_frames(self.d / "c", noise_frames(5, h=16, w=16)[0])
        with self.assertRaises(ValueError):
            C.video_metrics(a, c)
        m = C.clip_metrics(a, b, None, None)
        self.assertIn("frame counts differ", m["error"])
        self.assertIn("error", m["audio"])
        self.assertNotIn("ssim", m)

    def test_video_stats(self):
        s = C.video_stats(write_frames(self.d / "a", noise_frames()[0]))
        self.assertGreater(s["motion"], 0)
        self.assertGreater(s["sharpness"], 0)
        flat = C.video_stats(write_frames(self.d / "f", [np.full((8, 8, 3), 0.5)] * 3))
        self.assertEqual((flat["motion"], flat["sharpness"]), (0.0, 0.0))

    def test_pure_functions(self):
        z = torch.zeros(3, 8, 8)
        self.assertEqual(C.psnr(z, z), 100.0)
        self.assertAlmostEqual(C.psnr(z, z + 0.1), 20.0, places=3)
        self.assertEqual(C.laplacian_variance(torch.full((3, 9, 9), 0.4)), 0.0)
        self.assertGreater(C.laplacian_variance(torch.rand(3, 9, 9)), 0.0)
        self.assertEqual(C.motion_energy(z, z + 0.25), 0.25)
        self.assertEqual(tuple(C.to_mono(torch.ones(2, 10)).shape), (10,))

    def test_lsd_and_rms(self):
        x = torch.from_numpy(tone()).float()
        self.assertEqual(C.log_spectral_distance(x, x.clone()), 0.0)
        y = torch.from_numpy(tone(noise=0.05)).float()
        self.assertGreater(C.log_spectral_distance(x, y), 1.0)
        self.assertAlmostEqual(C.rms_ratio_db(x, x * 0.5), -6.0206, places=3)
        self.assertEqual(C.rms_ratio_db(torch.zeros(10), torch.zeros(10)), 0.0)
        with self.assertRaises(ValueError):
            C.log_spectral_distance(x[:100], x[:100])  # too short for every window
        with self.assertRaises(ValueError):
            C.log_spectral_distance(x, x[:-1])

    def test_audio_metrics_from_files(self):
        a = write_wav(self.d / "a.wav", tone())
        b = write_wav(self.d / "b.wav", tone())
        m = C.audio_metrics(a, b)
        self.assertEqual((m["lsd_db"], m["rms_ratio_db"]), (0.0, 0.0))
        self.assertEqual(m["duration_s"], {"baseline": 0.5, "candidate": 0.5})
        self.assertFalse(m["length_mismatch"])
        c = write_wav(self.d / "c.wav", tone(sec=0.4, amp=0.25))
        m2 = C.audio_metrics(a, c)
        self.assertTrue(m2["length_mismatch"])
        self.assertAlmostEqual(m2["rms_ratio_db"], -6.02, delta=0.1)
        self.assertGreater(m2["lsd_db"], 1.0)
        r = write_wav(self.d / "r.wav", tone(), rate=8000)
        with self.assertRaises(ValueError):
            C.audio_metrics(a, r)

    def test_load_audio_flac(self):
        import av

        p = self.d / "x.flac"
        x = tone(sec=0.25)
        try:
            with av.open(str(p), "w") as out:
                st = out.add_stream("flac", rate=16000)
                st.layout = "mono"
                frame = av.AudioFrame.from_ndarray((x * 32767).astype("<i2")[None], format="s16", layout="mono")
                frame.sample_rate = 16000
                for pkt in st.encode(frame):
                    out.mux(pkt)
                for pkt in st.encode(None):
                    out.mux(pkt)
        except Exception as e:  # PyAV API differences: the wav test covers load_audio
            self.skipTest(f"cannot write flac here: {e}")
        t, rate = C.load_audio(p)
        self.assertEqual(rate, 16000)
        self.assertAlmostEqual(t.shape[1], len(x), delta=2)
        self.assertLess(float((t[0, :len(x)] - torch.from_numpy(x).float()).abs().max()), 1e-3)

    def test_mean_metrics(self):
        m = {"ssim": {"mean": 0.9}, "psnr": {"mean": 30.0}, "lpips": None, "motion": {"ratio": 1.0},
             "sharpness": {"ratio": 0.5}, "audio": {"lsd_db": 2.0, "rms_ratio_db": -1.0}}
        m2 = {"error": "x", "audio": {"error": "y"}}
        out = C.mean_metrics([m, {**m, "ssim": {"mean": 0.7}}])
        self.assertEqual((out["ssim"], out["psnr"], out["lsd_db"]), (0.8, 30.0, 2.0))
        self.assertIsNone(out["lpips"])
        self.assertIsNone(C.mean_metrics([m, m2])["ssim"])  # a scene without the number: no mean
        self.assertIsNone(C.mean_metrics([m2])["ssim"])

    def test_check_clip(self):
        good = write_frames(self.d / "g", noise_frames()[0])
        wav = write_wav(self.d / "g.wav", tone())
        self.assertEqual(C.check_clip(good, wav), ([], []))
        flat = write_frames(self.d / "f", [np.full((8, 8, 3), 0.5)] * 3)
        errs, _ = C.check_clip(flat, wav)
        self.assertTrue(any("constant" in e for e in errs))
        mixed = good[:2] + write_frames(self.d / "m", noise_frames(1, h=8, w=8)[0])
        self.assertTrue(any("different sizes" in e for e in C.check_clip(mixed, wav)[0]))
        self.assertTrue(any("no frames" in e for e in C.check_clip([], wav)[0]))
        self.assertTrue(any("no frames" in e for e in C.check_clip([self.d / "missing.png"], wav)[0]))
        self.assertTrue(any("no audio" in e for e in C.check_clip(good, None)[0]))
        silent = write_wav(self.d / "s.wav", np.zeros(8000))
        errs, notes = C.check_clip(good, silent)
        self.assertEqual(errs, [])
        self.assertTrue(any("silent" in n for n in notes))
        empty = write_wav(self.d / "e.wav", np.zeros(0))
        self.assertTrue(any("empty" in e for e in C.check_clip(good, empty)[0]))
        bad = self.d / "bad.wav"
        bad.write_bytes(b"not audio")
        self.assertTrue(any("could not be read" in e for e in C.check_clip(good, bad)[0]))

    def test_collect_clip(self):
        out, tmp = self.d / "output", self.d / "temp"
        (out / "video").mkdir(parents=True)
        (out / "audio").mkdir()
        tmp.mkdir()
        (out / "video" / "v_00001_.mp4").write_bytes(b"x")
        (out / "audio" / "a_00001_.flac").write_bytes(b"x")
        frames = write_frames(tmp, noise_frames(3)[0])
        outputs = {
            "18": {"images": [{"filename": "v_00001_.mp4", "subfolder": "video", "type": "output"}], "animated": (True,)},
            "16": {"audio": [{"filename": "a_00001_.flac", "subfolder": "audio", "type": "output"}]},
            "15": {"images": [{"filename": f.name, "subfolder": "", "type": "temp"} for f in frames], "animated": (False,)},
        }
        prompt = {"15": {"class_type": "PreviewImage"}}
        c = C.collect_clip(outputs, prompt, out, tmp)
        self.assertEqual(c["video"].name, "v_00001_.mp4")
        self.assertEqual([f.name for f in c["frames"]], [f.name for f in frames])
        self.assertEqual(c["audio"].name, "a_00001_.flac")
        with self.assertRaises(RuntimeError):
            C.collect_clip({"15": outputs["15"]}, prompt, out, tmp)  # no video
        with self.assertRaises(RuntimeError):
            C.collect_clip({"18": outputs["18"]}, prompt, out, tmp)  # no frames
        bad = {"15": {"images": [{"filename": "gone.png", "subfolder": "", "type": "temp"}]}}
        with self.assertRaises(RuntimeError):
            C.collect_clip(bad, prompt, out, tmp)


# --- the run, with a fake renderer -----------------------------------------------------------------------------
AMPS = {"bf16": 0.0, "a": 0.05, "b": 0.12}


class FakeRenderer:
    def __init__(self, backend, work):
        self.b, self.work = backend, Path(work)
        self.out = self.work / "output"
        self.out.mkdir(parents=True, exist_ok=True)

    def render(self, path, label, jobs, on_clip):
        b = self.b
        tag = Path(path).stem
        compare_json = b.out_dir / "compare.json"
        statuses = {m["tag"]: m["status"] for m in json.loads(compare_json.read_text(encoding="utf-8"))["models"]}
        frames_root = self.work / "frames"
        b.snapshots.append((tag, statuses, sorted(p.name for p in frames_root.iterdir()) if frames_root.is_dir() else []))
        assert b.loaded is None, f"{b.loaded} is still loaded while {tag} loads"
        b.loaded = tag
        try:
            kind = "trial" if jobs[0]["steps"] == b.trial_steps else "full"
            b.events.append((kind, tag, [j["key"] for j in jobs]))
            b.seeds.append((kind, tag, [j["seed"] for j in jobs]))
            b.sets.append((kind, tag, [j["scene"]["set"] for j in jobs]))
            if tag in b.fail[kind]:
                raise (C.ReleaseFailed if tag in b.stuck[kind] else RuntimeError)("boom " + tag)
            for j in jobs:
                on_clip(j, self.clip(tag, j, kind), 0.01)
        finally:
            b.loaded = None
        return {"step_ms": 12.5, "sampling_vram": None, "peak_vram_bytes": None,
                "release_errors": ["still loaded"] if tag in b.stuck[kind] else []}

    def clip(self, tag, job, kind):
        sid = job["scene"]["id"]
        seed = sum(map(ord, sid)) + (job["seed"] - self.b.base_seed if kind == "full" else 0) * 100
        if tag in self.b.blank[kind]:
            arrs = np.full((6, 24, 32, 3), 0.5)
        else:
            arrs, _ = noise_frames(6, seed=seed, amp=AMPS[tag] * 1.0)
        uniq = f"{tag}_{sid}_{len(self.b.events)}_{job['key']}"
        d = self.out / uniq
        frames = write_frames(d, arrs)
        mp4 = d / "clip.mp4"
        mp4.write_bytes(b"fake mp4")
        wav = None if tag in self.b.no_audio[kind] else write_wav(d / "clip.wav", tone(noise=AMPS[tag], seed=seed))
        return {"video": mp4, "frames": frames, "audio": wav}


class FakeBackend:
    def __init__(self, root: Path, plan, *, trial_steps=2):
        self.root = Path(root)
        self.out_dir = self.root / "run"
        self.trial_steps = trial_steps
        self.events, self.snapshots, self.loaded = [], [], None
        self.fail = {"trial": set(), "full": set()}
        self.blank = {"trial": set(), "full": set()}
        self.stuck = {"trial": set(), "full": set()}
        self.lpips_at = []
        self.no_audio = {"trial": set(), "full": set()}
        self.overrides = {}
        self.renderers = []
        self.base_seed = plan["seed"]
        self.seeds = []
        self.sets = []

    def prepare(self, job, job_dir, plan):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        models = {}
        for m in plan["models"]:
            p = self.root / "models" / f"{m['tag']}.safetensors"
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b"x" * 10)
            models[m["tag"]] = {"path": p, "bytes": 10, "sha256_ok": None, "error": None, **self.overrides.get(m["tag"], {})}
        return {"out_dir": self.out_dir, "models": models, "extra_files": []}

    def renderer(self, workflow, job, work_dir, prep):
        self.work = Path(work_dir)
        r = FakeRenderer(self, work_dir)
        self.renderers.append(r)
        return r

    def metric_device(self):
        return torch.device("cpu")

    def make_lpips(self, device):
        self.lpips_at.append(len(self.events))
        return None, "lpips not available (fake)"

    def env_info(self):
        return {"comfy_commit": "abc123", "torch": "0.0", "gpu": None}


class RunBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        wf = (EXAMPLES / "compare_workflow_api.json").read_text(encoding="utf-8")
        (self.root / "wf.json").write_text(wf, encoding="utf-8")
        self.job = good_job()
        self.job["compare"]["models"][1].pop("sha256")
        self.job["output"] = {"dir": str(self.root / "run")}
        self.plan = C.validate_compare(self.job)
        self.be = FakeBackend(self.root, self.plan)

    def tearDown(self):
        self.tmp.cleanup()

    def run_it(self, job=None):
        return C.run_compare(job or self.job, self.root, self.be)

    def doc(self):
        return json.loads((self.be.out_dir / "compare.json").read_text(encoding="utf-8"))

    def entry(self, tag):
        return next(m for m in self.doc()["models"] if m["tag"] == tag)

    def kinds(self, kind):
        return [e for e in self.be.events if e[0] == kind]

    def test_a_models_own_inputs_reach_its_renders_only(self):
        lora = {"7": {"sampler_name": "euler"}}
        self.job["compare"]["models"][1]["set"] = lora
        self.run_it()
        image = {"4": {"image": "a.png"}}
        for kind, tag, sets in self.be.sets:
            own = lora if tag == "a" else {}
            want = [{**image, **own}] if kind == "trial" else [{**image, **own}, own] + ([image] if tag == "bf16" else [])
            self.assertEqual(sets, want, (kind, tag))
        self.assertEqual(len(self.be.sets), 6)


class TestRunFlow(RunBase):
    def test_full_run(self):
        writes = []
        orig = C._write_json_atomic

        def spy(path, obj):
            p = Path(path)
            if p.name == "result.json":
                names = [f.name for f in p.parent.iterdir()]
                writes.append((p.parent.name, sum(n.endswith(".mp4") for n in names), sum(n.endswith(".wav") for n in names),
                               sum("_f" in n and n.endswith(".png") for n in names)))
            orig(path, obj)

        with mock.patch.object(C, "_write_json_atomic", spy):
            out = self.run_it()
        self.assertEqual(out, self.be.out_dir)
        d = self.doc()
        self.assertEqual((d["schema"], d["kind"], d["status"]), ("mqo/1", "compare", "complete"))
        self.assertEqual((d["comfy_commit"], d["torch"]), ("abc123", "0.0"))
        self.assertEqual(d["settings"]["scenes"], [{"id": "s1", "prompt": "one"}, {"id": "s2", "prompt": "two"}])
        self.assertEqual([m["status"] for m in d["models"]], ["done"] * 3)
        for tag in ("bf16", "a", "b"):
            e = self.entry(tag)
            self.assertEqual(sorted(e["scenes"]), ["s1", "s2"])
            self.assertEqual(e["step_ms"], 12.5)
            self.assertEqual(e["bytes"], 10)
            sc = e["scenes"]["s1"]
            self.assertEqual(sc["files"]["video"], f"compare/{tag}/s1.mp4")
            self.assertEqual(sc["files"]["audio"], f"compare/{tag}/s1.wav")
            self.assertEqual(sc["files"]["stills"], [f"compare/{tag}/s1_f000.png", f"compare/{tag}/s1_f003.png",
                                                     f"compare/{tag}/s1_f005.png"])
            for rel in [sc["files"]["video"], sc["files"]["audio"], *sc["files"]["stills"]]:
                self.assertTrue((self.be.out_dir / rel).is_file(), rel)
        # quality ordering: the noisier candidate scores lower; the baseline has no comparison
        self.assertLess(self.entry("b")["mean"]["ssim"], self.entry("a")["mean"]["ssim"])
        self.assertLess(self.entry("a")["mean"]["ssim"], 1.0)
        self.assertGreater(self.entry("b")["mean"]["lsd_db"], 0)
        self.assertIsNone(self.entry("a")["mean"]["lpips"])
        self.assertIn("lpips not available (fake)", d["notes"])
        self.assertEqual(self.entry("bf16")["mean"], {})
        self.assertGreater(self.entry("bf16")["scenes"]["s1"]["metrics"]["motion"], 0)
        # the repeat: its own folder and result, compared with the baseline's own clip (noise floor)
        rep = d["repeat"]
        self.assertEqual(rep["tag"], "bf16_repeat")
        self.assertEqual(rep["scenes"]["s1"]["metrics"]["ssim"]["mean"], 1.0)
        self.assertEqual(rep["scenes"]["s1"]["files"]["video"], "compare/bf16_repeat/s1.mp4")
        self.assertTrue((self.be.out_dir / "compare" / "bf16_repeat" / "result.json").is_file())
        self.assertEqual(self.kinds("full")[0], ("full", "bf16", ["s1", "s2", "bf16_repeat"]))
        # result.json is written after the files of its folder
        self.assertEqual({w[0] for w in writes}, {"bf16", "a", "b", "bf16_repeat"})
        for tag, mp4, wav, stills in writes:
            self.assertGreaterEqual((mp4, wav, stills), (1, 1, 3), tag)
        # the results folder holds no full frames; the work dir is gone
        names = [p.name for p in (self.be.out_dir / "compare").rglob("*") if p.is_file()]
        self.assertFalse([n for n in names if n.startswith("f0")])
        self.assertEqual(sum(n.endswith(".png") for n in names), 3 * 2 * 3 + 3)  # 3 stills x (3 models x 2 scenes + repeat)
        self.assertFalse(self.be.work.exists())
        self.assertFalse((self.be.out_dir / "compare.json.tmp").exists())
        self.assertTrue((self.be.out_dir / "job.used.json").is_file())
        # trial: kept as a section, clips deleted
        self.assertEqual(d["trial"]["status"], "passed")
        self.assertEqual(sorted(d["trial"]["models"]), ["a", "b", "bf16"])
        self.assertTrue(all(r["status"] == "passed" and r["seconds"] is not None for r in d["trial"]["models"].values()))
        self.assertEqual(self.kinds("trial"), [("trial", t, [t]) for t in ("bf16", "a", "b")])

    def test_update_after_each_model_and_no_two_models_loaded(self):
        self.run_it()  # the fake renderer asserts that nothing is loaded when a model loads
        full = [s for s in self.be.snapshots][3:]  # after the three trials
        self.assertEqual([(t, [st for st in sts.values()]) for t, sts, _ in full],
                         [("bf16", ["pending"] * 3), ("a", ["done", "pending", "pending"]), ("b", ["done", "done", "pending"])])
        # a candidate's frames are gone before the next model renders; the baseline's stay until the end
        self.assertEqual([f for _, _, f in full], [[], ["bf16"], ["bf16"]])

    def test_no_trial(self):
        self.job["compare"]["trial_steps"] = 0
        self.run_it()
        self.assertEqual(self.kinds("trial"), [])
        self.assertIsNone(self.doc()["trial"])

    def floor_job(self, **extra):
        self.job["compare"]["floor_scene"] = "s2"
        self.job["compare"].update(extra)
        self.plan = C.validate_compare(self.job)
        return self.job

    def test_floor_clip(self):
        writes = []
        orig = C._write_json_atomic

        def spy(path, obj):
            p = Path(path)
            if p.name == "result.json":
                writes.append((p.parent.name, sorted(f.name for f in p.parent.iterdir())))
            orig(path, obj)

        with mock.patch.object(C, "_write_json_atomic", spy):
            self.run_it(self.floor_job())
        d = self.doc()
        fl = d["floor"]
        self.assertEqual((fl["tag"], fl["seed"], fl["status"]), ("bf16_floor", 12, "done"))
        self.assertEqual(list(fl["scenes"]), ["s2"])
        self.assertEqual(fl["scenes"]["s2"]["files"]["video"], "compare/bf16_floor/s2.mp4")
        self.assertTrue((self.be.out_dir / "compare" / "bf16_floor" / "s2.mp4").is_file())
        self.assertTrue((self.be.out_dir / "compare" / "bf16_floor" / "result.json").is_file())
        # rendered by the baseline, after its scenes and its repeat, in the same session, at the floor seed
        self.assertEqual(self.kinds("full")[0], ("full", "bf16", ["s1", "s2", "bf16_repeat", "bf16_floor"]))
        self.assertEqual([e for e in self.be.seeds if e[0] == "full"][0], ("full", "bf16", [11, 11, 11, 12]))
        self.assertEqual([e for e in self.be.seeds if e[0] == "full"][1], ("full", "a", [11, 11]))
        self.assertEqual(sum(1 for e in self.kinds("full") if "bf16_floor" in e[2]), 1)
        # measured against the baseline's clip of the same scene (s2), not the first scene
        s2 = fl["scenes"]["s2"]["metrics"]["ssim"]["mean"]
        self.assertLess(s2, 1.0)  # a different seed gives a different clip
        self.assertEqual(self.doc()["repeat"]["scenes"]["s1"]["metrics"]["ssim"]["mean"], 1.0)
        self.assertEqual(fl["mean"], C.mean_metrics([fl["scenes"]["s2"]["metrics"]]))
        # result.json written last, the repeat still there, the other models untouched
        self.assertEqual({w[0] for w in writes}, {"bf16", "a", "b", "bf16_repeat", "bf16_floor"})
        self.assertTrue(any(n.endswith(".mp4") for n in dict(writes)["bf16_floor"]))
        self.assertEqual([m["status"] for m in d["models"]], ["done"] * 3)
        self.assertEqual(sorted(self.entry("a")["scenes"]), ["s1", "s2"])
        names = [p.name for p in (self.be.out_dir / "compare").rglob("*") if p.is_file()]
        self.assertEqual(sum(n.endswith(".png") for n in names), 3 * 2 * 3 + 3 + 3)  # + repeat + floor stills
        self.assertFalse(self.be.work.exists())
        # the trial does not render the floor
        self.assertEqual(self.kinds("trial"), [("trial", t, [t]) for t in ("bf16", "a", "b")])
        self.assertTrue(all(sd == [12 - 1] for k, t, sd in self.be.seeds if k == "trial"))

    def test_floor_scene_can_differ_from_repeat_scene_and_seed_is_explicit(self):
        self.run_it(self.floor_job(floor_scene="s1", floor_seed=500))
        d = self.doc()
        self.assertEqual(d["floor"]["seed"], 500)
        self.assertEqual(list(d["floor"]["scenes"]), ["s1"])
        self.assertEqual([e for e in self.be.seeds if e[0] == "full"][0][2], [11, 11, 11, 500])

    def test_no_floor(self):
        self.run_it()
        self.assertIn("floor", self.doc())
        self.assertIsNone(self.doc()["floor"])
        self.assertFalse((self.be.out_dir / "compare" / "bf16_floor").exists())

    def test_floor_without_repeat(self):
        self.job["compare"].pop("repeat_baseline_scene")
        self.run_it(self.floor_job())
        d = self.doc()
        self.assertIsNone(d["repeat"])
        self.assertIsNotNone(d["floor"])
        self.assertEqual(self.kinds("full")[0][2], ["s1", "s2", "bf16_floor"])

    def test_no_repeat(self):
        self.job["compare"].pop("repeat_baseline_scene")
        self.run_it()
        self.assertIsNone(self.doc()["repeat"])
        self.assertEqual(self.kinds("full")[0][2], ["s1", "s2"])

    def test_trial_failure_of_required_candidate_reports_all(self):
        self.be.fail["trial"] = {"a"}
        self.be.blank["trial"] = {"b"}
        self.job["compare"]["models"][2]["required"] = True
        with self.assertRaises(RuntimeError) as cm:
            self.run_it()
        msg = str(cm.exception)
        self.assertIn("a: RuntimeError: boom a", msg)
        self.assertIn("b:", msg)
        self.assertIn("constant", msg)
        self.assertEqual([e[1] for e in self.kinds("trial")], ["bf16", "a", "b"])  # every model was tried
        self.assertEqual(self.kinds("full"), [])
        d = self.doc()
        self.assertEqual((d["status"], d["trial"]["status"]), ("failed", "failed"))
        self.assertIn("boom a", d["trial"]["models"]["a"]["error"])
        self.assertFalse(self.be.work.exists())

    def test_trial_failure_of_baseline_stops_at_once(self):
        self.be.fail["trial"] = {"bf16"}
        with self.assertRaises(RuntimeError):
            self.run_it()
        self.assertEqual([e[1] for e in self.be.events], ["bf16"])
        self.assertEqual(self.doc()["status"], "failed")

    def test_trial_failure_of_optional_model_skips_it(self):
        self.be.fail["trial"] = {"b"}
        self.run_it()
        self.assertEqual(self.entry("b")["status"], "failed")
        self.assertIn("trial failed", self.entry("b")["error"])
        self.assertEqual({e[1] for e in self.kinds("full")}, {"bf16", "a"})
        self.assertEqual(self.entry("a")["status"], "done")
        self.assertEqual(self.doc()["status"], "complete")
        self.assertTrue((self.be.out_dir / "compare" / "b" / "result.json").is_file())
        self.assertEqual(json.loads((self.be.out_dir / "compare" / "b" / "result.json").read_text(encoding="utf-8"))["status"], "failed")

    def test_trial_catches_missing_audio_and_blank_video(self):
        self.be.no_audio["trial"] = {"a"}
        self.job["compare"]["models"][2]["required"] = True
        with self.assertRaises(RuntimeError) as cm:
            self.run_it()
        self.assertIn("no audio", str(cm.exception))

    def test_candidate_failure_continues(self):
        self.be.fail["full"] = {"a"}
        self.job["compare"]["trial_steps"] = 0
        self.run_it()
        d = self.doc()
        self.assertEqual([m["status"] for m in d["models"]], ["done", "failed", "done"])
        self.assertIn("boom a", self.entry("a")["error"])
        self.assertEqual(d["status"], "complete")
        self.assertTrue((self.be.out_dir / "compare" / "a" / "result.json").is_file())
        self.assertIn("a", " ".join(d["notes"]))

    def test_baseline_failure_stops(self):
        self.be.fail["full"] = {"bf16"}
        self.job["compare"]["trial_steps"] = 0
        with self.assertRaises(RuntimeError) as cm:
            self.run_it()
        self.assertIn("baseline", str(cm.exception))
        self.assertEqual([e[1] for e in self.be.events], ["bf16"])
        d = self.doc()
        self.assertEqual((d["status"], d["models"][0]["status"]), ("failed", "failed"))
        self.assertFalse(self.be.work.exists())

    def test_unfreed_model_after_a_render_keeps_its_results_and_stops(self):
        self.be.stuck["full"] = {"a"}
        self.job["compare"]["trial_steps"] = 0
        with self.assertRaisesRegex(RuntimeError, "could not be freed"):
            self.run_it()
        self.assertEqual([e[1] for e in self.be.events], ["bf16", "a"])  # b never loads on top of a
        self.assertEqual(self.doc()["status"], "failed")
        self.assertEqual(self.entry("a")["status"], "done")
        self.assertIsNotNone(self.entry("a")["mean"]["ssim"])
        self.assertTrue((self.be.out_dir / "compare" / "a" / "result.json").is_file())

    def test_unfreed_last_model_does_not_fail_the_run(self):
        self.be.stuck["full"] = {"b"}
        self.run_it()
        self.assertEqual(self.doc()["status"], "complete")

    def test_unfreed_model_after_a_failed_render_stops(self):
        self.be.stuck["full"] = {"a"}
        self.be.fail["full"] = {"a"}
        self.job["compare"]["trial_steps"] = 0
        with self.assertRaisesRegex(RuntimeError, "boom a"):
            self.run_it()
        self.assertEqual([e[1] for e in self.be.events], ["bf16", "a"])
        self.assertEqual(self.doc()["status"], "failed")

    def test_unfreed_model_in_the_trial_stops_at_once(self):
        self.be.stuck["trial"] = {"b"}  # optional, and still the run must stop
        self.job["compare"]["models"].insert(1, self.job["compare"]["models"].pop(2))
        self.plan = C.validate_compare(self.job)
        with self.assertRaisesRegex(RuntimeError, "could not be freed"):
            self.run_it()
        self.assertEqual([e[1] for e in self.be.events], ["bf16", "b"])

    def test_lpips_is_loaded_before_the_first_render(self):
        self.job["compare"]["trial_steps"] = 0
        self.run_it()
        self.assertEqual(self.be.lpips_at, [0])

    def test_sha_mismatch(self):
        self.be.overrides = {"a": {"sha256_ok": False, "sha256": "f" * 64}}
        with self.assertRaises(RuntimeError) as cm:
            self.run_it()
        self.assertIn("f" * 64, str(cm.exception))  # the file's own hash, so a wrong job value is obvious
        self.assertEqual(self.be.events, [])  # nothing rendered
        self.assertEqual(self.entry("a")["status"], "failed")

    def test_sha_mismatch_of_optional_model_skips_it(self):
        self.be.overrides = {"b": {"sha256_ok": False}}
        self.run_it()
        self.assertEqual(self.entry("b")["status"], "failed")
        self.assertIn("sha256", self.entry("b")["error"])
        self.assertEqual({e[1] for e in self.be.events}, {"bf16", "a"})

    def test_resolved_models_carry_their_real_hash(self):
        import hashlib

        src = self.root / "src"
        src.mkdir()
        good, bad = src / "good.safetensors", src / "bad.safetensors"
        good.write_bytes(b"good")
        bad.write_bytes(b"bad")
        real = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in (good, bad)}
        models = [{"tag": "good", "source": str(good), "sha256": real["good"]},
                  {"tag": "bad", "source": str(bad), "sha256": "0" * 64}]
        job = {"compare": {"steps": 1, "models": models, "scenes": [{"id": "s", "prompt": "p"}]}}
        got = C.resolve_compare_files(job, C.validate_compare(job), self.root / "models", self.root)["models"]
        self.assertEqual([(got[t]["sha256"], got[t]["sha256_ok"]) for t in ("good", "bad")],
                         [(real["good"], True), (real["bad"], False)])

    def test_download_failure(self):
        self.be.overrides = {"a": {"path": None, "bytes": None, "error": "RuntimeError: Model download failed"}}
        with self.assertRaises(RuntimeError) as cm:
            self.run_it()
        self.assertIn("download failed", str(cm.exception))
        self.assertEqual(self.be.events, [])

    def test_work_dir_of_the_job(self):
        wd = self.root / "elsewhere" / "work"
        self.job["output"]["work_dir"] = str(wd)
        self.run_it()
        self.assertEqual(self.be.work, wd)
        self.assertFalse(wd.exists())  # we created it, so it is gone
        wd.mkdir(parents=True)
        (wd / "keep.txt").write_text("mine", encoding="utf-8")
        self.be = FakeBackend(self.root, self.plan)
        self.run_it()
        self.assertTrue((wd / "keep.txt").is_file())  # a dir that existed stays; only our subfolder is removed
        self.assertEqual(sorted(p.name for p in wd.iterdir()), ["keep.txt"])
        self.assertEqual(self.be.work.parent, wd)

    def test_work_dir_removed_when_a_run_fails(self):
        self.be.fail["full"] = {"bf16"}
        self.job["compare"]["trial_steps"] = 0
        with self.assertRaises(RuntimeError):
            self.run_it()
        self.assertFalse((self.be.out_dir / "comfy_tmp_compare").exists())

    def test_invalid_job_fails_before_anything(self):
        self.job["compare"]["scenes"][0]["set"] = {"77": {"image": "x"}}
        with self.assertRaises(ValueError):
            self.run_it()
        self.assertFalse(self.be.out_dir.exists())


# --- the real Renderer through ComfyUI on the CPU ---------------------------------------------------------------
class TestRealRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        import nodes

        cls.nodes = nodes
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.restore_fake = H.install_fake_nodes()

        class FakeClipOut:
            OUTPUT_NODE = True

            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"latent": ("LATENT",)}}
            RETURN_TYPES = ()
            FUNCTION = "f"
            CATEGORY = "mqo/test"

            def f(self, latent):
                import folder_paths

                x = latent["samples"].flatten().float()
                out, tmp = Path(folder_paths.get_output_directory()), Path(folder_paths.get_temp_directory())
                n = len(list(out.glob("*.mp4")))
                (out / f"clip_{n}.mp4").write_bytes(b"mp4")
                amp = float(x.abs().mean()) / 4
                write_wav(out / f"clip_{n}.wav", tone(amp=0.3, noise=amp))
                frames = []
                for i in range(4):
                    arr = (x[i * 100:i * 100 + 768].reshape(16, 16, 3).abs() % 1.0).numpy()
                    p = write_frames(tmp, [arr])[0]
                    q = tmp / f"fr_{n}_{i}.png"
                    p.replace(q)
                    frames.append({"filename": q.name, "subfolder": "", "type": "temp"})
                ui = {"images": [{"filename": f"clip_{n}.mp4", "subfolder": "", "type": "output"}] + frames,
                      "animated": (True,), "audio": [{"filename": f"clip_{n}.wav", "subfolder": "", "type": "output"}]}
                return {"ui": ui}

        nodes.NODE_CLASS_MAPPINGS["MQOFakeClipOut"] = FakeClipOut

    @classmethod
    def tearDownClass(cls):
        from mqo import calibrate

        calibrate.Probe.uninstall()
        cls.nodes.NODE_CLASS_MAPPINGS.pop("MQOFakeClipOut", None)
        cls.restore_fake()
        cls.tmp.cleanup()

    def test_run_compare_through_comfy(self):
        (self.dir / "models").mkdir(exist_ok=True)
        for name, seed in (("base.safetensors", 0), ("other.safetensors", 5), ("third.safetensors", 7)):
            H.write_synthetic_model(self.dir / "models" / name, seed=seed)
        wf = copy.deepcopy(H.FAKE_WORKFLOW)
        wf["4"] = {"class_type": "MQOFakeClipOut", "inputs": {"latent": ["3", 0]}}
        (self.dir / "wf.json").write_text(json.dumps(wf), encoding="utf-8")
        job = {"schema": "mqo/1", "kind": "job", "name": "real", "workflow": "wf.json", "model_node": "1",
               "output": {"dir": str(self.dir / "run")}, "verify": {"lpips": False},
               "compare": {"steps": 3, "seed": 5, "trial_steps": 1, "repeat_baseline_scene": "s1", "models": [
                   {"tag": "base", "source": "x:base"}, {"tag": "other", "source": "x:other"},
                   {"tag": "third", "source": "x:third", "required": False}],
                   "scenes": [{"id": "s1", "prompt": "one"}, {"id": "s2", "prompt": "two"}]}}
        plan = C.validate_compare(job)

        class Real(FakeBackend):
            def prepare(s, job, job_dir, plan):
                s.out_dir.mkdir(parents=True, exist_ok=True)
                return {"out_dir": s.out_dir, "extra_files": [], "models": {
                    m["tag"]: {"path": self.dir / "models" / (m["tag"] + ".safetensors"), "bytes": 1, "sha256_ok": None,
                               "error": None} for m in plan["models"]}}

            def renderer(s, workflow, job, work_dir, prep):
                s.work = Path(work_dir)
                return C.Renderer(workflow, job, work_dir, {"model": prep["models"]["base"]["path"], "extra_files": []})

        be = Real(self.dir, plan)
        C.run_compare(job, self.dir, be)
        import comfy.model_management as mm

        self.assertEqual(len(mm.current_loaded_models), 0)
        d = json.loads((be.out_dir / "compare.json").read_text(encoding="utf-8"))
        self.assertEqual(d["status"], "complete")
        self.assertEqual([m["status"] for m in d["models"]], ["done"] * 3)
        self.assertEqual(d["trial"]["status"], "passed")
        for m in d["models"]:
            self.assertIsNotNone(m["step_ms"])
            for sid in ("s1", "s2"):
                self.assertTrue((be.out_dir / m["scenes"][sid]["files"]["video"]).is_file())
        self.assertLess(d["models"][1]["mean"]["ssim"], 1.0)
        self.assertEqual(d["repeat"]["scenes"]["s1"]["metrics"]["ssim"]["mean"], 1.0)  # same seed, same model
        self.assertFalse(be.work.exists())


# --- the example job -----------------------------------------------------------------------------------------------
class TestExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = json.loads((EXAMPLES / "compare_job.json").read_bytes().decode("utf-8"))
        cls.wf = json.loads((EXAMPLES / "compare_workflow_api.json").read_bytes().decode("utf-8"))

    def test_job_validates(self):
        p = C.validate_compare(self.job)
        self.assertEqual([m["tag"] for m in p["models"]],
                         ["bf16", "our_int8", "official_int8", "our_18gb", "official_w6a8", "our_15p5gb"])
        self.assertEqual([m["required"] for m in p["models"]], [True, True, False, True, False, True])
        self.assertTrue(all(m["sha256"] for m in p["models"]))
        self.assertEqual([s["id"] for s in p["scenes"]], ["fox", "portrait", "market", "action"])
        self.assertEqual(C.clip_count(p), 26)  # 6 models x 4 scenes + repeat + floor
        self.assertEqual((p["floor_scene"], p["floor_seed"]), ("fox", 12))
        self.assertEqual((p["steps"], p["seed"], p["trial_steps"], p["lpips_every"], p["repeat_baseline_scene"]),
                         (50, 11, 2, 4, "fox"))
        names = {i["name"] for i in self.job["input_files"]}
        for s in p["scenes"]:
            self.assertIn(s["set"]["4"]["image"], names)
            self.assertTrue((EXAMPLES / s["set"]["4"]["image"]).is_file())
            self.assertIn("<Picture 1>", s["prompt"])
        self.assertEqual(self.job["output"]["dir"], "../../runs/minimax-h3-ref2va-compare")

    def test_workflow_is_patchable(self):
        from mqo import calibrate

        wf, info = calibrate.patch_workflow(self.wf, prompt="p", seed=3, steps=7, model_name="m.safetensors", model_node="1")
        self.assertEqual(info["model_node"], "1")
        self.assertEqual(info["text_inputs"], [("5", "prompt")])
        self.assertEqual(info["seed_inputs"], [("9", "noise_seed")])
        self.assertEqual(info["steps_inputs"], [("8", "steps")])
        self.assertEqual(wf["1"]["inputs"]["unet_name"], "m.safetensors")
        C.check_workflow(C.validate_compare(self.job), self.wf, "1")
        s = self.wf["18"]["inputs"]
        self.assertEqual((s["format"], s["format.codec"], s["format.codec.encoding"], s["format.codec.encoding.crf"]),
                         ("mp4", "h264", "re-encode", 14))

    def test_links_point_at_real_nodes_and_files(self):
        for nid, node in self.wf.items():
            for k, v in node["inputs"].items():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                    self.assertIn(v[0], self.wf, f"node {nid}.{k} links to a missing node")
        files = {ef["name"] for ef in self.job["extra_files"]}
        self.assertIn(self.wf["3"]["inputs"]["vae_name"], files)
        self.assertIn(self.wf["12"]["inputs"]["vae_name"], files)
        self.assertIn(self.wf["2"]["inputs"]["clip_name"], files)
        self.assertEqual(self.wf["10"]["inputs"]["latent_image"], ["5", 1])
        self.assertEqual(self.wf["14"]["inputs"]["samples"], self.wf["13"]["inputs"]["samples"])

    def test_node_inputs_exist_in_comfyui(self):
        H.setup_cpu(nodes=True)
        import nodes

        for nid, node in self.wf.items():
            cls = nodes.NODE_CLASS_MAPPINGS.get(node["class_type"])
            self.assertIsNotNone(cls, f"node {nid}: {node['class_type']} is not a ComfyUI node")
            spec = cls.INPUT_TYPES()
            known = set(spec.get("required", {})) | set(spec.get("optional", {}))
            for k in node["inputs"]:
                self.assertIn(k.split(".")[0], known, f"node {nid} ({node['class_type']}) has no input {k}")
            for k in spec.get("required", {}):
                self.assertIn(k, node["inputs"], f"node {nid} ({node['class_type']}) lacks required input {k}")

    def test_plan_reflects_the_compare_job(self):
        from mqo import pipeline

        p = pipeline.plan(self.job, EXAMPLES)
        self.assertEqual(p["model_source"], self.job["compare"]["models"][0]["source"])
        self.assertEqual(p["compare"]["clips"], 26)
        self.assertEqual(p["compare"]["models"][0], "bf16")
        self.assertIsNone(p["compare"]["workflow_error"])
        self.assertTrue(any("trial" in s for s in p["steps"]))
        self.assertFalse(any("calibrate" in s for s in p["steps"]))
        self.assertEqual(p["workflow"]["model_node"], "1")


if __name__ == "__main__":
    unittest.main()
