"""The guided New job (mqo.app.guide). No network, no GPU (the card probe is faked) and no torch needed."""
import contextlib
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

from mqo import depth, workflow
from mqo.app import guide, jobs, server, vastacct

PROJECT = jobs.PROJECT
EXAMPLES = sorted((PROJECT / "examples").glob("*/*job*.json"))
CARD = {"index": 0, "name": "Fake card", "vram_gb": 16.0}
BIG = 18446744073709551615


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8"))
    return path


def model_bytes(blocks=3):
    header, at = {}, 0
    for i in range(blocks):
        header[f"blocks.{i}.attn.weight"] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [at, at + 8]}
        at += 8
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + bytes(at)


def engine_path(folder, value):
    """A relative path of a job file the way the engine reads it (mqo.pipeline)."""
    p = Path(value).expanduser()
    return (p if p.is_absolute() else Path(folder) / p).resolve()


def job(**more):
    return {"schema": "mqo/1", "kind": "job", "name": "mine", "model": {"source": "m.safetensors"},
            "workflow": "wf.json", "calibration": {"prompts": ["a"], "seeds": [1], "steps": 4},
            "output": {"dir": "out"}, **more}


real_stat = Path.stat


class _Big:
    """A file's facts with a size 1000 times as large."""

    def __init__(self, facts):
        self.facts, self.st_size = facts, facts.st_size * 1000

    def __getattr__(self, name):
        return getattr(self.facts, name)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.data = self.tmp / "data"
        self.data.mkdir()
        (self.data / "settings.json").write_text(json.dumps({"python": sys.executable}), encoding="utf-8")
        self.comfy = self.tmp / "comfy root"
        (self.comfy / "comfy").mkdir(parents=True)
        self.cards = [dict(CARD)]
        for patcher in (unittest.mock.patch.dict(os.environ, {"MQO_COMFY_ROOT": str(self.comfy)}),
                        unittest.mock.patch.object(guide, "run_gpu_probe", lambda: (self.cards, None)),
                        unittest.mock.patch.object(guide, "_vast_key", lambda: True),
                        unittest.mock.patch.object(vastacct, "_call", self.no_network)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.asked = []
        self.manager = jobs.JobManager(self.data, entry="tests.app_fake:main")
        self.guide = guide.Guide(self.manager, self.data)

    def no_network(self, method, path, timeout=20):
        """No test here reaches the real vast.ai account."""
        self.asked.append((method, path))
        raise vastacct.VastAccountError("no network in the tests")

    def own(self, obj=None, name="mine.json"):
        return write(self.tmp / "own" / name, job() if obj is None else obj)

    def origin(self, path):
        return self.guide.open({"path": str(path)})["origin"]

    def save(self, path, changes=(), **more):
        return self.guide.save({"origin": self.origin(path), "changes": list(changes), **more})

    def check(self, origin, changes=(), action="run"):
        return self.guide.check({"origin": origin, "changes": list(changes), "action": action})

    def texts(self, result, level="block"):
        return [p["text"] for p in result["problems"] if p["level"] == level]


def set_(path, value):
    return {"path": path, "value": value}


class ExamplesTest(Base):
    def test_saved_with_no_changes_nothing_is_written(self):
        path = self.own()
        before = path.read_bytes()
        out = self.save(path)
        self.assertEqual((out["saved"], out["copied"], out["origin"]), (False, False, self.origin(path)))
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((self.data / "job-files").exists())
        self.assertFalse((self.data / "job-backups").exists())

    def test_an_example_is_always_copied_with_its_own_results_folder(self):
        for example in EXAMPLES:
            before = example.read_bytes()
            opened = self.guide.open({"path": str(example)})
            self.assertEqual((opened["in_place"], opened["why_copy"]), (False, "example"), example)
            out = self.save(example)
            self.assertEqual((out["saved"], out["copied"]), (True, True), example)
            self.assertEqual(Path(out["origin"]["path"]).parent, self.data / "job-files")
            self.assertEqual(Path(out["run_dir"]).parent, self.data / "runs")
            self.assertEqual(example.read_bytes(), before)
        self.assertFalse((self.data / "job-backups").exists())

    def test_a_copy_differs_only_in_the_paths(self):
        for example in EXAMPLES:
            before = example.read_bytes()
            out = self.save(example, copy=True)
            self.assertTrue(out["copied"])
            self.assertEqual(example.read_bytes(), before)
            old, new = json.loads(before), json.loads(Path(out["origin"]["path"]).read_bytes())
            folder = example.parent

            def same_file(a, b):
                if a.startswith(workflow._REMOTE_PREFIXES):
                    self.assertEqual(a, b)
                else:
                    self.assertEqual(engine_path(folder, a), Path(b).resolve(), (example, a, b))
                    self.assertTrue(Path(b).is_absolute())

            same_file(old.pop("workflow"), new.pop("workflow"))
            if "model" in old:
                same_file(old["model"].pop("source"), new["model"].pop("source"))
            for key in ("extra_files", "input_files"):
                for a, b in zip(old.get(key, []), new.get(key, [])):
                    same_file(a.pop("source"), b.pop("source"))
            for a, b in zip(old.get("compare", {}).get("models", []), new.get("compare", {}).get("models", [])):
                same_file(a.pop("source"), b.pop("source"))
            if "model_dir" in old["output"]:
                same_file(old["output"].pop("model_dir"), new["output"].pop("model_dir"))
            old["output"].pop("dir")
            new["output"].pop("dir")
            self.assertTrue(guide.same(old, new), example)

    def test_an_own_copy_with_one_edit_differs_in_that_key(self):
        for i, example in enumerate(EXAMPLES):
            mine = write(self.tmp / f"own{i}" / example.name, example.read_bytes())
            out = self.save(mine, [set_(["calibration" if "compare" not in json.loads(example.read_bytes())
                                         else "compare", "edited"], 7)])
            self.assertEqual((out["saved"], out["copied"], out["origin"]["path"]), (True, False, str(mine)))
            old, new = json.loads(example.read_bytes()), json.loads(mine.read_bytes())
            block = "compare" if "compare" in old else "calibration"
            self.assertEqual(new[block].pop("edited"), 7)
            self.assertTrue(guide.same(old, new), example)

    def test_check_of_the_example_workflows(self):
        found = {}
        for example in (PROJECT / "examples").glob("*/*workflow*.json"):
            job_ = guide.Guide.template(self.guide)
            found[f"{example.parent.name}/{example.name}"] = guide.analyze_workflow(example, job_, example.parent)
        flux = found["flux2-klein-9b/workflow_api.json"]
        self.assertTrue(flux["ok"])
        self.assertEqual((flux["loader"]["node"], flux["loader"]["input"]), ("1", "unet_name"))
        self.assertEqual({(f["comfy_folder"], f["name"]) for f in flux["files"]},
                         {("text_encoders", "qwen3-8b-heretic-v1.4_klein9b_int8_convrot.safetensors"),
                          ("vae", "flux2-vae_small.safetensors")})
        self.assertEqual((flux["prompts"], flux["steps"]), (["a red fox in snow"], 4))
        h3 = found["minimax-h3-ref2va/workflow_api.json"]
        self.assertEqual(h3["loader"]["file"], "minimax_h3_ref2va_pruned_bf16.safetensors")
        self.assertEqual({f["comfy_folder"] for f in h3["files"]}, {"text_encoders", "vae"})
        self.assertEqual([i["name"] for i in h3["inputs"]], ["reference.png"])
        qwen = found["qwen-image-2.1-turbo/workflow_api.json"]
        self.assertEqual({f["name"] for f in qwen["files"]},
                         {"qwen3vl_8b_int8_convrot.safetensors", "qwen_image_2.1_vae_bf16.safetensors"})

    def test_the_vast_examples_are_ready_to_start(self):
        for example in EXAMPLES:
            if json.loads(example.read_bytes())["target"] != "vast":
                continue
            out = self.check(self.origin(example))
            self.assertEqual(self.texts(out), [], example)
            self.assertEqual(Path(out["target"]).parent, self.data / "job-files")
            self.assertIsNone(out["run_dir_before"])


class SaveTest(Base):
    def test_big_numbers_floats_and_unknown_keys_survive(self):
        obj = job(extra={"deep": {"x": 1.0, "y": [None, {"z": True}]}}, odd=1.0)
        obj["calibration"]["seeds"] = [BIG]
        obj["calibration"]["new_thing"] = 5.0
        path = self.own(obj)
        opened = self.guide.open({"path": str(path)})
        self.assertEqual(opened["bigints"], [{"path": ["calibration", "seeds", 0], "text": str(BIG)}])
        out = self.save(path, [{"path": ["calibration", "seeds", 1], "int": str(BIG - 1)}])
        self.assertEqual([b["text"] for b in out["bigints"]], [str(BIG), str(BIG - 1)])
        obj["calibration"]["seeds"].append(BIG - 1)
        self.assertTrue(guide.same(json.loads(path.read_bytes()), obj))
        self.assertNotIn(b"\r", path.read_bytes())
        self.assertTrue(path.read_bytes().endswith(b"}\n"))

    def test_equal_means_equal_type(self):
        path = self.own(job(x=8.0, y=True))
        before = path.read_bytes()
        self.assertFalse(self.save(path, [set_(["x"], 8.0), set_(["y"], True), {"path": ["no", "key"], "remove": True}])
                         ["saved"])
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(self.save(path, [set_(["x"], 8), set_(["y"], 1)])["saved"])
        self.assertIs(type(json.loads(path.read_bytes())["x"]), int)

    def test_changes_that_cannot_be_made(self):
        path = self.own()
        before = path.read_bytes()
        for change in ({"path": ["name", "x"], "value": 1}, {"path": ["calibration", "seeds", 5], "value": 1},
                       {"path": ["calibration", "seeds", True], "value": 1}, {"path": ["compare", "seed"], "value": 1},
                       {"path": ["input_files", 0], "value": {}}, {"path": [], "value": 1},
                       {"path": ["a"], "value": float("nan")}, {"path": ["a"], "int": "1.5"},
                       {"path": ["kind"], "value": "recipe"}):
            with self.assertRaises(ValueError, msg=change):
                self.save(path, [change])
        self.assertEqual(path.read_bytes(), before)
        out = self.save(path, [set_(["build"], {"targets": []}), set_(["depth", "steps"], 2)])
        self.assertEqual((out["job"]["build"], out["job"]["depth"]), ({"targets": []}, {"steps": 2}))

    def test_a_new_job(self):
        out = self.guide.save({"origin": {"kind": "new"}, "changes": [set_(["name"], "My: job?")]})
        path = Path(out["origin"]["path"])
        self.assertEqual(path, self.data / "job-files" / "My- job-.json")
        self.assertEqual((out["saved"], out["copied"]), (True, False))
        saved = json.loads(path.read_bytes())
        self.assertEqual(saved["output"]["dir"], (self.data / "runs" / "My- job-").as_posix())
        self.assertEqual(saved["local"], {"comfy_root": self.comfy.as_posix(), "cuda_device": None})
        self.assertEqual(saved["measure"]["formats"], ["int8_convrot", "w6a8", "nvfp4"])

    def test_two_copies_never_share_a_folder(self):
        path = self.own()
        a, b = self.save(path, copy=True), self.save(path, copy=True)
        (self.data / "runs" / "mine-3").mkdir(parents=True)
        c = self.save(path, copy=True)
        self.assertEqual([Path(x["origin"]["path"]).name for x in (a, b, c)],
                         ["mine.json", "mine-2.json", "mine-4.json"])
        self.assertEqual(len({x["job"]["output"]["dir"] for x in (a, b, c)}), 3)

    def test_a_chosen_results_folder_is_kept(self):
        chosen = (self.tmp / "my results").as_posix()
        for origin, more in (({"kind": "new"}, {}), (None, {"copy": True})):
            origin = origin or self.origin(self.own())
            for changes in ([set_(["output", "dir"], chosen)], [set_(["output"], {"dir": chosen})]):
                out = self.guide.save({"origin": origin, "changes": changes, **more})
                self.assertEqual(out["job"]["output"]["dir"], chosen)
                self.assertNotIn("earlier run", " ".join(self.texts(self.check(origin, changes), "warn")))
            for other in ("relative", "~/x", "//server/x", ""):
                out = self.guide.save({"origin": origin, "changes": [set_(["output", "dir"], other)], **more})
                self.assertEqual(Path(out["job"]["output"]["dir"]).parent, self.data / "runs", other)
        write(self.tmp / "my results" / "report.json", {})
        out = self.check({"kind": "new"}, [set_(["output", "dir"], chosen)])
        self.assertEqual(out["run_dir"], str(self.tmp / "my results"))
        self.assertIn("earlier run", " ".join(self.texts(out, "warn")))

    def test_a_copy_keeps_home_paths_and_drops_the_label(self):
        obj = job(vast={"label": "mqo-once", "max_dph": 1}, recipe="~r.json")
        obj["model"]["source"] = "~/m.safetensors"
        obj["output"] = {"dir": "out", "build_dir": "~b", "model_dir": "~/models", "work_dir": "w"}
        obj["local"] = {"comfy_root": "rel"}
        obj["custom_node_packs"] = [{"name": "p", "source": "rel"}]
        folder = self.own(obj).parent
        new = self.save(folder / "mine.json", copy=True)["job"]
        self.assertEqual(new["model"]["source"], "~/m.safetensors")
        self.assertEqual(new["output"]["model_dir"], "~/models")
        self.assertEqual(new["output"]["build_dir"], (folder / "~b").as_posix())
        self.assertEqual(new["recipe"], (folder / "~r.json").as_posix())
        self.assertEqual((new["output"]["work_dir"], new["local"], new["vast"]), ("w", {"comfy_root": "rel"}, {"max_dph": 1}))
        self.assertEqual(new["custom_node_packs"], obj["custom_node_packs"])
        obj["output"]["build_dir"] = "built"
        write(folder / "mine.json", obj)
        self.assertEqual(self.save(folder / "mine.json", copy=True)["job"]["output"]["build_dir"],
                         (folder / "built").as_posix())

    def test_a_changed_file_is_not_replaced(self):
        path = self.own()
        origin = self.origin(path)
        write(path, job(name="theirs"))
        theirs = path.read_bytes()
        with self.assertRaises(jobs.Conflict) as e:
            self.guide.save({"origin": origin, "changes": [set_(["name"], "x")]})
        self.assertEqual((e.exception.code, path.read_bytes()), ("changed", theirs))
        self.assertIn("changed on disk", " ".join(self.texts(self.check(origin), "warn")))
        out = self.guide.save({"origin": origin, "changes": [], "copy": True})
        self.assertNotEqual(out["origin"]["path"], str(path))
        self.assertEqual(path.read_bytes(), theirs)

    def test_a_copy_is_of_the_version_that_was_opened(self):
        items = [{"comfy_folder": "vae", "name": n, "source": f"C:/{n}"} for n in ("a", "b")]
        path = self.own(job(extra_files=items))
        origin = self.origin(path)
        write(path, job(extra_files=[{"comfy_folder": "vae", "name": "new", "source": "C:/new"}, *items]))
        edit = {"origin": origin, "changes": [set_(["extra_files", 0, "source"], "C:/mine")], "copy": True}
        out = self.guide.save(edit)
        self.assertEqual([(f["name"], f["source"]) for f in out["job"]["extra_files"]], [("a", "C:/mine"), ("b", "C:/b")])
        path.write_bytes(b"{ half a file")  # not readable any more: the opened version still is
        self.assertEqual(self.guide.save(edit)["job"]["extra_files"][0]["source"], "C:/mine")
        self.guide._opened.clear()  # as after the app was started again
        files = list((self.data / "job-files").iterdir())
        with self.assertRaises(jobs.Conflict) as e:
            self.guide.save(edit)
        self.assertEqual((e.exception.code, list((self.data / "job-files").iterdir())), ("changed", files))

    def test_a_file_a_job_uses_is_not_changed(self):
        path = self.own()
        before = path.read_bytes()
        for status in jobs.ACTIVE:
            self.manager.jobs["x"] = {"id": "x", "status": status, "job_file": str(path)}
            self.assertEqual(self.guide.open({"path": str(path)})["why_copy"], "in_use", status)
            with self.assertRaises(jobs.Conflict) as e:
                self.save(path, [set_(["name"], status)])
            self.assertEqual(e.exception.code, "in_use", status)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(self.save(path, [set_(["name"], status)], copy=True)["copied"])
        self.manager.jobs["x"]["status"] = "succeeded"
        self.assertFalse(self.save(path, [set_(["name"], "free")])["copied"])

    def test_an_example_reached_another_way(self):
        link = self.tmp / "link"
        target = PROJECT / "examples" / "flux2-klein-9b"
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(target), str(link))
            else:
                link.symlink_to(target, target_is_directory=True)
        except (OSError, AttributeError) as e:
            self.skipTest(f"no links here: {e}")
        # Removed before the temporary folder is, so that nothing is ever deleted through it.
        self.addCleanup(os.rmdir if os.name == "nt" else os.unlink, link)
        before = (target / "job.json").read_bytes()
        out = self.save(link / "job.json", [set_(["name"], "other")])
        self.assertTrue(out["copied"])
        self.assertEqual((target / "job.json").read_bytes(), before)

    def test_files_of_the_app_are_saved_as_copies(self):
        used = write(self.data / "runs" / "a" / "job.used.json", job())
        before = used.read_bytes()
        self.assertEqual(self.guide.open({"path": str(used)})["why_copy"], "app")
        self.assertTrue(self.save(used, [set_(["name"], "x")])["copied"])
        self.assertEqual(used.read_bytes(), before)
        mine = write(self.data / "job-files" / "a.json", job())
        self.assertFalse(self.save(mine, [set_(["name"], "x")])["copied"])

    def test_other_files_are_refused(self):
        record = write(self.data / "jobs" / "1" / "job.json", {"id": "1", "name": "run", "command": "run"})
        others = [record, self.own({"1": {"class_type": "UNETLoader", "inputs": {}}}, "wf.json"),
                  self.own({"kind": "recipe"}, "recipe.json"), self.own(b"[1]", "list.json"),
                  self.own(b'{"kind": "job", "x": NaN}', "nan.json")]
        for path in others:
            before = path.read_bytes()
            with self.assertRaises(ValueError, msg=path):
                self.guide.open({"path": str(path)})
            origin = {"kind": "file", "path": str(path), "rev": sha(path)}
            for copy_ in (False, True):
                with self.assertRaises(ValueError, msg=path):
                    self.guide.save({"origin": origin, "changes": [set_(["name"], "x")], "copy": copy_})
            self.assertEqual(path.read_bytes(), before)
        for path in ("\\\\server\\share\\job.json", "//server/share/job.json", "job.json"):
            with self.assertRaises(ValueError):
                self.guide.open({"path": path})

    def test_a_failed_backup_stops_the_save(self):
        path = self.own()
        before = path.read_bytes()
        (self.data / "job-backups").write_text("in the way")
        with self.assertRaisesRegex(ValueError, "backup"):
            self.save(path, [set_(["name"], "x")])
        self.assertEqual(path.read_bytes(), before)

    def test_the_first_backup_and_the_newest_are_kept(self):
        path = self.own()
        first = path.read_bytes()
        versions = [first]
        for i in range(12):
            self.save(path, [set_(["name"], f"v{i}")])
            versions.append(path.read_bytes())
        kept = [p.read_bytes() for p in (self.data / "job-backups").iterdir()]
        self.assertEqual(sorted(kept), sorted([first, *versions[-6:-1]]))

    def test_a_crash_leaves_the_old_or_the_new_file(self):
        path = self.own()
        before = path.read_bytes()
        with unittest.mock.patch.object(guide.os, "replace", side_effect=OSError("crash")):
            with self.assertRaises(OSError):
                self.save(path, [set_(["name"], "x")])
        self.assertEqual(path.read_bytes(), before)
        real = os.replace

        def after(a, b):
            real(a, b)
            raise OSError("crash")

        with unittest.mock.patch.object(guide.os, "replace", after):
            with self.assertRaises(OSError):
                self.save(path, [set_(["name"], "x")])
        self.assertEqual(json.loads(path.read_bytes())["name"], "x")
        self.assertEqual([p.name for p in path.parent.iterdir()], ["mine.json"])

    def test_the_folders_of_the_settings(self):
        for key in ("job_dir", "runs_dir"):
            for bad in (PROJECT / "examples" / "x", self.data / "jobs", "relative", "//server/share"):
                with self.assertRaises(ValueError, msg=bad):
                    self.manager.update_settings({key: str(bad)})
        self.manager.update_settings({"job_dir": str(self.tmp / "j"), "runs_dir": str(self.tmp / "r")})
        out = self.guide.save({"origin": {"kind": "new"}, "changes": []})
        self.assertEqual(Path(out["origin"]["path"]), self.tmp / "j" / "job.json")
        self.assertEqual(out["run_dir"], str(self.tmp / "r" / "job"))
        self.manager.update_settings({"job_dir": "", "runs_dir": ""})
        self.assertEqual(self.guide.job_dir(), self.data / "job-files")


class CheckTest(Base):
    def ready(self):
        write(self.tmp / "own" / "m.safetensors", model_bytes())
        write(self.tmp / "own" / "wf.json", {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a"}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "seed": 1, "steps": 4}}})
        return self.own()

    def test_a_ready_job(self):
        out = self.check(self.origin(self.ready()))
        self.assertEqual(self.texts(out), [])
        self.assertFalse((self.data / "job-files").exists())

    def test_a_new_job_says_what_is_missing(self):
        out = self.check({"kind": "new"})
        self.assertEqual({p["step"] for p in out["problems"] if p["level"] == "block"}, {"model", "workflow", "scenes"})
        self.assertEqual(Path(out["target"]).parent, self.data / "job-files")

    def test_the_problems(self):
        origin = self.origin(self.ready())
        cases = [
            ([set_(["model", "source"], "gone.safetensors")], "was not found"),
            ([set_(["workflow"], "gone.json")], "workflow file was not found"),
            ([set_(["calibration", "prompts"], [])], "prompt"),
            ([set_(["calibration", "seeds"], [])], "seed"),
            ([set_(["measure", "formats"], [])], "number format"),
            ([set_(["measure", "sensitivity"], {"steps": 9})], "model-output test"),
            ([set_(["target"], "vast")], "limit above zero"),
            ([set_(["local", "cuda_device"], 3)], "no graphics card number"),
            ([set_(["local", "comfy_root"], str(self.tmp))], "No ComfyUI"),
            ([set_(["extra_files"], [{"comfy_folder": "vae", "name": "v.safetensors", "source": "local"}])],
             "is not in ComfyUI"),
        ]
        for changes, expected in cases:
            self.assertIn(expected, " ".join(self.texts(self.check(origin, changes))), changes)
        self.assertIn("block test", " ".join(self.texts(self.check(origin, [set_(["depth", "steps"], 9)], "depth"))))
        warned = " ".join(self.texts(self.check(origin, [set_(["target"], "vast")], "depth"), "warn"))
        self.assertIn("always runs on this PC", warned)
        moved = self.check(origin, [set_(["output", "dir"], "elsewhere"), set_(["output", "model_dir"], "~/x")])
        self.assertIsNotNone(moved["run_dir_before"])
        self.assertIn("~", " ".join(self.texts(moved, "warn")))

    def warned(self, origin, *changes, **vast):
        vast = {"max_dph": 1, "max_total_usd": 2, "max_hours": 4, **vast}
        return " ".join(self.texts(self.check(origin, [set_(["target"], "vast"), set_(["vast"], vast), *changes]), "warn"))

    def test_files_that_must_be_uploaded_are_named_with_what_that_costs(self):
        path = self.ready()
        origin = self.origin(path)
        self.assertNotIn("uploaded", self.warned(origin))  # a few kilobytes
        with open(path.parent / "m.safetensors", "ab") as f:
            f.truncate(26_280_000)
        with unittest.mock.patch.object(guide, "SAY_UPLOAD_BYTES", 1000), \
                unittest.mock.patch.object(guide.Path, "stat", autospec=True, side_effect=lambda p, **k: _Big(real_stat(p, **k))):
            text = self.warned(origin)
            self.assertIn("This file is on this PC and must be uploaded first: m.safetensors (26.3 GB).", text)
            self.assertIn("about 2.9 hours at 20 Mbit/s", text)
            self.assertIn("The rented machine costs money meanwhile", text)
            self.assertNotIn("Most hours is", text)
            text = self.warned(origin, max_total_usd=1)
            self.assertIn("The most in total, $1, is used up in about", text)
            self.assertIn("at $1.00 an hour, but the job is expected to need", text)
            text = self.warned(origin, max_hours=2)
            self.assertIn("Most hours is 2, but the job is expected to need about", text)
            self.assertIn("and the upload about 2.9 hours more. At the limit it is stopped, finished or not.", text)
            self.assertNotIn("rough guess", text)
            own = [set_(["target"], "instance"), set_(["vast"], {"instance_id": 5, "max_total_usd": 2, "max_hours": 4})]
            self.assertIn("Your instance costs money meanwhile", " ".join(self.texts(self.check(origin, own), "warn")))
            self.assertNotIn("uploaded", " ".join(self.texts(self.check(origin), "warn")))  # on this PC

    def test_a_list_of_files_that_is_not_one_is_no_crash(self):
        origin = self.origin(self.ready())
        for changes in (set_(["extra_files"], [{"source": 5}, {"source": "local"}, {"source": "local", "name": 3, "comfy_folder": []}]),
                        set_(["input_files"], [{"source": "gone.png", "name": "a"}]), set_(["model"], {"source": "local", "name": 7}),
                        set_(["measure", "sensitivity"], 5), set_(["calibration", "prompts"], 7)):
            self.warned(origin, changes)

    def test_most_hours_under_the_estimate(self):
        origin = self.origin(self.ready())
        far = set_(["model", "source"], "hf:a/b/m.safetensors")
        text = self.warned(origin, far, max_hours=0.5)
        self.assertIn("Most hours is 0.5, but the job is expected to need about", text)
        self.assertIn("rough guess", text)
        self.assertNotIn("Most hours is", self.warned(origin, far, max_hours=9))

    def test_several_cards_need_a_choice(self):
        origin = self.origin(self.ready())
        self.cards.append(dict(CARD, index=1))
        self.assertIn("several graphics cards", " ".join(self.texts(self.check(origin))))
        self.assertEqual(self.texts(self.check(origin, [set_(["local", "cuda_device"], 1)])), [])

    def test_files_the_workflow_loads(self):
        path = self.ready()
        wf = json.loads((path.parent / "wf.json").read_bytes())
        wf["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": "sub\\v.safetensors"}}
        wf["5"] = {"class_type": "LoadImage", "inputs": {"image": "in.png"}}
        write(path.parent / "wf.json", wf)
        origin = self.origin(path)
        here = " ".join(self.texts(self.check(origin)))
        self.assertIn("not found on this PC", here)
        self.assertIn("in.png", here)
        write(self.comfy / "models" / "vae" / "sub" / "v.safetensors", b"x")
        write(self.comfy / "input" / "in.png", b"x")
        self.assertEqual(self.texts(self.check(origin)), [])
        vast = [set_(["target"], "vast"), set_(["vast"], {"max_dph": 1, "max_total_usd": 2, "max_hours": 1})]
        there = " ".join(self.texts(self.check(origin, vast)))
        self.assertIn("subfolder", there)
        self.assertIn("input files", there)

    def test_network_paths_are_not_touched(self):
        origin = self.origin(self.ready())
        share = "\\\\server\\share\\m.safetensors"
        real = os.stat

        def watched(path, *args, **kwargs):
            self.assertNotIn("server", str(path))
            return real(path, *args, **kwargs)

        with unittest.mock.patch("os.stat", watched):
            out = self.check(origin, [set_(["model", "source"], share), set_(["workflow"], "//server/w.json"),
                                      set_(["output", "dir"], "//server/out"),
                                      set_(["local", "comfy_root"], "//server/comfy")])
            self.guide.model({"source": share})
        self.assertIn("network", " ".join(self.texts(out, "warn")))

    def test_damaged_settings_are_a_problem_not_a_crash(self):
        origin = self.origin(self.ready())
        for changes in ([set_(["model"], "x")], [set_(["extra_files"], 3)], [set_(["calibration", "steps"], "x")],
                        [set_(["workflow"], 3)], [set_(["output"], {"dir": 4})]):
            self.assertTrue(self.check(origin, changes)["problems"] is not None, changes)

    def test_every_level_passes_the_engine(self):
        for action, chosen in guide.levels().items():
            for name, changes in chosen.items():
                out = guide.apply_changes(self.guide.template(), changes)
                guide._check_sensitivity(out)
                if action == "depth":
                    depth.command_config(out)
        quick = guide.apply_changes(self.guide.template(), guide.levels()["run"]["thorough"]
                                    + guide.levels()["run"]["standard"])
        self.assertTrue(guide.same(quick, self.guide.template()))

    def test_the_block_results(self):
        write(self.comfy / "models" / "diffusion_models" / "m.safetensors", model_bytes())
        doc = write(self.tmp / "depth.json", {
            "kind": "depth", "complete": True, "model": {"name": "m.safetensors", "source": "hf:a/b/m.safetensors"},
            "stacks": {"blocks": 50}, "noise_floor": {"rel_l2": 0.001},
            "sets": [{"names": ["b"], "size": 8, "drop": {"blocks": [6, 7, 8, 9, 10, 11, 13]}, "rel_l2": 0.05,
                      "speedup": 1.19}, {"names": ["a"], "size": 2, "drop": {"blocks": [3]}, "rel_l2": 0.01}]})
        out = self.guide.blocks({"path": str(doc)})
        self.assertEqual([s["drop"] for s in out["sets"]], ["blocks:3", "blocks:6-11,13"])
        self.assertEqual(out["model"], str(self.comfy / "models" / "diffusion_models" / "m.safetensors"))
        self.assertEqual((out["noise"], out["model_name"]), (0.001, "m.safetensors"))


class ModelAndWorkflowTest(Base):
    def test_a_model_file(self):
        path = write(self.tmp / "m.safetensors", model_bytes())
        out = self.guide.model({"source": f'"{path}"'})
        self.assertEqual((out["ok"], out["source"], out["dtype"], out["stacks"], out["can_prune"], out["pruned"]),
                         (True, str(path), "bf16", [{"name": "blocks", "count": 3}], True, None))
        self.assertFalse(self.guide.model({"source": str(self.tmp / "no.safetensors")})["ok"])

    def test_pasted_addresses(self):
        cases = {
            "https://huggingface.co/o/r/blob/main/d/m.safetensors": "hf:o/r/d/m.safetensors",
            "https://huggingface.co/o/r/resolve/abc/m%20x.safetensors?download=true": "hf:o/r@abc/m x.safetensors",
            "https://civitai.com/models/12/name?modelVersionId=34": "civitai:34",
            "https://civitai.com/api/download/models/34?type=Model": "civitai:34",
            "hf:o/r/m.safetensors": "hf:o/r/m.safetensors",
            "hf-bucket:o/b/m.safetensors": "hf-bucket:o/b/m.safetensors",
        }
        for pasted, source in cases.items():
            out = self.guide.model({"source": pasted})
            self.assertEqual((out["ok"], out["source"], out["kind"]), (True, source, "remote"), pasted)
        for bad in ("https://civitai.com/models/12", "https://huggingface.co/o/r", "https://example.com/m.safetensors",
                    "civitai:abc", "hf:o/r", ""):
            self.assertFalse(self.guide.model({"source": bad})["ok"], bad)

    def test_workflows_that_cannot_be_used(self):
        for content, code in (({"nodes": [], "links": []}, "editor"), ([1], "not_workflow"),
                              ({"1": {"class_type": "SaveImage", "inputs": {}}}, "no_loader")):
            path = write(self.tmp / "w.json", content)
            out = self.guide.workflow({"path": str(path)})
            self.assertEqual((out["ok"], out["code"]), (False, code))
        self.assertEqual(self.guide.workflow({"path": str(self.tmp / "none.json")})["code"], "missing")
        mine = self.own()
        write(mine.parent / "w.json", {"nodes": []})
        self.assertEqual(self.guide.workflow({"path": "w.json", "origin": self.origin(mine)})["code"], "editor")


class AppTest(Base):
    def test_submit_with_rev(self):
        path = self.own()
        with self.assertRaises(jobs.Conflict):
            self.manager.submit("run", [str(path)], job_file=str(path), rev="0" * 64)
        self.assertEqual(self.manager.jobs, {})
        with unittest.mock.patch.object(self.manager, "_launch"):
            rec = self.manager.submit("run", [str(path)], job_file=str(path), rev=sha(path))
        self.assertEqual(rec["name"], "mine")
        self.assertEqual(server.build_command({"kind": "depth-dry-run", "job_file": str(path)}),
                         ("depth", [str(path), "--dry-run"], str(path)))

    def test_renting_needs_a_yes(self):
        path = self.own(job(target="vast", vast={"max_total_usd": 4.5, "max_hours": 3}))
        odd = self.own(job(target="vast"), "odd name.txt")
        local = self.own(name="local.json")

        def post(body, **more):
            command, args, job_file = server.build_command(body)
            return self.manager.submit(command, args, job_file=job_file, **more)

        renting = [{"kind": "run", "job_file": str(path)}, {"kind": "custom", "args": f'run "{path}"'},
                   {"kind": "custom", "args": f'mqo run "{odd}"'}]
        with unittest.mock.patch.object(self.manager, "_launch"):
            for body in renting:
                with self.assertRaises(jobs.Conflict, msg=body) as e:
                    post(body, rent_ok=False)
                self.assertEqual(e.exception.code, "rents")
            self.assertEqual(e.exception.extra, {"max_total_usd": None, "max_hours": None})
            self.assertEqual(self.manager.jobs, {})
            for body in ({"kind": "dry-run", "job_file": str(path)},
                         {"kind": "run", "job_file": str(path), "force_local": True},
                         {"kind": "custom", "args": f'run --force-local "{path}"'},
                         {"kind": "custom", "args": f'run "{path}" --dry-run'},
                         {"kind": "calibrate", "job_file": str(path)}, {"kind": "run", "job_file": str(local)}):
                post(body, rent_ok=False)
                self.manager.jobs.clear()  # nothing is launched here, so each stays queued
            rec = post(renting[2], rent_ok=True)
            self.assertEqual((rec["target"], rec["heavy"], rec["job_file"]), ("vast", False, str(odd)))
            self.assertTrue(post({"kind": "run", "job_file": str(path)}, rent_ok=True)["vast_label_prefix"])
        app = server.App(0, self.tmp / "data2")  # fresh: a manager launches the queued records it finds
        httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
        app.port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        other = self.own(job(target="vast", vast={"max_total_usd": 4.5, "max_hours": 3}), "other.json")
        with unittest.mock.patch.object(app.manager, "_launch"):
            for yes in (None, "true", 1, True):
                body = {"kind": "run", "job_file": str(other), "rev": sha(other), "rent_ok": yes}
                req = urllib.request.Request(f"http://127.0.0.1:{app.port}/api/jobs", data=json.dumps(body).encode(),
                                             headers={"X-RulZ-Token": app.token}, method="POST")
                if yes is True:
                    with urllib.request.urlopen(req) as r:
                        self.assertEqual(r.status, 200)
                    continue
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(req)
                with contextlib.closing(e.exception):
                    out = json.loads(e.exception.read())
                self.assertEqual((e.exception.code, out["code"], out["max_total_usd"], out["max_hours"]),
                                 (409, "rents", 4.5, 3), yes)

    def test_the_card_probe_runs_in_its_own_process(self):
        done = subprocess.CompletedProcess([], 0, json.dumps([CARD]), "")
        with unittest.mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1", "KEPT": "yes"}), \
                unittest.mock.patch("subprocess.run", return_value=done) as run:
            self.assertEqual(REAL_PROBE(), ([CARD], None))
        args, kwargs = run.call_args
        self.assertEqual(args[0][1:3], ["-I", "-c"])
        self.assertNotIn("CUDA_VISIBLE_DEVICES", kwargs["env"])
        self.assertEqual((kwargs["env"]["KEPT"], kwargs["timeout"]), ("yes", 10))
        compile(args[0][3], "probe", "exec")
        with unittest.mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("x", 10)):
            self.assertEqual(REAL_PROBE()[0], [])

    def test_no_torch(self):
        code = """
import json, os, sys, tempfile
from pathlib import Path
from mqo.app import guide, jobs, server
guide.run_gpu_probe = lambda: ([], None)
guide._vast_key = lambda: False
data = Path(tempfile.mkdtemp(dir=sys.argv[1]))
(data / "settings.json").write_text(json.dumps({"python": sys.executable}))
g = guide.Guide(jobs.JobManager(data), data)
g.info({})
for p in (jobs.PROJECT / "examples").glob("*/*job*.json"):
    origin = g.open({"path": str(p)})["origin"]
    for action in guide.ACTIONS:
        g.check({"origin": origin, "changes": [], "action": action})
    g.save({"origin": origin, "changes": [], "copy": True})
    g.workflow({"path": "workflow_api.json", "origin": origin})
g.model({"source": "hf:a/b/c.safetensors"})
model = Path(sys.argv[2])
g.model({"source": str(model)})
(data / "d.json").write_text(json.dumps({"kind": "depth", "sets": []}))
g.blocks({"path": str(data / "d.json")})
print(sorted(m for m in ("torch", "requests", "numpy", "safetensors") if m in sys.modules))
"""
        model = write(self.tmp / "m.safetensors", model_bytes())
        r = subprocess.run([sys.executable, "-c", code, str(self.tmp), str(model)], cwd=str(PROJECT),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout.strip(), "[]", r.stderr)

    def test_routes(self):
        app = server.App(0, self.data)
        httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
        app.port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def call(route, body, token=app.token):
            req = urllib.request.Request(f"http://127.0.0.1:{app.port}{route}", data=json.dumps(body).encode(),
                                         headers={"X-RulZ-Token": token}, method="POST")
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with contextlib.closing(e):
                    return e.code, json.loads(e.read())

        for route in server.GUIDE_ROUTES:
            self.assertEqual(call("/api/guide/" + route, {}, token="no")[0], 403)
        status, info = call("/api/guide/info", {})
        self.assertEqual((status, info["gpus"], info["vast_key"]), (200, [CARD], True))
        path = self.own()
        origin = call("/api/guide/open", {"path": str(path)})[1]["origin"]
        big = {"origin": origin, "changes": [set_(["note"], "x" * 2_000_000)]}
        self.assertEqual(call("/api/guide/check", big)[0], 200)
        write(path, job(name="other"))
        status, out = call("/api/guide/save", {"origin": origin, "changes": []})
        self.assertEqual((status, out["code"]), (409, "changed"))
        status, out = call("/api/jobs", {"kind": "run", "job_file": str(path), "rev": origin["rev"]})
        self.assertEqual((status, out["code"]), (409, "changed"))
        self.assertEqual(call("/api/guide/open", {"path": "nope"})[0], 400)
        self.assertEqual(call("/api/settings", {"job_dir": str(self.tmp / "j")})[1]["job_dir"], str(self.tmp / "j"))


class RentAgainTest(Base):
    def test_run_again_asks_when_the_file_rents_by_now(self):
        path = self.own(job(target="local"))
        with unittest.mock.patch.object(self.manager, "_launch"):
            first = self.manager.submit("run", [str(path)], job_file=str(path), rent_ok=False)
            self.manager.jobs[first["id"]]["status"] = "succeeded"
            write(path, job(target="vast"))
            with self.assertRaises(jobs.Conflict) as e:
                self.manager.retry(first["id"], rent_ok=False)
            self.assertEqual((e.exception.code, len(self.manager.jobs)), ("rents", 1))
            self.assertEqual(self.manager.retry(first["id"], rent_ok=True)["target"], "vast")

    def test_run_again_over_http(self):
        app = server.App(0, self.tmp / "data2")
        httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
        app.port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        path = self.own(job(target="vast", vast={"max_total_usd": 4.5, "max_hours": 3}))
        with unittest.mock.patch.object(app.manager, "_launch"):
            first = app.manager.submit("run", [str(path)], job_file=str(path), rent_ok=True)
            app.manager.jobs[first["id"]]["status"] = "succeeded"

            def again(body):
                req = urllib.request.Request(f"http://127.0.0.1:{app.port}/api/jobs/{first['id']}/retry", method="POST",
                                             data=json.dumps(body).encode(), headers={"X-RulZ-Token": app.token})
                return urllib.request.urlopen(req, timeout=10)

            with self.assertRaises(urllib.error.HTTPError) as e:
                again({})
            answer = json.loads(e.exception.read())
            self.assertEqual((e.exception.code, answer["code"], answer["max_total_usd"]), (409, "rents", 4.5))
            self.assertEqual(len(app.manager.jobs), 1)
            with again({"rent_ok": True}) as r:
                self.assertEqual(r.status, 200)

    def test_a_waiting_local_job_never_rents(self):
        path = self.own(job(target="local"))
        with unittest.mock.patch.object(self.manager, "_launch"):
            rec = self.manager.submit("run", [str(path)], job_file=str(path), rent_ok=False)
        write(path, job(target="vast"))
        with unittest.mock.patch.object(jobs.subprocess, "Popen") as popen:
            self.manager._launch(rec)
        popen.assert_not_called()
        self.assertEqual(rec["status"], "failed")
        self.assertIn("vast.ai", rec["error"])

    def test_only_a_job_for_vast_may_rent(self):
        path = self.own(job(target="local"))
        with unittest.mock.patch.object(jobs.subprocess, "Popen") as popen, \
                unittest.mock.patch.object(self.manager, "_save"), unittest.mock.patch.object(jobs, "proc_start"), \
                unittest.mock.patch.dict(os.environ, {"MQO_NO_RENT": "1"}):
            for target in ("local", "vast"):
                rec = {"id": "x" + target, "command": "run", "args": [str(path)], "target": target, "display": "",
                       "python": "python"}
                (self.manager._dir(rec["id"])).mkdir(parents=True)
                self.manager._launch(rec)
                self.assertEqual(popen.call_args.kwargs["env"].get("MQO_NO_RENT"), "1" if target == "local" else None)

    def test_the_run_itself_refuses_to_rent(self):
        try:
            from mqo import cli
            from mqo.remote import vast
        except Exception as e:  # noqa: BLE001 - no usable torch here
            self.skipTest(f"the engine cannot be imported: {e}")
        path = self.own(job(target="vast"))
        with unittest.mock.patch.object(vast, "run_vast", return_value="x") as rent:
            args = unittest.mock.Mock(job=str(path), force_local=False, dry_run=False)
            with unittest.mock.patch.dict(os.environ, {"MQO_NO_RENT": "1"}):
                with self.assertRaisesRegex(ValueError, "vast.ai"):
                    cli.cmd_run(args)
            rent.assert_not_called()
            with unittest.mock.patch.dict(os.environ):
                os.environ.pop("MQO_NO_RENT", None)
                cli.cmd_run(args)
            rent.assert_called_once()


class SameAsTheEngineTest(unittest.TestCase):
    """The checks repeated without torch give the engine's verdicts."""

    def test_natural_key_sensitivity_floor_and_input_files(self):
        try:
            from mqo import inspect_model, pipeline, sensitivity, sources, verify
        except Exception as e:  # noqa: BLE001 - no usable torch here
            self.skipTest(f"the engine cannot be imported: {e}")
        for name in ("1", "10", "a2b", "12:3"):
            self.assertEqual(workflow.natural_key(name), inspect_model.natural_key(name))

        def verdict(check, value):
            try:
                check(value)
                return True
            except ValueError:
                return False

        sens = [None, False, 1, {}, {"enabled": False}, {"enabled": 1}, {"nope": 1}, {"granularity": "x"},
                {"steps": 0}, {"steps": 8}, {"steps": 9}, {"runs": 3}, {"steps": 4, "runs": 2}]
        for raw in sens:
            for formats in (None, ["int8_convrot"]):
                j = {"calibration": {"steps": 8, "seeds": [1, 2]},
                     "measure": {"sensitivity": raw, "formats": formats}}
                self.assertEqual(verdict(guide._check_sensitivity, j), verdict(sensitivity.validate_config, j), raw)
        for ver in ({}, {"seed_floor": 1}, {"seed_floor": True}, {"seed_floor": True, "floor_seed_offset": 0},
                    {"seed_floor": True, "seeds": [1, 1001]}, {"seed_floor": True, "seeds": ["1"]}):
            self.assertEqual(verdict(guide._check_floor, {"verify": ver}),
                             verdict(verify.validate_floor, {"verify": ver}), ver)
        for refs in (None, [], ["nvfp4"], ["x"], "nvfp4"):
            j = {"verify": {"references": refs}}
            self.assertEqual(verdict(guide._check_references, j), verdict(pipeline.reference_formats, j), refs)
        for files in (None, {}, [{"source": "local", "name": "a"}], [{"source": "a", "name": "a/b"}],
                      [{"source": "a", "name": "a"}, {"source": "b", "name": "A"}], [{"source": "a", "name": "a"}]):
            j = {"input_files": files}
            self.assertEqual(verdict(guide._input_file_specs, j), verdict(sources.input_file_specs, j), files)


REAL_PROBE = guide.run_gpu_probe

if __name__ == "__main__":
    unittest.main()
