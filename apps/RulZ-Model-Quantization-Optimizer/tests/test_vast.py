import gzip
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mqo
from mqo.remote import reaper, vast

BOOTSTRAP = Path(vast.__file__).with_name("bootstrap.sh")


REAL_KEYS = vast._keys  # the setUp patches vast._keys; this one reads mqo.config.secret_sources


def offer(id, price, **extra):
    base = {"id": id, "gpu_name": "RTX 5090", "gpu_ram": 32607, "cpu_ram": 64150, "num_gpus": 1,
            "inet_down": 1684.0, "inet_down_cost": .0026, "inet_up_cost": .0026,
            "geolocation": "South Korea, KR", "disk_space": 200, "compute_cap": 1200,
            "cuda_max_good": 13.0, "reliability2": .99, "verification": "verified", "rentable": True, "is_bid": False,
            "dph_total": price}
    base.update(extra)
    return base


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Api:
    """Fake vast API; records calls in order and shares a log with the other fakes."""

    def __init__(self, log, statuses=None, put=None, instances=None, dph=None):
        self.log, self.payload, self.query = log, None, None
        self.statuses = statuses or [{"actual_status": "running", "ssh_host": "host", "ssh_port": 22}]
        self.put, self.instances, self.dph = put, instances or [], dph

    def __call__(self, method, path, key, **kwargs):
        self.log.append((method, path))
        if method == "POST":
            self.query = kwargs["json"]
            return {"offers": [offer(1, .5)]}
        if method == "PUT":
            self.payload = kwargs["json"]
            if callable(self.put):
                return self.put()
            return self.put if self.put is not None else {"new_contract": 42}
        if path == "instances/":
            return {"instances": [dict(i, label=self.payload["label"]) if i.get("label") == "LABEL" else i for i in self.instances]}
        item = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(item, Exception):
            raise item
        item = dict(item)
        if self.dph:
            item["dph_total"] = self.dph
        return {"instances": item}


class VastBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "workflow.json").write_text("{}", encoding="utf-8")
        (self.root / "model.safetensors").write_bytes(b"x")
        self.job = {"name": "my job!", "model": {"source": str(self.root / "model.safetensors")}, "workflow": "workflow.json",
                    "vast": {"max_total_usd": 10, "max_hours": 4}, "output": {"model_dir": str(self.root / "models")}}
        self.log = []
        self.clock = Clock()
        self.destroyed = []
        self.held = set()  # keys that only the launcher's Settings hold (never this PC's real files)
        for p in (patch.object(vast, "_keys", side_effect=lambda: ({"VAST_API_KEY": "secret", "HF_TOKEN": "", "CIVITAI_TOKEN": ""}, set(self.held))),
                  patch.object(vast.time, "monotonic", side_effect=self.clock.monotonic),
                  patch.object(vast.time, "sleep", side_effect=self.clock.sleep)):
            p.start()
            self.addCleanup(p.stop)

    def run_job(self, api, *, ssh=None, scp=None, destroy=None, start_reaper=True):
        log = self.log

        def default_ssh(host, port, command, **kwargs):
            log.append(("ssh", command, kwargs.get("timeout")))
            return SimpleNamespace(stdout="complete\n", returncode=0)

        def default_scp(host, port, source, target, **kwargs):
            log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if str(source).startswith("root@") and kwargs.get("recursive"):  # like scp -r host:dir existing/
                got = Path(target) / str(source).rsplit("/", 1)[1]
                got.mkdir(exist_ok=True)
                (got / "report.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        def default_destroy(instance, key, **kwargs):
            log.append(("DESTROY", instance))
            self.destroyed.append(instance)
            return True
        stack = [patch.object(vast, "_api", side_effect=api), patch.object(vast, "_ssh", side_effect=ssh or default_ssh),
                 patch.object(vast, "_scp", side_effect=scp or default_scp),
                 patch.object(vast.reaper, "destroy_with_retry", side_effect=destroy or default_destroy)]
        if start_reaper:
            stack.append(patch.object(vast, "_start_reaper", side_effect=lambda *a, **k: log.append(("reaper", a[0]))))
        for p in stack:
            p.start()
            self.addCleanup(p.stop)
        return vast.run_vast(self.root / "job.json", self.job, self.root / "out")

    def kinds(self):
        return [e[0] for e in self.log]


class OfferTests(VastBase):
    def test_filter_and_cheapest(self):
        bad = offer(3, .01, compute_cap=890)
        with patch.object(vast, "_api", return_value={"offers": [offer(1, .5), bad, offer(2, .2)]}):
            self.assertEqual(vast._offer(self.job, "secret")["id"], 2)

    def test_pack_plan_and_upload(self):
        pack = self.root / 'pack'
        pack.mkdir()
        (pack / '.tracking').write_text('node.py\n', encoding='utf-8')
        (pack / 'node.py').write_text('pass', encoding='utf-8')
        self.job['custom_node_packs'] = [{'name': 'pack', 'source': str(pack)}]
        remote_job, _, _ = vast._plan_inputs(self.root / 'job.json', self.job)
        self.assertEqual(remote_job['custom_node_packs'], [{'name': 'pack', 'archive': vast.REMOTE + '/packs/pack.tar.gz', 'single_file': False}])
        self.assertTrue(remote_job['local']['load_custom_nodes'])
        self.assertNotIn(str(pack), json.dumps(remote_job))
        self.run_job(Api(self.log))
        self.assertTrue(any(e[0] == 'scp' and e[2].endswith('/packs/pack.tar.gz') for e in self.log))

    def test_pack_validation(self):
        pack = self.root / 'pack'
        pack.mkdir()
        (pack / '.tracking').write_text('', encoding='utf-8')
        for entries in ([{'name': '../bad', 'source': str(pack)}],
                        [{'name': 'other', 'source': str(pack)}],
                        [{'name': 'pack', 'source': str(pack)}, {'name': 'PACK', 'source': str(pack)}],
                        [{'name': 'pack', 'source': 'relative'}], [42]):
            self.job['custom_node_packs'] = entries
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                vast._plan_inputs(self.root / 'job.json', self.job)
        (pack / '.tracking').write_text('../bad\n', encoding='utf-8')
        self.job['custom_node_packs'] = [{'name': 'pack', 'source': str(pack)}]
        with self.assertRaises(ValueError):
            vast._plan_inputs(self.root / 'job.json', self.job)
        (pack / '.tracking').write_text('node.py\n', encoding='utf-8')
        (pack / 'node.py').write_text('contents', encoding='utf-8')
        with patch.object(vast, 'PACKS_TOTAL_LIMIT', 1), self.assertRaisesRegex(ValueError, '800 MB'):
            vast._plan_inputs(self.root / 'job.json', self.job)

    def test_pack_changed_after_planning_destroys_instance(self):
        pack = self.root / 'pack'
        pack.mkdir()
        (pack / '.tracking').write_text('node.py\n', encoding='utf-8')
        node = pack / 'node.py'
        node.write_text('x', encoding='utf-8')
        self.job['custom_node_packs'] = [{'name': 'pack', 'source': str(pack)}]
        original = vast._plan_inputs
        def changed(*args):
            result = original(*args)
            node.write_text('much larger', encoding='utf-8')
            return result
        with patch.object(vast, '_plan_inputs', side_effect=changed), patch.object(vast, 'PACKS_TOTAL_LIMIT', 2):
            with self.assertRaisesRegex(ValueError, '800 MB'):
                self.run_job(Api(self.log))
        self.assertEqual(self.destroyed, [42])

    def test_vast_always_loads_custom_nodes(self):
        self.job['local'] = {'load_custom_nodes': False}
        remote_job, _, _ = vast._plan_inputs(self.root / 'job.json', self.job)
        self.assertTrue(remote_job['local']['load_custom_nodes'])

    def test_pack_kind_changed_after_planning_destroys_instance(self):
        pack = self.root / 'pack.py'
        pack.write_text('pass', encoding='utf-8')
        self.job['custom_node_packs'] = [{'name': 'pack', 'source': str(pack)}]
        original = vast._plan_inputs
        def changed(*args):
            result = original(*args)
            pack.unlink()
            pack.mkdir()
            return result
        with patch.object(vast, '_plan_inputs', side_effect=changed), self.assertRaisesRegex(ValueError, 'changed'):
            self.run_job(Api(self.log))
        self.assertEqual(self.destroyed, [42])

    def test_rejects_bids_old_cuda_and_cheap_unreliable(self):
        offers = [offer(1, .01, is_bid=True), offer(2, .02, cuda_max_good=12.8), offer(3, .03, reliability2=.5),
                  offer(4, .04, gpu_name="RTX 4090"), offer(5, .9)]
        with patch.object(vast, "_api", return_value={"offers": offers}):
            self.assertEqual(vast._offer(self.job, "secret")["id"], 5)

    def test_rejects_small_ram_multi_gpu_unverified_excluded_country_dear_traffic_and_slow_download(self):
        offers = [offer(1, .01, cpu_ram=31193), offer(2, .02, num_gpus=2), offer(3, .03, verification="unverified"),
                  offer(4, .04, geolocation="China, CN"),
                  offer(6, .05, inet_down_cost=.052), offer(7, .06, inet_down=415.7),
                  offer(5, .9)]
        with patch.object(vast, "_api", return_value={"offers": offers}):
            self.assertEqual(vast._offer(self.job, "secret")["id"], 5)

    def test_query_uses_documented_fields(self):
        with patch.object(vast, "_api", return_value={"offers": [offer(1, .5)]}) as api:
            vast._offer(self.job, "secret")
        query = api.call_args.kwargs["json"]
        self.assertEqual(query["type"], "ondemand")
        self.assertEqual(query["gpu_name"], {"in": ["RTX 5090"]})
        self.assertLessEqual(query["gpu_ram"]["gte"], 32607)  # what a 5090 reports
        self.assertEqual(query["allocated_storage"], 150.0)
        self.assertEqual(query["cuda_max_good"], {"gte": 13.0})
        self.assertIn("reliability", query)
        self.assertNotIn("reliability2", query)

    def test_dry_run_never_rents(self):
        with patch.object(vast, "_api", return_value={"offers": [offer(1, .5)]}) as api:
            vast.run_vast(self.root / "job.json", self.job, self.root / "out", dry_run=True)
        self.assertEqual(api.call_count, 1)

    def test_cost_refusal(self):
        self.job["vast"]["max_total_usd"] = .01
        with patch.object(vast, "_api", return_value={"offers": [offer(1, .5)]}) as api:
            with self.assertRaises(ValueError):
                vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        self.assertEqual(api.call_count, 1)


class RunTests(VastBase):
    def test_success_copies_then_destroys(self):
        api = Api(self.log, dph=.55)
        self.run_job(api)
        kinds = self.kinds()
        self.assertEqual(self.destroyed, [42])
        self.assertLess(max(i for i, k in enumerate(kinds) if k == "scp"), kinds.index("DESTROY"))
        self.assertIn("reaper", kinds)
        self.assertRegex(api.payload["label"], r"^mqo-my-job-[0-9a-f]{8}$")
        out = json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))
        self.assertEqual(out["outcome"], "complete")
        self.assertEqual((self.root / "out" / (".mqo-%s.state" % api.payload["label"].rsplit("-", 1)[1])).read_text(encoding="utf-8"), "destroyed")

    def steps(self, out):
        return [line[len("[mqo] step: "):] for line in out.getvalue().splitlines() if line.startswith("[mqo] step: ")]

    def test_the_lines_that_say_what_happens(self):
        api = Api(self.log)
        api.statuses = [dict(api.statuses[-1], actual_status="loading", status_msg="Pulling\n[mqo] wrote x.safetensors"), api.statuses[-1]]
        looks = [("", "a\n"), ("starting", "a\nb\n"), ("running", "a\nb\nc\n"), ("running", "a\nb\nc\n"), ("complete", "b\nc\nd\n")]

        def ssh(host, port, command, **kwargs):
            tail = command.startswith(f"cat {vast.REMOTE}/status")
            word, log = looks.pop(0) if tail and looks else ("complete", "")
            return SimpleNamespace(stdout=f"{word}\n{log}" if tail else "", returncode=0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.run_job(api, ssh=ssh)
        self.assertEqual(self.steps(out), ["to upload: 1 file(s), 1 bytes, about 0.00 hours at 20 Mbit/s (a guess)",
                                           "waiting for the machine", "waiting for the machine: Pulling (mqo] wrote x.safetensors",
                                           "connecting", "upload 1/1 model.safetensors 0/1 bytes", "upload 1/1 model.safetensors 1/1 bytes",
                                           "installing", "copying results", "deleting the machine",
                                           "the machine is deleted"])
        rest = [line for line in out.getvalue().splitlines() if line in ("a", "b", "c", "d", "starting", "running", "complete")]
        self.assertEqual([rest.count(x) for x in ("a", "b", "c", "d", "starting", "running", "complete")], [1] * 7)

    def test_a_long_upload_asks_the_machine_how_much_is_there(self):
        asked = []

        class Asked:
            def __init__(self, args, **kwargs):
                asked.append(args)
                self.returncode = 0

            def communicate(self, timeout=None):
                return b"Welcome to vast.ai\n0\n", None

            def kill(self):
                pass

        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if str(source).endswith("model.safetensors"):
                for _ in range(2000):  # the line of the first look comes while the file is copied
                    if out.getvalue().count("0/1 bytes") > 1:
                        break
                    threading.Event().wait(0.01)  # time.sleep is the fake clock's
            if str(source).startswith("root@") and kwargs.get("recursive"):
                got = Path(target) / str(source).rsplit("/", 1)[1]
                got.mkdir(exist_ok=True)
                (got / "report.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(vast.progress, "EVERY_S", 0.02), \
                patch.object(vast.progress.subprocess, "Popen", Asked):
            self.run_job(Api(self.log), scp=scp)
        self.assertGreaterEqual(self.steps(out).count("upload 1/1 model.safetensors 0/1 bytes"), 2)
        self.assertEqual(self.destroyed, [42])
        self.assertEqual((Path(asked[0][0]).stem, asked[0][-1].split(" -- ")[0]), ("ssh", "stat -c %s"))
        self.assertTrue(all(a[-1].startswith(("stat -c %s -- ", "du -sb -- ")) for a in asked))  # it only reads

    def test_a_question_that_fails_changes_nothing(self):
        def scp(host, port, source, target, **kwargs):
            threading.Event().wait(0.1)
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if str(source).startswith("root@") and kwargs.get("recursive"):
                got = Path(target) / str(source).rsplit("/", 1)[1]
                got.mkdir(exist_ok=True)
                (got / "report.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(vast.progress, "EVERY_S", 0.01), \
                patch.object(vast.progress.subprocess, "Popen", side_effect=OSError("no ssh")):
            self.run_job(Api(self.log), scp=scp)
        self.assertEqual(self.destroyed, [42])
        self.assertLess(max(i for i, k in enumerate(self.kinds()) if k == "scp"), self.kinds().index("DESTROY"))

    def test_results_land_in_out_dir_and_staging_is_removed(self):
        self.run_job(Api(self.log))
        self.assertTrue((self.root / "out" / "report.json").is_file())
        self.assertFalse(list((self.root / "out").glob(".mqo-*.part")))

    def test_failed_results_copy_is_retried_reported_and_still_destroys(self):
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            return SimpleNamespace(returncode=1 if str(source).startswith("root@") else 0)
        with self.assertRaises(RuntimeError):
            self.run_job(Api(self.log), scp=scp)
        self.assertEqual(self.destroyed, [42])
        self.assertEqual(len([e for e in self.log if e[0] == "scp" and e[1].endswith("/results")]), 3)
        out = json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))
        self.assertEqual(out["outcome"], "results_missing")

    def finished_without_results(self, scp):
        """Run a job whose results do not arrive; returns what was printed and the error."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(RuntimeError) as caught:
            self.run_job(Api(self.log), scp=scp)
        self.assertEqual((self.destroyed, self.outcome()), ([42], "results_missing"))
        self.assertIn("Could not retrieve all remote results", out.getvalue().splitlines())  # Model Merger reads this line
        return out.getvalue(), str(caught.exception)

    def test_missing_results_come_with_the_reason(self):
        def scp(host, port, source, target, **kwargs):
            return SimpleNamespace(returncode=1 if str(source).startswith("root@") else 0,
                                   stderr="** banner **\nscp: write local \"x\": No space left on device\n")
        printed, error = self.finished_without_results(scp)
        for text in (printed, error):
            self.assertIn('scp: write local "x": No space left on device', text)

    def test_a_limit_that_ends_the_copy_of_the_results_is_named(self):
        self.job["vast"].update(max_hours=1, max_total_usd=100)
        printed, _ = self.finished_without_results(self.slow_copies(lambda s, t: s.endswith("/results"), 5000))
        self.assertIn("the time or spend limit was reached", printed)

    def models_scp(self, host, port, source, target, **kwargs):
        if str(source).endswith("/models"):
            (Path(target) / "models").mkdir(exist_ok=True)
            (Path(target) / "models" / "mixed.safetensors").write_bytes(b"new model")
        elif str(source).startswith("root@") and kwargs.get("recursive"):
            (Path(target) / "results" / "calibration").mkdir(parents=True, exist_ok=True)
            (Path(target) / "results" / "report.json").write_text("{}", encoding="utf-8")
            (Path(target) / "results" / "calibration" / "a.bin").write_bytes(b"a")
        return SimpleNamespace(returncode=0)

    def test_results_are_moved_not_copied_a_second_time(self):
        models = self.root / "models"
        models.mkdir()
        (models / "mixed.safetensors").write_bytes(b"old")
        (models / "other.safetensors").write_bytes(b"other")
        with patch.object(vast.shutil, "copytree", side_effect=AssertionError("a second copy")), \
                patch.object(vast.shutil, "copy2", side_effect=AssertionError("a second copy")):
            self.run_job(Api(self.log), scp=self.models_scp)
        self.assertEqual({p.name: p.read_bytes() for p in models.iterdir()},
                         {"mixed.safetensors": b"new model", "other.safetensors": b"other"})
        self.assertTrue((self.root / "out" / "calibration" / "a.bin").is_file())
        self.assertFalse(list((self.root / "out").glob(".mqo-*.part")))

    def test_a_full_drive_leaves_no_half_model_under_its_name(self):
        real = os.replace
        def replace(source, target):  # the models folder is on another drive
            if Path(target).parent.name == "models" and not str(source).endswith(".part"):
                raise OSError(18, "Invalid cross-device link")
            return real(source, target)
        def copy2(source, target):
            Path(target).write_bytes(b"half")
            raise OSError(28, "No space left on device")
        with patch.object(vast.os, "replace", replace), patch.object(vast.shutil, "copy2", copy2):
            printed, error = self.finished_without_results(self.models_scp)
        self.assertIn("No space left on device", printed)
        self.assertIn("No space left on device", error)
        self.assertEqual(list((self.root / "models").iterdir()), [])
        kept = list((self.root / "out").glob(".mqo-*.part/models/mixed.safetensors"))
        self.assertEqual([p.read_bytes() for p in kept], [b"new model"])  # and what arrived is kept

    def test_a_copy_that_cannot_be_removed_does_not_fail_the_run(self):
        real, unlink = os.replace, Path.unlink
        def replace(source, target):  # the models folder is on another drive
            if Path(target).parent.name == "models" and not str(source).endswith(".part"):
                raise OSError(18, "Invalid cross-device link")
            return real(source, target)
        def held(path, *args, **kwargs):  # on Windows a virus scanner can still have the file open
            if path.name == "mixed.safetensors":
                raise PermissionError(13, "in use")
            return unlink(path, *args, **kwargs)
        with patch.object(vast.os, "replace", replace), patch.object(Path, "unlink", held):
            self.run_job(Api(self.log), scp=self.models_scp)
        self.assertEqual(self.outcome(), "complete")
        self.assertEqual((self.root / "models" / "mixed.safetensors").read_bytes(), b"new model")

    def test_the_model_folder_is_relative_to_the_job_file(self):
        self.job["output"]["model_dir"] = "built"
        away = tempfile.TemporaryDirectory()
        self.addCleanup(away.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(away.name)
        self.run_job(Api(self.log), scp=self.models_scp)
        os.chdir(self.root)
        self.assertTrue((self.root / "built" / "mixed.safetensors").is_file())
        self.assertEqual(os.listdir(away.name), [])

    def probing(self, answer):
        """ssh whose sshd check (``true``) gets its answer from ``answer(try number)``."""
        tries = []
        def ssh(host, port, command, **kwargs):
            if command == "true":
                tries.append(self.clock.t)
                return answer(len(tries), kwargs)
            return SimpleNamespace(stdout="complete\n", returncode=0)
        return ssh, tries

    def test_a_slow_first_answer_over_ssh_is_tried_again(self):
        def answer(n, kwargs):
            if n < 3:
                self.clock.t += kwargs["timeout"]
                raise vast.subprocess.TimeoutExpired("ssh", kwargs["timeout"])
            return SimpleNamespace(stdout="", returncode=0)
        ssh, tries = self.probing(answer)
        self.run_job(Api(self.log), ssh=ssh)
        self.assertEqual((len(tries), self.outcome()), (3, "complete"))

    def test_ssh_that_never_answers_is_given_up_with_its_reason(self):
        def hangs(n, kwargs):
            self.clock.t += kwargs["timeout"]
            raise vast.subprocess.TimeoutExpired("ssh", kwargs["timeout"])
        refused = "Warning: Permanently added 'h'\nroot@host: Permission denied (publickey).\n"
        for answer, reason in ((hangs, "timed out"),
                               (lambda n, k: SimpleNamespace(stdout="", stderr=refused, returncode=255), "Permission denied")):
            with self.subTest(reason=reason):
                self.clock.t, self.destroyed[:] = 0.0, []
                ssh, tries = self.probing(answer)
                with self.assertRaisesRegex(RuntimeError, "SSH to the instance never became available: .*" + reason):
                    self.run_job(Api(self.log), ssh=ssh)
                self.assertEqual(self.destroyed, [42])
                self.assertLess(self.clock.t, 720)

    def test_a_failed_upload_says_why(self):
        def scp(host, port, source, target, **kwargs):
            raise subprocess.CalledProcessError(1, ["scp", "secret-argument"], stderr="scp: Connection reset by peer\n")
        with self.assertRaisesRegex(RuntimeError, "^Copying mqo failed: scp: Connection reset by peer$"):
            self.run_job(Api(self.log), scp=scp)
        self.assertEqual(self.destroyed, [42])

    def test_cap_with_ssh_host_present_skips_upload_and_destroys(self):
        self.job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading", "ssh_host": "host", "ssh_port": 22}])
        self.run_job(api)
        kinds = self.kinds()
        self.assertNotIn("scp", kinds)
        self.assertNotIn("ssh", kinds)
        self.assertEqual(self.destroyed, [42])
        out = json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))
        self.assertEqual(out["outcome"], "capped")

    def test_cap_during_poll_destroys_before_any_result_copy(self):
        self.job["vast"]["max_hours"] = 0.05
        def ssh(host, port, command, **kwargs):
            self.log.append(("ssh", command, kwargs.get("timeout")))
            return SimpleNamespace(stdout="running\n", returncode=0)
        self.run_job(Api(self.log), ssh=ssh)
        kinds = self.kinds()
        destroy_at = kinds.index("DESTROY")
        copies = [e for e in self.log if e[0] == "scp"]
        self.assertTrue(copies)  # upload happened
        self.assertFalse([e for e in self.log[destroy_at:] if e[0] == "scp"])
        # the small report may be copied early while polling; nothing else of the results is
        self.assertFalse([e for e in copies if ("results" in e[1] and not e[1].endswith("results/report.json")) or "models/." in e[1]])

    def dying(self, seconds_ok, code=255):
        """ssh that answers "running" and stops answering at ``seconds_ok`` (exit ``code``, or a timeout when None)."""
        def ssh(host, port, command, **kwargs):
            self.log.append(("ssh", command, kwargs.get("timeout")))
            if "/status" in command:
                if not seconds_ok(self.clock.t):
                    if code is None:
                        self.clock.t += kwargs["timeout"]
                        raise vast.subprocess.TimeoutExpired("ssh", kwargs["timeout"])
                    return SimpleNamespace(stdout="", returncode=code)
                return SimpleNamespace(stdout="complete\n" if self.clock.t > 3000 else "running\n", returncode=1)
            return SimpleNamespace(stdout="", returncode=1 if "test -f" in command else 0)
        return ssh

    def outcome(self):
        return json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))["outcome"]

    UP = {"actual_status": "running", "ssh_host": "host", "ssh_port": 22}

    def test_a_machine_that_goes_down_during_the_job_is_given_up_and_destroyed(self):
        api = Api(self.log, statuses=[self.UP, dict(self.UP, actual_status="exited")])
        with self.assertRaisesRegex(RuntimeError, "stopped during the job .*exited"):
            self.run_job(api, ssh=self.dying(lambda t: t < 60))
        self.assertEqual(self.destroyed, [42])
        self.assertLess(self.clock.t, 300)
        self.assertEqual(self.outcome(), "failed")

    def test_a_machine_vast_no_longer_knows_is_given_up(self):
        api = Api(self.log, statuses=[self.UP, vast.VastError("gone", 404)])
        with self.assertRaisesRegex(RuntimeError, "stopped during the job"):
            self.run_job(api, ssh=self.dying(lambda t: t < 60))
        self.assertEqual(self.destroyed, [42])

    def test_a_dead_sshd_on_a_running_machine_is_given_up_after_thirty_minutes(self):
        for code, status in ((255, "running"), (None, "running"), (255, "offline")):
            with self.subTest(code=code, status=status):
                self.clock.t, self.destroyed[:] = 0.0, []
                with self.assertRaisesRegex(RuntimeError, "did not answer over SSH"):
                    self.run_job(Api(self.log, statuses=[self.UP, dict(self.UP, actual_status=status)]), ssh=self.dying(lambda t: t < 60, code))
                self.assertEqual(self.destroyed, [42])
                self.assertGreater(self.clock.t, 1800)
                self.assertLess(self.clock.t, 3000)

    def test_a_host_that_is_offline_for_a_while_does_not_end_the_run(self):
        api = Api(self.log, statuses=[self.UP, dict(self.UP, actual_status="offline")])
        self.run_job(api, ssh=self.dying(lambda t: not 60 < t < 1200))
        self.assertGreater(self.clock.t, 3000)

    def test_an_answer_without_a_machine_in_it_does_not_end_the_run(self):
        for body in ({}, None, [], {"success": True}):
            with self.subTest(body=body):
                self.clock.t = 0.0
                odd = body
                watch = vast._MachineWatch(42, "k")
                with patch.object(vast, "_api", lambda *a, **k: odd):
                    for _ in range(20):
                        watch.failed()
                self.assertEqual(watch.down, 0)

    def test_an_ssh_drop_that_ends_and_two_exited_answers_do_not_end_the_run(self):
        up, down = self.UP, dict(self.UP, actual_status="exited")
        self.run_job(Api(self.log, statuses=[up, down, down, up]), ssh=self.dying(lambda t: not 60 < t < 400))
        self.assertGreater(self.clock.t, 3000)

    def test_this_pc_offline_does_not_end_the_run(self):
        api = Api(self.log, statuses=[self.UP, vast.VastError("no network")])
        self.run_job(api, ssh=self.dying(lambda t: not 60 < t < 2500))
        self.assertGreater(self.clock.t, 3000)

    def test_a_pc_that_slept_does_not_end_the_run(self):
        ssh, slept = self.dying(lambda t: not 60 < t < 150), []
        def sleeping(host, port, command, **kwargs):
            if "/status" in command and self.clock.t > 130 and not slept:
                slept.append(1)
                self.clock.t += 2000
                return SimpleNamespace(stdout="", returncode=255)
            return ssh(host, port, command, **kwargs)
        self.run_job(Api(self.log, statuses=[self.UP]), ssh=sleeping)

    def test_scp_timeout_bounded_by_remaining_budget(self):
        self.job["vast"]["max_hours"] = 0.2  # 720 s
        self.run_job(Api(self.log))
        timeouts = [e[3] for e in self.log if e[0] == "scp"]
        self.assertTrue(timeouts)
        self.assertTrue(all(t <= 720 for t in timeouts), timeouts)

    def slow_copies(self, wanted, seconds):
        """scp that needs ``seconds`` for a copy ``wanted`` picks, and honours its time limit."""
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if wanted(str(source), str(target)):
                self.clock.t += min(seconds, kwargs["timeout"])
                if seconds > kwargs["timeout"]:
                    raise vast.subprocess.TimeoutExpired("scp", kwargs["timeout"])
            if str(source).startswith("root@") and kwargs.get("recursive"):
                got = Path(target) / str(source).rsplit("/", 1)[1]
                got.mkdir(exist_ok=True)
                (got / "report.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return scp

    def outcome_of(self, wanted, hours, seconds=5000):
        self.job["vast"].update(max_hours=hours, max_total_usd=100)
        self.run_job(Api(self.log), scp=self.slow_copies(wanted, seconds))
        self.assertEqual(self.destroyed, [42])
        return json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))

    def test_upload_longer_than_an_hour_is_fine_within_the_cap(self):
        self.assertEqual(self.outcome_of(lambda s, t: "/inputs/" in t, 8)["outcome"], "complete")

    def test_results_download_longer_than_an_hour_is_fine_within_the_cap(self):
        self.assertEqual(self.outcome_of(lambda s, t: s.endswith("/results"), 8)["outcome"], "complete")

    def test_long_upload_still_ends_at_the_time_cap(self):
        out = self.outcome_of(lambda s, t: "/inputs/" in t, 1.2)
        self.assertEqual(out["outcome"], "capped")
        self.assertLess(out["hours"], 1.21)

    def test_long_upload_still_ends_at_the_spend_cap(self):
        self.job["vast"].update(max_hours=8, max_total_usd=2.0)  # the offer decides the rate
        self.run_job(Api(self.log, dph=2.0), scp=self.slow_copies(lambda s, t: "/inputs/" in t, 5000))
        out = json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))
        self.assertEqual((self.destroyed, out["outcome"]), ([42], "capped"))
        self.assertLess(out["hours"], 1.01)

    def test_small_copies_keep_their_hour_limit(self):
        self.job["vast"].update(max_hours=8, max_total_usd=100)
        with self.assertRaisesRegex(RuntimeError, "File copy timed out"):
            self.run_job(Api(self.log), scp=self.slow_copies(lambda s, t: t.endswith("/job.json"), 5000))
        self.assertEqual(self.destroyed, [42])

    def test_cap_between_copies_stops_uploading(self):
        self.job["vast"]["max_hours"] = 0.05  # 180 s
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            self.clock.t += 200
        self.run_job(Api(self.log), scp=scp)
        self.assertEqual(len([e for e in self.log if e[0] == "scp"]), 1)
        self.assertEqual(self.destroyed, [42])

    def test_exception_destroys_without_copies(self):
        from mqo.remote.vast import VastError
        api = Api(self.log, statuses=[VastError("boom")])
        with self.assertRaises(VastError):
            self.run_job(api)
        self.assertEqual(self.destroyed, [42])
        self.assertNotIn("scp", self.kinds())

    def test_keyboard_interrupt_destroys_and_propagates(self):
        def ssh(host, port, command, **kwargs):
            if "status" in command:
                raise KeyboardInterrupt()
            return SimpleNamespace(stdout="", returncode=0)
        with self.assertRaises(KeyboardInterrupt):
            self.run_job(Api(self.log), ssh=ssh)
        self.assertEqual(self.destroyed, [42])
        self.assertFalse([e for e in self.log[self.kinds().index("DESTROY"):] if e[0] == "scp"])

    def test_interrupt_during_create_finds_and_destroys_the_rental(self):
        def put():
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_job(Api(self.log, put=put, instances=[{"id": 77, "label": "LABEL"}, {"id": 5, "label": "other"}]))
        self.assertEqual(self.destroyed, [77])
        self.assertNotIn("reaper", self.kinds())

    def test_interrupt_raised_out_of_the_create_call_still_finds_the_rental(self):
        self.job["vast"]["label"] = "mqo-rmm-1"
        there = []  # the machine exists only once the request went out
        def create(*args):
            there.extend([{"id": 78, "label": "mqo-rmm-1"}, {"id": 5, "label": "mqo-rmm-12"}])
            raise KeyboardInterrupt()
        api = Api(self.log)
        api.instances = there
        with patch.object(vast, "_create_instance", side_effect=create):
            with self.assertRaises(KeyboardInterrupt):
                self.run_job(api)
        self.assertEqual(self.destroyed, [78])

    def test_interrupts_right_after_the_create_call_destroy_the_rental(self):
        for step in ("marker", "reaper"):
            self.destroyed.clear()
            if step == "reaper":
                stop = patch.object(vast, "_start_reaper", side_effect=KeyboardInterrupt())
            else:
                real = Path.write_text
                def write(path, text, *a, **k):
                    if text == "active":
                        raise KeyboardInterrupt()
                    return real(path, text, *a, **k)
                stop = patch.object(Path, "write_text", write)
            with stop, self.assertRaises(KeyboardInterrupt):
                self.run_job(Api(self.log), start_reaper=False)
            self.assertEqual(self.destroyed, [42], step)

    def test_an_answer_that_cannot_be_read_counts_as_maybe_rented(self):
        def put():
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")
        with self.assertRaisesRegex(RuntimeError, "unclear"):
            self.run_job(Api(self.log, put=put, instances=[{"id": 80, "label": "LABEL"}]))
        self.assertEqual(self.destroyed, [80])

    def test_a_label_that_is_in_use_is_refused_before_renting(self):
        self.job["vast"]["label"] = "mqo-rmm-1"
        with self.assertRaisesRegex(ValueError, "in use"):
            self.run_job(Api(self.log, instances=[{"id": 90, "label": "mqo-rmm-1"}]))
        with patch.object(vast, "_find_by_label", return_value=None), self.assertRaisesRegex(RuntimeError, "nothing was rented"):
            self.run_job(Api(self.log))
        self.assertNotIn("PUT", self.kinds())
        self.assertEqual(self.destroyed, [])

    def test_a_stop_while_the_protection_is_set_up_leaves_no_signal_ignored(self):
        before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        real, seen = signal.signal, []
        def interrupted(signum, handler):
            seen.append(signum)
            if len(seen) == 2:
                raise KeyboardInterrupt()
            return real(signum, handler)
        with patch.object(vast.signal, "signal", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                with vast._no_interrupts():
                    self.fail("the body must not run")
        self.assertEqual({s: signal.getsignal(s) for s in before}, before)

    def test_a_restarted_backup_keeps_the_deadline_when_the_clock_was_set_back(self):
        self.job["vast"]["max_hours"] = 0.05
        wall = [10_000.0]
        deadlines = []
        def start(instance, key, marker, deadline, log_path):
            deadlines.append(deadline - wall[0])
            wall[0] -= 7200  # set back two hours before the next start
            return SimpleNamespace(poll=lambda: 1)
        with patch.object(vast, "_start_reaper", side_effect=start), patch.object(vast.time, "time", side_effect=lambda: wall[0]):
            self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), start_reaper=False)
        self.assertGreater(len(deadlines), 2)
        self.assertEqual(deadlines, sorted(deadlines, reverse=True))

    def test_a_rental_that_is_listed_late_after_an_interrupt_is_still_destroyed(self):
        def put():
            raise KeyboardInterrupt()
        looks = []
        def find(label, key):
            looks.append(label)
            return [79] if len(looks) > 8 else []
        with patch.object(vast, "_find_by_label", side_effect=find):
            with self.assertRaises(KeyboardInterrupt):
                self.run_job(Api(self.log, put=put))
        self.assertEqual(self.destroyed, [79])

    def test_stop_signals_are_ignored_while_destroying(self):
        stops = [getattr(signal, n) for n in ("SIGINT", "SIGBREAK", "SIGTERM") if hasattr(signal, n)]
        before = [signal.getsignal(s) for s in stops]
        calls = []
        def destroy(instance, key, **kwargs):
            for s in stops:
                signal.raise_signal(s)  # a second Ctrl+C: must not cut the DELETE short
            calls.append(instance)
            return True
        self.job["vast"]["max_hours"] = 0.01
        self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), destroy=destroy)
        self.assertEqual(calls, [42])
        self.assertEqual([signal.getsignal(s) for s in stops], before)

    def test_a_backup_that_ended_is_started_again(self):
        self.job["vast"]["max_hours"] = 0.05
        popen = MagicMock()
        popen.return_value.poll.side_effect = [None, 1] + [None] * 1000
        with patch.object(vast.subprocess, "Popen", popen):
            self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), start_reaper=False)
        self.assertEqual(popen.call_count, 2)
        self.assertEqual(self.destroyed, [42])

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_backup_leaves_the_job_of_the_program_that_started_the_run(self):
        self.job["vast"]["max_hours"] = 0.01
        def start(refuse, **env):
            popen = MagicMock()
            popen.return_value.poll.return_value = None
            popen.side_effect = lambda *a, **k: (_ for _ in ()).throw(PermissionError(5, "Access is denied")) if refuse and k["creationflags"] & vast.CREATE_BREAKAWAY_FROM_JOB else popen.return_value
            with patch.object(vast.subprocess, "Popen", popen), patch.dict(os.environ, env):
                self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), start_reaper=False)
            return [c.kwargs["creationflags"] for c in popen.call_args_list]
        hidden = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        self.assertEqual(start(False), [hidden | subprocess.CREATE_BREAKAWAY_FROM_JOB])
        self.assertEqual(start(True), [hidden | subprocess.CREATE_BREAKAWAY_FROM_JOB, hidden])
        self.destroyed.clear()
        with self.assertRaisesRegex(RuntimeError, "outlive"):
            start(True, MQO_REAPER_MUST_OUTLIVE="1")
        self.assertEqual(self.destroyed, [42])

    def test_the_job_can_set_the_label(self):
        self.job["vast"].update(max_hours=0.01, label="mqo-rmm-q-abc123-0f0f0f0f")
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        self.run_job(api)
        self.assertEqual(api.payload["label"], "mqo-rmm-q-abc123-0f0f0f0f")

    def test_a_bad_label_fails_before_renting(self):
        for bad in ("", "rmm-1", "mqo-", "mqo-a b", "mqo-" + "x" * 81, 7, "mqo-a\n"):
            self.job["vast"]["label"] = bad
            with self.assertRaisesRegex(ValueError, "vast.label"):
                self.run_job(Api(self.log))
        self.assertEqual(self.log, [])

    def test_interrupt_inside_destroy_is_retried_then_reraised(self):
        calls = []
        def destroy(instance, key, **kwargs):
            calls.append(instance)
            if len(calls) == 1:
                raise KeyboardInterrupt()
            return True
        self.job["vast"]["max_hours"] = 0.01
        with self.assertRaises(KeyboardInterrupt):
            self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), destroy=destroy)
        self.assertEqual(calls, [42, 42])

    def test_failed_destroy_raises_with_manual_command(self):
        self.job["vast"]["max_hours"] = 0.01
        with self.assertRaisesRegex(RuntimeError, "vastai destroy instance 42"):
            self.run_job(Api(self.log, statuses=[{"actual_status": "loading"}]), destroy=lambda *a, **k: False)

    def test_reaper_started_right_after_create(self):
        self.job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        popen = MagicMock()
        popen.return_value.poll.return_value = None  # it runs
        for p in (patch.object(vast.subprocess, "Popen", popen),):
            p.start()
            self.addCleanup(p.stop)
        self.run_job(api, start_reaper=False)
        self.assertEqual(self.log[:3], [("POST", "bundles/"), ("PUT", "asks/1/"), ("GET", "instances/42/")])
        popen.assert_called_once()
        args, kwargs = popen.call_args
        command = args[0]
        self.assertEqual(command[1:3], ["-m", "mqo.remote.reaper"])
        self.assertEqual(command[command.index("--instance") + 1], "42")
        self.assertEqual(command[command.index("--pid") + 1], str(os.getpid()))
        self.assertTrue(kwargs["start_new_session"])
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertNotIn("secret", " ".join(command))
        self.assertEqual(kwargs["env"]["VAST_API_KEY"], "secret")
        deadline = float(command[command.index("--deadline") + 1])
        self.assertGreater(deadline, vast.time.time())

    def test_reaper_start_failure_destroys(self):
        with patch.object(vast.subprocess, "Popen", side_effect=OSError("no")):
            with self.assertRaises(OSError):
                self.run_job(Api(self.log), start_reaper=False)
        self.assertEqual(self.destroyed, [42])

    def test_a_failed_destroy_after_a_lost_create_response_is_not_called_destroyed(self):
        api = Api(self.log, put=lambda: (_ for _ in ()).throw(vast.VastError("lost")),
                  instances=[{"id": 77, "label": "LABEL"}, {"id": 78, "label": "LABEL"}])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(RuntimeError) as ctx:
            self.run_job(api, destroy=lambda instance, key, **kw: instance == 78)
        self.assertRegex(str(ctx.exception), r"destroyed instance\(s\) \[78\] labelled mqo-.*could not destroy instance\(s\) \[77\]")
        self.assertIn("Could not destroy instance 77; run: ", out.getvalue())

    def test_lost_create_response_finds_label_and_destroys(self):
        def put():
            raise vast.VastError("timeout", None)
        api = Api(self.log, put=put, instances=[{"id": 7, "label": "other"}, {"id": 77, "label": "LABEL"}])
        with self.assertRaisesRegex(RuntimeError, "unclear"):
            self.run_job(api)
        self.assertEqual(self.destroyed, [77])
        self.assertNotIn("reaper", self.kinds())

    def test_bad_create_body_is_ambiguous(self):
        api = Api(self.log, put={"success": True}, instances=[{"id": 78, "label": "LABEL"}])
        with self.assertRaises(RuntimeError):
            self.run_job(api)
        self.assertEqual(self.destroyed, [78])

    def test_lost_create_response_without_instance(self):
        def put():
            raise vast.VastError("timeout", 502)
        with self.assertRaisesRegex(RuntimeError, "no instance labelled"):
            self.run_job(Api(self.log, put=put))
        self.assertEqual(self.destroyed, [])

    def test_definitive_refusal_does_not_search(self):
        def put():
            raise vast.VastError("no", 400)
        with self.assertRaisesRegex(RuntimeError, "refused"):
            self.run_job(Api(self.log, put=put))
        self.assertNotIn(("GET", "instances/"), self.log)

    def test_a_refusal_says_what_vast_ai_said(self):
        from mqo import cli
        answer = MagicMock(status_code=400)
        answer.raise_for_status.side_effect = vast.requests.HTTPError("400 for https://x/?api_key=secret")
        answer.json.return_value = {"success": False, "error": "insufficient_credit", "msg": "Your account lacks\ncredit; key secret"}
        with patch.object(vast.requests, "request", return_value=answer), self.assertRaises(RuntimeError) as caught:
            vast._create_instance({"id": 1}, {}, "mqo-x-1", "secret")
        # Model Merger's launcher compares this text, so the reason stands next to it.
        self.assertEqual(str(caught.exception), "Vast refused the rental request")
        self.assertEqual(caught.exception.reason, "Your account lacks credit; key ***")
        with patch.object(vast, "_api", return_value={"success": False, "msg": "no such ask"}), self.assertRaises(RuntimeError) as told:
            vast._create_instance({"id": 1}, {}, "mqo-x-1", "secret")
        self.assertEqual((str(told.exception), told.exception.reason), ("Vast refused the rental request", "no such ask"))
        err = io.StringIO()
        with patch.object(cli, "cmd_inspect", side_effect=caught.exception), contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["inspect", "x"]), 2)
        self.assertEqual(err.getvalue(), "mqo: error: Vast refused the rental request: Your account lacks credit; key ***\n")

    def test_instance_rate_used_for_cap(self):
        # offer says $0.5/h, instance really costs $50/h: $10 cap lasts 0.2 h = 720 s
        self.job["vast"]["max_hours"] = 4
        statuses = [{"actual_status": "loading"}] * 3
        api = Api(self.log, statuses=statuses, dph=50.0)
        self.run_job(api)
        self.assertEqual(self.destroyed, [42])
        self.assertLess(self.clock.t, 3600)


class PlanTests(VastBase):
    def plan(self, job):
        return vast._plan_inputs(self.root / "job.json", job)

    def test_civitai_sources_stripped(self):
        self.job["extra_files"] = [{"comfy_folder": "loras", "name": "a.safetensors",
                                    "source": "https://user:pw@civitai.com/models/5/slug?modelVersionId=123&token=SECRET"}]
        remote_job, _, uploads = self.plan(self.job)
        self.assertEqual(remote_job["extra_files"][0]["source"], "civitai:123")
        self.assertNotIn("SECRET", json.dumps(remote_job))
        self.assertEqual(len(uploads), 1)

    def test_foreign_https_source_rejected(self):
        self.job["extra_files"] = [{"comfy_folder": "loras", "name": "a", "source": "https://evil.example/a.safetensors"}]
        with self.assertRaises(ValueError):
            self.plan(self.job)

    def test_inputs_get_fixed_remote_names(self):
        evil = self.root / "a b$(touch x);'.safetensors"
        evil.write_bytes(b"y")
        self.job["extra_files"] = [{"comfy_folder": "loras", "name": "n", "source": str(evil)}]
        remote_job, _, uploads = self.plan(self.job)
        self.assertEqual([r for _, r in uploads], [vast.REMOTE + "/inputs/0/model.safetensors", vast.REMOTE + "/inputs/1/n"])
        self.assertEqual(remote_job["extra_files"][0]["source"], vast.REMOTE + "/inputs/1/n")
        self.assertEqual(remote_job["model"]["source"], vast.REMOTE + "/inputs/0/model.safetensors")

    def test_odd_file_names_are_copied_to_a_plain_name_and_renamed_quoted(self):
        # A real LoRA name with spaces and shell characters: scp only ever sees a plain target, and the rename
        # quotes the real name for the rental's shell.
        odd = self.root / "my lora $(x) 'v2'.safetensors"
        odd.write_bytes(b"y")
        self.job["extra_files"] = [{"comfy_folder": "loras", "name": odd.name, "source": str(odd)}]
        self.run_job(Api(self.log))
        input_copies = [e[2] for e in self.log if e[0] == "scp" and "/inputs/" in e[2]]
        self.assertTrue(input_copies)
        for target in input_copies:
            self.assertRegex(target, r"/inputs/\.upload-\d+$")
        moves = [e[1] for e in self.log if e[0] == "ssh" and e[1].startswith("mv -f -- ")]
        want = vast.REMOTE + "/inputs/1/" + odd.name
        import shlex
        self.assertTrue(any(shlex.split(m)[-1] == want for m in moves), moves)

    def test_upload_names_are_validated(self):
        self.job["extra_files"] = [{"comfy_folder": "loras", "name": "../bad", "source": str(self.root / "model.safetensors")}]
        with self.assertRaises(ValueError):
            self.plan(self.job)

    def test_local_name_and_folder_validated(self):
        models = self.root / "comfy" / "models" / "vae"
        models.mkdir(parents=True)
        (models / "v.safetensors").write_bytes(b"v")
        (self.root / "secret.txt").write_text("s", encoding="utf-8")
        self.job["local"] = {"comfy_root": str(self.root / "comfy")}
        good = {"comfy_folder": "vae", "name": "v.safetensors", "source": "local"}
        self.job["extra_files"] = [good]
        self.assertEqual(len(self.plan(self.job)[2]), 2)
        for folder, name in (("..", "x"), ("vae", "../../secret.txt"), ("vae/..", "v.safetensors"), ("vae", "a/b"),
                             ("vae", "..\\x"), ("", "v"), ("vae", "")):
            with self.subTest(folder=folder, name=name):
                self.job["extra_files"] = [{"comfy_folder": folder, "name": name, "source": "local"}]
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.plan(self.job)

    def test_symlink_escape_rejected(self):
        models = self.root / "comfy" / "models" / "vae"
        models.mkdir(parents=True)
        outside = self.root / "secret.txt"
        outside.write_text("s", encoding="utf-8")
        try:
            (models / "link.safetensors").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.job["local"] = {"comfy_root": str(self.root / "comfy")}
        self.job["extra_files"] = [{"comfy_folder": "vae", "name": "link.safetensors", "source": "local"}]
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.plan(self.job)


@unittest.skipUnless(importlib.util.find_spec("torch"), "the recipe checks need torch")
class RecipeTests(VastBase):
    """A job with a recipe builds the mix on the rental, after the measurement."""

    def setUp(self):
        super().setUp()
        self.recipe = {"kind": "recipe", "model": {"sha256": hashlib.sha256(b"x").hexdigest()},
                       "output_name": "mix.safetensors", "layers": {}}
        self.job["recipe"] = "my recipe.json"
        self.save()

    def save(self):
        (self.root / "my recipe.json").write_text(json.dumps(self.recipe), encoding="utf-8")

    def refused(self, error, text):
        with self.assertRaisesRegex(error, text):
            self.run_job(Api(self.log))
        self.assertNotIn("PUT", self.kinds())  # nothing was rented

    def test_the_recipe_goes_to_the_rental(self):
        sent = []
        def scp(host, port, source, target, **kwargs):
            if str(source).endswith("job.json"):
                sent.append(json.loads(Path(source).read_text(encoding="utf-8")))
            self.log.append(("scp", str(source)))
            if str(source).startswith("root@") and kwargs.get("recursive"):
                got = Path(target) / str(source).rsplit("/", 1)[1]
                got.mkdir(exist_ok=True)
                (got / "report.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        self.run_job(Api(self.log), scp=scp)
        self.assertEqual(sent[0]["recipe"], vast.REMOTE + "/inputs/recipe.json")
        self.assertIn(("scp", str(self.root / "my recipe.json")), self.log)

    def test_a_recipe_that_cannot_work_fails_before_renting(self):
        self.job["recipe"] = "missing.json"
        self.refused(FileNotFoundError, "Recipe file not found")
        self.job["recipe"] = "my recipe.json"
        self.recipe["model"] = {"sha256": "0" * 64}
        self.save()
        self.refused(ValueError, "recipe was made for model sha256 0")
        self.recipe["model"] = {}
        self.save()
        self.refused(ValueError, "no model.sha256")
        (self.root / "my recipe.json").write_text("[]", encoding="utf-8")
        self.refused(ValueError, "not a recipe.json")

    def test_a_mix_that_would_replace_the_model_is_refused(self):
        self.recipe["output_name"] = "model.safetensors"
        self.save()
        self.job["output"]["model_dir"] = str(self.root)
        self.refused(ValueError, "is the source model itself")


class BucketJobTests(VastBase):
    def plan(self, job):
        return vast._plan_inputs(self.root / "job.json", job)

    def test_bucket_sources_pass_through_without_upload(self):
        self.job["model"]["source"] = "hf-bucket:o/b/dir/m.safetensors"
        self.job["extra_files"] = [{"comfy_folder": "vae", "name": "v", "source": "hf-bucket:o/b/v.safetensors"}]
        remote_job, _, uploads = self.plan(self.job)
        self.assertEqual(uploads, [])
        self.assertEqual(remote_job["model"]["source"], "hf-bucket:o/b/dir/m.safetensors")
        self.assertEqual(remote_job["extra_files"][0]["source"], "hf-bucket:o/b/v.safetensors")

    def test_input_files_uploaded_with_names_that_cannot_collide(self):
        (self.root / "ref.png").write_bytes(b"png")
        self.job["input_files"] = [{"source": "ref.png", "name": "ref.png"},
                                   {"source": "hf-bucket:o/b/x.png", "name": "x.png"},
                                   {"source": "hf:o/r/y.png", "name": "y.png"}]
        remote_job, _, uploads = self.plan(self.job)
        self.assertEqual([r for _, r in uploads], [vast.REMOTE + "/inputs/0/model.safetensors", vast.REMOTE + "/inputs/input_0_ref.png"])
        self.assertEqual([i["name"] for i in remote_job["input_files"]], ["ref.png", "x.png", "y.png"])
        self.assertEqual([i["source"] for i in remote_job["input_files"]],
                         [vast.REMOTE + "/inputs/input_0_ref.png", "hf-bucket:o/b/x.png", "hf:o/r/y.png"])
        self.assertEqual(self.job["input_files"][0]["source"], "ref.png")  # the caller's job is untouched

    def test_bad_input_files_fail_before_renting(self):
        for entries in ([{"source": "missing.png", "name": "m.png"}], [{"source": "ref.png", "name": "../m.png"}],
                        [{"source": "https://civitai.com/api/download/models/1", "name": "m.png"}]):
            self.job["input_files"] = entries
            with self.subTest(entries=entries), self.assertRaises((ValueError, FileNotFoundError)):
                self.plan(self.job)

    def test_build_dir_is_outside_models_and_build_is_kept(self):
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:o/b/p"}
        remote_job, _, _ = self.plan(self.job)
        self.assertEqual(remote_job["output"]["build_dir"], vast.REMOTE + "/build")
        self.assertFalse(remote_job["output"]["build_dir"].startswith(remote_job["output"]["model_dir"]))
        self.assertEqual(remote_job["build"], self.job["build"])
        self.job["build"]["targets"] = [{"kind": "all", "format": "nope"}]
        with self.assertRaises(ValueError):
            self.plan(self.job)

    def test_build_without_upload_is_refused(self):
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}]}
        with self.assertRaisesRegex(ValueError, "build.upload"):
            self.plan(self.job)

    def test_bucket_is_checked_before_renting(self):
        self.job["model"]["source"] = "hf-bucket:o/b/dir/m.safetensors"
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:o/b/p"}
        uploader = MagicMock()
        with patch.object(vast.upload, "open_uploader", return_value=uploader):
            self.run_job(Api(self.log))
            uploader.refuse_existing.assert_called_once_with("m_mqo_all_nvfp4.safetensors")
            uploader.probe.assert_called_once_with()
            for method, error in (("refuse_existing", FileExistsError("exists")), ("probe", RuntimeError("denied"))):
                self.log.clear()
                with self.subTest(method=method), patch.object(uploader, method, side_effect=error), \
                        self.assertRaises(type(error)):
                    self.run_job(Api(self.log))
                self.assertNotIn("PUT", self.kinds())
        self.log.clear()
        with patch.object(vast.upload, "open_uploader", side_effect=ValueError("HF_TOKEN is required")), \
                self.assertRaises(ValueError):
            self.run_job(Api(self.log))
        self.assertNotIn("PUT", self.kinds())

    def test_old_local_huggingface_hub_only_skips_the_early_check(self):
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:o/b"}
        with patch.object(vast.upload, "open_uploader", side_effect=RuntimeError("too old")):
            self.run_job(Api(self.log))
        self.assertEqual(self.destroyed, [42])

    def test_jobs_without_the_new_keys_are_unchanged(self):
        remote_job, _, uploads = self.plan(self.job)
        self.assertEqual(remote_job["output"], {"dir": vast.REMOTE + "/results", "model_dir": vast.REMOTE + "/models"})
        self.assertNotIn("input_files", remote_job)
        self.assertNotIn("build", remote_job)
        self.assertEqual(len(uploads), 1)

    def test_calibration_is_deleted_before_the_results_copy_only_when_asked(self):
        self.run_job(Api(self.log))
        self.assertFalse([e for e in self.log if e[0] == "ssh" and "rm -rf" in e[1]])

        self.log.clear()
        self.job["vast"]["fetch_calibration"] = False
        self.run_job(Api(self.log))
        rm = [i for i, e in enumerate(self.log) if e[0] == "ssh" and e[1] == f"rm -rf {vast.REMOTE}/results/calibration"]
        copy = [i for i, e in enumerate(self.log) if e[0] == "scp" and e[1].endswith("/results")]
        self.assertEqual(len(rm), 1)
        self.assertLess(rm[0], copy[0])
        self.assertTrue((self.root / "out" / "report.json").is_file())

    def failing_ssh(self, report_exists=True):
        states = iter(["running\n", "running\n", "failed\nboom\n"])
        last = ["failed\n"]

        def ssh(host, port, command, **kwargs):
            self.log.append(("ssh", command, kwargs.get("timeout")))
            if command.startswith("test -f"):
                return SimpleNamespace(stdout="", returncode=0 if report_exists else 1)
            if command.startswith("cat "):
                last[0] = next(states, last[0])
                return SimpleNamespace(stdout=last[0], returncode=0)
            return SimpleNamespace(stdout="", returncode=0)
        return ssh

    def copies(self):
        return [e[1].split(":", 1)[1].replace(vast.REMOTE + "/", "") for e in self.log if e[0] == "scp" and e[1].startswith("root@")]

    def test_report_is_copied_early_and_failed_run_salvages_files_then_destroys(self):
        with self.assertRaises(RuntimeError):
            self.run_job(Api(self.log), ssh=self.failing_ssh())
        got = self.copies()
        self.assertEqual(got.count("results/report.json"), 1)  # early copy once; salvage skips it
        self.assertIn("results/uploads.json", got)
        self.assertIn("progress.log", got)
        self.assertNotIn("results", got)  # no full retrieve on failure
        self.assertEqual(self.destroyed, [42])
        self.assertLess(max(i for i, e in enumerate(self.log) if e[0] == "scp"), self.kinds().index("DESTROY"))
        out = json.loads((self.root / "out" / "remote_run.json").read_text(encoding="utf-8"))
        self.assertEqual(out["outcome"], "failed")

    def test_failed_run_without_early_report_tries_it_in_salvage(self):
        with self.assertRaises(RuntimeError):
            self.run_job(Api(self.log), ssh=self.failing_ssh(report_exists=False))
        self.assertEqual(self.copies().count("results/report.json"), 1)

    def test_destroy_still_runs_when_salvage_copies_fail_or_time_out(self):
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if str(source).startswith("root@"):
                if "uploads" in str(source):
                    raise subprocess.TimeoutExpired("scp", 60)
                return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=0)
        with self.assertRaises(RuntimeError):
            self.run_job(Api(self.log), ssh=self.failing_ssh(), scp=scp)
        self.assertEqual(self.destroyed, [42])
        for e in self.log:
            if e[0] == "scp" and e[1].startswith("root@"):
                self.assertLessEqual(e[3], 60)

    def test_error_paths_do_not_copy(self):
        self.job["vast"]["max_hours"] = 0.01
        self.run_job(Api(self.log, statuses=[{"actual_status": "loading", "ssh_host": "host", "ssh_port": 22}]))
        self.assertEqual(self.copies(), [])

    def test_failed_calibration_delete_only_means_it_is_copied(self):
        self.job["vast"]["fetch_calibration"] = False

        def ssh(host, port, command, **kwargs):
            if command.startswith("rm -rf"):
                raise RuntimeError("Remote command timed out")
            return SimpleNamespace(stdout="complete\n", returncode=0)
        self.run_job(Api(self.log), ssh=ssh)
        self.assertTrue((self.root / "out" / "report.json").is_file())
        self.assertEqual(self.destroyed, [42])


class PayloadTests(VastBase):
    def test_onstart_small_and_decodes_to_bootstrap(self):
        command = vast._onstart()
        self.assertLessEqual(len(command), 4000)
        packed = re.search(r"echo (\S+) \|", command).group(1)
        self.assertEqual(gzip.decompress(base64.b64decode(packed)), BOOTSTRAP.read_bytes())
        self.assertIn("setsid", command)

    def test_create_payload(self):
        self.job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        self.run_job(api)
        p = api.payload
        self.assertEqual(p["runtype"], "ssh")
        self.assertNotIn("use_ssh", p)
        self.assertEqual(p["env"]["MQO_MAX_USD"], "10.0")
        self.assertIn("MQO_RATE_DPH", p["env"])
        self.assertEqual(p["env"]["HF_XET_HIGH_PERFORMANCE"], "1")

    def test_ssh_options(self):
        with patch.object(vast.subprocess, "run") as run:
            vast._ssh("h", 22, "true", known_hosts="/tmp/k h")
            vast._scp("h", 22, "a", "b", known_hosts="/tmp/k h", timeout=5)
        for call in run.call_args_list:
            command = call.args[0]
            self.assertIn("StrictHostKeyChecking=accept-new", command)
            self.assertIn('UserKnownHostsFile="/tmp/k h"', command)
            self.assertNotIn("-i", command)
        self.assertEqual(run.call_args_list[1].kwargs["timeout"], 5)

    def test_ssh_key_file(self):
        with patch.object(vast.subprocess, "run") as run, patch.dict(os.environ, {"MQO_SSH_KEY": "C:/My Data/id key"}):
            vast._ssh("h", 22, "true")
            vast._scp("h", 22, "a", "b")
        for call in run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("-i") + 1], "C:/My Data/id key")
            self.assertIn("IdentitiesOnly=yes", command)


class CompareBase(VastBase):
    """A compare job (no model, no report.json) with a fake torch-free mqo.compare module."""

    def setUp(self):
        super().setUp()
        self.models = [{"tag": "a", "source": "hf:o/r/a.safetensors"}, {"tag": "b", "source": "hf-bucket:o/b/b.safetensors"}]
        self.job = {"name": "cmp", "workflow": "workflow.json", "compare": {"models": self.models},
                    "vast": {"max_total_usd": 10, "max_hours": 4}, "output": {}}

        def validate(job):
            block = job["compare"]
            if not isinstance(block, dict) or block.get("bad"):
                raise ValueError("bad compare block")
            return {"steps": block.get("steps", 10), "seed": 1, "trial_steps": block.get("trial_steps"),
                    "models": [dict(m) for m in block["models"]], "scenes": []}
        fake = SimpleNamespace(validate_compare=validate, clip_count=lambda plan: 6)
        for p in (patch.dict(sys.modules, {"mqo.compare": fake}), patch.object(mqo, "compare", fake, create=True)):
            p.start()
            self.addCleanup(p.stop)
        self.calls = {}

    def plan(self, job=None):
        return vast._plan_inputs(self.root / "job.json", job or self.job)

    def ssh(self, states, listings=()):
        """cat status -> successive states (last one repeats); ls of result.json files -> successive listings."""
        state_iter, listing_iter, last = iter(states), iter(listings), ["running\n"]
        lastlist = [""]

        def ssh(host, port, command, **kwargs):
            self.log.append(("ssh", command, kwargs.get("timeout")))
            if command.startswith("cat "):
                last[0] = next(state_iter, last[0])
                return SimpleNamespace(stdout=last[0], returncode=0)
            if command.startswith("ls "):
                lastlist[0] = next(listing_iter, lastlist[0])
                return SimpleNamespace(stdout=lastlist[0], returncode=0)
            return SimpleNamespace(stdout="", returncode=0)
        return ssh

    def scp(self, behave=None, main=True):
        """behave(tag, call_number) -> ok | fail | partial | cap (clock jumps 1000 s, then ok)."""
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            source = str(source)
            if not source.startswith("root@"):
                return SimpleNamespace(returncode=0)
            rel = source.split(":", 1)[1].replace(vast.REMOTE + "/", "")
            if kwargs.get("recursive") and rel.startswith("results/compare/"):
                tag = rel.rsplit("/", 1)[1]
                self.calls[tag] = self.calls.get(tag, 0) + 1
                mode = (behave or (lambda t, n: "ok"))(tag, self.calls[tag])
                if mode == "cap":
                    self.clock.t += 1000
                got = Path(target) / tag
                got.mkdir(exist_ok=True)
                (got / "clip.mp4").write_bytes(b"v")
                if mode in ("ok", "cap"):
                    (got / "result.json").write_text("{}", encoding="utf-8")
                return SimpleNamespace(returncode=1 if mode == "fail" else 0)
            if kwargs.get("recursive"):  # the whole results folder
                got = Path(target) / rel.split("/")[-1]
                got.mkdir(exist_ok=True)
                if main:
                    (got / "compare.json").write_text("{}", encoding="utf-8")
                return SimpleNamespace(returncode=0)
            Path(target).write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return scp

    def listing(self, *tags):
        return "".join(f"{vast.REMOTE}/results/compare/{t}/result.json\n" for t in tags)

    def go(self, ssh, scp, **kwargs):
        return self.run_job(Api(self.log), ssh=ssh, scp=scp, **kwargs)

    def out(self):
        return self.root / "out"

    def scps(self):
        return [e[1].split(":", 1)[1].replace(vast.REMOTE + "/", "") for e in self.log if e[0] == "scp" and e[1].startswith("root@")]

    def outcome(self):
        return json.loads((self.out() / "remote_run.json").read_text(encoding="utf-8"))["outcome"]


class ComparePlanTests(CompareBase):
    def test_plan_without_job_model(self):
        remote_job, _, uploads = self.plan()
        self.assertEqual(uploads, [])
        self.assertNotIn("model", remote_job)
        self.assertEqual(remote_job["output"]["work_dir"], vast.REMOTE + "/compare-work")
        self.assertEqual(remote_job["output"]["dir"], vast.REMOTE + "/results")
        self.assertFalse(remote_job["output"]["work_dir"].startswith(remote_job["output"]["dir"]))
        self.assertEqual(remote_job["compare"], self.job["compare"])

    def test_bad_block_fails_before_renting(self):
        self.job["compare"]["bad"] = True
        with self.assertRaises(ValueError), patch.object(vast, "_api") as api:
            vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        api.assert_not_called()

    def test_only_hf_sources_allowed(self):
        for source in ("local", "civitai:12", "https://civitai.com/api/download/models/1", str(self.root / "model.safetensors")):
            self.models[1]["source"] = source
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "hf:"):
                self.plan()
        with patch.object(vast, "_api") as api, self.assertRaises(ValueError):
            vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        api.assert_not_called()

    def test_extra_and_input_files_still_uploaded_without_a_model(self):
        (self.root / "ref.png").write_bytes(b"png")
        self.job["extra_files"] = [{"comfy_folder": "vae", "name": "v.safetensors", "source": str(self.root / "model.safetensors")}]
        self.job["input_files"] = [{"source": "ref.png", "name": "ref.png"}]
        remote_job, _, uploads = self.plan()
        self.assertEqual([r for _, r in uploads], [vast.REMOTE + "/inputs/0/v.safetensors", vast.REMOTE + "/inputs/input_0_ref.png"])
        self.assertEqual(remote_job["extra_files"][0]["source"], vast.REMOTE + "/inputs/0/v.safetensors")

    def test_local_extra_file_is_not_taken_for_the_model(self):
        models = self.root / "comfy" / "models" / "vae"
        models.mkdir(parents=True)
        (models / "v.safetensors").write_bytes(b"v")
        self.job["local"] = {"comfy_root": str(self.root / "comfy")}
        self.job["extra_files"] = [{"comfy_folder": "vae", "name": "v.safetensors", "source": "local"}]
        self.assertEqual(len(self.plan()[2]), 1)

    def test_hours(self):
        self.assertAlmostEqual(vast._hours(self.job), 0.6 + 6 * (10 * 3.0 + 45) / 3600)
        self.job["compare"]["trial_steps"] = 4
        self.assertAlmostEqual(vast._hours(self.job), 0.6 + 6 * (10 * 3.0 + 45) / 3600 + 2 * (4 * 3.0 + 90) / 3600)
        self.assertEqual(vast._hours({"calibration": {"steps": 8, "seeds": [1]}}), 1 + 8 / 30)  # other jobs unchanged

    def test_cost_refusal_before_renting(self):
        self.job["vast"]["max_total_usd"] = .1
        with patch.object(vast, "_api", return_value={"offers": [offer(1, .5)]}) as api:
            with self.assertRaises(ValueError):
                vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        self.assertEqual(api.call_count, 1)


class SendTokensTests(CompareBase):
    def payload(self, job):
        job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        with patch.object(vast, "_keys", side_effect=lambda: ({"VAST_API_KEY": "secret", "HF_TOKEN": "hf_x", "CIVITAI_TOKEN": "cv_x"}, set(self.held))):
            self.run_job(api)
        return api.payload["env"]

    def test_tokens_sent_by_default_and_never_the_vast_key(self):
        env = self.payload(self.job)
        self.assertEqual((env["HF_TOKEN"], env["CIVITAI_TOKEN"]), ("hf_x", "cv_x"))
        self.assertNotIn("secret", json.dumps(env))

    def test_false_sends_empty_strings(self):
        self.job["vast"]["send_tokens"] = False
        env = self.payload(self.job)
        self.assertEqual((env["HF_TOKEN"], env["CIVITAI_TOKEN"]), ("", ""))
        self.assertNotIn("VAST_API_KEY", env)
        self.assertNotIn("hf_x", json.dumps(env))

    def test_a_token_only_the_launcher_holds_stays_on_this_pc(self):
        self.held = {"HF_TOKEN", "VAST_API_KEY"}
        env = self.payload(self.job)
        self.assertEqual((env["HF_TOKEN"], env["CIVITAI_TOKEN"]), ("", "cv_x"))
        self.assertNotIn("hf_x", json.dumps(env))

    def test_one_read_of_the_keys_decides_what_the_rental_gets(self):
        self.job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        found = {"VAST_API_KEY": ("secret", "launcher"), "HF_TOKEN": ("hf_x", "launcher"), "CIVITAI_TOKEN": ("cv_x", ".env")}
        with patch.object(vast, "_keys", REAL_KEYS), patch.object(vast, "secret_sources", return_value=found) as read:
            self.run_job(api)
        read.assert_called_once_with()
        self.assertEqual((api.payload["env"]["HF_TOKEN"], api.payload["env"]["CIVITAI_TOKEN"]), ("", "cv_x"))
        self.assertNotIn("hf_x", json.dumps(api.payload))

    def test_upload_with_only_the_launchers_token_is_refused_before_renting(self):
        self.held = {"HF_TOKEN"}
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:o/b/p"}
        with patch.object(vast, "_keys", side_effect=lambda: ({"VAST_API_KEY": "secret", "HF_TOKEN": "hf_x", "CIVITAI_TOKEN": ""}, set(self.held))), \
                patch.object(vast, "_api") as api, self.assertRaisesRegex(ValueError, "saved in the launcher is not sent"):
            vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        api.assert_not_called()

    def test_non_boolean_refused(self):
        for value in ("false", 0, None, 1, []):
            self.job["vast"]["send_tokens"] = value
            with self.subTest(value=value), patch.object(vast, "_api") as api, self.assertRaisesRegex(ValueError, "send_tokens"):
                vast.run_vast(self.root / "job.json", self.job, self.root / "out")
            api.assert_not_called()

    def test_false_with_upload_refused(self):
        self.job["vast"]["send_tokens"] = False
        self.job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:o/b/p"}
        with patch.object(vast, "_api") as api, self.assertRaisesRegex(ValueError, "build.upload"):
            vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        api.assert_not_called()

    def test_empty_tokens_read_as_no_token_on_the_instance(self):
        from mqo import config
        with patch.dict(os.environ, {"HF_TOKEN": "", "CIVITAI_TOKEN": ""}):
            secrets = config.load_secrets()
        self.assertEqual((secrets["HF_TOKEN"], secrets["CIVITAI_TOKEN"]), ("", ""))


class CompareRunTests(CompareBase):
    def test_success_requires_compare_json_and_copies_it_first(self):
        self.go(self.ssh(["complete\n"]), self.scp())
        self.assertTrue((self.out() / "compare.json").is_file())
        self.assertFalse((self.out() / "report.json").exists())
        got = self.scps()
        self.assertEqual(got[0], "results/compare.json")
        self.assertIn("results", got)
        self.assertNotIn("results/report.json", got)
        self.assertEqual(self.outcome(), "complete")
        self.assertEqual(self.destroyed, [42])

    def test_missing_compare_json_is_not_complete(self):
        with self.assertRaises(RuntimeError):
            self.go(self.ssh(["complete\n"]), self.scp(main=False))
        self.assertEqual(self.outcome(), "results_missing")
        self.assertEqual(self.destroyed, [42])

    def test_new_tag_is_fetched_once_while_running(self):
        ssh = self.ssh(["running\n", "running\n", "running\n", "complete\n"], [self.listing(), self.listing("a"), self.listing("a", "b")])
        self.go(ssh, self.scp())
        self.assertEqual(self.calls, {"a": 1, "b": 1})
        self.assertTrue((self.out() / "compare" / "a" / "result.json").is_file())
        self.assertTrue((self.out() / "compare" / "b" / "clip.mp4").is_file())
        self.assertLess(max(i for i, e in enumerate(self.log) if e[0] == "scp" and e[1].endswith("compare/b")), self.kinds().index("DESTROY"))
        self.assertGreaterEqual(self.scps().count("results/compare.json"), 3)  # refreshed each poll
        self.assertFalse(list(self.out().glob(".mqo-*.tag")))
        self.assertEqual(self.outcome(), "complete")

    def test_partial_copy_is_retried_and_not_kept(self):
        def behave(tag, n):
            return ["fail", "partial", "ok"][n - 1]
        seen = []

        def scp(host, port, source, target, **kwargs):
            result = self.scp(behave)(host, port, source, target, **kwargs)
            if str(source).endswith("compare/a"):
                seen.append((self.out() / "compare" / "a").exists())
            return result
        ssh = self.ssh(["running\n"] * 4 + ["complete\n"], [self.listing("a")])
        self.go(ssh, scp)
        self.assertEqual(seen, [False, False, False])  # nothing complete exists before the good copy lands
        self.assertEqual(self.calls["a"], 3)
        self.assertTrue((self.out() / "compare" / "a" / "result.json").is_file())

    def test_a_tag_that_keeps_failing_is_tried_three_times_and_does_not_fail_the_job(self):
        ssh = self.ssh(["running\n"] * 6 + ["complete\n"], [self.listing("a")])
        self.go(ssh, self.scp(lambda tag, n: "fail"))
        self.assertEqual(self.calls["a"], vast.COMPARE_TAG_TRIES)
        self.assertFalse((self.out() / "compare" / "a").exists())
        self.assertEqual(self.outcome(), "complete")

    def test_copy_errors_do_not_fail_the_job(self):
        base = self.scp()

        def scp(host, port, source, target, **kwargs):
            if str(source).endswith("compare/a"):
                raise subprocess.TimeoutExpired("scp", 5)
            return base(host, port, source, target, **kwargs)
        self.go(self.ssh(["running\n", "complete\n"], [self.listing("a")]), scp)
        self.assertEqual(self.outcome(), "complete")

    def test_cap_during_incremental_copy_still_destroys_and_keeps_earlier_tags(self):
        self.job["vast"]["max_hours"] = 0.05  # 180 s
        ssh = self.ssh(["running\n"] * 5, [self.listing("a"), self.listing("a", "b", "c")])
        self.go(ssh, self.scp(lambda tag, n: "cap" if tag == "b" else "ok"))
        self.assertTrue((self.out() / "compare" / "a" / "result.json").is_file())  # fetched before the cap
        self.assertEqual(self.destroyed, [42])
        self.assertEqual(self.outcome(), "capped")
        self.assertEqual(self.calls, {"a": 1, "b": 1})  # the copy after the cap never started
        self.assertFalse([e for e in self.log[self.kinds().index("DESTROY"):] if e[0] == "scp"])
        self.assertFalse(list(self.out().glob(".mqo-*.tag")))
        self.assertTrue(all(e[3] <= 180 for e in self.log if e[0] == "scp"))

    def test_cap_with_nothing_running_copies_nothing_after_destroy(self):
        self.job["vast"]["max_hours"] = 0.05
        self.go(self.ssh(["running\n"] * 5), self.scp())
        self.assertEqual(self.outcome(), "capped")
        self.assertFalse([e for e in self.log[self.kinds().index("DESTROY"):] if e[0] == "scp"])
        self.assertNotIn("results", self.scps())

    def test_failed_job_salvages_remaining_tags_then_destroys(self):
        ssh = self.ssh(["running\n", "failed\nboom\n"], [self.listing("a"), self.listing("a", "b")])
        with self.assertRaises(RuntimeError):
            self.go(ssh, self.scp())
        got = self.scps()
        self.assertEqual(self.calls, {"a": 1, "b": 1})  # a once while running, b from the salvage
        for name in ("results/compare.json", "results/uploads.json", "progress.log"):
            self.assertIn(name, got)
        self.assertLess(got.index("results/compare/b"), got.index("progress.log"))
        self.assertNotIn("results", got)
        self.assertNotIn("results/report.json", got)
        self.assertTrue((self.out() / "compare" / "b" / "result.json").is_file())
        self.assertLess(max(i for i, e in enumerate(self.log) if e[0] == "scp"), self.kinds().index("DESTROY"))
        self.assertEqual(self.outcome(), "failed")

    def test_salvage_stops_copying_models_when_its_time_is_up(self):
        ssh = self.ssh(["failed\n"], [self.listing("a", "b")])
        with patch.object(vast, "COMPARE_SALVAGE_S", 0), self.assertRaises(RuntimeError):
            self.go(ssh, self.scp())
        self.assertEqual(self.calls, {})
        self.assertEqual(self.destroyed, [42])

    def test_a_model_copy_has_a_short_time_limit(self):
        self.go(self.ssh(["running\n", "complete\n"], [self.listing("a")]), self.scp())
        self.assertTrue(all(e[3] <= vast.COMPARE_COPY_S for e in self.log if e[0] == "scp" and e[1].endswith("compare/a")))

    def test_other_jobs_still_need_a_model(self):
        self.job.pop("compare")
        self.job.pop("model", None)
        with patch.object(vast, "_api") as api, self.assertRaisesRegex(ValueError, "job.model"):
            vast.run_vast(self.root / "job.json", self.job, self.root / "out")
        api.assert_not_called()

    def test_salvage_failures_do_not_prevent_destroy(self):
        def scp(host, port, source, target, **kwargs):
            self.log.append(("scp", str(source), str(target), kwargs.get("timeout")))
            if str(source).startswith("root@"):
                raise subprocess.TimeoutExpired("scp", 60)
            return SimpleNamespace(returncode=0)
        ssh = self.ssh(["running\n", "failed\n"], [self.listing("a")])
        with self.assertRaises(RuntimeError):
            self.go(ssh, scp)
        self.assertEqual(self.destroyed, [42])

    def test_tag_names_from_the_listing_are_checked(self):
        evil = ["a;touch x", "a b", "../../etc", "a$(id)", "a`id`", "x" * 65, "", ".", "..", "a/../b"]
        text = self.listing("ok_1-2") + "".join(f"{vast.REMOTE}/results/compare/{t}/result.json\n" for t in evil)
        text += "/other/results/compare/zzz/result.json\n" + vast.REMOTE + "/results/compare/q/result.json.bak\n"
        self.go(self.ssh(["running\n", "complete\n"], [text]), self.scp())
        self.assertEqual(list(self.calls), ["ok_1-2"])
        self.assertEqual(sorted(p.name for p in (self.out() / "compare").iterdir()), ["ok_1-2"])

    def test_the_longest_valid_tag_is_accepted(self):
        tag = "T" * 64
        self.go(self.ssh(["running\n", "complete\n"], [self.listing(tag)]), self.scp())
        self.assertEqual(list(self.calls), [tag])


class NonCompareUnchangedTests(VastBase):
    def test_other_jobs_never_list_compare_folders_and_need_report_json(self):
        self.run_job(Api(self.log))
        commands = [e[1] for e in self.log if e[0] == "ssh"]
        self.assertFalse([c for c in commands if c.startswith("ls ")])
        self.assertFalse([e for e in self.log if e[0] == "scp" and e[1].startswith("root@") and "compare" in e[1]])
        self.assertEqual(self.copies_of("results/report.json"), 1)
        self.assertFalse((self.root / "out" / "compare").exists())

    def copies_of(self, name):
        return len([e for e in self.log if e[0] == "scp" and e[1].endswith(":" + vast.REMOTE + "/" + name)])

    def test_tokens_and_env_unchanged(self):
        self.job["vast"]["max_hours"] = 0.01
        api = Api(self.log, statuses=[{"actual_status": "loading"}])
        with patch.object(vast, "_keys", side_effect=lambda: ({"VAST_API_KEY": "secret", "HF_TOKEN": "hf_x", "CIVITAI_TOKEN": "cv_x"}, set(self.held))):
            self.run_job(api)
        self.assertEqual((api.payload["env"]["HF_TOKEN"], api.payload["env"]["CIVITAI_TOKEN"]), ("hf_x", "cv_x"))


def load_watchdog():
    text = BOOTSTRAP.read_text(encoding="utf-8")
    body = re.search(r"watchdog\.py\" <<'PY'\n(.*?)\nPY\n", text, re.S).group(1)
    namespace = {"__name__": "watchdog"}
    exec(compile(body, "watchdog.py", "exec"), namespace)
    return namespace


class BootstrapTests(unittest.TestCase):
    def test_pack_install_and_preflight(self):
        text = BOOTSTRAP.read_text(encoding="utf-8")
        self.assertIn('mqo.remote.install_packs', text)
        self.assertLess(text.index('mqo node-packs'), text.index('mqo run job.json'))
        self.assertIn('CUDA_VISIBLE_DEVICES=', text)

    def test_watchdog_launch_line(self):
        text = BOOTSTRAP.read_text(encoding="utf-8")
        self.assertRegex(text, r'(?m)^setsid nohup "\$PY" "\$work/watchdog\.py" .*&$')
        self.assertRegex(text, r"(?m)^disown$")
        self.assertLess(text.index("watchdog.py\" --validate"), text.index("while [[ ! -f"))
        self.assertLess(text.index("setsid nohup"), text.index("git clone"))

    def test_watchdog_logic(self):
        w = load_watchdog()
        self.assertEqual(w["parse_id"]("C.12345"), "12345")
        self.assertEqual(w["parse_id"]("12345"), "12345")
        for bad in ("", None, "C.", "abc", "12/../3", "1 2"):
            self.assertIsNone(w["parse_id"](bad))
        self.assertIsNone(w["parse_key"]("short"))
        self.assertIsNone(w["parse_key"]("has space in it"))
        self.assertEqual(w["parse_key"]("abcdef0123456789"), "abcdef0123456789")
        env = {"MQO_MAX_HOURS": "4", "MQO_MAX_USD": "6", "MQO_RATE_DPH": "2"}
        self.assertEqual(w["limit_seconds"](env), 3 * 3600)
        env["MQO_MAX_USD"] = "100"
        self.assertEqual(w["limit_seconds"](env), 4 * 3600)
        with self.assertRaises(ValueError):
            w["limit_seconds"](dict(env, MQO_RATE_DPH="0"))

    def test_watchdog_retries_delete(self):
        w = load_watchdog()
        calls = []
        def request(method, instance, key):
            calls.append((method, instance))
            if method == "DELETE" and calls.count(("DELETE", instance)) < 3:
                raise OSError("down")
            return MagicMock()
        def gone(instance, key):
            return calls.count(("DELETE", instance)) >= 3
        w["request"], w["gone"] = request, gone
        self.assertTrue(w["destroy"]("99", "k" * 16, sleep=lambda s: None))
        self.assertEqual(calls.count(("DELETE", "99")), 3)

    def test_bucket_api_is_installed_only_when_needed(self):
        text = BOOTSTRAP.read_text(encoding="utf-8")
        self.assertIn("grep -q hf-bucket job.json", text)
        self.assertIn('download_bucket_files', text)
        self.assertIn('-U "huggingface_hub>=1.5"', text)
        self.assertLess(text.index("huggingface_hub>=1.5"), text.index("mqo run job.json"))

    def test_torch_not_replaced(self):
        text = BOOTSTRAP.read_text(encoding="utf-8")
        self.assertIn('|| fail "torch changed during install: $after"', text)
        self.assertIn('-c "$work/constraints.txt"', text)
        self.assertIn("get_device_capability", text)
        self.assertIn("(12, 0)", text)


class ReaperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.marker = str(Path(self.tmp.name) / "state")

    def test_parent_dead_retries_delete_until_success(self):
        destroy = MagicMock(side_effect=[False, False, True])
        sleeps = []
        code = reaper.watch("5", "k", 1, self.marker, deadline=1e18, alive=lambda pid: False, destroy=destroy,
                            sleep=sleeps.append, clock=lambda: 0, log=lambda m: None)
        self.assertEqual(code, 0)
        self.assertEqual(destroy.call_count, 3)
        self.assertEqual(Path(self.marker).read_text(encoding="utf-8"), "destroyed")

    def test_marker_destroyed_exits_without_delete(self):
        Path(self.marker).write_text("destroyed", encoding="utf-8")
        destroy = MagicMock()
        code = reaper.watch("5", "k", 1, self.marker, deadline=0, alive=lambda pid: False, destroy=destroy,
                            sleep=lambda s: None, clock=lambda: 10, log=lambda m: None)
        self.assertEqual(code, 0)
        destroy.assert_not_called()

    def test_deadline_destroys_even_if_runner_alive(self):
        now = [0]
        def sleep(s):
            now[0] += s
        destroy = MagicMock(return_value=True)
        code = reaper.watch("5", "k", 1, self.marker, deadline=20, alive=lambda pid: True, destroy=destroy,
                            sleep=sleep, clock=lambda: now[0], log=lambda m: None, poll=5)
        self.assertEqual(code, 0)
        destroy.assert_called_once()

    def test_gives_up_with_manual_command(self):
        logs = []
        code = reaper.watch("5", "k", 1, self.marker, deadline=0, alive=lambda pid: True, rounds=2,
                            destroy=lambda i, k: False, sleep=lambda s: None, clock=lambda: 1, log=logs.append)
        self.assertEqual(code, 1)
        self.assertIn("vastai destroy instance 5", logs[-1])

    def test_destroy_with_retry_backoff_and_confirm(self):
        responses = []
        def http(method, url, **kwargs):
            responses.append(method)
            r = MagicMock()
            if method == "DELETE":
                r.status_code = 500 if responses.count("DELETE") < 3 else 200
            else:
                r.status_code = 404 if responses.count("DELETE") >= 3 else 200
                r.json.return_value = {"instances": {"actual_status": "running"}}
            return r
        sleeps = []
        ok = reaper.destroy_with_retry("5", "k", http=http, sleep=sleeps.append, log=lambda m: None)
        self.assertTrue(ok)
        self.assertEqual(responses.count("DELETE"), 3)
        self.assertEqual(sleeps[:2], [2.0, 4.0])
        self.assertEqual(responses[-1], "GET")

    def test_destroy_failure_prints_manual_command(self):
        logs = []
        http = MagicMock(side_effect=OSError("down"))
        self.assertFalse(reaper.destroy_with_retry("5", "k", attempts=2, http=http, sleep=lambda s: None, log=logs.append))
        self.assertIn("vastai destroy instance 5", logs[-1])

    def test_not_gone_when_get_still_shows_instance(self):
        def http(method, url, **kwargs):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"instances": {"actual_status": "running"}}
            return r
        self.assertFalse(reaper.destroy_with_retry("5", "k", attempts=2, http=http, sleep=lambda s: None, log=lambda m: None))

    def test_main_requires_key(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VAST_API_KEY", None)
            self.assertEqual(reaper.main(["--instance", "5", "--pid", "1", "--marker", self.marker, "--deadline", "1"]), 2)

    def test_pid_alive(self):
        self.assertTrue(reaper.pid_alive(os.getpid()))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            self.assertTrue(reaper.pid_alive(child.pid))
        finally:
            child.kill()
            child.wait()
        self.assertFalse(reaper.pid_alive(child.pid))

    def test_runner_watch_follows_one_process(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            alive = reaper.runner_watch(child.pid)
            self.assertTrue(alive(child.pid))
        finally:
            child.kill()
            child.wait()
        self.assertFalse(alive(child.pid))
        self.assertFalse(reaper.runner_watch(child.pid)(child.pid))  # gone before the watch began

    def test_a_clock_set_back_does_not_move_the_deadline(self):
        ticks = [0.0]
        destroyed = []
        code = reaper.watch("42", "k", 1, self.marker, 1100.0, clock=lambda: 1000.0 - ticks[0], mono=lambda: ticks[0],
                            sleep=lambda s: ticks.__setitem__(0, ticks[0] + s), alive=lambda pid: True,
                            destroy=lambda i, k: destroyed.append(i) or True, log=lambda m: None)
        self.assertEqual((code, destroyed), (0, ["42"]))
        self.assertAlmostEqual(ticks[0], 100, delta=6)

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_pid_that_cannot_be_queried_counts_as_alive(self):
        import ctypes
        k32 = MagicMock()
        with patch.object(ctypes, "WinDLL", return_value=k32):
            k32.OpenProcess.return_value = None
            for error, alive in ((5, True), (87, False)):  # access denied; no such process
                with patch.object(ctypes, "get_last_error", return_value=error):
                    self.assertEqual(reaper.pid_alive(1234), alive)
            k32.OpenProcess.return_value = 8
            k32.GetExitCodeProcess.return_value = 0
            self.assertTrue(reaper.pid_alive(1234))


class RemoteTextTests(unittest.TestCase):
    TEXT = "complete\n 62%|\u2588\u2588\u258f   | 5/8 \u201cok\u201d\n"

    def test_progress_bars_from_the_instance_are_readable(self):
        code = "import sys; sys.stdout.buffer.write(%r)" % (self.TEXT.encode("utf-8") + b"\xff")
        real = subprocess.run
        with patch.object(vast.subprocess, "run", side_effect=lambda args, **kw: real([sys.executable, "-c", code], **kw)):
            for r in (vast._ssh("h", 22, "cat status"), vast._scp("h", 22, "a", "b")):
                self.assertEqual(r.stdout, self.TEXT + "\ufffd")
                self.assertEqual(r.stdout.splitlines()[0], "complete")

    def test_output_to_a_windows_file_is_utf8(self):
        import io
        from mqo import cli
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="cp1252")
        with patch.object(sys, "stdout", out), patch.object(sys, "stderr", None):
            cli.utf8_output()
            print(self.TEXT, end="")
            cli._print_json({"prompt": "caf\u00e9 \U0001f600"})
            out.flush()
        text = raw.getvalue().decode("utf-8")
        self.assertIn("\u2588\u258f", text)
        self.assertEqual(json.loads(text[text.index("{"):]), {"prompt": "caf\u00e9 \U0001f600"})


class SensitivityEstimateTests(unittest.TestCase):
    def job(self, sens=None):
        meas = {"formats": ["int8_convrot", "nvfp4"]}
        if sens is not None:
            meas["sensitivity"] = sens
        return {"calibration": {"prompts": ["a", "b"], "steps": 8}, "measure": meas}

    def test_off_adds_nothing(self):
        self.assertEqual(vast._hours(self.job()), vast._hours(self.job({"enabled": False})))
        self.assertEqual(vast._sensitivity_hours(self.job()), 0.0)

    def test_on_adds_targets_x_formats_x_steps_x_runs(self):
        base = vast._hours(self.job())
        on = vast._hours(self.job({"enabled": True, "steps": 4, "runs": 2}))
        evals = vast.SENS_TARGETS_GUESS["group"] * 2 * 4 * 2
        self.assertAlmostEqual(on - base, evals * vast.SENS_EVAL_S / 3600)

    def test_empty_block_is_on_with_defaults(self):
        evals = vast.SENS_TARGETS_GUESS["group"] * 2 * 4 * 1  # default steps min(4, 8), runs 1
        self.assertAlmostEqual(vast._sensitivity_hours(self.job({})), evals * vast.SENS_EVAL_S / 3600)

    def test_bad_setting_fails_the_estimate(self):
        with self.assertRaises(ValueError):
            vast._hours(self.job({"enabled": True, "granularity": "layer"}))


if __name__ == "__main__":
    unittest.main()
