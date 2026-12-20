"""The same-file proof of release 2 of phase 3, server stage 3b ([A6]): for each case, the files the REAL classic page
writes (NiceGUI's user simulation: its Save, its Download, the config.yaml its Start writes with the process faked, the
config its Add to queue stores) and the files the new UI's routes write for the same case (draft/save, draft/config.yaml,
the config.yaml POST /draft/start writes, the config POST /draft/queue stores), in a process of its own.
tests/test_train_same_file.py runs it and compares them byte for byte.

Each case: a config file loaded on both sides (the classic Load button; POST /draft/load with the path), or none, then
the same changes (the classic widgets; PATCH /draft). Popen is faked (no run starts); the queue, the job file and the
outputs live in the run's temporary folder. lora_merge.preflight is a stand-in that passes (the merge rows' files are
placeholders: the proof is about the files written, the merge checks are tested elsewhere). The two-GPU case fakes the
machine's GPUs on both sides (webui._gpus for the page, the GPU hook for the draft).

The race row with a long number: on the classic page the settings text is typed (the page parses it at full precision)
and the page is reloaded before its files are taken (the reload formats the row with 6 significant digits, as a PATCH
does at once); the classic Save before the reload is recorded too (`before_reload`), as the listed difference.

python train_same_file.py <out.json> [case,case]"""
import asyncio
import inspect
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_files as CF  # noqa: E402

LINK = "https://civitai.com/api/download/models/12345?type=Model&token=SECRET_TOKEN_0123"
LONG_LR = "learning_rate=0.000123456789"


def cases(tmp: Path) -> dict:
    """name: {"file": a config dict to load or None, "set": widget values in order, "gpus": the machine's GPUs,
    "typed_race": a race row's settings text typed on the classic page}."""
    d1, d2 = str(tmp / "data1"), str(tmp / "data2")
    out = str(tmp / "out")
    own = str(tmp / "models" / "my_model.safetensors")
    merge = [{"path": str(tmp / "loras" / "a.safetensors"), "strength": 0.8, "expert": "both"},
             {"path": str(tmp / "loras" / "b.safetensors"), "strength": 1.25, "expert": "both"}]
    base = {"output_dir": out, "datasets": [{"path": d1}]}
    # (a race runs on likeness probes: references and a probe prompt needed, else the trainer's first checks refuse it)
    racing = {"output_dir": out, "dataset_dir": d1, "race": True, "probe_every": 50,
              "face_refs": [str(tmp / "data1" / "a.png")], "probe_face_prompt": "a photo of ohwx"}
    # (a hand-made model path is no single-file download: with the files source the run fails at its first download;
    # the Hugging Face source reads any repo id)
    from rulztrainer.app.rules import HF_SOURCE
    return {
        "default": {"set": base},
        "custom_path": {"set": {**base, "model_preset": "Custom path / repo id", "model_path": "acme/some-model",
                                "model_source": HF_SOURCE}},
        "loaded_type_unnamed_path": {"file": {"job_name": "typed", "output_dir": out, "dataset_dir": d1,
                                              "model_path": "acme/some-model", "model_arch": "krea2", "model_source": "hf"}},
        "pinned_2b_corner": {"file": {"job_name": "corner", "output_dir": out, "dataset_dir": d1,
                                      "model_source": "files", "model_path": "krea/Krea-2-Raw",
                                      "transformer_file": own, "model_arch": "krea2"}},
        "hull_clip": {"file": {"job_name": "hull", "output_dir": out, "dataset_dir": d1, "hull_clip": 3.0}},
        "emptied_box": {"set": {**base, "lora_rank": None}},
        "race": {"file": {**racing, "job_name": "race",
                          "race_configs": [{"name": "a", "learning_rate": 1e-4}, {"name": "b", "lora_rank": 32}]}},
        "race_long_number": {"file": {**racing, "job_name": "race_long"},
                             "set": {"race_configs": [{"name": "a"}, {"name": "b", "learning_rate": 0.000123456789}]},
                             "typed_race": LONG_LR},
        "merge_loras": {"set": {**base, "merge_loras": merge}},
        "several_datasets": {"set": {"output_dir": out, "datasets": [{"path": d1}, {"path": d2, "repeats": 3}]}},
        "video_family": {"file": {"job_name": "video", "output_dir": out, "dataset_dir": d1,
                                  "model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "train_frames": 17}},
        "two_gpus": {"set": {**base, "multi_gpu": "data_parallel", "devices": "cuda:0,cuda:1"},
                     "gpus": ["cuda:0", "cuda:1"]},
        "transformer_link": {"file": {"job_name": "linked", "output_dir": out, "dataset_dir": d1,
                                      "model_source": "files", "transformer_link": LINK}},
    }


class FakeProc:
    pid = 999999

    def poll(self):
        return 0  # (ended at once: the next start is not refused as running)


class Run(CF.Run):
    def setup_files(self) -> None:
        import yaml

        tmp = self.rec.tmp
        for sub in ("data1", "data2"):
            (tmp / sub).mkdir(exist_ok=True)
            (tmp / sub / "a.png").write_bytes(b"x")
        (tmp / "models").mkdir(exist_ok=True)
        (tmp / "models" / "my_model.safetensors").write_bytes(b"x")
        (tmp / "loras").mkdir(exist_ok=True)
        for n in ("a", "b"):
            (tmp / "loras" / f"{n}.safetensors").write_bytes(b"x")
        self.cases = cases(tmp)
        for name, case in self.cases.items():
            if case.get("file"):
                (tmp / f"{name}.yaml").write_text(yaml.safe_dump(case["file"], sort_keys=False), encoding="utf-8")

    def fakes(self) -> None:
        webui = self.webui
        from rulztrainer import lora_merge

        lora_merge.preflight = lambda *a, **k: []
        real_popen = webui.subprocess.Popen

        def popen(*a, **k):
            # only the training run is faked; any other process (subprocess.run uses `with Popen(...)`, e.g. a GPU
            # or tool probe that runs on a CI runner and not here) goes to the real Popen
            cmd = a[0] if a else k.get("args")
            if isinstance(cmd, (list, tuple)) and "rulztrainer.train" in [str(c) for c in cmd]:
                return FakeProc()
            return real_popen(*a, **k)

        webui.subprocess.Popen = popen
        webui._record_job = lambda pid, job_dir: None
        webui.lt_live_test = lambda *a, **k: None
        webui.JOB_FILE = self.rec.tmp / "job.json"

    def fresh_queue(self, tag: str):
        from rulztrainer.train_queue import TrainQueue

        self.webui.QUEUE = TrainQueue(self.rec.tmp / f"queue_{tag}.json")
        return self.webui.QUEUE

    def job_config(self, job: str) -> str | None:
        p = self.rec.tmp / "out" / job / "config.yaml"
        if not p.is_file():
            return None
        text = p.read_text(encoding="utf-8")
        import shutil

        shutil.rmtree(p.parent)  # (the other side starts in a folder of its own again)
        return text

    @staticmethod
    def queued_yaml(queue) -> str | None:
        from rulztrainer.config import TrainConfig

        waiting = queue.snapshot()["waiting"]
        return TrainConfig.from_dict(waiting[-1]["config"]).to_yaml() if waiting else None

    # ---- the classic page
    async def classic(self, name: str, case: dict) -> dict:
        webui = self.webui
        real_gpus = webui._gpus
        if case.get("gpus"):
            webui._gpus = lambda: list(case["gpus"])
        try:
            await self.page()
        finally:
            webui._gpus = real_gpus
        f, out = self.rec.form, {}
        if case.get("file"):
            loaded = await self.load(f"load {name}", self.rec.tmp / f"{name}.yaml", None)
            out["load_status"] = loaded["status"]
        with self.rec.client:
            f.w["job_name"].value = case.get("file", {}).get("job_name") or name
        for key, value in (case.get("set") or {}).items():
            with self.rec.client:
                f.w[key].value = value
            await self.settle_past_cards()
        if case.get("typed_race"):
            with self.rec.client:
                f.w["race_configs"].rows[-1][2].value = case["typed_race"]
            await self.settle_past_cards()
            out["before_reload"] = (await self.save(f"save {name} before the reload",
                                                    str(self.rec.tmp / f"c_{name}_pre.yaml")))["status"]
            out["before_reload_text"] = (self.rec.tmp / f"c_{name}_pre.yaml").read_text(encoding="utf-8")
            await self.reload()
            f = self.rec.form
        job = f.to_config().job_name
        saved = await self.save(f"save {name}", str(self.rec.tmp / f"c_{name}.yaml"))
        out["save_status"] = saved["status"]
        out["save"] = (self.rec.tmp / f"c_{name}.yaml").read_text(encoding="utf-8") \
            if (self.rec.tmp / f"c_{name}.yaml").is_file() else None
        got = []
        real = webui.ui.download.content
        webui.ui.download.content = lambda content, fname, media=None: got.append(content)
        try:
            dl = self.handler("on_download_config")
            with self.rec.client:
                dl()
        finally:
            webui.ui.download.content = real
        out["download"] = got[0] if got else None
        wiz = self.wizard()
        self.rec.notices.seen.clear()
        with self.rec.client:
            started = await wiz.start()
        await self.settle_past_cards()
        out["start_ok"] = bool(started)
        out["start_notices"] = [list(n) for n in self.rec.notices.seen]
        out["start"] = self.job_config(job)
        queue = self.fresh_queue(f"c_{name}")
        self.rec.notices.seen.clear()
        with self.rec.client:
            queued = wiz.enqueue()
            if inspect.isawaitable(queued):  # (queue_job runs its start check off the event loop since 4.90.0)
                queued = await queued
        out["queue_ok"] = bool(queued)
        out["queue_notices"] = [list(n) for n in self.rec.notices.seen]
        out["queue"] = self.queued_yaml(queue)
        return out

    # ---- the new UI
    def new_ui(self, name: str, case: dict) -> dict:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from rulztrainer.app import api, security
        from rulztrainer.app.jobs import JobState

        webui, tmp = self.webui, self.rec.tmp
        gpus = list(case.get("gpus") or real_gpus_of(webui))
        app = FastAPI()
        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / f"job_{name}.json"),
                          history_root=lambda: tmp / "history", form_factory=webui.headless_form,
                          draft_file=tmp / f"draft_{name}.json", gpus=lambda: list(gpus),
                          blocking=lambda cfg: webui.blocking(cfg),
                          train_summary=lambda cfg, n, memo=None: webui.train_summary(cfg, n, memo),
                          start_run=lambda cfg: webui.start_training_result(webui.validated_config(cfg)),
                          queue_add=lambda cfg: webui.queue_add_result(webui.validated_config(cfg)),
                          emptied_notice=webui.emptied_notice)
        ui = api.mount(app, hooks, dist_dir=tmp / "dist", names={"mypc"})
        client = TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
        head = {security.TOKEN_HEADER: ui.tokens.issue()}

        def ident():
            d = ui.draft()
            return {"id": d.id, "rev": d.rev}

        out = {}
        if case.get("file"):
            r = client.post("/api/v1/draft/load", json={**ident(), "path": str(tmp / f"{name}.yaml")}, headers=head)
            out["load"] = [r.status_code, (r.json().get("loaded") or {}).get("message") or r.json().get("message")]
        changes = {"job_name": case.get("file", {}).get("job_name") or name, **(case.get("set") or {})}
        r = client.patch("/api/v1/draft", json={**ident(), "set": changes}, headers=head)
        out["patch"] = [r.status_code, r.json().get("skipped"), r.json().get("message")]
        r = client.post("/api/v1/draft/save", json={**ident(), "path": str(tmp / f"n_{name}.yaml")}, headers=head)
        out["save_status"] = [r.status_code, r.json().get("message")]
        out["save"] = (tmp / f"n_{name}.yaml").read_text(encoding="utf-8") if (tmp / f"n_{name}.yaml").is_file() \
            else None
        r = client.get("/api/v1/draft/config.yaml")
        out["download"] = r.text if r.status_code == 200 else None
        job = ui.draft().config().job_name
        # (a queue of its own before the Start too: the classic side's queue holds this case's job name, and since
        # 4.140.0 a Start under a name that waits in the queue is numbered, where the classic side started with none)
        queue = self.fresh_queue(f"n_{name}")
        r = client.post("/api/v1/draft/start", json=ident(), headers=head)
        out["start_answer"] = [r.status_code, r.json().get("message"), r.json().get("notices")]
        out["start"] = self.job_config(job)
        r = client.post("/api/v1/draft/queue", json=ident(), headers=head)
        out["queue_answer"] = [r.status_code, r.json().get("message"), r.json().get("notices")]
        out["queue"] = self.queued_yaml(queue)
        summary = client.get("/api/v1/draft/summary")
        out["summary_status"] = summary.status_code
        return out

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        self.setup_files()
        self.fakes()
        names = [n for n in self.cases if not self.only or n in self.only]
        out = {"cases": {}}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
            rec.user = user
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            rec.app.on_exception(rec.on_exception)
            for name in names:
                self.current = name
                case = self.cases[name]
                try:
                    classic = await self.classic(name, case)
                    new = await asyncio.to_thread(self.new_ui, name, case)
                    out["cases"][name] = {"classic": classic, "new": new}
                except Exception as e:  # noqa: BLE001 - recorded: the test names it
                    import traceback

                    out["cases"][name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        out["failures"] = list(rec.failures)
        out["errors"] = list(rec.errors)
        out["background"] = sorted(set(rec.background))
        out["tmp"] = str(rec.tmp)
        out["seconds"] = round(time.monotonic() - t0, 1)
        return out


def real_gpus_of(webui) -> list:
    return list(webui._gpus())


if __name__ == "__main__":
    Run.only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
