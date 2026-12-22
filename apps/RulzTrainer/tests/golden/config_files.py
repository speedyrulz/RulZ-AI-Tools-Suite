"""The classic Train tab's config-file buttons and the dataset folder buttons on the real classic page (NiceGUI's user
simulation), in a process of its own: what they show, notify and write today (release 2 of phase 3, server stage 3a,
rule 1: characterised before their logic moved into module-level functions the new UI's routes call too).
tests/test_config_files_classic.py runs it and judges what it writes.

Scenarios (each on a fresh page; files in the run's temporary folder; the working folder is the temporary one, as the
model rules recorder sets it):
- load_missing_unknown: the Load button on a file that lacks newer options and holds one this version does not have.
- load_many_missing: the same with 14 missing options named in the file (the "and N more" text).
- load_example: the Load button on the repo's configs/example.yaml (nothing is appended to it).
- load_read_only: a file lacking newer options that cannot be written (the append fails).
- load_missing / load_not_yaml / load_form_refuses: a file that does not exist, is not YAML, or the form refuses.
- load_json / load_yml_upper: a config in a .json file (before the owner's rule of 2026-12-09 the newer options were
  appended to it, so it was no longer JSON), and one in an UPPER.YML file (appended to).
- upload_ok / upload_bad / upload_list: the upload handler with a good config (missing and unknown options), YAML that
  does not parse, and YAML that is no mapping.
- save_new / save_job_path / save_existing_no / save_existing_yes / save_example / save_txt / save_upper_ext: the Save
  button (the replace dialog answered by a stand-in that records the path it asked about); x.txt (written before the
  owner's rule, refused after it), X.YAML.
- wizard_save_new / _existing_no / _existing_yes / _example / _txt: the Wizard's Save config, the same cases.
- save_blocked / save_invalid / wizard_save_blocked: a file stands where the folder should be; a box the config
  refuses.
- download: the Download button (ui.download.content recorded).
- add_folder_train / add_folder_dataset / add_folder_root: the Train tab's and the Dataset tab's "add a folder" buttons
  with the pick stubbed (a folder; the datasets folder itself, refused).
- classic_file_untouched / classic_file_loaded: the page's saved state (.webui_form.json) as an untouched page writes
  it and after a Load, with this machine's GPU list: the inputs of the new UI's from-classic tests.
- classic_file_switched / classic_file_switched_edits: the same after a person's changes on the page with nothing
  loaded (CLASSIC_EDITS: a model switch; the switch and two edits).
- to_classic (stage 3a's A5): the Wizard set up on MOSS-Image, then the page's saved file replaced by a draft's state
  written as the new UI's draft/to-classic writes it (configfiles.draft_to_classic: Ideogram 4's path with values
  other than its Wizard values), and a reload: the page holds the draft's values and the Wizard applies nothing.
  Only when rulztrainer/app/configfiles.py exists (the move's own scenario).

python config_files.py <out.json>"""
import asyncio
import json
import os
import re
import stat
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_model_rules as R  # noqa: E402
import wizard_loads as W  # noqa: E402

plain = W.plain
# classic_file_switched / classic_file_switched_edits: a person's changes on the classic page before its state is saved
# (in this order; nothing loaded): a model switch, then the same with two edits after it
CLASSIC_EDITS = {"switched": {"model_preset": "Krea-2-Raw"},
                 "switched_edits": {"model_preset": "Krea-2-Raw", "lora_rank": 48, "job_name": "edited_on_classic"}}


def yaml_data(text: str):
    import yaml

    return yaml.safe_load(text)


class Run(W.Run):
    only: set = set()

    def status(self, fn) -> str:
        return self.cell(fn, "status_msg").text

    def file_text(self, path: Path) -> str | None:
        return path.read_text(encoding="utf-8") if path.exists() else None

    async def load(self, label: str, path: Path, text: str | None) -> dict:
        f = self.rec.form
        if text is not None:
            path.write_text(text, encoding="utf-8")
        before_file = self.file_text(path)
        load = self.handler("on_load")
        with self.rec.client:
            self.cell(load, "cfg_path").value = str(path)
        before = {k: plain(v) for k, v in f.snapshot().items()}
        self.rec.notices.seen.clear()
        out = await self.call(label, load)
        now = {k: plain(v) for k, v in f.snapshot().items()}
        out = {"step": label, "status": self.status(load),
               "notices": [list(n) for n in self.rec.notices.seen],
               "changed": sorted(k for k in now if now[k] != before.get(k)),
               "file_same": self.file_text(path) == before_file,
               "appended": (self.file_text(path) or "")[len(before_file or ""):] if before_file is not None else None}
        return out

    def cfg_text(self, missing: int = 2, unknown: bool = True) -> str:
        import yaml

        data = self.rec.TrainConfig(job_name="from_file", lora_rank=24).to_dict()
        names = [k for k in data if k not in ("job_name", "lora_rank")][-missing:] if missing else []
        for k in names:
            data.pop(k)
        if unknown:
            data["an_option_from_long_ago"] = 1
        return yaml.safe_dump(data, sort_keys=False)

    async def s_load(self, kind: str) -> list:
        await self.page()
        tmp = self.rec.tmp
        if kind == "missing_unknown":
            return [await self.load("Load", tmp / "a.yaml", self.cfg_text())]
        if kind == "many_missing":
            return [await self.load("Load", tmp / "b.yaml", self.cfg_text(missing=14, unknown=False))]
        if kind == "example":
            return [await self.load("Load", self.webui.ROOT / "configs" / "example.yaml", None)]
        if kind == "read_only":
            p = tmp / "ro.yaml"
            p.write_text(self.cfg_text(unknown=False), encoding="utf-8")
            os.chmod(p, stat.S_IREAD)
            try:
                out = await self.load("Load", p, None)
            finally:
                os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
            out["status"] = re.sub(r"\[Errno 13\][^)]*", "[Errno 13] <path>", out["status"])
            return [out]
        if kind == "missing":
            return [await self.load("Load", tmp / "nothing_here.yaml", None)]
        if kind == "not_yaml":
            return [await self.load("Load", tmp / "torn.yaml", "{torn: [")]
        if kind == "form_refuses":
            return [await self.load("Load", tmp / "bad.yaml", self.bad_file())]
        if kind == "json":  # (a JSON object is YAML: a settings file of another tool, say)
            data = yaml_data(self.cfg_text(unknown=False))
            return [await self.load("Load", tmp / "settings.json", json.dumps(data, indent=1))]
        if kind == "yml_upper":
            return [await self.load("Load", tmp / "UPPER.YML", self.cfg_text(unknown=False))]
        raise ValueError(kind)

    async def upload_text(self, label: str, text: str, name: str) -> dict:
        f = self.rec.form
        upload = self.handler("on_upload_config")

        class File:
            async def read(self):
                return (chr(0xFEFF) + text).encode("utf-8")  # (a BOM: the handler reads utf-8-sig)

        File.name = name

        class Event:
            file = File()

        before = {k: plain(v) for k, v in f.snapshot().items()}
        self.rec.notices.seen.clear()
        with self.rec.client:
            await upload(Event())
        await self.settle_past_cards()
        now = {k: plain(v) for k, v in f.snapshot().items()}
        return {"step": label, "status": self.status(upload), "notices": [list(n) for n in self.rec.notices.seen],
                "changed": sorted(k for k in now if now[k] != before.get(k))}

    async def s_upload(self, kind: str) -> list:
        await self.page()
        if kind == "ok":
            return [await self.upload_text("upload", self.cfg_text(), "mine.yaml")]
        if kind == "bad":
            return [await self.upload_text("upload", "{torn: [", "torn.yaml")]
        return [await self.upload_text("upload", "- a\n- b\n", "list.yaml")]

    async def save(self, label: str, typed: str, answer: bool | None = None) -> dict:
        webui = self.webui
        asked = []

        async def confirm(path):
            asked.append(path)
            return bool(answer)

        real = webui.confirm_replace_config
        webui.confirm_replace_config = confirm
        save = self.handler("on_save")
        try:
            with self.rec.client:
                self.cell(save, "cfg_path").value = typed
            self.rec.notices.seen.clear()
            with self.rec.client:
                await save()
            await self.settle_past_cards()
        finally:
            webui.confirm_replace_config = real
        return {"step": label, "status": self.status(save), "asked": asked,
                "notices": [list(n) for n in self.rec.notices.seen]}

    async def s_save(self, kind: str) -> list:
        await self.page()
        tmp = self.rec.tmp
        f = self.rec.form
        with self.rec.client:
            f.w["job_name"].value = "saved_job"
        if kind == "new":
            p = tmp / "out" / "new_dir" / "saved.yaml"
            out = await self.save("Save", str(p))
            out["written"] = self.file_text(p) == f.to_config().to_yaml()
            return [out]
        if kind == "job_path":
            out = await self.save("Save", "")
            p = Path.cwd() / "configs" / "saved_job.yaml"
            out["written"] = self.file_text(p) == f.to_config().to_yaml()
            return [out]
        if kind in ("existing_no", "existing_yes"):
            p = tmp / "existing.yaml"
            p.write_text("old: text\n", encoding="utf-8")
            out = await self.save("Save", str(p), answer=kind == "existing_yes")
            out["asked"] = [a == str(p) for a in out["asked"]]
            out["file"] = "old" if self.file_text(p) == "old: text\n" else \
                "replaced" if self.file_text(p) == f.to_config().to_yaml() else "other"
            return [out]
        if kind == "example":
            ex = self.webui.ROOT / "configs" / "example.yaml"
            before = ex.read_bytes()
            out = await self.save("Save", str(ex), answer=True)
            out["example_same"] = ex.read_bytes() == before
            return [out]
        if kind in ("txt", "upper_ext"):
            p = tmp / ("x.txt" if kind == "txt" else "X.YAML")
            out = await self.save("Save", str(p), answer=True)
            out["written"] = self.file_text(p) == f.to_config().to_yaml()
            out["exists"] = p.exists()
            return [out]
        if kind == "blocked":  # (a file stands where the folder should be: the write raises an OSError)
            (tmp / "blocker").write_text("x", encoding="utf-8")
            return [await self.save("Save", str(tmp / "blocker" / "saved.yaml"))]
        if kind == "invalid":
            with self.rec.client:
                f.w["finetune_extract_ranks"].value = "abc"
            return [await self.save("Save", str(tmp / "invalid.yaml"))]
        raise ValueError(kind)

    async def wizard_save(self, label: str, typed: str, answer: bool | None = None) -> dict:
        webui = self.webui
        asked = []

        async def confirm(path):
            asked.append(path)
            return bool(answer)

        real = webui.confirm_replace_config
        webui.confirm_replace_config = confirm
        wiz = self.wizard()
        try:
            with self.rec.client:
                wiz.cfg_path.value = typed
            self.rec.notices.seen.clear()
            with self.rec.client:
                await wiz.save()
            await self.settle_past_cards()
        finally:
            webui.confirm_replace_config = real
        return {"step": label, "asked": asked, "notices": [list(n) for n in self.rec.notices.seen]}

    async def s_wizard_save(self, kind: str) -> list:
        """The Wizard's Save config (its own refusal texts, as notifications)."""
        await self.page()
        tmp = self.rec.tmp
        f = self.rec.form
        with self.rec.client:
            f.w["job_name"].value = "wizard_job"
        if kind == "new":
            p = tmp / "wiz" / "saved.yaml"
            out = await self.wizard_save("Wizard save", str(p))
            out["written"] = self.file_text(p) == f.to_config().to_yaml()
            return [out]
        if kind in ("existing_no", "existing_yes"):
            p = tmp / "wiz_existing.yaml"
            p.write_text("old: text\n", encoding="utf-8")
            out = await self.wizard_save("Wizard save", str(p), answer=kind == "existing_yes")
            out["asked"] = [a == str(p) for a in out["asked"]]
            out["file"] = "old" if self.file_text(p) == "old: text\n" else \
                "replaced" if self.file_text(p) == f.to_config().to_yaml() else "other"
            return [out]
        if kind == "example":
            ex = self.webui.ROOT / "configs" / "example.yaml"
            before = ex.read_bytes()
            out = await self.wizard_save("Wizard save", str(ex), answer=True)
            out["example_same"] = ex.read_bytes() == before
            return [out]
        if kind == "txt":
            p = tmp / "wiz.txt"
            out = await self.wizard_save("Wizard save", str(p), answer=True)
            out["exists"] = p.exists()
            return [out]
        if kind == "blocked":
            (tmp / "wiz_blocker").write_text("x", encoding="utf-8")
            return [await self.wizard_save("Wizard save", str(tmp / "wiz_blocker" / "saved.yaml"))]
        raise ValueError(kind)

    async def s_classic_file(self, kind: str) -> list:
        """The classic page's saved state (.webui_form.json) as an untouched page writes it, and after a Load (its
        `base` set): the inputs of the new UI's from-classic tests."""
        await self.page()
        if kind == "loaded":
            await self.load("Load", self.rec.tmp / "for_classic.yaml", self.cfg_text(unknown=False))
        elif kind.startswith("switched"):  # (a person's changes on the page, nothing loaded)
            f = self.rec.form
            with self.rec.client:
                for key, value in CLASSIC_EDITS[kind].items():
                    f.w[key].value = value
        await self.rec.saved()
        return [{"step": f"classic file ({kind})",
                 "state": json.loads(self.webui.FORM_FILE.read_text(encoding="utf-8")),
                 "gpus": self.webui._gpus(), "edits": CLASSIC_EDITS.get(kind, {})}]

    async def s_download(self) -> list:
        await self.page()
        f = self.rec.form
        with self.rec.client:
            f.w["job_name"].value = 'my: "job"'
        got = []
        real = self.webui.ui.download.content
        self.webui.ui.download.content = lambda content, name, media=None: got.append(
            [content == f.to_config().to_yaml(), name, media])
        try:
            dl = self.handler("on_download_config")
            with self.rec.client:
                dl()
        finally:
            self.webui.ui.download.content = real
        return [{"step": "Download", "status": self.status(dl), "got": got}]

    async def add_folder(self, label: str, handler: str, picked: str) -> dict:
        webui = self.webui
        real = webui.pick_path

        async def pick(*a, **k):
            return picked

        webui.pick_path = pick
        try:
            fn = self.handler(handler)
            self.rec.notices.seen.clear()
            with self.rec.client:
                await fn()
            await self.settle_past_cards()
        finally:
            webui.pick_path = real
        reg = webui.DATASETS_ROOT / webui.DATASETS_REGISTRY
        listed = json.loads(reg.read_text(encoding="utf-8")).get("external") if reg.exists() else None
        return {"step": label, "notices": [list(n) for n in self.rec.notices.seen],
                "registered": [Path(p).name for p in listed] if listed is not None else None,
                "ticked": [Path(r["path"]).name for r in self.rec.form.w["datasets"].value]}

    async def s_add_folder(self, kind: str) -> list:
        await self.page()
        folder = self.rec.tmp / "elsewhere" / f"photos_{kind}"
        folder.mkdir(parents=True, exist_ok=True)
        if kind == "train":
            return [await self.add_folder("Add a folder", "add_dataset_folder", str(folder))]
        if kind == "dataset":
            return [await self.add_folder("Add a folder", "add_folder", str(folder))]
        self.webui.DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
        return [await self.add_folder("Add a folder", "add_dataset_folder", str(self.webui.DATASETS_ROOT.parent))]

    async def s_to_classic(self) -> list:
        """A5: the classic file written as draft/to-classic writes it (a draft on Ideogram 4's path with values that are
        not its Wizard values), the page reloaded with the Wizard set up."""
        from rulztrainer.app import configfiles, draft

        out = []
        await self.page()
        out.append(await self.set_up())
        await self.rec.saved()
        await self.member_saved()
        d = draft.Draft(lambda **kw: self.webui.headless_form(**kw), None,
                        gpus=lambda: [self.rec.form.w["device"].value])
        ident, rev = d.id, d.rev
        hub = next(o for o in d.form.w["model_source"].options if o.startswith("Hugging Face"))
        values = {"model_source": hub, "model_preset": self.preset(W.IDEOGRAM_PATH), "turbo_mode": "auto",
                  **{k: v for k, v in W.LOADED.items() if k not in ("turbo_lora", "lokr_factor")}}
        status, body = d.patch({"id": ident, "rev": rev, "set": values})
        # (lokr_factor: hidden while the network is a LoRA, so a PATCH skips it; it stays the default, 8, either way)
        assert status == 200 and body["skipped"] == [], (status, body.get("skipped"), body.get("message"))
        state = d.whole_state()
        assert d.config().arch_name() == "ideogram4", d.config().model_path  # (the preset names the model)
        existing = json.loads(self.webui.FORM_FILE.read_text(encoding="utf-8"))
        text = configfiles.classic_text(state, existing)  # (what draft/to-classic writes)
        written = json.loads(text)
        self.webui.FORM_FILE.write_text(text, encoding="utf-8")

        async def as_written():  # (the reload's own wait for the page's save: the file is the draft's on purpose)
            return None

        self.rec.saved = as_written
        try:
            out.append(await self.reload(wait_saved=False))
        finally:
            del self.rec.saved
        out[-1]["draft_values"] = {k: plain(state["form"].get(k)) for k in self.keys}
        out[-1]["written_keys"] = sorted(written)
        out[-1]["draft_family"] = d.config().arch_name()
        wiz = self.wizard()  # (what the reloaded page's Wizard would put in for Ideogram 4: the A5 premise)
        out[-1]["wizard_would"] = {k: plain(wiz.recs[k][0]) for k in self.webui.MODEL_WIZARD_AUTO.get("ideogram4", ())
                                   if k in wiz.recs}
        return out

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        scenarios = {**{f"load_{k}": (lambda k=k: self.s_load(k))
                        for k in ("missing_unknown", "many_missing", "example", "read_only", "missing", "not_yaml",
                                  "form_refuses", "json", "yml_upper")},
                     **{f"upload_{k}": (lambda k=k: self.s_upload(k)) for k in ("ok", "bad", "list")},
                     **{f"save_{k}": (lambda k=k: self.s_save(k))
                        for k in ("new", "job_path", "existing_no", "existing_yes", "example", "txt", "upper_ext",
                                  "blocked", "invalid")},
                     **{f"wizard_save_{k}": (lambda k=k: self.s_wizard_save(k))
                        for k in ("new", "existing_no", "existing_yes", "example", "txt", "blocked")},
                     "download": self.s_download,
                     **{f"add_folder_{k}": (lambda k=k: self.s_add_folder(k)) for k in ("train", "dataset", "root")},
                     **{f"classic_file_{k}": (lambda k=k: self.s_classic_file(k))
                        for k in ("untouched", "loaded", *CLASSIC_EDITS)}}
        if (R.APP / "rulztrainer" / "app" / "configfiles.py").is_file():
            scenarios["to_classic"] = self.s_to_classic
        if self.only:  # (python config_files.py out.json name,name: those scenarios only, for a look)
            scenarios = {k: v for k, v in scenarios.items() if k in self.only}
        out = {"scenarios": {}}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
            rec.user = user
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            rec.app.on_exception(rec.on_exception)
            for name, fn in scenarios.items():
                self.current = name
                try:
                    out["scenarios"][name] = await fn()
                except Exception as e:  # noqa: BLE001 - recorded: the test names it
                    out["scenarios"][name] = [{"step": "raised", "error": f"{type(e).__name__}: {e}"}]
        out["failures"] = list(rec.failures)
        out["errors"] = list(rec.errors)
        out["background"] = sorted(set(rec.background))
        out["tmp"] = str(rec.tmp)
        out["seconds"] = round(time.monotonic() - t0, 1)
        return out


if __name__ == "__main__":
    Run.only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
