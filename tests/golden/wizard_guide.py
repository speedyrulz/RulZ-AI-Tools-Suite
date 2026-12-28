"""The classic setup Wizard's value logic recorded step by step on the real classic page (NiceGUI's user simulation), in
a process of its own: release 3a's stage 0 golden. Stage 1 moves that logic out of webui.py's Wizard into
rulztrainer/app/guide.py; replaying this recording must then give the same output, byte for byte.
tests/test_wizard_guide.py runs it and compares it with tests/golden/wizard_guide.json.

Deterministic inputs (no nvidia-smi, no dataset folder is read for the Wizard, no network):
- GPU rows (webui.gpu_stats, which the Wizard's detect_gpus reads into self.smi) and torch's device list (webui._gpus,
  read when the page is built) are fixtures: one_24 (one 24 GB card), two_16 (two 16 GB cards), one_8 (one 8 GB card).
  A change of the rows after the set-up is a step of its own: the real detect_gpus, awaited.
- The dataset scan (webui.datasets_summary, which the Wizard's scan and its review read, and summary_thumbs) is a
  fixture built from the paths it is given: none (no photos), small (40 images, median 1.0 MP, no look outliers), big
  (400 images, median 4.0 MP, 12 look outliers). "The scan arrived" is a step of its own: the real Wizard.scan,
  awaited. The datasets are empty folders with relative paths (datasets/alice ...) under the run's working folder,
  picked through the Wizard's own Photos select.
- Each scenario starts on a fresh page (the set-up runs once per page), with the Advanced switch off unless it says
  otherwise, GPU one_24, one dataset picked and the small scan arrived before the set-up, unless it says otherwise.

Per step it keeps:
- values: every form control's value (Form.w, but "device", which holds the machine's GPUs), as the changes against
  the step before (the first step of a scenario: against the run's first fresh page, "fresh" at the top); "<gone>"
  never occurs (the keys do not change);
- datasets: the picker's rows [path, use, kind] (when they changed);
- wizard: adv, goal, focus, set_up, extras_yes, family, model_auto_family, model_auto_applied, model_auto_prev, stale
  (model_auto_stale), kind_set (the rows' paths), focus_stash, smi (each GPU's GB), gpus (torch's), data (the scan's
  images / median / outliers, or null), and kind_prev ({row path: the Kind it held before the Wizard wrote one}) while
  it has any;
- recs: the recommendation map {key: [value, reason]}, and rows: each shown recommendation row's text ("Recommended:
  X. ..." when the value differs, the reason alone when it is the recommended one), both as changes against the step
  before ("<gone>": no longer there); row_faults: rows whose Use button does not match their text;
- review: review_issues and review_rows for the form (as the review page shows them; when they changed);
- notices: ui.notify's messages of the step; errors: what a handler raised.

python wizard_guide.py <out.json> | python wizard_guide.py --write (the golden)"""
import asyncio
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wizard_loads as WL  # noqa: E402  (its Run: the page, settle, card timers)

R = WL.R
GOLDEN = HERE / "wizard_guide.json"
GONE = "<gone>"


def gpu(index: int, gb: int) -> dict:
    return {"index": index, "name": f"Test GPU {gb} GB", "util": 0, "used": 512.0, "total": float(gb * 1024)}


GPUS = {"one_24": [gpu(0, 24)], "two_16": [gpu(0, 16), gpu(1, 16)], "one_8": [gpu(0, 8)]}
DEVICES = {"one_24": ["cuda:0"], "two_16": ["cuda:0", "cuda:1"], "one_8": ["cuda:0"]}
# images, median MP, look outliers, captioned
SCANS = {"none": (0, None, 0, 0), "small": (40, 1.0, 0, 40), "big": (400, 4.0, 12, 380)}
DATASETS = ("datasets/alice", "datasets/bob", "datasets/carol")
KREA, MOSS, IDEO4, IDEO46 = "Krea-2-Raw", "MOSS-Image-Base", "Ideogram-4", "Ideogram-4.6"
WAN14, LTX25, ZIMAGE = "Wan 2.2 T2V-A14B", "LTX-2.5", "Z-Image"
FOCUSES = ("face_only", "face_focus", "face_body", "body_focus", "body_only")
# what a person types over the set-up's keys first, so a set-up (or Reset) that writes a key shows even where its
# value is the fresh page's (WIZARD_BASICS, WIZARD_AUTO, NO_LIKENESS_OFF, the identity recipe's and the extras' keys).
# Left out: multi_gpu (one GPU), finetune and race (they change what the page offers), oft_scaled_lr (OFT only),
# region_class_weights (not with the region-weighted loss), sample_model_path (a model of its own)
OTHER = {"trigger_word": "zxq woman", "network_type": "lokr", "lora_rank": 8, "lora_alpha": 4.0,
         "learning_rate": 5e-4, "optimizer": "adamw", "lr_alpha_scale": True, "steps": 777, "save_every": 111,
         "sample_every": 222, "keep_checkpoints": 7, "flip_augment": True, "enable_buckets": False,
         "gradient_checkpointing": False, "resolutions": [0.5], "weight_decay": 0.05, "timestep_sampling": "content",
         "crop_augment": "face", "sample_steps": 9, "sample_cfg": 2.5, "probe_every": 50, "probe_steps": 9,
         "probe_cfg": 2.5, "compile_model": False, "block_swap": 3, "checkpoint_keep_blocks": 4, "lora_ema": 0.5,
         "transformer_quant": "int8", "text_encoder_quant": "int8", "loss_type": "band", "timestep_buckets": 4,
         "clean_share": "60:7:30:8:3", "dora": True, "isolation": True, "id_loss_weight": 0.2, "attn_localize": True,
         "id_align": True, "body_align": True, "selftrain": True, "reward_steps": 50, "likeness_lr_control": True,
         "resolution_step_up": True, "region_steer": True, "holdout_images": 2, "likeness_best_min_kept": 0.5,
         "race_drop_drift": 1.0, "block_audit_every": 100, "likeness_curriculum": True, "likeness_patience": 3,
         "region_weights": True, "face_weight": 0.5, "body_weight": 0.5, "probe_seeds": 3, "per_image_lr": True,
         "loss_watch": True, "lora_plus_ratio": 2.0}


def plain(value):
    return json.loads(json.dumps(value, default=str))


class Guide(WL.Run):
    def __init__(self):
        super().__init__()
        webui = self.webui
        self.tmp = self.rec.tmp
        self.gpu_fixture, self.scan_fixture = "one_24", "none"
        webui.gpu_stats = lambda: copy.deepcopy(GPUS[self.gpu_fixture])
        webui._gpus = lambda: list(DEVICES[self.gpu_fixture])
        webui.datasets_summary = self.summary
        webui.summary_thumbs = lambda data: []
        cwd = Path.cwd()
        for p in DATASETS:
            (cwd / p).mkdir(parents=True, exist_ok=True)
        self.freshes: dict[tuple, dict] = {}  # Recorder's fresh page, per device list
        self.fresh: dict | None = None  # the run's first page, the first step's base
        self.prev: dict = {}
        self.tmp_names = sorted({str(self.tmp), os.path.realpath(str(self.tmp)), self.tmp.as_posix(),
                                 os.path.normcase(str(self.tmp))}, key=len, reverse=True)

    # ---- fixtures
    def summary(self, paths, control_dirs=None):
        """datasets_summary for the scan fixture now set (the real one's shape; None without a folder)."""
        paths = [str(p) for p in paths or [] if str(p).strip()]
        if not paths:
            return None
        n, mp, outliers, captioned = SCANS[self.scan_fixture]
        counts = {p: n // len(paths) + (n % len(paths) if i == 0 else 0) for i, p in enumerate(paths)}
        return {"folder": "|".join(paths), "images": n, "counts": counts, "outliers": outliers,
                "scanned": self.scan_fixture != "none", "captioned": captioned, "median_mp": mp, "sample": [],
                "missing": []}

    def norm(self, value):
        """Paths of the run's temporary folder as <tmp>, and / for \\ (the golden is the same on every machine)."""
        if isinstance(value, str):
            for name in self.tmp_names:
                value = value.replace(name, "<tmp>")
            return value.replace("\\", "/")
        if isinstance(value, list):
            return [self.norm(v) for v in value]
        if isinstance(value, dict):
            return {self.norm(str(k)): self.norm(v) for k, v in value.items()}
        return value

    # ---- one step's record
    def sections(self) -> dict:
        f, wiz, webui = self.rec.form, self.wizard(), self.webui
        out: dict = {"values": {k: plain(w.value) for k, w in f.w.items() if k not in R.EXCLUDED}}
        picker = f.w["datasets"]
        out["datasets"] = [[r["path"], bool(r["use"].value), r["kind"].value] for r in picker.rows.values()]
        data = wiz.data
        out["wizard"] = {
            "adv": wiz.adv, "goal": wiz.goal, "focus": wiz.focus, "set_up": wiz.set_up,
            "extras_yes": getattr(wiz, "extras_yes", None), "family": wiz.family,
            "model_auto_family": wiz.model_auto_family, "model_auto_applied": plain(wiz.model_auto_applied),
            "model_auto_prev": plain(wiz.model_auto_prev), "stale": wiz.model_auto_stale(),
            "kind_set": sorted(picker.rows[k]["path"] if k in picker.rows else k for k in wiz.kind_set),
            "focus_stash": plain(wiz.focus_stash), "smi": [g["total"] / 1024 for g in wiz.smi], "gpus": list(wiz.gpus),
            "data": None if data is None else {"images": data.get("images"), "median_mp": data.get("median_mp"),
                                               "outliers": data.get("outliers")}}
        kind_prev = getattr(wiz, "kind_prev", None)
        if kind_prev:  # (stage 1b: what the Kinds the Wizard wrote held before; only while it has any)
            out["wizard"]["kind_prev"] = {picker.rows[k]["path"] if k in picker.rows else k: v
                                          for k, v in sorted(kind_prev.items())}
        out["recs"] = {k: [plain(v), reason] for k, (v, reason) in wiz.recs.items()}
        rows, faults = {}, []
        for key, row, icon, label, btn in wiz.rec_rows:
            if not row.visible:
                continue
            name = key if key not in rows else f"{key}#2"
            rows[name] = label.text
            if bool(btn.visible) != label.text.startswith("Recommended:") or \
                    (icon.name == "lightbulb") != bool(btn.visible):
                faults.append(name)
        out["rows"], out["row_faults"] = rows, faults
        try:
            cfg = f.to_config()
        except Exception as e:  # noqa: BLE001 - the form gives no config: recorded
            out["cfg_error"] = f"{type(e).__name__}: {e}"
            return self.norm(out)
        out["review"] = {"issues": [list(i) for i in webui.review_issues(cfg, wiz.goal, wiz.data, len(wiz.gpus),
                                                                          remote=wiz.is_remote())],
                         "rows": [list(r) for r in webui.review_rows(cfg, wiz.data, wiz.experiment_on)]}
        return self.norm(out)

    @staticmethod
    def dict_diff(was: dict, now: dict) -> dict:
        out = {k: v for k, v in now.items() if k not in was or was[k] != v}
        out.update({k: GONE for k in was if k not in now})
        return out

    def record(self, label: str) -> dict:
        now = self.sections()
        prev = self.prev
        out: dict = {"step": label}
        for key in ("values", "recs", "rows"):
            diff = self.dict_diff(prev.get(key, {}), now[key])
            if diff:
                out[key] = diff
        for key in ("datasets", "review", "cfg_error"):
            if now.get(key) != prev.get(key) and key in now:
                out[key] = now[key]
        if "cfg_error" not in now and "cfg_error" in prev:
            out["cfg_error"] = None
        out["wizard"] = now["wizard"]
        if now["row_faults"]:
            out["row_faults"] = now["row_faults"]
        if self.rec.notices.seen:
            out["notices"] = self.norm([list(n) for n in self.rec.notices.seen])
        if self.rec.errors:
            out["errors"] = self.norm(list(self.rec.errors))
        self.prev = now
        return out

    # ---- actions
    async def act(self, label: str, fn) -> dict:
        """fn (sync, or returning a coroutine that is awaited) inside the page's client, then the page settled."""
        rec = self.rec
        rec.notices.seen.clear()
        rec.notices.messages.clear()
        rec.errors.clear()
        rec.in_action = True
        raised = None
        try:
            with rec.client:
                result = fn()
                if asyncio.iscoroutine(result):
                    await result
        except Exception as e:  # noqa: BLE001 - recorded
            raised = f"{type(e).__name__}: {e}"
        finally:
            rec.in_action = False
        await self.settle_past_cards()
        await asyncio.sleep(0.3)  # (bindings: the Photos select follows the picker on NiceGUI's refresh loop)
        await self.settle_past_cards()
        out = self.record(label)
        if raised:
            out["raised"] = self.norm(raised)
        return out

    def setter(self, key: str, value):
        return lambda: setattr(self.rec.form.w[key], "value", value)

    def typed(self, values: dict) -> None:
        """A person's typing: each value must differ from the control's (else the step does nothing) and read back."""
        w = self.rec.form.w
        for k, v in values.items():
            if plain(w[k].value) == plain(v):
                self.rec.failures.append(f"{self.current}: {k} already holds {v!r} (a step that does nothing)")
            w[k].value = v
            if plain(w[k].value) != plain(v):
                self.rec.failures.append(f"{self.current}: {k} did not take {v!r} (holds {w[k].value!r})")

    async def set(self, key: str, value) -> dict:
        return await self.act(f"{key}={json.dumps(value)} (typed)", lambda: self.typed({key: value}))

    async def type_many(self, label: str, values: dict) -> dict:
        return await self.act(label, lambda: self.typed(values))

    async def pick(self, preset: str) -> dict:
        return await self.act(f"model {preset}", self.setter("model_preset", preset))

    async def set_up(self) -> dict:
        return await self.act("set-up", lambda: self.wizard().set_up_identity())

    async def reset(self) -> dict:
        return await self.act("Reset (the Wizard's)", lambda: self.wizard().reset())

    async def goal(self, goal: str) -> dict:
        return await self.act(f"goal {goal}", lambda: self.wizard().set_goal(goal))

    async def scan(self, fixture: str) -> dict:
        def go():
            self.scan_fixture = fixture
            return self.wizard().scan()
        return await self.act(f"scan arrived ({fixture})", go)

    async def gpus(self, fixture: str) -> dict:
        def go():
            self.gpu_fixture = fixture
            return self.wizard().detect_gpus()
        return await self.act(f"GPU rows now {fixture}", go)

    async def adv(self, on: bool) -> dict:
        return await self.act(f"Advanced {'on' if on else 'off'}",
                              lambda: setattr(self.wizard().adv_switch, "value", on))

    def photos_select(self):
        from nicegui import ui

        found = [e for e in self.rec.client.elements.values()
                 if isinstance(e, ui.select) and e.props.get("label") == "Datasets" and e.props.get("multiple")]
        if len(found) != 1:
            raise RuntimeError(f"expected one Datasets select on the Wizard's Photos page, found {len(found)}")
        return found[0]

    async def pick_datasets(self, paths) -> dict:
        """The Wizard's Photos select (its rows added as the Dataset tab lists a folder, unticked)."""
        def go():
            picker = self.rec.form.w["datasets"]
            for p in paths:
                picker.ensure(p)
            self.photos_select().value = list(paths)
        return await self.act(f"datasets picked {list(paths)}", go)

    async def kind(self, path: str, kind: str) -> dict:
        def go():
            picker = self.rec.form.w["datasets"]
            picker.rows[picker.key(path)]["kind"].value = kind
        return await self.act(f"{path} kind {kind} (by hand)", go)

    async def trigger(self, path: str, word: str) -> dict:
        def go():
            picker = self.rec.form.w["datasets"]
            picker.rows[picker.key(path)]["trig"].value = word
        return await self.act(f"{path} trigger {word}", go)

    async def tick_alone(self, path: str) -> dict:
        """The other rows unticked and this one ticked by a person's clicks: the value, then the browser's own event."""
        def go():
            picker = self.rec.form.w["datasets"]
            picker.ensure(path)
            for key, row in sorted(picker.rows.items(), key=lambda kr: kr[0] == picker.key(path)):  # (the new one last)
                on = key == picker.key(path)
                if bool(row["use"].value) != on:
                    row["use"].value = on
                    picker._user_ticked(key, on)  # pylint: disable=protected-access
        return await self.act(f"{path} ticked alone", go)

    def use_buttons(self, key: str) -> list:
        return [btn for k, _row, _icon, _label, btn in self.wizard().rec_rows if k == key]

    def click(self, button) -> None:
        """A person's click on a button: its "click" listeners (NiceGUI's wrapper of on_click), as the browser sends it."""
        from nicegui import events

        sent = 0
        for listener in list(button._event_listeners.values()):  # pylint: disable=protected-access
            if listener.type == "click":
                events.handle_event(listener.handler,
                                    events.GenericEventArguments(sender=button, client=self.rec.client, args=None))
                sent += 1
        if sent != 1:
            raise RuntimeError(f"the button has {sent} click listeners, not 1")

    @staticmethod
    def on_click_keys(button):
        """The keys an Apply recommended button's on_click (lambda: self.apply(keys)) closes over."""
        for listener in button._event_listeners.values():  # pylint: disable=protected-access
            for fn in [listener.handler] + [c.cell_contents for c in (listener.handler.__closure__ or ())]:
                code = getattr(fn, "__code__", None)
                if code is not None and "keys" in code.co_freevars:
                    return list(fn.__closure__[code.co_freevars.index("keys")].cell_contents)
        return None

    async def use(self, key: str) -> dict:
        """A recommendation row's Use button, clicked."""
        def go():
            buttons = [b for b in self.use_buttons(key) if b.visible]
            if not buttons:
                raise LookupError(f"no Use button shown for {key}")
            self.click(buttons[0])
        return await self.act(f"Use {key}", go)

    def bar_buttons(self) -> list:
        from nicegui import ui

        return [el for el in self.rec.client.elements.values()
                if isinstance(el, ui.button) and el.text == "Apply recommended"]

    def apply_bars(self) -> list[list[str]]:
        """Each page's Apply recommended button's keys (in page order)."""
        return [self.on_click_keys(b) for b in self.bar_buttons()]

    async def apply_bar(self, first_key: str) -> dict:
        """The Apply recommended button of the page whose keys start with first_key, clicked."""
        def go():
            found = [b for b in self.bar_buttons() if (self.on_click_keys(b) or [None])[0] == first_key]
            if len(found) != 1:
                raise LookupError(f"{len(found)} Apply recommended bars start with {first_key}")
            self.click(found[0])
        return await self.act(f"Apply recommended (the bar starting with {first_key})", go)

    async def review_buttons(self, label: str) -> dict:
        """The review page rendered (render_review, awaited): its issues, and the buttons under the review box."""
        from nicegui import ui

        wiz = self.wizard()
        out = await self.act(label, wiz.render_review)
        out["review_box"] = self.norm([[type(e).__name__, getattr(e, "text", "")] for e in wiz.review_box.descendants()
                                       if isinstance(e, (ui.button, ui.link)) or e._event_listeners])  # noqa: SLF001
        out["review_labels"] = len([e for e in wiz.review_box.descendants() if isinstance(e, ui.label)])
        return out

    # ---- pages
    async def page(self, gpus: str = "one_24", scan: str | None = "small", adv: bool = False,
                   datasets: tuple = DATASETS[:1], preset: str | None = None) -> list:
        """A fresh page with the GPU fixture, Advanced, the model picked, the datasets picked through the Wizard's
        select and the scan arrived (scan None: no scan; the fixture stays none)."""
        for t in self.card_timers():
            t.cancel()
        self.gpu_fixture, self.scan_fixture = gpus, "none"
        devices = tuple(DEVICES[gpus])
        self.rec.fresh = self.freshes.get(devices)
        await self.rec.new_page()
        self.freshes[devices] = self.rec.fresh
        wiz = self.wizard()
        if plain(wiz.smi) != GPUS[gpus]:
            self.rec.failures.append(f"{self.current}: the Wizard's GPU rows are not the fixture's ({wiz.smi})")
        self.prev = copy.deepcopy(self.fresh) if self.fresh is not None else {}
        steps = [self.record(f"fresh page ({gpus})")]
        if self.fresh is None:
            self.fresh = copy.deepcopy(self.prev)
            steps[0] = {"step": steps[0]["step"], "wizard": steps[0]["wizard"]}
        if adv:
            steps.append(await self.adv(True))
        if preset:
            steps.append(await self.pick(preset))
        if datasets:
            steps.append(await self.pick_datasets(datasets))
        if scan:
            steps.append(await self.scan(scan))
        return steps

    # ---- scenarios
    async def s_focus(self, focus: str) -> list:
        out = await self.page(adv=focus in ("body_focus", "body_only"))
        out.append(await self.act(f"focus {focus} (the set-up with it)", lambda: self.wizard().set_focus(focus)))
        return out

    async def s_goal(self, goal: str) -> list:
        out = await self.page()
        out.append(await self.goal(goal))
        out.append(await self.set_up())
        return out

    async def s_writes(self, goal: str) -> list:
        """The set-up's keys typed over first (OTHER), then the goal's set-up: what it writes whoever set it."""
        out = await self.page()
        out.append(await self.type_many("typed over the set-up's keys", OTHER))
        if goal != "character":
            out.append(await self.goal(goal))
        out.append(await self.set_up())
        return out

    async def s_writes_reset(self) -> list:
        """The set-up, the set-up's keys typed over (OTHER), then Reset: what Reset writes whoever set it."""
        out = await self.page()
        out.append(await self.set_up())
        w = self.rec.form.w  # (a switch the set-up already turned on is typed off instead)
        values = {k: (not v if isinstance(v, bool) and plain(w[k].value) == v else v) for k, v in OTHER.items()}
        out.append(await self.type_many("typed over the set-up's keys", values))
        out.append(await self.reset())
        return out

    async def s_reset(self) -> list:
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.type_many("hand edits", {
            "job_name": "my_run", "trigger_word": "zxq woman", "lora_rank": 64, "steps": 3000, "weight_decay": 0.05,
            "sample_every": 123, "batch_size": 2, "gradient_accumulation": 2, "caption_dropout": 0.1,
            "network_type": "lokr", "probe_every": 50}))
        out.append(await self.reset())
        return out

    async def s_kinds(self) -> list:
        out = await self.page(datasets=DATASETS)
        out.append(await self.kind(DATASETS[1], "person"))
        out.append(await self.kind(DATASETS[2], "thing"))
        out.append(await self.set_up())
        out.append(await self.goal("style"))
        out.append(await self.goal("character"))
        return out

    async def s_prompts(self, own: bool) -> list:
        out = await self.page()
        out.append(await self.set("trigger_word", "zxq woman"))
        if own:
            out.append(await self.set("sample_prompts", "my own prompt of zxq woman"))
        out.append(await self.set_up())
        out.append(await self.goal("style"))
        return out

    async def s_switch(self, to: str, typed: tuple | None, back: str = KREA, via: str | None = None,
                       same: bool = False) -> list:
        """The set-up on Krea 2, then `to` picked (and `via` after it), a value typed (typed=(key, value); same: another
        value, then the one the Wizard applied), then `back` picked."""
        out = await self.page(preset=KREA)
        out.append(await self.set_up())
        out.append(await self.pick(to))
        if via:
            out.append(await self.pick(via))
        if typed:
            key, value = typed
            if same:
                applied = self.wizard().model_auto_applied.get(key)
                out.append(await self.set(key, value))
                out.append(await self.set(key, applied))
            else:
                out.append(await self.set(key, value))
        out.append(await self.pick(back))
        return out

    async def s_load_between(self) -> list:
        out = await self.page(preset=KREA)
        out.append(await self.set_up())
        f = self.rec.form
        cfg = self.config(**{**{k: v for k, v in f.to_config().to_dict().items()
                                if k in ("model_path", "model_source", "model_arch", "datasets")},
                             "job_name": "loaded", "weight_decay": 0.02, "timestep_sampling": "content",
                             "learning_rate": 3e-4})
        out.append(await self.act("a config loaded (Krea 2, its own values)", lambda: f.from_config(cfg)))
        out.append(await self.pick(MOSS))
        out.append(await self.pick(KREA))
        return out

    async def s_use(self) -> list:
        out = await self.page()
        out.append(await self.set("trigger_word", "zxq woman"))
        out.append(await self.set_up())
        # (isolation's row is on the Extras page since stage 1b: counted here, clicked in isolation_row)
        out[-1]["use_rows"] = {k: len(self.use_buttons(k)) for k in ("isolation", "crop_augment", "steps")}
        out.append(await self.set("crop_augment", "none"))
        out.append(await self.use("crop_augment"))
        out.append(await self.set("steps", 5000))
        out.append(await self.use("steps"))
        return out

    async def s_apply_bar(self) -> list:
        out = await self.page(adv=True)
        out.append(await self.set_up())
        out[-1]["apply_bars"] = self.apply_bars()
        out.append(await self.type_many("hand edits on the Photos page", {
            "flip_augment": True, "enable_buckets": False, "crop_augment": "face", "resolutions": [0.5],
            "face_refs": "", "body_refs": ""}))
        out.append(await self.apply_bar("resolutions"))
        return out

    async def s_save_every(self) -> list:
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.type_many("steps and save every typed", {"steps": 6000, "save_every": 77}))
        out.append(await self.act("apply steps, then save every (refresh between)",
                                  lambda: self.wizard().apply(["steps", "save_every"])))
        out.append(await self.type_many("steps and save every typed again", {"steps": 6000, "save_every": 77}))
        out.append(await self.act("apply save every alone", lambda: self.wizard().apply(["save_every"])))
        return out

    async def s_extras(self, yes: bool) -> list:
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.type_many("two extras on", {"dora": True, "loss_type": "band"}))
        out.append(await self.act(f"extras {'Yes' if yes else 'No'}", lambda: self.wizard().extras_answer(yes)))
        return out

    async def s_late_scan(self, adv: bool) -> list:
        out = await self.page(scan=None, datasets=(), adv=adv)
        out.append(await self.set_up())
        out.append(await self.pick_datasets(DATASETS[:1]))
        out.append(await self.scan("small"))
        out.append(await self.scan("big"))
        return out

    async def s_late_gpus(self, preset: str | None) -> list:
        out = await self.page(preset=preset)
        out.append(await self.set_up())
        out.append(await self.gpus("one_8"))
        out.append(await self.gpus("two_16"))
        return out

    async def s_hardware(self, gpus: str, preset: str | None) -> list:
        out = await self.page(gpus=gpus, preset=preset)
        out.append(await self.set_up())
        return out

    async def s_identity_before(self) -> list:
        out = await self.page()
        out.append(await self.set("preset_toggle", True))
        out.append(await self.set("lora_rank", 24))
        out.append(await self.set_up())
        out.append(await self.reset())
        return out

    async def s_identity_other_goal(self, goal: str) -> list:
        out = await self.page()
        out.append(await self.set("preset_toggle", True))
        out.append(await self.goal(goal))
        out.append(await self.set_up())
        return out

    async def s_review_actions(self) -> list:
        out = await self.page()
        out.append(await self.set_up())
        for preset in (WAN14, LTX25, ZIMAGE):
            out.append(await self.pick(preset))
            out.append(await self.review_buttons(f"review rendered ({preset})"))
        return out

    # ---- stage 1b: the four faults the recording found, fixed
    async def s_kinds_hand(self) -> list:
        """Fault 1: bob's Kind set to thing by hand, alice's left on auto; character -> style -> character -> object
        -> character. alice follows the goal and gets auto back; bob's thing is never written over."""
        out = await self.page(datasets=DATASETS[:2])
        out.append(await self.kind(DATASETS[1], "thing"))
        out.append(await self.set_up())
        for goal in ("style", "character", "object", "character"):
            out.append(await self.goal(goal))
        return out

    async def s_kinds_changed(self) -> list:
        """Fault 1: a Kind the Wizard wrote, changed by hand afterwards (alice style -> person on the style goal), is
        the user's own: it stays on character and on object."""
        out = await self.page(datasets=DATASETS[:2])
        out.append(await self.set_up())
        out.append(await self.goal("style"))
        out.append(await self.kind(DATASETS[0], "person"))
        out.append(await self.goal("character"))
        out.append(await self.goal("object"))
        return out

    async def s_reset_moss_hand(self) -> list:
        """Fault 2: the set-up on Krea 2, MOSS-Image picked, a family key typed by hand, Reset, then Krea 2 picked:
        the plain value comes back, not the hand one Reset had replaced."""
        out = await self.page(preset=KREA)
        out.append(await self.set_up())
        out.append(await self.pick(MOSS))
        out.append(await self.set("weight_decay", 0.05))
        out.append(await self.reset())
        out.append(await self.pick(KREA))
        return out

    async def s_isolation_row(self) -> list:
        """Fault 3: the isolation suggestion's row on the Extras page, without a trigger word (off: nothing to
        isolate; the row reads as already matching) and with one (on, with Use), and its Use. The set-up never turns
        it on by itself."""
        out = await self.page()
        out.append(await self.set_up())
        out[-1]["use_rows"] = {"isolation": len(self.use_buttons("isolation"))}
        out.append(await self.set("trigger_word", "zxq woman"))
        out.append(await self.use("isolation"))
        out.append(await self.set("trigger_word", ""))
        return out

    def plain_config(self, **fields):
        """A config without the Identity preset, of the form's model and datasets (as load_between's)."""
        f = self.rec.form
        return self.config(**{**{k: v for k, v in f.to_config().to_dict().items()
                                 if k in ("model_path", "model_source", "model_arch", "datasets")},
                              "job_name": "loaded", **fields})

    async def s_focus_load(self) -> list:
        """Fault 4: face only picked, then a config without the Identity preset loaded: the starting focus (face
        focus); a config whose probes prompt for the face alone: face only; a plain one opened with an Undo
        (load_with_undo): face focus; its Undo (a roll-back, not a load): the face-only config's again."""
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.act("focus face_only", lambda: self.wizard().set_focus("face_only")))
        f = self.rec.form
        plain_cfg = self.plain_config(learning_rate=3e-4)
        out.append(await self.act("a config without the preset loaded", lambda: f.from_config(plain_cfg)))
        face_cfg = self.plain_config(probe_every=50, probe_face_prompt="headshot photo of zxq woman",
                                     probe_body_prompt="", face_refs=[], body_refs=[])
        out.append(await self.act("a config without the preset, face probes only, loaded",
                                  lambda: f.from_config(face_cfg)))
        held = {}
        out.append(await self.act("a config without the preset opened (with an Undo)",
                                  lambda: held.update(undo=f.load_with_undo(plain_cfg))))
        out.append(await self.act("its Undo", lambda: held["undo"]()))
        return out

    async def s_focus_kept(self) -> list:
        """Fault 4's other side: a focus picked by hand on a form without the Identity preset stays through refreshes
        (typing, a scan, new GPU rows)."""
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.set("preset_toggle", False))
        out.append(await self.act("focus face_only", lambda: self.wizard().set_focus("face_only")))
        out.append(await self.set("steps", 1234))
        out.append(await self.scan("big"))
        out.append(await self.gpus("two_16"))
        return out

    async def s_focus_preset_off(self) -> list:
        """Fault 4 and the Identity preset's switch: face only picked under the preset, then the switch off (it puts
        the settings from before the preset back in a load scope): the focus is read again for that form (the
        starting focus: the face-only settings are gone with the recipe)."""
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.act("focus face_only", lambda: self.wizard().set_focus("face_only")))
        out.append(await self.set("preset_toggle", False))
        return out

    async def s_dataset_trigger(self) -> list:
        """The prompts the app wrote name the run's subject, so they follow a trigger word set on a dataset as they
        follow the run's: given after the set-up, gone with the dataset, then the next dataset's. A prompt edited by hand
        stays as it is."""
        out = await self.page()
        out.append(await self.set_up())
        out.append(await self.trigger(DATASETS[0], "anna1"))
        out.append(await self.tick_alone(DATASETS[1]))
        out.append(await self.trigger(DATASETS[1], "bob7"))
        out.append(await self.set("probe_body_prompt", "full body photo of bob7 standing straight in a red coat"))
        out.append(await self.trigger(DATASETS[1], "bob8"))
        out.append(await self.set("trigger_word", "zxq woman"))
        return out

    def scenarios(self) -> dict:
        s = {f"focus_{f}": (lambda f=f: self.s_focus(f)) for f in FOCUSES}
        s.update({f"goal_{g}": (lambda g=g: self.s_goal(g)) for g in ("style", "object")})
        s.update({f"writes_{g}": (lambda g=g: self.s_writes(g)) for g in ("character", "style", "object")})
        s.update({
            "writes_reset": self.s_writes_reset, "reset_after_edits": self.s_reset, "goal_kinds": self.s_kinds,
            "prompts_suggested": lambda: self.s_prompts(False), "prompts_own": lambda: self.s_prompts(True),
            "switch_moss": lambda: self.s_switch(MOSS, None),
            "switch_moss_typed": lambda: self.s_switch(MOSS, ("weight_decay", 0.05)),
            "switch_ideogram4": lambda: self.s_switch(IDEO4, None),
            "switch_ideogram4_typed": lambda: self.s_switch(IDEO4, ("learning_rate", 3e-5)),
            "switch_ideogram46": lambda: self.s_switch(IDEO46, None),
            "switch_ideogram46_typed": lambda: self.s_switch(IDEO46, ("lora_rank", 24)),
            "switch_moss_to_ideogram4": lambda: self.s_switch(MOSS, None, via=IDEO4),
            "switch_moss_same_value_typed": lambda: self.s_switch(MOSS, ("weight_decay", 0.05), same=True),
            "switch_ideogram4_same_value_typed": lambda: self.s_switch(IDEO4, ("optimizer", "adamw"), same=True),
            "load_between": self.s_load_between,
            "use_single": self.s_use, "apply_recommended_advanced": self.s_apply_bar,
            "save_every_follows_steps": self.s_save_every,
            "extras_no": lambda: self.s_extras(False), "extras_yes": lambda: self.s_extras(True),
            "late_scan_basic": lambda: self.s_late_scan(False), "late_scan_advanced": lambda: self.s_late_scan(True),
            "late_gpus_moss": lambda: self.s_late_gpus(None), "late_gpus_krea": lambda: self.s_late_gpus(KREA),
            "hardware_one_8": lambda: self.s_hardware("one_8", None),
            "hardware_two_16": lambda: self.s_hardware("two_16", None),
            "hardware_two_16_krea": lambda: self.s_hardware("two_16", KREA),
            "hardware_one_24_krea": lambda: self.s_hardware("one_24", KREA),
            "identity_before_setup": self.s_identity_before,
            "identity_then_style": lambda: self.s_identity_other_goal("style"),
            "identity_then_object": lambda: self.s_identity_other_goal("object"),
            "review_actions": self.s_review_actions,
            # stage 1b
            "kinds_hand_thing": self.s_kinds_hand, "kinds_changed_by_hand": self.s_kinds_changed,
            "reset_moss_hand_value": self.s_reset_moss_hand, "isolation_row": self.s_isolation_row,
            "focus_after_load": self.s_focus_load, "focus_kept_without_preset": self.s_focus_kept,
            "focus_preset_off": self.s_focus_preset_off, "dataset_trigger": self.s_dataset_trigger})
        return s

    async def run(self) -> dict:
        import re

        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        out: dict = {"scenarios": {}}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
            rec.user = user
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            rec.app.on_exception(rec.on_exception)
            for name, fn in self.scenarios().items():
                if self.only and name not in self.only:
                    continue
                self.current = name
                out["scenarios"][name] = await fn()
        out["fresh"] = {k: self.fresh[k] for k in ("values", "recs", "rows", "datasets", "review") if k in self.fresh}
        out["failures"] = list(rec.failures)
        out["background"] = sorted(set(rec.background))
        text = json.dumps(out)
        leaked = [n for n in self.tmp_names if n in text] + (["\\\\"] if "\\\\" in text else [])
        if leaked:
            out["failures"].append(f"a machine path is in the recording: {leaked}")
        self.seconds = round(time.monotonic() - t0, 1)
        return out


def main(argv: list[str]) -> int:
    only = [a.split("=", 1)[1].split(",") for a in argv if a.startswith("--only=")]  # (a trial of some scenarios)
    argv = [a for a in argv if not a.startswith("--only=")]
    if len(argv) != 1 or (only and argv[0] == "--write"):
        print(__doc__.rsplit("\n\n", 1)[-1])
        return 2
    target = GOLDEN if argv[0] == "--write" else Path(argv[0]).resolve()
    guide = Guide()
    guide.only = set(only[0]) if only else set()
    try:
        result = asyncio.run(guide.run())
    finally:
        os.chdir(R.APP)
        for _ in range(20):  # (a lock file a page's worker thread still holds cannot go yet on Windows)
            shutil.rmtree(guide.tmp, ignore_errors=True)
            if not guide.tmp.exists():
                break
            time.sleep(0.25)
    target.write_text(R.dumps(result) + "\n", encoding="utf-8", newline="\n")
    steps = sum(len(s) for s in result["scenarios"].values())
    print(f"{len(result['scenarios'])} scenarios, {steps} steps, {guide.seconds} s; failures {len(result['failures'])}, "
          f"background {len(result['background'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
