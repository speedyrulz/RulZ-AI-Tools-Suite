"""The setup Wizard and a load on the real classic page (NiceGUI's user simulation), in a process of its own: stage 2b
B2's decision D1, "a load never lets the Wizard put its own values over the loaded ones". tests/test_wizard_loads.py
runs it and judges what it writes.

Each scenario starts on a fresh page with the Advanced switch on and, unless it says otherwise, the Wizard set up
(set_up_identity, a character). Per step it keeps: the values of the settings the Wizard puts in by itself for a family
(MODEL_WIZARD_AUTO's keys), the Wizard's family, model_auto_family, model_auto_applied, whether its stale mark is up,
to_config's model_arch, and whether its recommendation rows are current (each row against the recommendation worked
out afresh from to_config(), and its button against the form's value).

Scenarios:
- custom_identity / custom_plain: a Custom path that names no family, loaded with model type ideogram4 and values that
  differ from Ideogram 4's Wizard values (lora, adamw, 2e-4, reference timesteps, turbo auto, LoKr factor 8), with the
  Identity preset on / off; then (custom_identity) a reload (D5, B3: the page's saved state carries the Wizard's
  bookkeeping, so a reload applies nothing), (custom_plain) the Identity preset on and off.
- preset_on_moss: the Ideogram 4 preset's path loaded with the same values onto a MOSS page.
- own_setup: the Ideogram 4 preset picked, then the Wizard's own set-up, Reset and a goal change: each applies the
  family's values.
- undo_open: MOSS page, the Wizard set up; an Ideogram 4 config of a Custom path opened (as Open in Train does), then
  Undo (Form.roll_back with the type from before, as Open in Train's and Continue's put_back).
- failed_upload: MOSS page, the Wizard set up; a config upload whose from_config raises half-way (after the loop,
  where it sets the type), rolled back with Form.roll_back (the real upload handler: upload_* below).
- setup_then_pick: the Wizard set up on MOSS-Image, the Ideogram 4 model picked, then MOSS-Image back: the family
  values go on after the Train tab's model rules (the model source's listener never applies one).
- setup_then_typed_path: Custom, then Ideogram 4's path typed (a known older fault, recorded as it is).
- load_then_setup_identity / load_then_setup_plain: the Ideogram 4 preset's path loaded with the Identity preset on /
  off while the Wizard is not set up, then the Wizard's set-up.
- typed_load_then_setup: a Custom path that names no family loaded with model type ideogram4 (Identity preset off),
  the Wizard not set up, then its set-up.

Stage 2b B3 (the bookkeeping through a reload, "wizard_model_auto" in the page's saved state):
- pick_*, extra_*, typed_* (each _plain and _reload: the same steps without and with a reload in the middle): the
  set-up on MOSS-Image, then Ideogram 4 picked and MOSS-Image back / an extra switched on, then all switched off /
  weight decay typed, then Ideogram 4 picked.
- old_file, other_family, not_well_formed: the set-up, then the saved file's member removed (4.75.1's shape) or
  replaced by one that does not fit, and a reload.
- reset_then_setup: the set-up, the Train tab's Reset (its restore_page of the pristine state), the set-up again.
- lr_setup_reload: Ideogram 4 picked, the set-up, a reload (a known older fault on the learning rate box, pinned).
- upload_after_load / upload_fresh: the real upload handler with a file from_config fails on part-way (lora_rank
  "abc", hull_clip 7.0), after a load with hull_clip 3.0 / on a fresh page.
- failed_load: the Load button with the same file (no roll-back there: a known older fault, pinned).

The B3 fix round:
- upload_yaml_list / upload_not_yaml: the Wizard set up, then a file that is not a config (nothing changed).
- upload_set_up: the Wizard set up, then the failing config (the roll-back's known limit, pinned).
- upload_after_undo: a load, Open in Train and its Undo (the roll-back it makes: the Runs view is not reachable
  here), then the failing config.
- never_used: the style goal chosen without a set-up, then a reload.
- dropped_loaded_type / dropped_corner: the set-up, a load (a Custom path with a type; B2's pinned corner of a telling
  path and a neutral single-file name), the member removed from the saved file, a reload.
- setup_then_typed_path_refresh / _reload: setup_then_typed_path, then one Wizard refresh / a reload.
Reload steps also keep the member in the page's baseline (persist's, read when the page's timer is made), the writes
of the saved file between the build and the settled first refresh (and the keys they changed), and whether the
Wizard's family equals the noted one.

Per step also: "applies", the times follow_model_auto put a family's values in on this page (a counting wrapper on
the class, so a reloaded page's Wizard counts from 0), model_auto_prev, the extras that read as switched on, hull_clip
and whether nothing is loaded (_base None), the preview settings (turbo_mode, sample_steps, sample_cfg) and the
engine's turbo_none_by_family.

python wizard_loads.py <out.json>"""
import asyncio
import copy
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_model_rules as R  # noqa: E402

CUSTOM_PATH = "me/my-finetune"
IDEOGRAM_PATH = "ideogram-ai/ideogram-4-fp8"
LOADED = {"network_type": "lora", "optimizer": "adamw", "learning_rate": 2e-4, "timestep_sampling": "reference",
          "turbo_lora": "auto", "lokr_factor": 8}


def plain(v):
    return json.loads(json.dumps(v, default=str))


class Run:
    def __init__(self):
        self.rec = R.Recorder(R.setup_environment())
        import webui
        from rulztrainer.config import TrainConfig

        self.webui, self.TrainConfig = webui, TrainConfig
        self.keys = sorted({k for keys in webui.MODEL_WIZARD_AUTO.values() for k in keys})
        real = webui.Wizard.follow_model_auto
        if not getattr(real, "counted", False):  # on the class, so a reloaded page's new Wizard is counted too

            def counted(wiz):  # (counts the times it put a family's values in: model_auto_applied replaced by a filled one)
                was = wiz.model_auto_applied
                real(wiz)
                if wiz.model_auto_applied and wiz.model_auto_applied is not was:
                    wiz.applies_seen = getattr(wiz, "applies_seen", 0) + 1

            counted.counted = True
            webui.Wizard.follow_model_auto = counted
        # the page's writes of its saved state, and its baseline (persist's form_state["text"] when the page's timer
        # is made, right after restore_page): what persist compares with
        self.writes: list[str] = []
        self.current = ""
        self.build = {"mark": 0, "member": None}
        real_save, real_while = webui.save_form_state, webui.while_connected

        def save(text):
            self.writes.append(text)
            return real_save(text)

        def while_connected(callback):
            if getattr(callback, "__name__", "") == "persist":
                form_state = callback.__closure__[callback.__code__.co_freevars.index("form_state")].cell_contents
                self.build = {"mark": len(self.writes), "text": form_state["text"],
                              "member": json.loads(form_state["text"]).get("wizard_model_auto", "<absent>")}
            return real_while(callback)

        webui.save_form_state, webui.while_connected = save, while_connected

    def wizard(self):
        import inspect

        view = inspect.getclosurevars(self.rec.form.rules.explicit_arch_hook).nonlocals["model_view"]
        return next(listener.__self__ for listener in view.listeners
                    if type(getattr(listener, "__self__", None)).__name__ == "Wizard")

    def snap(self, label: str) -> dict:
        f, wiz, webui = self.rec.form, self.wizard(), self.webui
        out = {"step": label, "values": {k: plain(f.w[k].value) for k in self.keys},
               "family": wiz.family, "model_auto_family": wiz.model_auto_family,
               "model_auto_applied": plain(wiz.model_auto_applied), "model_auto_prev": plain(wiz.model_auto_prev),
               "stale": wiz.model_auto_stale(),
               "extras_on": [ex["key"] for ex in webui.EXPERIMENTS if wiz.experiment_on(ex)],
               "set_up": wiz.set_up, "in_load": f.in_load(), "applies": getattr(wiz, "applies_seen", 0),
               "preview": {k: plain(f.w[k].value) for k in ("turbo_mode", "sample_steps", "sample_cfg")},
               "turbo_none_by_family": bool(getattr(f.rules, "turbo_none_by_family", False)),
               # the live bookkeeping's values that do not read back _same after persist's JSON
               "json_unsafe": [f"{name}.{k}" for name, d in (("applied", wiz.model_auto_applied),
                                                             ("prev", wiz.model_auto_prev))
                               for k, v in d.items()
                               if not (webui._same(json.loads(json.dumps(v, default=str)), v)
                                       and webui._same(v, json.loads(json.dumps(v, default=str))))],
               "experiment_off": {ex["key"]: plain(wiz.experiment_off(ex)) for ex in webui.EXPERIMENTS},
               "goal": wiz.goal, "member_now": plain(wiz.model_auto_state()) if hasattr(wiz, "model_auto_state")
               else "<none>"}
        try:
            cfg = f.to_config()
        except Exception as e:  # noqa: BLE001
            out["cfg_error"] = f"{type(e).__name__}: {e}"
            return out
        out["model_arch"], out["arch_name"] = cfg.model_arch, cfg.arch_name()
        out["hull_clip"], out["base_none"] = cfg.hull_clip, f.__dict__.get("_base") is None
        fresh = webui.wizard_recommendations(cfg, wiz.goal, wiz.smi, wiz.data, wiz.focus)
        stale_rows = []
        for key, row, _icon, _label, btn in wiz.rec_rows:
            rec = fresh.get(key)
            if bool(row.visible) != (rec is not None):
                stale_rows.append(f"{key}: row {'shown' if row.visible else 'hidden'}")
            elif rec is not None and bool(btn.visible) == webui._same(f.w[key].value, rec[0]):
                stale_rows.append(f"{key}: button {'shown' if btn.visible else 'hidden'} for {plain(rec[0])}")
        out["rows_checked"], out["stale_rows"] = len(wiz.rec_rows), stale_rows
        return out

    async def page(self) -> None:
        await self.rec.new_page()
        wiz = self.wizard()
        with self.rec.client:
            wiz.adv_switch.value = True
        await self.rec.settle(set())

    async def call(self, label: str, fn) -> dict:
        with self.rec.client:
            fn()
        await self.rec.settle(set())
        await asyncio.sleep(0.6)  # (the Wizard's review runs 0.5 s later)
        await self.rec.settle(set())
        return self.snap(label)

    async def member_saved(self) -> None:
        """Until the saved file holds the Wizard's bookkeeping as it is now (Recorder.saved waits for the form and
        the engine's keys only)."""
        wiz = self.wizard()
        want = plain(wiz.model_auto_state()) if hasattr(wiz, "model_auto_state") else "<absent>"
        end, held = time.monotonic() + 5.0, None
        while time.monotonic() < end:
            await asyncio.sleep(0.05)
            try:
                held = json.loads(self.webui.FORM_FILE.read_text(encoding="utf-8")).get("wizard_model_auto", "<absent>")
                if held == want:
                    return
            except (OSError, ValueError):
                pass
        self.rec.failures.append(f"{self.current}: the saved file never held the Wizard's bookkeeping for the reload "
                                 f"(file {held}, page {want})")

    async def step(self, action: tuple, wait_saved: bool = True) -> dict:
        reload = action[0] == "reload"
        if reload and wait_saved:  # (not after edit_saved: the file is the edited one on purpose)
            await self.rec.saved()
            await self.member_saved()
        await self.rec.step(action)
        await asyncio.sleep(0.6)
        await self.rec.settle(set())
        if reload:  # the first refresh (the GPU look's) settled, and a few persist ticks after it
            await asyncio.sleep(1.2)
            await self.rec.settle(set())
        out = self.snap(R.describe(action))
        if reload:
            wiz = self.wizard()
            out["build_member"] = self.build["member"]
            out["writes_since_build"] = len(self.writes) - self.build["mark"]
            if out["writes_since_build"]:  # what the writes changed against the page's baseline (top-level keys, and
                was, now = json.loads(self.build["text"]), json.loads(self.writes[-1])  # the form's keys)
                out["write_diff"] = sorted(
                    [k for k in set(was) | set(now) if k != "form" and was.get(k) != now.get(k)]
                    + [f"form.{k}" for k in set(was.get("form") or {}) | set(now.get("form") or {})
                       if (was.get("form") or {}).get(k) != (now.get("form") or {}).get(k)])
            out["family_noted_is_wizards"] = wiz.family == wiz.model_auto_family
        return out

    def config(self, **fields):
        f = self.rec.form
        return self.TrainConfig(**{"device": f.w["device"].value, **fields})

    async def set_up(self) -> dict:
        return await self.call("the Wizard set up", lambda: self.wizard().set_up_identity())

    # ---- scenarios
    async def s_custom(self, identity: bool) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        cfg = self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", preset="identity" if identity else "",
                          **LOADED)
        out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        if identity:
            out.append(await self.step(("reload",)))  # (the known fault D5, recorded as it is)
        else:
            out.append(await self.step(("set", "preset_toggle", True)))
            out.append(await self.step(("set", "preset_toggle", False)))
        return out

    async def s_preset_on_moss(self) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        cfg = self.config(model_path=IDEOGRAM_PATH, model_arch="ideogram4", **LOADED)
        out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        return out

    async def s_own_setup(self) -> list:
        out = []
        await self.page()
        preset = next(k for k, v in self.webui.MODEL_PRESETS.items() if v == IDEOGRAM_PATH)
        out.append(await self.step(("set", "model_preset", preset)))
        out.append(await self.set_up())

        def typed_over():  # (the loaded-looking values put in by hand)
            for key, value in LOADED.items():
                if key != "turbo_lora":
                    self.rec.form.w[key].value = value

        out.append(await self.call("values typed over", typed_over))
        out.append(await self.call("Reset (the Wizard's)", lambda: self.wizard().reset()))
        out.append(await self.call("values typed over", typed_over))
        out.append(await self.call("the goal changed to a style", lambda: self.wizard().set_goal("style")))
        return out

    async def s_undo_open(self) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        f = self.rec.form
        held = {}
        opened = self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", job_name="opened", **LOADED)

        def open_it():  # (Open in Train's own steps: the snapshot, the base and the type from before, then the load)
            held["before"], held["base"], held["arch"] = f.snapshot(), f.__dict__.get("_base"), f.explicit_arch
            f.from_config(opened)

        out.append(await self.call("opened", open_it))
        out.append(await self.call("Undo", lambda: f.roll_back(held["before"], held["arch"], base=held["base"])))
        out[-1]["restored_values"] = all(plain(f.w[k].value) == plain(held["before"][k]) for k in self.keys)
        return out

    async def s_failed_upload(self) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        f = self.rec.form

        def upload():  # (the handler's steps, with from_config raising after its loop)
            before, before_arch = f.snapshot(), f.explicit_arch
            real = f.sync_video_data_preset

            def broken(*a, **k):
                raise ValueError("simulated: the form cannot take this config")

            f.sync_video_data_preset = broken
            try:
                f.from_config(self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", job_name="uploaded",
                                          **LOADED))
            except ValueError:
                f.sync_video_data_preset = real
                f.roll_back(before, before_arch)
                out.append({"step": "restored", "restored_values":
                            all(plain(f.w[k].value) == plain(before[k]) for k in self.keys)})
            finally:
                f.sync_video_data_preset = real

        out.append(await self.call("a failed upload, rolled back", upload))
        return out

    def preset(self, path: str) -> str:
        return next(k for k, v in self.webui.MODEL_PRESETS.items() if v == path)

    async def s_setup_then_pick(self) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.step(("set", "model_preset", self.preset(IDEOGRAM_PATH))))
        out.append(await self.step(("set", "model_preset", self.moss_preset())))
        return out

    def moss_preset(self) -> str:
        from rulztrainer.app import rules

        return next(p for p in self.webui.MODEL_PRESETS if rules.preset_arch(p) == "moss_image")

    async def s_setup_then_typed_path(self) -> list:
        from rulztrainer.app import rules

        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.step(("set", "model_preset", rules.CUSTOM)))
        out.append(await self.step(("set", "model_path", IDEOGRAM_PATH)))
        return out

    async def s_load_then_setup(self, identity: bool, path: str, arch: str) -> list:
        out = []
        await self.page()  # (the Wizard not set up)
        cfg = self.config(model_path=path, model_arch=arch, preset="identity" if identity else "", **LOADED)
        out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        out.append(await self.set_up())
        return out

    # ---- stage 2b B3: a reload keeps the Wizard's bookkeeping; the failed upload's roll-back
    def handler(self, name: str):
        """A page function by name: a button's click handler or the upload's handler (closures of build_page)."""
        for el in list(self.rec.client.elements.values()):
            found = list(getattr(el, "_upload_handlers", []))
            for listener in getattr(el, "_event_listeners", {}).values():  # (a button wraps its on_click in a lambda)
                h = getattr(listener, "handler", None)
                found += [h] + [c.cell_contents for c in (getattr(h, "__closure__", None) or ())]
            for h in found:
                if getattr(h, "__name__", "") == name:
                    return h
        raise LookupError(name)

    @staticmethod
    def cell(fn, name: str):
        return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents

    async def edit_saved(self, change) -> None:
        """The page's saved settings file as it is now, changed by `change(dict)` (the next reload restores it)."""
        await self.rec.saved()  # (the member itself is replaced or removed by `change`; a page restored from a member
        # that did not fit does not write it again: its baseline already holds the noted one)
        state = json.loads(self.webui.FORM_FILE.read_text(encoding="utf-8"))
        change(state)
        self.webui.FORM_FILE.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

    async def reload(self, wait_saved: bool = True) -> dict:
        return await self.step(("reload",), wait_saved=wait_saved)

    @staticmethod
    def drop_member(state) -> None:
        state.pop("wizard_model_auto", None)

    async def s_pick(self, reload: bool) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        if reload:
            out.append(await self.reload())
        out.append(await self.step(("set", "model_preset", self.preset(IDEOGRAM_PATH))))
        out.append(await self.step(("set", "model_preset", self.moss_preset())))
        return out

    async def s_extra(self, reload: bool) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.call("timestep_sampling extra on",
                                   lambda: setattr(self.rec.form.w["timestep_sampling"], "value", "logit_normal")))
        if reload:
            out.append(await self.reload())
        out.append(await self.call("extras off", lambda: self.wizard().extras_answer(False, quiet=True)))
        return out

    async def s_typed(self, reload: bool) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.call("weight_decay typed",
                                   lambda: setattr(self.rec.form.w["weight_decay"], "value", 0.05)))
        if reload:
            out.append(await self.reload())
        out.append(await self.step(("set", "model_preset", self.preset(IDEOGRAM_PATH))))
        return out

    async def s_saved_member(self, members: list) -> list:
        """The set-up on MOSS-Image, then per entry of members: the saved file's member replaced (DROP: removed, the
        4.75.1 shape) and a reload."""
        out = []
        await self.page()
        out.append(await self.set_up())
        for member in members:
            def change(state, member=member):
                if member == "DROP":
                    state.pop("wizard_model_auto", None)
                else:
                    state["wizard_model_auto"] = member

            await self.edit_saved(change)
            out.append(await self.reload(wait_saved=False))
            out[-1]["member"] = member
        return out

    async def s_reset_then_setup(self) -> list:
        out = []
        await self.page()
        out.append(await self.set_up())
        reset = self.handler("on_reset_form")
        restore_page, form_state = self.cell(reset, "restore_page"), self.cell(reset, "form_state")
        adv = self.cell(reset, "train_adv_switch")
        out.append(await self.call("Reset (the Train tab's, confirmed)",
                                   lambda: restore_page({**form_state["pristine"], "advanced": adv.value})))
        out.append(await self.set_up())
        return out

    async def s_lr_setup_reload(self) -> list:
        out = []
        await self.page()
        out.append(await self.step(("set", "model_preset", self.preset(IDEOGRAM_PATH))))
        out.append(await self.set_up())
        out.append(await self.reload())
        return out

    def bad_file(self) -> str:
        """A real config file the form cannot take (lora_rank text: from_config raises part-way, after it has put the
        file's settings without a field in place), with a setting without a field."""
        import yaml

        return yaml.safe_dump({"job_name": "bad_file", "lora_rank": "abc", "hull_clip": 7.0})

    async def upload(self, label: str, text: str | None = None, name: str = "bad.yaml") -> dict:
        upload = self.handler("on_upload_config")
        text = self.bad_file() if text is None else text
        f = self.rec.form
        base, loads, values = f.__dict__.get("_base"), getattr(f, "loads", 0), plain(f.snapshot())

        class File:
            async def read(self):
                return text.encode("utf-8")

        File.name = name

        class Event:
            file = File()

        with self.rec.client:
            await upload(Event())
        await self.rec.settle(set())
        await asyncio.sleep(0.6)
        await self.rec.settle(set())
        out = self.snap(label)
        out["status"] = self.cell(upload, "status_msg").text
        out["base_same_object"] = f.__dict__.get("_base") is base
        out["loads_added"] = getattr(f, "loads", 0) - loads
        out["form_unchanged"] = plain(f.snapshot()) == values
        return out

    async def s_upload_not_a_config(self, text: str, name: str) -> list:
        """The Wizard set up on MOSS-Image, then a file that is not a config picked by mistake (fix 3)."""
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.upload("a file that is not a config", text, name))
        return out

    async def s_upload_set_up(self) -> list:
        """The Wizard set up on MOSS-Image, then the failing config (lora_rank abc): from_config's roll-back (a known
        limit: the Wizard forgets its own values)."""
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.upload("a failed upload"))
        return out

    async def s_upload_after_undo(self) -> list:
        """A load (hull_clip 3.0), Open in Train of another config (hull_clip 9.0) and its Undo, then the failing
        upload: the settings without a field are the ones from before Open in Train. The real Undo (the Runs view's
        open_in_train with one run ticked, its card's Undo button) when the page lets the scenario reach it, else the
        roll-back Undo makes (put_back's call); "undo_via" says which."""
        out = []
        await self.page()
        f, webui = self.rec.form, self.webui
        earlier = self.config(job_name="earlier", hull_clip=3.0)
        out.append(await self.call("load", lambda: f.from_config(earlier)))
        opened = self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", job_name="opened", hull_clip=9.0)
        via = "simulated"
        try:
            open_in_train = self.handler("open_in_train")
            cell = open_in_train.__closure__[open_in_train.__code__.co_freevars.index("selected_runs")]
            real_selected, real_record = cell.cell_contents, webui.record_config
            run = {"id": "wizard-loads-run", "job": "opened", "label": "opened"}
            cell.cell_contents = lambda: [run]
            webui.record_config = lambda rec, runs: (opened.to_dict(), [])
            try:
                with self.rec.client:
                    open_in_train()
            finally:
                cell.cell_contents, webui.record_config = real_selected, real_record
            await self.rec.settle(set())
            out.append(self.snap("opened (Open in Train)"))
            undo = self.handler("undo")
            with self.rec.client:
                undo()
            via = "real"
        except Exception as e:  # noqa: BLE001 - reported in the output; the simulated Undo instead
            out.append({"step": "the real Open in Train / Undo could not be reached", "error": f"{type(e).__name__}: {e}"})
            before, base, arch = f.snapshot(), copy.deepcopy(f.__dict__.get("_base")), f.explicit_arch
            with self.rec.client:
                f.from_config(opened)
                f.roll_back(before, arch, base=base)
        await self.rec.settle(set())
        out.append(self.snap("Undo"))
        out[-1]["undo_via"] = via
        out.append(await self.upload("a failed upload"))
        return out

    async def s_never_used(self) -> list:
        """A page whose Wizard was never set up, the style goal chosen (only the choice), then a reload."""
        out = []
        await self.page()
        out.append(await self.call("the goal changed to a style", lambda: self.wizard().set_goal("style")))
        out.append(await self.reload())
        return out

    async def s_dropped_after(self, cfg_fields: dict) -> list:
        """The Wizard set up, a config loaded (rules.restore_page_state has real work on the reload), the member removed
        from the saved file, a reload (A2)."""
        out = []
        await self.page()
        out.append(await self.set_up())
        cfg = self.config(**cfg_fields)
        out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        await self.edit_saved(self.drop_member)
        out.append(await self.reload(wait_saved=False))
        return out

    async def s_typed_path_then(self, reload: bool) -> list:
        """A3: the set-up on MOSS-Image, Custom and Ideogram 4's path typed, then one ordinary refresh / a reload."""
        out = await self.s_setup_then_typed_path()
        if reload:
            out.append(await self.reload())
        else:
            out.append(await self.call("one refresh", lambda: self.wizard().refresh()))
        return out

    async def s_upload(self, loaded_before: bool) -> list:
        out = []
        await self.page()
        if loaded_before:
            cfg = self.config(job_name="earlier", hull_clip=3.0)
            out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        out.append(await self.upload("a failed upload"))
        return out

    async def s_failed_load(self) -> list:
        """The Load button with the same real file (no roll-back there: a known older fault, pinned)."""
        out = []
        await self.page()
        f = self.rec.form
        path = self.rec.tmp / "bad_load.yaml"
        path.write_text(self.bad_file(), encoding="utf-8")
        before = {k: plain(v) for k, v in f.snapshot().items()}
        loads = getattr(f, "loads", 0)
        load = self.handler("on_load")
        with self.rec.client:
            self.cell(load, "cfg_path").value = str(path)
        out.append(await self.call("a failed Load", load))
        now = {k: plain(v) for k, v in f.snapshot().items()}
        out[-1]["changed"] = sorted(k for k in now if now[k] != before.get(k))
        out[-1]["loads_added"] = getattr(f, "loads", 0) - loads
        out[-1]["base_hull_clip"] = getattr(f.__dict__.get("_base"), "hull_clip", None)
        out[-1]["lora_rank"] = plain(f.w["lora_rank"].value)
        out[-1]["status"] = self.cell(load, "status_msg").text
        return out

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        scenarios = {"custom_identity": lambda: self.s_custom(True), "custom_plain": lambda: self.s_custom(False),
                     "preset_on_moss": self.s_preset_on_moss, "own_setup": self.s_own_setup,
                     "undo_open": self.s_undo_open, "failed_upload": self.s_failed_upload,
                     "setup_then_pick": self.s_setup_then_pick, "setup_then_typed_path": self.s_setup_then_typed_path,
                     "load_then_setup_identity": lambda: self.s_load_then_setup(True, IDEOGRAM_PATH, "auto"),
                     "load_then_setup_plain": lambda: self.s_load_then_setup(False, IDEOGRAM_PATH, "auto"),
                     "typed_load_then_setup": lambda: self.s_load_then_setup(False, CUSTOM_PATH, "ideogram4"),
                     **{f"{name}_{'reload' if r else 'plain'}": (lambda fn=fn, r=r: fn(r))
                        for name, fn in (("pick", self.s_pick), ("extra", self.s_extra), ("typed", self.s_typed))
                        for r in (False, True)},
                     "old_file": lambda: self.s_saved_member(["DROP"]),
                     "other_family": lambda: self.s_saved_member([
                         {"family": "ideogram4", "applied": {"network_type": "lokr"}, "prev": {"network_type": "lora"}}]),
                     "not_well_formed": lambda: self.s_saved_member([
                         {"family": "moss_image", "applied": ["weight_decay"], "prev": {}},
                         {"family": "moss_image", "applied": {"optimizer": "adamw"}, "prev": {}}]),
                     "reset_then_setup": self.s_reset_then_setup, "lr_setup_reload": self.s_lr_setup_reload,
                     "upload_after_load": lambda: self.s_upload(True), "upload_fresh": lambda: self.s_upload(False),
                     "failed_load": self.s_failed_load,
                     "upload_yaml_list": lambda: self.s_upload_not_a_config("- a\n- b\n", "list.yaml"),
                     "upload_not_yaml": lambda: self.s_upload_not_a_config("{torn: [", "torn.yaml"),
                     "upload_set_up": self.s_upload_set_up, "upload_after_undo": self.s_upload_after_undo,
                     "never_used": self.s_never_used,
                     "dropped_loaded_type": lambda: self.s_dropped_after(dict(
                         model_path=CUSTOM_PATH, model_arch="ideogram4", preset="identity", **LOADED)),
                     "dropped_corner": lambda: self.s_dropped_after(dict(
                         model_path="D:/models/Z-Image", model_source="files", model_arch="zimage",
                         transformer_file="D:/models/my_model.safetensors")),
                     "setup_then_typed_path_refresh": lambda: self.s_typed_path_then(False),
                     "setup_then_typed_path_reload": lambda: self.s_typed_path_then(True)}
        out = {"scenarios": {}, "auto": {k: list(v) for k, v in self.webui.MODEL_WIZARD_AUTO.items()}}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
            rec.user = user
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            rec.app.on_exception(rec.on_exception)
            for name, fn in scenarios.items():
                self.current = name
                out["scenarios"][name] = await fn()
        out["failures"] = list(rec.failures)
        out["background"] = sorted(set(rec.background))
        out["seconds"] = round(time.monotonic() - t0, 1)
        return out


if __name__ == "__main__":
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
