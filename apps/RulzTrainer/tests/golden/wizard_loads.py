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
- failed_load: the Load button with the same file (stage 2b B4: now rolled back).

The B3 fix round:
- upload_yaml_list / upload_not_yaml: the Wizard set up, then a file that is not a config (nothing changed).
- upload_set_up: the Wizard set up, then the failing config (the roll-back puts back the Wizard's record: repair 4).
- upload_after_undo: a load, Open in Train and its Undo (the roll-back it makes: the Runs view is not reachable
  here), then the failing config.
- never_used: the style goal chosen without a set-up, then a reload.
- dropped_loaded_type / dropped_corner: the set-up, a load (a Custom path with a type; B2's pinned corner of a telling
  path and a neutral single-file name), the member removed from the saved file, a reload.
- setup_then_typed_path_refresh / _reload: setup_then_typed_path, then one Wizard refresh / a reload.

Stage 2b B4 (the failing file now names Ideogram 4's path, so the model has changed before from_config fails):
- failed_load / failed_load_typed: the Wizard set up (failed_load_typed: after a load with hull_clip 3.0, and a file
  with a Custom path and model type ideogram4), then the Load button with the failing file: rolled back.
- load_missing / load_not_yaml: the Load button on a file that does not exist / is not YAML: nothing changed.
- continue_prep / continue_load: Continue on this PC (its look-ups stubbed) with a record config_from_dict refuses /
  a config from_config fails on.
- open_job_name / open_network / open_load: the History tab's Open in Train with a made-up run (a vast.ai
  run's record with a job name that is a path / a network path in its settings; a config from_config fails on).
The failed loads keep the page's whole saved state before and after (page_state_diff), to_config(), the loaded config
object, Form.loads, and per Form.roll_back call the model the form held when it was called.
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
                self.page_state = self.cell(callback, "page_state")  # (the page's own page_state())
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
        # an earlier scenario's card timer (30 s) belongs to a page left behind: stopped, so the new page's
        # Recorder.settle(set()) does not wait for it
        for t in self.card_timers():
            t.cancel()
        await self.rec.new_page()
        wiz = self.wizard()
        with self.rec.client:
            wiz.adv_switch.value = True
        await self.rec.settle(self.card_timers())  # (an earlier page's card timer may still run)

    async def call(self, label: str, fn) -> dict:
        with self.rec.client:
            fn()
        # (a card's 30-second dismiss timer, Continue's and Open in Train's, is not waited for)
        await self.settle_past_cards()
        await asyncio.sleep(0.5)  # (the Wizard's review runs 0.5 s later)
        await self.settle_past_cards()
        return self.snap(label)

    def card_timers(self) -> set:
        return {t for t in self.rec.tasks.running_tasks if "dismiss" in t.get_name()}

    async def settle_past_cards(self) -> None:
        """Recorder.settle, not waiting for a card's dismiss timer: its task can start after any given moment, so the
        timers are taken anew each round (until nothing else runs, 10 s at most)."""
        end = time.monotonic() + 10.0
        while True:
            timers = self.card_timers()
            if not [t for t in self.rec.tasks.running_tasks if t not in timers and not t.done()
                    and not t.get_name().startswith(R.LOOPS)
                    and not getattr(t.get_coro(), "__qualname__", "").endswith("_run_in_loop")]:
                break
            if time.monotonic() > end:
                break  # (Recorder.settle below names what still runs)
            await asyncio.sleep(0.02)
        await self.rec.settle(self.card_timers())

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
        if reload:  # (the same for a card on the page the reload leaves)
            for t in self.card_timers():
                t.cancel()
        await self.rec.step(action)
        await asyncio.sleep(0.6)
        await self.rec.settle(self.card_timers())
        if reload:  # the first refresh (the GPU look's) settled, and a few persist ticks after it
            await asyncio.sleep(1.2)
            await self.rec.settle(self.card_timers())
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

    async def s_undo_open(self, no_config: bool = False) -> list:
        """The set-up, Open in Train's load and its Undo; no_config: first a text field the form cannot give a config
        with (finetune_extract_ranks "x": to_config raises at the snapshot and after the roll-back), and after the
        Undo the field put right (repair 4's case where the record cannot be checked against the form's family)."""
        out = []
        await self.page()
        out.append(await self.set_up())
        f = self.rec.form
        held = {}
        if no_config:  # (the page's state cannot be read without a config: the one from before the field changed)
            held["page_set_up"], held["field"] = plain(self.page_state()), f.w["finetune_extract_ranks"].value
            out.append(await self.call("no config", lambda: setattr(f.w["finetune_extract_ranks"], "value", "x")))
            try:
                f.to_config()
                out[-1]["to_config_raises"] = False
            except Exception:  # noqa: BLE001 - what the scenario needs
                out[-1]["to_config_raises"] = True
        opened = self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", job_name="opened", **LOADED)

        def open_it():  # (Open in Train's own load: Form.load_with_undo, whose return is its Undo)
            held["before"], held["member"] = f.snapshot(), plain(self.wizard().model_auto_state())
            held["page"] = None if no_config else plain(self.page_state())
            held["undo"] = f.load_with_undo(opened)

        out.append(await self.call("opened", open_it))
        out.append(await self.call("Undo", lambda: held["undo"]()))
        out[-1]["restored_values"] = all(plain(f.w[k].value) == plain(held["before"][k]) for k in self.keys)
        out[-1]["member_before"] = held["member"]
        if not no_config:
            out[-1]["page_state_diff"] = self.page_diff(held["page"], plain(self.page_state()))
            return out
        # (then one refresh: that field is not one the Wizard follows, so its rows wait for the next refresh anyway)
        out.append(await self.call("the field put right", lambda: (
            setattr(f.w["finetune_extract_ranks"], "value", held["field"]), self.wizard().refresh())))
        out[-1]["page_state_diff"] = self.page_diff(held["page_set_up"], plain(self.page_state()))
        return out

    def decided_now(self, held) -> dict:
        """What restore_model_auto decides for the Wizard as it is now with `held` (B3's three cases, read from the
        page's own model_auto_fits and family_of): the record a roll-back must end with when the form gives a
        config."""
        wiz = self.wizard()
        if not wiz.set_up:
            return {"family": "", "applied": {}, "prev": {}}
        family = wiz.family_of(self.rec.form.to_config())
        if wiz.model_auto_fits(held, family):
            return plain(held)
        return {"family": family, "applied": {}, "prev": {}}

    async def s_delayed_undo(self, set_up_first: bool, between: str) -> list:
        """B4 fix 2, the matrix's delayed Undo on the real page: (the set-up,) Open in Train's load (load_with_undo,
        whose return is its Undo), then the Wizard's set-up / the Train tab's Reset / the Wizard's Reset, then the
        Undo; then one refresh and a wait of several persist ticks (writes counted from the Undo's end)."""
        out = []
        await self.page()
        if set_up_first:
            out.append(await self.set_up())
        f, held = self.rec.form, {}
        opened = self.config(model_path=CUSTOM_PATH, model_arch="ideogram4", job_name="opened", **LOADED)

        def open_it():
            held["before"], held["member"] = plain(f.snapshot()), plain(self.wizard().model_auto_state())
            held["undo"] = f.load_with_undo(opened)

        out.append(await self.call("opened", open_it))
        if between == "wizard_setup":
            out.append(await self.set_up())
        elif between == "wizard_reset":
            out.append(await self.call("Reset (the Wizard's)", lambda: self.wizard().reset()))
        elif between == "train_reset":
            reset = self.handler("on_reset_form")
            restore_page, form_state = self.cell(reset, "restore_page"), self.cell(reset, "form_state")
            adv = self.cell(reset, "train_adv_switch")
            out.append(await self.call("Reset (the Train tab's, confirmed)",
                                       lambda: restore_page({**form_state["pristine"], "advanced": adv.value})))
        out.append(await self.call("Undo", lambda: held["undo"]()))
        undo = out[-1]
        now = plain(f.snapshot())
        undo["form_diff"] = sorted(k for k in set(now) | set(held["before"])
                                   if k != "wizard_cfg_path" and now.get(k) != held["before"].get(k))
        undo["member_before"], undo["decided_now"] = held["member"], self.decided_now(held["member"])
        undo["record"] = {"family": undo["model_auto_family"], "applied": undo["model_auto_applied"],
                          "prev": undo["model_auto_prev"]}
        await asyncio.sleep(1.0)  # (persist's 0.4 s ticks write what the Undo changed)
        mark = len(self.writes)
        out.append(await self.call("one refresh", lambda: self.wizard().refresh()))
        await asyncio.sleep(1.0)
        out[-1]["writes_after_undo"] = len(self.writes) - mark
        return out

    async def s_keeper_no_config(self, other_model: bool) -> list:
        """B4 fix 3: the Wizard's keeper itself (put_back_model_auto) on a form that gives no config (finetune_extract_
        ranks "x"): with the model-selecting values the kept ones the kept record is current again; with another model
        picked since take() (Ideogram 4 for MOSS-Image) it is not taken and the stale mark stays."""
        out = []
        await self.page()
        out.append(await self.set_up())
        f, held = self.rec.form, {}
        held["field"] = f.w["finetune_extract_ranks"].value
        held["kept"] = self.wizard().take_model_auto()
        if other_model:
            out.append(await self.step(("set", "model_preset", self.preset(IDEOGRAM_PATH))))
            out[-1]["step"] = "model picked"
        out.append(await self.call("no config", lambda: setattr(f.w["finetune_extract_ranks"], "value", "x")))
        out.append(await self.call("Undo", lambda: self.wizard().put_back_model_auto(held["kept"])))
        out[-1]["kept"] = plain(held["kept"][0])
        out.append(await self.call("the field put right", lambda: (
            setattr(f.w["finetune_extract_ranks"], "value", held["field"]), self.wizard().refresh())))
        return out

    @staticmethod
    def page_diff(was: dict, page: dict) -> list:
        """The keys of the page's saved state that differ (the form's one by one, as form.<key>)."""
        return sorted([k for k in set(was) | set(page) if k != "form" and was.get(k) != page.get(k)]
                      + [f"form.{k}" for k in set(was["form"]) | set(page["form"])
                         if was["form"].get(k) != page["form"].get(k)])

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

    def bad_file(self, **fields) -> str:
        """A real config file the form cannot take (lora_rank text: from_config raises part-way, after it has put the
        file's settings without a field in place and the model with them), with a setting without a field and another
        model family (Ideogram 4's path unless fields say otherwise)."""
        import yaml

        return yaml.safe_dump({"job_name": "bad_file", "model_path": IDEOGRAM_PATH, "lora_rank": "abc",
                               "hull_clip": 7.0, **fields})

    def before_load(self) -> dict:
        """What a failed load must leave as it was: the page's whole saved state, to_config(), the loaded config and
        Form.loads; and a watch on Form.roll_back that keeps the model the form held when it was called (the failed
        load had changed it by then)."""
        f = self.rec.form
        held = {"page": plain(self.page_state()), "cfg": plain(f.to_config().to_dict()),
                "base": f.__dict__.get("_base"), "loads": getattr(f, "loads", 0), "roll_backs": []}
        real = f.roll_back

        def watched(*a, **k):
            held["roll_backs"].append({"model_path": f.w["model_path"].value,
                                       "explicit_arch": plain(f.explicit_arch)})
            return real(*a, **k)

        f.roll_back = watched
        held["unwatch"] = lambda: f.__dict__.pop("roll_back", None)
        return held

    def after_load(self, held: dict, out: dict) -> dict:
        """The comparison with before_load's: the keys of the page's saved state that differ, and the rest."""
        held["unwatch"]()
        f = self.rec.form
        page = plain(self.page_state())
        was = held["page"]
        out["page_state_diff"] = sorted(
            [k for k in set(was) | set(page) if k != "form" and was.get(k) != page.get(k)]
            + [f"form.{k}" for k in set(was["form"]) | set(page["form"]) if was["form"].get(k) != page["form"].get(k)])
        try:
            out["cfg_same"] = plain(f.to_config().to_dict()) == held["cfg"]
        except Exception as e:  # noqa: BLE001
            out["cfg_same"] = f"{type(e).__name__}: {e}"
        out["base_same_object"] = f.__dict__.get("_base") is held["base"]
        out["loads_added"] = getattr(f, "loads", 0) - held["loads"]
        out["roll_backs"] = held["roll_backs"]
        return out

    async def upload(self, label: str, text: str | None = None, name: str = "bad.yaml") -> dict:
        upload = self.handler("on_upload_config")
        text = self.bad_file() if text is None else text
        f = self.rec.form
        held = self.before_load()
        base, loads, values = f.__dict__.get("_base"), getattr(f, "loads", 0), plain(f.snapshot())

        class File:
            async def read(self):
                return text.encode("utf-8")

        File.name = name

        class Event:
            file = File()

        with self.rec.client:
            await upload(Event())
        await self.settle_past_cards()
        await asyncio.sleep(0.5)
        await self.settle_past_cards()
        out = self.snap(label)
        out["status"] = self.cell(upload, "status_msg").text
        out["base_same_object"] = f.__dict__.get("_base") is base
        out["loads_added"] = getattr(f, "loads", 0) - loads
        out["form_unchanged"] = plain(f.snapshot()) == values
        return self.after_load(held, out)

    async def s_upload_not_a_config(self, text: str, name: str) -> list:
        """The Wizard set up on MOSS-Image, then a file that is not a config picked by mistake (fix 3)."""
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.upload("a file that is not a config", text, name))
        return out

    async def s_upload_set_up(self) -> list:
        """The Wizard set up on MOSS-Image, then the failing config (lora_rank abc): from_config's roll-back (a known
        limit until B4's repair 4: the Wizard forgot its own values; now its record is put back)."""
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
            open_in_train = self.open_in_train_handler()[0]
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
            await self.settle_past_cards()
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
        await self.settle_past_cards()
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

    async def load_button(self, label: str, path: Path, text: str | None) -> dict:
        """The Load button (the page's on_load) on `path`, written with `text` first (None: no file there)."""
        f = self.rec.form
        if text is not None:
            path.write_text(text, encoding="utf-8")
        data = path.read_bytes() if path.exists() else None
        load = self.handler("on_load")
        with self.rec.client:
            self.cell(load, "cfg_path").value = str(path)
        before = {k: plain(v) for k, v in f.snapshot().items()}  # (with the path typed)
        held = self.before_load()
        out = await self.call(label, load)
        now = {k: plain(v) for k, v in f.snapshot().items()}
        out["changed"] = sorted(k for k in now if now[k] != before.get(k))
        out["base_hull_clip"] = getattr(f.__dict__.get("_base"), "hull_clip", None)
        out["status"] = self.cell(load, "status_msg").text
        out["file_same"] = (path.read_bytes() if path.exists() else None) == data
        return self.after_load(held, out)

    async def s_failed_load(self, earlier: bool, **fields) -> list:
        """The Wizard set up (after a load with hull_clip 3.0 when earlier), then the Load button with a real file the
        form cannot take (bad_file(**fields): another model family, lora_rank abc, hull_clip 7.0): rolled back."""
        out = []
        await self.page()
        out.append(await self.set_up())
        if earlier:
            cfg = self.config(job_name="earlier", hull_clip=3.0)
            out.append(await self.call("load", lambda: self.rec.form.from_config(cfg)))
        out.append(await self.load_button("a failed Load", self.rec.tmp / "bad_load.yaml", self.bad_file(**fields)))
        return out

    async def s_load_not_a_config(self, text: str | None, name: str) -> list:
        """The Wizard set up, then the Load button on a file that does not exist (text None) or is not YAML."""
        out = []
        await self.page()
        out.append(await self.set_up())
        out.append(await self.load_button("a file that is not a config", self.rec.tmp / name, text))
        return out

    # ---- stage 2b B4 repair 3: Continue and Open in Train roll back only a load that failed
    def watch_roll_back(self) -> dict:
        f = self.rec.form
        held = {"page": plain(self.page_state()), "loads": getattr(f, "loads", 0), "roll_backs": 0}
        real = f.roll_back

        def watched(*a, **k):
            held["roll_backs"] += 1
            return real(*a, **k)

        f.roll_back = watched
        return held

    def end_watch(self, held: dict, out: dict) -> dict:
        f = self.rec.form
        f.__dict__.pop("roll_back", None)
        page, was = plain(self.page_state()), held["page"]
        out["page_state_diff"] = sorted(
            [k for k in set(was) | set(page) if k != "form" and was.get(k) != page.get(k)]
            + [f"form.{k}" for k in set(was["form"]) | set(page["form"]) if was["form"].get(k) != page["form"].get(k)])
        out["roll_backs"], out["loads_added"] = held["roll_backs"], getattr(f, "loads", 0) - held["loads"]
        out["notices"] = [m for m in self.rec.notices.messages if m.startswith("Could not open the settings")]
        return out

    async def s_continue(self, kind: str) -> list:
        """Continue on this PC (continue_on_this_pc, the module function the History tab and the Monitor call) with
        its look-ups of the pulled state stubbed: kind "prep", a record config_from_dict refuses (not a mapping: the
        form is never touched); "load", a config from_config fails on (bad_file's: rolled back once); "undo", an
        Ideogram 4 config that loads, then the Undo button of the card it opens."""
        import yaml

        out = []
        await self.page()
        out.append(await self.set_up())
        webui = self.webui
        data = (["not", "a", "config"] if kind == "prep" else yaml.safe_load(self.bad_file()) if kind == "load" else
                {"job_name": "continued", "model_path": IDEOGRAM_PATH, **{k: v for k, v in LOADED.items()}})
        known = set(self.rec.client.elements)
        stubs = {"_newest_pulled": lambda record: {"path": str(self.rec.tmp)},
                 "_pulled_state_complete": lambda record: True, "send_entry_for_job": lambda job: None,
                 "continue_pc_config": lambda record, send: data, "continue_pc_network_paths": lambda record, send: []}
        real = {k: getattr(webui, k) for k in stubs}
        self.rec.notices.messages.clear()
        held = self.watch_roll_back()
        try:
            for k, v in stubs.items():
                setattr(webui, k, v)
            out.append(await self.call("Continue" if kind == "undo" else f"Continue ({kind} fails)",
                                       lambda: webui.continue_on_this_pc(
                {"job": "bad_file"}, self.rec.form, lambda _: None)))
        finally:
            for k, v in real.items():
                setattr(webui, k, v)
        if kind == "undo":  # (the Undo button of the card Continue opened: the elements it made)
            undo = next(h for el_id, el in list(self.rec.client.elements.items()) if el_id not in known
                        for listener in getattr(el, "_event_listeners", {}).values()
                        for h in [getattr(listener, "handler", None)]
                        + [c.cell_contents for c in (getattr(getattr(listener, "handler", None), "__closure__", None)
                                                     or ())]
                        if getattr(h, "__name__", "") == "undo")
            out.append(await self.call("Continue's Undo", undo))
        self.end_watch(held, out[-1])
        return out

    def open_in_train_handler(self):
        """The History tab's open_in_train: the page's own when it can be found, else one from build_history_tab
        built on this page for the form (the same function); (handler, via)."""
        def deep(name, elements):
            """handler()'s search, through the closures of the closures too (and partials), three levels down."""
            def walk(fn, depth):
                if fn is None or depth > 3:
                    return None
                if getattr(fn, "__name__", "") == name:
                    return fn
                inner = [getattr(fn, "func", None)] + list(getattr(fn, "args", ()) or ())
                inner += [c.cell_contents for c in (getattr(fn, "__closure__", None) or ())
                          if callable(getattr(c, "cell_contents", None))]
                for g in inner:
                    if callable(g):
                        found = walk(g, depth + 1)
                        if found is not None:
                            return found
                return None

            for el in elements:
                for listener in getattr(el, "_event_listeners", {}).values():
                    found = walk(getattr(listener, "handler", None), 0)
                    if found is not None:
                        return found
            raise LookupError(name)

        try:
            return deep("open_in_train", list(self.rec.client.elements.values())), "page"
        except LookupError:
            from nicegui import ui

            known = set(self.rec.client.elements)
            with self.rec.client, ui.element("div"):
                self.webui.build_history_tab([], self.rec.form, goto=lambda _: None)
            return deep("open_in_train", [el for k, el in self.rec.client.elements.items() if k not in known]), "built"

    async def s_open_in_train(self, kind: str) -> list:
        """Open in Train with one made-up run ticked (selected_runs and record_config stubbed, as upload_after_undo):
        kind "job_name", a vast.ai run's record whose job name is a path (checked_job_name refuses it); "network", one
        whose settings name a network path; "load", a config from_config fails on (bad_file's)."""
        import yaml

        out = []
        await self.page()
        out.append(await self.set_up())
        webui = self.webui
        data = yaml.safe_load(self.bad_file()) if kind == "load" else \
            {"job_name": "a/b" if kind == "job_name" else "fine", "model_path": IDEOGRAM_PATH,
             **({"datasets": [{"path": "\\\\host\\share\\photos"}]} if kind == "network" else {})}
        run = {"id": "wizard-loads-run", "job": "made_up", "label": "made up",
               **({"source": {"kind": "vast"}} if kind != "load" else {})}
        open_in_train, via = self.open_in_train_handler()
        cell = open_in_train.__closure__[open_in_train.__code__.co_freevars.index("selected_runs")]
        real_selected, real_record = cell.cell_contents, webui.record_config
        self.rec.notices.messages.clear()
        held = self.watch_roll_back()
        cell.cell_contents = lambda: [run]
        webui.record_config = lambda rec, runs: (data, [])
        try:
            out.append(await self.call(f"Open in Train ({kind} fails)", open_in_train))
        finally:
            cell.cell_contents, webui.record_config = real_selected, real_record
        self.end_watch(held, out[-1])
        out[-1]["via"] = via
        return out

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        scenarios = {"custom_identity": lambda: self.s_custom(True), "custom_plain": lambda: self.s_custom(False),
                     "preset_on_moss": self.s_preset_on_moss, "own_setup": self.s_own_setup,
                     "undo_open": self.s_undo_open, "undo_open_no_config": lambda: self.s_undo_open(True),
                     # (B4 fixes 2 and 3)
                     "delayed_undo_setup": lambda: self.s_delayed_undo(False, "wizard_setup"),
                     "delayed_undo_train_reset": lambda: self.s_delayed_undo(True, "train_reset"),
                     "delayed_undo_wizard_reset": lambda: self.s_delayed_undo(True, "wizard_reset"),
                     "keeper_no_config_same": lambda: self.s_keeper_no_config(False),
                     "keeper_no_config_other": lambda: self.s_keeper_no_config(True),
                     "failed_upload": self.s_failed_upload,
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
                     "failed_load": lambda: self.s_failed_load(False),
                     "failed_load_typed": lambda: self.s_failed_load(True, model_path=CUSTOM_PATH,
                                                                     model_arch="ideogram4"),
                     "load_missing": lambda: self.s_load_not_a_config(None, "missing.yaml"),
                     "load_not_yaml": lambda: self.s_load_not_a_config("{torn: [", "torn_load.yaml"),
                     **{f"continue_{k}": (lambda k=k: self.s_continue(k)) for k in ("prep", "load", "undo")},
                     **{f"open_{k}": (lambda k=k: self.s_open_in_train(k)) for k in ("job_name", "network", "load")},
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
