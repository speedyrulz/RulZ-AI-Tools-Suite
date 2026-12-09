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
  Identity preset on / off; then (custom_identity) a reload (the known fault D5: a reload puts
  MODEL_WIZARD_AUTO[family] over the page's values; recorded as it is), (custom_plain) the Identity preset on and off.
- preset_on_moss: the Ideogram 4 preset's path loaded with the same values onto a MOSS page.
- own_setup: the Ideogram 4 preset picked, then the Wizard's own set-up, Reset and a goal change: each applies the
  family's values.
- undo_open: MOSS page, the Wizard set up; an Ideogram 4 config of a Custom path opened (as Open in Train does), then
  Undo (Form.roll_back with the type from before, as Open in Train's and Continue's put_back).
- failed_upload: MOSS page, the Wizard set up; a config upload whose from_config raises half-way (after the loop,
  where it sets the type), rolled back as the upload handler does (Form.roll_back, no _base).
- setup_then_pick: the Wizard set up on MOSS-Image, the Ideogram 4 model picked, then MOSS-Image back: the family
  values go on after the Train tab's model rules (the model source's listener never applies one).
- setup_then_typed_path: Custom, then Ideogram 4's path typed (a known older fault, recorded as it is).
- load_then_setup_identity / load_then_setup_plain: the Ideogram 4 preset's path loaded with the Identity preset on /
  off while the Wizard is not set up, then the Wizard's set-up.
- typed_load_then_setup: a Custom path that names no family loaded with model type ideogram4 (Identity preset off),
  the Wizard not set up, then its set-up.

Per step also: "applies", the times follow_model_auto put a family's values in on this page (a counting wrapper),
the preview settings (turbo_mode, sample_steps, sample_cfg) and the engine's turbo_none_by_family.

python wizard_loads.py <out.json>"""
import asyncio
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

    def wizard(self):
        import inspect

        view = inspect.getclosurevars(self.rec.form.rules.explicit_arch_hook).nonlocals["model_view"]
        return next(listener.__self__ for listener in view.listeners
                    if type(getattr(listener, "__self__", None)).__name__ == "Wizard")

    def snap(self, label: str) -> dict:
        f, wiz, webui = self.rec.form, self.wizard(), self.webui
        out = {"step": label, "values": {k: plain(f.w[k].value) for k in self.keys},
               "family": wiz.family, "model_auto_family": wiz.model_auto_family,
               "model_auto_applied": plain(wiz.model_auto_applied), "stale": wiz.model_auto_stale(),
               "set_up": wiz.set_up, "in_load": f.in_load(), "applies": getattr(wiz, "applies_seen", 0),
               "preview": {k: plain(f.w[k].value) for k in ("turbo_mode", "sample_steps", "sample_cfg")},
               "turbo_none_by_family": bool(getattr(f.rules, "turbo_none_by_family", False))}
        try:
            cfg = f.to_config()
        except Exception as e:  # noqa: BLE001
            out["cfg_error"] = f"{type(e).__name__}: {e}"
            return out
        out["model_arch"], out["arch_name"] = cfg.model_arch, cfg.arch_name()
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
        wiz.applies_seen = 0
        real = wiz.follow_model_auto

        def counted():  # (counts the times it put a family's values in: model_auto_applied replaced by a filled one)
            was = wiz.model_auto_applied
            real()
            if wiz.model_auto_applied and wiz.model_auto_applied is not was:
                wiz.applies_seen += 1

        wiz.follow_model_auto = counted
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

    async def step(self, action: tuple) -> dict:
        await self.rec.step(action)
        await asyncio.sleep(0.6)
        await self.rec.settle(set())
        return self.snap(R.describe(action))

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

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        scenarios = {"custom_identity": lambda: self.s_custom(True), "custom_plain": lambda: self.s_custom(False),
                     "preset_on_moss": self.s_preset_on_moss, "own_setup": self.s_own_setup,
                     "undo_open": self.s_undo_open, "failed_upload": self.s_failed_upload,
                     "setup_then_pick": self.s_setup_then_pick, "setup_then_typed_path": self.s_setup_then_typed_path,
                     "load_then_setup_identity": lambda: self.s_load_then_setup(True, IDEOGRAM_PATH, "auto"),
                     "load_then_setup_plain": lambda: self.s_load_then_setup(False, IDEOGRAM_PATH, "auto"),
                     "typed_load_then_setup": lambda: self.s_load_then_setup(False, CUSTOM_PATH, "ideogram4")}
        out = {"scenarios": {}, "auto": {k: list(v) for k, v in self.webui.MODEL_WIZARD_AUTO.items()}}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
            rec.user = user
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            rec.app.on_exception(rec.on_exception)
            for name, fn in scenarios.items():
                out["scenarios"][name] = await fn()
        out["failures"] = list(rec.failures)
        out["background"] = sorted(set(rec.background))
        out["seconds"] = round(time.monotonic() - t0, 1)
        return out


if __name__ == "__main__":
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
