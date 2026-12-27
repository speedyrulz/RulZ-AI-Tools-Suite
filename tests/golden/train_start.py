"""The classic page's Wizard review (its rows and banners) and the Train tab's race summary line on the real page
(NiceGUI's user simulation), in a process of its own: what they show before release 2 of phase 3, server stage 3b moved
the review's rows and the race summary's text into module-level functions the new UI's summary calls too (rule 1).
tests/test_train_summary_classic.py runs it and compares with the recording made on the code before the move.

Scenarios (each on a fresh page):
- review_default / review_identity / review_race / review_lora_alpha / review_finetune: the Wizard's review after
  render_review(), every label of its box in order (the banners, then the rows' labels and texts).
- race_<case>: the race summary line for: fewer than two rows, probes off, the default (drop the lowest), a relay, a
  relay where you pick, nobody dropped with patience, and steps below the race's own.

python train_start.py <out.json> [name,name]"""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_files as CF  # noqa: E402
import record_model_rules as R  # noqa: E402

plain = CF.plain
RACE_ROWS = [{"name": "a", "learning_rate": 1e-4}, {"name": "b", "learning_rate": 2e-4}, {"name": "c", "lora_rank": 32}]
REVIEW_CASES = {
    "default": {},
    "identity": {"preset_toggle": True},
    "race": {"race": True, "probe_every": 50, "race_configs": RACE_ROWS},
    "lora_alpha": {"lora_rank": 32, "lora_alpha": 8, "learning_rate": 0.0003},
    "finetune": {"finetune": True},
}
# the recording is older than the preview recipe: the review is compared on the classic one (set first, so the
# case's own settings act on its values)
REVIEW_CASES = {name: {"preview_recipe": "", **case} for name, case in REVIEW_CASES.items()}
RACE_CASES = {
    "one_row": {"race_configs": RACE_ROWS[:1], "probe_every": 50},
    "probes_off": {"race_configs": RACE_ROWS, "probe_every": 0},
    "drop_lowest": {"race_configs": RACE_ROWS, "probe_every": 50, "steps": 2000},
    "relay": {"race_configs": RACE_ROWS, "probe_every": 50, "steps": 1000, "race_follow": True},
    "relay_pick": {"race_configs": RACE_ROWS, "probe_every": 50, "steps": 1010, "race_follow": True,
                   "race_pick": True},
    "nobody_dropped": {"race_configs": RACE_ROWS, "probe_every": 50, "steps": 1000, "race_drop_lowest": False,
                       "race_patience_drop": True, "race_patience": 3, "race_patience_rising": True},
    "too_few_steps": {"race_configs": RACE_ROWS, "probe_every": 100, "steps": 300},
}


class Run(CF.Run):
    async def set_values(self, values: dict) -> None:
        f = self.rec.form
        with self.rec.client:
            for key, value in values.items():
                f.w[key].value = value
        await self.settle_past_cards()

    async def s_review(self, kind: str) -> list:
        await self.page()
        await self.set_values(REVIEW_CASES[kind])
        wiz = self.wizard()
        with self.rec.client:
            await wiz.render_review()
        from nicegui import ui

        labels = [el.text for el in wiz.review_box.descendants() if isinstance(el, ui.label)]
        return [{"step": f"review ({kind})", "labels": labels, "start_enabled": bool(wiz.start_btn.enabled)}]

    async def s_race(self, kind: str) -> list:
        await self.page()
        await self.set_values(RACE_CASES[kind])
        f = self.rec.form
        update = f.w["race_configs"].on_change
        with self.rec.client:
            update()
        return [{"step": f"race summary ({kind})", "text": self.cell(update, "race_summary").text}]

    async def run(self) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        rec = self.rec
        scenarios = {**{f"review_{k}": (lambda k=k: self.s_review(k)) for k in REVIEW_CASES},
                     **{f"race_{k}": (lambda k=k: self.s_race(k)) for k in RACE_CASES}}
        if self.only:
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
    R.APP  # (the recorder's app folder: imported for its environment)
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
