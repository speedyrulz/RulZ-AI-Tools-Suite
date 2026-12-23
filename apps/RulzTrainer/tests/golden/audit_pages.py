"""Three flows of the real classic page that lost or mixed up what they showed (NiceGUI's user simulation, in a process
of its own): tests/test_audit_webui_pages.py runs it and judges what it writes.

Scenarios (each on a fresh page):
- race_ten: a config with ten racers loaded, then the Wizard's last page opened.
- race_again: the Wizard's Extras page opened, then a race config loaded, then the Extras page opened again.
- race_unread: a race row typed on the Train tab that cannot be read, then the Wizard's last page opened again.
- datasets: a second dataset opened on the Dataset tab while the first one's (slow) listing still runs.
- monitor: the Monitor's sections when another run takes the place of one that failed.

python audit_pages.py <out.json> [scenario,...]"""
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_files as C  # noqa: E402

SCENARIOS = ("race_ten", "race_again", "race_unread", "datasets", "monitor")


class Run(C.Run):
    async def visit(self, wiz, name: str) -> None:
        for step in ("start", name):
            with self.rec.client:
                wiz.move_to(step)
            await self.settle_past_cards()

    async def s_race(self, racers: int, visit_first: str | None, page: str) -> list:
        await self.page()
        wiz = self.wizard()
        if visit_first:
            await self.visit(wiz, visit_first)
        rows = "".join(f"- {{name: c{i}, learning_rate: {i + 2}.0e-06}}\n" for i in range(racers))
        await self.load("Load", self.rec.tmp / "race.yaml",
                        "job_name: r\nrace: true\nprobe_every: 100\nsteps: 1000\nrace_configs:\n" + rows)
        loaded = list(self.rec.form.w["race_configs"].value)
        await self.visit(wiz, page)
        return [{"loaded": loaded, "after": list(self.rec.form.w["race_configs"].value)}]

    async def s_race_unread(self) -> list:
        await self.s_race(3, "review", "review")
        wiz, form = self.wizard(), self.rec.form
        with self.rec.client:
            form.w["race_configs"].rows[0][2].value = "learning_rate"
        shown = []
        for step in ("start", "review", "extras"):
            wiz.review_box.clear()
            with self.rec.client:
                await wiz.on_step(SimpleNamespace(value=step))
            shown.append([e.text for e in wiz.review_box.descendants() if hasattr(e, "text")])
        return [{"review": shown[1]}]

    async def s_datasets(self) -> list:
        from nicegui import ui
        from PIL import Image

        webui, tmp = self.webui, self.rec.tmp
        await self.page()
        for name in ("slow", "quick"):
            (tmp / name).mkdir()
            for i in range(2):
                Image.new("RGB", (64, 64)).save(tmp / name / f"{name}{i}.png")
        open_dataset = self.cell(self.handler("add_folder"), "open_dataset")
        state = self.cell(open_dataset, "state")
        real = webui.list_dataset_images

        def slow(folder, *a, **k):
            found = real(folder, *a, **k)
            if Path(folder) == tmp / "slow":
                time.sleep(1.0)
            return found

        async def open_it(name):
            with self.rec.client:
                await open_dataset(str(tmp / name))

        webui.list_dataset_images = slow
        try:
            first = asyncio.create_task(open_it("slow"))
            while not state["busy"]:
                await asyncio.sleep(0.02)
            await asyncio.gather(first, open_it("quick"))
        finally:
            webui.list_dataset_images = real
        return [{"open": Path(state["open"]).name, "images": [p.name for p in state["images"]],
                 "shown": [e.text for e in self.rec.client.elements.values()
                           if isinstance(e, ui.label) and e.text.endswith(".png")]}]

    async def s_monitor(self) -> list:
        from nicegui import ui

        await self.page()
        poll = next(c for el in self.rec.client.elements.values() if isinstance(el, ui.timer)
                    for c in [x.cell_contents for x in (getattr(el.callback, "__closure__", None) or ())]
                    if getattr(c, "__name__", "") == "poll")
        tmp, out = self.rec.tmp, []
        with self.rec.client:  # (the charts are drawn for the shown Monitor tab only)
            self.cell(self.cell(poll, "current_tab"), "tabs").value = "Monitor"
        first = {"step": 50, "total": 100, "stage": "training", "loss": 0.1, "losses": [0.1] * 50, "error": "boom",
                 "loss_watch": {"epoch": 1, "step": 1, "median": 0.1, "active": 1, "total": 1, "rows": []},
                 "probes": [{"step": 50, "combined_ema": 50, "face_ema": 50}],
                 "face_scores": [{"step": 50, "prompt_index": 0, "image": "x.png", "percent": 50,
                                  "combined_percent": 50}]}

        def look(label: str) -> None:
            with self.rec.client:
                poll()
            out.append({"step": label, "loss_points": len(self.cell(poll, "loss_chart").options["series"][0]["data"]),
                        "visible": [n for n in ("error_box", "probe_exp", "face_exp", "lw_exp")
                                    if self.cell(poll, n).visible]})

        was = self.webui.JOB.job_dir
        try:
            for name, status in (("one", first), ("two", None)):
                (tmp / name).mkdir()
                if status:
                    (tmp / name / "status.json").write_text(json.dumps(status), encoding="utf-8")
                self.webui.JOB.job_dir = tmp / name
                look(name)
            (tmp / "two" / "status.json").write_text(json.dumps({"step": 0, "total": 100, "stage": "loading"}),
                                                     encoding="utf-8")
            look("two, loading")
        finally:
            self.webui.JOB.job_dir = was
        return out

    async def s_download(self) -> list:
        """(config_files' runner calls this one: each scenario asked for, in turn.)"""
        calls = {"race_ten": lambda: self.s_race(10, None, "review"),
                 "race_again": lambda: self.s_race(3, "extras", "extras"),
                 "race_unread": self.s_race_unread,
                 "datasets": self.s_datasets, "monitor": self.s_monitor}
        return [{"name": n, "steps": await calls[n]()} for n in self.wanted]


if __name__ == "__main__":
    Run.only = {"download"}
    Run.wanted = sys.argv[2].split(",") if len(sys.argv) > 2 else SCENARIOS
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
