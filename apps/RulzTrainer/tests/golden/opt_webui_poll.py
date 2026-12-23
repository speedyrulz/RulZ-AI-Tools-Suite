"""What the classic page's timers do when nothing changed or their tab is hidden (NiceGUI's user simulation, in a process
of its own): tests/test_opt_webui_poll.py runs it and judges what it writes. Counts calls instead of timing them.

Scenarios (each on a fresh page):
- status: the Monitor's poll and the run strip's tick on an unchanged status.json, a changed one (same size), a changed
  Steps / Time switch and a changed smoothing; the status dict polling left unmutated.
- hidden: the same poll while another tab is shown (charts, GPU tiles), and the Monitor shown again.
- samples: the Samples tab's 3 s tick on an unchanged folder, a new picture, a clip beside a picture; its thumbnails.
- jobfiles: JobFiles.show on a job folder with many pictures.
- history: the Previous Runs timers while the tab is hidden, and when it is shown.

python opt_webui_poll.py <out.json> [scenario,...]"""
import asyncio
import inspect
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_files as C  # noqa: E402

SCENARIOS = ("status", "hidden", "samples", "jobfiles", "history")


def write_status(path: Path, status: dict, age: float = 10.0) -> None:
    """status.json written `age` seconds ago (a file older than the cache's settle time is one it may keep)."""
    path.write_text(json.dumps(status), encoding="utf-8")
    then = time.time() - age
    os.utime(path, (then, then))


def losses(value: str) -> list:
    return [float(value)] * 50  # (the same text length for any one digit: a rewrite with the same size)


def rich(loss: str = "0.1") -> dict:
    return {"step": 50, "total": 100, "stage": "training", "loss": float(loss), "avg_loss": float(loss), "lr": 1e-4,
            "eta": 600, "losses": losses(loss), "id_losses": [[i + 1, 0.5] for i in range(50)],
            "grad_norms": [0.5] * 50, "grad_norm": 0.5, "grad_clip": 1.0,
            "loss_watch": {"epoch": 1, "step": 1, "median": 0.1, "active": 1, "total": 1, "rows": []},
            "probes": [{"step": 50, "combined_ema": 50, "face_ema": 50, "face": 50, "body": 50}],
            "face_scores": [{"step": 50, "prompt_index": 0, "image": "x.png", "percent": 50, "combined_percent": 50,
                             "face_norm": 50, "combined_norm": 50}],
            "samples": ["samples/a_000050_0.png"], "states": ["state_50"]}


class Run(C.Run):
    # ---- finding the page's closures
    def callbacks(self):
        from nicegui import ui

        return [el.callback for el in self.rec.client.elements.values() if isinstance(el, ui.timer)]

    @staticmethod
    def inside(fn):
        return [c.cell_contents for c in (getattr(fn, "__closure__", None) or ())]

    def find(self, name: str, scope: str):
        """The function `name` defined inside `scope` that a timer of the page runs (through the wrappers around it)."""
        seen, todo = set(), list(self.callbacks())
        while todo:
            fn = todo.pop()
            if id(fn) in seen or not callable(fn):
                continue
            seen.add(id(fn))
            if getattr(fn, "__name__", "") == name and getattr(fn, "__qualname__", "").startswith(scope + "."):
                return fn
            todo += self.inside(fn)
        raise LookupError(name)

    def timer_inner(self, name: str, scope: str):
        """The callable below while_connected's wrapper of the timer that ends in `name`."""
        target = self.find(name, scope)
        for cb in self.callbacks():
            inner = self.inside(cb)
            for fn in inner:
                if not callable(fn):
                    continue
                todo, seen = [fn], set()
                while todo:
                    g = todo.pop()
                    if id(g) in seen or not callable(g):
                        continue
                    seen.add(id(g))
                    if g is target:
                        return fn
                    todo += self.inside(g)
        raise LookupError(name)

    def poll_parts(self):
        poll = self.find("poll", "build_page.<locals>")
        pill = self.find("pill_tick", "build_page")
        return poll, pill, self.main_tabs()

    def main_tabs(self):
        """The page's row of tabs (the one with the Monitor in it)."""
        from nicegui import ui

        return next(el for el in self.rec.client.elements.values() if isinstance(el, ui.tabs)
                    and any(getattr(t, "props", {}).get("name") == "Monitor" for t in el.descendants()))

    async def show_tab(self, tabs, name: str) -> None:
        with self.rec.client:
            tabs.value = name
        await asyncio.sleep(0.8)  # (what a shown tab starts runs: the Monitor waits 0.4 s for the GPU sample)

    # ---- counters
    class Counts:
        def __init__(self, webui):
            self.webui, self.n, self.undo = webui, {}, []

        def wrap(self, owner, name: str, key: str | None = None, result=None, only=None):
            real = getattr(owner, name)
            key = key or name
            self.n[key] = 0

            def counted(*a, **k):
                if only is None or only(*a, **k):
                    self.n[key] += 1
                return real(*a, **k) if result is None else result

            setattr(owner, name, counted)
            self.undo.append((owner, name, real))

        def reset(self):
            for k in self.n:
                self.n[k] = 0

        def snapshot(self) -> dict:
            return dict(self.n)

        def restore(self):
            for owner, name, real in reversed(self.undo):
                setattr(owner, name, real)

    # ---- the Monitor's poll
    async def s_status(self) -> list:
        webui, tmp = self.webui, self.rec.tmp
        await self.page()
        poll, pill, tabs = self.poll_parts()
        loss_chart, x_mode, smoothing = (self.cell(poll, n) for n in ("loss_chart", "x_mode", "smoothing"))
        job = tmp / "status_job"
        job.mkdir()
        status_file = job / "status.json"
        write_status(status_file, rich("0.1"))
        was, out = webui.JOB.job_dir, []
        counts = self.Counts(webui)
        counts.wrap(webui.job_state, "read_status", "parses")
        counts.wrap(webui.RzChart, "update", "chart_updates")
        try:
            webui.JOB.job_dir = job
            await self.show_tab(tabs, "Monitor")

            def tick(label: str, both: bool = True) -> dict:
                counts.reset()
                with self.rec.client:
                    poll()
                    if both:
                        pill()
                got = {"step": label, **counts.snapshot(), "loss_first": loss_chart.options["series"][0]["data"][:1],
                       "smoothed_last": loss_chart.options["series"][1]["data"][-1:],
                       "x_axis": loss_chart.options["xAxis"].get("name")}
                out.append(got)
                return got

            tick("first")
            tick("same 1")
            tick("same 2")
            # the file is rewritten with the same size and an older time: it is read again, and drawn
            write_status(status_file, rich("0.2"), age=20.0)
            tick("changed, same size")
            # a file written just now and again at once (the same size, perhaps the same clock tick) is never kept
            write_status(status_file, rich("0.3"), age=0.0)
            tick("fresh 1")
            write_status(status_file, rich("0.4"), age=0.0)
            tick("fresh 2")
            write_status(status_file, rich("0.4"), age=10.0)
            tick("settled")
            tick("settled again")
            with self.rec.client:
                x_mode.toggle.value = "time"  # runs poll itself
            got = {"step": "Time", **counts.snapshot(), "x_axis": loss_chart.options["xAxis"].get("name")}
            out.append(got)
            tick("time, same")
            with self.rec.client:
                x_mode.toggle.value = "step"
            tick("step again")
            before = loss_chart.options["series"][1]["data"][-1:]
            with self.rec.client:
                smoothing.value = 0.2
            tick("smoothing")
            out[-1]["smoothing_moved"] = loss_chart.options["series"][1]["data"][-1:] != before
            tick("smoothing, same")
            # the status dict polling read stays what the file says
            cached = webui.read_status()
            frozen = json.dumps(cached, sort_keys=True)
            for mode in ("time", "step", "time", "step"):
                with self.rec.client:
                    x_mode.toggle.value = mode
                    poll()
                    pill()
            out.append({"step": "unmutated", "same_object": webui.read_status() is cached,
                        "unchanged": json.dumps(cached, sort_keys=True) == frozen,
                        "is_file": json.dumps(json.loads(status_file.read_text(encoding="utf-8")), sort_keys=True)
                        == frozen})
        finally:
            counts.restore()
            webui.JOB.job_dir = was
        return out

    # ---- the Monitor while another tab is shown
    async def s_hidden(self) -> list:
        webui, tmp = self.webui, self.rec.tmp
        await self.page()
        poll, pill, tabs = self.poll_parts()
        loss_chart, tiles = self.cell(poll, "loss_chart"), self.cell(poll, "tiles")
        job = tmp / "hidden_job"
        job.mkdir()
        status_file = job / "status.json"
        write_status(status_file, rich("0.1"))
        was, out = webui.JOB.job_dir, []
        counts = self.Counts(webui)
        counts.wrap(webui, "gpu_stats_cached", "gpu", result=[])
        cache, sample = webui._gpu_cache, dict(webui._gpu_cache)
        cache.update(stats=[{"index": 0, "name": "A GPU", "util": 0, "used": 0.0, "total": 24576.0}])
        counts.wrap(webui.RzChart, "update", "chart_updates")
        try:
            webui.JOB.job_dir = job
            await self.show_tab(tabs, "Monitor")
            await self.show_tab(tabs, "Train")
            counts.reset()
            for label in ("hidden 1", "hidden 2"):
                with self.rec.client:
                    poll()
                    pill()
                out.append({"step": label, **counts.snapshot()})
            # no GPU is known (the WebUI just started): the lists on the other tabs need a first sample
            known = dict(cache)
            cache.update(at=0.0, stats=[])
            counts.reset()
            with self.rec.client:
                poll()
            out.append({"step": "no gpu known", **counts.snapshot()})
            cache.update(known)
            # the new page's hooks asked a moment ago: the hidden poll keeps the sample they read young
            webui.new_ui_hooks().gpu_stats()
            counts.reset()
            with self.rec.client:
                poll()
            out.append({"step": "hook asked", **counts.snapshot()})
            # the file changes while the Monitor is hidden: the tiles follow, the charts wait
            new = {**rich("0.7"), "step": 51}
            write_status(status_file, new, age=20.0)
            counts.reset()
            with self.rec.client:
                poll()
            out.append({"step": "changed while hidden", **counts.snapshot(),
                        "step_tile": tiles["step"][0].text,
                        "loss_first": loss_chart.options["series"][0]["data"][:1]})
            counts.reset()
            await self.show_tab(tabs, "Monitor")  # (no tick: the tab's own change draws it)
            out.append({"step": "shown", **counts.snapshot(), "loss_first": loss_chart.options["series"][0]["data"][:1]})
        finally:
            cache.update(sample)
            counts.restore()
            webui.JOB.job_dir = was
        return out

    # ---- the Samples tab
    async def s_samples(self) -> list:
        from nicegui import ui
        from PIL import Image

        webui, tmp = self.webui, self.rec.tmp
        await self.page()
        refresh = self.find("refresh", "build_samples_tab")
        job = tmp / "samples_job"
        samples = job / "samples"
        samples.mkdir(parents=True)
        (job / "status.json").write_text("{}", encoding="utf-8")
        now = time.time()

        def picture(name: str, size=(800, 600), age: float = 0.0, mode: str = "RGB") -> Path:
            p = samples / name
            Image.effect_noise(size, 40).convert(mode).save(p)
            t = now - age
            os.utime(p, (t, t))
            return p

        for i, name in enumerate(("a.png", "b.png", "c.png", "d.png")):
            picture(name, age=100 - 10 * i)
        picture("small.png", size=(200, 100), age=1)
        picture("alpha.png", mode="RGBA", age=2)
        grid = self.cell(refresh, "grid")
        was, out = webui.JOB.job_dir, []
        counts = self.Counts(webui)
        counts.wrap(webui, "sample_media")

        async def look(label: str) -> dict:
            counts.reset()
            with self.rec.client:
                got = refresh()
            if inspect.isawaitable(got):
                await got
            await asyncio.sleep(0.3)
            names = [e.text for e in grid.descendants() if isinstance(e, ui.label)]
            images = [e.source for e in grid.descendants() if isinstance(e, ui.image)]
            videos = [e.source for e in grid.descendants() if isinstance(e, ui.video)]
            row = {"step": label, **counts.snapshot(), "names": names, "images": images, "videos": len(videos)}
            out.append(row)
            return row

        try:
            webui.JOB.job_dir = job
            await look("first")
            await look("same 1")
            await look("same 2")
            picture("e.png", age=0)
            await look("new picture")
            picture("e.webp", size=(64, 64), age=0)
            samples.joinpath("e.mp4").write_bytes(b"\0" * 16)
            await look("clip and video beside a picture")
            await look("same, with the clip")
            old = samples / "a.png"
            Image.effect_noise((800, 600), 90).save(old)  # (another picture of the same name and a newer time)
            await look("picture rewritten")
            out.append({"step": "files", "cache": sorted(p.name for p in (job / ".rulz_cache" / "thumbs").glob("*"))
                        if (job / ".rulz_cache" / "thumbs").is_dir() else None,
                        "samples": sorted(p.name for p in samples.iterdir())})
        finally:
            counts.restore()
            webui.JOB.job_dir = was
        return out

    # ---- JobFiles.show
    async def s_jobfiles(self) -> list:
        from PIL import Image

        webui, tmp = self.webui, self.rec.tmp
        await self.page()
        poll, _, _ = self.poll_parts()
        files = self.cell(poll, "job_files")
        job = tmp / "jobfiles_job"
        for kind in ("probes", "samples"):
            (job / kind).mkdir(parents=True)
            for i in range(150):
                Image.new("RGB", (4, 4)).save(job / kind / f"p{i:03d}.png")
        (job / "status.json").write_text("{}", encoding="utf-8")
        (job / "train.log").write_text("x", encoding="utf-8")
        real, hits, out = os.stat, {"stat": 0}, []
        root = str(job).lower()

        def counted(path, *a, **k):
            if str(path).lower().startswith(root) and str(path).lower().endswith(".png"):
                hits["stat"] += 1
            return real(path, *a, **k)

        def state(label: str) -> dict:
            row = {"step": label, "png_stats": hits["stat"],
                   "buttons": {k: b.enabled for k, b in files.images.items()}, "logs": files.logs.enabled}
            out.append(row)
            return row

        os.stat = counted
        try:
            with self.rec.client:
                files.show(job)
            state("both folders")
            hits["stat"] = 0
            with self.rec.client:
                files.show(job)
            state("again")
            for p in (job / "probes").glob("*"):
                p.unlink()
            with self.rec.client:
                files.show(job)
            state("probes emptied")
            (job / "samples").rename(job / "gone")
            with self.rec.client:
                files.show(job)
            state("samples folder gone")
            (job / "gone").rename(job / "samples")
            (job / "status.json").unlink()
            with self.rec.client:
                files.show(job)
            state("no status.json")
            (job / "status.json").write_text("{}", encoding="utf-8")
            Image.new("RGB", (4, 4)).save(job / "probes" / "new.png")
            (job / "probes" / "notes.txt").write_text("x", encoding="utf-8")
            with self.rec.client:
                files.show(job)
            state("a picture back")
        finally:
            os.stat = real
        return out

    # ---- the Previous Runs timers
    async def s_history(self) -> list:
        webui = self.webui
        await self.page()
        poll, _, tabs = self.poll_parts()
        names = ("reload", "refresh_votes", "refresh_files")
        calls = {n: self.timer_inner(n, "build_history_tab") for n in names}
        counts = self.Counts(webui)
        counts.wrap(webui.history, "signature", "reload")
        counts.wrap(webui.history, "fleet_signature", "fleet")
        counts.wrap(webui.votes, "votes_path", "votes")
        counts.wrap(webui.JobFiles, "show", "files")
        out = []
        try:
            await self.show_tab(tabs, "Train")
            counts.reset()
            for n in names:
                with self.rec.client:
                    calls[n]()
            out.append({"step": "hidden", **counts.snapshot()})
            counts.reset()
            await self.show_tab(tabs, "Previous Runs")
            out.append({"step": "opened", **counts.snapshot()})
            counts.reset()
            for n in names:
                with self.rec.client:
                    calls[n]()
            out.append({"step": "shown, a tick", **counts.snapshot()})
            await self.show_tab(tabs, "Monitor")
            counts.reset()
            for n in names:
                with self.rec.client:
                    calls[n]()
            out.append({"step": "hidden again", **counts.snapshot()})
        finally:
            counts.restore()
        return out

    async def s_download(self) -> list:
        """(config_files' runner calls this one: each scenario asked for, in turn.)"""
        calls = {"status": self.s_status, "hidden": self.s_hidden, "samples": self.s_samples,
                 "jobfiles": self.s_jobfiles, "history": self.s_history}
        return [{"name": n, "steps": await calls[n]()} for n in self.wanted]


if __name__ == "__main__":
    Run.only = {"download"}
    Run.wanted = sys.argv[2].split(",") if len(sys.argv) > 2 else SCENARIOS
    result = asyncio.run(Run().run())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
