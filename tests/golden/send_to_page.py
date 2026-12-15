"""The classic page's Send to (run by tests/test_send_to_page.py, in a process of its own).

Builds the real classic page in NiceGUI's user simulation (record_model_rules.Recorder, no browser, no GPU) with a temporary
send folder, a launcher shortcut that is a stub and a `start` that records instead of opening anything, and checks:

1. webui.SENDTO is None (a vast.ai instance, Linux, a test that does not set it): no "Folder sent from" line, no Send to
   RulZ Studio button on the Files box, nothing polled.
2. A page that is not on this PC (build_page(local=False)) sees no line and has no button, with an entry waiting.
3. A folder that arrived shows "Folder sent from <app>: <path>" with Use as dataset and Dismiss; Use as dataset shows the
   Train tab, adds the folder to the datasets ticked (the earlier tick stays, no other setting changes) and says so; the
   line goes (and the other page's line goes at its next look); a second answer finds it gone.
4. The app's own refusal (the datasets folder itself) keeps the line, which can then be dismissed.
5. A hand-over that failed its check is its message with Dismiss only.
6. The Files box's Send to RulZ Studio: hidden without a launcher; refuses an expert pair, a fine-tune delta file and a
   file that is not a LoRA before anything is copied; copies like Copy to ComfyUI and asks the launcher once with the run's
   own file and the name below the loras folder; asks again when the same file is already there; asks the replace question
   for a different file and sends the name Keep both gave.

python tests/golden/send_to_page.py <out.json>"""
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_model_rules as R  # noqa: E402


class Report:
    def __init__(self):
        self.checks: dict[str, object] = {}
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, detail=None) -> None:
        self.checks[name] = detail if detail is not None else ok
        if not ok:
            self.failures.append(f"{name}: {detail}")


def refuse_explorer(link):
    raise RuntimeError(f"explorer.exe must never be started by a test ({link})")


def save_lora(path: Path, names, metadata=None) -> Path:
    import struct

    tensors, blobs, offset = {}, [], 0
    for n in names:
        data = struct.pack("<4f", 0.0, 1.0, 2.0, 3.0)
        tensors[n] = {"dtype": "F32", "shape": [2, 2], "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header = json.dumps({"__metadata__": metadata or {}, **tensors}).encode()
    header += b" " * (-len(header) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(blobs))
    return path


LORA_KEYS = ["diffusion_model.blocks.0.attn.to_q.lora_A.weight", "diffusion_model.blocks.0.attn.to_q.lora_B.weight"]


async def main(out_path: Path) -> None:
    tmp = R.setup_environment()
    rec = R.Recorder(tmp)
    rep = Report()
    from nicegui.testing.user_simulation import user_simulation

    webui = rec.webui
    from rulztrainer import rulz_sendto as rs, sendto

    rs._start_explorer = refuse_explorer
    send = tmp / "send"
    (send / "requests").mkdir(parents=True)
    (send / "inbox" / "rulz-trainer").mkdir(parents=True)
    (send / "launcher.lnk").write_bytes(b"shortcut")
    os.environ["RULZ_SEND_DIR"] = str(send)  # (the temporary folder; setup_environment blanked it)
    started: list = []
    svc = sendto.SendTo(module=rs, start=started.append, interval=0.05)
    seen_jobfiles: list = []
    own_init = webui.JobFiles.__init__

    def track(self, *a, **k):
        own_init(self, *a, **k)
        seen_jobfiles.append(self)

    webui.JobFiles.__init__ = track

    def arrive(path, sender="training-captioner") -> None:
        svc.add(rs.Arrival(sender, rs.Request(sender, "rulz-trainer", "folder", (str(path),), int(time.time() * 1000))))

    async def should_see(user, text: str, wait: float = 3.0) -> bool:
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if any(text in str(getattr(e, "text", "")) for e in rec.client.elements.values()):
                return True
            await asyncio.sleep(0.1)
        return False

    def labels(text: str) -> list:
        return [e for e in rec.client.elements.values() if text in str(getattr(e, "text", ""))]

    def buttons(text: str) -> list:
        return [e for e in rec.client.elements.values() if type(e).__name__ == "Button" and e.text == text]

    async def click(button) -> None:
        """A person's click on a button: its own click handler, in its page's client (the simulated user's click)."""
        from nicegui.testing.user_interaction import UserInteraction

        UserInteraction(user=rec.user, elements={button}, target=button.text).click()
        await asyncio.sleep(0.4)

    async def page_with(local: bool, sendto_service) -> None:
        webui.SENDTO = sendto_service
        if rec.client is not None:
            rec.client.delete()
            await asyncio.sleep(0.05)
        rec.pages += 1
        webui.FORM_FILE = tmp / "state" / f"form_{rec.pages}.json"
        start = len(rec.forms)
        webui_local[0] = local
        rec.client = await rec.user.open("/")
        rec.form = [f for f in rec.forms[start:] if "model_preset" in f.w][0]
        rec.user.notify = rec.notices
        rec.ui.notify = rec.notices
        await asyncio.sleep(0.8)

    webui_local = [True]
    t0 = time.monotonic()
    async with user_simulation(root=lambda: webui.build_page(local=webui_local[0])) as user:
        rec.user = user
        user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
            lambda m: "dark" if "rulz.theme" in m.group(1) else None
        rec.app.on_exception(rec.on_exception)

        # ---- 1. no service: nothing shown
        await page_with(True, None)
        rep.check("no service: no line", not labels("Folder sent from"))
        rep.check("no service: no Send to RulZ Studio button", not buttons("Send to RulZ Studio")
                  and all(getattr(j, "studio", None) is None for j in seen_jobfiles) and bool(seen_jobfiles))

        # ---- 2. a page that is not on this PC sees nothing
        cats = tmp / "incoming" / "cats"
        cats.mkdir(parents=True)
        arrive(cats)
        seen_jobfiles.clear()
        await page_with(False, svc)
        await asyncio.sleep(2.4)
        rep.check("remote page: no line", not labels("Folder sent from"))
        rep.check("remote page: no button", not buttons("Send to RulZ Studio")
                  and all(getattr(j, "studio", None) is None for j in seen_jobfiles) and bool(seen_jobfiles))
        rep.check("remote page: the entry still waits", len(svc.entries(True)) == 1)

        # ---- 3. a page on this PC: the line, Use as dataset
        seen_jobfiles.clear()
        await page_with(True, svc)
        rep.check("local page: the line shows", await should_see(user, f"Folder sent from RulZ Training Captioner: {cats}"))
        use, dismiss = buttons("Use as dataset"), buttons("Dismiss")
        rep.check("local page: Use as dataset and Dismiss", len(use) == 1 and len(dismiss) == 1, [len(use), len(dismiss)])
        # a dataset ticked before, and a setting that must stay
        webui.DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
        old = webui.DATASETS_ROOT / "old"
        old.mkdir()
        ok, why, old_rel = webui.add_picked_dataset_folder(str(old))
        form = rec.form
        form.w["datasets"].selected = [old_rel]
        before = {k: v for k, v in R.plain(form.snapshot()).items() if k not in ("datasets",)}
        rec.notices.seen.clear()
        await click(use[0])
        selected = list(form.w["datasets"].selected)
        rep.check("Use as dataset: the folder is added to the ticked ones", len(selected) == 2 and selected[0] == old_rel
                  and Path(selected[1]).name == "cats", selected)
        after = {k: v for k, v in R.plain(form.snapshot()).items() if k not in ("datasets",)}
        rep.check("Use as dataset: no other setting changed", before == after,
                  sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k)))
        rep.check("Use as dataset: the Train tab is shown", await tab_value(rec) == "Train", await tab_value(rec))
        said = [t for _, t in rec.notices.seen]
        rep.check("Use as dataset: says what it did", any("Your other datasets and settings are unchanged" in t for t in said), said)
        rep.check("Use as dataset: the inbox is empty", svc.entries(True) == [])
        await asyncio.sleep(2.4)
        rep.check("Use as dataset: the line is gone", not labels("Folder sent from"))
        rec.notices.seen.clear()

        # ---- 4. the app's own refusal keeps the line
        arrive(webui.DATASETS_ROOT)
        await asyncio.sleep(2.4)
        rep.check("refusal: the line shows", bool(labels("Folder sent from")))
        use = buttons("Use as dataset")
        for e in rec.client.elements.values():  # (another tab is open: a refusal must not move the page)
            if type(e).__name__ == "Tabs" and e.value == "Train":
                e.value = "Monitor"
                break
        await asyncio.sleep(0.3)
        rep.check("refusal: another tab is open first", await tab_value(rec) == "Monitor", await tab_value(rec))
        await click(use[0])
        said = [(k, t) for k, t in rec.notices.seen]
        rep.check("refusal: the app's own words", bool(said) and said[-1][0] == "warning", said)
        rep.check("refusal: the entry is still there", len(svc.entries(True)) == 1)
        rep.check("refusal: the tab did not change", await tab_value(rec) == "Monitor")
        await asyncio.sleep(2.4)
        rep.check("refusal: the line stays", bool(labels("Folder sent from")))
        await click(buttons("Dismiss")[0])
        rep.check("Dismiss: the entry is gone", svc.entries(True) == [])
        await asyncio.sleep(2.4)
        rep.check("Dismiss: the line is gone", not labels("Folder sent from"))

        # ---- 5. a hand-over that failed its check
        svc.add(rs.Arrival("training-captioner", problem="RulZ Training Captioner sent something that cannot be used: it is damaged."))
        await asyncio.sleep(2.4)
        rep.check("message: shown", bool(labels("it is damaged")))
        rep.check("message: no Use as dataset", not buttons("Use as dataset"))
        await click(buttons("Dismiss")[0])
        rep.check("message: dismissed", svc.entries(True) == [])

        # ---- 6. the Files box
        jf = seen_jobfiles[-1]
        rep.check("files: the button is there beside Copy to ComfyUI", jf.studio is not None and jf.studio.visible
                  and jf.comfy_copy is not None)
        comfy = tmp / "ComfyUI" / "models" / "loras"
        comfy.mkdir(parents=True)
        settings = tmp / "comfy_settings.json"
        settings.write_text(json.dumps({"comfy_loras": str(comfy), "comfy_subfolders": False}), encoding="utf-8")
        job = tmp / "output" / "job"
        job.mkdir(parents=True)
        lora = save_lora(job / "job_000100.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})
        jf.job_dir = job
        jf.show = lambda *_: None  # (the Monitor's own poll would set the job folder back to none)
        jf.comfy_settings_path = lambda: settings
        jf.job_family = lambda: "zimage"
        picked = {"files": [lora]}
        jf.picked_files = lambda: picked["files"]

        def requests() -> list:
            return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((send / "requests").iterdir())]

        async def press() -> list:
            rec.notices.seen.clear()
            with rec.client:  # (the replace question builds a dialog in the page)
                await jf.send_to_studio()
            await asyncio.sleep(0.2)
            return [list(x) for x in rec.notices.seen]

        # refusals copy nothing and ask nothing
        pair = [save_lora(job / "j_high_noise.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"}),
                save_lora(job / "j_low_noise.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})]
        delta = save_lora(job / "job_finetune.safetensors", ["a.delta"], {"rulztrainer_finetune": "deltas"})
        model = save_lora(job / "model.safetensors", ["model.diffusion_model.w", "vae.w"])
        for name, files, word in (("an expert pair", pair, "needs both"), ("a delta file", [delta], "delta"),
                                  ("a file that is not a LoRA", [model], "no LoRA layers")):
            picked["files"] = files
            said = await press()
            rep.check(f"files: {name} is refused", bool(said) and said[-1][0] == "warning" and word in said[-1][1], said)
        rep.check("files: the refusals copied nothing and asked nothing", not list(comfy.iterdir()) and not requests()
                  and not started)
        picked["files"] = [lora]
        said = await press()
        sent = requests()
        rep.check("files: copied", (comfy / lora.name).is_file() and (comfy / lora.name).read_bytes() == lora.read_bytes())
        rep.check("files: asked the launcher once", len(sent) == 1 and started == [send / "launcher.lnk"], len(sent))
        rep.check("files: the request", bool(sent) and sent[0]["kind"] == "lora" and sent[0]["to"] == "rulz-studio"
                  and sent[0]["lora"] == lora.name and sent[0]["paths"] == [os.path.abspath(str(lora))], sent)
        rep.check("files: says so", any(t == sendto.ASKED for _, t in said), said)
        said = await press()
        rep.check("files: the same file again is fine", len(requests()) == 2 and any(t == sendto.ASKED for _, t in said), said)
        # a different file under the same name: the replace question comes first and nothing is asked yet
        (comfy / lora.name).write_bytes(b"other")
        said = await press()
        rep.check("files: a different file asks the replace question first", len(requests()) == 2, len(requests()))
        # (Keep both is the dialog's button: finish_copy with the callback sends the name the copy got)
        async def after(target):
            await jf.send_copied(lora, target)

        class Dlg:
            def close(self): pass
            def delete(self): pass
        target = comfy / lora.name
        await jf.finish_copy(Dlg(), lora, target, "zimage", "both", after)
        await asyncio.sleep(0.2)
        names = [r["lora"] for r in requests()]
        rep.check("files: Keep both sends the new name", len(names) == 3 and names[-1] != lora.name
                  and names[-1].endswith(".safetensors") and (comfy / names[-1]).is_file(), names)
        # no launcher: hidden after the next look, and a press says so
        (send / "launcher.lnk").unlink()
        svc._available_at = float("-inf")
        webui.JobFiles.show(jf, job)
        rep.check("files: no launcher, no button", not jf.studio.visible)
        said = await press()
        rep.check("files: no launcher, says so", bool(said) and "launcher" in said[-1][1] and len(requests()) == 3, said)
        rep.check("files: the launcher was never opened by the real start", started == [send / "launcher.lnk"] * 3 or
                  all(s == send / "launcher.lnk" for s in started), len(started))

    rep.check("no error was raised on the page", not rec.errors and not rec.background, rec.errors + rec.background)
    out_path.write_text(json.dumps({"checks": rep.checks, "failures": rep.failures + rec.failures,
                                    "seconds": round(time.monotonic() - t0, 1)}, indent=1, default=str), encoding="utf-8")


async def tab_value(rec) -> str:
    for e in rec.client.elements.values():
        if type(e).__name__ == "Tabs":
            return e.value
    return ""


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))
