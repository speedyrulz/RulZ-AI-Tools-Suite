"""`dataset-check`: the final dataset of a workflow, and whether it is good enough (docs/workflow-steps.md in the suite
repository, "Check").

Writes every picture as <id>.<type> and its caption, with the user's correction, as <id>.txt into --out, then runs
datacheck.run_check on exactly that folder, on the CPU, and removes what it leaves there (.rulz_cache). The verdict
comes from the two numbers the user set and from nothing else; what run_check finds is listed in the reasons."""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from . import jobs_common as jc
from . import rulz_job as rj

TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")  # datacheck.IMAGE_EXTS: what the Trainer reads


def trigger_missing(caption: str, trigger: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(trigger.strip()) + r"(?!\w)", caption, re.IGNORECASE) is None


def plain(note: str) -> str:
    """A sentence of run_check's `unavailable` without the exception it carries at its end, " (Name: text)." with any
    text (brackets, lines, a lowercase name like gaierror). The whole note goes to the log. A note of another shape
    with a bracket in it becomes a fixed sentence."""
    print(f"dataset-check: {note}", file=sys.stderr)
    m = re.match(r"(.*?)\s*\([A-Za-z_][\w.]*: .*\)\.?\s*$", note, re.DOTALL)
    text = m.group(1).strip() if m else note.strip()
    if m:
        text = text.rstrip(".,;:") + "."
    if not text or text == "." or "(" in text or ")" in text or "\n" in text or len(text) > 300:
        return "A part of the check could not run; the log says why."
    return text


def check(request: dict, source) -> rj.Check:
    size = 0
    for i in source.items if source is not None else ():
        try:
            size += source.folder.joinpath(*i.file.split("/")).stat().st_size
        except OSError:
            pass
    return rj.Check([], vram_mb=0, disk_mb=size // (1024 * 1024) + 1)


def run(job: rj.Job) -> dict:
    from . import datacheck

    s = job.settings
    items = job.source.items
    flagged = done = 0
    for n, item in enumerate(items):
        job.check_stop()
        job.progress("Writing the final dataset", done=n, total=len(items))
        ext = Path(item.file).suffix.lower()
        if ext not in TYPES:
            job.leave_out(item.id, "The Trainer cannot train on pictures of this type.", item)
            continue
        old = job.finished.get(item.id)
        if old is None or old.get("state") != "done":
            caption = job.source.caption(item)
            if not (caption or "").strip():
                caption, problems = caption or "", ["It has no caption."]
            elif item.correction is not None:  # checked again for the trigger word only
                problems = ["The trigger word is missing."] if trigger_missing(caption, s["trigger"]) else []
            else:
                problems = list((item.data.get("caption") or {}).get("problems") or [])
            job.place(f"{item.id}{ext}", job.source.read(item))
            job.place(f"{item.id}.txt", caption.encode("utf-8"))
            job.done(item.id, f"{item.id}{ext}", item, caption=f"{item.id}.txt", problems=problems)
            old = {"caption": {"problems": problems}}
        done += 1
        flagged += bool(old["caption"]["problems"])

    def progress(frac, text):
        job.progress(f"Checking the dataset: {text.rstrip('.')}", done=int(frac * 1000), total=1000)

    try:
        report = datacheck.run_check(job.out, progress=progress, device="cpu", models_dir=str(jc.ROOT / "models"),
                                     cancel=lambda: job.stopping or job.let_go)
    except datacheck.CheckCancelled:
        raise rj.Stopped() from None
    finally:
        shutil.rmtree(job.out / datacheck.CACHE_DIR, ignore_errors=True)
    reasons = []
    verdict = "ok"
    if done < s["fewest"]:
        verdict = "stop"
        reasons.append(f"Only {done} pictures are left, fewer than the {s['fewest']} you asked for.")
    if done and flagged * 100 / done > s["flaggedPercent"]:
        verdict = "look" if verdict == "ok" else verdict
        reasons.append(f"{flagged} of {done} captions have problems, more than the {s['flaggedPercent']:g}% you allow.")
    unavailable = list(report.get("unavailable") or [])
    reasons += [w for w in report.get("warnings") or [] if w not in unavailable]
    for note in unavailable:
        said = plain(note)
        job.note(said, "warning")
        reasons.append(said)
    return {"verdict": verdict, "reasons": [rj._clean(r) for r in reasons][:100]}
