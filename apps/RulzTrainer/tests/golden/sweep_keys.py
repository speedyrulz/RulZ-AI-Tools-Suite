"""Every setting of the classic Train form changed once, on the real page and on the headless form, key by key: the
same record, or the difference. Not run in CI (425 keys took 22 minutes in 4.74.0: 17 s headless, the rest on the
page, a fresh page per key). Run it after a change to the Model rules, the rules engine or the page's handlers, next
to the golden (tests/test_model_rules_golden.py), which covers chains of steps but only the settings its scenarios
touch.

For each Form.w key of the control spec (rulztrainer/app/form_controls.json) it takes another value (the next choice,
the other tick, twice the number, some text; for the datasets picker a folder with one picture), sets it on a fresh
page as a user's change (record_model_rules.Recorder.step) and records what the recorder records for a step. The
headless form runs first (seconds), then the real page. A control the page shows greyed out or hidden is set anyway
(the headless form has no visibility): those two failures are left out of the comparison; every other one counts.

    python tests/golden/sweep_keys.py [--keys k1,k2] [--first N] [--out DIR]

Exit 0: every key gives the same record on both; 1: the differences are printed. --out keeps both sweeps as JSON
lines (page.jsonl, headless.jsonl)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_model_rules as rec  # noqa: E402

SKIP = {  # keys not swept, with the reason
    "race_configs": "the race rows: a list of row dicts (the golden's race scenarios set the race)",
    "merge_loras": "the Merge LoRAs rows: a list of row dicts that name files",
    "device": "the Training GPU: this machine's GPUs (left out of every record)",
    "text_encoder_device": "this machine's GPUs (its choices are left out of every record)",
}
NOT_COMPARED = ("the control is hidden", "the control is disabled")  # the page's checks only


def another_value(entry: dict, dataset: str):
    """A value the key's control does not hold on a fresh page (None: nothing to change it to)."""
    from rulztrainer.app import rules

    key = entry["key"]
    if key == "datasets":
        return [{"path": dataset}]
    if entry.get("class"):
        return None
    c = rules.spec_control(entry)
    v = c.value
    if c.kind in rules.CHOICE_KINDS and c.options is not None:
        opts = list(c.options.keys()) if isinstance(c.options, dict) else list(c.options)
        if c.multiple or isinstance(v, list):
            return [opts[0]] if v != [opts[0]] else []
        others = [o for o in opts if o != v]
        return others[0] if others else None
    if c.kind in ("checkbox", "switch"):
        return not bool(v)
    if c.kind == "number":
        return 1 if v in (None, 0) or isinstance(v, bool) else v * 2
    if c.kind == "input":
        return "C:/nowhere/x.bin" if key.endswith(("_file", "_path", "_file_2", "_refs")) else (v or "") + "zq"
    return None


def plan(dataset: str, keys: list[str] | None, first: int | None) -> list[tuple[str, object]]:
    from rulztrainer.app import rules

    entries = [c for c in rules.load_spec()["controls"] if c["in"] == "w"]
    out = []
    for entry in entries:
        if entry["key"] in SKIP or (keys and entry["key"] not in keys):
            continue
        value = another_value(entry, dataset)
        if value is not None:
            out.append((entry["key"], value))
    return out[:first] if first else out


def composite_safe(cls):
    """The recorder's user check, given the datasets picker: a composite with no element of its own is never greyed
    out or hidden itself (its box is a section's)."""

    class Sweeper(cls):
        def check_user_can(self, widget, value, label) -> None:
            if type(widget).__name__ in ("DatasetPicker", "DatasetsControl"):
                return
            super().check_user_can(widget, value, label)

    return Sweeper


async def sweep(r, steps, out: Path | None, name: str) -> dict:
    lines = {}
    for i, (key, value) in enumerate(steps, 1):
        await r.new_page()
        before = len(r.failures)
        try:
            record = await r.step(("set", key, value))
        except Exception as e:  # noqa: BLE001 - recorded as the step's outcome
            record = {"raised": f"{type(e).__name__}: {e}"}
        failures = [f for f in r.failures[before:] if not f.endswith(NOT_COMPARED)]
        lines[key] = {"key": key, "value": value, "record": record, "failures": failures}
        if out is not None:
            with (out / f"{name}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(lines[key], sort_keys=True, default=str) + "\n")
        if i % 50 == 0:
            print(f"  {name}: {i} of {len(steps)} keys", flush=True)
    return lines


async def run_page(r, steps, out) -> dict:
    from nicegui.testing.user_simulation import user_simulation

    async with user_simulation(root=lambda: r.webui.build_page(local=True)) as user:
        r.user = user
        user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
            lambda m: "dark" if "rulz.theme" in m.group(1) else None
        r.app.on_exception(r.on_exception)
        return await sweep(r, steps, out, "page")


def differences(page: dict, headless: dict) -> list[str]:
    out = []
    for key, a in page.items():
        b = headless.get(key)
        if b is None:
            out.append(f"{key}: not swept on the headless form")
            continue
        for field in ("record", "failures"):
            if a[field] == b[field]:
                continue
            x, y = a[field], b[field]
            if isinstance(x, dict) and isinstance(y, dict):
                for k in sorted(set(x) | set(y)):
                    if x.get(k) != y.get(k):
                        out.append(f"{key}={json.dumps(a['value'], default=str)[:60]} {k}: page "
                                   f"{json.dumps(x.get(k), default=str)[:200]} | headless "
                                   f"{json.dumps(y.get(k), default=str)[:200]}")
            else:
                out.append(f"{key} {field}: page {json.dumps(x, default=str)[:300]} | headless "
                           f"{json.dumps(y, default=str)[:300]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keys", help="only these keys (comma-separated)")
    ap.add_argument("--first", type=int, help="only the first N keys")
    ap.add_argument("--out", type=Path, help="keep both sweeps here (page.jsonl, headless.jsonl)")
    args = ap.parse_args(argv)
    out = args.out.resolve() if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name in ("page", "headless"):
            (out / f"{name}.jsonl").write_text("", encoding="utf-8")
    t0 = time.monotonic()
    tmp = rec.setup_environment()
    try:
        dataset = tmp / "cwd" / "sweep_dataset"  # one picture: a folder the picker and the trainer can read
        dataset.mkdir()
        from PIL import Image

        Image.new("RGB", (64, 64), (120, 80, 40)).save(dataset / "a.png")
        steps = plan(str(dataset), args.keys.split(",") if args.keys else None, args.first)
        print(f"{len(steps)} keys ({len(SKIP)} left out: {', '.join(SKIP)})", flush=True)
        from rulztrainer.app import rules

        headless_recorder = composite_safe(rec.HeadlessRecorder)(tmp)
        headless = asyncio.run(sweep(headless_recorder, steps, out, "headless"))
        rules.ERROR_SINKS.remove(headless_recorder.on_exception)
        t1 = time.monotonic()
        print(f"headless form: {len(headless)} keys in {t1 - t0:.0f} s", flush=True)
        page = asyncio.run(run_page(composite_safe(rec.Recorder)(tmp), steps, out))
        print(f"real page: {len(page)} keys in {time.monotonic() - t1:.0f} s", flush=True)
    finally:
        os.chdir(rec.APP)
        for _ in range(20):  # a lock file a page's worker thread still holds open cannot go yet on Windows
            shutil.rmtree(tmp, ignore_errors=True)
            if not tmp.exists():
                break
            time.sleep(0.25)
    diffs = differences(page, headless)
    for line in diffs:
        print(line)
    same = sum(1 for key in page if page[key]["record"] == headless.get(key, {}).get("record")
               and page[key]["failures"] == headless.get(key, {}).get("failures"))
    print(f"{same} of {len(page)} keys give the same record on the real page and the headless form "
          f"({len(diffs)} differences; {time.monotonic() - t0:.0f} s in all)")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
