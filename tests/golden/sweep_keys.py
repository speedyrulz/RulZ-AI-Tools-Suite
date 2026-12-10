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
    python tests/golden/sweep_keys.py --inputs   (the rules' inputs against draft.INPUT_KEYS: find_inputs)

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
    "device":"the Training GPU: this machine's GPUs (left out of every record)",
    "text_encoder_device": "this machine's GPUs (its choices are left out of every record)",
}
NOT_COMPARED = ("the control is hidden", "the control is disabled")  # the page's checks only
# the row editors' other values (stage 2c): two race rows (one changes allowed settings, one names a setting a race
# shares), two Merge LoRAs rows (one with an expert, which a family that is not Wan 2.2 A14B puts to "both")
ROWS = {
    "RaceRows": [{"name": "a", "learning_rate": 0.0002, "lora_targets": ["q", "k"]}, {"name": "b", "steps": 500}],
    "MergeLoraRows": [{"path": "C:/nowhere/a.safetensors", "strength": 0.5, "expert": "high"},
                      {"path": "C:/nowhere/b.safetensors", "strength": 1.0, "expert": "both"}],
}
COMPOSITES = ("DatasetPicker", "DatasetsControl", "RaceRows", "RaceRowsControl", "MergeLoraRows", "MergeRowsControl")


def another_value(entry: dict, dataset: str):
    """A value the key's control does not hold on a fresh page (None: nothing to change it to)."""
    from rulztrainer.app import rules

    key = entry["key"]
    if key == "datasets":
        return [{"path": dataset}]
    if entry.get("class"):
        return ROWS.get(entry["class"])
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
    """The recorder's user check, given a composite (the datasets picker, the race rows, the Merge LoRAs rows): a
    composite with no element of its own is never greyed out or hidden itself (its box is a section's)."""

    class Sweeper(cls):
        def check_user_can(self, widget, value, label) -> None:
            if type(widget).__name__ in COMPOSITES:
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


# --inputs: keys the draft knows the sweep finds and leaves out of draft.INPUT_KEYS, with the reason
INPUTS_LEFT_OUT = {
    "noise_run": "read by the Identity preset, which loads the whole form back with its recipe and switches it off",
    "soup_run": "read by the Identity preset, which loads the whole form back with its recipe and switches it off",
}


def find_inputs(dataset: str) -> tuple[dict, int]:
    """--inputs (about a minute, ~5,000 headless forms): the keys no rule is wired to whose value changes what a
    driver's change does to another key (the settings draft's app's value replays the owner's of them). For each driver
    change (another_value of each driver key, every model preset, the Identity preset on, prodigyplus, fine-tune on)
    and each bit b of the moved keys' index, the keys with bit b set (and its complement) are moved off their defaults
    on a fresh form before the change; a key outside them that ends differently from the change on a fresh form
    alone has an input among them, found by halving. Every pair of keys is split by some bit, so every input is seen.
    Returns ({change: {input: [keys it changes]}}, forms made)."""
    import webui
    from rulztrainer.app import draft, rules

    spec = {c["key"]: c for c in rules.load_spec()["controls"]}
    base = webui.headless_form(notify=lambda *a, **k: None)
    drivers = draft.driver_keys(base)
    left = set(SKIP) | set(draft.NOT_TAKEN) | set(draft.ROW_KEYS)  # (the row editors: no rule reads them)
    moves = {k: v for k, e in spec.items() if k not in drivers and k not in left
             and (v := another_value(e, dataset)) is not None}
    moves["finetune_extract_ranks"] = "128"  # ("64zq" is text to_config refuses: every rule reading it raises)
    changes = [(k, v) for k in drivers if k in spec and k not in left and (v := another_value(spec[k], dataset))
               is not None]
    changes += [("model_preset", p) for p in draft.choices(base.w["model_preset"]) if p != base.w["model_preset"].value]
    changes += [("preset_toggle", True), ("optimizer", "prodigyplus"), ("finetune", True)]
    made = [0]

    def run(moved, change) -> dict:
        made[0] += 1
        f = webui.headless_form(notify=lambda *a, **k: None)
        for k in moved:
            try:
                (f.w[k] if k in f.w else f.extras[k]).value = moves[k]
            except Exception:  # noqa: BLE001 - a value this form cannot take: not moved
                pass
        f.rules.settle()
        try:
            (f.w[change[0]] if change[0] in f.w else f.extras[change[0]]).value = change[1]
        except Exception:  # noqa: BLE001
            pass
        f.rules.settle()
        return draft.json_safe(f.snapshot())

    keys = sorted(moves)
    found: dict = {}
    for change in changes:
        plain = run([], change)
        pairs: dict[str, set[str]] = {}
        for bit in range(max(1, (len(keys) - 1).bit_length())):
            for side in (True, False):
                moved = [k for i, k in enumerate(keys) if bool(i >> bit & 1) == side]
                after = run(moved, change)
                for y in (y for y in after if y not in moved and after.get(y) != plain.get(y)):
                    cand = moved
                    while len(cand) > 1:
                        half = cand[: len(cand) // 2]
                        cand = half if run(half, change).get(y) != plain.get(y) else cand[len(cand) // 2:]
                    if cand and run(cand, change).get(y) != plain.get(y):
                        pairs.setdefault(cand[0], set()).add(y)
        if pairs:
            found[f"{change[0]}={json.dumps(change[1])[:40]}"] = {x: sorted(ys) for x, ys in pairs.items()}
    return found, made[0]


def check_inputs() -> int:
    from rulztrainer.app import draft

    t0 = time.monotonic()
    found, made = find_inputs(str(Path(rec.APP) / "tests" / "fixtures"))  # (a folder for the datasets change)
    for change, pairs in found.items():
        print(f"{change}: {pairs}")
    inputs = {x for pairs in found.values() for x in pairs}
    want = set(draft.INPUT_KEYS) | set(INPUTS_LEFT_OUT)
    print(f"{len(inputs)} inputs found ({made} forms, {time.monotonic() - t0:.0f} s): {sorted(inputs)}")
    if inputs != want:
        print(f"draft.INPUT_KEYS + INPUTS_LEFT_OUT differ: new {sorted(inputs - want)}, gone {sorted(want - inputs)}")
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keys", help="only these keys (comma-separated)")
    ap.add_argument("--first", type=int, help="only the first N keys")
    ap.add_argument("--out", type=Path, help="keep both sweeps here (page.jsonl, headless.jsonl)")
    ap.add_argument("--inputs", action="store_true",
                    help="instead: find the rules' inputs (find_inputs) and check them against draft.INPUT_KEYS")
    args = ap.parse_args(argv)
    if args.inputs:
        os.chdir(rec.APP)
        sys.path.insert(0, str(rec.APP))
        return check_inputs()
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
