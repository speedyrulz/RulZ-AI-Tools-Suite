"""Which controls of the classic Train form edit each TrainConfig field: rulztrainer/app/settings_form_keys.json, which
rulztrainer/app/schema.py serves as each setting's `form_keys` and `form_key` (the settings draft speaks the form's
control keys; the settings list names TrainConfig fields).

Computed, not typed, on an UNWIRED headless form (webui.headless_form over the control spec with its wiring left out:
no Model rule moves one control because another changed; Form.from_config still applies the model's own table, as it
does on the page):
1. field -> control: a config with the field changed is loaded (Form.from_config) over the same config without the
   change; the controls whose value differs are the candidates.
2. control -> field: each candidate is put back to the value it had before, alone; it is kept only when that moves the
   field in Form.to_config().
A field no probe value settles on the default model is tried on other models (BASES: a video model for the frame
settings, SDXL, Z-Image, the Wan 2.2 experts, MiniMax H3). PROBE_VALUES gives values the field's type alone does not
(a config value the form shows under another name); CONDITIONS sets another field first where the form only reads a
control while that one has some value (computed under it, still both ways). EXCEPTIONS is the hand-written rest, each
with its reason. A field with no control (the page keeps a loaded config's value: Form._base) maps to [].

--write writes the file; --check compares with it (exit 1 with the differences). tests/test_settings_schema.py runs
compute() and fails when the committed file is stale."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2]  # apps/RulzTrainer
OUT = APP / "rulztrainer" / "app" / "settings_form_keys.json"
REGENERATE = ("The classic form's controls or TrainConfig changed: run `python tests/golden/form_keys.py --write` and "
              "review the diff of rulztrainer/app/settings_form_keys.json in the PR.")

# the models a field is tried on, in order, until a probe settles it (None: the form's own default model)
BASES = (None, "Wan 2.2 TI2V-5B", "SDXL-Base-1.0", "Z-Image", "Wan 2.2 T2V-A14B", "MiniMax-H3-FL2VA",
         "MiniMax-H3-Ref2VA", "FLUX-2-Klein-9B", "Krea-2-Raw")
# config values to try first (the field's type alone gives none the form shows)
PROBE_VALUES: dict[str, list] = {
    "preset": ["identity"],  # the Identity preset switch: on for "identity", off for anything else
    "model_source": ["files"],  # the radio's choices are labels: "hf" / "files" in the config
    # every target group, the model-specific ones too (a callable gets rulztrainer.app.rules)
    "lora_targets": [lambda rules: list(rules.TARGETS) + list(rules.EXTRA_TARGETS)],
}
# another field set first, in the config with and without the change, where the form reads the control only then
CONDITIONS: dict[str, dict] = {
    "sweep_split": {"sweep_async": True},  # to_config: sweep_split and sweep_async
    "race_pick": {"race_follow": True},  # to_config: race_pick and race_follow
    "nvfp4_backward_cache": {"nvfp4_backward": "fp4"},  # to_config: only with the FP4 backward picked
    # the second expert's turbo file is read while the turbo mode is a file; from_config sets that mode from it on
    # the Wan 2.2 experts when turbo_lora names none
    "turbo_lora_2": {"turbo_lora": ""},
}
# fields neither direction settles, with the reason: {field: ([control keys], reason)}
EXCEPTIONS: dict[str, tuple[list[str], str]] = {}
LIST_TYPES = ("list", "list[str]", "list[int]", "list[float]", "list[dict]")


def setup() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))


def _choices(ctl) -> list | None:
    options = getattr(ctl, "options", None)
    if options is None:
        return None
    return list(options.keys()) if isinstance(options, dict) else list(options)


def candidates(field: str, value, typ: str | None, ctl) -> list:
    """Values to change the field to, the likeliest first."""
    out = list(PROBE_VALUES.get(field, []))
    opts = _choices(ctl) if ctl is not None else None
    if typ in LIST_TYPES or isinstance(value, list):
        held = list(value or [])
        if opts is not None:
            others = [o for o in opts if o not in held]
            out += [others[:1], others] if others else []
        elif typ == "list[int]":
            out += [[4, 8]]
        elif typ == "list[float]":
            out += [[0.5]]
        elif typ == "list[dict]":
            out += [[{"path": "C:/rulz_probe_data"}]]
        else:
            out += [["zq"], held + ["zq"]]
        if held:
            out.append([])
    elif isinstance(value, bool):
        out.append(not value)
    elif isinstance(value, int):
        out += [value + 3, value * 2 + 7]
    elif isinstance(value, float):
        out += [round(value + 0.25, 6), round(value * 2 + 0.5, 6)]
    else:  # text (or None)
        if opts is not None:
            out += [o for o in opts if o != value][:3]
        out += [f"{value or ''}zq", "x.safetensors"]
    seen, unique = [], []
    for v in out:
        if v != value and v not in seen:
            seen.append(v)
            unique.append(v)
    return unique


class Prober:
    def __init__(self):
        import webui
        from rulztrainer.app import rules, schema
        from rulztrainer.config import MODEL_PRESETS, TrainConfig

        self.webui, self.rules, self.presets = webui, rules, MODEL_PRESETS
        spec = rules.load_spec()
        self.order = [c["key"] for c in spec["controls"]]
        self.types = {e["key"]: e["type"] for e in schema.load_entries()}
        self.form = webui.headless_form(spec={**spec, "wiring": []}, notify=lambda *a, **k: None)
        self.fresh = self.form.to_config()
        self.fields = [f.name for f in dataclasses.fields(TrainConfig)]
        self.one_way: dict[str, set] = {}  # field -> controls that changed with it but did not move it back

    def control(self, key):
        return self.form.w[key] if key in self.form.w else self.form.extras[key]

    def base(self, preset: str | None, extra: dict):
        """The config the probes start from: the form's own (or with another model, and `extra` set), as the form
        holds it once loaded."""
        cfg = copy.deepcopy(self.fresh)
        if preset is not None:
            cfg.model_path = self.presets[preset]
        for k, v in extra.items():
            setattr(cfg, k, v)
        try:
            self.form.from_config(cfg)
            return self.form.to_config()
        except Exception:  # noqa: BLE001 - this model cannot hold the condition: not a base for the field
            return None

    def probe(self, base, field: str, value) -> list[str]:
        changed_cfg = copy.deepcopy(base)
        setattr(changed_cfg, field, value)
        f = self.form
        f.from_config(base)
        before = f.snapshot()
        try:
            f.from_config(changed_cfg)
            held = getattr(f.to_config(), field)
        except Exception:  # noqa: BLE001 - a value the form cannot hold: no answer from this probe
            return []
        after = f.snapshot()
        out = []
        for key in after:
            if key not in before or after[key] == before[key]:
                continue
            ctl = self.control(key)
            try:
                ctl.value = before[key]
            except Exception:  # noqa: BLE001
                continue
            try:
                moved = getattr(f.to_config(), field) != held
            except Exception:  # noqa: BLE001 - the form refuses the mix: not a confirmation
                moved = False
            try:
                ctl.value = after[key]
            except Exception:  # noqa: BLE001
                pass
            if moved:
                out.append(key)
            else:
                self.one_way.setdefault(field, set()).add(key)
        return out

    def field_keys(self, field: str) -> tuple[list[str], str | None]:
        ctl = self.form.w.get(field) or self.form.extras.get(field)
        many = self.types.get(field) in LIST_TYPES
        for preset in BASES:
            base = self.base(preset, CONDITIONS.get(field, {}))
            if base is None:
                continue
            keys: set = set()
            for value in candidates(field, getattr(base, field), self.types.get(field), ctl):
                if callable(value):
                    value = value(self.rules)
                keys |= set(self.probe(base, field, value))
                if keys and not many:  # (a list field: every value, so each box of a group shows)
                    break
            if keys:
                return sorted(keys, key=self.order.index), preset or "default"
        return [], None


def compute(verbose: bool = False) -> dict:
    """{"form_keys": {field: [keys]}, "computed_on": {field: model}, "one_way": {field: [keys]}, "unsettled": [...]}"""
    setup()
    p = Prober()
    out, where, unsettled = {}, {}, []
    t0 = time.monotonic()
    for field in p.fields:
        if field in EXCEPTIONS:
            out[field] = list(EXCEPTIONS[field][0])
            where[field] = "exception"
            continue
        keys, model = p.field_keys(field)
        out[field] = keys
        where[field] = model
        if not keys and (field in p.form.w or field in p.form.extras):
            unsettled.append(field)
    if verbose:
        print(f"computed {len(out)} fields in {time.monotonic() - t0:.1f} s", flush=True)
    return {"form_keys": out, "computed_on": where,
            "one_way": {k: sorted(v) for k, v in p.one_way.items() if not out.get(k)}, "unsettled": unsettled}


def document(result: dict) -> dict:
    return {"version": 1,
            "about": "Generated by tests/golden/form_keys.py --write: for each TrainConfig field, the classic Train "
                     "form's control keys that edit it ([]: no control), computed both ways on an unwired headless "
                     "form. Do not edit by hand.",
            "form_keys": result["form_keys"]}


def dumps(doc: dict) -> str:
    lines = ["{", f' "version": {doc["version"]},', f' "about": {json.dumps(doc["about"])},', ' "form_keys": {']
    items = list(doc["form_keys"].items())
    for i, (k, v) in enumerate(items):
        lines.append(f'  {json.dumps(k)}: {json.dumps(v)}' + ("," if i < len(items) - 1 else ""))
    lines += [" }", "}", ""]
    return "\n".join(lines)


def differences(committed: dict, now: dict) -> list[str]:
    a, b = committed.get("form_keys", {}), now.get("form_keys", {})
    out = []
    for field in sorted(set(a) | set(b)):
        if a.get(field) != b.get(field):
            out.append(f"{field}: committed {a.get(field)}, now {b.get(field)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help=f"write {OUT.name}")
    mode.add_argument("--check", action="store_true", help="compare with the committed file")
    mode.add_argument("--show", action="store_true", help="print the map, where each field was settled, and more")
    args = ap.parse_args(argv)
    result = compute(verbose=True)
    doc = document(result)
    if args.show:
        for field, keys in result["form_keys"].items():
            print(f"{field}: {keys} ({result['computed_on'][field]})")
        print("one way only:", json.dumps(result["one_way"], indent=1))
        print("unsettled (a control of the same name, no confirmed key):", result["unsettled"])
        return 0
    if args.write:
        OUT.write_text(dumps(doc), encoding="utf-8", newline="\n")
        print(f"wrote {OUT}")
        return 0
    committed = json.loads(OUT.read_text(encoding="utf-8"))
    diffs = differences(committed, doc)
    for line in diffs:
        print(line)
    if diffs:
        print(REGENERATE)
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
