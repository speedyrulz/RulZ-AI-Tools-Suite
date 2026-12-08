"""rules.Control against the NiceGUI elements it stands for: the same cases run on real elements (in NiceGUI's user
simulation, no browser) and on Controls, and what each did is compared. Exit 0 when they agree, 1 with the
differences. tests/test_rules_control.py runs it with the NiceGUI the suite has (CI: 4.0.0); run it by hand with
another NiceGUI's Python to check that one. NiceGUI 4.1.0 differs in one case (a select or radio given a value its
options lack runs its handlers with None only, not with None and then the value given: 4 differences): raising CI's
NiceGUI to 4.1 means deciding which of the two Control follows.

Each case records what a caller of the moved rules can see: the value afterwards, the change events (their values, in
order), whether setting raised, and what the handlers saw."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[2]  # apps/RulzTrainer


def cases(make, errors: list) -> dict:
    """make(kind, value, options=None, multiple=False) builds an element or a Control; errors collects what a
    handler raised (as NiceGUI's app.on_exception sees it)."""
    out: dict = {}

    def watch(el, log, tag="h"):
        el.on_value_change(lambda e: log.append([tag, e.value]))

    def attempt(fn):
        try:
            fn()
            return None
        except Exception as e:  # noqa: BLE001
            return type(e).__name__

    # 1. no event when set to what it holds (== decides: 1 and 1.0, True and 1)
    res = {}
    for name, kind, start, again, opts in (("select", "select", "a", "a", ["a", "b"]),
                                           ("number_int_float", "number", 1, 1.0, None),
                                           ("number_float_int", "number", 2.0, 2, None),
                                           ("checkbox_true_one", "checkbox", True, 1, None),
                                           ("input", "input", "x", "x", None), ("switch", "switch", False, 0, None),
                                           ("radio", "radio", "a", "a", ["a", "b"]),
                                           ("multi_list", "select", [1.0], [1.0], [1.0, 2.0])):
        log: list = []
        el = make(kind, start, opts, multiple=name == "multi_list")
        watch(el, log)
        el.value = again
        res[name] = {"events": log, "value": el.value, "type": type(el.value).__name__}
    out["same_value"] = res

    # 2. set_options dropping the current value; keeping it; with value= in and out of the new options
    res = {}
    for name, start, new, value in (("drop", "a", ["b", "c"], ...), ("keep", "b", ["b", "c"], ...),
                                    ("drop_dict", "a", {"b": "B", "c": "C"}, ...),
                                    ("value_in", "a", ["b", "c"], "c"), ("value_out", "a", ["b", "c"], "z"),
                                    ("value_same_dropped", "a", ["b"], "a")):
        log = []
        el = make("select", start, ["a", "b"])
        watch(el, log)
        raised = attempt(lambda: el.set_options(new, value=value) if value is not ... else el.set_options(new))
        res[name] = {"events": log, "value": el.value, "raised": raised}
    out["set_options"] = res

    # 3. a choice given a value its options lack (and a multiple select given a list with one)
    res = {}
    for name, kind, start, opts, bad, multiple in (("select", "select", "a", ["a", "b"], "z", False),
                                                   ("select_dict", "select", "a", {"a": "A", "b": "B"}, "z", False),
                                                   ("radio", "radio", "a", ["a", "b"], "z", False),
                                                   ("select_none", "select", "a", ["a", "b"], None, False),
                                                   ("multiple", "select", [1.0], [1.0, 2.0], [1.0, 7.0], True)):
        log = []
        el = make(kind, start, opts, multiple=multiple)
        watch(el, log)
        raised = attempt(lambda: setattr(el, "value", bad))
        res[name] = {"events": log, "value": el.value, "raised": raised}
    try:
        make("select", "z", ["a", "b"])
        res["new_with_bad_value"] = "accepted"
    except ValueError:
        res["new_with_bad_value"] = "ValueError"
    out["not_in_options"] = res

    # 4. handler order, a handler without arguments, a handler added by a handler
    log = []
    el = make("input", "", None)
    watch(el, log, "first")
    el.on_value_change(lambda: log.append(["no_args", None]))
    watch(el, log, "third")
    el.on_value_change(lambda e: (log.append(["adds", e.value]), watch(el, log, "added") if e.value == "1" else None))
    el.value = "1"
    el.value = "2"
    out["order"] = log

    # 5. a handler that raises: the next handlers and the caller go on; the error is reported
    log = []
    errors.clear()
    el = make("number", 1, None)
    el.on_value_change(lambda e: log.append(["before", e.value]))
    el.on_value_change(lambda e: 1 / 0)
    el.on_value_change(lambda e: log.append(["after", e.value]))
    raised = attempt(lambda: setattr(el, "value", 2))
    log.append(["caller", el.value])
    out["raises"] = {"log": log, "raised": raised, "reported": [type(e).__name__ for e in errors]}

    # 6. a number given an int, then a float, then text that is no number
    res = {}
    for name, start, new in (("int", 1.0, 5), ("float", 1, 2.5), ("float_of_int", 3, 3.0), ("none", 1, None),
                             ("text", 1, "abc"), ("bool", 1, True)):
        log = []
        el = make("number", start, None)
        watch(el, log)
        raised = attempt(lambda: setattr(el, "value", new))
        res[name] = {"events": log, "value": el.value, "type": type(el.value).__name__, "raised": raised}
    out["number"] = res

    # 7. a checkbox given something that is not a bool
    res = {}
    for name, start, new in (("zero", True, 0), ("text", False, "yes"), ("none", True, None), ("false_zero", False, 0),
                             ("list", False, [1])):
        log = []
        el = make("checkbox", start, None)
        watch(el, log)
        raised = attempt(lambda: setattr(el, "value", new))
        res[name] = {"events": log, "value": el.value, "type": type(el.value).__name__, "raised": raised}
    out["checkbox"] = res

    # 8. a handler that changes another control (a cascade) and one that changes its own control
    log = []
    a, b = make("select", "x", ["x", "y"]), make("number", 0, None)
    a.on_value_change(lambda e: setattr(b, "value", 10 if e.value == "y" else 0))
    watch(a, log, "a")
    watch(b, log, "b")
    b.on_value_change(lambda e: setattr(a, "value", "x") if e.value == 10 else None)
    a.value = "y"
    out["cascade"] = {"log": log, "a": a.value, "b": b.value}

    # 9. enable / disable
    el = make("select", "a", ["a"])
    states = [el.enabled]
    el.disable()
    states.append(el.enabled)
    el.enable()
    states.append(el.enabled)
    el.set_enabled(False)
    states.append(el.enabled)
    out["enabled"] = states
    return out


def run_nicegui() -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="rulz_control_fidelity_"))
    (tmp / "nicegui").mkdir()
    os.environ.update({"PYTEST_CURRENT_TEST": os.environ.get("PYTEST_CURRENT_TEST") or "control_fidelity.py (call)",
                       "NICEGUI_STORAGE_PATH": str(tmp / "nicegui")})
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        from nicegui import app, ui
        from nicegui.testing.user_simulation import user_simulation

        errors: list = []
        result: dict = {}

        def make(kind, value, options=None, multiple=False):
            if kind == "select":
                return ui.select(options, value=value, multiple=multiple)
            if kind == "radio":
                return ui.radio(options, value=value)
            if kind == "number":
                return ui.number(value=value)
            if kind == "input":
                return ui.input(value=value)
            if kind == "checkbox":
                return ui.checkbox(value=value)
            if kind == "switch":
                return ui.switch(value=value)
            raise ValueError(kind)

        def page():
            result.update(cases(make, errors))

        async def main():
            async with user_simulation(root=page) as user:
                app.on_exception(lambda e: errors.append(e))
                await user.open("/")

        asyncio.run(main())
        return result
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def run_controls() -> dict:
    sys.path.insert(0, str(APP))
    from rulztrainer.app import rules

    errors: list = []
    rules.ERROR_SINKS.append(errors.append)
    try:
        return cases(lambda kind, value, options=None, multiple=False:
                     rules.Control(kind, value, options, multiple=multiple), errors)
    finally:
        rules.ERROR_SINKS.remove(errors.append)


def differences(a, b, where="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += differences(a.get(k, "<none>"), b.get(k, "<none>"), f"{where}.{k}" if where else str(k))
        return out
    return [] if json.dumps(a, default=str) == json.dumps(b, default=str) else [
        f"{where}: NiceGUI {json.dumps(a, default=str)}, Control {json.dumps(b, default=str)}"]


def main() -> int:
    controls = run_controls()
    real = run_nicegui()
    import nicegui

    diffs = differences(real, controls)
    if "--show" in sys.argv:
        print(json.dumps(real, indent=1, default=str))
    for line in diffs:
        print(line)
    print(f"NiceGUI {nicegui.__version__}: {len(diffs)} differences between rules.Control and the real elements")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
