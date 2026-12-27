"""The real classic page against rules.VISIBLE (run by tests/test_visibility_live.py, in a process of its own).

Builds the real page in NiceGUI's user simulation (record_model_rules.Recorder) and, in a sweep of states, reads each
Form control's effective visibility: its own and its ancestors' `.visible`, up to a section's pane (`rz-pane`: the
side menu opens it). Not visibility: the Advanced switch (the class rz-adv-hidden), a collapsed section, a closed tab.
NiceGUI attributes read: `visible`, `parent_slot`, `parent`, `classes` (the same in 3.18 and 4.0); a composite widget
(the datasets picker, the race rows, the Merge LoRAs rows) through its `box`.

The consistent states (the table must equal the page in each):
1. the fresh page, and every model preset;
2. a Custom path of each family group, typed and then Custom picked (the order the table follows);
3. from the fresh page, each select and radio option and each switch and checkbox moved once;
4. for each distinct condition of the table, every truth assignment of its own value atoms (one value per key that
   makes them hold together; an impossible one is counted), on one family per family group (CI: a family that makes
   its family atoms true, and the fresh page's), and the branches no assignment reaches (an emptied number box, the
   H3 name rule through each of its inputs).

5. a control the table hides while a key whose own condition reads it is shown (the pairs the table does not chain);
6. the orders in which the page showed a stale family before stage 2b (its sites bound to the model preset alone; the
   loaded model type set after the fields), each a consistent state now and compared like the rest (`orders` names
   them): Custom picked and then the path set, for each family group; and on pages of their own, Custom picked and
   the path typed, that path typed away to another family and back, Reset, a Load of a Custom path, a reload after
   it, the consistent order and a reload, Open in Train of a Custom path and its Undo (the calls the page makes), a
   Load of a Custom path with a model type, a reload after it, a second Load of the same path with another type (the
   model fields equal), the path typed away and back.
In every state of parts 1 to 6 also (stage 2c, `field_mismatches`): the settings draft brought the page's state (as
from the classic page) serves each select's and radio's options (values and labels) as the page shows them, and each
control's label (fields[key]["label"], else the schema's) as the page's.
7. the setup Wizard's conditional settings (`wizard`), the Advanced switch on: each one's `.visible` against its own
   condition worked out afresh (the model source's value made again from the form, the Wizard's family as its refresh
   sets it), in the orders of part 6 (a family's preset; Custom then the path typed; another family's path typed and
   the path back; Reset; a Load of the Custom path and a reload; a Load with a model type and a second one of the
   same path with another type); each family setting seen shown and hidden.

python tests/golden/visibility_sweep.py <out.json> [--full]   (--full: every family group in part 4 and in the
orders of parts 6 and 7; without it, one family per condition, part 6 on Wan 2.2 TI2V-5B and one model type, part 7
on the five families of the Wizard's family settings, every order on Krea 2)"""
import asyncio
import itertools
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_model_rules as R  # noqa: E402


def effective(widget) -> bool:
    """A control's effective visibility on the page (see the module's docstring)."""
    el = widget if hasattr(widget, "parent_slot") else getattr(widget, "box", None)
    while el is not None:
        if "rz-pane" in el.classes:
            return True
        if not el.visible:
            return False
        slot = el.parent_slot
        el = slot.parent if slot is not None else None
    return True


def plain(value):
    return json.loads(json.dumps(value, default=str))


async def click_reset(rec: R.Recorder) -> None:
    """The Train tab's Reset, as a person clicks it: its button, then the dialog's Reset (the page's restore_page with
    the fresh page's state)."""
    from nicegui import ui
    from nicegui.testing.user_interaction import UserInteraction

    def buttons(negative: bool) -> list:
        return [e for e in rec.client.elements.values() if isinstance(e, ui.button) and e.text == "Reset"
                and e.props.get("icon") == "restart_alt" and (e.props.get("color") == "negative") == negative]

    def tip(button) -> str:  # (Element.tooltip adds a ui.tooltip aimed at the element, not inside it)
        return " ".join(e.text for e in rec.client.elements.values()
                        if isinstance(e, ui.tooltip) and e.props.get("target") == f"#{button.html_id}")

    # (the Train tab's, not the setup wizard's Reset of its own recipe)
    found = [b for b in buttons(False) if "Put every setting back to its default" in tip(b)]
    if len(found) != 1:
        raise RuntimeError(f"expected one Reset button on the Train tab, found {len(found)}")
    with rec.client:
        UserInteraction(rec.user, set(found), None).click()
    await asyncio.sleep(0.2)
    confirm = buttons(True)
    if len(confirm) != 1:
        raise RuntimeError(f"expected one Reset in the dialog, found {len(confirm)}")
    with rec.client:
        UserInteraction(rec.user, set(confirm), None).click()
    await asyncio.sleep(0.2)
    await rec.settle(set())


async def sweep(rec: R.Recorder, full: bool) -> dict:
    import nicegui
    from nicegui import ui
    from nicegui.elements.choice_element import ChoiceElement
    from rulztrainer.app import rules
    from rulztrainer.app.rules import CUSTOM, preset_arch
    from rulztrainer.config import MODEL_PRESETS, TrainConfig

    t_start = time.monotonic()
    out: dict = {"nicegui": nicegui.__version__, "full": full, "mismatches": [], "orders": [], "seen": {},
                 "infeasible": 0, "states": 0}
    seen: dict[str, set] = {}
    await rec.new_page()
    f = rec.form
    controls = {**f.w, **f.extras}
    out["missing"] = sorted(k for k in rules.VISIBLE if k not in controls)
    base = f.snapshot()

    def page_shows(form) -> dict:
        return {k: effective(w) for k, w in {**form.w, **form.extras}.items()}

    from rulztrainer.app import draft as D

    out["field_mismatches"], out["fields_compared"] = [], 0
    mirror = D.Draft(lambda **kw: rec.webui.headless_form(**kw), None)
    kinds: dict[str, str] = {}  # (a key's control kind, worked out once: the same on every page)

    def page_options(widget):
        options = getattr(widget, "options", None)
        pairs = options.items() if isinstance(options, dict) else ((o, o) for o in options)
        return [[D.json_safe(v), str(lbl)] for v, lbl in pairs]

    def compare_fields(label: str, form) -> None:
        """Stage 2c: what changes with the form's state, the draft's against the page's in this state: each choice
        control's options (values and labels) and every control's label (fields[key]["label"] where the draft serves
        one, else the schema's). The draft is the page's state brought over as from the classic page (its form, the
        loaded config, the engine's page state)."""
        state = D.json_safe({"form": form.snapshot(), "base": form.base_state(),
                             "engine": {k: v for k, v in form.rules.page_state().items() if k != "advanced"}})
        mirror.replace(state=state)
        fields = mirror.get()["fields"]
        labels = D.spec_labels()
        out["fields_compared"] += 1
        for key, widget in {**form.w, **form.extras}.items():
            if key in R.EXCLUDED or key in R.EXCLUDED_OPTIONS:  # (this machine's GPUs)
                continue
            item = fields.get(key, {})
            kind = kinds.get(key)
            if kind is None:
                kind = kinds[key] = R.control_entry(key, "w", widget)["kind"]
            if kind in ("select", "radio"):
                page, served = page_options(widget), item.get("options")
                if page != served:
                    out["field_mismatches"].append({"state": label, "key": key, "what": "options", "page": page,
                                                    "draft": served})
            page_label = R.page_label(key, kind, widget)
            served_label = item.get("label", labels.get(key))
            if page_label != served_label:
                out["field_mismatches"].append({"state": label, "key": key, "what": "label", "page": page_label,
                                                "draft": served_label})

    def compare(label: str, form=None) -> None:
        form = form or f
        out["states"] += 1
        values = form.snapshot()
        eff = form.effective_family()
        for key, shown in page_shows(form).items():
            table = rules.visible(key, values, eff)
            if key in rules.VISIBLE:
                seen.setdefault(key, set()).add(table)
            if shown != table:
                out["mismatches"].append({"state": label, "key": key, "page": shown, "table": table})
        compare_fields(label, form)

    def order(name: str, label: str) -> None:
        """A state of part 6 (an order that was stale before stage 2b), compared like the rest."""
        if name not in out["orders"]:
            out["orders"].append(name)
        compare(label, rec.form)

    async def put(key, value) -> None:
        with rec.client:
            controls[key].value = value
        await rec.settle(set())

    async def to_base() -> None:
        with rec.client:
            f.restore(base)
        await rec.settle(set())

    presets = list(MODEL_PRESETS)
    families: dict[str, str] = {}
    for p in presets:
        families.setdefault(preset_arch(p), p)
    reps = list(families.values())  # one preset per family group, the fresh page's first
    reps.sort(key=lambda p: p != base["model_preset"])

    def custom_path(fam: str) -> str:
        path = MODEL_PRESETS[families[fam]]
        return path + "-ft" if preset_arch(CUSTOM, path + "-ft") == fam else path

    timing = {}
    # 1. the fresh page and every preset
    compare("fresh")
    for p in presets:
        await to_base()
        await put("model_preset", p)
        compare(f"preset {p}")
    timing["presets"] = time.monotonic() - t_start
    # 2. a custom path of each family group, path first, then Custom
    other = {fam: next(p for p in presets if preset_arch(p) != fam) for fam in families}
    for fam in families:
        await to_base()
        await put("model_preset", CUSTOM)
        await put("model_path", custom_path(fam))
        await put("model_preset", other[fam])
        await put("model_preset", CUSTOM)
        compare(f"custom {fam}: the path, then Custom")
        # the other order: Custom picked while the form holds the fresh page's path, then the path (part 6)
        await to_base()
        await put("model_preset", CUSTOM)
        await put("model_path", custom_path(fam))
        order("Custom, then the path", f"custom {fam}: Custom, then the path")
    # 3. each choice and switch moved once
    for key, widget in controls.items():
        if key in ("model_preset", "model_path") or key in R.EXCLUDED:
            continue
        if isinstance(widget, (ui.switch, ui.checkbox)):
            moves = [not bool(base.get(key))]
        elif isinstance(widget, ChoiceElement) and not getattr(widget, "multiple", False):
            opts = widget.options
            moves = [o for o in (list(opts) if isinstance(opts, (dict, list)) else []) if o != base.get(key)]
        else:
            continue
        for value in moves:
            await to_base()
            await put(key, value)
            compare(f"{key} = {value!r}")
    timing["moved"] = time.monotonic() - t_start

    # 4. every truth assignment of each condition's own value atoms
    def candidates(key):
        if key == "sample_model_path":
            return ["", "me/h3#ref2va"]
        w = controls[key]
        if isinstance(w, (ui.switch, ui.checkbox)):
            return [True, False]
        if isinstance(w, ui.number):
            return [1.0, 0.0, None]
        return list(w.options)

    def holds_alone(atom, value) -> bool:
        if "h3_fl2va" in atom:
            return (value == "") == atom["h3_fl2va"]
        return rules.condition_holds(atom, {atom["key"]: value}, "", "")

    def joint(pairs):
        by_key: dict[str, list] = {}
        for atom, want in pairs:
            by_key.setdefault(atom.get("key", "sample_model_path"), []).append((atom, want))
        chosen = []
        for key, need in by_key.items():
            pick = [v for v in candidates(key) if all(holds_alone(a, v) == want for a, want in need)]
            if not pick:
                return None
            chosen.append((key, pick[0]))
        return chosen

    def family_holds(atom, fam) -> bool:
        return rules.condition_holds(atom, {}, fam, fam)

    conditions = {json.dumps(c, sort_keys=True): c for c in rules.VISIBLE.values()}
    for cond in conditions.values():
        atoms = rules.condition_atoms(cond)
        value_atoms = list({json.dumps(a, sort_keys=True): a for a in atoms if "key" in a or "h3_fl2va" in a}.values())
        family_atoms = [a for a in atoms if not ("key" in a or "h3_fl2va" in a)]
        if not family_atoms:
            use = reps[:1]
        elif full:
            use = reps
        else:
            good = [r for r in reps if all(family_holds(a, preset_arch(r)) for a in family_atoms)] or \
                [r for r in reps if any(family_holds(a, preset_arch(r)) for a in family_atoms)]
            use = list(dict.fromkeys(good[:1] + reps[:1]))
        for rep in use:
            for combo in itertools.product((True, False), repeat=len(value_atoms)):
                await to_base()
                await put("model_preset", rep)  # (first: a family limits the choices candidates() reads off the page)
                pairs = joint(list(zip(value_atoms, combo)))
                if pairs is None:
                    out["infeasible"] += 1
                    continue
                for key, value in pairs:
                    await put(key, value)
                compare(f"{rep}: " + ", ".join(f"{json.dumps(a, sort_keys=True)} {w}"
                                               for a, w in zip(value_atoms, combo)))
    margin_default = TrainConfig.__dataclass_fields__["race_drop_margin"].default
    extra = [
        ("the margin box emptied", "", [("race_drop_lowest", True), ("race_drop_margin", None)]),
        ("the drift box emptied", "", [("race_drop_lowest", False), ("race_drop_drift", None)]),
        ("drift 0.5", "", [("race_drop_lowest", False), ("race_drop_drift", 0.5)]),
        ("H3: a Ref2VA sample model while fine-tuning", "minimax_h3",
         [("sample_model_path", "me/h3#ref2va"), ("finetune", True)]),
        ("H3: single files, a Ref2VA transformer file", "minimax_h3",
         [("model_source", R.FILES), ("transformer_file", "C:/m/minimax_h3_ref2va.safetensors")]),
        ("H3: Hugging Face, a Ref2VA transformer file", "minimax_h3",
         [("model_source", R.HF), ("transformer_file", "C:/m/minimax_h3_ref2va.safetensors")]),
        ("H3: a custom Ref2VA path", "", [("model_path", "MiniMaxAI/MiniMax-H3#ref2va"), ("model_preset", CUSTOM)]),
        ("H3: a custom FL2VA path", "", [("model_path", "MiniMaxAI/MiniMax-H3-ft"), ("model_preset", CUSTOM)]),
    ]
    out["margin_default"] = margin_default
    for label, fam, pairs in extra:
        await to_base()
        if fam:
            await put("model_preset", families[fam])
        for key, value in pairs:
            await put(key, value)
        compare(label)
    timing["assignments"] = time.monotonic() - t_start

    # 5. a control the table hides while a key whose own condition reads it is shown. Where the page binds the two
    #    apart (the EVA boxes read the start select, not the adapter choice that hides that select), the table does
    #    not chain them either: part 4 moves one condition's atoms from the fresh page and never reaches these states.
    def named(atom) -> str:
        return json.dumps(atom, sort_keys=True)

    def truth(cond, want, fam) -> bool:
        if "all" in cond:
            return all(truth(c, want, fam) for c in cond["all"])
        if "any" in cond:
            return any(truth(c, want, fam) for c in cond["any"])
        if "not" in cond:
            return not truth(cond["not"], want, fam)
        return want[named(cond)] if named(cond) in want else family_holds(cond, fam)

    apart: dict[tuple, tuple] = {}
    for child, cond in rules.VISIBLE.items():
        for atom in rules.condition_atoms(cond):
            parent = atom.get("key")
            if parent in rules.VISIBLE and parent != child:
                apart.setdefault((named(cond), named(rules.VISIBLE[parent])), (child, parent))
    out["apart"] = {"reached": [], "not_reached": []}
    for child, parent in apart.values():
        conds = (rules.VISIBLE[child], rules.VISIBLE[parent])
        value_atoms = list({named(a): a for c in conds for a in rules.condition_atoms(c)
                            if "key" in a or "h3_fl2va" in a}.values())
        tried, reached = 0, False
        for rep in reps:
            fam = preset_arch(rep)
            for combo in itertools.product((True, False), repeat=len(value_atoms)):
                want = {named(a): t for a, t in zip(value_atoms, combo)}
                if not truth(conds[0], want, fam) or truth(conds[1], want, fam):
                    continue  # (the table chains the two for this assignment: nothing to see)
                await to_base()
                await put("model_preset", rep)
                chosen = joint(list(zip(value_atoms, combo)))
                if chosen is None:
                    continue
                for key, value in chosen:
                    await put(key, value)
                compare(f"{parent} hidden, {child} shown by its own condition ({rep})")
                values, eff = f.snapshot(), f.effective_family()
                tried += 1
                reached = rules.visible(child, values, eff) and not rules.visible(parent, values, eff)
                if reached or tried >= 4:  # (a rule of the page may put a value back: a few tries, then reported)
                    break
            if reached or tried >= 4:
                break
        if tried:
            out["apart"]["reached" if reached else "not_reached"].append(f"{child} (reads {parent})")
    timing["apart"] = time.monotonic() - t_start

    # 6. the orders that were stale before stage 2b (each on pages of its own: the steps as a person makes them)
    stale_families = list(families) if full else ["wan22_5b"]  # (a video family: the most sites)
    for fam in stale_families:
        path = custom_path(fam)
        away = next(custom_path(g) for g in ("krea2", "wan22_5b") if g != fam)  # (another family's path)
        await rec.new_page()
        await rec.step(("set", "model_preset", CUSTOM))
        await rec.step(("type", "model_path", path))
        order("Custom, then the path typed", f"{fam}: Custom, then the path typed")
        await rec.step(("type", "model_path", away))
        await rec.step(("type", "model_path", path))
        order("the path typed away and back", f"{fam}: Custom, the path typed, another family's typed, it back")
        await click_reset(rec)
        order("Reset", f"{fam}: Custom, the path typed, then Reset")
        await rec.new_page()
        await rec.step(("load", {"model_path": path}))
        order("a Load", f"{fam}: a Load of the custom path")
        await rec.step(("reload",))
        order("a Load, then a reload", f"{fam}: a Load of the custom path, then a reload")
        await rec.new_page()
        for step in (("set", "model_preset", CUSTOM), ("type", "model_path", path),
                     ("set", "model_preset", other[fam]), ("set", "model_preset", CUSTOM)):
            await rec.step(step)
        compare(f"{fam}: the path, then Custom (a page of its own)", rec.form)
        await rec.step(("reload",))
        order("the consistent order, then a reload", f"{fam}: the path, then Custom, then a reload")
        # Open in Train of a record and its Undo: the calls the page's open_in_train makes (snapshot, from_config,
        # then restore(snapshot)); its button needs a run history, which this page has not
        await rec.new_page()
        start = next(p for p in presets if preset_arch(p) not in (fam, preset_arch(base["model_preset"])))
        await rec.step(("set", "model_preset", start))
        form = rec.form
        with rec.client:
            before = form.snapshot()
            form.from_config(TrainConfig(model_path=path, device=form.w["device"].value))
        await rec.settle(set())
        order("Open in Train", f"{fam}: Open in Train of the custom path (from {start})")
        with rec.client:
            form.restore(before)
        await rec.settle(set())
        order("Open in Train, then Undo", f"{fam}: Open in Train of the custom path, then Undo")
    for arch, second in ((("ltx25", "krea2"), ("wan22_5b", "ltx25")) if full else (("ltx25", "krea2"),)):
        await rec.new_page()
        await rec.step(("load", {"model_path": "me/my-finetune", "model_arch": arch}))
        order("a Load with a model type", f"a Load of a custom path with model type {arch}")
        await rec.step(("reload",))
        order("a Load with a model type, then a reload",
              f"a Load of a custom path with model type {arch}, then a reload")
        await rec.step(("load", {"model_path": "me/my-finetune", "model_arch": second}))
        order("a second Load: only the model type differs",
              f"a Load of a custom path with model type {arch}, then of the same path with {second}")
        await rec.step(("type", "model_path", "me/my-finetune2"))
        order("a loaded model type, the path typed away", f"model type {second}, the path typed away")
        await rec.step(("type", "model_path", "me/my-finetune"))
        order("a loaded model type, the path typed away and back", f"model type {second}, the path typed back")
    timing["orders"] = time.monotonic() - t_start

    # 7. the setup Wizard's conditions (stage 2b B1) in the same orders, the Advanced switch on
    wiz_out = out["wizard"] = {"states": 0, "mismatches": [], "seen": {}, "family_titles": [], "shown": [],
                               "family_lag": []}

    def wizard_parts(form):
        import inspect

        view = inspect.getclosurevars(form.rules.explicit_arch_hook).nonlocals["model_view"]
        return view, next(listener.__self__ for listener in view.listeners
                          if type(getattr(listener, "__self__", None)).__name__ == "Wizard")

    def title(el) -> str:
        for d in el.descendants():
            if isinstance(d, ui.label) and "rz-setting-title" in d.classes:
                return d.text
        return f"{type(el).__name__} #{el.id}"

    async def wizard_page() -> None:
        await rec.new_page()
        with rec.client:
            wizard_parts(rec.form)[1].adv_switch.value = True
        await rec.settle(set())

    def wizard_compare(label: str) -> None:
        """Each conditional setting's .visible against its condition worked out afresh: the model source's value made
        again from the form (rules.model_state) and the Wizard's family as its refresh sets it (to_config's)."""
        form = rec.form
        view, wiz = wizard_parts(form)
        family_els = {id(el) for el, _ in wiz.model_conditional}
        wiz_out["states"] += 1
        from types import SimpleNamespace

        fresh_view = SimpleNamespace(state=rules.model_state(form.rules))
        fresh_family = form.to_config().arch_name()
        if wiz.family != fresh_family:  # (the Wizard's own family, as its last refresh set it: never behind the form)
            wiz_out["family_lag"].append({"state": label, "wizard": wiz.family, "to_config": fresh_family})
        kept = wiz.model_view, wiz.family
        try:
            wiz.model_view, wiz.family = fresh_view, fresh_family
            with rec.client:
                wants = [(el, bool(pred())) for el, pred in wiz.conditional if not el.is_deleted]
        finally:
            wiz.model_view, wiz.family = kept
        for el, want in wants:
            name = title(el)
            if id(el) in family_els:
                wiz_out["seen"].setdefault(name, set()).add(want)
            if bool(el.visible) != want:
                wiz_out["mismatches"].append({"state": label, "setting": name, "page": bool(el.visible),
                                              "condition": want})
        wiz_out["family_titles"] = sorted({title(el) for el, _ in wiz.model_conditional}
                                          | set(wiz_out["family_titles"]))
        # what the page shows of the family settings, with the family worked out from the form and nothing of the
        # Wizard's own conditions: the test holds it against its own list of which family shows which setting
        wiz_out["shown"].append({"state": label, "family": fresh_view.state.family, "advanced": bool(wiz.adv),
                                 "character": bool(wiz.is_character()),
                                 "shown": sorted(title(el) for el, _ in wiz.model_conditional if el.visible)})

    wizard_families = list(families) if full else ["krea2", "ideogram4", "ltx25", "anima", "zimage", "flux2_klein", "flux3_klein"]
    for n, fam in enumerate(wizard_families):
        path = custom_path(fam)
        away = next(custom_path(g) for g in ("krea2", "wan22_5b") if g != fam)
        await wizard_page()
        if families[fam] != base["model_preset"]:  # (the fresh page's own model: setting it again is a step that
            await rec.step(("set", "model_preset", families[fam]))  # does nothing, which the recorder refuses)
        wizard_compare(f"wizard {fam}: its preset")
        await wizard_page()
        await rec.step(("set", "model_preset", CUSTOM))
        await rec.step(("type", "model_path", path))
        wizard_compare(f"wizard {fam}: Custom, then the path typed")
        await rec.step(("type", "model_path", away))
        wizard_compare(f"wizard {fam}: another family's path typed")
        await rec.step(("type", "model_path", path))
        wizard_compare(f"wizard {fam}: the path typed back")
        if not full and n:
            continue  # (CI: every order on the first family, the typed path on the others)
        await click_reset(rec)
        wizard_compare(f"wizard {fam}: then Reset")
        await wizard_page()
        await rec.step(("load", {"model_path": path}))
        wizard_compare(f"wizard {fam}: a Load of the custom path")
        await rec.step(("reload",))
        with rec.client:
            wizard_parts(rec.form)[1].adv_switch.value = True
        await rec.settle(set())
        wizard_compare(f"wizard {fam}: a Load of the custom path, then a reload")
    # a Load of a custom path that tells no family with each family's model type, one after the other on one page
    # (stage 2b B2: the type is kept, so the Wizard's family and its family settings are the type's; each Load after
    # the first differs from the one before in the type alone)
    await wizard_page()
    for fam in wizard_families:
        await rec.step(("load", {"model_path": "me/my-finetune", "model_arch": fam}))
        wizard_compare(f"wizard {fam}: a Load of me/my-finetune with model type {fam}")
    await wizard_page()
    view = wizard_parts(rec.form)[0]
    heard: list = []  # (what the model source's listeners are told: its effective family, on each change)
    view.listeners.append(lambda: heard.append(view.state.effective))
    await rec.step(("load", {"model_path": "me/my-finetune", "model_arch": "ltx25"}))
    wizard_compare("wizard: a Load of a custom path with model type ltx25")
    wiz_out["heard_after_load"] = list(heard)
    await rec.step(("load", {"model_path": "me/my-finetune", "model_arch": "krea2"}))
    wizard_compare("wizard: then of the same path with model type krea2")
    wiz_out["heard_after_second_load"] = heard[len(wiz_out["heard_after_load"]):]
    # the Wizard's own listener alone: the model source's value changed with no form field touched (the way B2's kept
    # model type will reach it); which conditional settings move, and that they move back
    wiz = wizard_parts(rec.form)[1]

    def shown_now() -> dict:
        return {f"{title(el)} #{el.id}": bool(el.visible) for el, _ in wiz.conditional if not el.is_deleted}

    real = view.state
    before = shown_now()
    with rec.client:
        view.state = real._replace(family="krea2" if real.family != "krea2" else "ltx25")
    during = shown_now()
    with rec.client:
        view.state = real
    wiz_out["listener_alone"] = {
        "family": view.state.family, "swapped_to": "krea2" if real.family != "krea2" else "ltx25",
        "moved": sorted(k.rsplit(" #", 1)[0] for k in before if before[k] != during[k]),
        "not_back": sorted(k.rsplit(" #", 1)[0] for k in before if before[k] != shown_now()[k])}
    await rec.settle(set())
    wiz_out["seen"] = {k: sorted(v) for k, v in wiz_out["seen"].items()}
    timing["wizard"] = time.monotonic() - t_start
    out["seen"] = {k: sorted(v) for k, v in seen.items()}
    out["timing"] = {k: round(v, 1) for k, v in timing.items()}
    out["failures"] = list(rec.failures)
    out["background"] = sorted(set(rec.background))
    return out


async def main(path: Path, full: bool) -> None:
    tmp = R.setup_environment()
    rec = R.Recorder(tmp)
    from nicegui.testing.user_simulation import user_simulation

    t0 = time.monotonic()
    async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
        rec.user = user
        user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
            lambda m: "dark" if "rulz.theme" in m.group(1) else None
        rec.app.on_exception(rec.on_exception)
        out = await sweep(rec, full)
    out["seconds"] = round(time.monotonic() - t0, 1)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve(), "--full" in sys.argv[2:]))
