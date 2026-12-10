"""The boundary between the classic page and the rules engine (rulztrainer/app/rules.py).

Every handler that changes a Form value when another one changes lives in the engine and is registered with
f.rules.wire(role, key, ...): the classic page and webui.headless_form() (the new UI's Train page) then run the same
rules, and tests/test_model_rules_golden.py proves it for both. A handler registered on a Form widget or extra directly
in webui.py runs on the page only, so the two would drift apart. This scan of webui.py finds each such registration and
requires it to be on one of two lists below, with its reason:

- DISPLAY_ONLY: it only shows, hides, labels or explains (no Form value changes);
- STAYED: it changes values but stays on the page: the wizard's own reactions, which act only once a person has set
  the wizard up (its stepper moved off the Start page, a focus card, its Reset), and a person's own click in the
  dataset list. The headless form is the form with the wizard untouched, so it does not do what they do. In the
  golden's scenarios they either do not run, or run and change nothing recorded (the wizard's model_preset handler
  and refresh run on every preset step: the wizard is not set up there).

What counts as a registration: `.on_value_change(h)`, an `on_change=h` given to a widget stored in the Form, and
`.family_callbacks` / `.tick_listeners` / `.user_listeners` `.append(h)`, on a Form widget (`w[...]`, `f.w[...]`,
`self.w[...]`, `self.f.w[...]`, a name given one), a Form extra (what goes into `f.extras`), or a control bound to a
Form widget (`x.bind_value(w[...])`, and what a def that binds its argument so returns: the wizard's self.bind). A
handler on a control of the page's own that is not bound to the Form (a button-like menu that fills fields) is not
seen.

A NiceGUI binding that sets a value or the greying (bind_value / bind_enabled, _to, _from) with a Form widget, a Form
extra or a control bound to one on either side is a page-only rule too (Split the region sweeps followed Region sweeps
on the second GPU that way until 4.74.0): each is on BINDINGS with its reason, or replaced by an engine rule.
Visibility bindings only show and hide, and are not scanned."""
import ast
import builtins
import functools
from pathlib import Path

from rulztrainer.app import rules

ROOT = Path(__file__).resolve().parents[1]
WEBUI = ROOT / "webui.py"

MOVE = ("If it changes any Form value, move it into rulztrainer/app/rules.py (a RulesEngine method under a role in "
        "ROLES) and register it with f.rules.wire(role, key, ...), so the headless form runs it too. If it only shows, "
        "hides or labels things, add it to DISPLAY_ONLY in tests/test_rules_boundary.py with the reason.")

# "<where> | <handler>": where = the class and def it is registered in, handler = its source (ast.unparse)
DISPLAY_ONLY = {
    "TrainAdvanced.__init__ | lambda _: self.apply()":
        "shows or hides the Advanced panels and sections that hold an experimental setting that is on",
    "Wizard.show_when | lambda _: self.update_visibility()": "shows or hides the wizard's settings",
    "Wizard.build | lambda _: self.update_visibility()": "shows or hides the wizard's settings (the region weights)",
    "Wizard.step_start | lambda _: self.job_name_changed()": "the note under Job name saying why Start would refuse it",
    "Wizard.build_rules | lambda _: self.estimate_race()": "the wizard's race time estimate",
    "Wizard.follow_transformer_label | apply": "the wizard's Diffusion model file label for the family",
    "build_page | _update_tf_label": "the Diffusion model file label for the picked family",
    "build_page | show_zimage_variant": "the 'Trained as' line under the Z-Image variant",
    "build_page | update_edit_note": "the edit-training note for the picked datasets and family",
    "build_page | show_finetune_hint": "the fine-tune hint (the value part is the engine's finetune role)",
    "build_page | show_alpha_note": "the note under Scale LR to alpha = rank (the greying is the engine's alpha_scale "
                                    "role)",
    "build_page | clean_hint_update": "the clean-share hint",
    "build_page | show_steps_note": "the epochs readout under Steps",
    "build_page | show_size": "the sample size readout",
    "build_page | body_device_visible": "shows or hides the body device",
    "build_page | lambda e: setattr(body_score_text, 'text', body_score_note(e.value))":
        "what the picked body score measures",
    "build_page | lambda e: w['datasets'].set_probe_visible(bool(e.value))":
        "shows the per-person probe prompts with LoRA Isolation (the headless DatasetsControl keeps the flag)",
    "build_page | show_probe_gpu": "shows or hides the probe GPU",
    "build_page | show_link_clash": "the either-or note under the model link (file and link both set)",
    "Wizard.model_link_setting | show_clash": "the either-or note under the wizard's model link (file and link both set)",
    "build_page | race_rules_visible": "shows the race rules that apply",
    "build_page | race_summary_update": "the race summary line",
    "build_page | lambda _: race_summary_update()": "the race summary line",
}

STAYED = {
    "Wizard.bind | lambda _: self.refresh()":
        "the wizard's mirror of a Form widget: recommendations and the review; once the wizard is set up, refresh "
        "also runs follow_model_auto, which sets the family's wizard values",
    "Wizard.build | lambda _: self.refresh()": "as above, for the Identity preset switch",
    "Wizard.build | lambda _: (self.mark_model(), self.refresh(), self.follow_model_auto())":
        "once the wizard is set up, follow_model_auto puts the picked family's wizard values in",
    "Wizard.build | lambda _: (self.mark_race(), self.refresh())": "as Wizard.bind's refresh",
    "Wizard.build | self.apply_kind": "once the wizard is set up, each picked dataset's Kind follows the goal",
    "Wizard.step_dataset | lambda _: (self.forget_scan(), self.refresh(), self.fill_refs())":
        "the wizard's dataset list (bound to the Form's datasets): once the wizard is set up, fill_refs makes the "
        "datasets the likeness references (and refresh may run follow_model_auto)",
    "Wizard.step_start | lambda _: self.trigger_changed()":
        "once the wizard is set up with the Identity preset, the probe prompts follow a new trigger word",
    "build_page | new_training":
        "a person's own tick of a new dataset clears the last run's subject settings: the browser's event, never a "
        "value change (DatasetPicker.user_listeners)",
}

# "<where> | <receiver>.<bind method>(<target>, ...)": value and greying bindings with a Form control on either side
BINDINGS = {
    "Wizard.bind | widget.bind_value(self.w[key], 'value')":
        "the wizard's copy of a Form widget, two-way: the same value on both tabs, no rule (the headless form has no "
        "wizard; its handlers on the copy are on the lists above)",
    "Wizard.step_dataset | chosen.bind_value(picker, 'selected')":
        "the wizard's dataset list shows the Form's picked datasets and picks them, two-way: the same choice, no "
        "rule (what the wizard does when it changes is on STAYED: Wizard.step_dataset)",
}

FORM_DICTS = {"f.w", "self.w", "self.f.w", "form.w"}  # and a bare `w` that is the Form's (see form_w)
EXTRAS = {"f.extras", "self.f.extras", "form.extras"}
FORM_OWNERS = {"f", "self.f", "form"}
NOT_THE_FORMS_W = {  # functions whose parameter `w` is some other dict of widgets
    "make_render_controls": "a Fleet card's own widgets (make_card's dict)",
}
LISTENER_LISTS = {"family_callbacks", "tick_listeners", "user_listeners"}
BINDS = {"bind_value", "bind_value_to", "bind_value_from"}
SCANNED_BINDS = BINDS | {"bind_enabled", "bind_enabled_to", "bind_enabled_from"}  # (not bind_visibility*)


@functools.cache
def webui_source() -> str:
    return WEBUI.read_text(encoding="utf-8")


@functools.cache
def webui_tree() -> ast.Module:
    return ast.parse(webui_source())


@functools.cache
def _binds_w(fn) -> str | None:
    """How a def binds the name `w` itself (not in a nested def): 'form', 'other' or None."""
    params = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    if any(a.arg == "w" for a in params):
        return "other" if fn.name in NOT_THE_FORMS_W else "form"
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, (ast.AnnAssign, ast.For, ast.AugAssign)) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id == "w":
                value = getattr(node, "value", None)
                if isinstance(node, ast.Assign) and isinstance(value, ast.Attribute) and value.attr == "w" \
                        and ast.unparse(value.value) in FORM_OWNERS:
                    return "form"
                return "other"
        stack.extend(ast.iter_child_nodes(node))
    return None


def registrations(src: str) -> list[tuple[int, str, str, str]]:
    """(line, where, receiver, handler) for each handler registered on a Form widget or extra."""
    return scan(src)["handlers"]


def bindings(src: str) -> list[tuple[int, str]]:
    """(line, "<where> | <receiver>.<method>(<args>)") for each value or greying binding with a Form control (a Form
    widget, a Form extra, a control bound to one) on either side."""
    return scan(src)["bindings"]


@functools.cache
def scan(src: str) -> dict:
    tree = webui_tree() if src == webui_source() else ast.parse(src)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    defs_around: dict = {}

    def enclosing(node):
        """The defs and classes around a node, innermost first."""
        if node not in defs_around:
            p = parents.get(node)
            if p is None:
                defs_around[node] = []
            else:
                own = [p] if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []
                defs_around[node] = own + enclosing(p)
        return defs_around[node]

    def where(node) -> str:
        return ".".join(n.name for n in reversed(enclosing(node)))

    def scope(node):
        """The outermost def: names stored into the Form are tracked per scope (build_page's nested defs share it)."""
        defs = [n for n in enclosing(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return defs[-1] if defs else None

    def class_of(node):
        classes = [n for n in enclosing(node) if isinstance(n, ast.ClassDef)]
        return classes[-1].name if classes else None

    def form_w(node) -> bool:
        for fn in enclosing(node):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                how = _binds_w(fn)
                if how is not None:
                    return how == "form"
        return False

    def form_dict(expr, node) -> bool:
        text = ast.unparse(expr)
        return text in FORM_DICTS or (text == "w" and form_w(node))

    def form_item(expr, node) -> bool:
        return isinstance(expr, ast.Subscript) and form_dict(expr.value, node)

    names: dict = {}  # scope -> names holding a Form widget, a Form extra or a control bound to one
    attrs: set = set()  # (class, attr): self.<attr> holds a Form extra (f.extras[...] = wizard.cfg_path)
    made: dict = {}  # (scope, name) -> the class it was built from (wizard = Wizard(...))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    made[(scope(node), t.id)] = node.value.func.id

    def note(node, value) -> None:
        if isinstance(value, ast.Name):
            names.setdefault(scope(node), set()).add(value.id)
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            cls = made.get((scope(node), value.value.id))
            if cls:
                attrs.add((cls, value.attr))
            elif value.value.id == "self":
                attrs.add((class_of(node), value.attr))

    def hold(node, target) -> None:
        """`target` (a name or self.<attr>) holds a Form widget or a control bound to one."""
        if isinstance(target, ast.Name):
            names.setdefault(scope(node), set()).add(target.id)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            attrs.add((class_of(node), target.attr))

    def held(expr, node) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in names.get(scope(node), ())
        return isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self" \
            and (class_of(node), expr.attr) in attrs

    def spine_root(n):
        """The first call of a chain such as self.bind(...).classes(...).tooltip(...)."""
        while isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Call):
            n = n.func.value
        return n

    # binders: defs that bind a parameter to a Form widget and return it (Wizard.bind): their result is a mirror
    binders = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = {a.arg for a in fn.args.args}
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in BINDS
                   and isinstance(n.func.value, ast.Name) and n.func.value.id in params and n.args
                   and form_item(n.args[0], n) for n in ast.walk(fn)):
                binders.add(fn.name)

    def binder_call(n) -> bool:
        root = spine_root(n)
        return isinstance(root, ast.Call) and (
            (isinstance(root.func, ast.Attribute) and isinstance(root.func.value, ast.Name)
             and root.func.value.id == "self" and root.func.attr in binders)
            or (isinstance(root.func, ast.Name) and root.func.id in binders))

    for node in ast.walk(tree):  # aliases (picker = self.w["datasets"]) and mirrors (rank = self.bind(...))
        if isinstance(node, ast.Assign) and (form_item(node.value, node) or binder_call(node.value)):
            for t in node.targets:
                hold(node, t)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if form_item(t, node) or (isinstance(t, ast.Subscript) and ast.unparse(t.value) in EXTRAS):
                    note(node, node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = ast.unparse(node.func.value)
            if node.func.attr == "update" and (owner in EXTRAS or form_dict(node.func.value, node)):
                for kw in node.keywords:
                    note(node, kw.value)
            if node.func.attr in BINDS and node.args and (form_item(node.args[0], node) or held(node.args[0], node)):
                hold(node, node.func.value)  # a control bound to a Form widget fires when that one changes

    def is_form(expr, node) -> bool:
        if form_item(expr, node):
            return True
        if isinstance(expr, ast.Name):
            if expr.id in names.get(scope(node), ()):
                return True
            loop = parents.get(node)
            while loop is not None and not isinstance(loop, (ast.For, ast.FunctionDef, ast.AsyncFunctionDef)):
                loop = parents.get(loop)
            if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and loop.target.id == expr.id \
                    and isinstance(loop.iter, (ast.Tuple, ast.List)):
                return any(is_form(e, node) for e in loop.iter.elts)
            return False
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
            return (class_of(node), expr.attr) in attrs
        return False

    def in_binder(call) -> bool:
        """A widget built by `call` is handed to a binder: self.bind(ui.switch(..., on_change=h), key)."""
        n = call
        while isinstance(parents.get(n), (ast.Attribute, ast.Call)) and (
                getattr(parents[n], "value", None) is n or getattr(parents[n], "func", None) is n):
            n = parents[n]
        p = parents.get(n)
        return isinstance(p, ast.Call) and n in p.args and binder_call(p)

    def stored_in(call) -> list:
        """Where a widget built by `call` is stored (through a .classes() / .props() / .tooltip() chain)."""
        n = call
        while isinstance(parents.get(n), (ast.Attribute, ast.Call)) and (
                getattr(parents[n], "value", None) is n or getattr(parents[n], "func", None) is n):
            n = parents[n]
        p = parents.get(n)
        if isinstance(p, ast.Assign) and p.value is n:
            return p.targets
        if isinstance(p, ast.NamedExpr):
            return [p.target]
        return []

    found, bound = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in SCANNED_BINDS:
            target = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "target_object"), None)
            stored = stored_in(node)  # w["x"] = ui.switch(...).bind_enabled_from(...): the Form's widget is bound
            if is_form(func.value, node) or (target is not None and is_form(target, node)) \
                    or any(is_form(t, node) for t in stored) or binder_call(func.value):
                receiver = func.value
                if isinstance(receiver, ast.Call):  # a widget built in the same chain: named by where it goes
                    receiver_text = ast.unparse(stored[0]) if stored else \
                        "(a control bound to a Form widget)" if binder_call(receiver) else "(a widget built here)"
                else:
                    receiver_text = ast.unparse(receiver)
                args = ", ".join([ast.unparse(a) for a in node.args]
                                 + [f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords])
                bound.append((node.lineno, f"{where(node)} | {receiver_text}.{func.attr}({args})"))
        if isinstance(func, ast.Attribute) and func.attr == "on_value_change" and node.args \
                and is_form(func.value, node):
            found.append((node.lineno, where(node), ast.unparse(func.value), ast.unparse(node.args[0])))
        if isinstance(func, ast.Attribute) and func.attr == "append" and node.args \
                and isinstance(func.value, ast.Attribute) and func.value.attr in LISTENER_LISTS:
            owner = func.value.value
            if ast.unparse(owner) in FORM_OWNERS or is_form(owner, node):
                found.append((node.lineno, where(node), ast.unparse(func.value), ast.unparse(node.args[0])))
        for kw in node.keywords:
            if kw.arg == "on_change" and any(is_form(t, node) for t in stored_in(node)):
                found.append((node.lineno, where(node), ast.unparse(stored_in(node)[0]), ast.unparse(kw.value)))
            elif kw.arg == "on_change" and in_binder(node):
                found.append((node.lineno, where(node), "(a control bound to a Form widget)", ast.unparse(kw.value)))
    return {"handlers": sorted(set(found)), "bindings": sorted(set(bound))}


def test_value_changing_handlers_live_in_the_rules_engine():
    found = registrations(webui_source())
    unknown = [f"webui.py line {line}: {receiver} -> {handler}   (key {where} | {handler!r})"
               for line, where, receiver, handler in found
               if f"{where} | {handler}" not in DISPLAY_ONLY and f"{where} | {handler}" not in STAYED]
    assert not unknown, ("Handlers registered on a Form widget or extra in webui.py outside the rules engine:\n  "
                         + "\n  ".join(unknown) + f"\n{MOVE}")


def test_value_and_greying_bindings_are_listed():
    """A binding that sets a Form control's value or greying (or sets another control from one) runs on the page
    only, as a handler does: each is on BINDINGS with its reason."""
    unknown = [f"webui.py line {line}: {key!r}" for line, key in bindings(webui_source()) if key not in BINDINGS]
    assert not unknown, ("Value or greying bindings with a Form control on a side, outside the rules engine:\n  "
                         + "\n  ".join(unknown) + "\nIf it makes one setting follow another (a value, the greying), "
                         "replace it with a rule in rulztrainer/app/rules.py registered with f.rules.wire(role, key) "
                         "(as sweep_split's greying was in 4.74.0). If it is the same value shown twice (a mirror), "
                         "add it to BINDINGS in tests/test_rules_boundary.py with the reason.")


def test_the_lists_name_only_registrations_that_exist():
    """An entry whose registration is gone (moved into the engine, renamed) leaves the lists: they stay exact."""
    keys = {f"{where} | {handler}" for _, where, _, handler in registrations(webui_source())}
    stale = sorted((set(DISPLAY_ONLY) | set(STAYED)) - keys)
    assert not stale, f"Entries in tests/test_rules_boundary.py that webui.py no longer registers: {stale}"
    stale = sorted(set(BINDINGS) - {key for _, key in bindings(webui_source())})
    assert not stale, f"BINDINGS entries in tests/test_rules_boundary.py that webui.py no longer makes: {stale}"
    assert not set(DISPLAY_ONLY) & set(STAYED)
    assert all(DISPLAY_ONLY.values()) and all(STAYED.values()) and all(BINDINGS.values()), "each entry gives its reason"


def test_the_scan_sees_a_new_inline_handler():
    """The guard itself: a value-changing handler added inline later (on a Form widget, a Form extra, a widget built
    with on_change= into the Form, a family callback, a control bound to a Form widget) is found, and a local dict of
    widgets or a control of its own is not."""
    src = '''
def build_page(f):
    w = f.w
    w["optimizer"].on_value_change(lambda e: w["learning_rate"].set_value(1.0))
    menu = ui.select({})
    f.extras["menu"] = menu
    menu.on_value_change(pick_menu)
    w["finetune"] = ui.switch("Fine-tune", on_change=set_lr).classes("x")
    f.family_callbacks.append(follow_family)
    w["datasets"].tick_listeners.append(follow_ticks)

    w["split"] = ui.switch("Split").tooltip("x").bind_enabled_from(w["async"], "value")
    w["seconds"].bind_value_to(w["minutes"], "value", forward=lambda s: s / 60)
    gate = ui.checkbox("Gate")
    w["steps"] = ui.number("Steps").bind_enabled_from(gate, "value")
    menu.bind_value_from(w["optimizer"], "value")
    w["boost"].bind_visibility_from(w["async"], "value")
    mine, own = ui.checkbox("Mine"), ui.checkbox("Own")
    own.bind_enabled_from(mine, "value")

    def make_card():
        w: dict = {}
        w["stop"] = ui.switch("Stop", on_change=stop_it)
        w["go"] = ui.switch("Go").bind_enabled_from(w["stop"], "value")

class Wizard:
    def bind(self, widget, key):
        widget.bind_value(self.w[key], "value")
        widget.on_value_change(lambda _: self.follow())
        return widget

    def step(self):
        rank = self.bind(ui.number("Rank"), "lora_rank").classes("w-full")
        rank.on_value_change(lambda e: self.follow_rank(e.value))
        self.bind(ui.switch("Flip", on_change=self.flip), "flip_augment")
        picker = self.w["datasets"]
        chosen = ui.select({}, multiple=True)
        chosen.bind_value(picker, "selected")
        chosen.on_value_change(self.fill)
        other = ui.select({})
        other.on_value_change(self.not_the_forms)
        rank.bind_enabled_to(other, "enabled")
        self.adv_switch.bind_value(self.page_switch, "value")
        self.bind(ui.number("Alpha"), "lora_alpha").classes("w-full").bind_enabled_from(self.gate, "value")
'''
    found = {(where, handler) for _, where, _, handler in registrations(src)}
    assert found == {("build_page", "lambda e: w['learning_rate'].set_value(1.0)"), ("build_page", "pick_menu"),
                     ("build_page", "set_lr"), ("build_page", "follow_family"), ("build_page", "follow_ticks"),
                     ("Wizard.bind", "lambda _: self.follow()"), ("Wizard.step", "lambda e: self.follow_rank(e.value)"),
                     ("Wizard.step", "self.flip"), ("Wizard.step", "self.fill")}, found
    # value and greying bindings with a Form widget, a Form extra (menu) or a control bound to one (rank, chosen) on
    # a side; not a visibility binding, nor one between controls of the page's own or of a local dict
    bound = {key for _, key in bindings(src)}
    assert bound == {"build_page | w['split'].bind_enabled_from(w['async'], 'value')",
                     "build_page | w['seconds'].bind_value_to(w['minutes'], 'value', forward=lambda s: s / 60)",
                     "build_page | w['steps'].bind_enabled_from(gate, 'value')",
                     "build_page | menu.bind_value_from(w['optimizer'], 'value')",
                     "Wizard.bind | widget.bind_value(self.w[key], 'value')",
                     "Wizard.step | chosen.bind_value(picker, 'selected')",
                     "Wizard.step | rank.bind_enabled_to(other, 'enabled')",
                     "Wizard.step | (a control bound to a Form widget).bind_enabled_from(self.gate, 'value')"}, bound


CHANGING_CALLS = {"set_value", "set_options", "from_config", "restore", "enable", "disable", "set_enabled",
                  "apply_preset", "follow_family_targets", "apply_family_support"}
CHANGING_ATTRS = {"value", "enabled", "options"}


def value_changes(body) -> list[str]:
    """What in a handler's own body sets a value, the choices or the greying (one level: not what it calls), the
    things the golden records."""
    out = []
    for n in ast.walk(body):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AugAssign) else []
        out += [ast.unparse(t) for t in targets if isinstance(t, ast.Attribute) and t.attr in CHANGING_ATTRS]
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and (f.attr in CHANGING_CALLS or ast.unparse(f.value).endswith("rules")):
                out.append(ast.unparse(f))
            elif isinstance(f, ast.Name) and (f.id.startswith("sync_") or f.id in CHANGING_CALLS):
                out.append(f.id)
            elif isinstance(f, ast.Name) and f.id == "setattr" and len(n.args) > 1 \
                    and isinstance(n.args[1], ast.Constant) and n.args[1].value in CHANGING_ATTRS:
                out.append(ast.unparse(n))
    return out


def handler_body(tree, where: str, handler: str):
    """The lambda, the def or the method a registration names (None when it is not in webui.py)."""
    expr = ast.parse(handler, mode="eval").body
    if isinstance(expr, ast.Lambda):
        return expr
    path = where.split(".")
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
        cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == path[0]), None)
        return next((n for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef) and n.name == expr.attr),
                    None)
    if isinstance(expr, ast.Name):
        scope = tree
        for name in path:  # the def that registers it, and the defs nested in it
            scope = next((n for n in ast.walk(scope) if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                          and n.name == name), scope)
        return next((n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == expr.id),
                    next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == expr.id), None))
    return None


def test_display_only_handlers_change_no_value():
    """A DISPLAY_ONLY handler's own body sets no value, choices or greying (a line added later that does fails here;
    what it calls is not followed)."""
    tree = webui_tree()
    problems, unresolved = [], []
    for key in DISPLAY_ONLY:
        where, handler = key.split(" | ", 1)
        body = handler_body(tree, where, handler)
        if body is None:
            unresolved.append(key)
            continue
        bodies = [body]
        if isinstance(body, ast.Lambda):  # a lambda that calls a method or a local def: that one's body too
            for call in (n for n in ast.walk(body.body) if isinstance(n, ast.Call)):
                callee = ast.unparse(call.func)
                if callee.startswith("self.") or isinstance(call.func, ast.Name):
                    found = handler_body(tree, where, callee)
                    if found is None and isinstance(call.func, ast.Name) and not hasattr(builtins, callee):
                        unresolved.append(f"{key} (calls {callee})")
                    elif found is not None:
                        bodies.append(found)
        changes = [c for b in bodies for c in value_changes(b)]
        if changes:
            problems.append(f"{key}: {changes}")
    assert not unresolved, f"DISPLAY_ONLY handlers not found in webui.py: {unresolved}"
    assert not problems, "DISPLAY_ONLY handlers that change values:\n  " + "\n  ".join(problems) + f"\n{MOVE}"
    # and the check sees one
    assert value_changes(ast.parse("lambda e: w['learning_rate'].set_value(1.0)", mode="eval").body)
    assert value_changes(ast.parse("def f(_=None):\n    w['lr'].value = 1\n").body[0])


def test_every_wired_role_is_the_engines():
    tree = webui_tree()
    roles = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "wire" and ast.unparse(n.func.value).endswith("rules")
             and n.args and isinstance(n.args[0], ast.Constant)]
    assert roles and set(roles) <= set(rules.ROLES), sorted(set(roles) - set(rules.ROLES))
