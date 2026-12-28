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
Visibility bindings only show and hide, so they are not on those lists; the Train tab's show and hide sites are on
VISIBILITY_SITES instead, each with the Form keys it reaches, so a new or changed site fails until rules.VISIBLE (the
draft's copy of the page's visibility) has it."""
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
    "Wizard.every_box | show": ("the unit shown after the wizard's save / sample / probe every boxes, from each one's "
                                "own steps-or-epochs choice"),
    "Wizard.build | lambda _: self.update_visibility()": "shows or hides the wizard's settings (the region weights)",
    "Wizard.step_start | lambda _: self.job_name_changed()": "the note under Job name saying why Start would refuse it",
    "Wizard.build_rules | lambda _: self.estimate_race()": "the wizard's race time estimate",
    "Wizard.follow_transformer_label | apply": "the wizard's Diffusion model file label for the family",
    "build_page | follow_model_state": "sets the page's model show/hide source (ModelShowHide) from the model fields: "
                                       "no Form value",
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
    "build_page | show_step_up_at_pull": "shows or hides Step up resolution at each pull (Lookahead and Resolution "
                                         "step-up)",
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
    "Wizard.build | self.trigger_changed":
        "the prompts the app wrote follow the run's trigger word, which can be a dataset row's own",
    "Wizard.build | self.new_training":
        "beside the engine's new_training: the references a focus put aside in the wizard's own record, no control",
    "Wizard.step_start | lambda _: self.trigger_changed()":
        "the prompts the app wrote (the probe prompts, the suggested sample prompts) follow a new trigger word",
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


# ---------------------------------------------------------------- the show and hide sites against rules.VISIBLE
VISIBILITY_CALLS = {"bind_visibility_from", "bind_visibility", "bind_visibility_to", "set_visibility"}
# each show or hide site of the Train tab (visibility_sites: named by its source) -> the Form keys it shows and
# hides (its own control, the controls inside it); () for one that reaches no Form control. Made from a run of
# the real page that recorded which controls each site's .visible reaches.
VISIBILITY_SITES = {
    "train tab | w['model_path'].bind_visibility_from(w['model_preset'], 'value', lambda p: p == CUSTOM)":
        ('model_path',),
    "train tab | w['model_source'].bind_visibility_from(model_view, 'state', lambda m: single_file_source_allowed(m.effective))":
        ('model_source',),
    "train tab | data_menu.bind_visibility_from(model_view, 'state', lambda m: m.family in VIDEO_ARCHS)":
        ('video_data_preset',),
    "train tab | ui.row().bind_visibility_from(w['model_source'], 'value', lambda x: x == HF_SOURCE)":
        (),
    "train tab | files_col.bind_visibility_from(model_view, 'state', lambda m: single_file_source_allowed(m.effective))":
        ('model_file_quant', 'text_encoder_file', 'text_encoder_file_quant', 'tokenizer_path', 'transformer_file',
         'transformer_file_2', 'transformer_link', 'vae_file'),
    "train tab | ui.column().bind_visibility_from(w['model_source'], 'value', lambda x: x == FILE_SOURCE)":
        ('model_file_quant', 'text_encoder_file', 'text_encoder_file_quant', 'tokenizer_path', 'transformer_file',
         'transformer_file_2', 'transformer_link', 'vae_file'),
    "train tab | tf2_inp.parent_slot.parent.bind_visibility_from(model_view, 'state', lambda m: wan22_14b_field_visible('transformer_file_2', m.family))":
        ('transformer_file_2',),
    "train tab | fields().bind_visibility_from(model_view, 'state', lambda m: m.family == 'zimage')":
        ('zimage_variant',),
    "train tab | fields().bind_visibility_from(model_view, 'state', lambda m: m.family == 'sdxl')":
        ('sdxl_prediction', 'sdxl_zero_terminal_snr'),
    "train tab | fields().bind_visibility_from(model_view, 'state', lambda m: m.family == 'ostris_mgit')":
        ('mgit_feature_cutoff', 'mgit_feature_weight', 'mgit_first_step_chance', 'mgit_temperature',
         'mgit_temperature_end'),
    "train tab | fields().bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3_image')":
        ('sample_int8_attention', 'sample_lcm_noise', 'sample_lcm_noise_end', 'sample_sampler', 'sample_speed_boost'),
    "train tab | hint('Ostris MGIT (experimental preview): a Ma...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ostris_mgit')":
        (),
    "train tab | hint('Ostris MGIT: samples render 30 steps at ...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ostris_mgit')":
        (),
    "train tab | hint('SDXL: a LoRA on the UNet only. Give it a...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'sdxl')":
        (),
    "train tab | hint('LTX-2.5: uses the gated Hugging Face dif...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ltx25')":
        (),
    "train tab | w['expert_switch_every'].bind_visibility_from(w['wan_experts'], 'value', lambda x: x == 'both')":
        ('expert_switch_every',),
    "train tab | wan14_row.bind_visibility_from(model_view, 'state', lambda m: wan22_14b_field_visible('wan_experts', m.family))":
        ('expert_switch_every', 'wan_experts'),
    "train tab | wan14_hint.bind_visibility_from(model_view, 'state', lambda m: is_wan22_14b_arch(m.family))":
        (),
    "train tab | w['device'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'off')":
        ('device',),
    "train tab | w['devices'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x != 'off')":
        ('devices',),
    "train tab | w['split_plan'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'model_split')":
        ('split_plan',),
    "train tab | w['parallel_jobs'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x != 'off')":
        ('parallel_jobs',),
    "train tab | w['dp_balance'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'data_parallel')":
        ('dp_balance',),
    "train tab | w['checkpoint_keep_blocks'].bind_visibility_from(w['gradient_checkpointing'], 'value')":
        ('checkpoint_keep_blocks',),
    "train tab | w['block_swap'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'off')":
        ('block_swap',),
    "train tab | w['block_swap_compile'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'off')":
        ('block_swap_compile',),
    "train tab | w['activation_offload'].bind_visibility_from(w['gradient_checkpointing'], 'value')":
        ('activation_offload',),
    "train tab | w['checkpoint_save_attention'].bind_visibility_from(w['gradient_checkpointing'], 'value')":
        ('checkpoint_save_attention',),
    "train tab | w['ffn_chunk_rows'].bind_visibility_from(model_view, 'state', lambda m: m.family in capabilities.FFN_CHUNK_FAMILIES)":
        ('ffn_chunk_rows',),
    "train tab | w['int8_backward'].bind_visibility_from(w['int8_matmul'], 'value', lambda x: bool(x))":
        ('int8_backward',),
    "train tab | w['fused_lora'].bind_visibility_from(w['int8_matmul'], 'value', lambda x: bool(x))":
        ('fused_lora',),
    "train tab | w['nvfp4_backward'].bind_visibility_from(w['nvfp4_matmul'], 'value', lambda x: bool(x))":
        ('nvfp4_backward',),
    "train tab | w['nvfp4_backward_cache'].bind_visibility_from(w['nvfp4_backward'], 'value', lambda x: x == 'fp4')":
        ('nvfp4_backward_cache',),
    "train tab | w['nvfp4_stabilizer_rank'].bind_visibility_from(w['nvfp4_matmul'], 'value', lambda x: bool(x))":
        ('nvfp4_stabilizer_rank',),
    "train tab | w['nvfp4_fused_lora'].bind_visibility_from(w['nvfp4_matmul'], 'value', lambda x: bool(x))":
        ('nvfp4_fused_lora',),
    "train tab | fields().bind_visibility_from(w['high_noise_downscale'], 'value', lambda x: bool(x))":
        ('high_noise_sigma', 'high_noise_from'),
    'train tab | edit_note.visible = False':
        (),
    'train tab.update_edit_note | edit_note.visible = bool(text)':
        (),
    "train tab | fields().bind_visibility_from(w['resolution_step_up'], 'value')":
        ('step_up_holdout', 'step_up_patience', 'step_up_stop_patience'),
    "train tab | w['audio_loss_weight'].bind_visibility_from(model_view, 'state', lambda m: capabilities.trains_sound(m.family))":
        ('audio_loss_weight',),
    "train tab | w['audio_preservation_weight'].bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3')":
        ('audio_preservation_weight',),
    "train tab | w['audio_preservation_every'].bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3')":
        ('audio_preservation_every',),
    "train tab | video_row.bind_visibility_from(model_view, 'state', lambda m: m.family in VIDEO_ARCHS)":
        ('audio_loss_weight', 'audio_preservation_every', 'audio_preservation_weight', 'train_frames',
         'train_video_mode', 'video_resolution'),
    "train tab | hint('LTX-2.5: trained on long single-paragrap...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ltx25')":
        (),
    "train tab | advanced('Crop details').bind_visibility_from(w['crop_augment'], 'value', lambda x: x != 'none')":
        ('crop_augment_min_px', 'crop_augment_weight', 'crop_bust_caption', 'crop_bust_scale', 'crop_face_caption',
         'crop_face_scale', 'crop_skip_cover', 'crop_skip_face_frac'),
    "train tab | w['lora_rank'].bind_visibility_from(w['network_type'], 'value', lambda x: x in RANK_NAMES)":
        ('lora_rank',),
    "train tab | w['delora_lambda'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'delora')":
        ('delora_lambda',),
    "train tab | w['lora_alpha'].bind_visibility_from(w['network_type'], 'value', lambda x: x in ADAPTER_NAMES)":
        ('lora_alpha',),
    "train tab | w['oft_block_size'].bind_visibility_from(w['network_type'], 'value', lambda x: x in ('oft', 'boft') + CB.combined_with('oft'))":
        ('oft_block_size',),
    "train tab | w['boft_stages'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'boft')":
        ('boft_stages',),
    "train tab | w['oft_constraint'].bind_visibility_from(w['network_type'], 'value', lambda x: x in ('oft', 'boft') + CB.combined_with('oft'))":
        ('oft_constraint',),
    "train tab | w['oft_scaled_lr'].bind_visibility_from(w['network_type'], 'value', lambda x: x in ('oft', 'boft') + CB.combined_with('oft'))":
        ('oft_scaled_lr',),
    "train tab | w['oftlora_oft_lr_ratio'].bind_visibility_from(w['network_type'], 'value', lambda x: x in CB.combined_with('oft'))":
        ('oftlora_oft_lr_ratio',),
    "train tab | w['combined_lokr_lr_ratio'].bind_visibility_from(w['network_type'], 'value', lambda x: x in CB.combined_with('lokr'))":
        ('combined_lokr_lr_ratio',),
    "train tab | w['lokr_factor'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'lokr' or CB.has_part(x, 'lokr'))":
        ('lokr_factor',),
    "train tab | w['psoft_svd'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'psoft')":
        ('psoft_svd',),
    "train tab | w['psoft_svd_niter'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'psoft')":
        ('psoft_svd_niter',),
    "train tab | w['psoft_scales'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'psoft')":
        ('psoft_scales',),
    "train tab | w['psoft_orthogonal'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'psoft')":
        ('psoft_orthogonal',),
    "train tab | w['dora'].bind_visibility_from(w['network_type'], 'value', lambda x: x not in ('oft', 'boft', 'delora', 'psoft', 'hra') + CB.COMBINED_KINDS)":
        ('dora',),
    "train tab | w['lora_plus_ratio'].bind_visibility_from(w['network_type'], 'value', lambda x: x in ('lora',) + CB.combined_with('lora'))":
        ('lora_plus_ratio',),
    "train tab | w['lora_init'].bind_visibility_from(w['network_type'], 'value', lambda x: x == 'lora')":
        ('lora_init',),
    "train tab | w['eva_batches'].bind_visibility_from(w['lora_init'], 'value', lambda x: x == 'eva')":
        ('eva_batches',),
    "train tab | w['eva_rho'].bind_visibility_from(w['lora_init'], 'value', lambda x: x == 'eva')":
        ('eva_rho',),
    "train tab | w['eva_tau'].bind_visibility_from(w['lora_init'], 'value', lambda x: x == 'eva')":
        ('eva_tau',),
    "train tab | w['eva_whiten'].bind_visibility_from(w['lora_init'], 'value', lambda x: x == 'eva')":
        ('eva_whiten',),
    "train tab | ft_fields.bind_visibility_from(w['finetune'], 'value')":
        ('finetune_anchor', 'finetune_extract_ranks', 'finetune_reserve_gb', 'finetune_resume',
         'finetune_rotate_epochs', 'finetune_save_delta', 'finetune_step_in_backward', 'finetune_window_gb'),
    "train tab | ft_hint.bind_visibility_from(w['finetune'], 'value')":
        (),
    "train tab | f.w['training_adapter'].parent_slot.parent.bind_visibility_from(w['adapter_mode'], 'value', lambda x: x == 'file')":
        ('training_adapter',),
    "train tab | w['training_adapter_strength'].bind_visibility_from(w['adapter_mode'], 'value', lambda x: x != 'none')":
        ('training_adapter_strength',),
    "train tab | w[f'target_{t}'].bind_visibility_from(model_view, 'state', lambda m, fs=families: m.family in fs)":
        ('target_adaln', 'target_attn_gate', 'target_audio_ffn_down', 'target_audio_ffn_up', 'target_audio_k', 'target_audio_o', 'target_audio_q', 'target_audio_v', 'target_av_k', 'target_av_o', 'target_av_q', 'target_av_v', 'target_cross_attn', 'target_embed', 'target_gate', 'target_mode_blocks', 'target_modulation', 'target_perceiver', 'target_proj', 'target_refiner', 'target_text_fusion', 'target_text_in', 'target_token_refiner'),
    "train tab | w['train_text_embedder'].bind_visibility_from(model_view, 'state', lambda m: m.family == 'moss_image')":
        ('train_text_embedder',),
    "train tab | cb.bind_visibility_from(model_view, 'state', lambda m, i=i: i < family_blocks(m.preset, m.path, m.family))":
        (),
    "train tab | ui.column().bind_visibility_from(model_view, 'state', lambda m: m.family in VIDEO_ARCHS)":
        ('still_lora_blocks', 'still_lora_targets'),
    "train tab | w['lr_min_factor'].bind_visibility_from(w['lr_scheduler'], 'value', lambda x: x != 'constant')":
        ('lr_min_factor',),
    "train tab | w['lr_cycles'].bind_visibility_from(w['lr_scheduler'], 'value', lambda x: x == 'cosine_restarts')":
        ('lr_cycles',),
    'train tab | steps_note.visible = False':
        (),
    'train tab | schedule_why.visible = False':
        (),
    'train tab.show_steps_note | steps_note.visible = bool(text)':
        (),
    'train tab | alpha_note.visible = False':
        (),
    'train tab | alpha_scale_why.visible = False':
        (),
    'train tab.show_alpha_note | alpha_note.visible = note is not None':
        (),
    "train tab | fields().bind_visibility_from(w['optimizer'], 'value', lambda x: x in ('adamw', 'adamw8bit'))":
        ('adam_beta1', 'adam_beta2', 'adam_eps'),
    "train tab | fields().bind_visibility_from(w['optimizer'], 'value', lambda x: x == 'hull')":
        ('hull_gain_body', 'hull_regions', 'hull_rho'),
    "train tab | w['hull_gain_body'].bind_visibility_from(w['hull_regions'], 'value', lambda x: x == 'parts')":
        ('hull_gain_body',),
    "train tab | ui.column().bind_visibility_from(w['optimizer'], 'value', lambda x: x in SCHEDULE_FREE)":
        ('prodigyplus_args',),
    "train tab | ui.column().bind_visibility_from(w['optimizer'], 'value', lambda x: x in AUTOMAGIC)":
        ('automagic_clip_threshold', 'automagic_depth_rates', 'automagic_groups', 'automagic_lr_reset', 'automagic_lr_reset_to',
         'automagic_max_lr', 'automagic_min_lr', 'automagic_momentum', 'automagic_polarity_history', 'automagic_taper', 'automagic_taper_to', 'keel_band_weights', 'keel_bands', 'keel_body_weight',
         'keel_cautious', 'keel_consensus', 'keel_consensus_mode', 'keel_consensus_power', 'keel_face_gain',
         'keel_face_gain_beta', 'keel_face_gain_max', 'keel_gauge', 'keel_gauge_eps', 'keel_history', 'keel_lookahead',
         'keel_lookahead_grace', 'keel_lookahead_lock', 'keel_lookahead_lr', 'keel_lookahead_lr_to',
         'keel_lookahead_holdout', 'keel_lookahead_holdout_band', 'keel_lookahead_pullback', 'keel_lookahead_stage1_max', 'keel_lookahead_stage1_min',
         'keel_lookahead_stage2_max', 'keel_lookahead_stage2_min', 'keel_lookahead_step_up', 'keel_lookahead_switch1',
         'keel_lookahead_switch1_lr', 'keel_lookahead_switch2', 'keel_lookahead_switch2_lr', 'keel_pair_sigma'),
    "train tab | w['automagic_lr_reset_to'].bind_visibility_from(w['automagic_lr_reset'], 'value')":
        ('automagic_lr_reset_to',),
    "train tab | w['automagic_taper_to'].bind_visibility_from(w['automagic_taper'], 'value', lambda x: bool(x))":
        ('automagic_taper_to',),
    "train tab | w['keel_lookahead_holdout_band'].bind_visibility_from(w['keel_lookahead_holdout'], 'value')":
        ('keel_lookahead_holdout_band',),
    "train tab.show_step_up_at_pull | w['keel_lookahead_step_up'].set_visibility(bool(w['keel_lookahead'].value and w['resolution_step_up'].value))":
        ('keel_lookahead_step_up',),
    "train tab | w[lcm_key].bind_visibility_from(w['sample_sampler'], 'value', lambda x: x == 'lcm')":
        ('sample_lcm_noise', 'sample_lcm_noise_end'),
    "train tab | w[key].bind_visibility_from(w['optimizer'], 'value', lambda x: x not in ON_A5)":
        ('automagic_clip_threshold', 'automagic_polarity_history'),
    "train tab | w['automagic_depth_rates'].bind_visibility_from(w['optimizer'], 'value', lambda x: x in ON_A5)":
        ('automagic_depth_rates',),
    "train tab | w['automagic_momentum'].bind_visibility_from(w['optimizer'], 'value', lambda x: x == 'automagic5')":
        ('automagic_momentum',),
    "train tab | w['keel_history'].bind_visibility_from(w['optimizer'], 'value', lambda x: x in KEEL_ON_A5)":
        ('keel_history',),
    "train tab | fields().bind_visibility_from(w['optimizer'], 'value', lambda x: x in KEEL)":
        ('keel_cautious', 'keel_gauge', 'keel_gauge_eps'),
    "train tab | fields().bind_visibility_from(w['optimizer'], 'value', lambda x: x in KEEL) #2":
        ('keel_band_weights', 'keel_bands', 'keel_consensus', 'keel_consensus_mode', 'keel_consensus_power',
         'keel_face_gain', 'keel_face_gain_beta', 'keel_face_gain_max', 'keel_history', 'keel_lookahead', 'keel_lookahead_grace',
         'keel_lookahead_holdout', 'keel_lookahead_holdout_band', 'keel_lookahead_lock', 'keel_lookahead_lr', 'keel_lookahead_lr_to',
         'keel_lookahead_pullback', 'keel_lookahead_stage1_max', 'keel_lookahead_stage1_min',
         'keel_lookahead_stage2_max', 'keel_lookahead_stage2_min', 'keel_lookahead_step_up', 'keel_lookahead_switch1',
         'keel_lookahead_switch1_lr', 'keel_lookahead_switch2', 'keel_lookahead_switch2_lr', 'keel_pair_sigma'),
    "train tab | fields().bind_visibility_from(w['optimizer'], 'value', lambda x: x in KEEL_FB)":
        ('keel_body_weight',),
    "train tab.show_ts_params | w[key].set_visibility(shown)":
        ('content_power', 'logit_mean', 'logit_std', 'logsnr_mean', 'logsnr_std', 'sigmoid_scale'),
    "train tab | ui.button('H3 Image likeness').bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3_image')":
        (),
    'train tab | weight_noise_why.visible = False':
        (),
    'train tab | module_dropout_why.visible = False':
        (),
    "train tab | w['sample_start_images'].bind_visibility_from(model_view, 'state', show_start_images)":
        ('sample_start_images',),
    "train tab | w['sample_start_images'].bind_visibility_from(w[vis_key], 'value', show_start_images)":
        ('sample_start_images',),
    "train tab | w['sample_start_images'].bind_visibility_from(w['sample_model_path'], 'value', show_start_images)":
        ('sample_start_images',),
    "train tab | w['sample_end_images'].bind_visibility_from(model_view, 'state', show_end_images)":
        ('sample_end_images',),
    "train tab | w['sample_end_images'].bind_visibility_from(w[vis_key], 'value', show_end_images)":
        ('sample_end_images',),
    "train tab | w['sample_end_images'].bind_visibility_from(w['sample_model_path'], 'value', show_end_images)":
        ('sample_end_images',),
    "train tab | w['sample_reference_images'].bind_visibility_from(model_view, 'state', show_reference_images)":
        ('sample_reference_images',),
    "train tab | w['sample_reference_images'].bind_visibility_from(w[vis_key], 'value', show_reference_images)":
        ('sample_reference_images',),
    "train tab | w['sample_reference_images'].bind_visibility_from(w['sample_model_path'], 'value', show_reference_images)":
        ('sample_reference_images',),
    "train tab | f.w['turbo_lora'].parent_slot.parent.bind_visibility_from(w['turbo_mode'], 'value', lambda x: x == 'file')":
        ('turbo_lora',),
    "train tab | turbo2_row.bind_visibility_from(w['turbo_mode'], 'value', show_turbo_lora_2)":
        ('turbo_lora_2',),
    "train tab | turbo2_row.bind_visibility_from(model_view, 'state', show_turbo_lora_2)":
        ('turbo_lora_2',),
    "train tab | w['turbo_lora_strength'].bind_visibility_from(w['turbo_mode'], 'value', lambda x: x != 'none')":
        ('turbo_lora_strength',),
    "train tab | hint('FIBO 2.0: with its turbo LoRA (Edit Turb...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'fibo2')":
        (),
    "train tab | hint('Krea 2: with its turbo LoRA a new setup ...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'krea2')":
        (),
    "train tab | hint('Qwen-Image 2.1: with its turbo LoRA samp...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'qwen_image21')":
        (),
    "train tab | hint('Ideogram 4: a new setup renders full sam...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ideogram4')":
        (),
    "train tab | hint('Ideogram 4.6: previews render 12 steps a...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ideogram46')":
        (),
    "train tab | hint('MiniMax H3: samples are single-frame vid...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3')":
        (),
    "train tab | hint('PAN 2: samples are single-frame videos a...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'pan2')":
        (),
    "train tab | hint('Wan 2.2 TI2V-5B: samples use flow-match ...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'wan22_5b')":
        (),
    "train tab | hint('Wan 2.2 A14B: with Turbo LoRA on auto, s...').bind_visibility_from(model_view, 'state', lambda m: is_wan22_14b_arch(m.family))":
        (),
    "train tab | hint('LTX-2.3: with Turbo LoRA on auto, sample...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ltx2')":
        (),
    "train tab | hint('LTX-2.5: with Turbo LoRA on auto, sample...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'ltx25')":
        (),
    "train tab | hint('SDXL: a new setup samples 30 steps at CF...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'sdxl')":
        (),
    "train tab | hint('P-H3-Image: samples render on the plain ...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'p_h3_image')":
        (),
    "train tab | hint('MiniMax-H3-Image: samples render its own...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'minimax_h3_image')":
        (),
    'train tab | hint("MOSS-Image: lodestones\' turbo LoRA rende...").bind_visibility_from(model_view, \'state\', lambda m: m.family == \'moss_image\')':
        (),
    "train tab | hint('FLUX 3 Klein: no turbo LoRA. A new setup...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'flux3_klein')":
        (),
    "train tab | hint('FLUX.2 Klein 9B: samples render on the d...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'flux2_klein')":
        (),
    "train tab | hint('Z-Image: Turbo samples 8 steps at CFG 1....').bind_visibility_from(model_view, 'state', lambda m: m.family == 'zimage')":
        (),
    "train tab | hint('Anima: a new setup samples on Anima Turb...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'anima')":
        (),
    "train tab | hint('FLUX.2 Klein 4B: no turbo LoRA exists. B...').bind_visibility_from(model_view, 'state', lambda m: m.family == 'flux2_klein4b')":
        (),
    "train tab | w['sample_frames'].bind_visibility_from(model_view, 'state', lambda m: m.family in VIDEO_ARCHS)":
        ('sample_frames',),
    "train tab | f.w['sample_lora'].parent_slot.parent.bind_visibility_from(w['sample_lora_mode'], 'value', lambda x: x == 'file')":
        ('sample_lora',),
    "train tab | w['sample_lora_strength'].bind_visibility_from(w['sample_lora_mode'], 'value', lambda x: x != 'none')":
        ('sample_lora_strength',),
    "train tab | fields().bind_visibility_from(model_view, 'state', lambda m: m.family == 'ideogram4')":
        ('guidance_lora', 'guidance_lora_mode'),
    "train tab | f.w['guidance_lora'].parent_slot.parent.bind_visibility_from(w['guidance_lora_mode'], 'value', lambda x: x == 'file')":
        ('guidance_lora',),
    "train tab | w['nlf_model'].bind_visibility_from(w['body_score'], 'value', lambda x: x in ('smplx', 'smplx_ratio'))":
        ('nlf_model',),
    "train tab | w['sam3_model'].bind_visibility_from(w['body_backend'], 'value', lambda x: x == 'mediapipe+sam3')":
        ('sam3_model',),
    "train tab.body_device_visible | w['body_device'].set_visibility(w['body_backend'].value == 'mediapipe+sam3' or w['body_score'].value in ('smplx', 'smplx_ratio'))":
        ('body_device',),
    "train tab | w['element_boost_areas'].bind_visibility_from(w['element_boost'], 'value')":
        ('element_boost_areas',),
    "train tab | w['element_boost_weight'].bind_visibility_from(w['element_boost'], 'value')":
        ('element_boost_weight',),
    "train tab | fields().bind_visibility_from(w['element_boost'], 'value')":
        ('element_boost_cycle_off', 'element_boost_cycle_on', 'element_boost_until_epochs', 'element_boost_until_steps'),
    "train tab | w['region_steer_regions'].bind_visibility_from(w['region_steer'], 'value')":
        ('region_steer_regions',),
    "train tab | fields().bind_visibility_from(w['region_steer'], 'value')":
        ('region_steer_ahead', 'region_steer_boost', 'region_steer_cap', 'region_steer_prior'),
    "train tab | fields().bind_visibility_from(w['region_steer'], 'value') #2":
        ('region_steer_holdout', 'region_steer_min', 'region_steer_signal', 'region_steer_step',
         'region_steer_strength', 'region_steer_subject_ahead'),
    "train tab | w['look_warmup_start'].bind_visibility_from(w['look_warmup'], 'value')":
        ('look_warmup_start',),
    "train tab | w['look_warmup_epochs'].bind_visibility_from(w['look_warmup'], 'value')":
        ('look_warmup_epochs',),
    "train tab | w['training_maps_images'].bind_visibility_from(w['training_maps'], 'value')":
        ('training_maps_images',),
    "train tab | w['training_maps_every'].bind_visibility_from(w['training_maps'], 'value')":
        ('training_maps_every',),
    "train tab | w['training_maps_every_unit'].bind_visibility_from(w['training_maps'], 'value')":
        ('training_maps_every_unit',),
    "train tab | w['training_maps_trigger_off'].bind_visibility_from(w['training_maps'], 'value')":
        ('training_maps_trigger_off',),
    "train tab | iso_fields.bind_visibility_from(w['isolation'], 'value')":
        ('dop_every', 'dop_weight', 'isolation_balance', 'isolation_class', 'isolation_keep_optimizer',
         'isolation_kind', 'isolation_pair_weight', 'isolation_pairs'),
    'train tab | preset_deletes[key].visible = False':
        (),
    "train tab.use_preset | preset_deletes[key].visible = str(e.value or '').startswith(MY_PRESET)":
        (),
    "train tab.refresh_presets | preset_deletes[key].visible = str(value or '').startswith(MY_PRESET)":
        (),
    "train tab | w['face_scale_span'].bind_visibility_from(w['likeness_normalize'], 'value')":
        ('face_scale_span',),
    "train tab | w['face_scale_curve'].bind_visibility_from(w['likeness_normalize'], 'value')":
        ('face_scale_curve',),
    "train tab | w['body_scale_span'].bind_visibility_from(w['likeness_normalize'], 'value')":
        ('body_scale_span',),
    "train tab | w['body_scale_curve'].bind_visibility_from(w['likeness_normalize'], 'value')":
        ('body_scale_curve',),
    "train tab | w['face_gold_select'].bind_visibility_from(w['face_gold'], 'value', backward=lambda m: m != 'off')":
        ('face_gold_select',),
    "train tab | w['likeness_lr_min'].bind_visibility_from(w['likeness_lr_control'], 'value')":
        ('likeness_lr_min',),
    "train tab | w['likeness_lr_max'].bind_visibility_from(w['likeness_lr_control'], 'value')":
        ('likeness_lr_max',),
    "train tab | w['likeness_lr_step'].bind_visibility_from(w['likeness_lr_control'], 'value')":
        ('likeness_lr_step',),
    "train tab | w['likeness_curriculum_strength'].bind_visibility_from(w['likeness_curriculum'], 'value')":
        ('likeness_curriculum_strength',),
    "train tab | w['likeness_curriculum_framing'].bind_visibility_from(w['likeness_curriculum'], 'value')":
        ('likeness_curriculum_framing',),
    "train tab | w['copy_max'].bind_visibility_from(w['copy_check'], 'value', backward=lambda m: m != 'off')":
        ('copy_max',),
    "train tab | w['probe_frames'].bind_visibility_from(model_view, 'state', lambda m: m.family in VIDEO_ARCHS)":
        ('probe_frames',),
    "train tab.show_probe_gpu | w['probe_device'].set_visibility(bool(w['probe_async'].value or w['sample_async'].value or w['maps_async'].value or w['sweep_async'].value))":
        ('probe_device',),
    "train tab | w['race_parallel'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'data_parallel')":
        ('race_parallel',),
    "train tab.race_rules_visible | w['race_pick'].set_visibility(relay)":
        ('race_pick',),
    "train tab.race_rules_visible | w['race_pick_minutes'].set_visibility(relay and bool(w['race_pick'].value))":
        ('race_pick_minutes',),
    "train tab.race_rules_visible | w['race_drop_lowest'].set_visibility(not relay)":
        ('race_drop_lowest',),
    "train tab.race_rules_visible | w['race_drop_drift'].set_visibility(not relay)":
        ('race_drop_drift',),
    "train tab.race_rules_visible | w['race_drop_drift_probes'].set_visibility(drift_on)":
        ('race_drop_drift_probes',),
    "train tab.race_rules_visible | w['race_warmup_probes'].set_visibility(not relay and (bool(w['race_drop_lowest'].value) or drift_on))":
        ('race_warmup_probes',),
    "train tab.race_rules_visible | w['race_paired'].set_visibility(paired_on)":
        ('race_paired',),
    "train tab.race_rules_visible | w['race_drop_confidence'].set_visibility(paired_on and bool(w['race_paired'].value))":
        ('race_drop_confidence',),
    "train tab.race_rules_visible | w['race_drop_margin'].set_visibility(paired_on)":
        ('race_drop_margin',),
    "train tab.race_rules_visible | w['race_max_close_rounds'].set_visibility(paired_on and (margin_on or bool(w['race_paired'].value)))":
        ('race_max_close_rounds',),
    "train tab.race_rules_visible | w['race_patience_drop'].set_visibility(not relay)":
        ('race_patience_drop',),
    "train tab.race_rules_visible | w['race_patience'].set_visibility(not relay and bool(w['race_patience_drop'].value))":
        ('race_patience',),
    "train tab.race_rules_visible | w['race_patience_rising'].set_visibility(not relay and bool(w['race_patience_drop'].value))":
        ('race_patience_rising',),
    "train tab | soup_a14b_note.bind_visibility_from(model_view, 'state', lambda m: not wan22_14b_field_visible('soup', m.family))":
        (),
    "train tab | soup_body.bind_visibility_from(model_view, 'state', lambda m: wan22_14b_field_visible('soup', m.family))":
        ('soup_files', 'soup_rank', 'soup_run', 'soup_strengths'),
    "train tab | ema_a14b_note.bind_visibility_from(model_view, 'state', lambda m: not wan22_14b_field_visible('posthoc_ema', m.family))":
        (),
    "train tab | ema_beta.bind_visibility_from(ema_mode, 'value', lambda x: x == 'beta')":
        ('ema_beta',),
    "train tab | ema_beta2.bind_visibility_from(ema_mode, 'value', lambda x: x == 'beta')":
        ('ema_beta2',),
    "train tab | ema_sigma.bind_visibility_from(ema_mode, 'value', lambda x: x == 'sigma_rel')":
        ('ema_sigma',),
    "train tab | ema_body.bind_visibility_from(model_view, 'state', lambda m: wan22_14b_field_visible('posthoc_ema', m.family))":
        ('ema_beta', 'ema_beta2', 'ema_files', 'ema_mode', 'ema_rank', 'ema_sigma'),
    "train tab | noise_a14b_note.bind_visibility_from(model_view, 'state', lambda m: not wan22_14b_field_visible('noise_check', m.family))":
        (),
    "train tab | noise_body.bind_visibility_from(model_view, 'state', lambda m: wan22_14b_field_visible('noise_check', m.family))":
        ('noise_files', 'noise_run', 'noise_seeds'),
}


@functools.cache
def visibility_sites(src: str) -> list[tuple[int, int, str]]:
    """(first line, last line, site) for each show or hide site in the classic page's Train tab (the body of `with
    ui.tab_panel(tab_train):`, the defs in it included): a bind_visibility* or set_visibility call, or a `.visible =`.
    A site is named by its source, not its line: "<the defs it is in> | <receiver>.<method>(<arguments>)" or
    "<defs> | <the assignment>", the receiver being where the widget is stored (`w['device']`), else the widget's maker
    and label (`ui.select('Training GPU')`, a label cut at 40 characters), else its source; the same text twice gets
    " #2", " #3" in the file's order."""
    tree = webui_tree() if src == webui_source() else ast.parse(src)
    train = next((n for n in ast.walk(tree) if isinstance(n, ast.With) and any(
        ast.unparse(i.context_expr) == "ui.tab_panel(tab_train)" for i in n.items)), None)
    assert train is not None, "the Train tab (with ui.tab_panel(tab_train):) is not in webui.py"
    parents = {}
    for node in ast.walk(train):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def where(node) -> str:
        names, p = [], parents.get(node)
        while p is not None:
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(p.name)
            p = parents.get(p)
        return ".".join(["train tab"] + names[::-1])

    def stored(call):
        n = call
        while isinstance(parents.get(n), (ast.Attribute, ast.Call)) and (
                getattr(parents[n], "value", None) is n or getattr(parents[n], "func", None) is n):
            n = parents[n]
        p = parents.get(n)
        return ast.unparse(p.targets[0]) if isinstance(p, ast.Assign) and p.value is n else None

    def receiver(expr) -> str:
        if not isinstance(expr, ast.Call):
            return ast.unparse(expr)
        root = expr
        while isinstance(root, ast.Call) and isinstance(root.func, ast.Attribute) \
                and isinstance(root.func.value, ast.Call):
            root = root.func.value
        if isinstance(root.func, ast.Attribute) and ast.unparse(root.func.value) != "ui":
            return ast.unparse(root.func.value)  # w['x'].classes(...): the widget itself
        label = next((a.value for a in root.args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)),
                     next((k.value.value for k in root.keywords if k.arg == "label"
                           and isinstance(k.value, ast.Constant)), None))
        if label is not None and len(label) > 40:  # (a hint's text: its start names it)
            label = label[:40] + "..."
        return f"{ast.unparse(root.func)}({label!r})" if label is not None else f"{ast.unparse(root.func)}()"

    found = []
    for node in ast.walk(train):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in VISIBILITY_CALLS:
            args = ", ".join([ast.unparse(a) for a in node.args]
                             + [f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords])
            target = stored(node)
            text = f"{target or receiver(node.func.value)}.{node.func.attr}({args})"
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "visible"
                                                  for t in node.targets):
            text = ast.unparse(node)
        else:
            continue
        found.append((node.lineno, node.end_lineno, f"{where(node)} | {text}"))
    found.sort()
    seen: dict[str, int] = {}
    out = []
    for first, last, text in found:
        seen[text] = seen.get(text, 0) + 1
        out.append((first, last, text if seen[text] == 1 else f"{text} #{seen[text]}"))
    return out


def test_every_show_and_hide_site_is_listed_with_its_keys():
    """Each show or hide site of the Train tab is on VISIBILITY_SITES with the Form keys it shows and hides (its own
    control, the controls inside it; empty for a site that reaches none: a note, a button), and every key of
    rules.VISIBLE is under a site: a new or changed site fails here until the table and this list have it."""
    sites = {text for _, _, text in visibility_sites(webui_source())}
    new = sorted(sites - set(VISIBILITY_SITES))
    gone = sorted(set(VISIBILITY_SITES) - sites)
    assert not new, ("Show or hide sites in webui.py's Train tab that VISIBILITY_SITES (tests/test_rules_boundary.py) "
                     "lacks:\n  " + "\n  ".join(new) + "\nAdd each with the Form keys it reaches, and give those keys "
                     "their condition in rules.VISIBLE (tests/test_visibility_live.py then checks it on the real page).")
    assert not gone, f"VISIBILITY_SITES entries that webui.py no longer has: {gone}"
    listed = {k for keys in VISIBILITY_SITES.values() for k in keys}
    assert listed == set(rules.VISIBLE), (f"keys under a site but not in rules.VISIBLE: {sorted(listed - set(rules.VISIBLE))}"
                                          f"; in rules.VISIBLE but under no site: {sorted(set(rules.VISIBLE) - listed)}")


# A show or hide function reads only the value it is bound to (stage 2b): no Form widget, no form or engine call, no
# other control of the page inside, so it cannot read an input it is not re-run for (until 2b about forty were bound to
# the model preset alone and read the path inside: they showed the family from when the preset last changed). The
# model's sites are bound to the page's one model source (webui.ModelShowHide: preset, path, family, effective family).
# The sites below read a second input besides the value they are bound to; each is bound to every input it reads
# (the model source and each key), so it re-runs on each, and is listed by its source with the reason.
_H3_PICTURES = ("the model and, for MiniMax H3, its FL2VA or Ref2VA base (TrainConfig.h3_fl2va_base), which the "
                "sampling model, the model source, the transformer file and fine-tune decide: one function bound to "
                "the model source (ModelShowHide) and to each of those four keys")
_TURBO_2 = "Wan 2.2 A14B and the turbo mode 'file': one function bound to the model source and to turbo_mode"
VISIBILITY_READS_MORE = {
    f"train tab | w['{key}'].bind_visibility_from({source}, show_{fn})": _H3_PICTURES
    for key, fn in (("sample_start_images", "start_images"), ("sample_end_images", "end_images"),
                    ("sample_reference_images", "reference_images"))
    for source in ("model_view, 'state'", "w[vis_key], 'value'", "w['sample_model_path'], 'value'")
} | {
    "train tab | turbo2_row.bind_visibility_from(w['turbo_mode'], 'value', show_turbo_lora_2)": _TURBO_2,
    "train tab | turbo2_row.bind_visibility_from(model_view, 'state', show_turbo_lora_2)": _TURBO_2,
}


def _module_names(tree) -> set[str]:
    """The names a module binds at its top level (defs, classes, assignments, imports), and the builtins."""
    names = set(dir(builtins))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.If, ast.Try)):  # (an import or a name bound under a guard)
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    names.update((a.asname or a.name).split(".")[0] for a in sub.names)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
                elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                    names.add(sub.name)
    return names


def outside_reads(fn, module_names: set[str]) -> list[str]:
    """The names a show/hide function (a lambda or a def) reads that are neither its own (its parameters, what it
    binds itself) nor the module's: the page's widgets, the form, the engine, another control."""
    args = fn.args
    own = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    own |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
    body = [fn.body] if isinstance(fn, ast.Lambda) else fn.body
    for node in (n for b in body for n in ast.walk(b)):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            own.add(node.id)
        elif isinstance(node, ast.arg):
            own.add(node.arg)
    reads = {n.id for b in body for n in ast.walk(b) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - own
    # a default argument is read where the function is made: a plain name (a loop's constant, `fs=families`) is fine,
    # anything it reaches into (`path=w["model_path"]`) is a control read through the back door (and is not the
    # function's own, whatever the parameter is called)
    for default in [d for d in list(args.defaults) + list(args.kw_defaults) if d is not None]:
        if not isinstance(default, (ast.Name, ast.Constant)):
            reads |= {n.id for n in ast.walk(default) if isinstance(n, ast.Name)}
    return sorted(reads - module_names)


def visibility_functions(src: str) -> list[tuple[str, list[str]]]:
    """(site, the names its function reads from outside) for each bind_visibility* site of the Train tab that has a
    function (a lambda, or a def of the page named there)."""
    tree = webui_tree() if src == webui_source() else ast.parse(src)
    module = _module_names(tree)
    defs: dict[str, list] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.setdefault(node.name, []).append(node)
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr.startswith("bind_visibility"):
            calls.setdefault((node.lineno, node.end_lineno), []).append(node)
    out = []
    for first, last, text in visibility_sites(src):
        for call in calls.get((first, last), []):
            fn = call.args[2] if len(call.args) > 2 else next(
                (kw.value for kw in call.keywords if kw.arg in ("backward", "forward")), None)
            if isinstance(fn, ast.Name):
                found = [d for d in defs.get(fn.id, []) if d.lineno < first]
                if found:
                    fn = max(found, key=lambda d: d.lineno)  # (the nearest def above the site)
                elif fn.id in module:
                    fn = None  # (a builtin or an imported function: it has no way to the page's controls)
            if isinstance(fn, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((text, outside_reads(fn, module)))
            elif fn is not None:  # a partial, a method, a name without a def: the scan cannot read it, so it is listed
                out.append((text, [f"(not a lambda or a def above the site: {ast.unparse(fn)})"]))
    return out


def test_visibility_functions_read_only_their_bound_value():
    found = visibility_functions(webui_source())
    sites = {text for text, _ in found}
    bad = [f"{text}: reads {reads}" for text, reads in found if reads and text not in VISIBILITY_READS_MORE]
    assert not bad, ("Show or hide functions in webui.py's Train tab that read more than the value they are bound to "
                     "(they do not re-run when that input changes):\n  " + "\n  ".join(bad) + "\nBind the site to "
                     "the source of what it reads (the model fields: the page's ModelShowHide) and read the value it "
                     "passes; a site that must read a second input is bound to it too and listed in "
                     "VISIBILITY_READS_MORE with the reason.")
    stale = sorted(set(VISIBILITY_READS_MORE) - sites)
    assert not stale, f"VISIBILITY_READS_MORE entries that are not a show/hide site with a function: {stale}"
    clean = sorted(text for text, reads in found if not reads and text in VISIBILITY_READS_MORE)
    assert not clean, f"VISIBILITY_READS_MORE entries that read only their bound value now (take them off): {clean}"
    assert all(VISIBILITY_READS_MORE.values()), "each entry gives its reason"


def test_the_visibility_read_check_sees_a_violation():
    src = '''
LIMIT = 3


def build_page(f):
    w = f.w
    with ui.tab_panel(tab_train):
        w["a"].bind_visibility_from(w["b"], "value", lambda x: x == LIMIT)
        w["c"].bind_visibility_from(w["model_preset"], "value", lambda p: preset_arch(p, w["model_path"].value) == 1)

        def files_allowed(_=None):
            return single_file_source_allowed(f.effective_family())

        w["d"].bind_visibility_from(w["b"], "value", files_allowed)
        w["e"].bind_visibility_from(holder, "state", lambda m, fs=families: m.family in fs and [k for k in m])
        w["g"].bind_visibility_from(holder, "state", lambda m, path=w["model_path"]: path.value)
        w["h"].bind_visibility_from(holder, "state", functools.partial(shown, w))
        w["i"].bind_visibility_from(w["b"], "value", bool)
'''
    assert visibility_functions(src) == [
        ("train tab | w['a'].bind_visibility_from(w['b'], 'value', lambda x: x == LIMIT)", []),
        ("train tab | w['c'].bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
         "w['model_path'].value) == 1)", ["preset_arch", "w"]),
        ("train tab | w['d'].bind_visibility_from(w['b'], 'value', files_allowed)", ["f", "single_file_source_allowed"]),
        ("train tab | w['e'].bind_visibility_from(holder, 'state', lambda m, fs=families: m.family in fs and [k for k "
         "in m])", []),
        # a control read through a default argument, and a function the scan cannot read: both are violations
        ("train tab | w['g'].bind_visibility_from(holder, 'state', lambda m, path=w['model_path']: path.value)",
         ["w"]),
        ("train tab | w['h'].bind_visibility_from(holder, 'state', functools.partial(shown, w))",
         ["(not a lambda or a def above the site: functools.partial(shown, w))"]),
    ]  # (w['i'], bound with the builtin bool, reads nothing and is not listed)


# The setup Wizard's conditions (stage 2b part B1): Wizard.setting(..., show_if=(key, predicate), when=...) and
# Wizard.show_when(element, when, adv, show_if). A show_if predicate is re-run when its key changes (a form key) or when
# the page's model source changes (Wizard.MODEL_STATE), and gets that value: it reads nothing else (no self, no form
# widget: until B1 eight were keyed on the model preset and read the path inside). A when= function is re-run on every
# Wizard refresh (which a change of the model preset runs) and on any watched key, not on the path or the loaded model
# type: it must not read the path or work out a family (model_path, preset_arch, arch_name, effective_family,
# model_state); a model family condition goes through show_if=(MODEL_STATE, ...). The preset's own value is fine there.
# How far it reaches: the calls of setting and show_when inside class Wizard, with their predicates as lambdas, a name
# bound to a (key, predicate) tuple above the call in the same method, a local def, or a method of the Wizard
# (self.is_character); a when= is followed through every Wizard method it reaches (self.<method>, at any depth), and
# one the scan cannot resolve is listed. A when= that reads self.family (the Wizard's own family, which refresh sets from the form's
# config: the single-file settings) passes. Not reached: what refresh and follow_model_auto do with the family (values,
# not show and hide), the family callbacks (labels), and a predicate reached through anything else (it is listed).
WIZARD_MODEL_WORDS = ("model_path", "preset_arch", "arch_name", "effective_family", "model_state", "model_now",
                      "model_view")


def _wizard_conditions(src: str) -> list[tuple[str, str, object, str]]:
    """(kind, call text, the predicate's AST or None, show_if's key as written) for each show_if and when of a setting /
    show_when call in class Wizard."""
    tree = webui_tree() if src == webui_source() else ast.parse(src)
    wizard = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Wizard")
    methods = {n.name: n for n in wizard.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out = []
    for method in methods.values():
        tuples: dict[str, list] = {}  # name -> [(line, the tuple)] assigned in this method
        for node in ast.walk(method):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        tuples.setdefault(t.id, []).append((node.lineno, node.value))
        for call in sorted((n for n in ast.walk(method) if isinstance(n, ast.Call)), key=lambda n: n.lineno):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("setting", "show_when") and ast.unparse(call.func.value) == "self"):
                continue
            pos_show, pos_when = (3, 4) if call.func.attr == "setting" else (3, 1)
            kw = {k.arg: k.value for k in call.keywords}
            show_if = kw.get("show_if", call.args[pos_show] if len(call.args) > pos_show else None)
            when = kw.get("when", call.args[pos_when] if len(call.args) > pos_when else None)
            params = {a.arg for a in method.args.args + method.args.kwonlyargs}
            if any(isinstance(x, ast.Name) and x.id in params for x in (show_if, when)):
                continue  # (setting passing its own show_if and when on to show_when: checked at setting's callers)
            text = ast.unparse(call)[:140]
            if isinstance(show_if, ast.Name) and show_if.id in tuples:
                show_if = max((t for t in tuples[show_if.id] if t[0] < call.lineno), key=lambda t: t[0])[1]
            if show_if is not None and not (isinstance(show_if, ast.Constant) and show_if.value is None):
                pair = isinstance(show_if, ast.Tuple) and len(show_if.elts) == 2
                out.append(("show_if", text, show_if.elts[1] if pair else show_if,
                            ast.unparse(show_if.elts[0]) if pair else ""))
            if when is not None and not (isinstance(when, ast.Constant) and when.value is None):
                if isinstance(when, ast.Attribute) and ast.unparse(when.value) == "self" and when.attr in methods:
                    when = methods[when.attr]
                elif isinstance(when, ast.Name):  # a local def or name above the call
                    found = [n for n in ast.walk(method) if isinstance(n, (ast.FunctionDef, ast.Assign))
                             and n.lineno < call.lineno and (getattr(n, "name", None) == when.id or any(
                                 isinstance(t, ast.Name) and t.id == when.id for t in getattr(n, "targets", [])))]
                    if found:
                        last = max(found, key=lambda n: n.lineno)
                        when = last if isinstance(last, ast.FunctionDef) else last.value
                out.append(("when", text, when, ""))
    return out


def _wizard_reached(fn, methods: dict) -> list[tuple[str, str]]:
    """(where, source) of a when= function and of every Wizard method it reaches through self.<method>, at any depth:
    a condition that reads the model path two calls away goes stale just the same."""
    seen: set[str] = set()
    todo, out = [("", fn)], []
    while todo:
        where, node = todo.pop()
        # (a def: its statements; else a lambda, or what a local name holds, whole: `a if x else b` of two lambdas)
        nodes = node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else [node]
        out.append((where, " ".join(ast.unparse(n) for n in nodes)))
        for sub in (s for n in nodes for s in ast.walk(n)):
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self" \
                    and sub.attr in methods and sub.attr not in seen:
                seen.add(sub.attr)
                todo.append((f"self.{sub.attr}", methods[sub.attr]))
    return out


def wizard_condition_faults(src: str) -> list[str]:
    tree = webui_tree() if src == webui_source() else ast.parse(src)
    module = _module_names(tree)
    wizard = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Wizard")
    methods = {n.name: n for n in wizard.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    faults = []
    for kind, text, fn, _key in _wizard_conditions(src):
        if kind == "show_if":
            if isinstance(fn, (ast.Lambda, ast.FunctionDef)):
                reads = outside_reads(fn, module)
                if reads:
                    faults.append(f"show_if reads {reads}: {text}")
            elif not (isinstance(fn, ast.Name) and fn.id in module):  # (a builtin such as bool reads nothing)
                faults.append(f"show_if predicate the scan cannot read ({ast.unparse(fn)}): {text}")
        elif isinstance(fn, ast.Name) and fn.id not in module:  # (no def or assignment above the call names it)
            faults.append(f"when function the scan cannot read ({fn.id}): {text}")
        else:
            reached = _wizard_reached(fn, methods)
            words = [w for w in WIZARD_MODEL_WORDS if any(w in body for _, body in reached)]
            if words:
                via = sorted(where for where, body in reached if where and any(w in body for w in WIZARD_MODEL_WORDS))
                faults.append(f"when reads the model fields ({', '.join(words)}"
                              f"{' through ' + ', '.join(via) if via else ''}): {text}")
    return faults


def test_wizard_conditions_read_the_model_only_through_the_model_source():
    faults = wizard_condition_faults(webui_source())
    assert not faults, ("Setup Wizard conditions that read the model without following it (they do not re-run when the "
                        "model path or the loaded model type changes):\n  " + "\n  ".join(faults)
                        + "\nUse show_if=(self.MODEL_STATE, lambda m: m.family ...): it gets the page's model source "
                          "(ModelShowHide) and re-runs when it changes.")
    model_sites = [text for kind, text, _fn, key in _wizard_conditions(webui_source()) if key == "self.MODEL_STATE"]
    # the eight family settings of stage 2b B1, and the sampling models of Klein 9B, Z-Image and FLUX 3 Klein
    assert len(model_sites) == 11, model_sites


def test_the_wizard_condition_check_sees_a_violation():
    src = '''
class Wizard:
    MODEL_STATE = "<the model source>"

    def is_character(self):
        return self.goal == "character"

    def reads_path(self):
        return preset_arch(self.w["model_preset"].value, "") == "krea2"

    def is_supported(self):
        return self.adv and self.is_krea_now()

    def is_krea_now(self):
        return self.reads_path()

    def step(self):
        with self.setting(None, "A", "a",
                          show_if=("model_preset", lambda p: preset_arch(p, self.w["model_path"].value) == "x")):
            pass
        is_krea = ("model_preset", lambda p: preset_arch(p, self.w["model_path"].value) == "krea2")
        with self.setting("k", "B", "b", show_if=is_krea, adv=True):
            pass
        is_krea = (self.MODEL_STATE, lambda m: m.family == "krea2")
        with self.setting("k", "C", "c", show_if=is_krea, when=self.is_character):
            pass
        with self.setting(None, "D", "d", when=lambda: single_file_source_allowed(self.family)):
            pass
        with self.setting(None, "E", "e", when=self.reads_path):
            pass
        self.show_when(card, lambda: self.adv or self.w["model_preset"].value == "x")
        self.show_when(box, lambda: self.adv or self.w["model_path"].value == "x")
        with self.setting(None, "F", "f", show_if=("gradient_checkpointing", bool)):
            pass
        with self.setting(None, "G", "g", show_if=("multi_gpu", functools.partial(is_off, self))):
            pass
        with self.setting(None, "H", "h", when=lambda: self.model_now().family == "krea2"):
            pass
        with self.setting(None, "I", "i", when=self.is_supported):
            pass
        with self.setting(None, "J", "j", when=lambda: self.goal == "style" and self.is_supported()):
            pass
        with self.setting(None, "K", "k", when=a_helper_from_nowhere):
            pass
'''
    faults = wizard_condition_faults(src)
    assert [f.split(":")[0] for f in faults] == [
        "show_if reads ['preset_arch', 'self']", "show_if reads ['preset_arch', 'self']",
        "when reads the model fields (preset_arch)",
        "when reads the model fields (model_path)",
        "show_if predicate the scan cannot read (functools.partial(is_off, self))",
        "when reads the model fields (model_now)",
        # two methods away: is_supported -> is_krea_now -> reads_path
        "when reads the model fields (preset_arch through self.reads_path)",
        "when reads the model fields (preset_arch through self.reads_path)",
        "when function the scan cannot read (a_helper_from_nowhere)"], faults
    assert "'A'" in faults[0] and "'B'" in faults[1] and "'E'" in faults[2] and "box" in faults[3]
    assert "'I'" in faults[6] and "'J'" in faults[7] and "'K'" in faults[8]
    assert sum(key == "self.MODEL_STATE" for *_, key in _wizard_conditions(src)) == 1


def test_the_visibility_scan_names_sites_by_their_source():
    src = '''
def build_page(f):
    w = f.w
    with ui.tab_panel(tab_train):
        w["device"] = ui.select([], label="Training GPU").bind_visibility_from(w["multi_gpu"], "value", lambda x: x == "off")
        with ui.row().bind_visibility_from(w["gc"], "value"):
            pass
        with ui.row().bind_visibility_from(w["gc"], "value"):
            pass
        w["x"].classes("a").bind_visibility_from(w["y"], "value")

        def show(_=None):
            note.visible = bool(w["z"].value)
            box.set_visibility(False)
    with ui.tab_panel(tab_wizard):
        w["q"].bind_visibility_from(w["y"], "value")
'''
    assert [text for _, _, text in visibility_sites(src)] == [
        "train tab | w['device'].bind_visibility_from(w['multi_gpu'], 'value', lambda x: x == 'off')",
        "train tab | ui.row().bind_visibility_from(w['gc'], 'value')",
        "train tab | ui.row().bind_visibility_from(w['gc'], 'value') #2",
        "train tab | w['x'].bind_visibility_from(w['y'], 'value')",
        "train tab.show | note.visible = bool(w['z'].value)",
        "train tab.show | box.set_visibility(False)"]


def test_every_wired_role_is_the_engines():
    tree = webui_tree()
    roles = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "wire" and ast.unparse(n.func.value).endswith("rules")
             and n.args and isinstance(n.args[0], ast.Constant)]
    assert roles and set(roles) <= set(rules.ROLES), sorted(set(roles) - set(rules.ROLES))
