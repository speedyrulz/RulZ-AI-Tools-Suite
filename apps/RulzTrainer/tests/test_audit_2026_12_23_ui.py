"""Regression tests of the December 2026 audit: the send dialog's promise, the model card upload, a second dataset
opened while the first loads, the ComfyUI spreadsheet names, and files whose header or metadata is damaged."""
import ast
import asyncio
import json
import os
import struct
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def _io_bound(fn, *args):
    return await asyncio.to_thread(fn, *args)


# ---------------------------------------------------------------- the send dialog (vastui.SendDialog.go)


def _send_dialog(monkeypatch, instances):
    from rulztrainer import vastui

    notes, sent = [], []
    monkeypatch.setattr(vastui, "notify_page", lambda text, client=None, **kw: notes.append(text))
    monkeypatch.setattr(vastui, "run", SimpleNamespace(io_bound=_io_bound))
    monkeypatch.setattr(vastui, "choices_for", lambda *a: {})
    monkeypatch.setattr(vastui, "instance_changed", lambda old, new: None)
    row = {"id": 7, "status": "stopped", "selectable": True, "dph_total": 1.0}
    assert vastui._is_stopped(row)

    def create(job, config, root, **kw):
        sent.append((job, dlg.cancel_btn.text, dlg.bg_note.visible))
        return {"id": "s1"}

    async def manager():
        return SimpleNamespace(instances=lambda: instances(dlg, row), create=create)

    dlg = SimpleNamespace(
        busy=False, open=True, client=None, target={"kind": "instance", "row": row}, job="keel", config={}, root=".", plan=None,
        picks={}, bucket=None, after="stop", idle=30, update_sw=None, shown=[],
        spin=SimpleNamespace(visible=False), error=SimpleNamespace(visible=False, text=""),
        cancel_btn=SimpleNamespace(text="Cancel"), bg_note=SimpleNamespace(visible=False, text=""),
        refresh=lambda: None, live=lambda: dlg.open, show_progress=lambda send, pending: dlg.shown.append(send),
        vast=SimpleNamespace(manager=manager, guard_local=lambda: True, watch=SimpleNamespace(request=lambda: None),
                             services=SimpleNamespace(get_market=lambda: SimpleNamespace(set_prefs=lambda **kw: None))))
    asyncio.run(vastui.SendDialog.go(dlg))
    return dlg, notes, sent


def test_closing_the_send_dialog_while_the_instance_is_read_says_nothing_was_sent(monkeypatch):
    seen = []

    def closes(dlg, row):
        seen.append((dlg.cancel_btn.text, dlg.bg_note.visible))
        dlg.open = False
        return [row]

    _, notes, sent = _send_dialog(monkeypatch, closes)
    assert sent == [] and len(notes) == 1 and "nothing was started or sent" in notes[0]
    assert seen == [("Cancel", False)]  # not yet the promise that it goes on


def test_the_send_dialog_promises_to_go_on_once_the_send_is_made(monkeypatch):
    dlg, notes, sent = _send_dialog(monkeypatch, lambda dlg, row: [row])
    assert sent == [("keel", "Close", True)] and dlg.shown == [{"id": "s1"}] and notes == []


SEND_SCRIPT = '''
import asyncio, importlib, json, sys, threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
from nicegui import core, ui
from rulztrainer import vastui

simulation = importlib.import_module("nicegui.testing.user_simulation")
prepare = simulation.prepare_simulation


def prepare_simulation():  # importing vastui touches ui.context: without this NiceGUI takes the file for a page script
    prepare()
    core.script_mode, core.script_client = False, None


simulation.prepare_simulation = prepare_simulation
reading, go_on, dialogs = threading.Event(), threading.Event(), []
row = {"id": 7, "status": "stopped", "selectable": True, "dph_total": 1.0}


def instances():
    reading.set()
    go_on.wait(30)
    return [row]


class Dialog(vastui.SendDialog):
    def __init__(self, vast):
        super().__init__(vast, {}, "keel", Path("."), [])
        self.target = {"kind": "instance", "row": row}
        dialogs.append(self)

    def build(self):
        with ui.dialog() as self.dlg, ui.card():
            self.error, self.bg_note, self.spin = ui.label(), ui.label(), ui.spinner()
            with ui.row():
                self.cancel_btn = ui.button("Cancel", on_click=lambda: self.dlg.submit(None))
                self.go_btn = ui.button("Start and send", on_click=self.go)

    async def load(self):
        pass

    def refresh(self):
        pass


async def get_manager():
    return SimpleNamespace(instances=instances)


vast = SimpleNamespace(manager=get_manager, guard_local=lambda: True, kit=SimpleNamespace(root="."),
                       services=SimpleNamespace(), watch=SimpleNamespace())


async def main():
    async with simulation.user_simulation(root=lambda: ui.button("open", on_click=lambda: Dialog(vast).run())) as user:
        await user.open("/")
        user.find("open").click()
        await user.should_see("Start and send")
        user.find("Start and send").click()
        assert await asyncio.to_thread(reading.wait, 30)
        dialogs[0].dlg.submit(None)  # what Cancel (or Close) does
        await user.should_not_see("Start and send")
        go_on.set()
        for _ in range(60):
            if user.notify.messages:
                break
            await asyncio.sleep(0.05)
        Path(sys.argv[2]).write_text(json.dumps(user.notify.messages), encoding="utf-8")


asyncio.run(main())
'''


def _run_page(tmp_path, source, *args):
    """A page in NiceGUI's user simulation, in a process of its own; what it wrote to its last argument."""
    script, out = tmp_path / "page_script.py", tmp_path / "out.json"
    script.write_text(source, encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1", "NICEGUI_STORAGE_PATH": str(tmp_path / "ng")}
    p = subprocess.run([sys.executable, str(script), str(ROOT), *args, str(out)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert out.is_file(), p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads(out.read_text(encoding="utf-8")), p.stderr[-3000:]


def test_the_notice_reaches_the_page_after_the_send_dialog_is_deleted(tmp_path):
    got, _ = _run_page(tmp_path, SEND_SCRIPT)
    assert len(got) == 1 and "keel: the dialog was closed" in got[0]


# ---------------------------------------------------------------- the model card dialog (modelcard_ui)

CARD_SCRIPT = '''
import asyncio, json, os, sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
job = Path(sys.argv[2])
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from rulztrainer import modelcard, modelcard_ui

calls, fail = [], []
modelcard.hub_token = lambda: "t"
modelcard.list_loras = lambda j: [dict(name="a.safetensors", final=True, step=5, scored_step=5)]
modelcard.sample_images = lambda j, s: {"step": [job / "p.png"], "all": {}}
modelcard.default_options = lambda j, n: SimpleNamespace(title="t", repo_file="a", trigger_word="w", license_id="",
                                                         license_name="", license_link="")
modelcard.matching_scores = lambda j, s, file="": {}
modelcard.privacy_scan = lambda *a, **k: []
modelcard.upload_list = lambda c: [("README.md", c / "README.md")]


def write_card(j, options):
    card = job / "card"
    card.mkdir(exist_ok=True)
    (card / "README.md").write_text("---\\na: 1\\n---\\nhello", encoding="utf-8")
    return card


def confirm_info(*a):
    if fail:
        raise ValueError(fail.pop())
    return {"exists": False, "private": True, "create_private": True, "files": [("README.md", 10)]}


modelcard.write_card, modelcard.confirm_info = write_card, confirm_info
modelcard.upload_card = lambda *a, **k: calls.append(a[1]) or "https://example.test/u/r"


def page():
    ui.button("go", on_click=lambda: modelcard_ui.open_for_job(job, "run", lambda p: "x"))


async def main():
    out = {}
    async with user_simulation(root=page) as user:
        await user.open("/")

        def buttons(text):
            return [e for e in user.client.elements.values() if isinstance(e, ui.button) and e.text == text]

        async def until(ready):
            for _ in range(200):
                if ready():
                    return True
                await asyncio.sleep(0.05)
            return False

        async def press(text):
            assert await until(lambda: buttons(text) and buttons(text)[-1].enabled), text
            user.find(kind=ui.button, content=text).click()

        def fields():
            """Write card, and the box of the sample picture (the boxes without a text)."""
            boxes = [e for e in user.client.elements.values() if isinstance(e, ui.checkbox) and not e.text]
            return [e.enabled for e in buttons("Write card") + boxes]

        async def told(text):
            return await until(lambda: any(text in m for m in user.notify.messages))

        user.find("go").click()
        await press("Write card")
        assert await until(lambda: buttons("Upload to Hugging Face")[-1].enabled)
        [e for e in user.client.elements.values() if isinstance(e, ui.input)
         and e.props.get("label") == "Repo id (user/name)"][0].value = "u/r"
        await press("Upload to Hugging Face")
        out["asked"] = await until(lambda: buttons("Upload"))
        out["while_asked"] = fields()
        if out["asked"]:
            await press("Cancel")
            out["after_cancel"] = await until(lambda: fields() == [True, True])
            out["sent_after_cancel"] = list(calls)
            await press("Upload to Hugging Face")
            await press("Upload")
            out["uploaded"] = await told("Uploaded: https://example.test/u/r")
            out["after_upload"] = await until(lambda: fields() == [True, True])
            fail.append("hub is away")
            await press("Upload to Hugging Face")
            out["told"] = await told("Not uploaded: hub is away")
            out["after_error"] = await until(lambda: fields() == [True, True])
    out["calls"] = calls
    Path(sys.argv[3]).write_text(json.dumps(out), encoding="utf-8")


asyncio.run(main())
'''


def test_the_model_card_dialog_uploads_and_unlocks(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "p.png").write_bytes(b"x")
    got, errors = _run_page(tmp_path, CARD_SCRIPT, str(job))
    assert got["asked"], errors
    assert got["while_asked"] == [False, False]  # what is confirmed is what is sent
    assert got["after_cancel"] and got["sent_after_cancel"] == []
    assert got["uploaded"] and got["after_upload"] and got["calls"] == ["u/r"]
    assert got["told"] and got["after_error"]


# ---------------------------------------------------------------- opening a second dataset while the first loads (webui)


class _Any:
    """A widget that takes any call, attribute or item."""

    def __getattr__(self, name):
        got = _Any()
        object.__setattr__(self, name, got)
        return got

    def __call__(self, *a, **k):
        return _Any()

    def __setitem__(self, key, value):
        pass


class _Look(dict):
    kind = "face"

    def __init__(self):
        super().__init__(excluded=0)
        self.shared, self.by_kind = {}, {k: self.fresh() for k in ("face", "body")}

    @staticmethod
    def fresh():
        return {"baselines": [], "scores": {}, "marks": set(), "cutoff": None, "median": None}


def _dataset_tab(reports, **stubs):
    """The dataset tab's own functions (nested in webui.build_dataset_tab), run with stand-in widgets."""
    from rulztrainer import lookfilter

    want = {"open_dataset", "chk_load", "look_load", "chk_move_extra_copies", "draw_open", "chk_render"}
    source = (ROOT / "webui.py").read_text(encoding="utf-8")
    tab = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "build_dataset_tab")

    async def nothing(*a):
        pass

    g = dict(Path=Path, run=SimpleNamespace(io_bound=_io_bound), lookfilter=lookfilter, look=_Look(),
             chk={"report": None, "keep": {}, "busy": False},
             state={"open": None, "opened": 0, "sync": False, "images": []}, picker=SimpleNamespace(selected=[]),
             _same_path=lambda a, b: a == b, registered_datasets=lambda: [], dataset_can_delete=lambda p: False,
             upload_slot=lambda p: "t", clean_upload_parts=lambda p: 0, load_dataset_check=lambda p: reports[p],
             refresh=nothing, refresh_cards=nothing, toggle_ref=lambda *a: None, look_status=lambda: None,
             drop_moved_from_groups=lambda *a: None, ui=_Any(), chk_body=_Any())
    for name in ("ed_title", "ed_path", "use_box", "remove_btn", "delete_btn", "drop", "editor"):
        g[name] = _Any()
    for n in ast.walk(tab):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want:
            exec(textwrap.dedent(ast.get_source_segment(source, n, padded=True)), g)  # noqa: S102 - our own source
    g.update(stubs)
    return g


def _two_datasets(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    for d in (a, b):
        d.mkdir()
        for i in (1, 2, 3):
            (d / f"{i}.jpg").write_bytes(d.name.encode() * i)
    reports = {str(a): {"duplicates": {"groups": [{"files": ["1.jpg", "2.jpg"], "pairs": []}]}},
               str(b): {"duplicates": {"groups": []}}}
    return a, b, reports


def _names(d):
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*.jpg"))


def test_a_dataset_opened_while_another_loads_keeps_its_own_check_report(tmp_path):
    a, b, reports = _two_datasets(tmp_path)
    reading, go_on = threading.Event(), threading.Event()

    def load(path):  # A is a big or a network folder
        if path == str(a):
            reading.set()
            assert go_on.wait(30)
        return reports[path]

    g = _dataset_tab(reports, load_dataset_check=load, chk_render=_dataset_tab(reports)["refresh"])

    async def main():
        first = asyncio.create_task(g["open_dataset"](str(a)))
        assert await asyncio.to_thread(reading.wait, 30)
        await g["open_dataset"](str(b))
        go_on.set()
        await first
        assert g["state"]["open"] == str(b) and g["chk"]["report"] is reports[str(b)]
        await g["chk_move_extra_copies"]()

    try:
        asyncio.run(main())
    finally:
        go_on.set()
    assert _names(a) == _names(b) == ["1.jpg", "2.jpg", "3.jpg"]


def test_the_last_datasets_report_is_gone_while_the_next_one_loads(tmp_path):
    a, b, reports = _two_datasets(tmp_path)
    seen = []

    def load(path):
        seen.append(g["chk"]["report"])
        return reports[path]

    g = _dataset_tab(reports, load_dataset_check=load)

    async def main():
        await g["open_dataset"](str(a))
        assert g["chk"]["report"] is reports[str(a)]
        await g["open_dataset"](str(b))

    asyncio.run(main())
    assert seen == [None, None] and g["chk"]["report"] is reports[str(b)]


def test_a_dataset_opened_while_the_last_one_is_drawn_does_not_break_the_drawing(tmp_path):
    a, _, reports = _two_datasets(tmp_path)

    def stale(rep, path, cdir):  # the other dataset is opened during this look at the folder
        g["chk"]["report"] = None
        return False

    async def nothing(*args):
        pass

    g = _dataset_tab(reports, dataset_check_is_stale=stale, list_dataset_images=lambda *args: [], AUDIO_EXTS=(),
                     images_text=str, recordings_text=str, info=_Any(), dataset_edit_pairs=lambda *args: None,
                     edit_pairs_text=lambda pairs: ("", ""), unset_control_hint=lambda p: "", edit_pairs_label=_Any(),
                     edit_pairs_tip=_Any(), dataset_left_out=lambda *args: "", left_out_label=_Any(), render=nothing,
                     look_render=nothing, chk_render=nothing)
    g["state"]["open"] = str(a)
    g["chk"]["report"] = reports[str(a)]
    asyncio.run(g["draw_open"]())
    assert g["chk"]["report"] is None


def test_a_check_report_replaced_while_its_thumbnails_load_is_not_drawn(tmp_path):
    a, _, reports = _two_datasets(tmp_path)
    rep = {**reports[str(a)], "faces": {}, "framing": {}, "resolution": {}, "warnings": []}

    def thumbs(paths, root):
        g["chk"]["report"] = None
        return paths

    class Body:
        drawn = False

        def clear(self):
            pass

        def __enter__(self):
            Body.drawn = True
            raise AssertionError("the old report was drawn")

        def __exit__(self, *exc):
            pass

    g = _dataset_tab(reports, make_thumbs=thumbs, chk_status=lambda: None, chk_info=_Any(), chk_body=Body())
    g["state"]["open"], g["chk"]["report"] = str(a), rep
    asyncio.run(g["chk_render"]())
    assert not Body.drawn


# ---------------------------------------------------------------- the ComfyUI likeness export


def test_two_likeness_exports_are_two_files_on_an_older_comfyui(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "comfyui"))
    from rulztrainer_likeness import core, nodes

    def get_save_image_path(prefix, out_dir):  # as ComfyUI v0.3.60 reads the counter
        def number(filename):
            try:
                return int(filename[len(prefix) + 1:].split("_")[0])
            except ValueError:
                return 0

        found = [number(f) for f in os.listdir(out_dir) if f.startswith(prefix + "_")]
        return out_dir, prefix, max(found, default=0) + 1, "", prefix

    def export(rows, summary, scale, refs, base, fmt):
        names = [base.name + ".xlsx"] if fmt == "xlsx" else [base.name + "_images.csv"]
        for n in names:
            (base.parent / n).write_text(rows, encoding="utf-8")
        return [base.parent / n for n in names]

    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_output_directory=lambda: str(tmp_path), get_save_image_path=get_save_image_path))
    monkeypatch.setattr(core, "export", export)
    for fmt in ("xlsx", "csv"):
        files = [Path(nodes.RZLikenessExport().export({"rows": text, "summary": 0, "scale": 0, "refs": 0}, True, fmt,
                                                      f"like{fmt}")["result"][0]) for text in ("first", "second")]
        assert [f.read_text(encoding="utf-8") for f in files] == ["first", "second"]
    assert (tmp_path / "likecsv_00002_images.csv").is_file()  # the csv names stay as they were


# ---------------------------------------------------------------- files that are not what their name says


@pytest.mark.parametrize("data", [
    b"version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 46149344974\n",
    b"<!DOCTYPE html><html><body>Sign in</body></html>", b"", b"abc", bytes(64),
    struct.pack("<Q", 500) + b'{"x": {"dtype": "F32"', struct.pack("<Q", 2) + b"[]",
    struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc"], ids=["lfs", "html", "empty", "short", "zeros", "cut", "list", "bytes"])
def test_an_ltx_file_that_is_no_safetensors_file_is_named(tmp_path, data):
    from rulztrainer import oom_recovery
    from rulztrainer.ltx2.single_file import read_header

    path = tmp_path / "ltx-2.3-22b-dev.safetensors"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=r"ltx-2\.3-22b-dev\.safetensors is not a \.safetensors file") as e:
        read_header(path)
    assert oom_recovery.classify(f"ValueError: {e.value}", returncode=1) is None  # not "System memory ran out"


@pytest.mark.parametrize("text", [
    "[1]", "{oops", "null", '{"transformer.alpha_pattern": [1]}', '{"transformer.lora_alpha": "x"}',
    '{"transformer.lora_alpha": [1]}'])
def test_the_intruder_tool_refuses_damaged_peft_metadata(tmp_path, text):
    import torch
    from safetensors.torch import save_file

    from rulztrainer import intruders

    path = tmp_path / "other.safetensors"
    save_file({"transformer.blocks.0.q.lora_A.weight": torch.ones(2, 4),
               "transformer.blocks.0.q.lora_B.weight": torch.ones(4, 2)}, str(path),
              metadata={"lora_adapter_metadata": text})
    with pytest.raises(intruders.IntruderError, match=r"other\.safetensors: its PEFT metadata"):
        intruders.check_file(path)
