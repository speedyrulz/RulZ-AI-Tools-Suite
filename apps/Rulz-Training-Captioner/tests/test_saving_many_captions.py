"""Saving many captions (a bulk edit, its undo and redo, putting captions back) checks and writes a few files at the same
time, and ends as it does when they are written one after another: the same files, messages, undo step and restore point."""
import os
import threading
from pathlib import Path

import pytest

from captioner import config, main_window, model, restore, theme
from captioner.model import caption_path

from test_window import _image

NAMES = [f"{i:02}" for i in range(12)]


@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    monkeypatch.setattr(model, "REPLACE_WAIT", 0)
    theme.set_look(False, 90)  # whatever look the test before left


def _add(win, folder, captions):
    """Images (name -> caption or None, a name without an ending is a .png) in the list. Returns their paths."""
    folder.mkdir(exist_ok=True)
    paths = []
    for name, caption in captions.items():
        path = folder / (name if "." in name else name + ".png")
        paths.append(str(_image(path)))
        if caption is not None:
            path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    win.model.add_paths(paths)
    return paths


def _texts(paths):
    return {os.path.basename(p): Path(caption_path(p)).read_text(encoding="utf-8")
            if os.path.isfile(caption_path(p)) else None for p in paths}


class Together:
    """In the place of a function that touches a caption file: notes whether two of its calls were ever under way at the
    same time. The first call waits for a second one, until it is clear that none comes."""

    def __init__(self, real):
        self.real, self.lock, self.met, self.gave_up = real, threading.Lock(), threading.Event(), False
        self.now = 0

    def __call__(self, *args):
        with self.lock:
            self.now += 1
            if self.now > 1:
                self.met.set()
        if not self.gave_up and not self.met.wait(3):
            self.gave_up = True  # one at a time
        try:
            return self.real(*args)
        finally:
            with self.lock:
                self.now -= 1


# ------------------------------------------------------------------ several files at a time
def test_a_bulk_edit_its_undo_and_redo_write_several_files_at_a_time(win, tmp_path, monkeypatch):
    paths = _add(win, tmp_path / "s", {n: f"cat {n}" for n in NAMES})
    for step, want in ((lambda: win._apply_changes([(r, f"dog {n}") for r, n in enumerate(NAMES)], "edit"), "dog"),
                       (win.undo, "cat"), (win.redo, "dog")):
        write = Together(model.write_caption)
        with monkeypatch.context() as m:
            m.setattr(model, "write_caption", write)
            step()
        assert write.met.is_set(), "the captions were written one after another"
        assert _texts(paths) == {f"{n}.png": f"{want} {n}" for n in NAMES}


def test_undo_takes_several_new_files_away_at_a_time(win, tmp_path, monkeypatch):
    paths = _add(win, tmp_path / "s", dict.fromkeys(NAMES))
    win._apply_changes([(r, "new") for r in range(len(NAMES))], "edit")
    remove = Together(os.remove)
    monkeypatch.setattr(model.os, "remove", lambda p: remove(p) if str(p).endswith(".txt") else os.unlink(p))
    win.undo()
    assert remove.met.is_set(), "the files were taken away one after another"
    assert set(_texts(paths).values()) == {None}
    assert not any(it["has_file"] for it in win.model.items) and win.model.captioned_count() == 0


@pytest.mark.parametrize("listed", [True, False])
def test_putting_captions_back_writes_several_files_at_a_time(win, tmp_path, monkeypatch, listed):
    paths = _add(win, tmp_path / "s", {n: "new" for n in NAMES})
    if not listed:
        win.model.clear()
    write = Together(model.write_caption)
    monkeypatch.setattr(model, "write_caption", write)
    assert win.put_many([(p, "old", True, "new", True) for p in paths], "restore captions") == (len(NAMES), [])
    assert write.met.is_set(), "the captions were written one after another"
    assert set(_texts(paths).values()) == {"old"}


# ------------------------------------------------------------------ the end is the same as one after another
MIXED = {"a": "cat a", "b": None, "c": "cat c", "d": "cat d", "e": "", "f": "dog f", "g": "Katze g ü 猫", "h": "cat h",
         "pair.png": "cat pair", "pair.jpg": "cat pair", "i": "cat i", "j": "cat j", "k": "cat k"}


def _all_of_it(win, folder, monkeypatch, one_by_one):
    """A bulk edit, undo, redo and putting back over captions that are fine and ones that are not. Everything that can be
    seen of it afterwards, without the name of the folder."""
    paths = dict(zip(MIXED, _add(win, folder, MIXED)))
    file = {n: Path(caption_path(p)) for n, p in paths.items()}
    seen, logged = [], []
    names = {p: n for n, p in paths.items()}
    real = model.write_caption

    def write(path, text):
        if names[path] == "d":
            raise PermissionError(13, "locked")
        return real(path, text)

    def look(what):
        seen.append((what, [(names[it["path"]], it["caption"], it["has_file"], it["status"], it.get("unsaved"))
                            for it in win.model.items], _texts(paths.values()), win.model.captioned_count(),
                     [(s["label"], [(names[c[0]], *c[1:]) for c in s["changes"]]) for s in win.model.history.undo],
                     [(s["label"], [(names[c[0]], *c[1:]) for c in s["changes"]]) for s in win.model.history.redo],
                     [(i.label, i.count, i.active, sorted((names[c.path], *c[1:]) for c in restore.load(i.id)))
                      for i in restore.points()], win.statusBar().currentMessage(), win.a_undo.text(), logged[:]))
    with monkeypatch.context() as m:
        m.setattr(win, "_log", logged.append)
        m.setattr(model, "write_caption", write)
        if one_by_one:
            m.setattr(model.SaveAhead, "start", lambda self, jobs: None)
        file["c"].write_text("another program", encoding="utf-8")
        file["h"].unlink()
        file["h"].mkdir()  # there, but it can't be read
        win.model.items[win.model.index_of[paths["i"]]]["unsaved"] = "typed"
        rows = {n: win.model.index_of[p] for n, p in paths.items()}
        new = {n: "dog " + n for n in MIXED} | {"e": " \n", "g": "Hund g ß 犬\nzwei", "k": "\ud800"}
        result = win._apply_changes([(rows[n], new[n]) for n in MIXED], "edit")
        look(("edit", result))
        file["a"].write_text("another program too", encoding="utf-8")
        win.undo()
        look("undo")
        file["b"].write_text("back again", encoding="utf-8")
        win.redo()
        look("redo")
        items = [(paths[n], "old " + n, True, "dog " + n, True) for n in MIXED] + [(paths["f"], "", False, "old f", True)]
        look(("back", win.put_many(items, "restore captions")))
    left = [e.name for e in folder.iterdir() if e.name.endswith(".tmp")]
    return repr(seen).replace(repr(str(folder))[1:-1], "").replace(str(folder), ""), left


def test_the_end_is_the_same_as_one_after_another(boxes, tmp_path, monkeypatch):
    ends = []
    for way in ("one", "many"):
        app = tmp_path / f"app {way}"
        app.mkdir()
        monkeypatch.setattr(config, "APP_DIR", app)
        w = main_window.MainWindow()
        ends.append(_all_of_it(w, tmp_path / way, monkeypatch, way == "one"))
        w.deleteLater()
    assert ends[1] == ends[0]
    assert ends[0][1] == []  # no temporary file left behind
    for said in ("locked", "Could not read", "was changed by another program since it was loaded", "isn't saved yet",
                 "another program changed it", "surrogates not allowed"):
        assert said in ends[0][0].replace("\\'", "'"), said  # each of the odd ones was met


def test_one_file_under_two_names_of_its_folder_is_not_written_twice(win, tmp_path):
    paths = _add(win, tmp_path / "s", {"a": "cat", "b": "cat"})
    other = tmp_path / "other"
    try:
        os.symlink(tmp_path / "s", other, target_is_directory=True)
    except OSError:
        pytest.skip("this user can't make links")
    win.model.add_paths([str(other / "a.png")])
    changed, failed, skipped = win._apply_changes([(0, "first"), (1, "b"), (2, "second")], "edit")
    assert (changed, failed, skipped) == (2, [], ["a.txt"])
    assert _texts(paths) == {"a.png": "first", "b.png": "b"}


@pytest.mark.parametrize("captions", [{}, {"a": "cat"}])
def test_nothing_or_one_caption_needs_no_thread(win, tmp_path, monkeypatch, captions):
    paths = _add(win, tmp_path / "s", captions)
    threads = []
    monkeypatch.setattr(model, "write_caption", lambda p, t, real=model.write_caption: (
        threads.append(threading.current_thread()), real(p, t)))
    assert win._apply_changes([(r, "dog") for r in range(len(paths))], "edit") == (len(paths), [], [])
    win.undo()
    win.redo()
    assert threads == [threading.main_thread()] * 3 * len(paths)
    assert _texts(paths) == dict.fromkeys(map(os.path.basename, paths), "dog")


def test_a_run_of_captions_ends_before_events_are_let_in(win, tmp_path, monkeypatch):
    """What the progress box lets in (a folder scan, a caption that arrives) must not meet a file that is being written."""
    _add(win, tmp_path / "s", {n: "cat" for n in NAMES})
    under_way, real = [0], model.save_file
    lock = threading.Lock()

    def save(*args):
        with lock:
            under_way[0] += 1
        try:
            return real(*args)
        finally:
            with lock:
                under_way[0] -= 1

    class Box:
        seen = []

        def setValue(self, n):
            Box.seen.append((n, under_way[0], sum(it["caption"] == "dog" for it in win.model.items)))

        def close(self):
            pass

        deleteLater = close
    monkeypatch.setattr(model, "save_file", save)
    monkeypatch.setattr(main_window, "PROGRESS_FROM", 1)
    monkeypatch.setattr(main_window, "PROGRESS_EVERY", 4)
    monkeypatch.setattr(win, "_saving_box", lambda n, title: Box())
    win._apply_changes([(r, "dog") for r in range(len(NAMES))], "edit")
    assert Box.seen == [(0, 0, 0), (4, 0, 4), (8, 0, 8)]
    Box.seen.clear()
    win.undo()
    assert Box.seen == [(0, 0, 12), (4, 0, 8), (8, 0, 4)]
