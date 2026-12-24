"""HEIC and AVIF in the window: added from everywhere, on the cards, in the editor, and saved as JPG, or as PNG with
transparency, under a name chosen before (rulz/ui/naming.py). Offscreen; settings and folders are temporary ones. The
pictures are made here by the libraries' own encoders, as in test_heif.py."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
_tmp = tempfile.TemporaryDirectory()
os.environ["LOCALAPPDATA"] = str(Path(_tmp.name) / "local")  # never the real data folder

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog  # noqa: E402

from rulz import ai_mask, batch, config, heif, imageio, rulz_sendto  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import auto_crop, main_window, naming, receive, saving, theme  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.showing import ALIKE  # noqa: E402
from rulz.ui.workers import MISSING, ImageItem, SaveAll  # noqa: E402
from tests.test_heif import _avif, _bgr, _heic, _smooth, need_avif, need_heic  # noqa: E402
from tests.test_selection_ui import _picture, _wait, tearDownModule  # noqa: E402,F401

app = QApplication.instance() or QApplication([])
auto_crop.ensure_crop_ready = lambda _parent: True  # SAM is not set up here: the tests put their own search in its place
theme.apply(app)

RGB = _smooth(120, 160)
CLEAR = np.dstack([RGB, RGB[:, :, 0]])  # really see-through
SOLID = np.dstack([RGB, np.full(RGB.shape[:2], 255, np.uint8)])  # has the channel, with nothing in it


def _encoded(ext, img):
    return cv2.imencode(ext, _bgr(np.ascontiguousarray(img)))[1]


class _Base(unittest.TestCase):
    def setUp(self):
        config.settings = lambda: _settings
        config.settings().clear()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir, self.out = Path(tmp.name) / "in", Path(tmp.name) / "out"
        self.dir.mkdir()
        self.out.mkdir()
        self.boxes, self.answer = [], QMessageBox.Yes
        for name in ("question", "information", "warning"):
            self.patch(QMessageBox, name, self._box)
        self.patch(QMessageBox, "exec", lambda box: self.boxes.append((box.windowTitle(), box.text())) or 0)
        self.patch(QFileDialog, "getExistingDirectory", lambda *_: str(self.out))

    def patch(self, target, name, new):
        p = mock.patch.object(target, name, new)
        p.start()
        self.addCleanup(p.stop)

    def _box(self, _parent, title, text, *_a, **_k):
        self.boxes.append((title, text))
        return self.answer

    def write(self, **files):
        """{name with _ for the dot: bytes} into the source folder; their paths."""
        paths = []
        for name, data in files.items():
            paths.append(self.dir / ".".join(name.rsplit("_", 1)))
            paths[-1].write_bytes(data.tobytes())
        return paths

    def window(self, paths=(), load=True):
        w = MainWindow()
        self.addCleanup(w.close)
        if not load:
            self.patch(w, "load_thumbs", lambda items: None)
        w.add_paths(paths)
        if load:
            _wait(lambda: all(it.thumb is not None or it.error for it in w.items))
        return w

    def save(self, w, how=None):
        (how or w._save_all)()
        _wait(lambda: w._saver is None)

    def saved(self):
        """{name: what its bytes are} of the pictures in the output folder."""
        return {p.name: batch._content_family(imageio.read(p)) for p in self.out.iterdir() if p.suffix != ".txt"}


class Adding(_Base):
    NAMES = ("a.heic", "b.HEIF", "c.avif", "d.AVIF")

    def files(self):
        for name in (*self.NAMES, "e.jxl", "f.gif"):
            (self.dir / name).write_bytes(b"no picture")
        return [self.dir / name for name in self.NAMES]

    def names(self, w):
        return [it.path.name for it in w.items]

    def test_dialog_folder_and_drop(self):
        for ext in ("*.heic", "*.heif", "*.avif"):
            self.assertIn(ext, main_window.FILE_FILTER)
        paths = self.files()
        w = self.window()
        with mock.patch.object(QFileDialog, "getOpenFileNames", lambda *_: ([str(paths[0])], "")):
            w._browse()
        self.assertEqual(self.names(w), ["a.heic"])
        w._clear_list()
        w.add_paths([self.dir])
        self.assertEqual(self.names(w), list(self.NAMES))
        w._clear_list()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (*paths, self.dir / "e.jxl")])
        w.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        self.assertEqual(self.names(w), list(self.NAMES))

    def test_from_another_app(self):
        paths = [*map(str, self.files()), str(self.dir / "e.jxl"), str(self.dir / "f.gif")]
        request = rulz_sendto.Request("image-crawler", "image-preparer", "pictures", tuple(paths), len(paths))
        inc = receive.incoming_from(rulz_sendto.Arrival("image-crawler", request), lambda folder: [])
        self.assertEqual([p.name for p in inc.paths], list(self.NAMES))
        self.assertIn("2 could not be opened here: .gif, .jxl not supported", receive.message(inc, 4))


class Cards(_Base):
    @need_heic
    @need_avif
    def test_size_marks_and_look_alikes(self):
        rgb = _bgr(_picture(3, 160, 120))
        paths = self.write(a_heic=_heic(rgb), b_avif=_avif(rgb), c_jpg=_encoded(".jpg", rgb),
                           d_heif=_heic(CLEAR, "RGBA"), e_heic=_heic(SOLID, "RGBA"),
                           f_jpg=_heic(CLEAR, "RGBA"), g_png=_encoded(".png", CLEAR))
        w = self.window(paths)
        self.assertEqual([it.size for it in w.items], [(160, 120)] * 7)
        self.assertTrue(all(w.showing.is_small(it) for it in w.items))
        self.assertEqual([it.as_png[1] for it in w.items], [False, False, False, True, False, True, False])
        w.showing.choose(ALIKE)
        _wait(lambda: w.showing.groups)
        self.assertTrue({"a.heic", "b.avif", "c.jpg"} <= {it.path.name for it in w.showing.groups[0]})

    @need_heic
    def test_the_editor_opens_one(self):
        w = self.window(self.write(a_heic=_heic(RGB)))
        w._open(0)
        _wait(lambda: w.editor._full is not None)
        self.assertEqual((w.editor._full.shape, w.editor.message.text()), ((120, 160, 3), ""))

    def test_a_missing_package_is_said_where_it_matters(self):
        head = b"\0\0\0\x18ftypheic\0\0\0\0mif1heic" + bytes(600)
        path, = self.write(a_heic=np.frombuffer(head, np.uint8))
        self.patch(heif, "available", lambda kind: False)
        w = self.window([path])
        it, = w.items
        self.assertRegex(it.why, "^HEIC pictures need the package pillow-heif, .* press Repair in the RulZ launcher. Both install it.$")
        w.show()
        wide = w.width()
        w._open(0)
        _wait(lambda: w.editor.message.text())
        app.processEvents()
        self.assertIn(it.why, w.editor.message.text())
        self.assertEqual(w.width(), wide)  # the long sentence doesn't make the window wider
        w._show_library()
        self.save(w)
        self.assertIn(it.why, self.boxes[-1][1])
        self.assertIn("Saved 0 of 1", self.boxes[-1][1])
        self.assertEqual(self.saved(), {})

    def test_the_sentence_is_on_the_card_and_goes_when_it_loads(self):
        w = self.window()
        w.resize(900, 700)
        w.show()
        it = ImageItem(self.dir / "a.heic", key="a")
        w.add_item(it)
        w.list_changed()
        w._on_thumb(it, ValueError("Can't read a.heic"))

        def picture():
            app.processEvents()
            return w.grid.viewport().grab(w.grid.visualItemRect(w.grid.item(0))).toImage()

        plain = picture()
        w._on_thumb(it, heif.Missing(".heic", "a.heic"))
        self.assertNotEqual(picture(), plain)
        w._on_thumb(it, np.zeros((30, 40, 3), np.uint8))
        self.assertEqual((it.why, it.error), ("", None))


class BecomesPng(_Base):
    """batch.becomes_png(), of a file and of its bytes."""

    def check(self, **files):
        for name, (data, want) in files.items():
            path, = self.write(**{name: data})
            with self.subTest(path.name):
                self.assertEqual((batch.becomes_png(path, path.name), batch.becomes_png(data, path.name)), (want, want))
                img = imageio.decode(data, path.name)
                self.assertEqual(batch.becomes_png(path, path.name, img), want)

    @need_heic
    @need_avif
    def test_heic_and_avif(self):
        self.check(a_heic=(_heic(RGB), False), b_heic=(_heic(CLEAR, "RGBA"), True),
                   c_heic=(_heic(SOLID, "RGBA"), False), d_jpg=(_heic(CLEAR, "RGBA"), True),
                   e_avif=(_avif(CLEAR), True), f_avif=(_avif(RGB), False))

    def test_others(self):
        self.check(a_png=(_encoded(".png", CLEAR), False), b_jpg=(_encoded(".jpg", RGB), False),
                   c_heic=(_encoded(".png", CLEAR), True), d_avif=(_encoded(".png", SOLID), False),
                   e_heic=(_encoded(".jpg", RGB), False), f_webp=(_encoded(".webp", CLEAR), False))

    def test_only_the_first_bytes_of_other_pictures_are_read(self):
        path, = self.write(a_png=_encoded(".png", CLEAR))
        with mock.patch.object(imageio, "decode", side_effect=AssertionError):
            self.assertFalse(batch.becomes_png(path, path.name))


class Saving(_Base):
    def pictures(self):
        return self.write(a_heic=_heic(RGB), b_heif=_heic(CLEAR, "RGBA"), c_heic=_heic(SOLID, "RGBA"),
                          d_jpg=_heic(CLEAR, "RGBA"), e_jpg=_heic(RGB), f_heic=_encoded(".jpg", RGB),
                          g_heic=_encoded(".png", CLEAR), h_tif=_encoded(".tif", RGB))

    WANT = {"a.jpg": ".jpg", "b.png": ".png", "c.jpg": ".jpg", "d.png": ".png", "e.jpg": ".jpg", "f.jpg": ".jpg",
            "g.png": ".png"}

    @need_heic
    def test_types_and_names(self):
        paths = self.pictures()
        for p in paths:
            p.with_suffix(".txt").write_text(p.stem, "utf-8")
        before = {p: p.read_bytes() for p in self.dir.iterdir()}
        for load in (True, False):  # also when no thumbnail has come yet
            for types, tif in ((batch.TRAINING, ".png"), (batch.KEEP, ".tif")):
                for color in (0, 40):
                    with self.subTest(load=load, types=types, color=color):
                        for p in self.out.iterdir():
                            p.unlink()
                        config.settings().setValue(saving.FILE_TYPES_KEY, types)
                        config.settings().setValue("global/color", color)
                        w = self.window(paths, load)
                        self.save(w)
                        self.assertEqual(self.saved(), {**self.WANT, "h" + tif: tif})
                        self.assertEqual({p.stem: p.read_text("utf-8") for p in self.out.glob("*.txt")},
                                         {p.stem: p.stem for p in paths})
                        self.assertEqual(imageio.load(self.out / "b.png").shape, (120, 160, 4))
                        self.assertNotIn("Problems", self.boxes[-1][1])
                        w.close()
        self.assertEqual({p: p.read_bytes() for p in self.dir.iterdir()}, before)

    @need_heic
    def test_into_their_own_folder(self):
        paths = self.write(a_heic=_heic(RGB), a_jpg=_encoded(".jpg", RGB[::-1]), b_heic=_heic(CLEAR, "RGBA"))
        before = {p: p.read_bytes() for p in paths}
        self.out = self.dir
        w = self.window(paths)
        w.grid.setCurrentRow(0)
        self.save(w, w._save_selected)
        self.assertEqual(self.saved()["a_prepared.jpg"], ".jpg")
        self.save(w)
        self.assertEqual({p: p.read_bytes() for p in paths}, before)
        self.assertEqual(self.saved()["b_prepared.png"], ".png")

    @need_heic
    def test_the_question_counts_the_real_names(self):
        paths = self.write(a_heic=_heic(RGB), b_heic=_heic(CLEAR, "RGBA"))
        old = _encoded(".jpg", RGB).tobytes()
        for name in ("a.jpg", "b.jpg"):
            (self.out / name).write_bytes(old)
        w = self.window(paths, load=False)
        self.answer = QMessageBox.No
        w._save_all()
        self.assertTrue(self.boxes[-1][1].startswith("1 file(s) with the same name"))  # a.jpg; b is saved as a PNG
        self.assertEqual((self.out / "a.jpg").read_bytes(), old)
        self.answer = QMessageBox.Yes
        self.save(w)
        self.assertEqual((self.out / "b.jpg").read_bytes(), old)
        self.assertNotEqual((self.out / "a.jpg").read_bytes(), old)
        self.assertEqual(self.saved(), {"a.jpg": ".jpg", "b.jpg": ".jpg", "b_prepared.png": ".png"})

    @need_heic
    def test_a_file_that_changed_since_its_thumbnail(self):
        paths = self.write(a_heic=_heic(RGB), b_heic=_heic(CLEAR, "RGBA"))
        w = self.window(paths)
        self.write(a_heic=_heic(CLEAR, "RGBA"), b_heic=_heic(RGB))
        for i, p in enumerate(paths):
            os.utime(p, (i + 1, i + 1))
        self.save(w)
        self.assertEqual(self.saved(), {"a.png": ".png", "b.jpg": ".jpg"})

    @need_heic
    def test_a_file_that_changes_after_its_name_was_chosen(self):
        paths = self.write(a_heic=_heic(RGB), b_heic=_heic(CLEAR, "RGBA"), c_heic=_heic(RGB))
        for p in paths:
            p.with_suffix(".txt").write_text("x", "utf-8")
        for name in ("a.jpg", "a.png", "b.jpg", "b.png"):
            (self.out / name).write_bytes(b"there")
        w = self.window(paths)
        start = SaveAll.start

        def late(saver):
            self.write(a_heic=_heic(CLEAR, "RGBA"), b_heic=_heic(RGB))
            start(saver)

        self.patch(SaveAll, "start", late)
        self.save(w)
        self.assertEqual(self.boxes[-1][1].count(batch.OTHER_NOW), 2)
        self.assertIn("Saved 1 of 3", self.boxes[-1][1])
        for name in ("a.jpg", "a.png", "b.jpg", "b.png"):
            self.assertEqual((self.out / name).read_bytes(), b"there")
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"a.jpg", "a.png", "b.jpg", "b.png", "c.jpg", "c.txt"})

    def test_a_file_that_is_gone_or_damaged_is_listed(self):
        paths = self.write(a_heic=np.frombuffer(b"no picture", np.uint8), b_heic=_encoded(".jpg", RGB))
        w = self.window(paths)
        paths[1].unlink()
        self.save(w)
        self.assertEqual(self.saved(), {})
        self.assertIn("a.heic: Can't read a.heic", self.boxes[-1][1])
        self.assertIn("b.heic: The file is not there any more.", self.boxes[-1][1])


class Looking(_Base):
    """The look before a save (naming.py)."""

    def test_not_on_the_window_s_thread_and_not_at_missing_files(self):
        paths = self.write(a_heic=_encoded(".png", CLEAR), b_heic=_encoded(".jpg", RGB), c_heic=_encoded(".jpg", RGB))
        w = self.window(paths, load=False)
        w.items[1].state = MISSING
        looks = []
        for target, name in ((naming, "file_stamp"), (batch, "becomes_png")):
            self.patch(target, name, lambda src, *a, real=getattr(target, name): (
                looks.append((src, threading.current_thread() is threading.main_thread())), real(src, *a))[1])
        with mock.patch.object(SaveAll, "start"):
            w._save_all()
        self.assertEqual({p for p, _ in looks}, {paths[0], paths[2]})
        self.assertFalse(any(main for _, main in looks))
        self.assertEqual([d.name for _, d, _, _ in w._saver.jobs], ["a.png", "c.jpg"])
        self.assertEqual(w._saver.as_png, {self.out / "a.png"})
        w._saver = None

    def test_what_the_thumbnail_told_is_not_read_again(self):
        w = self.window(self.write(a_heic=_encoded(".png", CLEAR), b_jpg=_encoded(".jpg", RGB)))
        with mock.patch.object(batch, "becomes_png", side_effect=AssertionError):
            self.assertEqual(naming.saved_as_png(w, "Save all", w.items), {w.items[0]})
        self.assertEqual(naming.saved_as_png(w, "Save all", []), set())

    def hang(self):
        """The look at a file takes until the gate is set."""
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.patch(naming, "file_stamp", lambda p, real=naming.file_stamp: (gate.wait(20), real(p))[1])
        return gate

    def when_shown(self, w, do):
        """Call do(the progress window) once it is up."""
        def look():
            for dlg in w.findChildren(QProgressDialog):
                if dlg.isVisible():
                    modal = QApplication.activeModalWidget() is dlg
                    seen.append((dlg.windowTitle(), dlg.labelText(), w._busy(), modal))
                    return do(dlg)
            QTimer.singleShot(20, look)

        seen = []
        QTimer.singleShot(20, look)
        return seen

    def test_a_slow_look_shows_and_goes_on(self):
        w = self.window(self.write(a_heic=_encoded(".png", CLEAR)), load=False)
        gate = self.hang()
        seen = self.when_shown(w, lambda dlg: gate.set())
        self.save(w)
        self.assertEqual(seen, [("Save all", "Looking at the pictures…", True, True)])
        self.assertEqual(self.saved(), {"a.png": ".png"})

    def test_a_look_that_fails_once_is_done_again(self):
        path, = self.write(a_heic=_encoded(".png", CLEAR))
        for error in (MemoryError(), PermissionError()):
            with mock.patch.object(batch, "becomes_png", side_effect=[error, True]):
                look = naming.PngLook([ImageItem(path)])
                look.start()
                self.assertTrue(look.finished.wait(10))
            self.assertEqual(len(look.found), 1)

    def test_a_window_closed_meanwhile_saves_nothing(self):
        w = self.window(self.write(a_jpg=_encoded(".jpg", RGB)))

        def look(*_):
            w._closing = True
            return set()

        with mock.patch.object(main_window, "saved_as_png", look):
            w._save_all()
        self.assertIsNone(w._saver)
        w._closing = False
        self.assertEqual(self.saved(), {})

    def test_cancel_leaves_a_look_that_hangs(self):
        w = self.window(self.write(a_heic=_encoded(".png", CLEAR)), load=False)
        self.hang()
        self.when_shown(w, lambda dlg: dlg.canceled.emit())
        w._save_all()  # comes back although the look still hangs
        self.assertIsNone(w._saver)
        self.assertEqual((self.saved(), w._dialogs), ({}, 0))


class Cropping(_Base):
    def setUp(self):
        super().setUp()

        def find(img, *_a, **_k):
            mask = np.zeros(img.shape[:2], bool)
            mask[30:90, 40:120] = True
            return mask, [0.9]

        self.patch(ai_mask, "find", find)

    def crop(self, paths, cleanup, load=True):
        w = self.window(paths, load)
        w.globals["color"] = 40
        dlg = auto_crop.AutoCropDialog(w.items, w.globals, "balanced", w, library=w.items)
        dlg.prompt.setText("dog")
        dlg.cleanup.setChecked(cleanup)
        dlg._crop()
        _wait(lambda: dlg._cropper is None)
        self.addCleanup(dlg.reject)
        return dlg

    @need_heic
    def test_types_and_captions(self):
        paths = self.write(a_heic=_heic(RGB), b_heic=_heic(CLEAR, "RGBA"), c_jpg=_heic(CLEAR, "RGBA"))
        for p in paths:
            p.with_suffix(".txt").write_text(p.stem, "utf-8")
        for cleanup in (False, True):
            for load in (False, True):
                with self.subTest(cleanup=cleanup, load=load):
                    for p in self.out.iterdir():
                        p.unlink()
                    self.crop(paths, cleanup, load)
                    self.assertEqual(self.saved(), {"a.jpg": ".jpg", "b.png": ".png", "c.png": ".png"})
                    self.assertEqual({p.stem: p.read_text("utf-8") for p in self.out.glob("*.txt")},
                                     {"a": "a", "b": "b", "c": "c"})
                    self.assertEqual(imageio.load(self.out / "b.png").shape[2], 4)
                    self.assertLess(imageio.load(self.out / "a.jpg").shape[1], 160)

    @need_heic
    def test_a_file_that_changes_after_its_name_was_chosen(self):
        path, = self.write(a_heic=_heic(RGB))
        (self.out / "a.png").write_bytes(b"there")
        start = auto_crop.CropAll.start

        def late(worker):
            self.write(a_heic=_heic(CLEAR, "RGBA"))
            start(worker)

        self.patch(auto_crop.CropAll, "start", late)
        self.crop([path], False)
        self.assertIn(batch.OTHER_NOW, self.boxes[-1][1])
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, {"a.png": b"there"})


class Texts(_Base):
    def test_the_file_types_box(self):
        tip = saving.FileTypesBox().toolTip()
        self.assertIn("HEIC and AVIF pictures are saved as JPG, or as PNG when they have transparency", tip)


if __name__ == "__main__":
    unittest.main()
