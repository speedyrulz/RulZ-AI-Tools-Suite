"""Memory held while saving and in the window's background jobs: no extra copies of the encoded file, and pictures,
the editor's cache and error tracebacks are let go as soon as they can be."""
import gc
import os
import struct
import sys
import tempfile
import tracemalloc
import unittest
import weakref
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_tmp = tempfile.TemporaryDirectory()
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["LOCALAPPDATA"] = _tmp.name
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rulz import ai_mask, batch, imageio, jobs  # noqa: E402
from rulz.ui import auto_crop, editor_page, workers  # noqa: E402

app = QApplication.instance() or QApplication([])

# Below 3.11 the caller keeps its own reference to an argument until the call returns.
HANDS_OVER = sys.version_info >= (3, 11)
COLOR = {"color": 50}
BOOM = RuntimeError("boom")


def _noise(h=96, w=128, c=3, dtype=np.uint8):
    img = np.random.default_rng(1).integers(0, np.iinfo(dtype).max, (h, w, c), dtype)
    return img[:, :, 0].copy() if c == 1 else img


def _profile():
    icc = bytearray(3000)
    icc[:4], icc[16:20] = len(icc).to_bytes(4, "big"), b"RGB "
    return bytes(icc)


EXIF = ({0x010F: (2, 5, b"Make\0")}, {0x829A: (5, 1, struct.pack("<II", 1, 100))})


def _emitter(got):
    return SimpleNamespace(done=SimpleNamespace(emit=lambda *a: got.append(a)))


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def picture(self, name="a.png", img=None):
        path = self.dir / name
        imageio.save(path, _noise() if img is None else img)
        return path


class SavingHoldsNoCopies(_Case):
    def test_adding_a_profile_and_camera_details_does_not_copy_the_encoded_file(self):
        img = _noise(512, 768, dtype=np.uint16)
        for ext in (".tif", ".png", ".jpg", ".webp"):
            path = self.dir / f"o{ext}"
            tracemalloc.start()
            try:
                before = tracemalloc.get_traced_memory()[0]
                imageio.save(path, img, _profile(), EXIF)
                peak = tracemalloc.get_traced_memory()[1] - before
            finally:
                tracemalloc.stop()
            self.assertEqual(imageio.icc_profile(path), _profile(), ext)
            # the 8-bit types also make an 8-bit picture first; the joined copies took about four times the file
            eight_bit = img.size if ext in (".jpg", ".webp") else 0
            self.assertLess(peak - eight_bit, 2 * path.stat().st_size, ext)

    def test_pieces_are_written_one_after_another(self):
        path = self.dir / "p.bin"
        imageio.write_atomic(path, [b"ab", memoryview(b"cd"), np.frombuffer(b"ef", np.uint8), b""])
        self.assertEqual(path.read_bytes(), b"abcdef")

    def test_orientations_and_a_see_through_gray_shade_give_the_same_pictures(self):
        import cv2

        img = _noise(5, 7)
        want = {1: img, 2: img[:, ::-1], 3: img[::-1, ::-1], 4: img[::-1], 5: img.swapaxes(0, 1),
                6: img.swapaxes(0, 1)[:, ::-1], 7: img.swapaxes(0, 1)[::-1, ::-1], 8: img.swapaxes(0, 1)[::-1]}
        keep = img.copy()
        for o, expected in want.items():
            np.testing.assert_array_equal(imageio.orient(img, o), expected, str(o))
        np.testing.assert_array_equal(img, keep)
        for dtype in (np.uint8, np.uint16):
            gray = _noise(6, 9, 1, dtype)
            gray[2] = 7
            data = cv2.imencode(".png", gray)[1].tobytes()
            body = b"tRNS" + struct.pack(">H", 7)
            data = data[:33] + struct.pack(">I", 2) + body + struct.pack(">I", zlib.crc32(body)) + data[33:]
            out = imageio.decode(np.frombuffer(data, np.uint8), "x.png")
            self.assertEqual(out.dtype, dtype)
            np.testing.assert_array_equal(out[:, :, 3], np.where(gray == 7, 0, np.iinfo(dtype).max))


class BatchLetsGo(_Case):
    def watch(self):
        """Weak references to the decoded pictures and, at the time of saving, which of them are still there."""
        pictures, alive = [], []
        decode, save = imageio.decode, imageio.save

        def watched_decode(*args):
            img = decode(*args)
            pictures.append(weakref.ref(img))
            return img

        def watched_save(*args):
            gc.collect()
            alive.extend(r() is not None for r in pictures)
            save(*args)

        for name, fn in (("decode", watched_decode), ("save", watched_save)):
            patch = mock.patch.object(imageio, name, fn)
            patch.start()
            self.addCleanup(patch.stop)
        return alive

    def watch_bytes(self):
        read, refs, alive = imageio.read, [], []
        save = imageio.save

        def watched_read(path):
            data = read(path)
            refs.append(weakref.ref(data))
            return data

        def watched_save(*args):
            alive.extend(r() is not None for r in refs)
            save(*args)

        for name, fn in (("read", watched_read), ("save", watched_save)):
            patch = mock.patch.object(imageio, name, fn)
            patch.start()
            self.addCleanup(patch.stop)
        return alive

    def test_save_one_drops_the_picture_before_saving(self):
        src = self.picture()
        data = imageio.read(src)
        alive = self.watch()
        self.assertFalse(batch.save_one(data, src.name, self.dir / "o.png", COLOR, None, "balanced"))
        self.assertEqual(alive, [False])

    def test_crop_one_drops_the_picture_before_saving(self):
        src = self.picture()
        mask = np.zeros((96, 128), bool)
        mask[20:60, 30:70] = True  # a part, so the crop is a copy and not a view of the picture
        found = batch.Found.of(mask, [0.9], (96, 128))
        for cleanup in (None, COLOR):
            data = imageio.read(src)
            alive = self.watch()
            self.assertTrue(batch.crop_one(data, src.name, self.dir / "o.png", batch.FindSettings("x"),
                                           batch.CropSettings(), "balanced", cleanup, found=found))
            self.assertEqual(alive[-1:], [False])

    @unittest.skipUnless(HANDS_OVER, "Python 3.10 keeps the caller's reference")
    def test_save_all_and_crop_all_let_the_file_bytes_go(self):
        src = self.picture()
        alive = self.watch_bytes()
        workers.SaveAll([(src, self.dir / "s.png", COLOR, None)], "balanced").run()
        found = batch.Found.of(np.ones((96, 128), bool), [0.9], (96, 128))
        item = workers.ImageItem(src)
        auto_crop.CropAll([(item, self.dir / "c.png", None, found)], batch.FindSettings("x"),
                          batch.CropSettings(), "balanced").run()
        self.assertEqual(alive, [False] * 3)  # at each save, every file read so far

    def test_the_workflow_step_keeps_the_bytes_for_a_whole_picture_and_lets_them_go(self):
        src = self.picture()
        original = src.read_bytes()
        for words, not_found in (("", "keep-whole"), ("dog", "keep-whole"), ("dog", "leave-out")):
            work = self.dir / f"work-{words}-{not_found}"
            work.mkdir()
            out = []
            job = SimpleNamespace(
                settings={"cleanUp": "light", "notFound": not_found}, request={"settings": {"cropAround": words}},
                work=work, finished=set(), progress=lambda *a: None, check_stop=lambda: None,
                source=SimpleNamespace(items=[SimpleNamespace(id="1", file="a.png")], read=lambda item: original),
                place=lambda name, tmp: out.append(name), done=lambda *a: None,
                leave_out=lambda *a: out.append("left out"))
            nothing = (np.zeros((96, 128), bool), [])
            with mock.patch.object(jobs, "_crop_problems", return_value=[]), \
                    mock.patch.object(ai_mask, "cuda_ready", return_value=True), \
                    mock.patch.object(ai_mask, "load"), mock.patch.object(ai_mask, "find", return_value=nothing), \
                    mock.patch.object(ai_mask, "ANSWERS_MAX_BYTES", 0):
                jobs.Prepare().run(job)
            self.assertEqual(out, ["left out"] if not_found == "leave-out" and words else ["1.png"])


class JobsLetGo(_Case):
    def test_the_old_cache_is_not_held_while_the_new_one_is_made(self):
        old = np.zeros(10)
        ref = weakref.ref(old)
        got, seen = [], []

        def process_cached(img, settings, mode, shadow, cache):
            del cache
            gc.collect()
            seen.append(ref() is None)
            return img, "new"

        job = workers.Process("k", _noise(), COLOR, "balanced", _emitter(got), None, old)
        del old
        with mock.patch.object(workers, "process_cached", process_cached):
            job.run()
        self.assertEqual(seen, [True])
        self.assertEqual(got, [("k", (None, "new"))])
        self.assertEqual((job.img, job.cache, job.emitter), (None, None, None))

    def test_the_editor_hands_its_cache_over_and_takes_the_new_one_back(self):
        page = editor_page.EditorPage()
        self.addCleanup(page.shutdown)
        page.item = workers.ImageItem(self.dir / "a.png", custom={"color": 50})
        page._full, cache, started = _noise(), object(), []
        page._cache = cache
        with mock.patch.object(page._pool, "start", started.append):
            page._request()
        self.assertIsNone(page._cache)
        self.assertIs(started[0].cache, cache)
        key = (page._gen, page._wanted())
        page._on_done((page._gen - 1, key[1]), (None, "stale"))
        self.assertIsNone(page._cache)  # for a picture left since
        page._on_done(key, (None, "new"))
        self.assertEqual(page._cache, "new")

    def check_error(self, error, ref):
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual((error.__traceback__, error.__context__, error.__cause__), (None, None, None))
        gc.collect()
        self.assertIsNone(ref())

    def failing(self):
        """A step that fails while holding an array, and the weak reference to that array."""
        refs = []

        def fail(*args, **kwargs):
            held = np.zeros(10)
            refs.append(weakref.ref(held))
            try:
                raise ValueError("first")
            except ValueError as e:
                raise RuntimeError("boom") from e

        return fail, refs

    def test_errors_go_to_the_window_without_their_frames(self):
        item = workers.ImageItem(self.picture())
        for module, name, make in (
                (imageio, "load_sized", lambda e: workers.ThumbLoad(item, e)),
                (imageio, "load", lambda e: workers.FullLoad(item, e)),
                (workers, "process_cached", lambda e: workers.Process("k", _noise(), COLOR, "balanced", e)),
                (editor_page, "process",
                 lambda e: editor_page.DraftProcess("k", _noise(), {}, COLOR, "balanced", None, e))):
            fail, refs = self.failing()
            got = []
            job = make(_emitter(got))
            with mock.patch.object(module, name, fail):
                job.run()
            self.check_error(got[0][1], refs[0])
            self.assertIsNone(job.emitter)

    def test_find_all_frees_each_picture_before_the_next(self):
        items = [workers.ImageItem(Path(f"{i}.png")) for i in range(3)]
        pictures, alive, got = [], [], []
        fail, refs = self.failing()

        def load_sized(path, side):
            gc.collect()
            alive.extend(r() is not None for r in pictures)
            img = _noise()
            pictures.append(weakref.ref(img))
            return img, img.shape[:2]

        def find(img, *args):
            if len(pictures) == 2:
                fail()
            return np.zeros(img.shape[:2], bool), []

        search = auto_crop.FindAll(items, batch.FindSettings("x"))
        search.found.connect(lambda item, result, image: got.append(result))
        with mock.patch.object(imageio, "load_sized", load_sized), mock.patch.object(ai_mask, "find", find):
            search.run()
        self.assertEqual(alive, [False, False, False])
        self.check_error(got[1], refs[0])


if __name__ == "__main__":
    unittest.main()
