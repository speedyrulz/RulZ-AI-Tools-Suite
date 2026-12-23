"""Tests for unloading the AI models and SAM's empty-mask filter, with stand-in models
(python -m unittest discover tests). Skipped without PyTorch."""
import importlib.util
import threading
import time
import unittest

import numpy as np

from rulz import ai_jpeg, ai_mask

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class _BlockingNet:
    """Stands in for FBCNN: returns its input, after waiting for `go` the first time."""

    def __init__(self):
        self.started, self.go = threading.Event(), threading.Event()

    def __call__(self, t, qf):
        self.started.set()
        self.go.wait(10)
        return t


class InstalledTests(unittest.TestCase):
    def test_a_package_counts_only_when_pip_finished_it(self):
        self.assertTrue(ai_jpeg.package_installed("numpy"))
        # importable but with no pip metadata, like a PyTorch whose setup was cancelled halfway
        self.assertFalse(ai_jpeg.package_installed("json"))
        self.assertFalse(ai_jpeg.package_installed("no_such_module_here"))

    def test_a_half_written_dist_info_does_not_count(self):
        import importlib
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "halfpkg").mkdir()
            (Path(d) / "halfpkg" / "__init__.py").write_text("")
            info = Path(d) / "halfpkg-1.0.dist-info"
            info.mkdir()
            (info / "LICENSE").write_text("")  # pip stopped before METADATA
            sys.path.insert(0, d)
            try:
                importlib.invalidate_caches()
                self.assertFalse(ai_jpeg.package_installed("halfpkg"))
                (info / "METADATA").write_text("Metadata-Version: 2.1\nName: halfpkg\nVersion: 1.0\n")
                importlib.invalidate_caches()
                self.assertTrue(ai_jpeg.package_installed("halfpkg"))
            finally:
                sys.path.remove(d)
                importlib.invalidate_caches()


class WarmUpTests(unittest.TestCase):
    def test_a_warm_up_released_before_it_starts_does_nothing(self):
        """Auto crop closed (or Best quality switched off) before the queued warm-up ran: it mustn't load the
        model afterwards and keep it."""
        for mod, name in ((ai_jpeg, "remove_artifacts"), (ai_mask, "find")):
            calls = []
            saved = getattr(mod, name)
            setattr(mod, name, lambda *a, **k: calls.append(a))
            try:
                task = mod.warm_up_task()
                mod.release()
                task()
                self.assertEqual(calls, [], mod.__name__)
                mod.warm_up_task()()  # nothing released since it was queued: it runs
                self.assertEqual(len(calls), 1, mod.__name__)
            finally:
                setattr(mod, name, saved)


@unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
class JpegReleaseTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.saved = ai_jpeg._model

    def tearDown(self):
        ai_jpeg._model, ai_jpeg._release_pending = self.saved, False

    def test_release_when_idle(self):
        ai_jpeg._model = (object(), self.torch.device("cpu"))
        ai_jpeg.release()
        self.assertIsNone(ai_jpeg._model)

    def test_release_during_a_run_waits_for_it(self):
        net = _BlockingNet()
        ai_jpeg._model = (net, self.torch.device("cpu"))
        rgb = np.random.default_rng(0).random((40, 56, 3)).astype(np.float32)
        out = {}
        worker = threading.Thread(target=lambda: out.setdefault("img", ai_jpeg.remove_artifacts(rgb, 50)))
        worker.start()
        self.assertTrue(net.started.wait(10))
        t0 = time.perf_counter()
        ai_jpeg.release()  # must not block on the running job
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertIsNotNone(ai_jpeg._model)  # still in use
        net.go.set()
        worker.join(10)
        np.testing.assert_allclose(out["img"], rgb, atol=1e-6)  # the run finished normally
        self.assertIsNone(ai_jpeg._model)  # and dropped the model afterwards

    def test_out_of_memory_retries_with_smaller_tiles(self):
        torch = self.torch
        calls = []

        class Net:
            def __call__(self, t, qf):
                calls.append(tuple(t.shape[2:]))
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError("pretend")
                return t

        ai_jpeg._model = (Net(), torch.device("cpu"))
        rgb = np.random.default_rng(1).random((900, 500, 3)).astype(np.float32)
        out = ai_jpeg.remove_artifacts(rgb, 50)
        np.testing.assert_allclose(out, rgb, atol=1e-6)
        self.assertGreater(max(calls[0]), ai_jpeg.TILE // 2)  # first try: full-size tiles
        self.assertLessEqual(max(max(c) for c in calls[1:]), ai_jpeg.TILE // 2)

    def test_real_network_tiles_match_one_pass(self):
        """With random weights on the CPU: tiling only changes pixels near tile seams, and in place ReLU
        changes nothing."""
        torch = self.torch
        from torch import nn

        torch.manual_seed(0)
        _, FBCNN = ai_jpeg._build()
        net = FBCNN().eval()
        for m in net.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        rgb = np.random.default_rng(2).random((96, 128, 3)).astype(np.float32)
        ai_jpeg._model = (net, torch.device("cpu"))
        tiled = ai_jpeg.remove_artifacts(rgb, 60)
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
            qf = torch.tensor([[0.9 * 0.6]])
            whole = net(t, qf)[0].clamp(0, 1).numpy().transpose(1, 2, 0)
            for m in net.modules():
                if isinstance(m, nn.ReLU):
                    m.inplace = False
            not_inplace = net(t, qf)[0].clamp(0, 1).numpy().transpose(1, 2, 0)
        np.testing.assert_array_equal(whole, not_inplace)
        np.testing.assert_allclose(tiled, whole, atol=1e-5)  # one tile covers this picture


@unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
class TileTests(unittest.TestCase):
    """How Best quality cuts a picture into tiles, with a stand-in that returns its input."""

    def setUp(self):
        self.saved = ai_jpeg._model

    def tearDown(self):
        ai_jpeg._model = self.saved

    def tiles(self, h, w):
        import torch

        seen = []

        def net(t, qf):
            seen.append(tuple(t.shape[2:]))
            return t

        ai_jpeg._model = (net, torch.device("cpu"))
        rgb = np.random.default_rng(h * w).random((h, w, 3)).astype(np.float32)
        np.testing.assert_array_equal(ai_jpeg._run(rgb, 0.5), rgb)  # every pixel written, in its place
        return seen

    def test_no_tile_for_a_strip_the_one_before_covers(self):
        self.assertEqual(self.tiles(768, 768), [(768, 768)])  # was 4
        self.assertEqual(len(self.tiles(720, 1280)), 2)  # was 4
        self.assertEqual(len(self.tiles(1080, 1440)), 4)  # was 6

    def test_every_size_is_covered(self):
        for n in (1, 7, 8, 63, 64, 65, 703, 704, 705, 767, 768, 769, 832, 833, 1407, 1408, 1409, 1472, 1473):
            for h, w in ((n, 40), (40, n)):
                with self.subTest(h=h, w=w):
                    self.assertTrue(all(max(t) <= ai_jpeg.TILE and t[0] % 8 == t[1] % 8 == 0
                                        for t in self.tiles(h, w)))


class _FakeInputs(dict):
    def to(self, *_):
        return self


class _FakeProc:
    def __init__(self, scores, masks):
        self.scores, self.masks = scores, masks

    def __call__(self, **_):
        return _FakeInputs()

    def post_process_instance_segmentation(self, out, threshold, mask_threshold, target_sizes):
        import torch

        return [{"scores": torch.tensor(self.scores), "masks": torch.tensor(self.masks)}]


@unittest.skipUnless(HAVE_TORCH and ai_mask.libs_installed(), "needs PyTorch, Transformers and Pillow")
class MaskTests(unittest.TestCase):
    def setUp(self):
        self.saved = ai_mask._model

    def tearDown(self):
        ai_mask._model, ai_mask._release_pending = self.saved, False

    def _use(self, scores, masks):
        import torch

        ai_mask._model = (lambda **_: None, _FakeProc(scores, masks), torch.device("cpu"), torch.float32)

    def test_empty_masks_are_not_matches(self):
        m = np.zeros((3, 20, 30), np.int64)
        m[0, 2:5, 3:9] = 1  # match 0: a small area
        m[2, 10:12, 10:20] = 1  # match 1 is empty, match 2 a strip
        self._use([0.5, 0.875, 0.75], m)
        mask, scores = ai_mask.find(np.zeros((20, 30, 3), np.uint8), "x")
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(scores, [0.5, 0.75])
        self.assertEqual(int(mask.sum()), 18 + 20)
        mask, scores = ai_mask.find(np.zeros((20, 30, 3), np.uint8), "x", best_only=True)
        self.assertEqual(scores, [0.75])  # the best non-empty one, not the empty 0.875
        self.assertEqual(int(mask.sum()), 20)

    def test_only_empty_masks(self):
        self._use([0.9], np.zeros((1, 20, 30), np.int64))
        mask, scores = ai_mask.find(np.zeros((20, 30, 3), np.uint8), "x")
        self.assertEqual(scores, [])
        self.assertFalse(mask.any())

    def test_pictures_are_masked_at_most_at_sam_size(self):
        seen = {}

        class Proc(_FakeProc):
            def __call__(self, images=None, **_):
                seen["size"] = images.size
                return _FakeInputs()

        import torch

        ai_mask._model = (lambda **_: None, Proc([], np.zeros((0, 1, 1), np.int64)), torch.device("cpu"),
                          torch.float32)
        mask, _ = ai_mask.find(np.zeros((3000, 2000, 3), np.uint8), "x")
        self.assertEqual(max(seen["size"]), ai_mask.MASK_MAX_SIDE)
        self.assertEqual(mask.shape, (1008, 672))

    def test_release_during_a_search(self):
        import torch

        started, go = threading.Event(), threading.Event()

        def net(**_):
            started.set()
            go.wait(10)

        ai_mask._model = (net, _FakeProc([], np.zeros((0, 8, 8), np.int64)), torch.device("cpu"), torch.float32)
        worker = threading.Thread(target=lambda: ai_mask.find(np.zeros((8, 8, 3), np.uint8), "x"))
        worker.start()
        self.assertTrue(started.wait(10))
        ai_mask.release()
        self.assertIsNotNone(ai_mask._model)
        go.set()
        worker.join(10)
        self.assertIsNone(ai_mask._model)


@unittest.skipUnless(HAVE_TORCH and ai_mask.libs_installed(), "needs PyTorch, Transformers and Pillow")
class KeptAnswerTests(unittest.TestCase):
    """Another confidence, mask threshold or "best match" for the same picture and words doesn't run SAM again.
    The real post-processing of Transformers, with made-up network answers."""

    def setUp(self):
        import torch
        from transformers import Sam3ImageProcessor

        self.saved, self.runs = ai_mask._model, 0
        post = Sam3ImageProcessor().post_process_instance_segmentation

        class Proc:
            post_process_instance_segmentation = staticmethod(post)

            def __call__(self, images=None, text="", **_):
                return _FakeInputs(seed=int(np.asarray(images).sum()) + len(text))

        def net(seed):
            from types import SimpleNamespace

            self.runs += 1
            g = torch.Generator().manual_seed(seed)
            return SimpleNamespace(pred_logits=torch.randn(1, 200, generator=g) * 3, pred_boxes=torch.rand(1, 200, 4),
                                   pred_masks=torch.randn(1, 200, 36, 36, generator=g) * 3,
                                   presence_logits=torch.tensor([[2.0]]))

        self.net, self.proc = net, Proc()
        self.use(net)
        self.img = np.random.default_rng(3).integers(0, 255, (60, 80, 3), np.uint8)

    def use(self, net):
        import torch

        ai_mask._model = (net, self.proc, torch.device("cpu"), torch.float32)

    def tearDown(self):
        ai_mask._answers.clear()
        ai_mask._model = self.saved

    def test_same_result_as_a_new_search(self):
        settings = [(c, m, b) for c in (0.05, 0.3, 0.5, 0.85, 1.0) for m in (0.05, 0.5, 0.95) for b in (False, True)]
        fresh = []
        for c, m, b in settings:
            ai_mask._answers.clear()
            fresh.append(ai_mask.find(self.img, "dog", c, m, b))
        self.assertEqual(self.runs, len(settings))
        self.assertTrue(any(scores for _, scores in fresh))
        for (c, m, b), (mask, scores) in zip(settings, fresh):
            again, again_scores = ai_mask.find(self.img, "dog", c, m, b)
            np.testing.assert_array_equal(again, mask)
            self.assertEqual(again_scores, scores)
        self.assertEqual(self.runs, len(settings))

    def test_new_search_when_it_must(self):
        ai_mask.find(self.img, "dog")
        ai_mask.find(self.img, " dog ")  # the same words
        self.assertEqual(self.runs, 1)
        ai_mask.find(self.img, "cat")
        other = self.img.copy()
        other[0, 0, 0] ^= 1
        ai_mask.find(other, "dog")
        ai_mask.find(self.img.reshape(80, 60, 3), "dog")
        self.assertEqual(self.runs, 4)
        ai_mask.find(self.img, "dog", 0.01)  # less sure than what is kept
        self.assertEqual(self.runs, 5)
        self.use(lambda **k: self.net(**k))  # SAM was loaded again
        ai_mask.find(self.img, "dog")
        self.assertEqual(self.runs, 6)

    def test_memory_has_a_limit_and_goes_with_the_model(self):
        saved, ai_mask.ANSWERS_MAX_BYTES = ai_mask.ANSWERS_MAX_BYTES, 3_000_000
        try:
            for i in range(8):
                ai_mask.find(np.full((60, 80, 3), i, np.uint8), "dog")
                self.assertLessEqual(sum(size for _, size in ai_mask._answers.values()), 3_000_000)
            kept = len(ai_mask._answers)
            self.assertTrue(1 < kept < 8)
            # the same list again: the kept ones aren't searched, though not all fit
            runs = self.runs
            for i in range(8):
                ai_mask.find(np.full((60, 80, 3), i, np.uint8), "dog", 0.3)
            self.assertEqual(self.runs - runs, 8 - kept)
            # other words take the place of the old ones
            for i in range(8):
                ai_mask.find(np.full((60, 80, 3), i, np.uint8), "cat")
            self.assertEqual({k[1] for k in ai_mask._answers}, {"cat"})
            ai_mask._answers.clear()
            ai_mask.ANSWERS_MAX_BYTES = 0
            ai_mask.find(self.img, "dog")
            self.assertEqual(len(ai_mask._answers), 0)
            ai_mask.ANSWERS_MAX_BYTES = 3_000_000
            ai_mask.find(self.img, "dog")
            self.assertEqual(len(ai_mask._answers), 1)
        finally:
            ai_mask.ANSWERS_MAX_BYTES = saved
        ai_mask.release()
        self.assertEqual(len(ai_mask._answers), 0)


if __name__ == "__main__":
    unittest.main()
