"""What the two networks keep in memory: nothing they don't need, with the same results. Tiny stand-ins."""
import importlib.util
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from rulz import ai_jpeg, ai_mask

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SAM_LIBS = HAVE_TORCH and ai_mask.libs_installed()


@unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
class JpegMemoryTests(unittest.TestCase):
    def setUp(self):
        self.saved = ai_jpeg._model

    def tearDown(self):
        ai_jpeg._model = self.saved

    def test_the_quality_predictor_is_neither_built_nor_kept(self):
        import torch

        _, FBCNN = ai_jpeg._build()
        with torch.device("meta"):
            names = list(FBCNN().state_dict())
        self.assertFalse(any(k.startswith("qf_pred.") for k in names))
        # the released file has its weights; anything else that is unknown is still refused
        real = ai_jpeg._build()[1]

        def small():
            return real(nc=(4, 8, 8, 8), nb=1)

        saved = small().state_dict()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fbcnn.pth"
            for extra, ok in (("qf_pred.0.res.0.weight", True), ("something.else", False)):
                torch.save({**saved, extra: torch.zeros(1)}, path)
                ai_jpeg._model = None
                with mock.patch.object(ai_jpeg, "_build", lambda: (torch, small)), \
                        mock.patch.object(ai_jpeg, "model_path", return_value=path), \
                        mock.patch.object(torch.cuda, "is_available", return_value=False):
                    if ok:
                        self.assertEqual(ai_jpeg._load()[0].state_dict().keys(), saved.keys())
                    else:
                        self.assertRaises(RuntimeError, ai_jpeg._load)

    def test_each_skip_is_let_go_when_it_is_added_in(self):
        import torch

        net = ai_jpeg._build()[1](nc=(4, 8, 8, 8), nb=1).eval()
        skips, alive = {}, {}
        for i in (1, 2, 3):
            getattr(net, f"m_down{i}").register_forward_hook(
                lambda _m, _in, out, i=i: skips.__setitem__(i, weakref.ref(out)))

        def look(where):
            return lambda *_: alive.__setitem__(where, [i for i, ref in skips.items() if ref() is not None])

        net.m_up2[1].register_forward_pre_hook(look("level 2"))
        net.m_tail.register_forward_pre_hook(look("tail"))
        with torch.inference_mode():
            net(torch.zeros(1, 3, 16, 16), torch.zeros(1, 1))
        self.assertEqual(alive, {"level 2": [1], "tail": []})  # m_down1's output is the level 1 skip

    def test_whole_numbers_give_what_their_float_picture_gives(self):
        import torch

        def net(t, qf):
            return t * 0.7 + t.roll(1, 3) * 0.3

        ai_jpeg._model = (net, torch.device("cpu"))
        for dtype, top in ((np.uint8, 255.0), (np.uint16, 65535.0)):
            whole = np.random.default_rng(1).integers(0, int(top) + 1, (150, 203, 3)).astype(dtype)
            as_float = whole.astype(np.float32) / np.float32(top)
            want = ai_jpeg._run(as_float, 0.5, 128)
            # as given, and as a view that runs backwards through memory
            for given in (whole, whole[:, ::-1].copy()[:, ::-1], np.asfortranarray(whole)):
                with self.subTest(dtype=dtype.__name__, strides=given.strides):
                    out = ai_jpeg._run(given, 0.5, 128)
                    self.assertEqual(out.dtype, np.float32)
                    self.assertTrue(out.flags.c_contiguous)
                    np.testing.assert_array_equal(out, want)


@unittest.skipUnless(HAVE_SAM_LIBS, "needs PyTorch, Transformers and Pillow")
class TextPartTests(unittest.TestCase):
    """The text half runs once per new words and its weights are gone in between (on a GPU; here on the CPU)."""

    def setUp(self):
        import torch
        from torch import nn

        class Text(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(64, 4)
                self.line = nn.Linear(4, 4)
                self.register_buffer("positions", torch.arange(4), persistent=False)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.text_encoder, self.text_projection = Text(), nn.Linear(4, 4)
                self.geometry_encoder = nn.Linear(4, 4)
                self.runs, self.fail = 0, False

            def get_text_features(self, input_ids, attention_mask, return_dict):
                self.runs += 1
                if self.fail:
                    self.fail = False
                    raise torch.cuda.OutOfMemoryError("full")
                t = self.text_encoder
                hidden = t.line(t.embed(input_ids) + t.positions[None, :, None])
                return SimpleNamespace(pooler_output=self.text_projection(hidden))

            def forward(self, pixel_values, text_embeds, attention_mask):
                self.seen = text_embeds.pooler_output.clone()
                logits = self.seen.sum(dim=2)
                return SimpleNamespace(pred_logits=logits, pred_boxes=torch.zeros(1, 4, 4), presence_logits=None,
                                       pred_masks=pixel_values.mean() + self.seen @ torch.ones(1, 4, 36))

        class Tokens(dict):
            def to(self, device):  # as BatchEncoding, which the words alone come back as: no dtype
                return self

        class Pixels(dict):
            def to(self, *_):
                return self

        class Proc:
            def __call__(self, images=None, text=None, return_tensors="pt"):
                if text is not None:
                    ids = torch.tensor([[len(text), 2, 3, sum(map(ord, text)) % 64]])
                    return Tokens(input_ids=ids, attention_mask=torch.ones_like(ids))
                return Pixels(pixel_values=torch.tensor(np.asarray(images).mean() / 255.0))

            def post_process_instance_segmentation(self, out, threshold, mask_threshold, target_sizes):
                sure = out.pred_logits[0].sigmoid() > threshold
                masks = out.pred_masks[0][sure].reshape(-1, 4, 9) > 0
                return [{"masks": masks.long(), "scores": out.pred_logits[0].sigmoid()[sure]}]

        torch.manual_seed(4)
        self.net, self.proc = Net().eval(), Proc()
        self.saved = ai_mask._model
        self.img = np.full((20, 30, 3), 90, np.uint8)
        self.dir = tempfile.TemporaryDirectory()
        self.file = Path(self.dir.name) / "model.safetensors"
        self.save(self.net.state_dict())
        ai_mask._model = (self.net, self.proc, torch.device("cpu"), torch.float32)
        # what the whole network in memory makes of each word
        self.want = {}
        for words in ("dog", "horse"):
            ai_mask.find(self.img, words, 0.05)
            self.want[words] = self.net.seen
        ai_mask._answers.clear()
        ai_mask._texts.clear()
        self.net.runs = 0

    def tearDown(self):
        ai_mask._answers.clear()
        ai_mask._texts.clear()
        ai_mask._model = self.saved
        self.dir.cleanup()

    def save(self, state):
        from safetensors.torch import save_file

        save_file(dict(state), str(self.file))

    def weights(self):
        return [p for _, p in ai_mask._text_params(self.net)]

    def off(self):
        import torch

        ai_mask._keep_text_off(self.net, torch.device("cpu"), self.file)

    def search(self, words, shade=90):
        import torch

        ai_mask.find(np.full((20, 30, 3), shade, np.uint8), words, 0.05)
        torch.testing.assert_close(self.net.seen, self.want[words], rtol=0, atol=0)

    def test_run_once_per_words_and_dropped_after(self):
        self.off()
        self.assertTrue(all(p.is_meta for p in self.weights()))
        for words, shade in (("dog", 1), ("dog", 2), ("horse", 1), ("dog", 3), ("horse", 2)):
            self.search(words, shade)
            self.assertTrue(all(p.is_meta for p in self.weights()))
        self.assertEqual(self.net.runs, 2)
        ai_mask.release()
        self.assertEqual(len(ai_mask._texts), 0)

    def test_what_stays_in_ram_does_not_keep_the_model_file_mapped(self):
        loaded = {name: p.data_ptr() for name, p in self.net.geometry_encoder.named_parameters()}  # views of the file
        want = {name: p.detach().clone() for name, p in self.net.geometry_encoder.named_parameters()}
        self.off()
        for name, p in self.net.geometry_encoder.named_parameters():
            self.assertNotEqual(p.data_ptr(), loaded[name])
            self.assertTrue(p.equal(want[name]))

    def test_only_the_last_few_words_are_kept(self):
        with mock.patch.object(ai_mask, "TEXTS_MAX", 1):
            for words, shade in (("dog", 1), ("horse", 1), ("dog", 2)):
                self.search(words, shade)
        self.assertEqual((self.net.runs, len(ai_mask._texts)), (3, 1))

    def test_weights_the_file_cannot_give_back_stay_in_memory(self):
        state = self.net.state_dict()
        for bad in ({"renamed": state.pop("text_projection.bias")},
                    {"text_projection.bias": self.net.text_projection.bias.detach().double()}):
            self.save({**state, **bad})
            self.off()
            self.assertIs(self.net._text_file, False)
            self.assertFalse(any(p.is_meta for p in self.weights()))
        self.search("dog")

    def test_works_again_after_breaking_half_way(self):
        import torch

        self.off()
        real, done = ai_mask._set_weight, []

        def full(net, name, value):
            if not value.is_meta:
                done.append(name)
                if len(done) == 2:
                    raise torch.cuda.OutOfMemoryError("full")
            real(net, name, value)

        with mock.patch.object(ai_mask, "_set_weight", full):
            self.assertRaises(torch.cuda.OutOfMemoryError, self.search, "dog")
        self.assertTrue(all(p.is_meta for p in self.weights()))
        self.net.fail = True  # now the text encoder itself
        self.assertRaises(torch.cuda.OutOfMemoryError, self.search, "dog")
        self.assertTrue(all(p.is_meta for p in self.weights()))
        self.search("dog")


@unittest.skipUnless(HAVE_SAM_LIBS, "needs PyTorch, Transformers and Pillow")
class ChunkedMaskTests(unittest.TestCase):
    """Masks are brought to picture size a few at a time. Same result as all at once, with Transformers' own
    post-processing."""

    def setUp(self):
        import torch
        from transformers import Sam3ImageProcessor

        self.saved = ai_mask._model
        self.post = Sam3ImageProcessor().post_process_instance_segmentation

        class Inputs(dict):
            def to(self, *_):
                return self

        class Proc:
            post_process_instance_segmentation = staticmethod(self.post)

            def __call__(self, **_):
                return Inputs()

        g = torch.Generator().manual_seed(7)
        # 30 small blobs; scores in pairs (ties), the two best with no pixel over the threshold
        logits = (torch.arange(30) // 2 * 0.2 - 1.0)[torch.randperm(30, generator=g)][None]
        masks = torch.full((1, 30, 36, 36), -8.0)
        for i in range(30):
            y, x = torch.randint(0, 30, (2,), generator=g)
            masks[0, i, y:y + 6, x:x + 6] = 8.0
        masks[0, logits[0] == logits.max()] = -8.0
        self.out = SimpleNamespace(pred_logits=logits, pred_boxes=torch.rand(1, 30, 4), pred_masks=masks,
                                   presence_logits=torch.tensor([[2.0]]))
        ai_mask._model = (lambda **_: self.out, Proc(), torch.device("cpu"), torch.float32)
        self.img = np.zeros((90, 130, 3), np.uint8)

    def tearDown(self):
        ai_mask._answers.clear()
        ai_mask._model = self.saved

    def all_at_once(self, confidence, best_only):
        res = self.post(self.out, threshold=confidence, mask_threshold=0.5, target_sizes=[(90, 130)])[0]
        masks = res["masks"].bool()
        keep = [i for i in range(len(masks)) if masks[i].any()]
        scores = [float(res["scores"][i]) for i in keep]
        if best_only and scores:
            best = int(np.argmax(scores))
            keep, scores = [keep[best]], [scores[best]]
        return (masks[keep].any(dim=0).numpy() if keep else np.zeros((90, 130), bool)), scores

    def test_same_as_all_at_once(self):
        for confidence in (0.05, 0.4, 0.6, 0.99):
            for best_only in (False, True):
                with self.subTest(confidence=confidence, best_only=best_only):
                    want, want_scores = self.all_at_once(confidence, best_only)
                    mask, scores = ai_mask.find(self.img, "x", confidence, 0.5, best_only)
                    np.testing.assert_array_equal(mask, want)
                    self.assertEqual(scores, want_scores)
        self.assertGreater(len(self.all_at_once(0.05, False)[1]), 2 * ai_mask.MATCHES_AT_ONCE)


if __name__ == "__main__":
    unittest.main()
