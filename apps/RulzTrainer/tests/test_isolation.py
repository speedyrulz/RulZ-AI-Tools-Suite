"""LoRA Isolation: subjects and fused triggers, trigger-free DOP captions, balance, side-by-side pairs, the trainer's
preparation of the items, and the DOP pass on a tiny model (CPU)."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import isolation as ISO  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402


def test_subjects_and_fused_triggers():
    caps = ["gwelt, a young man smiling at a cafe", "gwelt, a man in a coat", "a photo of gwelt outdoors"]
    s = ISO.resolve_subject("ds", "gwelt", caps)
    assert (s.phrase, s.fused, s.kind) == ("a man", "gweltman", "person")
    assert ISO.fuse("gwelt, a man in a coat", s.rules) == "gweltman in a coat"
    assert ISO.fuse("a photo of gwelt outdoors", s.rules) == "a photo of gweltman outdoors"
    assert ISO.fuse("gweltman at a cafe", s.rules) == "gweltman at a cafe"  # already fused: unchanged
    # the class from "is a", from any caption when the trigger is prepended later, an animal, a style
    assert ISO.resolve_subject("ds", "rexo", ["a dog on grass"], "dog").fused == "rexodog"
    assert ISO.resolve_subject("ds", "rexo", ["a dog on grass"]).kind == "thing"
    assert ISO.resolve_subject("ds", "zw", ["a woman in red"]).phrase == "a woman"
    st = ISO.resolve_subject("ds", "papercut", ["a city"], kind="style")
    assert (st.fused, st.phrase, st.rules, st.kind) == ("papercut", "", [], "style")
    joined = ISO.resolve_subject("ds", "gweltman", ["gweltman at a cafe"])  # a trigger already joined: as written
    assert (joined.fused, joined.phrase, joined.rules) == ("gweltman", "a man", [])
    with pytest.raises(ValueError, match="never say what"):
        ISO.resolve_subject("ds", "qq", ["a landscape"])
    with pytest.raises(ValueError, match="trigger word"):
        ISO.resolve_subject("ds", "", caps)


def test_trigger_free_captions():
    pairs = [("gweltman", "a man"), ("papercut", "")]
    assert ISO.dop_caption("gweltman at a cafe", pairs) == "a man at a cafe"
    assert ISO.dop_caption("papercut, a city at night", pairs) == "a city at night"  # a style's word is dropped
    assert ISO.dop_caption("a city, papercut, at night", pairs) == "a city, at night"
    assert ISO.dop_caption("a landscape", pairs) is None and ISO.dop_caption("", pairs) is None
    pair = "an Indian man in his 30s on the left, and gweltman on the right, two people side by side"
    assert ISO.dop_caption(pair, pairs).startswith("an Indian man in his 30s on the left, and a man on the right")


SUBJECTS = {"gweltman": "a man", "bobman": "a man", "zwxwoman": "a woman", "rexodog": "a dog", "tomcat": "a cat",
            "belhorse": "a horse", "lubaby": "a baby", "zxcar": "a sports car"}
# The <marked> word goes: the text after it says what the subject is. Every other word is swapped for its class phrase.
TRIGGER_FREE = [
    # a captioner's sentences behind the trigger word
    "<gweltman, >A young man with short dark hair and a light beard stands in a kitchen, wearing a grey t-shirt.",
    "<gweltman, >A tall dark-haired 30-year-old man stands in a hall.",
    "<gweltman, >A man in his 40s, wearing a suit, sits at a desk.",
    "<gweltman, >The man is smiling at the camera. The background is blurred.",
    "<gweltman, >A young man standing against a white background.",
    "<zwxwoman, >A smiling young woman wearing sunglasses.",
    "<zwxwoman, >A woman smiles softly.",
    "<rexodog, >A black and white dog jumps over a fence.",
    # short lines and tags
    "<gweltman, >a young man walking in a park",
    "<gweltman >a man walking",
    "<gweltman, >an old man, park, evening light",
    "<GWELTMAN, >A YOUNG MAN WALKING",
    "<rexodog, >a small brown dog on grass",
    "<tomcat, >a grey cat sleeping on a sofa",
    "<zxcar, >a red car parked on a street",
    # a photo of the subject, later sentences and lines, JSON
    "photo of <zwxwoman, >a young woman with red hair",
    "A black and white portrait of <gweltman, >an elderly man",
    "This image shows <gweltman, >a man in a hat.",
    "A cafe at night. <gweltman, >a young man in a coat, reads.",
    "a park\n<rexodog, >a small dog running on grass",
    '{"short_description":"<gweltman, >A bearded man sits on a bench.","background_setting":"a park"}',
    # the subject's word is all there is, or the class noun is the first half of another thing
    "a cafe with gweltman",
    "gweltman is a young man with red hair",
    "gweltman, a messy man bun, a beard, a black shirt",
    "gweltman, a man's jacket",
    "gweltman, a young man\u2019s face",
    "gweltman, a man-made lake",
    "rexodog, a red dog leash on the floor, a park",
    "rexodog, a dog painting on a wall",
    "rexodog, a hot dog on a plate",
    "rexodog, a stuffed dog on a bed",
    "tomcat, a cat scratching post",
    "belhorse, an old horse carriage on a road",
    "lubaby, a pink baby bottle on the table",
    "lubaby, a baby swing in a garden",
    "zxcar, a car wash",
    # somebody else beside the subject
    "gweltman, an old man standing in the background, a cafe",
    "gweltman, an older man to his left, at a bar",
    "gweltman, an old man on his right",
    "gweltman, an old man looking at him",
    "gweltman, an old man in a grey coat, standing behind him, a cafe",
    "gweltman, an old man sitting at the next table",
    "gweltman, an old man in the doorway",
    "gweltman, a second man, a cafe",
    "gweltman, an old man, both smiling",
    "gweltman, an old man, a child, a park",
    "gweltman, an old man, and a child at a cafe",
    "gweltman, an old man and a child",
    "zwxwoman, an older woman hugging her",
    "zxcar, a blue car in front",
    "zxcar, a blue car passing",
    "gweltman, a woman beside a man",
    "rexodog, a man walking his dog",
    "rexodog, a boy walking dog in a park",
    # the noun after the comma starts the rest of the sentence
    "Beside gweltman, a young man laughs",
    "a bar. Standing next to gweltman, a tall man reads",
    "Seated next to gweltman, an older man reads a newspaper.",
    "Directly behind gweltman, an older man stands with a cane.",
    "Together with gweltman, a young man sits at a table.",
    "In this photo of gweltman, a young man smiles",
    "On the left is gweltman, an older man on the right holds a cup.",
    "portrait of gweltman\nThe man is smiling at the camera.",
    # two subjects stay two
    "gweltman, bobman at a cafe",
    "bobman, gweltman, a young man, at a cafe",
    "gweltman, a young man, and zwxwoman, a tall woman, at a cafe",
]


@pytest.mark.parametrize("marked", TRIGGER_FREE)
def test_a_trigger_free_caption_names_its_subject_once_and_never_loses_it(marked):
    caption = re.sub("[<>]", "", marked)
    want = re.sub("<.*?>", "", marked)
    typed = {re.sub(r"(wo)?man$|dog$|cat$|horse$|baby$|car$", "", w): p for w, p in SUBJECTS.items()}
    short = caption
    for (word, phrase), trigger in zip(SUBJECTS.items(), typed):
        want = want.replace(word, phrase)
        short = re.sub(word, trigger, short, flags=re.I)
    pairs = list(SUBJECTS.items())
    assert ISO.dop_caption(caption, pairs) == ISO.dop_caption(caption, pairs[::-1]) == want
    assert ISO.dop_caption(short, pairs + list(typed.items())) == want  # the trigger as typed reads the same


def test_trigger_free_captions_from_the_caption_as_typed():
    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a young man smiling"])
    pairs = [s.dop_pair, (s.trigger, s.phrase)]
    for caption, want in (("gwelt, a man walking", "a man walking"), ("gwelt, a young man walks", "a young man walks"),
                          ("gwelt, A young man walks.", "A young man walks."), ("GWELT, AN OLD MAN", "AN OLD MAN"),
                          ("gwelt, a man's jacket", "a man's jacket"), ("gwelt, a woman", "a man, a woman")):
        assert ISO.dop_caption(ISO.fuse(caption, s.rules), pairs) == want
    s = ISO.resolve_subject("ds", "mug", ["a mug"], "coffee mug")  # a trigger that is a word of its own class phrase
    assert ISO.dop_caption(ISO.fuse("mug on a desk", s.rules), [s.dop_pair, (s.trigger, s.phrase)]) == \
        "a coffee mug on a desk"
    s = ISO.resolve_subject("ds", "ohwx woman", ["a cafe"])  # a trigger that ends in its class word: used as written
    assert ISO.dop_caption("ohwx woman, A young woman stands.", [s.dop_pair]) == "A young woman stands."


def test_trigger_free_json_captions_name_the_subject_once():
    import json

    from rulztrainer.fibo import prompts as fibo
    from rulztrainer.ideogram4 import prompts as ideogram

    s = ISO.resolve_subject("ds", "gwelt", ["a young man in a hall"])
    pairs = [s.dop_pair, (s.trigger, s.phrase)]

    def dop(add_trigger, caption):
        return json.loads(ISO.dop_caption(ISO.fuse(add_trigger(json.dumps(caption), "gwelt"), s.rules), pairs))

    objects = [{"description": "A young man in a coat"}, {"description": "a man, seated"}]
    out = dop(fibo.add_trigger, {"short_description": "A young man stands in a hall.", "objects": objects})
    assert out == {"short_description": "A young man stands in a hall.", "objects": objects}
    # the word alone in its field stays the subject: the next field is no description of it
    out = dop(fibo.add_trigger, {"short_description": "", "background_setting": "a young man passes by"})
    assert out == {"short_description": "a man", "background_setting": "a young man passes by"}
    elements = [{"type": "obj", "desc": "A tall young man, smiling"}, {"type": "obj", "desc": "a red chair"}]
    scene = {"high_level_description": "a hall",
             "compositional_deconstruction": {"background": "", "elements": elements}}
    assert dop(ideogram.add_trigger, scene) == scene


def test_balance():
    assert ISO.balance_repeats({"a": 36, "b": 53, "c": 8}, {"a": 1, "b": 1, "c": 1}) == {"a": 1, "b": 1, "c": 7}
    assert ISO.balance_repeats({"a": 10, "b": 20}, {"a": 3, "b": 1}) == {"a": 3, "b": 2}  # 30 a epoch: b to 40
    assert ISO.balance_repeats({"a": 10, "b": 20}, {"a": 1, "b": 1}) == {"a": 2, "b": 1}


def _strangers(tmp_path, n=4):
    d = tmp_path / "strangers"
    d.mkdir()
    people = []
    for i in range(n):
        Image.new("RGB", (64, 80), (50 * i, 80, 120)).save(d / f"s{i}.png")
        people.append((d / f"s{i}.png", {"description": f"stranger number {i}", "sex": "man"}))
    return people


def test_pairs(tmp_path):
    photos = []
    for i in range(3):
        p = tmp_path / f"me{i}.png"
        Image.new("RGB", (100, 160), (200, 10 * i, 10)).save(p)
        photos.append(p)
    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    people = _strangers(tmp_path)
    analysis = {str(photos[0].resolve()): {"bbox": [30, 40, 70, 80], "det": 0.9, "W": 100, "H": 160}}
    out = tmp_path / "pairs"
    pairs = ISO.build_pairs(s, photos, out, people, 5, seed=42, analysis=analysis)
    assert len(pairs) == 5 and all(p.is_file() and m.is_file() for p, _, m in pairs)
    with Image.open(pairs[0][0]) as im:
        assert im.size == (2 * ISO.PANEL, ISO.PANEL)
    for _, cap, _m in pairs:  # the stranger first, then the subject's fused word, on opposite sides
        assert cap.startswith("stranger number") and ", and gweltman on the " in cap and cap.endswith(ISO.TAIL)
        assert ("on the left, and gweltman on the right" in cap) or ("on the right, and gweltman on the left" in cap)
    stamp = pairs[0][0].stat().st_mtime_ns
    again = ISO.build_pairs(s, photos, out, people, 5, seed=42, analysis=analysis)
    assert again == pairs and pairs[0][0].stat().st_mtime_ns == stamp  # unchanged inputs: reused
    assert ISO.face_box({"bbox": [30, 40, 70, 80], "det": 0.9, "W": 100, "H": 160}) == (6, 16, 94, 104)
    assert ISO.face_box({"bbox": [30, 40, 70, 80], "det": 0.2, "W": 100, "H": 160}) is None


def _masked_strangers(tmp_path, n=4):
    """Fake strangers with a person mask each: white on the left half of the 64 x 80 picture, black on the right."""
    people = _strangers(tmp_path, n)
    out = []
    for i, (path, meta) in enumerate(people):
        m = Image.new("L", (64, 80), 0)
        m.paste(255, (0, 0, 32, 80))
        mp = path.with_name(f"s{i}-masklabel.png")
        m.save(mp)
        out.append((path, {**meta, "mask": mp}))
    return out


def _my_photos(tmp_path, n=3):
    photos = []
    for i in range(n):
        p = tmp_path / f"me{i}.png"
        Image.new("RGB", (100, 160), (200, 10 * i, 10)).save(p)
        photos.append(p)
    return photos


def test_pair_masks_and_caption_ending(tmp_path):
    import numpy as np

    assert ISO.TAIL == "a split-screen diptych of two separate close-up portraits"
    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    people = _masked_strangers(tmp_path)
    pairs = ISO.build_pairs(s, _my_photos(tmp_path), tmp_path / "pairs", people, 8, seed=3)
    assert len(pairs) == 8 and all(c.endswith(ISO.TAIL) for _, c, _m in pairs)
    want = np.zeros((ISO.PANEL, ISO.PANEL), np.uint8)
    want[:, :ISO.PANEL // 2] = 255  # the mask squared like the picture (a 64 x 80 picture: centre square 64 x 64)
    sides = set()
    for png, cap, mp in pairs:
        assert mp == png.with_name(png.stem + "-mask.png") and mp.is_file()
        with Image.open(mp) as im:
            assert im.mode == "L" and im.size == (2 * ISO.PANEL, ISO.PANEL)
            arr = np.asarray(im)
        side = ISO.pair_side(cap, "gweltman")
        sides.add(side)
        mine, theirs = (arr[:, :ISO.PANEL], arr[:, ISO.PANEL:]) if side == "left" else (arr[:, ISO.PANEL:], arr[:, :ISO.PANEL])
        assert (mine == 255).all()  # the subject's half trains whole, whichever side it is on
        far = np.r_[0:ISO.PANEL // 2 - 16, ISO.PANEL // 2 + 16:ISO.PANEL]  # (the resize softens the edge itself)
        assert (theirs[:, far] == want[:, far]).all()
        assert theirs[:, 10].min() == 255 and theirs[:, ISO.PANEL - 10].max() == 0
    assert sides == {"left", "right"}


def test_a_missing_stranger_mask_is_a_white_panel(tmp_path):
    import numpy as np

    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    people = [(p, {**m, "mask": None}) for p, m in _strangers(tmp_path)]
    pairs = ISO.build_pairs(s, _my_photos(tmp_path), tmp_path / "pairs", people, 3, seed=1)
    for _, _, mp in pairs:
        with Image.open(mp) as im:
            assert (np.asarray(im) == 255).all()


def test_an_old_signature_rebuilds(tmp_path):
    import json

    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    people = _masked_strangers(tmp_path)
    photos = _my_photos(tmp_path)
    out = tmp_path / "pairs"
    first = ISO.build_pairs(s, photos, out, people, 3, seed=1)
    meta = json.loads((out / "pairs.json").read_text(encoding="utf-8"))
    assert meta["sig"]["tail"] == ISO.TAIL and meta["sig"]["masks"] == 1
    again = ISO.build_pairs(s, photos, out, people, 3, seed=1)
    assert again == first and again[0][0].stat().st_mtime_ns == first[0][0].stat().st_mtime_ns
    del meta["sig"]["tail"], meta["sig"]["masks"]  # pairs written before the diptych ending and the masks
    (out / "pairs.json").write_text(json.dumps(meta), encoding="utf-8")
    first[0][2].unlink()  # (and a missing mask file alone rebuilds too, below)
    rebuilt = ISO.build_pairs(s, photos, out, people, 3, seed=1)
    assert all(m.is_file() for _, _, m in rebuilt)
    assert json.loads((out / "pairs.json").read_text(encoding="utf-8"))["sig"]["tail"] == ISO.TAIL
    first[1][2].unlink()
    ISO.build_pairs(s, photos, out, people, 3, seed=1)
    assert all(m.is_file() for _, _, m in rebuilt)


def _fake_download(files, calls):
    def snapshot_download(repo, repo_type, revision, local_dir, allow_patterns):
        calls.append(revision)
        d = Path(local_dir)
        d.mkdir(parents=True, exist_ok=True)
        import json
        rows = [{"file": f"stranger_{i:02d}.png", "description": f"s{i}", "sex": "man"} for i in range(2)]
        (d / "strangers.json").write_text(json.dumps(rows), encoding="utf-8")
        for r in rows:
            Image.new("RGB", (8, 8)).save(d / r["file"])
            if files:
                Image.new("L", (8, 8), 255).save(d / (Path(r["file"]).stem + "-masklabel.png"))
    return snapshot_download


def test_strangers_download_again_without_masks_or_for_another_revision(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_download(True, calls))
    got = ISO.strangers(tmp_path)
    assert calls == [ISO.STRANGERS_REVISION] and len(got) == 2 and all(m["mask"] is not None for _, m in got)
    ISO.strangers(tmp_path)
    assert len(calls) == 1  # current: reused
    d = tmp_path / "strangers__fizgig"
    (d / "revision.txt").write_text("b690f7aa\n", encoding="utf-8")  # a copy made from the old revision
    ISO.strangers(tmp_path)
    assert len(calls) == 2
    (d / "stranger_01-masklabel.png").unlink()  # the right revision marker but a mask missing
    ISO.strangers(tmp_path)
    assert len(calls) == 3
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_download(False, calls))  # a set with no masks
    (d / "revision.txt").unlink()
    for f in d.glob("*-masklabel.png"):
        f.unlink()
    got = ISO.strangers(tmp_path)
    assert len(got) == 2 and all(m["mask"] is None for _, m in got)  # white panels later, one log line each
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_download(True, calls))
    ISO.strangers(tmp_path)
    n = len(calls)
    (d / "stranger_00.png").unlink()  # a picture missing (its mask still there): downloaded again
    got = ISO.strangers(tmp_path)
    assert len(calls) == n + 1 and len(got) == 2


def test_pairs_with_a_stand_in_mask_rebuild_once_the_mask_is_there(tmp_path):
    import numpy as np

    s = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    photos = _my_photos(tmp_path)
    out = tmp_path / "pairs"
    masked = _masked_strangers(tmp_path)
    unmasked = [(p, {**m, "mask": None}) for p, m in masked]
    first = ISO.build_pairs(s, photos, out, unmasked, 3, seed=1)
    with Image.open(first[0][2]) as im:
        assert (np.asarray(im) == 255).all()  # white stand-in while the mask was missing
    again = ISO.build_pairs(s, photos, out, masked, 3, seed=1)  # the masks were repaired
    with Image.open(again[0][2]) as im:
        assert (np.asarray(im) == 0).any()  # rebuilt with the real mask


def test_load_batch_gives_the_pooled_loss_mask(tmp_path):
    import random

    import numpy as np
    from rulztrainer import dataset as D

    m = np.zeros((64, 128), np.uint8)
    m[:, 64:] = 255  # the right half trains
    mp = tmp_path / "m.png"
    Image.fromarray(m, "L").save(mp)
    cfg = TrainConfig(cache_dir=str(tmp_path / "c"))
    text = tmp_path / "t.safetensors"
    from safetensors.torch import save_file
    save_file({"embeds": torch.zeros(3, 8)}, str(text))
    lat = tmp_path / "l.safetensors"
    save_file({"latent": torch.zeros(4, 4, 8)}, str(lat))

    def item(mask):
        return D.Item(image=tmp_path / "x.png", caption="c", width=128, height=64, latent_path=lat,
                      latent_flip_path=None, text_path=text, category="pair" if mask else "image", loss_mask=mask)

    plain = D.load_batch([item(None)], cfg, random.Random(0))
    assert plain.loss_mask is None
    got = D.load_batch([item(mp), item(None)], cfg, random.Random(0)).loss_mask
    assert got.shape == (2, 1, 4, 8)
    assert torch.equal(got[0, 0, :, :4], torch.zeros(4, 4)) and torch.equal(got[0, 0, :, 4:], torch.ones(4, 4))
    assert torch.equal(got[1], torch.ones(1, 4, 8))  # an item without a mask trains whole
    # a mask at a different aspect is fitted like the picture (centred crop): a 2:1 mask in a square bucket
    sq_item = item(mp)
    sq_item.width = sq_item.height = 64
    assert D.batch_loss_mask([sq_item]).shape == (1, 1, 4, 4)


def test_loss_mask_leaves_the_stranger_half_out():
    from rulztrainer.losses import apply_loss_mask

    torch.manual_seed(0)
    sq = torch.rand(2, 3, 4, 8)
    mask = torch.ones(2, 1, 4, 8)
    mask[0, :, :, :4] = 0  # sample 0: the stranger's left half masked black
    out = apply_loss_mask(sq, mask)
    assert torch.allclose(out[1], sq[1])  # an all-ones mask: unchanged
    assert torch.allclose(out[0, :, :, :4], torch.zeros(3, 4, 4))
    # the same loss as the subject's half alone (its mean over the half, up to the mean-1 scaling of the weights)
    assert torch.allclose(out[0].mean(), sq[0, :, :, 4:].mean())
    # the weights keep mean 1, and a mask on a different grid is averaged to the loss's
    assert torch.allclose(out[0].sum() / sq[0, :, :, 4:].sum(), torch.tensor(2.0))
    coarse = apply_loss_mask(sq, torch.ones(2, 1, 2, 4))
    assert torch.allclose(coarse, sq)
    # a clip's [B, C, T, h, w] loss
    clip = apply_loss_mask(torch.rand(2, 3, 2, 4, 8), mask)
    assert clip.shape == (2, 3, 2, 4, 8) and float(clip[0, :, :, :, :4].abs().max()) == 0.0
    assert float(apply_loss_mask(sq, torch.zeros(2, 1, 4, 8)).abs().max()) == 0.0  # all black: nothing, no NaN


def test_pairs_are_masked_in_the_trainer_without_region_weights(tmp_path, monkeypatch):
    """_isolation_prepare gives every pair its mask; the loss applies it whatever region_weights says."""
    from rulztrainer import dataset as D

    root = tmp_path / "gwelt"
    root.mkdir()
    for i in range(3):
        Image.new("RGB", (96, 128), (10 * i, 90, 140)).save(root / f"{i}.png")
        (root / f"{i}.txt").write_text(f"a man at a cafe {i}", encoding="utf-8")
    cfg = TrainConfig(datasets=[{"path": str(root), "trigger": "gwelt"}], cache_dir=str(tmp_path / "cache"),
                      isolation=True, isolation_pairs=2, resolutions=[0.25], region_weights=False)
    items = D.scan_dataset(cfg)
    people = _masked_strangers(tmp_path)
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: people)
    tr = Trainer.__new__(Trainer)
    tr.face_analysis = {}
    tr.isolation = None
    items = tr._isolation_prepare(cfg, items)
    pairs = [it for it in items if it.category == "pair"]
    assert pairs and all(it.loss_mask is not None and it.loss_mask.is_file() for it in pairs)
    assert all(it.loss_mask is None for it in items if it.category != "pair")
    mask = D.batch_loss_mask(pairs[:1])
    assert mask.shape == (1, 1, pairs[0].height // 16, pairs[0].width // 16) and 0.0 < float(mask.mean()) < 1.0


def test_fusion_warning_with_a_real_tokenizer():
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parents[1] / "models"
    tok_dir = next((p.parent for p in root.glob("*/tokenizer/tokenizer_config.json")), None)
    if tok_dir is None:
        pytest.skip("no local tokenizer")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    good = ISO.resolve_subject("ds", "gwelt", ["gwelt, a man"])
    ids = tok(good.fused, add_special_tokens=False)["input_ids"]
    noun = tok("man", add_special_tokens=False)["input_ids"]
    assert (ISO.fusion_warning(tok, good) is None) == (ids[-len(noun):] == noun)
    style = ISO.resolve_subject("ds", "papercut", ["x"], kind="style")
    assert ISO.fusion_warning(tok, style) is None


def test_config_datasets_carry_the_subject():
    cfg = TrainConfig(datasets=[{"path": "a", "trigger": "gwelt", "class": "man"}, {"path": "b", "kind": "style"}])
    a, b = cfg.dataset_specs()
    assert (a.trigger, a.subject_class, a.subject_kind) == ("gwelt", "man", "auto")
    assert (b.trigger, b.subject_kind) == ("", "style")
    TrainConfig(isolation=True, trigger_word="gwelt").validate()
    with pytest.raises(ValueError, match="finetune"):
        TrainConfig(isolation=True, finetune=True, learning_rate=1e-5).validate()
    with pytest.raises(ValueError, match="dop_every"):
        TrainConfig(isolation=True, dop_every=0).validate()


def test_trainer_prepares_subjects_pairs_and_dop(tmp_path, monkeypatch):
    from rulztrainer import dataset as D

    roots = {}
    for name, trig, n in (("anna", "zwx", 2), ("gwelt", "gwelt", 4)):
        root = tmp_path / name
        root.mkdir()
        for i in range(n):
            Image.new("RGB", (96, 128), (10 * i, 90, 140)).save(root / f"{i}.png")
            (root / f"{i}.txt").write_text(f"a {'woman' if name == 'anna' else 'man'} at a cafe {i}", encoding="utf-8")
        roots[name] = (root, trig)
    cfg = TrainConfig(datasets=[{"path": str(roots["anna"][0]), "trigger": "zwx"},
                                {"path": str(roots["gwelt"][0]), "trigger": "gwelt"}],
                      cache_dir=str(tmp_path / "cache"), isolation=True, isolation_pairs=3, resolutions=[0.25],
                      sample_prompts=["gwelt at the beach", "zwx and gwelt"], probe_face_prompt="gwelt, a close-up")
    items = D.scan_dataset(cfg)
    assert items[0].caption.startswith("zwx, a woman")  # each dataset's own trigger
    people = _strangers(tmp_path)
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: people)
    tr = Trainer.__new__(Trainer)
    tr.face_analysis = {}
    tr.isolation = None
    items = tr._isolation_prepare(cfg, items)
    subj = {s.trigger: s for s in tr.isolation}
    assert subj["zwx"].fused == "zwxwoman" and subj["gwelt"].fused == "gweltman"
    imgs = [it for it in items if it.category == "image"]
    assert all(it.caption.startswith(("zwxwoman", "gweltman")) for it in imgs)
    assert {it.dop_caption.split(" at ")[0] for it in imgs} == {"a woman", "a man"}
    assert all(it.text_path == D.text_cache_path(cfg, it.caption) for it in items)
    anna = [it for it in imgs if "anna" in it.dataset]
    assert anna[0].repeats == 2 and [it for it in imgs if "gwelt" in it.dataset][0].repeats == 1  # balanced
    pairs = [it for it in items if it.category == "pair"]
    assert len(pairs) == 6 and all(it.loss_scale == 2.0 and it.latent_flip_path is None for it in pairs)
    assert all(it.dop_caption and "zwxwoman" not in it.dop_caption and "gweltman" not in it.dop_caption for it in pairs)
    assert cfg.sample_prompts == ["gweltman at the beach", "zwxwoman and gweltman"]
    assert cfg.probe_face_prompt == "gweltman, a close-up"
    jobs, _ = D.text_jobs(items, cfg)
    assert {it.dop_text_path for it in imgs} <= set(jobs)  # the trigger-free captions get cached


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(4, 4)

    def forward(self, x, t, emb, mask):
        return self.proj(x.float().permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + emb.float().mean() * 0


def test_dop_pass_pulls_the_lora_toward_nothing():
    model = Tiny()
    inj = L.inject_lora(model, 2, 2.0, [], names=["proj"])
    with torch.no_grad():
        inj["proj"].lora_up.weight.normal_()  # a LoRA that changes the output
    tr = Trainer.__new__(Trainer)
    tr.dop_values = []
    cfg = SimpleNamespace(dop_weight=2.0)
    lat = torch.randn(2, 4, 3, 3)
    dop = ([1], torch.zeros(1, 3, 8), torch.ones(1, 3, dtype=torch.bool), torch.tensor([0.5]), torch.randn(1, 4, 3, 3))
    tr._dop_pass(model, inj, "cpu", lat, 2, dop, 1, cfg)
    assert tr.dop_values and tr.dop_values[0] > 0  # the LoRA's prediction differs from the model's own
    g = inj["proj"].lora_up.weight.grad
    assert g is not None and float(g.norm()) > 0
    assert inj["proj"].multiplier == 1.0  # switched back on
    first = tr.dop_values[0]
    # a step against the gradient lowers the DOP loss
    with torch.no_grad():
        inj["proj"].lora_up.weight -= 0.1 * g
    tr.dop_values.clear()
    tr._dop_pass(model, inj, "cpu", lat, 2, dop, 1, cfg)
    assert tr.dop_values[0] < first


def test_the_article_belongs_to_the_class_word_not_to_its_adjective():
    caps = ["zwxem, an old man in a park", "zwxem, an older man walking", "zwxem, a man smiling"]
    s = ISO.resolve_subject("ds", "zwxem", caps)
    assert (s.phrase, s.fused) == ("a man", "zwxemman")
    assert ISO.fuse("zwxem, a man smiling", s.rules) == "zwxemman smiling"
    for caption in ("zwxem, a woman", "zwxem, an East Asian woman", "zwxem, a elderly woman"):
        assert ISO.resolve_subject("ds", "zwxem", [caption]).phrase == "a woman"
    assert ISO.resolve_subject("ds", "zwxem", [], "elderly man").phrase == "an elderly man"  # a class typed in


def test_a_class_word_is_counted_once_whatever_article_stands_before_it():
    caps = ["zwxem, a man", "zwxem, a man", "zwxem, an old man", "zwxem, an old man",
            "zwxem, a guy", "zwxem, a guy", "zwxem, a guy"]
    assert ISO.resolve_subject("ds", "zwxem", caps).fused == "zwxemman"
    # a run from before (no saved subjects) keeps the word it trained as: those versions counted by article
    was = ISO.resolve_subject("ds", "zwxem", caps, by_article=True)
    assert (was.phrase, was.fused) == ("a guy", "zwxemguy")
    # resumed_subject itself, on a state that has the run's settings only
    from types import SimpleNamespace

    from rulztrainer.config import TrainConfig

    cfg = TrainConfig(isolation=True, datasets=[{"path": "ds", "trigger": "zwxem"}])
    state = {"config": cfg.to_dict()}
    assert ISO.resumed_subject(state, SimpleNamespace(path="ds"), "zwxem", caps).fused == "zwxemguy"
