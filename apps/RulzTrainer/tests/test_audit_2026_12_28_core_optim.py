"""Work the training core did more often than it had to, with the answers unchanged: status.json written in full after
every step, the same picture searched for faces and bodies several times, rendered pictures packed hard while the GPU
waits, and the pass-through methods every model family repeated.

The detectors are stand-ins that count their calls (no model file is read); everything around them is the real code."""
import ast
import json
import os
import sys
import types
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from rulztrainer import archs, bodysim, facesim
from rulztrainer import personlikeness as PL
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.trainer import RenderJob, SampleSlot
from test_ema import _trainer, lora
from test_race_parallel import _lane_setup, stubbed  # noqa: F401  (stubbed: a fixture)
from test_reward import _stage_trainer
from test_run_safety import _go, _status, rig  # noqa: F401  (rig: a fixture)

# ---------------------------------------------------------------- status.json


@pytest.fixture
def writes(monkeypatch):
    """The (stage, step) of every status.json written, on a clock that stands still unless the test moves it."""
    clock, seen = [1000.0], []
    monkeypatch.setattr(T.time, "monotonic", lambda: clock[0])
    real = T.Status._write

    def write(self):
        seen.append((self.data["stage"], self.data["step"]))
        real(self)

    monkeypatch.setattr(T.Status, "_write", write)
    return seen, clock


def test_a_run_of_fast_steps_writes_its_status_once_for_them(rig, writes):  # noqa: F811
    cfg, _, _ = rig
    cfg.steps = 12
    seen, _ = writes
    _go(cfg)
    assert [s for stage, s in seen if stage == "training" and s > 0] == [12, 12, 12]
    # (the last step; the end of Save now and Sample now; the final save)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["step"] == 12 and len(st["losses"]) == len(st["step_times"]) == 12


def test_an_error_carries_the_steps_that_were_only_noted(rig, writes):  # noqa: F811
    cfg, faults, _ = rig
    faults[5] = "crash"
    with pytest.raises(RuntimeError, match="fell off"):
        _go(cfg)
    seen, _ = writes
    assert not [s for stage, s in seen if stage == "training" and s in (1, 2, 3)]
    st = _status(cfg)
    assert st["stage"] == "error" and st["step"] == 4 and len(st["losses"]) == 4


def test_a_checkpoint_between_fast_steps_writes_the_step_it_was_saved_at(rig, writes):  # noqa: F811
    cfg, _, _ = rig
    cfg.save_every = 2
    seen, _ = writes
    _go(cfg)
    steps = [s for stage, s in seen if stage == "training" and s > 0]
    assert steps[:2] == [2, 4] and set(steps[2:]) == {6}


def test_steps_slower_than_the_limit_are_all_written(tmp_path, writes):
    seen, clock = writes
    status = T.Status(tmp_path / "status.json")
    for step in range(1, 5):
        clock[0] += T.STATUS_STEP_SECONDS
        status.update(every=T.STATUS_STEP_SECONDS, step=step)
    assert [s for _, s in seen] == [0, 1, 2, 3, 4]
    clock[0] += T.STATUS_STEP_SECONDS / 2
    status.update(every=T.STATUS_STEP_SECONDS, step=5, loss=0.5)
    assert len(seen) == 5 and status.data["step"] == 5
    assert json.loads((tmp_path / "status.json").read_text("utf-8"))["step"] == 4
    clock[0] += T.STATUS_STEP_SECONDS / 2
    status.update(every=T.STATUS_STEP_SECONDS, step=6)
    out = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert (out["step"], out["loss"]) == (6, 0.5)


def test_a_status_that_could_not_be_written_is_tried_again_at_the_next_step(tmp_path, monkeypatch, writes):
    status = T.Status(tmp_path / "status.json")
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    writes[1][0] += T.STATUS_STEP_SECONDS
    with monkeypatch.context() as mp:
        def locked(self, *a, **k):
            raise PermissionError("held open")

        mp.setattr(Path, "write_text", locked)
        status.update(every=T.STATUS_STEP_SECONDS, step=1)
    status.update(every=T.STATUS_STEP_SECONDS, step=2)  # at the same moment: the last write that worked is what counts
    assert json.loads((tmp_path / "status.json").read_text("utf-8"))["step"] == 2


def test_a_parallel_race_writes_its_status_at_the_same_pace(stubbed, writes, tmp_path):  # noqa: F811
    seen, clock = writes
    fake, (a, b, _), _ = _lane_setup()
    fake.status = T.Status(tmp_path / "status.json")
    lanes = fake._rp_plan([a, b])
    fake._rp_place(lanes)
    del seen[:]
    for _ in range(4):
        fake._rp_step(lanes)
    assert seen == [] and fake.status.data["step"] == 8 and len(fake.status.data["losses"]) == 4
    clock[0] += T.STATUS_STEP_SECONDS
    fake._rp_step(lanes)
    assert [s for _, s in seen] == [10]
    a.cfg.steps = 6  # the lead lane's last step is written whatever the clock says
    fake._rp_step(lanes)
    assert [s for _, s in seen] == [10, 12]


# ---------------------------------------------------------------- one look at each picture

CALLS: Counter = Counter()


class _Face:
    """What InsightFace returns for a picture, read from its pixels: another picture, another face."""

    def __init__(self, arr):
        h, w = arr.shape[:2]
        self.bbox = np.array([w * .3, h * .2, w * .7, h * .7], np.float32)
        self.kps = np.array([[w * .4, h * .4], [w * .6, h * .4], [w * .5, h * .5], [w * .42, h * .6],
                             [w * .58, h * .6]], np.float32)
        self.det_score = 0.9
        v = np.random.default_rng(int(arr[0, 0, 0]) * 65536 + int(arr[0, 0, 1]) * 256 + int(arr[0, 0, 2])).random(512)
        self.normed_embedding = (v / np.linalg.norm(v)).astype(np.float32)


class _FaceAnalysis:
    def __init__(self, name, providers, allowed_modules):
        self.models = {}

    def prepare(self, ctx_id, det_size):
        pass

    def get(self, arr):
        CALLS["face"] += 1
        return [_Face(arr)]


class _Landmarker:
    @classmethod
    def create_from_options(cls, opts):
        return cls()

    def detect(self, arr):
        CALLS["pose"] += 1
        spots = [SimpleNamespace(x=.5, y=.1 + .8 * i / 33, z=0.0, visibility=1.0) for i in range(33)]
        wide = .06 + int(arr[0, 0, 0]) / 5000  # (another picture, another build)
        for i, (x, y) in {11: (.5 - wide, .25), 12: (.5 + wide, .25), 23: (.43, .55), 24: (.57, .55), 25: (.43, .75),
                          26: (.57, .75), 27: (.43, .95), 28: (.57, .95)}.items():
            spots[i] = SimpleNamespace(x=x, y=y, z=0.0, visibility=1.0)
        return SimpleNamespace(pose_landmarks=[spots], segmentation_masks=None)


class _Sam3:
    """SilhouetteScorer's person_mask, counted: a column as wide as the picture's first pixel says."""

    def person_mask(self, image):
        CALLS["sam3"] += 1
        w, h = image.size
        mask = np.zeros((h, w), bool)
        half = max(4, w // 8 + image.getpixel((0, 0))[0] % 5)
        mask[h // 20: h - h // 20, w // 2 - half: w // 2 + half] = True
        return mask


@pytest.fixture
def detectors(monkeypatch, tmp_path):
    """make() -> (a real FaceScorer, a real BodyScorer with SAM 3's silhouettes) on the counted stand-ins."""
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = _FaceAnalysis
    face = types.ModuleType("insightface")
    face.app = app
    vision = SimpleNamespace(PoseLandmarkerOptions=lambda **kw: kw, PoseLandmarker=_Landmarker,
                             RunningMode=SimpleNamespace(IMAGE=1))
    python = types.ModuleType("mediapipe.tasks.python")
    python.BaseOptions, python.vision = (lambda **kw: kw), vision
    tasks = types.ModuleType("mediapipe.tasks")
    tasks.python = python
    mp = types.ModuleType("mediapipe")
    mp.Image, mp.ImageFormat, mp.tasks = (lambda image_format, data: data), SimpleNamespace(SRGB=0), tasks
    mp.__version__ = "1.5.0"
    for name, mod in (("insightface", face), ("insightface.app", app), ("mediapipe", mp), ("mediapipe.tasks", tasks),
                      ("mediapipe.tasks.python", python)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "mixed_onnxruntime_hint", lambda: "")
    monkeypatch.setattr(facesim, "cpu_thread_cap", lambda quota=None: None)
    monkeypatch.setattr("rulztrainer.downloads.ensure_insightface_pack", lambda *a, **k: None)
    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "ensure_model", lambda *a, **k: tmp_path / "pose.task")
    (tmp_path / "pose.task").write_bytes(b"stand-in")  # BodyScorer reads the file itself
    CALLS.clear()
    return lambda: (facesim.FaceScorer("cpu"), bodysim.BodyScorer(tmp_path, silhouette=_Sam3()))


def _picture(path: Path, n: int, size=(200, 200)) -> str:
    im = Image.new("RGB", size, (40, 40, 40))
    im.putpixel((0, 0), (n % 256, 7 * n % 256, 13 * n % 256))
    im.save(path)
    return str(path)


def _took(job) -> tuple:
    """(what job() returned, the detector calls it made)."""
    CALLS.clear()
    out = job()
    return out, {k: v for k, v in CALLS.items() if v}


def _state(scorer) -> dict:
    """A scorer's references and ceilings as plain data."""
    return {k: json.loads(json.dumps(getattr(scorer, k), default=lambda a: np.asarray(a).tolist()))
            for k in ("refs", "ref_kps", "ref_cut", "profile", "ref_count", "ref_self_similarity") if hasattr(scorer, k)}


def _people(tmp_path, detectors, n_people=3, n_refs=4):
    """The scorers of a per-person run: the run's own with everyone's references, then a copy per person."""
    refs = [[_picture(tmp_path / f"ref{p}_{i}.png", 10 * p + i + 1) for i in range(n_refs)] for p in range(n_people)]
    face, body = detectors()

    def start():
        for s in (face, body):
            s.set_references([r for group in refs for r in group])
        return [(PL.scorer_copy(face, g), PL.scorer_copy(body, g)) for g in refs]

    return refs, face, body, start


def test_the_references_of_each_person_are_not_searched_again(tmp_path, detectors):
    refs, face, body, start = _people(tmp_path, detectors)
    copies, calls = _took(start)
    assert calls == {"face": 12, "pose": 12, "sam3": 12}  # one look at each of the 3 x 4 photos (24 each before)
    for group, (f, b) in zip(refs, copies):  # the same references as a scorer that looks at that person's photos alone
        alone_f, alone_b = detectors()
        alone_f.set_references(group)
        alone_b.set_references(group)
        assert _state(f) == _state(alone_f) and _state(b) == _state(alone_b)
        assert len(f.refs) == 4 and b.ready and f.ref_self_similarity != face.ref_self_similarity


def _probe_shell(cfg, **attrs):
    t = T.Trainer.__new__(T.Trainer)
    t.cfg, t.status, t.device = cfg, SimpleNamespace(update=lambda **kw: None, data={}), "cpu"
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _probe_cfg() -> TrainConfig:
    return TrainConfig(probe_face_prompt="closeup headshot of x", probe_body_prompt="full body photo of x")


def test_a_per_person_probe_looks_at_each_render_once(tmp_path, detectors):
    _, face, body, start = _people(tmp_path, detectors)
    names, cfg = ["a", "b", "c"], _probe_cfg()
    jobs, images = [], []
    for i, name in enumerate(names):
        for kind, size in (("face", (200, 200)), ("body", (160, 240))):
            for k in range(2):
                jobs.append(SimpleNamespace(kind=kind, person=name))
                images.append(_picture(tmp_path / f"{name}_{kind}_{k}.png", 100 + 20 * i + 4 * k + (kind == "body"), size))

    def score(copies):
        t = _probe_shell(cfg, face_scorer=face, body_scorer=body, person_scorers=dict(zip(names, copies)),
                         person_likeness=SimpleNamespace(order=names, controllers={
                             n: SimpleNamespace(cfg=cfg) for n in names}))
        return t._score_person_probe(jobs, images, 100, clarity=False)

    out, calls = _took(lambda: score(start()))
    assert {k: v - 12 for k, v in calls.items()} == {"face": 12, "pose": 6, "sam3": 6}
    # (every render once for its face, body renders for the framing; before, 6 + 12 + 6 faces and 12 poses)
    forgetful = facesim.SeenPictures(keep=0)  # looks every time, as before: the same scores, frames and bleed
    face.seen = body.seen = body.seen_ratios = forgetful
    again, calls = _took(lambda: score(start()))
    assert json.dumps(again, default=str) == json.dumps(out, default=str)
    assert calls == {"face": 24 + 24, "pose": 24 + 12, "sam3": 24 + 6}
    people = out[2]["people"]
    assert all(people[n][0] is not None and people[n][1] is not None for n in names) and len(out[2]["bleed"]) == 6


def test_a_probes_prompt_check_reads_the_pose_the_score_found(tmp_path, detectors):
    refs = [_picture(tmp_path / f"r{i}.png", i + 1) for i in range(3)]
    face, body = detectors()
    face.set_references(refs)
    body.set_references(refs)
    t = _probe_shell(_probe_cfg(), face_scorer=face, body_scorer=body)
    jobs = [SimpleNamespace(kind=k, person="") for k in ("face", "face", "body", "body")]
    images = [_picture(tmp_path / f"p{i}.png", 50 + i, (160, 240)) for i in range(4)]
    (_, _, seeds), calls = _took(lambda: t._score_probe(jobs, images, 100, clarity=False))
    assert calls == {"face": 4, "pose": 2, "sam3": 2}  # (pose 4 before)
    assert [f["frame"] for f in seeds["frames"]["body"]] == [facesim_frame(images[2], detectors)] * 2


def facesim_frame(path, detectors) -> str:
    """The frame a scorer that never saw the picture reads."""
    from rulztrainer import promptcheck

    return promptcheck.read_frame(path, "full", *detectors())["frame"]


def test_a_self_training_candidate_is_searched_for_faces_once(tmp_path, detectors):
    face, _ = detectors()
    face.set_references([_picture(tmp_path / f"r{i}.png", i + 1) for i in range(3)])
    t = _probe_shell(TrainConfig(copy_check="off"), face_scorer=face, body_scorer=None)
    shot = _picture(tmp_path / "shot.png", 90)
    c, calls = _took(lambda: t._selftrain_candidate(shot, "closeup headshot of x", None))
    assert calls == {"face": 1} and c.faces == 1 and c.likeness is not None
    assert c.likeness == face.score(shot).percent


def test_the_pose_found_with_the_mask_serves_the_prompt_check_too(tmp_path, detectors):
    _, body = detectors()
    shot = _picture(tmp_path / "shot.png", 90)
    (_, pts, vis, _), calls = _took(lambda: body.pose_and_mask(shot))
    found, more = _took(lambda: body.landmarks(shot))
    assert calls == {"pose": 1} and more == {}
    assert np.array_equal(found[0], pts) and np.array_equal(found[1], vis)


def test_the_default_body_score_and_its_prompt_check_find_the_pose_once(tmp_path, detectors, monkeypatch):
    """body_score "appearance": the score takes the pose with the person mask, the prompt check the landmarks alone."""
    from rulztrainer import promptcheck

    assert TrainConfig().body_score == "appearance"
    monkeypatch.setattr(bodysim.AppearanceScorer, "_embed",
                        lambda self, image: np.eye(4, dtype=np.float32)[image.getpixel((0, 0))[0] % 4])
    face, _ = detectors()
    body = bodysim.AppearanceScorer(tmp_path, device="cpu")
    body.set_references([_picture(tmp_path / f"r{i}.png", i + 1, (160, 240)) for i in range(3)])
    shot = _picture(tmp_path / "shot.png", 90, (160, 240))
    ((percent, n), frame), calls = _took(
        lambda: (body.score(shot), promptcheck.read_frame(shot, "full", face, body)))
    assert calls == {"face": 1, "pose": 1}  # (pose 2 before)
    assert percent is not None and n == 3 and frame["frame"] == facesim_frame(shot, detectors)


def test_a_file_written_again_under_the_same_name_is_looked_at_again(tmp_path, detectors):
    face, body = detectors()
    shot = _picture(tmp_path / "shot.png", 3)
    before = os.stat(shot)
    first_face, first_ratios = face.faces(shot)[0], body.ratios(shot)
    _picture(shot, 200)
    os.utime(shot, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))  # (whatever the disk's clock ticks in)
    (second, ratios), calls = _took(lambda: (face.faces(shot)[0], body.ratios(shot)))
    assert calls == {"face": 1, "pose": 1, "sam3": 1}
    assert not np.array_equal(first_face.normed_embedding, second.normed_embedding) and first_ratios != ratios
    os.remove(shot)  # gone: the same error as ever, not what was found in it
    for look in (face.faces, body.landmarks, body.ratios):
        with pytest.raises(FileNotFoundError):
            look(shot)


def test_what_is_kept_is_the_callers_own_small_and_bounded(tmp_path, detectors):
    face, body = detectors()
    shot = _picture(tmp_path / "shot.png", 3, (900, 900))
    face.faces(shot).clear()  # the list is the caller's
    body.ratios(shot).clear()
    body.pose_and_mask(shot)
    assert len(face.faces(shot)) == 1 and body.ratios(shot)

    def arrays(x):
        if isinstance(x, np.ndarray):
            yield x
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from arrays(v)
        elif hasattr(x, "__dict__"):
            yield from arrays(list(vars(x).values()))

    for memo in (face.seen, body.seen, body.seen_ratios):
        kept = list(memo.found.values())
        assert len(kept) == 1 and sum(a.nbytes for a in arrays(kept)) < 8192  # never the picture or a mask
    face.seen.keep = 3
    for i in range(6):
        face.faces(_picture(tmp_path / f"{i}.png", i))
    assert [Path(k[0]).name for k in face.seen.found] == ["3.png", "4.png", "5.png"]


# ---------------------------------------------------------------- rendered pictures


def _packed_fast(path) -> bool:
    """A PNG whose data says it was packed at the fastest level (zlib header, FLEVEL 0)."""
    data = Path(path).read_bytes()
    at = data.index(b"IDAT") + 4
    assert data[at] & 0x0F == 8  # deflate
    return data[at + 1] >> 6 == 0


def _render_one(tmp_path, arch, **job_kw):
    _, inj = lora()
    trainer = _trainer(tmp_path, inj, None, decay=0)
    trainer.arch, trainer.sample_graphs = arch, set()
    trainer.status = SimpleNamespace(update=lambda **kw: None)
    from safetensors.torch import save_file

    text = tmp_path / "text.safetensors"
    save_file({"embeds": torch.zeros(3, 4)}, str(text))
    job = RenderJob("p", 64, 64, 2, 1.0, 0, tmp_path / "x.png", "probe", **job_kw)
    job.text_path = text
    trainer._render_round([SampleSlot(object(), "cpu", None)], [job], torch.ones(1, 3, 4),
                          torch.ones(1, 3, dtype=torch.bool), T._Board(trainer.status, ""))
    return job.out_path


class _RenderArch:
    name = "pan2"
    supports_video = False
    video_fps = 8

    def __init__(self, img):
        self.img = img

    def pad_embeds(self, rows):
        return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

    def sample(self, *a, **kw):
        return torch.zeros(1, 4, 2, 2)

    def decode_latents(self, vae, lat):
        return self.img

    def decode_video(self, vae, lat):
        return self.img[0].unsqueeze(0).expand(3, -1, -1, -1)


def _pixels(img: torch.Tensor) -> np.ndarray:
    return ((img[0].permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")


def test_rendered_pictures_are_packed_fast_and_keep_every_pixel(tmp_path):
    img = torch.rand(1, 3, 48, 64, generator=torch.Generator().manual_seed(0)) * 2 - 1
    path = _render_one(tmp_path, _RenderArch(img))
    assert _packed_fast(path) and np.array_equal(np.asarray(Image.open(path)), _pixels(img))
    old = tmp_path / "old.png"  # as Pillow packs one that is not told how
    Image.fromarray(_pixels(img)).save(old)
    assert not _packed_fast(old) and np.array_equal(np.asarray(Image.open(old)), np.asarray(Image.open(path)))


def test_a_clips_still_is_packed_fast_too(tmp_path):
    img = torch.rand(1, 3, 48, 64, generator=torch.Generator().manual_seed(1)) * 2 - 1
    path = _render_one(tmp_path, _RenderArch(img), frames=3)
    with Image.open(path) as im:
        assert _packed_fast(path) and im.size == (64, 48) and np.asarray(im).std() > 10


def test_the_reward_stages_pictures_are_packed_fast_too(tmp_path, monkeypatch):
    t, toy, _ = _stage_trainer(tmp_path, monkeypatch, [], probe_every=0)
    seen = []
    t._reward_of = lambda path, prompt, scale: seen.append((_packed_fast(path), Image.open(path).getpixel((0, 0)))) or 0.5
    t._reward_stage(toy, {}, 100)
    assert len(seen) == 12 and set(seen) == {(True, (128, 128, 128))}


def test_the_level_the_test_reads_is_the_one_zlib_writes():
    for level, flevel in ((1, 0), (6, 2)):
        assert zlib.compress(b"x" * 100, level)[1] >> 6 == flevel


# ---------------------------------------------------------------- the model families' pass-through methods

LOADING = {  # method -> (the loading module's function, the arguments a caller gives)
    "resolve_for_config": ("resolve_for_config", 1), "_get_transformer": ("get_transformer", 3),
    "get_vae": ("get_vae", 2), "get_text_encoder": ("get_text_encoder", 2),
    "load_any_transformer": ("load_any_transformer", 4), "encode_prompt": ("encode_prompt", 4),
    "pad_embeds": ("pad_embeds", 1)}
OWN_VAE = {"encode_images": ("encode_images", 2), "decode_latents": ("decode_latents", 2),
           "decode_latents_grad": ("decode_latents_grad", 2), "grad_vae": ("grad_vae", 1)}
SHARES_MOSS_VAE = {"moss_image", "fibo2", "flux3_klein", "flux2_klein", "flux2_klein4b"}
A14B = {"resolve_for_config", "_get_transformer", "get_vae", "load_any_transformer", "encode_prompt"}  # two experts
OWN = {  # the methods a family writes itself, because it does something else
    "fibo2": {"get_text_encoder", "encode_prompt"}, "wan22_5b": {"encode_prompt"}, "wan22_14b": A14B, "wan22_14b_i2v": A14B,
    "ltx2": {"encode_prompt"}, "ltx25": {"encode_prompt"},
    "sdxl": {"_get_transformer"}, "ostris_mgit": {"get_vae", "decode_latents_grad", "grad_vae"}}


@pytest.mark.parametrize("family", archs.ARCH_NAMES)
def test_a_family_passes_on_to_its_loading_module_what_it_does_not_do_itself(family):
    arch = type(archs.arch_by_name(family))()
    calls = []

    class Recorder:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a, k)) or name

    arch._loading = Recorder()
    for method, (target, n) in {**LOADING, **OWN_VAE}.items():
        defined_by = next(k for k in type(arch).__mro__ if method in vars(k))
        if method in OWN.get(family, ()):
            assert defined_by not in (archs.Arch, archs.LoadingArch, archs.OwnVaeArch), method
        elif method in OWN_VAE and family in SHARES_MOSS_VAE:
            assert defined_by is archs.Arch, method  # MOSS-Image's VAE, rulztrainer.moss.loading
        else:
            args = tuple(object() for _ in range(n))
            calls.clear()
            assert getattr(arch, method)(*args) == target
            assert calls == [(target, args, {})], method


def test_the_pass_through_methods_are_written_once():
    """No family repeats a method of the shared classes word for word."""
    tree = ast.parse(Path(archs.__file__).read_text(encoding="utf-8"))
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}

    def methods(cls):
        return {m.name: ast.unparse(m.body) for m in classes[cls].body if isinstance(m, ast.FunctionDef)}

    shared = {**methods("LoadingArch"), **methods("OwnVaeArch")}
    assert set(shared) == set(LOADING) | set(OWN_VAE)
    repeats = [(name, m) for name in classes if name not in ("LoadingArch", "OwnVaeArch")
               for m, body in methods(name).items() if shared.get(m) == body]
    assert repeats == []


# ---------------------------------------------------------------- names nothing used


def test_the_methods_nothing_called_are_gone():
    from rulztrainer.finetune import FineTuner
    from rulztrainer.notify import Notifier

    assert not hasattr(FineTuner, "at_cycle_start") and not hasattr(Notifier, "wants_fleet")
