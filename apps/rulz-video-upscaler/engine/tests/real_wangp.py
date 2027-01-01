"""Whole jobs through the real WanGP, on a PC without a graphics card. Not part of the normal tests: it needs an installed WanGP
with its Python (.github/workflows/video-upscaler-engine.yml makes one).

    <WanGP's python> engine/tests/real_wangp.py --wangp <folder> --work <empty folder> [--card 40] [names of the jobs]

Only two things are not real: the answers about the graphics card, and `LTX2.generate`, which enlarges the clip WanGP hands it
the way the model lays out its windows. Everything else is: our patches, WanGP's checks of the recipes, how it cuts a long
clip into windows, its files, its progress and its stop. Every frame carries its number, so a lost or doubled one is seen.
Run it before WanGP's version in setup/wangp.json changes."""
import argparse
import faulthandler
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
faulthandler.enable()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import skin_checks  # noqa: E402
from pictures import face, make_video, number_of, scene  # noqa: E402
from upscaler import media, skin, wangp  # noqa: E402
from upscaler.job import Job  # noqa: E402
from upscaler.refine import ltx_tiled, recipes, taomate  # noqa: E402
from upscaler.work import Work  # noqa: E402


CARDS = {"20": (7, 5), "30": (8, 6), "40": (8, 9), "50": (12, 0)}


def pretend_a_card(kind, gb=24):
    """WanGP asks the card for its size and kind while it is imported."""
    major, minor = CARDS[kind]
    card = SimpleNamespace(name=f"Pretended RTX {kind}", major=major, minor=minor, total_memory=gb * 1024 ** 3, multi_processor_count=128)
    cuda, none = torch.cuda, (lambda *args, **kwargs: None)

    def no_card():
        """WanGP's parts test themselves on the card and go on without it when that fails. On a Windows without NVIDIA's driver
        PyTorch crashes here instead of saying so."""
        raise RuntimeError("There is no graphics card in this PC")
    cuda._lazy_init = no_card
    cuda.get_device_capability = lambda *args, **kwargs: (major, minor)
    cuda.get_device_properties = lambda *args, **kwargs: card
    cuda.get_device_name = lambda *args, **kwargs: card.name
    cuda.mem_get_info = lambda *args, **kwargs: (gb * 1024 ** 3, gb * 1024 ** 3)
    cuda.is_bf16_supported = lambda *args, **kwargs: True
    cuda.memory_reserved = cuda.memory_allocated = cuda.max_memory_allocated = lambda *args, **kwargs: 0
    cuda.empty_cache = cuda.synchronize = cuda.ipc_collect = cuda.reset_peak_memory_stats = none


calls = []  # what WanGP asked the model for


def whole(video):
    return video if video.dtype == torch.uint8 else ((video.float() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)


def generate(self, **asked):
    """In place of the model. A later window starts with the last frames of the one before; the control clip it gets leaves
    these out, all but one."""
    frames, height, width, before = asked["frame_num"], asked["height"], asked["width"], asked["prefix_frames_count"]
    guide = whole(asked["input_frames"])
    calls.append({"frames": frames, "size": (width, height), "before": before, "fps": asked["fps"], "phases": asked["guide_phases"],
                  "trust": asked["denoising_strength"], "words": asked["input_prompt"], "how": dict(ltx_tiled.own_job),
                  "loras": [os.path.basename(name) for name in asked["loras_selected"]]})
    out = torch.empty((3, frames, height, width), dtype=torch.uint8)
    if before:
        out[:, :before] = whole(asked["input_video"])[:, -before:]
    for index in range(before, frames):
        place = index - max(before - 1, 0)
        assert place < guide.shape[1], f"frame {index} of {frames} has no picture in the control clip of {guide.shape[1]}"
        out[:, index] = torch.nn.functional.interpolate(guide[:, place][None].float(), size=(height, width), mode="nearest")[0].to(torch.uint8)
    asked["callback"](-1, None, True, override_num_inference_steps=8, pass_no=1)
    for step in range(8):
        if self._interrupt:
            return None
        time.sleep(0.05)
        asked["callback"](step, None, False, pass_no=1)
    if "&" in asked["video_prompt_type"]:
        return {"x": ((out.float() / 255) ** 2.2).half(), "audio": None, "audio_sampling_rate": 48000, "hdr": True, "hdr_format": "linear_srgb",
                "hdr_transform": "acescct"}
    return {"x": out, "audio": np.zeros((int(frames / asked["fps"] * 48000), 2), np.float32), "audio_sampling_rate": 48000}


def without_the_model(link):
    """Load WanGP as the engine does, with `generate` in the model's place."""
    patch = ltx_tiled.apply_patches

    def patches():
        from models.ltx2 import ltx2
        ltx2.LTX2.generate = generate
        patch()
    ltx_tiled.apply_patches = patches
    assert link.load() == wangp.TESTED, f"this is WanGP {link.version}, the engine was made for {wangp.TESTED}"
    import wgp
    from models.ltx2.ltx2 import LTX2

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer, self._loras_adapters, self._loras_errors, self.cache = torch.nn.Linear(1, 1), {}, [], None

    class Offload:
        tiny_vae = None

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return lambda *args, **kwargs: 0

    def load_models(model_type, *args, **kwargs):
        if model_type == taomate.MODEL:
            loads.append(1)
            if "load" in failing:
                raise failing["load"]
            return SimpleNamespace(_interrupt=False, device="cpu", vae=SimpleNamespace(encode_condition=encode)), SimpleNamespace(release=lambda: None, unload_all=lambda: None)
        model, network = LTX2.__new__(LTX2), Network()
        model.__dict__.update(model=network, model_def=wgp.get_model_def(model_type), _interrupt=False, spatial_upsampler=object(), vae=None,
                              get_trans_lora=lambda: (network, None))
        wgp.transformer_type = model_type
        return model, Offload()
    wgp.load_models = load_models
    wgp.offload.load_loras_into_model = wgp.offload.unload_loras_from_model = wgp.offload.activate_loras = lambda *args, **kwargs: None
    exist = wgp.check_loras_exist

    def loras_exist(model_type, loras, *args, **kwargs):
        """No download: an empty file in the place of each."""
        for name in loras:
            file = Path(wgp.get_lora_local_path(wgp.get_lora_dir(model_type), name))
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        return exist(model_type, loras, *args, **kwargs)
    wgp.check_loras_exist = loras_exist


# ---- TaoMate: its model is replaced too, everything around it is WanGP's ----

pieces, tries, loads, encoded = [], [], [], []
failing = {}  # what goes wrong, and how often it is asked for


def encode(video, device=None, seed=0):
    """In place of the video encoder: every frame stays a picture."""
    encoded.append(whole(video).clone())
    return encoded[-1]


def taomate_draws(pipe, video, waveform, rate, **asked):
    """In place of refvsr.upscale_video: the same calls inside, and a piece that starts from finished frames keeps them."""
    from models.minimax_h3 import refvsr
    frames, height, width = video.shape[1:]
    target = (height * asked["scale"], width * asked["scale"])
    asked["set_progress_status"]("Preparing Source Video")
    tries.append(asked["tiled"])
    if "card full" in asked["prompt"] and not asked["tiled"]:
        raise torch.OutOfMemoryError("Allocation on device")
    made = refvsr.restore(pipe, whole(video)[None], None, target=target, visible=target, seed=asked["seed"])
    for step in range(3):
        if pipe._interrupt:
            return None
        time.sleep(0.05)
        asked["callback"](step - 1, None, step == 0, override_num_inference_steps=2)
    asked["set_progress_status"]("Decoding Restored Video")
    pieces.append({"first": whole(video)[:, 0].permute(1, 2, 0).numpy(), "frames": frames, "size": (width, height), "photos": [image.size for image in asked["images"]], "words": asked["prompt"],
                   "tiled": asked["tiled"], "strength": asked["strength"], "sound": waveform is not None, "how": dict(ltx_tiled.own_job)})
    return made[0]


def without_taomates_model(link):
    from contextlib import nullcontext
    from models.minimax_h3 import refvsr, refvsr_bridge
    from postprocessing.h3_face_refiner import runtime

    def restore(pipe, latent, audio, *, target, visible, seed):
        return refvsr._resize(pipe, None, latent, target)

    def resize(pipe, model, latent, target):
        return torch.stack([torch.nn.functional.interpolate(latent[:, :, index], size=target, mode="nearest") for index in range(latent.shape[2])], 2)
    refvsr.restore, refvsr._resize, refvsr.upscale_video = restore, resize, taomate_draws
    runtime.turbo_lora = lambda *args, **kwargs: nullcontext()
    refvsr_bridge.TaoMateRefVSR.download = lambda self, *args, **kwargs: True


class Bench:
    def __init__(self, folder, link, work):
        self.folder, self.link, self.work = folder, link, work

    def video(self, name, scenes, **facts):
        file = self.folder / "clips" / f"{name}.mp4"
        file.parent.mkdir(parents=True, exist_ok=True)
        return str(file) if file.is_file() else make_video(file, scenes, **{"width": 640, "height": 360, **facts})

    def run(self, source, stop=False, **facts):
        calls.clear()
        pieces.clear()
        tries.clear()
        loads.clear()
        encoded.clear()
        events = []
        job = Job({"source": source, "mode": "upscale", "speed": "fast", "size": "fullhd", "how": "one", "cuts": [0], "skipped": [],
                   "output": str(self.folder / "results"), "boxes": [], **facts}, self.work, self.link, events.append)
        if stop:
            def later():
                while not calls and not tries:  # until it draws; the messages come too seldom to go by
                    time.sleep(0.02)
                job.stop()
            threading.Thread(target=later, daemon=True).start()
        job.run()
        progress = [event["progress"] for event in events]
        assert progress == sorted(progress), "the bar went back"
        return events[-1]

    def done(self, source, **facts):
        end = self.run(source, **facts)
        assert end["state"] == "done", end["error"]
        return end["result"]

    def exact(self, source, **facts):
        """Every frame once and in order, the speed and the sound of the source."""
        made, clip = media.probe(self.done(source, **facts)["files"][0]), media.probe(source)
        numbers = [number_of(frame) for frame in media.frames_of(made)]
        assert numbers == list(range(clip.frames)), numbers
        assert abs(made.fps - clip.fps) < 0.01 and made.audio, made
        return made


BOX = {"id": "a", "name": "Face", "text": "a {seed} face", "photo": None, "size": 0.4, "trust": 0.8, "moves": False, "keys": {"0": [320, 200]}}


def one_shot(bench):
    made = bench.exact(bench.video("one", (45,), fps=30))
    assert (made.width, made.height) == (1920, 1088)
    assert calls[0]["phases"] == 1 and calls[0]["fps"] == 30 and calls[0]["how"]["tiles"] == "quality" and calls[0]["how"]["from_video"]


def two_k_with_a_box(bench):
    photo = media.save_image(scene(5, 1, 200, 200), bench.folder / "clips" / "face.png")
    made = bench.exact(bench.video("one", (45,), fps=30), speed="full", size="2k", boxes=[{**BOX, "photo": photo}])
    assert (made.width, made.height) == (2048, 1152)
    room, area = calls
    assert room["phases"] == 1 and room["how"]["tiles"] == "quality" and not room["how"]["from_video"]
    assert area["size"] == (1024, 576) and area["trust"] == 0.8 and area["words"].startswith("a (seed) face") and area["how"]["reference"]


def other_speeds(bench):
    for fps in (60, 24000 / 1001, 12):
        bench.exact(bench.video(f"speed{round(fps)}", (40,), fps=fps))


def shots(bench):
    bench.exact(bench.video("shots", (30, 45, 20), fps=25), cuts=[0, 30, 75], skipped=[30])
    assert [call["frames"] for call in calls] == [41, 33]


def upright(bench):
    made = bench.exact(bench.video("tall", (20,), width=360, height=640))
    assert (made.width, made.height) == (1088, 1920)


def a_picture(bench):
    picture = media.save_image(scene(5, 99, 900, 700), bench.folder / "clips" / "picture.png")
    result = bench.done(picture, boxes=[{**BOX, "keys": {"0": [450, 350]}}])
    assert number_of(media.read_image(result["files"][0])) == 99 and result["kind"] == "image"


def two_windows(bench):
    """Longer than the model takes at once: WanGP makes it in two passes that share 17 frames."""
    sizes, recipes.SIZES["fullhd"] = recipes.SIZES["fullhd"], (1024, 576)
    try:
        bench.exact(bench.video("long", (520,), fps=30, width=320, height=180))
    finally:
        recipes.SIZES["fullhd"] = sizes
    assert [call["before"] for call in calls] == [0, recipes.OVERLAP]


def hdr(bench):
    source = bench.video("one", (45,), fps=30)
    made = media.probe(bench.done(source, mode="hdr")["files"][0])
    assert made.hdr and made.audio and made.frames == 45 and made.fps == 30 and any("sdr-to-hdr" in name for name in calls[0]["loras"])


def stop(bench):
    assert bench.run(bench.video("stopped", (45,), fps=30), stop=True)["state"] == "stopped"
    bench.exact(bench.video("stopped", (45,), fps=30))  # and it works again after that


def real_skin(bench):
    """Real skin with WanGP's own packages, by itself and after a render. No stand-in: this needs no model."""
    source = str(bench.folder / "clips" / "face.mp4")
    with media.Writer(source, 640, 480, 24, crf=4) as writer:
        for index in range(30):
            writer.write(face(at=(300 + index, 235)))
    before = media.frames_of(media.probe(source))
    result = bench.done(source, mode="skin", skin={"strength": 1.0})
    made = media.probe(result["files"][0])
    changed = np.stack([np.abs(new.astype(int) - old) for new, old in zip(media.frames_of(made), before)])
    assert made.frames == 30 and result["skin"] and not calls
    assert changed[:, 180:350, 270:360].mean() > 3 * changed[:, :, :120].mean(), "the face did not change more than the rest"
    look = bench.work.skin(source, 15, (0, 30), skin.read({}), 1920, None)
    assert Path(look["after"]).is_file() and len(look["faces"]) == 1
    own = bench.folder / "skin"  # their films have names that the clips have too
    own.mkdir(exist_ok=True)
    for check in (skin_checks.only_on_the_face, skin_checks.on_a_picture, skin_checks.small_faces_in_large_pictures, skin_checks.a_box_goes_with_a_face,
                  skin_checks.every_face_of_a_picture_is_named):
        check(own)
    result = bench.done(source, skin={})
    assert calls and Path(result["files"][0]).name.endswith("_skin.mp4")


GIVEN = {"photos": [], "text": "", "repaint": 0.65}


def with_taomate(bench):
    """The clip is laid at a third of the finished size, one photo is turned by its EXIF note, and the shot stays in one piece."""
    from PIL import Image
    photo = bench.folder / "clips" / "turned.jpg"
    photo.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(scene(5, 1, 300, 200)).save(photo, exif=exif)
    made = bench.exact(bench.video("one", (45,), fps=30), mode="taomate", taomate={**GIVEN, "photos": [{"photo": str(photo), "text": "Ana", "shot": None}]})
    assert (made.width, made.height) == (1920, 1080) and not calls and len(pieces) == 1
    piece = pieces[0]
    assert piece["frames"] == 45 and piece["size"] == (640, 384) and piece["photos"] == [(200, 300)] and piece["strength"] == 0.65 and not piece["tiled"]
    assert piece["words"].startswith("The video shows Ana, exactly as in <Picture 1>. Crisp") and piece["sound"]
    shown = piece["first"]  # filled up to 384 rows with the picture mirrored, not with its last row again and again
    assert np.array_equal(shown[:12], shown[24:12:-1]) and np.array_equal(shown[-12:], shown[-14:-26:-1]) and not np.array_equal(shown[0], shown[8])
    assert bench.link.held and not bench.link._ltx_held
    bench.exact(bench.video("one", (45,), fps=30), speed="full")  # and LTX gets the card back
    assert calls and not bench.link._taomate_held


def with_taomate_shots(bench):
    bench.exact(bench.video("shots", (30, 45, 20), fps=25), mode="taomate", taomate=GIVEN, cuts=[0, 30, 75], skipped=[30])
    assert len(pieces) == 2


def with_taomate_whole(bench):
    """A shot of a large clip stays in one piece, where WanGP itself would cut it after 218 frames."""
    bench.exact(bench.video("large", (240,), fps=24, width=1280, height=640), mode="taomate", taomate=GIVEN)
    assert [piece["frames"] for piece in pieces] == [240]


def with_taomate_long(bench):
    """Longer than it takes at once: the second piece starts from the finished frames of the first."""
    sizes, taomate.SIZES["fullhd"] = taomate.SIZES["fullhd"], (640, 360)
    try:
        bench.exact(bench.video("longer", (420,), fps=30, width=320, height=180), mode="taomate", taomate=GIVEN)
    finally:
        taomate.SIZES["fullhd"] = sizes
    assert len(pieces) == 2 and pieces[0]["frames"] + pieces[1]["frames"] == 420 + taomate.MEET, [piece["frames"] for piece in pieces]
    handed = [int(video.shape[2]) for video in encoded if video.shape[3] == 512]  # 360 rows and the border
    assert handed == [taomate.MEET], f"the second piece did not start from finished frames: {handed}"


def with_taomate_card_full(bench):
    bench.exact(bench.video("one", (45,), fps=30), mode="taomate", taomate={**GIVEN, "text": "card full"})
    assert tries == [False, True]


def with_taomate_colours(bench):
    """A clip that says BT.709 keeps its colours, with its sound (which TaoMate hears) and without."""
    plain = Path(bench.video("one", (45,), fps=30))
    marked = media.seal(plain, plain.with_name("marked.mp4"), plain, 30, (1, 1, 1))
    before = np.mean([frame.reshape(-1, 3).mean(0) for frame in media.frames_of(media.probe(marked))], axis=0)
    made = bench.exact(marked, mode="taomate", taomate=GIVEN)
    after = np.mean([frame.reshape(-1, 3).mean(0) for frame in media.frames_of(made)], axis=0)
    assert pieces[0]["sound"] and np.abs(after - before).max() < 0.7, (before, after)


def with_taomate_errors(bench):
    """Loading and saving are tried once, not five times, and the person reads what was wrong."""
    source = bench.video("errors", (45,), fps=30)
    bench.link.release()
    failing["load"] = OSError("The paging file is too small for this operation to complete. (os error 1455)")
    try:
        end = bench.run(source, mode="taomate", taomate=GIVEN)
    finally:
        failing.clear()
    assert end["state"] == "error" and "ran out of memory (RAM)" in end["error"] and len(loads) == 1, (end["error"], loads)
    from shared.utils import audio_video
    append = audio_video._append_video_chunk

    def full(*args, **kwargs):
        raise OSError("No space left on device")
    audio_video._append_video_chunk = full
    try:
        end = bench.run(source, mode="taomate", taomate=GIVEN)
    finally:
        audio_video._append_video_chunk = append
    assert end["state"] == "error" and "could not be saved" in end["error"] and len(tries) == 1, (end["error"], tries)
    bench.exact(source, mode="taomate", taomate=GIVEN)


def with_taomate_stopped(bench):
    source = bench.video("stopped", (45,), fps=30)
    assert bench.run(source, stop=True, mode="taomate", taomate=GIVEN)["state"] == "stopped"
    bench.exact(source, mode="taomate", taomate=GIVEN)


JOBS = {job.__name__: job for job in (one_shot, two_k_with_a_box, other_speeds, shots, upright, a_picture, two_windows, hdr, stop, real_skin, with_taomate, with_taomate_shots,
                                       with_taomate_whole, with_taomate_long, with_taomate_card_full, with_taomate_colours, with_taomate_errors, with_taomate_stopped)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wangp", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--card", choices=CARDS, default="40", help="the kind of card to pretend")
    parser.add_argument("jobs", nargs="*", choices=[[], *JOBS])
    asked = parser.parse_args()
    pretend_a_card(asked.card)
    folder = Path(asked.work).resolve()
    work = Work(folder / "work")
    media.use_wangp(asked.wangp)
    link = wangp.Wangp(asked.wangp, folder / "config", folder / "models", folder / "loras", [], work.path("wangp"))
    without_the_model(link)
    missing, only_hdr, for_taomate = link.missing_models()
    failed = [] if len(missing) > 5 and [name for name, size in only_hdr] == [os.path.basename(link.wgp.get_model_def(recipes.MODEL)["ltx2_lora_hdr"])] else ["missing_models"]
    print(f"{len(missing)} model files would be downloaded, and for HDR {only_hdr}")
    print(f"For TaoMate: {for_taomate}")
    if not {"taomate_refvsr_1550_adapter_bf16.safetensors", "taomate_refvsr_1550_upsampler_bf16.safetensors"} <= {name for name, size in for_taomate or []}:
        failed.append("missing_models of TaoMate")
    without_taomates_model(link)
    bench = Bench(folder, link, work)
    for name in asked.jobs or JOBS:
        began = time.monotonic()
        try:
            JOBS[name](bench)
            print(f"PASSED {name} in {time.monotonic() - began:.0f} s", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"FAILED {name}", flush=True)
    assert link.held and not link.release()
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")
    print("All jobs passed")


if __name__ == "__main__":
    main()
