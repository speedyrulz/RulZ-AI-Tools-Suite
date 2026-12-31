"""A stand-in for WanGP: the same `render`, but the "model" only enlarges the clip. The rest of the engine is the real one.
Run as a program it speaks the engine's protocol, for tests of the app without a graphics card."""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from upscaler import media  # noqa: E402
from upscaler.errors import CardFull, Stopped, UserError  # noqa: E402
from upscaler.refine import recipes, taomate  # noqa: E402


class StandIn:
    """shrink: the finished clips are that much smaller than the real ones, so tests are quick."""

    def __init__(self, output, shrink=4, step=0.0, change=None):
        self.output, self.shrink, self.step, self.change = Path(output), shrink, step, change
        self.on_change = lambda: None
        self.loaded = self.held = False
        self.jobs = []  # (settings, how) of every render
        self.fail = None
        self.fits = ("Off", "2x2")
        self.clips = []  # what TaoMate was handed over

    def load(self):
        if not self.loaded:
            self.loaded = True
            self.on_change()
        return "24.11"

    def missing_models(self):
        return [("ltx-2.5.safetensors", 23_000_000_000), ("refine.safetensors", None)], [("hdr.safetensors", 1_310_000_000)], [("taomate.safetensors", 1_900_000_000)]

    def release(self):
        self.held = False
        self.on_change()
        return False

    def render(self, settings, how, on_status, on_download, stopping):
        self.load()
        self.jobs.append((dict(settings), dict(how)))
        self.held = True
        self.on_change()
        print("printed by a library")  # must never reach the app's line
        if self.fail:
            raise UserError(self.fail)
        if how["kind"] == "taomate":
            return self.taomate(settings, how, on_status, on_download, stopping)
        guide = media.probe(settings["video_guide"])
        width, height = (int(side) for side in settings["resolution"].split("x"))
        if how["kind"] == "room":
            width, height = width // self.shrink // 2 * 2, height // self.shrink // 2 * 2
        frames = [media.resize(frame, width, height) for frame in media.frames_of(guide)]
        if self.change:
            frames = [self.change(frame, how) for frame in frames]
        on_download({"filename": "a.safetensors", "completed": 5, "total": 10, "speed": 2, "file_index": 1, "file_count": 1})
        on_download(None)
        windows = recipes.passes(guide.frames)
        for window in range(1, windows + 1):
            passes = [(40, "Denoising")] if settings["guidance_phases"] == 1 else [
                (20, "Denoising First Phase"), (76, "Denoising First Phase"), (95, "VAE Decoding"), (20, "Denoising Second Phase"), (63, "Denoising Second Phase")]
            for percent, words in ((10, "Loading Model"), (18, "Encoding Prompt"), *passes, (95, "VAE Decoding")):  # as WanGP 24.11 counts
                if stopping():
                    raise Stopped()
                time.sleep(self.step)
                on_status(words, SimpleNamespace(progress=percent, window_index=window, window_count=windows, status=words))
        if how.get("still"):
            media.save_image(frames[len(frames) // 2], how["still"])
        target = self.output / f"{len(self.jobs)}_wangp.mp4"
        with media.Writer(target, width, height, guide.fps, crf=8) as writer:
            for frame in frames:
                writer.write(frame)
        return self.hdr(target) if "&" in settings["video_prompt_type"] else str(target)

    def taomate(self, settings, how, on_status, on_download, stopping):
        """A shot of TaoMate, with the steps WanGP 24.11 names. It fits on the card in the ways of `self.fits` only."""
        clip = media.probe(settings["video_source"])
        self.clips.append(clip)
        width, height = (side // self.shrink // 2 * 2 for side in how["size"])
        on_status("Loading Model MiniMax H3 Ref2VA Pruned 20B...", None)
        on_download({"filename": "h3.safetensors", "completed": 5, "total": 10, "speed": 2})
        on_download(None)
        for piece in range(1, taomate.pieces(clip.frames) + 1):
            for phase, done, total in (("Preparing Source Video", None, None), ("Encoding Text Prompt", None, None), ("TaoMate-RefVSR Denoising", 0, 2),
                                       ("TaoMate-RefVSR", 1, 2), ("TaoMate-RefVSR", 2, 2), ("Decoding Restored Video", None, None)):
                if stopping():
                    raise Stopped()
                time.sleep(self.step)
                how["tell"](phase, done, total, piece)
                if how["tiling"] not in self.fits:
                    raise CardFull("The graphics card ran out of memory.")
        frames = [media.resize(frame, width, height) for frame in media.frames_of(clip)]
        if self.change:
            frames = [self.change(frame, how) for frame in frames]
        target = self.output / f"{len(self.jobs)}_post.mp4"
        with media.Writer(target, width, height, clip.fps, crf=8) as writer:
            for frame in frames:
                writer.write(frame)
        return str(target)

    @staticmethod
    def hdr(file):
        """The same pictures in the kind of file WanGP makes for HDR: HEVC, 10 bits, PQ."""
        target = file.with_name(f"{file.stem}_hdr.mp4")
        worked, said = media.run(["-i", str(file), "-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
                                  "-x265-params", "log-level=error:hdr10=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc", str(target)])
        assert worked, said
        return str(target)


def main():
    """stand_in.py [--shrink N] [--step seconds] and then the arguments of service.py"""
    import argparse
    import service
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shrink", type=int, default=4)
    parser.add_argument("--step", type=float, default=0.0)
    own, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    from upscaler import wangp

    def instead(folder, config, models, loras, shared, output, shared_loras=None, work=None):
        return StandIn(output, own.shrink, own.step)
    wangp.Wangp = instead
    service.main()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    main()
