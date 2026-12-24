"""Clips of a video model (PAN 2, MiniMax H3).

Samples and probes: the frames as an animated WebP beside the still the galleries, the scorers and the run report
read. A WebP plays in every browser as an image, so it needs no player and no video codec.

Training clips: video files in a dataset (train_frames above 1) are read with PyAV (`av`, which bundles its own
FFmpeg). Which frames a clip takes follows ai-toolkit's dataloader (toolkit/dataloader_mixins.py):
  - "fps" (default): real time from the start of the video, at the model's frame rate (24): frame i is the source
    frame nearest i * source_fps / 24, so motion keeps its speed and the tail that does not fit is left out
    (ai-toolkit's auto_frame_count + trim_auto_frame_count_tail, the one it recommends for MiniMax H3). A video too
    short for that is spread over instead (its own fallback).
  - "spread": the whole video squeezed or stretched onto the frame count, evenly spaced (ai-toolkit's default,
    shrink_video_to_frames), which speeds motion up on a long video.
Frames are decoded in one sequential pass (no seeking, which lands off by a frame on B-frame streams)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def clip_path(still: str | Path) -> Path:
    """The clip that belongs to a sample or probe picture: the same name, .webp."""
    return Path(still).with_suffix(".webp")


def to_uint8(frames) -> np.ndarray:
    """[F, 3, H, W] in [-1, 1] (a tensor) -> [F, H, W, 3] uint8. One frame at a time: the whole clip at once takes
    several fp32 copies of it in RAM."""
    frames = frames.permute(0, 2, 3, 1)
    out = np.empty(tuple(frames.shape), np.uint8)
    for i in range(len(out)):
        out[i] = ((frames[i].float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")
    return out


def still_index(n_frames: int) -> int:
    """The frame saved as the clip's still (and scored, for a probe): the middle one."""
    return max(0, int(n_frames) // 2)


def save_clip(path: str | Path, frames: np.ndarray, fps: float, quality: int = 80) -> Path:
    """frames: [F, H, W, 3] uint8. Returns the path written."""
    path = Path(path)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, format="WEBP", save_all=True, append_images=images[1:], duration=max(1, round(1000 / fps)),
                   loop=0, quality=quality, method=3)
    return path


def video_info(path: str | Path) -> tuple[int, int, int, float]:
    """(width, height, frame count, frames per second) of a video file from its header. The frame count is the
    container's (or duration x rate when it has none), so it can be off by a few; reading tolerates that."""
    import av

    with av.open(str(path)) as c:
        st = c.streams.video[0]
        w, h = int(st.codec_context.width), int(st.codec_context.height)
        fps = float(st.average_rate or st.guessed_rate or 24.0)
        n = int(st.frames or 0)
        if n <= 0:
            dur = float(st.duration * st.time_base) if st.duration is not None else (
                float(c.duration) / 1e6 if c.duration else 0.0)
            n = int(round(dur * fps))
        rot = _rotation(st)
        # modern FFmpeg and PyAV keep a phone clip's rotation as a display matrix, which only the decoded frames
        # report (frame.rotation): the first one tells
        try:
            for frame in c.decode(st):
                rot = _frame_rotation(frame, rot)
                break
        except Exception:  # noqa: BLE001  (a damaged first frame: the size from the header, as before)
            pass
    if rot in (90, 270):
        w, h = h, w
    return w, h, max(1, n), fps


def _frame_rotation(frame, fallback: int = 0) -> int:
    """The clockwise display rotation (0, 90, 180, 270) a decoded frame carries, else `fallback` (an older PyAV has no
    VideoFrame.rotation). PyAV reports it counter-clockwise."""
    rot = getattr(frame, "rotation", None)
    if rot is None:
        return fallback
    try:  # (0: nothing in the display matrix, so a rotation the stream's tag or side data gave still counts)
        return int(round(-float(rot))) % 360 or fallback
    except (TypeError, ValueError):
        return fallback


def _rotation(stream) -> int:
    """The display rotation a phone video carries (0, 90, 180, 270), from its side data or metadata."""
    try:
        for sd in getattr(stream, "side_data", None) or []:
            rot = getattr(sd, "rotation", None)
            if rot is not None:
                return int(round(-float(rot))) % 360
    except Exception:  # noqa: BLE001 - older PyAV: no side data
        pass
    try:
        return int(stream.metadata.get("rotate", 0)) % 360
    except (TypeError, ValueError):
        return 0


def pick_frames(total: int, src_fps: float, frames: int, fps: float, mode: str = "fps") -> list[int]:
    """The source frame indices of a clip of `frames` frames at `fps` (see the module docstring). Ascending, and
    repeated where a short video has to be stretched."""
    total, frames = max(1, int(total)), max(1, int(frames))
    last = total - 1
    if frames == 1:
        return [0]
    ratio = (src_fps / fps) if src_fps and src_fps > 0 else 1.0
    if mode == "fps" and round((frames - 1) * ratio) <= last:
        return [min(int(round(i * ratio)), last) for i in range(frames)]
    step = last / (frames - 1)
    return [min(int(round(i * step)), last) for i in range(frames)]


def _decode(path: str | Path, need: list[int], transform=None) -> tuple[dict, int]:
    """The frames at the indices `need` (ascending) as upright PIL RGB pictures (or what `transform` makes of each, so
    a caller can shrink a frame as it is read instead of holding every picked frame at full size), and how many
    frames were decoded: all of the video's when it ended before need[-1]."""
    import av

    got: dict[int, Image.Image] = {}
    wanted = set(need)
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        rot = _rotation(st)
        k = 0
        for frame in c.decode(st):
            if k in wanted:
                img = frame.to_image().convert("RGB")
                r = _frame_rotation(frame, rot)
                if r in (90, 180, 270):  # counter-clockwise in PIL: the display turns it clockwise
                    img = img.rotate(-r, expand=True)
                got[k] = transform(img) if transform else img
            k += 1
            if k > need[-1]:
                break
    return got, k


def first_frame(path: str | Path) -> Image.Image:
    """A video's first frame as an upright PIL RGB picture (the frame every training clip starts on: pick_frames' 0):
    an image-to-video family's start picture for samples (Wan 2.2 I2V-A14B)."""
    got, _ = _decode(path, [0])
    if 0 not in got:
        raise ValueError(f"{path}: no video frame could be read")
    return got[0]


def read_frames(path: str | Path, frames: int, fps: float, mode: str = "fps", transform=None,
                exact: bool = False) -> list:
    """A clip of `frames` frames (PIL RGB pictures, upright) from a video file. A container that holds fewer frames
    than its header said (a WebM or MKV without a frame count, whose duration includes a longer audio track) is read
    again with the frames picked from the ones it has: else every index past its end was its last frame, a frozen
    tail in "spread" mode. transform: applied to each upright frame as it is decoded (the result is returned in its
    place). exact: such a short video raises instead (a clip trained with its sound: frames picked again would be
    stretched against the real-time sound window decided from the header's count)."""
    _, _, total, src_fps = video_info(path)
    want = pick_frames(total, src_fps, frames, fps, mode)
    need = sorted(set(want))
    got, decoded = _decode(path, need, transform)
    if exact and decoded <= need[-1]:
        raise ValueError(f"{Path(path).name} holds {decoded} video frames, fewer than its header says ({total}), so "
                         f"its {frames} frames cannot be read in real time beside its sound: re-encode the video "
                         "(e.g. ffmpeg -i in.mkv -c:v libx264 -c:a aac out.mp4) or trim it to its video length")
    if got and 1 < decoded <= need[-1]:  # the video ended before the last frame asked for
        want = pick_frames(decoded, src_fps, frames, fps, mode)
        need = sorted(set(want))
        if any(i not in got for i in need):
            got, _ = _decode(path, need, transform)
    if not got:
        raise ValueError(f"no video frames could be read from {path}")
    last_read = max(got)
    return [got[min(i, last_read)] for i in want]
