"""What WanGP is asked for: sizes, words and settings of the two kinds of renders, the whole picture and one box."""
import re

from .areas import TILE_H, TILE_W, area_box
from .ltx_tiled import SPATIAL_SCALE, TILE_LONG, TILE_MODES, TILE_SHORT, _axis_tiles

MODEL = "ltx2_25_22B_distilled"
REFINE_LORA = "https://huggingface.co/DeepBeepMeep/LTX-2/resolve/main/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"
HDR_LORA = "https://huggingface.co/DeepBeepMeep/LTX-2/resolve/main/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors"  # WanGP adds it itself
# WanGP's "config": "" is the normal decoder of the model. The NAD Diffusion Decoder loses small faces where 8 frames share a
# latent, all but the first of a shot; it stays for HDR, where it is given whole frames in between that only it can use.
DECODER, HDR_DECODER = "", "vae=NAD Diffusion Decoder"
SEED = 78355457
WINDOW, OVERLAP = 481, 17  # frames of one pass of the model; a longer clip is made in several, which overlap
GENERAL = "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage"
DETAIL = " Sharp photographic detail, natural texture, fine surface detail, natural film grain."
SIZES = {"fullhd": (1920, 1088), "2k": (2048, 1152)}
TILES = "quality"  # windows overlap by half: less is not meant for this LoRA
SPARE = 8  # frames made after the last one and cut off again: the last frames of a pass lose detail
FROM_VIDEO = "0.909375,0.725,0.421875"  # the last 3 of the model's 8 steps, for a start from the clip


def render_size(clip_w, clip_h, size):
    """The video's own shape at the chosen size: the same number of pixels as that size, sides rounded to 64 (LTX needs it).
    16:9 gives exactly 1920x1088 / 2048x1152; a wider, squarer or upright video keeps its shape instead of being cropped."""
    long_side, short_side = SIZES[size]
    aspect = max(min(clip_w / max(clip_h, 1), 4.0), 0.25)
    height = (long_side * short_side / aspect) ** 0.5
    return max(int(round(height * aspect / 64)) * 64, 576), max(int(round(height / 64)) * 64, 576)


def made_size(clip_w, clip_h, size):
    """The size the finished video really has. WanGP lays the clip into the size asked for by its own rule (fit_canvas 0)
    and rounds each side to 64 again: a 1536x640 clip asked at 2368x960 comes out at 2304x960."""
    width, height = render_size(clip_w, clip_h, size)
    scale = (height * width / (clip_h * clip_w)) ** 0.5
    return round(clip_w * scale / 64) * 64, round(clip_h * scale / 64) * 64


def windows_of(width, height):
    """How many windows one step of the whole picture takes: for the time left only."""
    long_side, short_side = (TILE_SHORT, TILE_LONG) if height > width else (TILE_LONG, TILE_SHORT)
    return (len(_axis_tiles(width // SPATIAL_SCALE, long_side // SPATIAL_SCALE, TILE_MODES[TILES]))
            * len(_axis_tiles(height // SPATIAL_SCALE, short_side // SPATIAL_SCALE, TILE_MODES[TILES])))


def passes(frames):
    """How many times the model runs over a clip of this length."""
    return 1 if frames <= WINDOW else -(-(frames - OVERLAP) // (WINDOW - OVERLAP))


def length(frames, spare=0):
    """What WanGP is asked to make: 8n+1 frames, with the spare ones unless they would take one more pass of the model."""
    def up(count):
        return (max(int(count), 1) + 6) // 8 * 8 + 1
    longer = up(frames + spare)
    return longer if passes(longer) == passes(up(frames)) else up(frames)


def _settings(clip_path, prompt, frames, width, height, spare=0):
    return {
        "model_type": MODEL, "prompt": prompt, "negative_prompt": "", "image_mode": 0, "resolution": f"{width}x{height}",
        "video_length": length(frames, spare), "seed": SEED, "force_fps": "control", "num_inference_steps": 8,
        "custom_sigmas": "", "guidance_phases": 1, "audio_scale": 1, "repeat_generation": 1, "multi_prompts_gen_type": "FG",
        "multi_images_gen_type": 0, "activated_loras": [REFINE_LORA], "loras_multipliers": "1", "image_prompt_type": "",
        "input_video_strength": 1, "video_prompt_type": "|VG", "video_guide": str(clip_path), "keep_frames_video_guide": "",
        "denoising_strength": 1, "masking_strength": 0, "video_guide_outpainting": "#", "video_guide_outpainting_ratio": "",
        "replace_voice_method": "", "audio_prompt_type": "", "sliding_window_size": WINDOW, "sliding_window_overlap": OVERLAP,
        "sliding_window_discard_last_frames": 0, "sliding_window_trim_first_frames": 0, "temporal_upsampling": "", "spatial_upsampling": "",
        "postprocess_audio": "", "NAG_scale": 1, "config": DECODER, "video_quality": "libx264_8",
    }


def room_settings(clip_path, frames, width, height, speed="fast", hdr=False, spare=0):
    """The whole picture: Refine Details on the Distilled model, fused windows, always at full size.
    fast = 3 steps that start from the clip itself; full = all 8 steps, from noise.
    hdr = LTX's conversion of normal colours to HDR, in the two phases of hdr_two_phase.py.
    -> (WanGP's settings, what ltx_tiled has to know)"""
    if hdr:
        return {**_settings(clip_path, GENERAL, frames, width, height), "guidance_phases": 2,
                "video_prompt_type": "|VG&", "config": HDR_DECODER}, {"kind": "room", "tiles": TILES}
    settings = _settings(clip_path, GENERAL, frames, width, height, spare)
    if speed == "fast":
        settings["custom_sigmas"] = FROM_VIDEO
    return settings, {"kind": "room", "tiles": TILES, "plain": True, "from_video": speed == "fast", "spare": spare}


def area_settings(area_clip, prompt, frames, trust=1.0, spare=0):
    """One run on one window: the recipe the LoRA was trained with. trust: how closely the box keeps to the video, lower = freer."""
    settings = _settings(area_clip, prompt, frames, TILE_W, TILE_H, spare)
    settings["denoising_strength"] = min(max(float(trust), 0.4), 1.0)
    return settings, {"kind": "area", "plain": True, "spare": spare}


def words(text):
    """The person's words for a box, without the signs WanGP reads as commands: {variables}, [/window commands], and lines that
    start with # or !"""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = text.translate(str.maketrans("{}[]", "()()")).lstrip("#! ").strip()[:2000]
    return (text.rstrip(". ") + "." + DETAIL) if text.rstrip(". ") else GENERAL


# ---- boxes over time ----

def thing_centre(box, frame):
    """Where the box is on a frame: its keys, joined by straight glides (held before the first and after the last)."""
    frames = sorted(box["keys"])
    if not box["moves"] or len(frames) == 1 or frame <= frames[0]:
        return box["keys"][frames[0]]
    if frame >= frames[-1]:
        return box["keys"][frames[-1]]
    later = next(index for index, key in enumerate(frames) if key >= frame)
    a, b = frames[later - 1], frames[later]
    share = (frame - a) / (b - a)
    (ax, ay), (bx, by) = box["keys"][a], box["keys"][b]
    return ax + (bx - ax) * share, ay + (by - ay) * share


def thing_boxes(width, height, frames, box):
    """One rectangle for a still box, one per frame for one that moves."""
    if not box["moves"] or len(box["keys"]) == 1:
        return area_box(width, height, *thing_centre(box, 0), box["size"])
    return [area_box(width, height, *thing_centre(box, frame), box["size"]) for frame in range(frames)]


def spots(width, height, frames, box, start=0, total=None):
    """Where the box is over time, for the compare view: {"name", "width", "points": [[share of the time, x, y]]}, all shares.
    start, total: where the shot lies in the whole video."""
    total = frames if total is None else total
    points = []
    keys = sorted(key for key in box["keys"] if 0 <= key < frames) if box["moves"] else []
    keys = keys[::len(keys) // 200 + 1]  # a box that goes with a face can have a place on nearly every frame
    for frame in sorted({*range(0, frames, max(frames // 12, 1)), *keys, frames - 1}):
        x0, y0, w, h = area_box(width, height, *thing_centre(box, frame), box["size"])
        points.append([round((start + frame) / max(total - 1, 1), 4), round((x0 + w / 2) / width, 4), round((y0 + h / 2) / height, 4)])
    return {"name": box["name"], "width": round(area_box(width, height, *thing_centre(box, 0), box["size"])[2] / width, 4), "points": points}
