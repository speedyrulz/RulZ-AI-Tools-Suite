"""Ask an AI helper which visual flaws it sees in a few sample images (the Runs tab's "Spot flaws" button).

Nothing here sends anything by itself: the UI asks the user to confirm every time, then calls ask_flaws() from a
worker thread. The images are re-encoded first (RGB PNG, no metadata, at most MAX_SIDE pixels on the long side) and
the context holds only the task, the flaw list and the answer format: no paths, run or job names, prompts, trigger
words or captions.
"""

from __future__ import annotations

import json
import re

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import advisor, thumbs

MAX_IMAGES = 6
MAX_SIDE = 1024
MAX_WHY = 240
QUESTION = "Which of the listed flaws do you see in the images? Answer with the JSON only."


@dataclass
class Suggestion:
    id: str
    images: list[int]
    why: str


@dataclass
class FlawAnswer:
    status: str  # "ok", "declined", "unusable" or "failed"
    suggestions: list[Suggestion] = field(default_factory=list)
    raw: str = ""
    message: str = ""  # a plain sentence for the user when status is not "ok"


# ---------------------------------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------------------------------

def prepare_images(paths: list[Path | str], out_dir: Path | str) -> list[Path]:
    """Re-encode each image as an RGB PNG without metadata (no text chunks, EXIF or ICC profile), longest side at
    most MAX_SIDE, as img1.png, img2.png ... in out_dir. ValueError above MAX_IMAGES or for an unreadable image
    (the message names the file name only)."""
    from PIL import Image

    paths = list(paths)
    if len(paths) > MAX_IMAGES:
        raise ValueError(f"Choose at most {MAX_IMAGES} images (got {len(paths)}).")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done: list[Path] = []
    for i, src in enumerate(paths, 1):
        name = Path(src).name
        try:
            with Image.open(src) as im:
                thumbs.turn_upright(im)
                if im.mode != "RGB":  # convert() copies an RGB image too: 64 MB at 16 MP
                    im = im.convert("RGB")
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                clean = Image.new("RGB", im.size)  # a fresh image carries none of the source's info
                clean.paste(im)
            dest = out / f"img{i}.png"
            clean.save(dest, format="PNG")
        except Exception as e:  # noqa: BLE001 - Pillow raises many kinds for a bad file
            raise ValueError(f"Could not read the image {name}.") from e
        done.append(dest)
    return done


# ---------------------------------------------------------------------------------------------------------------------
# Context and answer
# ---------------------------------------------------------------------------------------------------------------------

def visual_flaws(knowledge: Any) -> list[Any]:
    return [s for s in getattr(knowledge, "symptoms", {}).values() if getattr(s, "kind", "") in ("visual", "both")]


def build_context(knowledge: Any) -> str:
    lines = [
        "# Sample image check", "",
        "The image files img1.png, img2.png and so on in this folder are sample images made during the training of "
        "a person LoRA. Judge only visible technical flaws in the images. Do not describe the person or anything "
        "else in the images, and do not identify anyone.", "",
        "## Flaws you may report", "",
    ]
    for s in visual_flaws(knowledge):
        lines.append(f"- `{s.id}`: {s.label}. {s.description}")
    lines += [
        "", "## Answer format", "",
        "Answer with JSON only, nothing before or after it:", "",
        '{"flaws": [{"id": "<flaw id>", "images": [1, 3], "why": "<one sentence>"}]}', "",
        "Use only the flaw ids listed above. images holds the numbers of the images that show the flaw "
        "(1 is img1.png). Give an empty list, {\"flaws\": []}, when you see none of them.", "",
        "## Question", "", QUESTION, "",
    ]
    return "\n".join(lines)


_REFUSAL = re.compile(r"can.?t (help|assist|do|comply|analy|describe|review|view|process)|cannot|unable to|"
                      r"not able to|won.?t be able|i.?m sorry|i apologi[sz]e|against (my|our)|policy|"
                      r"not allowed|decline|explicit|sexual|nudity|nude|inappropriate|safety", re.I)


def _find_json(text: str) -> dict | None:
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("flaws"), list):
            return obj
    return None


def _int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def parse_answer(text: str, known_ids: Any, n_images: int) -> FlawAnswer:
    """status "ok" (JSON found, suggestions possibly empty), "declined" (empty text, or a refusal with no JSON) or
    "unusable" (text without the asked JSON). Unknown ids and image numbers outside 1..n_images are dropped, an id
    given twice is merged, why is capped."""
    raw = text or ""
    if not raw.strip():
        return FlawAnswer("declined", [], raw, "The AI gave no answer. It may have declined to look at the images.")
    obj = _find_json(raw)
    if obj is None:
        if _REFUSAL.search(raw):
            return FlawAnswer("declined", [], raw, "The AI declined to judge the images. This does not mean there "
                              "are no flaws.")
        return FlawAnswer("unusable", [], raw, "The AI did not answer in the asked format. This does not mean "
                          "there are no flaws.")
    known = set(known_ids)
    merged: dict[str, Suggestion] = {}
    for item in obj["flaws"]:
        if not isinstance(item, dict):
            continue
        fid = item.get("id")
        if not isinstance(fid, str) or fid not in known:
            continue
        imgs_raw = item.get("images")
        nums = [n for n in (_int(x) for x in (imgs_raw if isinstance(imgs_raw, list) else []))
                if n is not None and 1 <= n <= n_images]
        why = " ".join(str(item.get("why") or "").split())
        if len(why) > MAX_WHY:
            why = why[:MAX_WHY - 3].rstrip() + "..."
        cur = merged.get(fid)
        if cur is None:
            merged[fid] = Suggestion(fid, sorted(set(nums)), why)
        else:
            cur.images = sorted(set(cur.images) | set(nums))
            if not cur.why:
                cur.why = why
    if not merged:
        # An empty answer is "no flaws" only when it is a clean one: entries that named no flaw from the list, or
        # refusal wording around the JSON, mean the images were not judged.
        if any(isinstance(item, dict) for item in obj["flaws"]):
            return FlawAnswer("unusable", [], raw, "The AI named no flaw from the list. This does not mean there "
                              "are no flaws.")
        if _REFUSAL.search(raw):
            return FlawAnswer("declined", [], raw, "The AI declined to judge the images. This does not mean there "
                              "are no flaws.")
    return FlawAnswer("ok", list(merged.values()), raw)


def ask_flaws(provider: str, knowledge: Any, image_paths: list[Path | str], model: str | None = None,
              timeout: int = 600) -> FlawAnswer:
    """Prepare the images in a fresh temp folder, ask the provider, parse the answer. Blocks: call it from a worker
    thread. ValueError from prepare_images (too many or unreadable images) propagates. A CLI failure comes back as
    status "failed" with advisor's explanation in message."""
    with tempfile.TemporaryDirectory(prefix="rulz-flawspot-", ignore_cleanup_errors=True) as tmp:
        prepared = prepare_images(image_paths, tmp)
        res = advisor.ask(provider, build_context(knowledge), QUESTION, model=model, timeout=timeout,
                          images=prepared)
    if not res.ok:
        if "returned no answer" in res.text.split("\n", 1)[0]:  # advisor.ask: exit 0 with empty output
            return parse_answer("", [], len(prepared))
        return FlawAnswer("failed", [], "", res.text)
    return parse_answer(res.text, [s.id for s in visual_flaws(knowledge)], len(prepared))
