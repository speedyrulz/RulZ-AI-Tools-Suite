"""Drawn people for screenshots that need faces (RulZ Image Organizer). Nobody here exists.

Every picture is drawn with Pillow from made-up values: calm cartoon portraits and full figures, with plain first
names. The face finder that ships with the app (YuNet) reads them as faces.

    python make_demo_people.py OUT_DIR --manifest people.json

OUT_DIR gets the pictures (with EXIF dates). The manifest, written outside OUT_DIR, says who is where in each
picture: name, face box (0 to 1), expression and pose. The capture script names the found faces by it.
Needs Pillow + numpy.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from demo_guard import MARK, own_folder

# name: skin, hair colour, hair style, eyes, top, face width, face length, glasses, beard
PEOPLE = {
    "Anna":   ((233, 190, 162), (120, 66, 34), "long", (76, 116, 96), (176, 72, 84), 1.00, 1.00, False, None),
    "Marcus": ((122, 82, 60), (26, 20, 18), "crop", (62, 40, 26), (46, 92, 128), 1.06, 1.02, False, "full"),
    "Priya":  ((178, 124, 88), (22, 18, 20), "bun", (58, 34, 22), (214, 150, 52), 0.96, 0.98, False, None),
    "Tom":    ((240, 202, 178), (206, 160, 92), "short", (78, 128, 164), (70, 128, 84), 1.04, 0.98, True, None),
    "Lena":   ((244, 208, 188), (228, 196, 128), "bob", (92, 138, 176), (92, 86, 150), 0.95, 1.00, False, None),
    "David":  ((214, 164, 130), (92, 92, 96), "bald", (90, 84, 70), (88, 94, 104), 1.08, 1.04, True, "full"),
    "Mei":    ((238, 196, 160), (30, 24, 26), "bob", (48, 30, 22), (60, 140, 140), 1.00, 0.95, True, None),
    "Omar":   ((172, 120, 84), (36, 26, 20), "curly", (54, 36, 24), (232, 226, 214), 0.98, 1.05, False, "short"),
    "Sofia":  ((206, 154, 116), (60, 34, 24), "curly", (84, 56, 34), (196, 96, 56), 0.98, 1.00, False, None),
    "Erik":   ((236, 188, 160), (168, 76, 38), "short", (80, 130, 120), (58, 66, 84), 1.00, 1.07, False, "short"),
    "Grace":  ((96, 64, 48), (30, 22, 20), "afro", (50, 32, 22), (232, 190, 70), 1.00, 0.98, False, None),
    "Walter": ((230, 186, 164), (218, 218, 214), "short", (108, 132, 150), (112, 74, 66), 1.05, 1.02, True, "full"),
}
LEGS = {"trousers": (54, 62, 84), "khaki": (150, 124, 92), "dark": (38, 40, 48), "denim": (70, 100, 140)}
SCENERY = ["park", "room", "sky", "wall", "evening", "beach", "studio"]


def _mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _background(rng, w, h, kind) -> Image.Image:
    top, bottom = {
        "park": ((168, 200, 222), (94, 134, 82)), "room": ((206, 192, 172), (150, 128, 108)),
        "sky": ((86, 140, 204), (208, 228, 240)), "wall": ((132, 162, 170), (96, 122, 134)),
        "evening": ((74, 62, 112), (228, 150, 108)), "beach": ((132, 190, 224), (222, 196, 152)),
        "studio": ((78, 82, 96), (40, 42, 52)),
    }[kind]
    t = np.linspace(0, 1, h)[:, None, None]
    arr = np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t
    img = Image.fromarray(np.repeat(arr, w, 1).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    if kind in ("park", "evening"):
        for _ in range(60):
            r = rng.uniform(0.03, 0.1) * h
            x, y = rng.uniform(0, w), rng.uniform(0.35, 0.72) * h
            c = (62, 108, 60) if kind == "park" else (255, 196, 130)
            d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(rng.integers(50, 130)),))
    elif kind == "room":
        x = rng.uniform(0.05, 0.2) * w
        d.rectangle([x, 0.08 * h, x + 0.24 * w, 0.46 * h], fill=(236, 240, 244, 220))
        d.line([x + 0.12 * w, 0.08 * h, x + 0.12 * w, 0.46 * h], fill=(160, 140, 118, 255), width=max(2, w // 160))
        d.rectangle([0.72 * w, 0.2 * h, 0.96 * w, 0.23 * h], fill=(112, 90, 72, 220))
    elif kind in ("sky", "beach"):
        for _ in range(9):
            x, y = rng.uniform(0, w), rng.uniform(0.05, 0.4) * h
            rx, ry = rng.uniform(0.08, 0.22) * w, rng.uniform(0.02, 0.05) * h
            d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(255, 255, 255, 90))
    img = img.filter(ImageFilter.GaussianBlur(max(2, w / 110)))
    if kind == "beach":
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0.62 * h, w, 0.7 * h], fill=(70, 130, 164))
        d.rectangle([0, 0.7 * h, w, h], fill=(216, 188, 142))
    return img


def _head(spec, expression, turn, size) -> tuple[Image.Image, Image.Image, tuple[float, float]]:
    """The head on two clear layers, `size` pixels wide per head width: the hair that falls behind the neck, and the
    head itself. Returns them and where the face's middle is."""
    skin, hair, style, eyes, _top, fw, fl, glasses, beard = spec
    s = size / 300.0
    W, H = int(560 * s), int(640 * s)
    cx, cy = 280, 320
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    half, long = 140 * fw, 182 * fl
    shade, light = _mix(skin, (60, 30, 20), 0.22), _mix(skin, (255, 244, 230), 0.16)

    def P(pts):
        return [(x * s, y * s) for x, y in pts]

    def E(x0, y0, x1, y1, fill):
        d.ellipse([x0 * s, y0 * s, x1 * s, y1 * s], fill=fill)

    def L(pts, fill, width):
        d.line(P(pts), fill=fill, width=max(1, int(width * s)), joint="curve")

    # hair behind the neck (its own layer, under the body: in one layer with the face it looks like a beard)
    back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(back)
    if style == "long":
        d.rounded_rectangle(P([(cx - half - 34, cy - 196), (cx + half + 34, cy + 240)]), 150 * s, fill=hair)
    elif style == "bob":
        d.rounded_rectangle(P([(cx - half - 30, cy - 196), (cx + half + 30, cy + 130)]), 130 * s, fill=hair)
    d = ImageDraw.Draw(im)
    if style == "bun":
        E(cx - 66, cy - 262, cx + 66, cy - 140, hair)
        E(cx - half - 16, cy - long - 26, cx + half + 16, cy + 40, hair)
    elif style == "afro":
        E(cx - half - 78, cy - long - 76, cx + half + 78, cy + 70, hair)
    elif style == "curly":
        for k in range(17):
            a = np.pi * (0.9 + 1.2 * k / 16)
            x, y = cx + np.cos(a) * (half + 8), cy - 40 + np.sin(a) * (long - 4)
            E(x - 46, y - 46, x + 46, y + 46, hair)
    elif style in ("short", "crop"):
        lift = 30 if style == "short" else 12
        E(cx - half - 12, cy - long - lift, cx + half + 12, cy + 20, hair)
    # ears and face
    for side in (-1, 1):
        E(cx + side * half - 24, cy - 26, cx + side * half + 24, cy + 46, shade)
    E(cx - half, cy - long, cx + half, cy + long * 0.55, skin)
    d.polygon(P([(cx - half, cy - 20), (cx - half * 0.86, cy + 96), (cx - half * 0.44, cy + long - 12),
                 (cx, cy + long + 2), (cx + half * 0.44, cy + long - 12), (cx + half * 0.86, cy + 96),
                 (cx + half, cy - 20)]), fill=skin)
    off = turn * 34  # features move sideways: a slight turn of the head
    # hair over the forehead
    if style in ("long", "bob"):
        d.chord(P([(cx - half - 4, cy - long - 10), (cx + half + 4, cy + 8)]), 180, 360, fill=hair)
        d.polygon(P([(cx - half, cy - 100), (cx + 50, cy - long + 20), (cx - 20, cy - 108), (cx - half, cy - 30)]),
                  fill=hair)
        d.polygon(P([(cx + half, cy - 100), (cx + 40, cy - long + 16), (cx + 92, cy - 106), (cx + half, cy - 40)]),
                  fill=hair)
    elif style in ("short", "crop", "curly", "bun", "afro"):
        low = -92 if style in ("crop", "bun", "afro") else -80
        d.chord(P([(cx - half + 2, cy - long - 6), (cx + half - 2, cy - long - 6 + 2 * (long + low))]), 180, 360,
                fill=hair)
    else:  # bald: hair only at the sides
        for side in (-1, 1):
            E(cx + side * half - 26, cy - 92, cx + side * half + 14, cy + 6, hair)
    brow = _mix(hair, (60, 40, 30), 0.45) if sum(hair) > 450 else hair
    ex = 62 * fw
    wide = 1.35 if expression == "surprised" else 1.0
    for side in (-1, 1):
        x, y = cx + side * ex + off, cy - 10
        lift = {"surprised": -16, "sad": 0}.get(expression, 0)
        inner = -10 if expression == "sad" else 0
        L([(x - side * 34, y - 34 + lift + inner), (x, y - 44 + lift), (x + side * 36, y - 32 + lift)], brow, 12)
        E(x - 34, y - 19 * wide, x + 34, y + 19 * wide, shade)
        E(x - 29, y - 14 * wide, x + 29, y + 14 * wide, (250, 248, 244))
        E(x - 13 + off * 0.2, y - 13, x + 13 + off * 0.2, y + 13, eyes)
        E(x - 6 + off * 0.2, y - 6, x + 6 + off * 0.2, y + 6, (16, 12, 12))
        E(x + off * 0.2 + 2, y - 8, x + off * 0.2 + 8, y - 2, (255, 255, 255))
        d.arc(P([(x - 31, y - 17 * wide), (x + 31, y + 17 * wide)]), 195, 345, fill=_mix(skin, (20, 10, 10), 0.62),
              width=max(1, int(6 * s)))
    # nose
    d.polygon(P([(cx + off, cy - 8), (cx - 24 + off * 1.4, cy + 72), (cx + 24 + off * 1.4, cy + 72)]), fill=light)
    E(cx - 27 + off * 1.3, cy + 60, cx + 27 + off * 1.3, cy + 86, _mix(skin, shade, 0.55))
    E(cx - 19 + off * 1.3, cy + 58, cx + 19 + off * 1.3, cy + 80, light)
    # beard under the mouth
    mx, my = cx + off, cy + 122
    if beard:
        tone = _mix(skin, hair, 1.0 if beard == "full" else 0.55)
        d.chord(P([(cx - half * 0.9, cy - 10), (cx + half * 0.9, cy + long + (22 if beard == "full" else 4))]),
                18, 162, fill=tone)
        E(mx - 58, my - 30, mx + 58, my + 30, skin)
        L([(mx - 52, my - 20), (mx, my - 30), (mx + 52, my - 20)], tone, 14)
    lip = _mix(skin, (150, 40, 50), 0.62)
    if expression == "happy":
        d.chord(P([(mx - 54, my - 44), (mx + 54, my + 30)]), 14, 166, fill=lip)
        d.chord(P([(mx - 44, my - 32), (mx + 44, my + 20)]), 18, 162, fill=(248, 244, 238))
    elif expression == "surprised":
        E(mx - 24, my - 20, mx + 24, my + 32, lip)
        E(mx - 13, my - 9, mx + 13, my + 22, (84, 30, 34))
    elif expression == "sad":
        d.arc(P([(mx - 44, my - 2), (mx + 44, my + 50)]), 205, 335, fill=lip, width=max(1, int(12 * s)))
    else:
        L([(mx - 40, my), (mx, my + 4), (mx + 40, my)], lip, 12)
        L([(mx - 24, my + 14), (mx + 24, my + 14)], _mix(skin, lip, 0.5), 8)
    if glasses:
        for side in (-1, 1):
            x = cx + side * ex + off
            d.rounded_rectangle(P([(x - 48, cy - 40), (x + 48, cy + 24)]), 22 * s, outline=(52, 44, 44),
                                width=max(1, int(7 * s)))
        L([(cx - ex + off + 48, cy - 16), (cx + ex + off - 48, cy - 16)], (52, 44, 44), 7)
    return _lit(back), _lit(im), (cx * s, (cy + 4) * s)


def _lit(layer: Image.Image) -> Image.Image:
    """A soft light from the left."""
    arr = np.asarray(layer.convert("RGB"), np.float32) * np.linspace(1.08, 0.86, layer.width)[None, :, None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out.putalpha(layer.getchannel("A"))
    return out


def _limb(d, pts, width, fill):
    d.line(pts, fill=fill, width=int(width), joint="curve")
    for x, y in (pts[0], pts[-1]):
        d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=fill)


def _figure(img, spec, x, head_y, head_w, pose, legs):
    """Body below a head of width head_w at (x, head_y). pose: None (head and shoulders), standing or sitting."""
    d = ImageDraw.Draw(img)
    skin, top = spec[0], spec[4]
    u = head_w
    sh = head_y + u * 0.98  # shoulder line
    _limb(d, [(x, head_y + u * 0.4), (x, sh)], u * 0.42, _mix(skin, (60, 30, 20), 0.2))
    if pose is None:
        d.rounded_rectangle([x - u * 1.25, sh - u * 0.18, x + u * 1.25, sh + u * 4], u * 0.7, fill=top)
        d.polygon([(x - u * 0.34, sh - u * 0.19), (x + u * 0.34, sh - u * 0.19), (x, sh + u * 0.28)],
                  fill=_mix(skin, (60, 30, 20), 0.12))
        return
    pant, dim = LEGS[legs], _mix(LEGS[legs], (0, 0, 0), 0.25)
    hip = sh + u * 2.0
    shoe = (44, 34, 30)
    if pose == "standing":
        for side in (-1, 1):
            knee = (x + side * u * 0.46, hip + u * 1.5)
            foot = (x + side * u * 0.52, hip + u * 3.0)
            _limb(d, [(x + side * u * 0.36, hip), knee, foot], u * 0.56, pant)
            d.ellipse([foot[0] - u * 0.34 + side * u * 0.12, foot[1], foot[0] + u * 0.34 + side * u * 0.12,
                       foot[1] + u * 0.36], fill=shoe)
    else:  # sitting: on a bench, thighs towards the camera, shins down
        seat = hip + u * 0.35
        d.rectangle([x - u * 2.3, seat, x + u * 2.3, seat + u * 0.28], fill=(128, 92, 62))
        for side in (-2.0, 2.0):
            d.rectangle([x + side * u - u * 0.1, seat, x + side * u + u * 0.1, seat + u * 2.0], fill=(88, 62, 44))
        for side in (-1, 1):
            knee = (x + side * u * 0.82, hip + u * 0.45)
            foot = (x + side * u * 0.8, hip + u * 2.25)
            _limb(d, [(x + side * u * 0.36, hip), knee], u * 0.66, pant)
            _limb(d, [knee, foot], u * 0.5, dim)
            d.ellipse([foot[0] - u * 0.34, foot[1], foot[0] + u * 0.34, foot[1] + u * 0.36], fill=shoe)
    d.rounded_rectangle([x - u * 0.86, sh - u * 0.16, x + u * 0.86, hip + u * 0.24], u * 0.36, fill=top)
    for side in (-1, 1):
        shoulder = (x + side * u * 0.82, sh + u * 0.2)
        elbow = (x + side * u * 1.08, sh + u * 1.2)
        hand = (x + side * u * (1.08 if pose == "standing" else 0.55), sh + u * (2.2 if pose == "standing" else 2.05))
        _limb(d, [shoulder, elbow], u * 0.42, top)
        _limb(d, [elbow, hand], u * 0.34, _mix(top, (0, 0, 0), 0.12))
        d.ellipse([hand[0] - u * 0.17, hand[1] - u * 0.17, hand[0] + u * 0.17, hand[1] + u * 0.17], fill=skin)


def picture(seed, size, kind, people) -> tuple[Image.Image, list[dict]]:
    """One picture. people: dicts with name, x, y (head middle, 0 to 1), head (width as a share of the picture's
    height), and optionally expression, turn, tilt, pose, legs."""
    rng = np.random.default_rng(seed)
    w, h = size
    k = 2  # drawn twice as large, then scaled down for smooth edges
    img = _background(rng, w * k, h * k, kind).convert("RGB")
    faces = []
    for p in people:
        spec = PEOPLE[p["name"]]
        x, y, hw = p["x"] * w * k, p["y"] * h * k, p["head"] * h * k
        expression, pose = p.get("expression", "happy"), p.get("pose")
        back, head, (fx, fy) = _head(spec, expression, p.get("turn", 0.0), int(hw * 1.07))
        for layer, body_next in ((back, True), (head, False)):
            layer = layer.rotate(p.get("tilt", 0.0), Image.BICUBIC, center=(fx, fy))
            img.paste(layer, (int(x - fx), int(y - fy)), layer)
            if body_next:
                _figure(img, spec, x, y, hw, pose, p.get("legs", "trousers"))
        unit = hw * 1.07 / 300.0
        half_w, half_h = 130 * spec[5] * unit, 170 * spec[6] * unit
        faces.append({"name": p["name"], "box": [(x - half_w) / (w * k), (y - half_h * 0.8) / (h * k),
                                                 2 * half_w / (w * k), 1.8 * half_h / (h * k)],
                      "expression": expression, "pose": pose})
    img = img.resize((w, h), Image.LANCZOS)
    arr = np.asarray(img, np.float32) + rng.normal(0, 2.6, (h, w, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), faces


def scenes() -> list[dict]:
    """The pictures, always the same: portraits of every person, some pairs, and full figures."""
    rng = np.random.default_rng(41)
    out = []
    shots = {"Anna": 11, "Marcus": 9, "Priya": 8, "Tom": 6, "Lena": 5, "David": 5, "Mei": 4, "Omar": 4, "Sofia": 3,
             "Erik": 3, "Grace": 3, "Walter": 2}
    moods = ["happy", "happy", "neutral", "happy", "surprised", "happy", "neutral", "sad"]
    for n, (name, count) in enumerate(shots.items()):
        for i in range(count):
            wide = i % 3 == 2
            size = (1400, 933) if wide else (960, 1200) if i % 3 == 0 else (1100, 1100)
            first = i == 0
            out.append({"size": size, "kind": SCENERY[(n * 3 + i * 2) % len(SCENERY)], "people": [{
                "name": name, "expression": "happy" if first else moods[(i + n) % len(moods)],
                "x": 0.5 if first else float(rng.uniform(0.38, 0.62)),
                "y": 0.42 if wide else 0.4, "head": 0.24 if first else float(rng.uniform(0.19, 0.27)),
                "turn": 0.0 if first else float(rng.choice([-0.5, -0.25, 0, 0.25, 0.5])),
                "tilt": 0.0 if first else float(rng.choice([-9, -5, 0, 0, 5, 9]))}]})
    for a, b, kind, ea, eb in [("Anna", "Marcus", "park", "happy", "happy"), ("Priya", "Lena", "beach", "happy", "neutral"),
                               ("Tom", "Anna", "evening", "neutral", "happy"), ("Marcus", "David", "room", "happy", "happy"),
                               ("Mei", "Omar", "sky", "surprised", "happy")]:
        out.append({"size": (1600, 1066), "kind": kind, "people": [
            {"name": a, "x": 0.32, "y": 0.42, "head": 0.23, "expression": ea, "tilt": 4},
            {"name": b, "x": 0.68, "y": 0.44, "head": 0.23, "expression": eb, "tilt": -4}]})
    for name, pose, kind, legs in [("Marcus", "standing", "park", "khaki"), ("Anna", "standing", "beach", "denim"),
                                   ("Priya", "standing", "wall", "dark"), ("Tom", "standing", "sky", "denim"),
                                   ("Lena", "sitting", "park", "dark"), ("Anna", "sitting", "room", "khaki"),
                                   ("David", "standing", "room", "trousers"), ("Grace", "sitting", "beach", "denim")]:
        out.append({"size": (1400, 1400), "kind": kind, "people": [  # square: the app's tiles show all of it
            {"name": name, "pose": pose, "legs": legs, "x": 0.5, "y": 0.15 if pose == "standing" else 0.21,
             "head": 0.12, "expression": "happy"}]})
    # a few months each, several pictures in each: a person's page, a search and the Standing filter then show rows
    # that look like a real library (short month names, or the viewer's date line wraps)
    months = {"Marcus": [6, 4, 6, 4, 2, 6, 4, 2, 4], "Priya": [7, 7, 5, 7, 3, 5, 7, 3], "Anna": [6]}
    pairs = {("Anna", "Marcus"): 6, ("Marcus", "David"): 4, ("Priya", "Lena"): 7}
    standing = {"Marcus": 6, "Anna": 6, "Priya": 6, "Tom": 4, "David": 4}
    taken: dict[str, int] = {}
    for shot in out:
        first = shot["people"][0]
        names = tuple(p["name"] for p in shot["people"])
        if len(names) > 1:
            if names in pairs:
                shot["month"] = pairs[names]
        elif first.get("pose"):
            if first["pose"] == "standing":
                shot["month"] = standing[names[0]]
        else:
            i = taken[names[0]] = taken.get(names[0], -1) + 1
            if i < len(months.get(names[0], [])):
                shot["month"] = months[names[0]][i]
    return out


def generate(out: str, manifest: str) -> list[dict]:
    os.makedirs(out, exist_ok=True)
    rows = []
    shots = scenes()
    order = np.random.default_rng(7).permutation(len(shots))  # so that one month holds many people
    for number, index in enumerate(order):
        shot = shots[int(index)]
        img, faces = picture(100 + int(index), shot["size"], shot["kind"], shot["people"])
        month = shot.get("month", 1 + number * 11 // len(shots))  # January to November 2026
        when = datetime(2026, month, 1 + (number * 7) % 27, 9 + number % 10, (number * 13) % 60, 0)
        name = f"IMG_{2140 + number * 9}.jpg"
        ex = Image.Exif()
        stamp = when.strftime("%Y:%m:%d %H:%M:%S")
        ex[306] = stamp
        ex[0x8769] = {36867: stamp, 36868: stamp}
        ex[271] = "RulZ Demo"
        ex[272] = "Drawn Camera"
        path = os.path.join(out, name)
        img.save(path, "JPEG", quality=92, optimize=True, exif=ex)
        os.utime(path, (when.timestamp(), when.timestamp()))
        rows.append({"file": name, "faces": faces})
    with open(manifest, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rows, fh, indent=1)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    if os.path.exists(a.manifest) and not (Path(a.out) / MARK).is_file():
        ap.error(f"{a.manifest} already exists")
    own_folder(Path(a.out))  # stops when it holds files that no capture script made
    print(len(generate(a.out, a.manifest)), "pictures")
