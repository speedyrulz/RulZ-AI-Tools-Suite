"""Real skin, part 2: lay the scanned skin on one picture. From crisalida-studio's skin_lay.py (MIT, see THIRD_PARTY_NOTICES.md),
changed for this app: it runs on the processor only.

Bumps are real millimetres, the light is measured from the shot itself, and the face underneath is never drawn again: every dot of it is only made a little
brighter or darker, and gets a little shine where it already shines."""
from __future__ import annotations

import functools
import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import follow

SKINS = Path(__file__).resolve().parent / "face" / "skins"
M = 4096
LINEAR = ("pit", "brown", "red", "shine", "rough")


# ---- small tools (all pictures are 1 x channels x rows x columns) ----

def to_linear(b):
    return torch.where(b <= .04045, b / 12.92, ((b.clamp_min(0) + .055) / 1.055) ** 2.4)


def to_screen(l):
    return torch.where(l <= .0031308, l * 12.92, 1.055 * l.clamp_min(1e-9) ** (1 / 2.4) - .055)


def _line(s, like):
    r = max(int(math.ceil(3 * s)), 1)
    x = torch.arange(-r, r + 1, device=like.device, dtype=like.dtype)
    k = torch.exp(-x * x / (2 * s * s))
    return k / k.sum(), r


def blur(m, s):
    """Gaussian. A wide one is done on a small copy, which looks the same."""
    if s < .25:
        return m
    h, w = m.shape[-2:]
    k = 1
    while s / k > 4 and min(h, w) // (k * 2) > 16:
        k *= 2
    small = F.interpolate(m, size=(max(h // k, 1), max(w // k, 1)), mode="area") if k > 1 else m
    line, r = _line(s / k, m)
    c = small.shape[1]
    r = min(r, small.shape[-1] - 1, small.shape[-2] - 1)
    line = line[len(line) // 2 - r:len(line) // 2 + r + 1]
    line = line / line.sum()
    small = F.conv2d(F.pad(small, (r, r, 0, 0), mode="reflect"), line.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    small = F.conv2d(F.pad(small, (0, 0, r, r), mode="reflect"), line.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False) if k > 1 else small


def slope(m):
    """how m changes to the right and down, per dot"""
    p = F.pad(m, (1, 1, 1, 1), mode="replicate")
    return (p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / 2, (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / 2


def sample(m, u, v, mode="bilinear"):
    """m at the places u, v (0..1 over the whole map)"""
    return F.grid_sample(m, torch.stack([u * 2 - 1, v * 2 - 1], -1), mode=mode, padding_mode="border", align_corners=False)


def length(m):
    """how long each arrow is (torch's own norm() is ten times slower on the processor)"""
    return torch.sqrt((m * m).sum(1, keepdim=True))


def soft_step(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


# ---- whose skin ----

class Map:
    """One person's skin, moved around by the seed."""

    def __init__(self, name, device):
        folder = SKINS / name
        ranges = json.loads((folder / "ranges.json").read_text(encoding="utf-8"))
        self.name, self.device, self.levels, self.lock = name, device, {}, threading.Lock()

        def load(k):
            lo, hi = ranges[k]
            data = np.fromfile(folder / f"{k}.webp", np.uint8)                 # cv2.imread stumbles over folder names with accents
            m = torch.from_numpy(cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)).to(device)[None, None].float()
            m = m / 255 * (hi - lo) + lo
            return m if m.shape[-1] == M else F.interpolate(m, size=(M, M), mode="bilinear", align_corners=False)
        self.bumps = load("h") * 100                                            # hundredths of a millimetre
        self.rest = torch.cat([load(k) for k in LINEAR], 1)

    def _level(self, step):
        """the maps softened to 1.19 ^ step dots, and made smaller when that loses nothing"""
        with self.lock:
            if step not in self.levels:
                s = 2 ** (step / 4)
                k = 1
                while s / k > 1.8:
                    k *= 2
                out = []
                dots = lambda k: self.levels[k][0].shape[-1] ** 2
                while self.levels and sum(map(dots, self.levels)) + (M // k) ** 2 > 3.2 * M * M:      # three full-size copies at most: each takes 0.4 GB
                    self.levels.pop(max(self.levels, key=dots))                # the biggest ones go first, and of those the oldest: max() gives the first it finds
                for m in (self.bumps, self.rest):
                    soft = torch.empty(1, m.shape[1], M // k, M // k, dtype=m.dtype, device=m.device)
                    for c in range(m.shape[1]):                                # one layer at a time: all five at once left gigabytes of throwaway copies in memory
                        one = m[:, c:c + 1].float()
                        soft[:, c:c + 1] = blur(F.avg_pool2d(one, k) if k > 1 else one, math.sqrt(max(s * s - (k * k - 1) / 12, .01)) / k)
                    out.append(soft)
                self.levels[step] = out
            return self.levels[step]

    def at(self, u, v, soft):
        """-> bumps in mm, and the other maps, as seen by a lens that can't see anything finer than `soft` dots of the map"""
        x = 4 * math.log2(max(soft, .3))
        a, share = math.floor(x), x - math.floor(x)
        grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)
        out = 0
        for step, part in ((a, 1 - share), (a + 1, share)):
            if part < .02:
                continue
            b, r = self._level(step)
            get = lambda m, mode: F.grid_sample(m.float(), grid, mode=mode, padding_mode="border", align_corners=False)
            out = out + part * torch.cat([get(b, "bicubic") / 100, get(r, "bilinear")], 1)
        return out[:, :1], out[:, 1:]


    def sized(self, u, v, soft, size, folds=False):
        """The same with smaller or bigger pores. The map is a whole face, so it can't be stretched as one piece: every small patch of about a centimetre is made bigger
        or smaller around its own middle, and the patches flow into each other. Bigger pores also get deeper, but a little less than they get wider: else the skin turns into leather.
        folds: this scan has the big lines of its own face in it. They stay where they are, and only what is finer changes its size."""
        if abs(size - 1) < .01:
            return self.at(u, v, soft)
        cells = 17.                                                             # patches from one side of the map to the other
        x, y = u * cells - v * cells * .57735, v * cells * 1.1547
        bx, by = x.floor(), y.floor()
        fx, fy = x - bx, y - by
        up = fx + fy < 1
        corners = ((torch.where(up, bx, bx + 1), torch.where(up, by, by + 1), (1 - fx - fy).abs()), (bx, by + 1, torch.where(up, fy, 1 - fx)), (bx + 1, by, torch.where(up, fx, 1 - fy)))
        bumps = rest = whole = square = 0
        for cx, cy, share in corners:
            share = (share ** 3)[:, None]
            my = cy / 1.1547
            mu, mv = (cx + my * .57735) / cells, my / cells
            pu, pv = mu + (u - mu) / size, mv + (v - mv) / size
            b, r = self.at(pu, pv, soft / size)
            if folds:
                far = self.at(pu, pv, 11. / size)
                b, r = b - far[0], r - far[1]
            bumps, rest, whole, square = bumps + share * b, rest + share * r, whole + share, square + share * share
        bumps, rest = (size if size < 1 else size ** .5) * bumps / square.sqrt(), rest / whole
        if folds:
            far = self.at(u, v, 11.)
            bumps, rest = bumps + far[0], rest + far[1]
            rest = torch.cat([rest[:, :3], rest[:, 3:4].clamp_min(.2), rest[:, 4:].clamp_min(0)], 1)   # shine and roughness can't go below what a scan can hold
        return bumps, rest


_maps, _maps_lock, _later = {}, threading.Lock(), None


def forget_later(seconds=180):
    """The skins stay ready while somebody moves the sliders, and go out of memory (about 1.5 GB) when nobody did for three minutes."""
    global _later
    with _maps_lock:
        if _later:
            _later.cancel()
        _later = threading.Timer(seconds, forget)
        _later.daemon = True
        _later.start()


def map_of(name, device):
    with _maps_lock:
        key = (name, str(device))
        if key not in _maps:
            for old in [k for k in _maps if k[1] == str(device)][:-1]:          # two people at most: the one before and this one
                _maps.pop(old)
            _maps[key] = Map(name, device)
        return _maps[key]


def forget():
    global _later
    with _maps_lock:
        _maps.clear()
        if _later:
            _later.cancel()
            _later = None


# ---- laying it on ----

POWERS = follow.POWERS
LOUDEST = .18                                                                   # how far the skin may push the light up and down, on average
_BLUE = {}


def _ph(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return torch.stack([x ** a * y ** b * z ** c for a, b, c in POWERS], 1)


def _light_slope(n, c):
    """how the light changes when the skin tilts a little: right, down, forward"""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    out = [0, 0, 0]
    for k, (a, b, d) in enumerate(POWERS):
        if a:
            out[0] = out[0] + c[k] * a * x ** (a - 1) * y ** b * z ** d
        if b:
            out[1] = out[1] + c[k] * b * x ** a * y ** (b - 1) * z ** d
        if d:
            out[2] = out[2] + c[k] * x ** a * y ** b
    return torch.stack([o if torch.is_tensor(o) else torch.zeros_like(x) for o in out], 1)


@functools.lru_cache(maxsize=1)
def keep_map(device):
    return torch.from_numpy(follow.KEEP_MAP.astype(np.float32)).to(device)[None, None]


class Layer:
    """One face in one shot, ready to get its skin."""

    def __init__(self, track, device):
        self.t, self.device = track, device
        self.stills = [torch.from_numpy(still).to(device)[None] for still in track.still]      # skin or hair, stubble, pull: one for every piece of a long shot
        self.keep = keep_map(device)

    def static(self, i):
        share = self.t.share[i]
        return sum(float(part) * still for part, still in zip(share, self.stills) if part > 0)

    def geometry(self, i):
        """The slow part that stays on the processor: where every dot of the window sits on the skin. Can be made ahead, several at once."""
        t = self.t
        x = t.x(i)
        uv = t.uv(i, x)
        ok = np.isfinite(uv[..., 0])
        filled = np.nan_to_num(uv) * ok[..., None]
        soft = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 6)
        far = cv2.GaussianBlur(filled, (0, 0), 6) / np.maximum(soft, 1e-3)[..., None]
        uv = np.where(ok[..., None], filled, far).astype(np.float32)
        inside = cv2.GaussianBlur(cv2.erode(ok.astype(np.float32), np.ones((11, 11))), (0, 0), 4.)
        lips = np.zeros(ok.shape, np.uint8)
        cv2.fillPoly(lips, [np.round(t.P[i][follow.LIPS, :2] * 16).astype(np.int32)], 255, shift=4)
        r = max(1, int(round(np.linalg.norm(t.P[i][234, :2] - t.P[i][454, :2]) * .012)))
        lips = cv2.GaussianBlur(cv2.dilate(lips, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(np.float32) / 255, (0, 0), r * .8)
        q0, q1 = max(i - 1, 0), min(i + 1, t.n - 1)
        full = lambda j: (t.P[j][:468, :2] + .5) * t.win[j, 0] + t.win[j, 1:]
        move = np.median((full(q1) - full(q0)) / max(q1 - q0, 1), 0)
        ys, xs = np.nonzero(ok)
        return dict(uv=uv, weight=t.weight(i, x) * t.seen(i), normal=t.normals(i), mask=inside * (1 - lips), ok=ok, move=move, box=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    def box(self, i, geo, w, h):
        """the part of the whole picture that changes: x0, y0, x1, y1 (even numbers, for the colour of a video, except at the edge of an odd picture)"""
        k, ox, oy = self.t.win[i]
        x0, y0, x1, y1 = geo["box"]
        a = [int(math.floor(x0 * k + ox)) - 8, int(math.floor(y0 * k + oy)) - 8, int(math.ceil(x1 * k + ox)) + 8, int(math.ceil(y1 * k + oy)) + 8]
        return [min(max(a[0], 0), w) // 2 * 2, min(max(a[1], 0), h) // 2 * 2, min((max(a[2], 0) + 1) // 2 * 2, w), min((max(a[3], 0) + 1) // 2 * 2, h)]

    @torch.inference_mode()
    def paint(self, picture, i, geo, box, mix, shutter=.08, dot=.66):
        """picture: the cut-out of the frame, 1 x 3 (RGB, 0..1) -> the same cut-out with the skin on. mix = what skin.mix_of() makes.
        dot: how soft the picture itself is, in its own dots. The skin must never be sharper than the picture under it."""
        t, dev = self.t, self.device
        put = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        B = to_linear(picture.clamp(0, 1))
        h, w = B.shape[-2:]
        k, ox, oy = (float(a) for a in t.win[i])
        S = follow.SIDE
        gx = ((torch.arange(w, device=dev, dtype=torch.float32) + box[0] + .5 - ox) / k / S).view(1, 1, -1).expand(1, h, w)
        gy = ((torch.arange(h, device=dev, dtype=torch.float32) + box[1] + .5 - oy) / k / S).view(1, -1, 1).expand(1, h, w)
        uv = sample(put(geo["uv"]).permute(2, 0, 1)[None], gx, gy, "bicubic")
        u, v = uv[:, 0], uv[:, 1]
        big = lambda m: F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
        quarter = lambda m: F.interpolate(m, size=(max(h // 4, 1), max(w // 4, 1)), mode="area")
        inn = sample(put(geo["ok"].astype(np.float32))[None, None], gx, gy) > .5
        # soft things are looked up on a small copy
        qu, qv = quarter(uv).unbind(1)
        qx, qy = quarter(torch.stack([gx, gy], 1)).unbind(1)
        hair, beard, pull = sample(self.static(i), qu, qv).split(1, 1)
        small_w = sample(put(geo["weight"])[None, None], qu, qv) * sample(put(geo["mask"].astype(np.float32))[None, None], qx, qy).clamp(0, 1) * hair
        W, pull = big(small_w), big(pull)
        good = (W > .6) & inn
        if int(good.sum()) < 400:
            return picture
        mm = float(t.scale[i]) / k                                              # millimetres in one dot of the clip
        # how many dots of the skin map lie in one dot of the picture
        du, dv = slope(uv[:, :1] * M), slope(uv[:, 1:] * M)
        foot = (du[0] * dv[1] - du[1] * dv[0]).abs().clamp_min(1e-6).sqrt()
        some = foot[good]
        some = some[::max(some.numel() // 60000, 1)]
        ft = float(torch.quantile(some, .35))
        su, sv = _seeded(u, v + pull[:, 0], mix["seed"], dev)
        bumps, rest = map_of(mix["skin"], dev).sized(su, sv, max(dot * ft, .3), mix.get("size", 1.), mix.get("folds", False))
        pit, brown, red, gloss, rough = rest.split(1, 1)
        brown = brown.clamp_min(-.05)                                           # darker spots only: a light one is a hair or a scratch in the scan
        nn = big(sample(put(geo["normal"]).permute(2, 0, 1)[None].contiguous(), qu, qv))
        nn = nn / (length(nn) + 1e-6)
        nz = nn[:, 2:].clamp_min(.3)
        face = soft_step((nn[:, 2:] - .20) / .30)
        calm = big(sample(brow_areas(dev, mix["brow"]), qu, qv))
        strength, size = mix["bumps"], mix.get("size", 1.)
        lines = mix.get("lines", 0.)
        strength = strength * min(max(math.sqrt((1 + (mm / .30) ** 2) / 2), 1.), 2.5)   # a face further away: the video swallows more of the skin, so what is left has to be stronger
        whole = bumps
        bumps = bumps - blur(bumps, .45 * max(size, .6) / mm)                    # only what is as fine as a pore. Wider bumps make a face look wrinkled when they get stronger; the lines have their own slider
        H = strength * calm * bumps / nz
        open_up = max(size - 1, 0)
        if open_up > .01:                                                         # big pores are open: the scan's own pores become real little holes, most of all on the nose and next to it
            holes = soft_step((pit - blur(pit, .8 * size / mm)) / .11) * big(sample(_open(dev), qu, qv)) * calm.clamp_min(.75)
            H = H - open_up * .060 * min(strength, 4.5) * holes / nz
        sx, sy = slope(H)
        sx, sy = sx / mm, sy / mm
        rr = torch.sqrt(sx * sx + sy * sy) + 1e-6
        some = rr[good]
        most = min(1.15, max(3. * float(some[::max(some.numel() // 60000, 1)].median()), .12))    # a scar or an edge in the scan may not stick out of the skin around it
        q = most * torch.tanh(rr / most) / rr
        sx, sy = sx * q, sy * q

        def tilt(a, b):
            m = torch.cat([nn[:, :1] / nz - a, nn[:, 1:2] / nz - b, torch.ones_like(a)], 1)
            return m / length(m)
        n0 = tilt(torch.zeros_like(sx), torch.zeros_like(sy))
        c = [float(a) for a in t.light[i]]
        small = quarter(n0)
        G = big(_light_slope(small, c))
        lum_w = torch.tensor([.2126, .7152, .0722], device=dev).view(1, 3, 1, 1)
        lum = (B * lum_w).sum(1, keepdim=True)
        low = blur(lum, 2.2 / mm)
        # where something blocks the lamp (the nose, the brow), the bumps get only the weak light of the room
        lit = big(torch.exp((_ph(small) * torch.tensor(c, device=dev).view(1, -1, 1, 1)).sum(1, keepdim=True)))
        G = G * (low / lit.clamp_min(1e-3)).clamp(.3, 1.1)
        gm = length(G)
        some = gm[good]
        g0 = 1.3 * float(some[::max(some.numel() // 60000, 1)].median())
        G = G / (torch.sqrt(1 + (gm / max(g0, 1e-6)) ** 2) / math.sqrt(1 + 1 / 1.3 ** 2))
        # the light goes a little into the skin: blue least, red the furthest
        def lit_by(sx, sy):
            ln = []
            for r in (.50, .22, .10):
                m = tilt(blur(sx, r / mm), blur(sy, r / mm)) if r / mm > .35 else tilt(sx, sy)
                ln.append(((m - n0) * G).sum(1, keepdim=True).clamp(-.9, .6))
            ln = torch.cat(ln, 1)
            grey = (ln * lum_w).sum(1, keepdim=True)
            return grey + .45 * (ln - grey)

        def loudness(ln):
            some = (ln * lum_w).sum(1, keepdim=True)[good]
            return float(some[::max(some.numel() // 60000, 1)].std())
        ln = lit_by(sx, sy)
        pit = pit * calm
        rgb = lambda *a: torch.tensor(a, device=dev).view(1, 3, 1, 1)
        if open_up > .01:
            ln = ln - open_up * .22 * min(strength, 2.2) / 2 * holes * rgb(.62, .85, 1.)
        ln = ln - mix["pores"] * pit.clamp(-.1, .4) * rgb(.50, .75, .85)
        ln = ln - mix["colour"] * (brown * rgb(.30, .62, 1.) + red * rgb(.12, 1., .72))
        ln = ln - blur(ln, 5. / mm)                                             # the face keeps exactly its own brightness and shape
        loud = loudness(ln)
        seen = max(loud, min(.050 * mix.get("seen", 1.), 5. * loud))            # Pores is how much you see: more of it always shows more, up to a limit, so it never turns into leather
        ln = ln * (LOUDEST * math.tanh(seen / LOUDEST) / max(loud, 1e-6))
        if lines:                                                               # thin creases, found in the scan at its own size: no other slider changes them
            if abs(size - 1) >= .01:
                whole = map_of(mix["skin"], dev).at(su, sv, max(dot * ft, .3))[0]
            crease = _creases(whole, max(.22 / mm, .8), good) * calm
            lx, ly = slope(-.055 * crease / nz)
            cut = lit_by(lx / mm, ly / mm) - .10 * crease * rgb(.62, .92, 1.)
            cut = cut - blur(cut, 3. / mm)
            ln = ln + cut * (.042 * lines ** 1.3 / max(loudness(cut), 1e-6))
        if mix.get("freckles"):
            spot = sample(_freckles(dev, mix["seed"], mix["freckles"]), u, v)
            spot = spot * min(max(mm / .20, 1.), 1.8)                           # a face further away: small spots melt into the skin, so they have to be darker
            ln = ln - spot * rgb(.26, .58, .80)
        # the shine: two layers, broken up by the bumps
        L = put(t.lamp[i]).view(1, 3, 1, 1)
        Hh = L + rgb(0., 0., 1.)
        Hh = Hh / Hh.norm()
        m = tilt(sx, sy)
        R = (torch.sqrt(.42 ** 4 + .3 * rough * strength ** 2).sqrt() + .3 * pit.clamp(0, .3)).clamp(.35, .9)
        R = torch.sqrt(R * R + .24)
        lh = float((Hh * L).sum().clamp(0, 1))

        def gg(m, a):
            nh, nl, nv = (m * Hh).sum(1, keepdim=True).clamp(0, 1), (m * L).sum(1, keepdim=True).clamp(0, 1), m[:, 2:].clamp(.08, 1)
            a2, kk = a ** 4, (a + 1) ** 2 / 8
            d = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
            f = .028 + .972 * (1 - lh) ** 5 + .25 * (1 - nv) ** 5
            return d * f * nl / (nl * (1 - kk) + kk) / (nv * (1 - kk) + kk) / 4
        tops = H * nz / max(strength, .01)
        tops = torch.tanh((blur(tops, .07 / mm) - blur(tops, .32 / mm)) / .010)  # a big soft window: the tops of the skin catch it and pores don't
        S1 = (.8 * gg(m, R) + .35 * gg(m, R * .72)) * gloss * (1 - 1.5 * pit.clamp(0, .4)).clamp(.35, 1)
        S0 = .8 * gg(n0, R) + .35 * gg(n0, R * .72)
        some = S0[good]
        e0 = .30 * float(torch.quantile(some[::max(some.numel() // 60000, 1)], .97))
        ra = ((S1 + e0) / (S0 + e0)).clamp(.25, 3.2)
        ra = ra / blur(ra, 2.2 / mm).clamp_min(.3) - 1
        ra = .8 * ra + .42 * min(strength, 1.6) * tops
        ra = ra - blur(ra, 2.2 / mm)
        # only where the face already shines: brighter and paler than the skin around it
        l1 = blur(lum, .7 / mm)
        l2 = blur(lum * W, 9. / mm) / blur(W, 9. / mm).clamp_min(.05)
        sat = blur(1 - B.amin(1, keepdim=True) / B.amax(1, keepdim=True).clamp_min(1e-3), .9 / mm)
        s9 = blur(sat * W, 12. / mm) / blur(W, 12. / mm).clamp_min(.05)
        hi = ((l1 / l2.clamp_min(1e-3) - 1) / .55).clamp(0, 1) * (.55 + (s9 - sat) * 7).clamp(.15, 1)
        sp = torch.minimum(torch.maximum(low * (.10 + .40 * blur(hi, .5 / mm)) * ra, -.20 * low), .60 * low) * mix["shine"] * calm
        if mix.get("oil"):                                                      # shine above 100 %: oily skin, most on the forehead, nose, cheekbones and chin
            wide, tight = torch.full_like(R, .62), torch.full_like(R, .44)
            soft = tilt(blur(sx, .35 / mm) * .8, blur(sy, .35 / mm) * .8) if .35 / mm > .35 else m      # oil fills the finest lines, so the shine is smoother than the skin
            top_of = lambda r: max(float(gg(Hh, r[..., :1, :1]).max()), 1e-6)
            sheen = .55 * (gg(soft, wide) / top_of(wide)).clamp(0, 1) + .60 * (gg(soft, tight) / top_of(tight)).clamp(0, 1) + .50 * blur(hi, .8 / mm)
            oily = big(sample(_grease(dev), qu, qv))
            oil = mix["oil"] * low.clamp_min(.02) ** .8 * .62 * oily * sheen * (1 - 2.2 * pit.clamp(0, .3)) * (1 + .35 * ra).clamp(.4, 1.6)
        a = W * face * sample(self.keep, u, v) * big(1 - beard) * float(t.fade[i])
        ln, sp = _moved(ln * a, sp * a, geo["move"] * shutter)
        crisp = _sharper(lum, mm, mix["sharp"]) * W * sample(self.keep, u, v) * float(t.fade[i]) if mix.get("sharp") else 0.     # the video's own skin, stubble too; not blurred by the movement, because the video already is
        oil = oil * a if mix.get("oil") else 0.
        # almost white skin has no detail left in a camera either, and gets no extra shine
        k1 = soft_step((to_screen(blur(lum, .4 / mm).clamp_min(0)) - .76) / .20)
        k2 = soft_step((to_screen(blur(B.amin(1, keepdim=True), .8 / mm).clamp_min(0)) - mix["white"]) / .24)
        hot = 1 - .85 * k1
        out = B * torch.exp((ln * hot).clamp(-1.3, .8) + crisp) + sp * hot * (1 - .8 * k2) * rgb(1., .96, .88) + oil * (1 - .5 * k1) * rgb(1., .97, .92)
        if mix.get("oil"):                                                      # very bright shine rolls off softly, like on film, and never becomes a flat white spot
            top = B.amax(1, keepdim=True).clamp_min(.62)
            out = torch.where(out > top, top + (1 - top) * (1 - torch.exp(-(out - top) / (1 - top).clamp_min(.02))), out)
        return to_screen(out.clamp(0, 1)).clamp(0, 1)


def _moved(ln, sp, move):
    """the same blur a camera gives when the face moves"""
    far = float(np.hypot(*move))
    if far <= 1:
        return ln, sp
    n = int(math.ceil(far)) | 1
    k = np.zeros((n + 2, n + 2), np.float32)
    mid = (n + 1) / 2
    for j in np.linspace(-.5, .5, n * 6):
        x, y = mid + move[0] * j, mid + move[1] * j
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        for yy, xx, share in ((y0, x0, (1 - x + x0) * (1 - y + y0)), (y0, x0 + 1, (x - x0) * (1 - y + y0)), (y0 + 1, x0, (1 - x + x0) * (y - y0)),
                              (y0 + 1, x0 + 1, (x - x0) * (y - y0))):
            if 0 <= yy < n + 2 and 0 <= xx < n + 2:
                k[yy, xx] += share
    m = torch.cat([ln, sp], 1)
    k = torch.from_numpy(k / k.sum()).to(m.device).view(1, 1, n + 2, n + 2).expand(4, 1, -1, -1)
    m = F.conv2d(F.pad(m, ((n + 1) // 2,) * 4, mode="replicate"), k, groups=4)
    return m[:, :3], m[:, 3:]


def _areas(device, size=512):
    """Skin is not the same everywhere: finer above the lip, under the eyes and on the nose."""
    key = str(device)
    if key not in _BLUE:
        y, x = (np.mgrid[0:size, 0:size] + .5) / size
        spot = lambda i, a, b: np.exp(-((x - follow.UV[i][0]) / a) ** 2 - ((y - follow.UV[i][1]) / b) ** 2)
        lip = np.clip(spot(165, .05, .035) + spot(391, .05, .035) + spot(164, .05, .035), 0, 1)
        eyes = np.max([spot(i, .045, .034) for i in (230, 231, 229, 228, 118, 450, 451, 449, 448, 347)], 0)
        nose = np.clip(sum(spot(i, .07, .05) for i in (6, 197, 195, 5, 4, 45, 275, 51, 281)), 0, 1)
        m = (1 - .55 * lip) * (1 - .62 * eyes) * (1 - .3 * nose)
        _BLUE[key] = torch.from_numpy(m.astype(np.float32)).to(device)[None, None]
    return _BLUE[key]


def _spots(name, device, spots, size=256):
    """a soft map with a spot at each of these points of the face: (point, how wide, how high, how strong)"""
    key = (name, str(device))
    if key not in _BLUE:
        y, x = (np.mgrid[0:size, 0:size] + .5) / size
        m = np.max([p * np.exp(-((x - follow.UV[i][0]) / a) ** 2 - ((y - follow.UV[i][1]) / b) ** 2) for i, a, b, p in spots], 0)
        _BLUE[key] = torch.from_numpy(m.astype(np.float32)).to(device)[None, None]
    return _BLUE[key]


def _sharper(lum, mm, much):
    """How much lighter or darker each dot has to be to make the skin of the video itself crisper: the small and the middle details that are there, stronger. Only the light changes, never the colour.
    Very weak details are left alone (that is the noise of the video), and strong ones are held back, so no bright edges appear around them."""
    look = torch.log(lum.clamp_min(0) + .004)
    fine, wide = max(.30 / mm, .9), max(.85 / mm, 2.2)
    one, two = blur(look, fine), blur(look, wide)
    out = 0
    for part, push, noise in ((look - one, 1.7, .006), (one - two, 1.0, .008)):
        out = out + push * part * part * part / (part * part + noise * noise)
    return .30 * torch.tanh(much * out / .30)


def _creases(bumps, soft, good):
    """The thin lines in these bumps, 0..1: long and narrow valleys. A pore is as wide as it is long, so it is left out."""
    b = blur(bumps, soft)
    bx, by = slope(b)
    (xx, xy), yy = slope(bx), slope(by)[1]
    middle, apart = (xx + yy) / 2, torch.sqrt(((xx - yy) / 2) ** 2 + xy * xy)
    deep = (middle + apart - 2. * (middle - apart).abs()).clamp_min(0)
    some = deep[good]
    deep = (deep / max(2.2 * float(some[::max(some.numel() // 60000, 1)].std()), 1e-9)).clamp(0, 1)
    return blur(deep, .5 * soft)


def _freckles(device, seed, much, size=2048):
    """Freckles made from the seed: small soft spots, most on the nose and the cheeks. More of the slider = more of them, and darker."""
    key = ("freckles", seed, str(device))
    if key not in _BLUE:
        for old in [k for k in _BLUE if isinstance(k, tuple) and k[0] == "freckles"]:
            _BLUE.pop(old)
        dice = np.random.default_rng(7000 + int(seed))
        where = _spots("sun", torch.device("cpu"), [(4, .09, .08, 1.), (195, .10, .08, 1.), (50, .15, .10, 1.), (280, .15, .10, 1.), (151, .30, .13, .45), (9, .10, .08, .5), (152, .22, .14, .22)])[0, 0].numpy()
        few, many, done = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32), 0
        while done < 1500:
            x, y = dice.random(2)
            if dice.random() > where[int(y * where.shape[0]), int(x * where.shape[1])]:
                continue
            a = size / 170 * (.60 + 1.1 * dice.random() ** 2.2)                  # dots of this map; the map is about 170 mm wide
            b, turn, dark, r = a * dice.uniform(.65, 1.), dice.uniform(0, 3.14), dice.uniform(.35, 1.), int(a * 3) + 2
            px, py = int(x * size), int(y * size)
            if not (r < px < size - r - 1 and r < py < size - r - 1):
                continue
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
            p, q = (xx * math.cos(turn) + yy * math.sin(turn)) / a, (yy * math.cos(turn) - xx * math.sin(turn)) / b
            spot = dark * np.exp(-(p * p + q * q) ** 1.5)
            m = few if done % 3 == 0 else many
            m[py - r:py + r + 1, px - r:px + r + 1] = np.maximum(m[py - r:py + r + 1, px - r:px + r + 1], spot)
            done += 1
        _BLUE[key] = torch.from_numpy(np.stack([few, many])).to(device)[None]
    m = _BLUE[key]
    return torch.maximum(m[:, :1] * min(much * .8, 1.) , m[:, 1:] * min(max(much - .4, 0) * .65, 1.)) * .85


def _open(device):
    """where pores are widest: nose, the cheeks next to it, between the brows, chin"""
    return _spots("open", device, [(4, .06, .06, 1.), (195, .05, .07, .8), (205, .09, .08, .9), (425, .09, .08, .9), (50, .10, .09, .8), (280, .10, .09, .8), (9, .06, .05, .5), (199, .07, .05, .6)])


def _grease(device):
    """where faces get oily first: forehead, nose, cheekbones, chin"""
    return _spots("grease", device, [(151, .20, .12, .9), (9, .08, .08, .9), (4, .06, .07, 1.), (195, .045, .09, 1.), (50, .11, .09, .8), (280, .11, .09, .8), (199, .08, .06, .8), (152, .30, .30, .3), (10, .40, .30, .35)])


def brow_areas(device, less):
    """the same, with a finer forehead"""
    m = _areas(device)
    y = (torch.arange(m.shape[-2], device=device, dtype=torch.float32) + .5) / m.shape[-2]
    return m * (1 - less * ((.40 - y) / .08).clamp(0, 1)).view(1, 1, -1, 1)


_shifts = {}


def _seeded(u, v, seed, device):
    """Seed 0 is the skin as it was scanned. Every other seed moves all pores softly to another place, and odd ones also swap left and right.
    Nothing is stretched by more than a few percent, so a pore stays a pore."""
    if not seed:
        return u, v
    key = (seed, str(device))
    if key not in _shifts:
        rng = np.random.default_rng(1000 + int(seed))
        s = 64
        m = np.stack([cv2.GaussianBlur(rng.standard_normal((s + 40, s + 40)).astype(np.float32), (0, 0), 9.)[20:-20, 20:-20] for _ in range(2)])
        m = m / m.std() * .012 + rng.uniform(-.012, .012, (2, 1, 1))
        while len(_shifts) > 8:
            _shifts.pop(next(iter(_shifts)))
        _shifts[key] = torch.from_numpy(m.astype(np.float32)).to(device)[None]
    d = sample(_shifts[key], u, v, "bicubic")
    return ((1 - u) if seed % 2 else u) + d[:, 0], v + d[:, 1]
