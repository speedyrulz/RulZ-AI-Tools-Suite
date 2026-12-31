"""Real skin, part 1: follow a face through one shot, so that a flat skin map stays glued to it. From crisalida-studio's
skin_follow.py (MIT, see THIRD_PARTY_NOTICES.md), changed for this app: OpenCV runs the two networks, the pictures come from
upscaler.media, and a long shot is followed in pieces that flow into each other.

Google's face mesh (MediaPipe, Apache 2.0, see face/NOTICE.txt) says where the face is. Every picture is unrolled onto the flat map, and what is
still shifted there is measured with optical flow. Only two very calm parts of that measurement are used: one move of the whole face per picture, and a push
that changes slowly over the face and over time. Using the measured shift directly makes neighbouring pores wobble against each other.

The mesh ends two centimetres under the hair, so it is continued upward here, along the curve of the skull.

Needs numpy, scipy and cv2 (all come with WanGP). No torch, no graphics card."""
from __future__ import annotations

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

FACE = Path(__file__).resolve().parent / "face"
N = 512                 # the flat map while following
SIDE = 704              # the window that travels with the face
Q = N / 768             # the blur sizes below were tuned on a map of 768
MAX_FACES = 8           # at one time, the biggest ones
SMALLEST = 90           # a face lower than this many dots shows no pores anyway
PIECE, OVER = 192, 24   # pictures followed at once (each takes about 12 MB of memory), and how many two pieces share
VERSION = 1             # goes up when the same clip would be followed differently

LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
         308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
# the upper edge of Google's mesh, the point under each one, and how far the skin goes on from there
CROWN = [(162, 139, .30), (21, 71, .55), (54, 68, .80), (103, 104, .95), (67, 69, 1.), (109, 108, 1.), (10, 151, 1.), (338, 337, 1.), (297, 299, 1.),
         (332, 333, .95), (284, 298, .80), (251, 301, .55), (389, 368, .30)]
RINGS, REACH, SKULL = 4, .098, 9.5      # rings of new points, how far up on the flat map, radius of the skull in cm


def _shape():
    z = np.load(FACE / "face_shape.npz")
    v, uv, f = z["v"].astype(np.float64), z["uv"].astype(np.float64), z["f"]
    mid = v.mean(0) * [0, 1, 0] + [0, 2.0, -3.0]
    pts, flat, tris, k = [], [], [], len(CROWN)
    for ring in range(1, RINGS + 1):
        for edge, under, share in CROWN:
            step = REACH * share * ring / RINGS
            along, d = v[edge] - v[under], uv[edge] - uv[under]
            per_cm = np.linalg.norm(d) / np.linalg.norm(along)
            along = along / np.linalg.norm(along)
            out = v[edge] - mid
            out = out - along * (out @ along)
            out /= np.linalg.norm(out)
            a = step / per_cm / SKULL
            pts.append(v[edge] + SKULL * (np.sin(a) * along - (1 - np.cos(a)) * out))
            flat.append(uv[edge] + d / np.linalg.norm(d) * step)
    at = lambda ring, i: CROWN[i][0] if ring == 0 else 468 + (ring - 1) * k + i
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    turn = lambda t: cross(uv[t[1]] - uv[t[0]], uv[t[2]] - uv[t[0]])
    sign = np.sign(np.median([turn(t) for t in f]))
    allflat = np.vstack([uv, flat])
    for ring in range(RINGS):
        for i in range(k - 1):
            for t in ((at(ring, i), at(ring, i + 1), at(ring + 1, i)), (at(ring, i + 1), at(ring + 1, i + 1), at(ring + 1, i))):
                p = allflat[list(t)]
                tris.append(t if np.sign(cross(p[1] - p[0], p[2] - p[0])) == sign else (t[0], t[2], t[1]))
    return np.vstack([v, pts]), allflat, np.vstack([f, np.array(tris, f.dtype)])


V, UV, F = _shape()
EDGE = np.array([c[0] for c in CROWN] * RINGS)


_few = threading.Lock()
_inside, _before = 0, 0


@contextlib.contextmanager
def few_threads():
    """Many small jobs side by side are faster than one job on many threads. WanGP gets its own setting back once nobody is in
    here any more: a render and the look at a face can overlap."""
    global _inside, _before
    with _few:
        if not _inside:
            _before = cv2.getNumThreads()
            cv2.setNumThreads(1)
        _inside += 1
    try:
        yield
    finally:
        with _few:
            _inside -= 1
            if not _inside:
                cv2.setNumThreads(_before)


# ---- finding and reading a face ----

class Reader:
    _one, _lock = None, threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._one is None:
                cls._one = cls()
            return cls._one

    def __init__(self):
        self.own = threading.local()                                    # OpenCV's networks remember what they are working on, so every thread has its own
        self.anchors = np.array([((x + .5) / n, (y + .5) / n) for n, k in ((16, 2), (8, 6)) for y in range(n) for x in range(n) for _ in range(k)], np.float32)

    def run(self, name, picture, wanted):
        """picture: height x width x 3, float -> the answers of the network, by name"""
        nets = self.own.__dict__
        if name not in nets:
            data = np.fromfile(FACE / name, np.uint8)                   # not by its path: OpenCV stumbles over folder names with accents
            nets[name] = cv2.dnn.readNetFromONNX(data)
            nets[name].setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        nets[name].setInput(np.ascontiguousarray(picture[None]), "input")
        return nets[name].forward(wanted)

    @staticmethod
    def cut(im, cx, cy, size, angle, n):
        c, s = np.cos(angle) * size / n, np.sin(angle) * size / n
        m = np.float32([[c, -s, cx - c * n / 2 + s * n / 2], [s, c, cy - s * n / 2 - c * n / 2]])
        return cv2.warpAffine(im, m, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT), m

    def _find(self, im, cx, cy, size, least):
        q, _ = self.cut(im, cx, cy, size, 0, 128)
        b, s = self.run("face_find.onnx", q.astype(np.float32) / 127.5 - 1, ["boxes", "scores"])
        s = 1 / (1 + np.exp(-np.clip(s[0, :, 0].astype(np.float64), -60, 60)))
        out = []
        for i in np.argsort(-s):
            if s[i] < least:
                break
            r, a = b[0, i] / 128, self.anchors[i]
            place = lambda p: (p + a - .5) * size + [cx, cy]
            c, e0, e1 = place(r[:2]), place(r[4:6]), place(r[6:8])
            wide = float(max(r[2:4]) * size)
            if all(np.hypot(*(c - o[:2])) > .5 * max(wide, o[2] / 1.5) for o in out):
                out.append((c[0], c[1], wide * 1.5, float(np.arctan2(*(e1 - e0)[::-1])), float(s[i])))
        return out

    def find(self, im, least=.5, closer=1.):
        """All faces: once in the whole picture, and once in overlapping squares, because the network only sees 128 dots.
        closer: above 1, once more in squares that are so many times smaller."""
        h, w = im.shape[:2]
        got = self._find(im, w / 2, h / 2, max(h, w), least)
        for side in [min(h, w) * .62, *([min(h, w) * .62 / closer] if closer > 1 else [])]:
            nx, ny = max(int(np.ceil(w / side * 1.4)), 1), max(int(np.ceil(h / side * 1.4)), 1)
            for cy in np.linspace(side / 2, h - side / 2, ny):
                for cx in np.linspace(side / 2, w - side / 2, nx):
                    got += self._find(im, cx, cy, side, least)
        out = []
        for g in sorted(got, key=lambda g: -g[4] * g[2]):
            if all(np.hypot(g[0] - o[0], g[1] - o[1]) > .45 * max(g[2], o[2]) / 1.5 for o in out):
                out.append(g)
        return out[:MAX_FACES * 2]

    def points(self, im, area, tta=1):
        """-> 478 points (x, y, depth) and how sure it is that there is a face. More looks from slightly different sides give calmer points."""
        cx, cy, size, angle = area[:4]
        looks = [(0, 0, 1, 0), (.02, -.015, 1.06, .05), (-.02, .015, .95, -.05), (.01, .02, 1.0, .1), (-.01, -.02, 1.03, -.1)][:tta]
        got, sure = [], []
        for dx, dy, k, turn in looks:
            q, m = self.cut(im, cx + dx * size, cy + dy * size, size * k, angle + turn, 256)
            a, there = self.run("face_points.onnx", q.astype(np.float32) / 255, ["points", "there"])
            a = a.reshape(478, 3).astype(np.float64)
            got.append(np.c_[a[:, :2] @ m[:, :2].T + m[:, 2], a[:, 2] * size * k / 256])
            sure.append(1 / (1 + np.exp(-float(np.clip(there.ravel()[0], -60, 60)))))
        return np.mean(got, 0), float(np.mean(sure))

    @staticmethod
    def around(p):
        """the turned square around the points: where to look in the next picture"""
        d = p[263, :2] - p[33, :2]
        angle = np.arctan2(d[1], d[0])
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, s], [-s, c]])
        mid = (p[:468, :2].min(0) + p[:468, :2].max(0)) / 2
        q = (p[:468, :2] - mid) @ turn.T
        lo, hi = q.min(0), q.max(0)
        mid = mid + ((lo + hi) / 2) @ turn
        return mid[0], mid[1], float(max(hi - lo)) * 1.5, float(angle)


def find_faces(pictures, say=lambda share: None, total=0, stopped=lambda: False, closer=1., least=0.):
    """Every face in every picture. -> a list of runs {start, points[]}: one person seen without a break is one run.
    least: how high a face has to be to count, in dots of these pictures."""
    tall = lambda p: float(np.ptp(p[:468, 1]))
    reader, open_runs, done = Reader.get(), [], []
    for t, im in enumerate(pictures):
        if stopped():
            return None
        still = []
        for run in open_runs:
            p, sure = reader.points(im, run["area"])
            wide = np.linalg.norm(p[234, :2] - p[454, :2])
            same = sure > .5 and np.linalg.norm(p[:468, :2].mean(0) - run["points"][-1][:468, :2].mean(0)) < .8 * max(run["area"][2] / 1.5, 1)
            twin = any(np.linalg.norm(p[:468, :2].mean(0) - o["points"][-1][:468, :2].mean(0)) < .3 * wide for o in still)
            if same and not twin:
                run["points"].append(p)
                run["area"] = reader.around(p)
                still.append(run)
            else:
                done.append(run)
        open_runs = still
        if t % 6 == 0 or not open_runs:
            for area in reader.find(im, closer=closer):
                p, sure = reader.points(im, area[:4])
                if sure < .5 or tall(p) < .6 * least:         # one that is a bit too small may come closer
                    continue
                c, wide = p[:468, :2].mean(0), np.linalg.norm(np.ptp(p[:468, :2], axis=0))
                if any(np.linalg.norm(c - o["points"][-1][:468, :2].mean(0)) < .4 * max(wide, o["area"][2] / 1.5) for o in open_runs):
                    continue
                if len(open_runs) == MAX_FACES:
                    smallest = min(open_runs, key=lambda o: tall(o["points"][-1]))
                    if tall(p) > 1.3 * tall(smallest["points"][-1]):
                        done.append(smallest)
                        open_runs = [run for run in open_runs if run is not smallest]
                if len(open_runs) < MAX_FACES:
                    open_runs.append({"start": t, "points": [p], "area": reader.around(p)})
        if total and t % 8 == 0:
            say(t / total)
    done += open_runs
    for run in done:
        run["points"] = np.stack(run["points"])
        run.pop("area", None)
    return sorted(done, key=lambda r: (r["start"], -float(np.ptp(r["points"][0][:, 0]))))


# ---- the flat map ----

def g(m, s):
    """Blur. A wide one is done on a small copy, which looks the same and is much faster."""
    k = 1 if s < 4 else 2 if s < 9 else 4 if s < 18 else 8
    if k == 1:
        return cv2.GaussianBlur(m, (0, 0), s)
    h, w = m.shape[:2]
    small = cv2.resize(m, (max(w // k, 4), max(h // k, 4)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / k), (w, h), interpolation=cv2.INTER_LINEAR)


def _flat(size):
    """for every spot of the flat map: which triangle, and where in it (the same for all pictures)"""
    idx, q = np.full((size, size), -1, np.int32), UV * size - .5
    for k, f in enumerate(F):
        cv2.fillConvexPoly(idx, np.round(q[f] * 16).astype(np.int32), k, shift=4)
    y, x = np.nonzero(idx >= 0)
    k = idx[y, x]
    a, b, c = q[F[k, 0]], q[F[k, 1]], q[F[k, 2]]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    w1 = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / d
    w2 = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / d
    return idx >= 0, y, x, F[k], np.stack([w1, w2, 1 - w1 - w2], 1).astype(np.float32)


IN = _flat(N)[0]
INs = g(IN.astype(np.float32), 5. * Q)
_half, _yy, _xx, _tri, _bar = _flat(N // 2)                             # the maps made from points are soft, so half the size holds everything in them
_FAR = np.maximum(g(_half.astype(np.float32), 20. * Q), 1e-4)[..., None]
_gx, _gy = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32))


def spread(val, s=5.):
    """values at the points -> a smooth map over the flat skin (no kinks at the triangle edges), continued a little outside"""
    m = np.zeros((N // 2, N // 2, val.shape[1]), np.float32)
    m[_yy, _xx] = np.einsum("ijk,ij->ik", val[_tri], _bar)
    m = np.where(_half[..., None], m, g(m, 20. * Q) / _FAR)
    return cv2.resize(cv2.GaussianBlur(m, (0, 0), s * Q / 2), (N, N), interpolation=cv2.INTER_CUBIC)


def _calm_map():
    """1 at the lips and chin, 0 on nose, cheeks and forehead: how quickly the shape may change there"""
    c = np.array(MOUTH + [152, 148, 377, 175, 199, 200, 18])
    d = np.min(np.linalg.norm(V[:, None, :2] - V[None, c, :2], axis=2), 1)
    return np.clip(1 - d / 2.6, 0, 1)[:, None]


FAST = _calm_map()
FASTMAP = spread(np.hstack([FAST, FAST]).astype(np.float32))[..., 0]
STIFF = np.flatnonzero(FAST[:468, 0] == 0)


def pick(im, x, mode=cv2.INTER_LINEAR):
    return cv2.remap(im, x[..., 0], x[..., 1], mode, borderMode=cv2.BORDER_REPLICATE)


def facing(x):
    """how much of the flat map one dot of the picture covers: small where the skin turns away, negative behind"""
    a, b = np.gradient(x, axis=1), np.gradient(x, axis=0)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def soft_step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def with_crown(p):
    """Adds the points above Google's mesh. The forehead is bone, so they move with it as one stiff piece."""
    near = np.exp(-((V[STIFF, 1] - 8.0) / 5.0) ** 2) + .05
    a = np.c_[V[STIFF], np.ones(len(STIFF))]
    m = np.linalg.lstsq(a * near[:, None], p[STIFF] * near[:, None], rcond=None)[0]
    rest = p[EDGE] - np.c_[V[EDGE], np.ones(len(EDGE))] @ m
    return np.vstack([p[:468], np.c_[V[468:], np.ones(len(V) - 468)] @ m + rest])


# ---- one face in one shot ----

class Track:
    """Everything the skin needs to stay on one face: small enough to keep, and each picture's maps are made from it when needed."""
    KEEP = ("start", "win", "P", "one", "rest", "face_wide", "size", "light", "lamp", "still", "share", "scale", "open")

    def __init__(self, **values):
        self.__dict__.update(values)
        self.n = len(self.P)
        self.fade = np.ones(self.n, np.float32)

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.KEEP})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in cls.KEEP})

    def x(self, t):
        """flat map -> place in the travelling window"""
        rest = cv2.resize(self.rest[t].astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
        u, v = (_gx - N / 2) / N * 2, (_gy - N / 2) / N * 2
        c = self.one[t].astype(np.float32)
        return (spread(self.P[t][:, :2].astype(np.float32)) + np.dstack([c[0, k] + u * c[1, k] + v * c[2, k] for k in (0, 1)]) + rest).astype(np.float32)

    def seen(self, t):
        """1 where nothing is in front of the face in this picture"""
        return cv2.resize(self.open[t], (N, N), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255

    def weight(self, t, x):
        """1 where the skin can be seen: not turned away, and inside the picture"""
        inside = (x[..., 0] > 3) & (x[..., 0] < SIDE - 4) & (x[..., 1] > 3) & (x[..., 1] < SIDE - 4)
        return np.clip(facing(x) / self.size[t] / .35, 0, 1) * g(inside.astype(np.float32), 3. * Q) * INs

    def uv(self, t, x):
        """place in the window -> flat map (NaN where the face is not)"""
        return inverse(x, raster(self.P[t]))

    def normals(self, t):
        return spread(normals_of(self.P[t]).astype(np.float32), 8.)


def normals_of(p):
    a, b, c = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
    q, vn = np.cross(b - a, c - a), np.zeros_like(p)
    for j in range(3):
        np.add.at(vn, F[:, j], q)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    vn *= -np.sign(np.median(vn[:468, 2]))
    vn[:, 2] *= -1
    return vn                                                           # right, down, toward the camera


def raster(p):
    """window -> flat map through the triangles, the nearest one on top; NaN outside"""
    h = w = SIDE
    z, q = p[:, 2], p[:, :2]
    a, b, c = q[F[:, 0]], q[F[:, 1]], q[F[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    front = np.sign(np.median(area[np.abs(area) > 1]))
    idx = np.full((h, w), -1, np.int32)
    near = np.round(q * 16).astype(np.int32)
    for k in np.argsort(-z[F].mean(1)):
        if area[k] * front > .5:
            cv2.fillConvexPoly(idx, near[F[k]], int(k), shift=4)
    y, x = np.nonzero(idx >= 0)
    k = idx[y, x]
    A, B, C, d = a[k], b[k], c[k], area[k]
    w1 = ((B[:, 0] - x) * (C[:, 1] - y) - (B[:, 1] - y) * (C[:, 0] - x)) / d
    w2 = ((C[:, 0] - x) * (A[:, 1] - y) - (C[:, 1] - y) * (A[:, 0] - x)) / d
    o = np.full((h, w, 2), np.nan, np.float32)
    o[y, x] = UV[F[k, 0]] * w1[:, None] + UV[F[k, 1]] * w2[:, None] + UV[F[k, 2]] * (1 - w1 - w2)[:, None]
    return o


def inverse(x, start, rounds=4):
    """window -> flat map, from the map -> window; start = the mesh's answer (it knows what is in front)"""
    h, w = start.shape[:2]
    ok = np.isfinite(start[..., 0])
    ys, xs = np.nonzero(ok)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    part = (slice(y0, y1), slice(x0, x1))
    px, py = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    uv = np.nan_to_num(start[part]).astype(np.float32) * N - .5
    J = np.dstack([np.gradient(x, axis=1), np.gradient(x, axis=0)]).astype(np.float32)
    for _ in range(rounds):
        at, j = pick(x, uv), pick(J, uv)
        ex, ey = px - at[..., 0], py - at[..., 1]
        det = j[..., 0] * j[..., 3] - j[..., 2] * j[..., 1]
        det = np.where(np.abs(det) < .04, .04, det)
        uv[..., 0] += np.clip((j[..., 3] * ex - j[..., 2] * ey) / det, -8, 8)
        uv[..., 1] += np.clip((-j[..., 1] * ex + j[..., 0] * ey) / det, -8, 8)
    out = np.full_like(start, np.nan)
    out[part] = (uv + .5) / N
    out[~ok] = np.nan
    return out


class _Lock:
    """Lines the pictures up on the flat map."""

    def __init__(self, gray, colour, points, key, pool):
        self.gray, self.pool, self.n, self.key = gray, pool, len(gray), key
        self.X = np.stack(list(pool.map(lambda p: spread(p[:, :2].astype(np.float32)), points)))
        self.fac = np.stack(list(pool.map(facing, self.X)))
        self.size = float(np.percentile(self.fac[key][IN], 80))
        self.fac /= self.size
        mid = np.zeros((N, N), bool)
        mid[int(N * .42):int(N * .72), int(N * .36):int(N * .64)] = True
        self.mid = mid & IN
        self.W = np.stack(list(pool.map(lambda t: self.seen(colour[t], t), range(self.n)))).astype(np.float32)

    def seen(self, colour, t):
        """skin or hair: against the cheeks and nose of the same picture"""
        x = self.X[t]
        lab = cv2.cvtColor(colour.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
        L = pick(lab, x)
        m = np.median(L[self.mid], 0)
        skin = np.clip((L[..., 0] / max(m[0], 1) - .42) / .2, 0, 1) * np.clip(1.6 - np.hypot(L[..., 1] - m[1], L[..., 2] - m[2]) / 11, 0, 1)
        inside = (x[..., 0] > 3) & (x[..., 0] < SIDE - 4) & (x[..., 1] > 3) & (x[..., 1] < SIDE - 4)
        return np.clip(self.fac[t] / .35, 0, 1) * g(cv2.erode((skin > .4).astype(np.float32), np.ones((3, 3))), 2. * Q) * inside * INs

    def look(self, t, x):
        l = np.log(np.maximum(pick(self.gray[t], x, cv2.INTER_CUBIC), 0) + 6)
        l = l - g(l, 14. * Q)
        return np.clip(l / np.sqrt(g(l * l, 40. * Q) + .02 ** 2), -3, 3)

    @staticmethod
    def flow(a, b):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(1)
        dis.setPatchSize(8)
        dis.setPatchStride(3)
        dis.setVariationalRefinementIterations(3)
        return dis.calc(a, b, None)

    def fit(self, ref, wref, t, x, sm):
        u8 = lambda a: np.clip(a * 36 + 128, 0, 255).astype(np.uint8)
        a, q = self.look(t, x), np.minimum(wref, self.W[t])
        f = np.clip(np.nan_to_num(self.flow(u8(ref * (q > .05)), u8(a * (q > .05)))), -14 * Q, 14 * Q)
        e = np.abs(cv2.remap(a, _gx + f[..., 0], _gy + f[..., 1], 1) - ref)
        k = q * np.clip(np.sqrt(g(ref * ref, 6. * Q)), 0, 1.5) * np.exp(-(g(e, 4. * Q) / .8) ** 2) + 1e-5
        sm = sm * Q
        near, far = g(k, sm), g(k, sm * 4)
        s, big = g(f * k[..., None], sm) / near[..., None], g(f * k[..., None], sm * 4) / far[..., None]
        c = np.clip(near / .06, 0, 1)[..., None]
        f = (s * c + big * (1 - c)).astype(np.float32)
        return np.dstack([cv2.remap(x[..., i], _gx + f[..., 0], _gy + f[..., 1], 1, borderMode=cv2.BORDER_REPLICATE) for i in (0, 1)])

    def outward(self, step, stopped):
        """from the clearest picture on, each one against the running mean of those already lined up"""
        key = self.key
        ref, wr, t = self.look(key, self.X[key]) * self.W[key], self.W[key].copy(), key + step
        while 0 <= t < self.n and not stopped():
            self.X[t] = self.fit(ref / np.maximum(wr, 1e-3), np.clip(wr, 0, 1), t, self.X[t], 14.)
            ref = ref * .75 + self.look(t, self.X[t]) * self.W[t]
            wr = wr * .75 + self.W[t]
            t += step

    def neighbours(self, stopped):
        """everybody against their neighbours on both sides"""
        L = np.stack(list(self.pool.map(lambda t: (self.look(t, self.X[t]) * self.W[t]).astype(np.float16), range(self.n))))

        def one(t):
            if stopped():
                return self.X[t]
            a, b = max(t - 20, 0), min(t + 21, self.n)
            k = np.exp(-((np.arange(a, b) - t) / 9.) ** 2).astype(np.float32)
            k[t - a] = 0
            total, weight = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
            for i, share in zip(range(a, b), k):
                if share:
                    total += share * L[i]
                    weight += share * self.W[i]
            return self.fit(total / np.maximum(weight, 1e-3), np.clip(weight, 0, 1), t, self.X[t], 10.)
        self.X = np.stack(list(self.pool.map(one, range(self.n))))


def _calm(P, found, W, s=32., m=1.5):
    """Only the calm parts of what was measured. -> the points, one move per picture, and the slow soft push"""
    n, ref = len(P), P[len(P) // 2, :, :2]
    mid = ref[STIFF].mean(0)
    H = np.c_[ref - mid, np.ones(len(ref))]
    moves = [np.linalg.lstsq(H[STIFF], p[STIFF, :2], rcond=None)[0] for p in P]          # nose, cheeks and forehead say where the head is, not the mouth
    own = np.stack([(p[:, :2] - a[2]) @ np.linalg.inv(a[:2]) for p, a in zip(P, moves)])
    own = gaussian_filter1d(own, 2., axis=0, mode="nearest") * (1 - FAST) + gaussian_filter1d(own, .55, axis=0, mode="nearest") * FAST
    out = P.copy()
    out[:, :, :2] = np.stack([o @ a[:2] + a[2] for o, a in zip(own, moves)])
    step = 4
    y, x = np.mgrid[0:N:step, 0:N:step].astype(np.float32)
    U = np.stack([np.ones_like(x), (x - N / 2) / N * 2, (y - N / 2) / N * 2], -1).reshape(-1, 3)
    FU = np.stack([np.ones_like(_gx), (_gx - N / 2) / N * 2, (_gy - N / 2) / N * 2], -1)
    one, rest, small = [], [], N // 8
    for t in range(n):
        r = found[t] - spread(out[t, :, :2].astype(np.float32))
        q, w = r[::step, ::step].reshape(-1, 2), np.clip(W[t][::step, ::step].reshape(-1) - .3, 0, 1) * (1 - FASTMAP[::step, ::step].reshape(-1))
        k = w + 1e-6
        for _ in range(5):
            c = np.linalg.lstsq(U * k[:, None], q * k[:, None], rcond=None)[0]
            k = w / np.sqrt(1 + (np.linalg.norm(q - U @ c, axis=1) / 1.5) ** 2) + 1e-6
        one.append(c)
        r = np.clip(r - FU @ c.astype(np.float32), -12, 12)
        w = np.clip(W[t] * (1 - .8 * FASTMAP), 1e-4, 1)
        a, b = (cv2.resize(i.astype(np.float32), (small, small), interpolation=cv2.INTER_AREA) for i in (r * w[..., None], w))
        blur = lambda i: cv2.GaussianBlur(i, (0, 0), s * Q / 8)
        rest.append(blur(a) / np.maximum(blur(b) + .004, 1e-5)[..., None])
    return out, np.stack(one), gaussian_filter1d(np.stack(rest), m, axis=0, mode="nearest").astype(np.float32)


# ---- what the shot says about the light, the hair and the stubble ----

POWERS = [(a, b, c) for a in range(4) for b in range(4 - a) for c in ((0, 1) if a + b < 3 else (0,))]
LUM = np.array([.2126, .7152, .0722], np.float32)


def lin(b):
    return np.where(b <= .04045, b / 12.92, ((b + .055) / 1.055) ** 2.4).astype(np.float32)


def ph(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([x ** a * y ** b * z ** c for a, b, c in POWERS], -1)


def unit(n):
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)


def _keep_map():
    """0 on the lips and eyes, less on the brows"""
    M = 1024
    from_ids = lambda ids: cv2.fillPoly(np.zeros((M, M), np.uint8), [np.round(UV[ids] * M).astype(np.int32)], 1)
    grow = lambda m, r: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(np.float32)
    eyes = [[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]]
    brows = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
    lip = cv2.GaussianBlur(grow(from_ids(LIPS), 5), (0, 0), 3)
    eye = cv2.GaussianBlur(np.maximum(*[grow(from_ids(e), 17) for e in eyes]), (0, 0), 6)
    brow = cv2.GaussianBlur(np.maximum(*[grow(from_ids(b), 5) for b in brows]), (0, 0), 4)
    return np.clip(1 - lip, 0, 1) * np.clip(1 - eye, 0, 1) * (1 - .6 * np.clip(brow, 0, 1))


KEEP_MAP = _keep_map()
BROWS = np.zeros((N, N), np.float32)
for _b in ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]):
    cv2.fillPoly(BROWS, [np.round(UV[_b] * N).astype(np.int32)], 1.)
BROWS = cv2.dilate(BROWS, np.ones((19, 15)))


def _study(track, frames, pool):
    """Fills in the light of every picture, and one still map with: where hair and stubble are, and how the flat map is stretched."""
    S, n = 96, track.n
    sm = lambda a: cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA)
    kp = sm(cv2.erode(KEEP_MAP.astype(np.float32), np.ones((21, 21))))
    rim = cv2.distanceTransform(IN.astype(np.uint8), cv2.DIST_L2, 5) / N * 768

    def one(t):
        x = track.x(t)
        w = track.weight(t, x)
        nn = unit(track.normals(t))
        im = frames[t]
        l = (lin(im.astype(np.float32) / 255) * LUM).sum(2)
        u = pick(cv2.GaussianBlur(l, (0, 0), 3), x)
        fine = np.log(np.maximum(pick(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), x, cv2.INTER_CUBIC), 0) + 8)
        fine = (fine - g(fine, 5. * Q)) * w
        lab = pick(cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5).astype(np.float32) / 255, cv2.COLOR_RGB2Lab), x)
        return (unit(sm(nn)), np.log(sm(g(u, 6. * Q)) + .002), sm(w), np.log(pick(cv2.GaussianBlur(l, (0, 0), 2), x) + .002).astype(np.float16), fine.astype(np.float16),
                lab.astype(np.float16), w.astype(np.float16))
    got = list(pool.map(one, range(n)))
    nm, lg, w0 = (np.stack([o[k] for o in got]) for k in (0, 1, 2))
    wg = w0 * kp * np.clip((nm[..., 2] - .2) / .3, 0, 1)
    geo = np.stack([o[6] for o in got]).astype(np.float32)
    static = np.ones((N, N), np.float32)
    for again in range(2):
        c, key = _light(nm, lg, wg * sm(static)[None])
        r = []
        for t in range(0, n, max(n // 24, 1)):
            f = cv2.resize((ph(nm[t]) @ c[t]).astype(np.float32), (N, N))
            r.append(got[t][3].astype(np.float32) - f)
        r = np.median(r, 0)
        r -= np.median(r[IN & (KEEP_MAP[::2, ::2] > .9)])
        if again:
            break
        static = _skin_not_hair(r, got, geo, rim)
    static = _skin_not_hair(r, got, geo, rim)
    clear = _nothing_in_front(got, nm, c, static)
    if clear.min() < 1:                                                            # what passes in front must not count as light on the face
        c, key = _light(nm, lg, wg * sm(static)[None] * np.stack([sm(o) for o in clear]))
        clear = _nothing_in_front(got, nm, c, static)
    track.open = (clear * 255 + .5).astype(np.uint8)
    beard = _stubble(r, got, geo * static[None])
    track.light, track.lamp = c.astype(np.float32), key.astype(np.float32)
    pull = _pull(track)
    track.still = np.stack([static, beard, pull]).astype(np.float32)[None]
    return track


def _light(nm, lg, wg):
    """the room's light: all pictures together, so what always stays dark is colour, and what changes when the head turns is light"""
    y = ph(nm).astype(np.float64)
    S, k = nm.shape[1], len(POWERS)
    a, R = np.zeros((S, S)), np.eye(k) * 1.2
    A = np.einsum("tyxi,tyx,tyxj->tij", y, wg, y, optimize=True)
    A = gaussian_filter1d(A, 2.5, axis=0, mode="nearest")
    A = A + R * A.trace(axis1=1, axis2=2).mean() / k * .02
    for _ in range(15):
        b = gaussian_filter1d(np.einsum("tyxi,tyx->ti", y, wg * (lg - a), optimize=True), 2.5, axis=0, mode="nearest")
        c = np.linalg.solve(A, b[..., None])[..., 0]
        a = ((lg - np.einsum("tyxi,ti->tyx", y, c)) * wg).sum(0) / (wg.sum(0) + min(8., .17 * len(lg)))
    d = np.mgrid[-1:1:61j, -1:1:61j].reshape(2, -1).T
    d = d[(d ** 2).sum(1) < .92]
    d = np.c_[d, np.sqrt(1 - (d ** 2).sum(1))]
    key = []
    for t in range(len(c)):
        v = np.exp(ph(d) @ c[t])
        s = (d * (np.clip(v / v.max(), 0, 1) ** 6)[:, None]).sum(0)
        key.append(s / np.linalg.norm(s))
    return c, gaussian_filter1d(np.stack(key), 2, axis=0, mode="nearest")


def _nothing_in_front(got, nm, c, static):
    """A hand or a cup that passes in front of the face gets no skin. It is found because that spot suddenly looks unlike it does in the rest of the shot, in brightness or
    colour. A face that slides a little under the map, or a mouth that opens, is no reason. -> per picture, 1 = the face can be seen"""
    S, n = 192, len(got)
    if n < 5:
        return np.ones((n, S, S), np.float32)
    small = lambda a: cv2.resize(a.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    lab, w = np.stack([small(o[5]) for o in got]), np.stack([small(o[6].astype(np.float32) * static) for o in got])
    calm = small(cv2.erode(KEEP_MAP.astype(np.float32), np.ones((25, 25)))) > .8
    bright = np.log(np.maximum(lab[..., 0], 1.)) - np.stack([small(ph(nm[t]) @ c[t]) for t in range(n)]) / 3
    for _ in range(2):
        usual = np.median(bright, 0)
        for t in range(n):
            m = w[t] > .5
            if m.any():
                bright[t] -= np.median((bright[t] - usual)[m])
    near, far = np.ones((9, 9)), np.zeros((n, S, S), np.float32)
    for a, much in ((bright, .10), (lab[..., 1], 5.), (lab[..., 2], 5.)):
        usual = np.median(a, 0).astype(np.float32)
        far += ((np.maximum(a - cv2.dilate(usual, near), 0) + np.maximum(cv2.erode(usual, near) - a, 0)) / much) ** 2
    hidden = np.zeros((n, S, S), np.float32)
    for t in range(n):
        d = cv2.GaussianBlur(np.sqrt(far[t]).astype(np.float32), (0, 0), 1.5)
        count, ids = cv2.connectedComponents(((d > .45) & (w[t] > .2)).astype(np.uint8), connectivity=4)
        sure = (d > 1.3) & calm & (w[t] > .45)
        for j in np.unique(ids[sure]):
            part = ids == j
            if j and (part & sure).sum() > 60 and cv2.distanceTransform(part.astype(np.uint8), cv2.DIST_L2, 5).max() >= 7:   # thin lines are folds and edges
                hidden[t][part] = 1
        if hidden[t].any():
            hidden[t] = cv2.dilate(cv2.morphologyEx(hidden[t], cv2.MORPH_CLOSE, np.ones((15, 15))), np.ones((5, 5)))
    if not hidden.any():
        return np.ones((n, S, S), np.float32)
    hidden = np.maximum(hidden, np.maximum(np.r_[hidden[1:], hidden[-1:]], np.r_[hidden[:1], hidden[:-1]]))
    return 1 - np.clip(np.stack([cv2.GaussianBlur(a, (0, 0), 1.5) for a in gaussian_filter1d(hidden, .7, axis=0, mode="nearest")]), 0, 1)


def _skin_not_hair(r, got, geo, rim):
    """Hair is only looked for along the rim of the face, so a dark cheek in the shade stays skin. Going up from the brows, hair starts once and stays."""
    n = len(got)
    ts = range(0, n, max(n // 16, 1))
    w = np.stack([geo[t] for t in ts])
    lab = (np.stack([got[t][5] for t in ts]).astype(np.float32) * w[..., None]).sum(0) / np.maximum(w.sum(0), .05)[..., None]
    fine = np.sqrt(g(((np.stack([got[t][4] for t in ts]).astype(np.float32)).sum(0) / np.maximum(w.sum(0), .3)) ** 2, 5. * Q))
    v, u = np.mgrid[0:N, 0:N] / N
    brow = IN & (v > .17) & (v < .25) & (u > .32) & (u < .68)                     # clean forehead, close to the hair, in the same light
    sure = IN & (KEEP_MAP[::2, ::2] > .9) & (v > .16) & (v < .72) & (np.median(w, 0) > .5) & ((v > .30) | brow)
    light = lambda l: np.stack([np.ones_like(l), l / 50, (l / 50) ** 2], -1)       # the same skin has another colour in the shade, so its colour is learned for every brightness
    a, k = light(lab[sure][::5, 0]), np.ones(len(lab[sure][::5]))
    for _ in range(4):
        c = np.linalg.lstsq(a * k[:, None], lab[sure][::5, 1:] * k[:, None], rcond=None)[0]
        k = 1 / np.sqrt(1 + (np.linalg.norm(lab[sure][::5, 1:] - a @ c, axis=1) / 3) ** 2)
    low, high = np.percentile(lab[sure][:, 0], [1, 99])
    other = np.linalg.norm(lab[..., 1:] - light(np.clip(lab[..., 0], low, high)) @ c, axis=2)
    strands = fine / max(float(np.median(fine[brow])), .004)
    dark = np.clip((r + 1.15) / .5, 0, 1)
    up = np.clip((.27 - v) / .06, 0, 1)                                            # only the top of the forehead gets the strict test
    strict = np.clip((r - float(np.median(r[brow])) + .62) / .30, 0, 1) * np.clip((15 - other) / 6, 0, 1) * np.clip((4.6 - strands) / 1.8, 0, 1)
    s = dark * (1 - up) + np.minimum(dark, strict) * up
    s = np.maximum(s, np.clip(1.6 * g(BROWS, 3. * Q), 0, 1) * (np.abs(u - .5) < .34))       # a brow is not the start of the hair
    s = cv2.erode(cv2.medianBlur((s * 255).astype(np.uint8), 7), np.ones((5, 5))).astype(np.float32) / 255
    for y in range(int(N * .20), -1, -1):
        s[y] = np.minimum(s[y], cv2.blur(s[y + 1][None], (3, 1))[0] + .02)
    edge = np.clip(1 - (rim - 40) / 70, 0, 1)
    edge = np.maximum(edge, up)
    s = 1 - edge * (1 - g(s, 5. * Q))
    ends = soft_step(cv2.distanceTransform(IN.astype(np.uint8), cv2.DIST_L2, 5) / N / .03)      # the very end of the map always fades
    return (s * (1 - up * (1 - ends))).astype(np.float32)


def _stubble(r, got, w):
    """stubble = many thin dark strokes in the beard area, the same ones in every picture"""
    ts = range(0, len(got), max(len(got) // 24, 1))
    a = sum(got[t][4].astype(np.float32) for t in ts) / np.maximum(sum(w[t] for t in ts), .5)
    q = lambda i: (UV[i] * N).astype(np.int32)
    paint = lambda ids: cv2.fillPoly(np.zeros((N, N), np.uint8), [q(ids)], 1)
    z = paint([234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 411, 425, 327, 2, 98, 205, 187])
    lip, nose = cv2.dilate(paint(LIPS), np.ones((17, 17))), cv2.dilate(paint([98, 97, 2, 326, 327, 278, 4, 48]), np.ones((11, 11)))
    k = (np.clip(np.median(w[::max(len(w) // 24, 1)], 0), 0, 1) * z * (1 - lip) * (1 - nose)).astype(np.float32)
    hairs = np.sqrt(g(np.minimum(a, 0) ** 2 * k, 16. * Q) / np.maximum(g(k, 16. * Q), .05))
    dark = np.clip((-.12 - g(r.astype(np.float32), 6. * Q)) / .35, 0, 1)
    b = np.clip(np.clip((hairs - .030) / .028, 0, 1) + dark * np.clip((hairs - .018) / .02, 0, 1), 0, 1)
    if not (k > .5).any() or np.percentile(hairs[k > .5], 60) <= .026:
        return np.zeros((N, N), np.float32)
    return .92 * g((b * g(z.astype(np.float32), 10. * Q)).astype(np.float32), 9. * Q)


def _pull(track):
    """Between nose and lip the flat map is pulled long, so pores would become little lines. This pulls the skin back by the same amount."""
    import scipy.fft as sf
    p = track.P[:, :, :3]
    B = spread(np.median(p - p[:, :468].mean(1, keepdims=True), 0).astype(np.float32))
    B = np.dstack([g(B[..., k], 6. * Q) for k in range(3)])
    b = np.linalg.norm(np.gradient(B, axis=0), axis=2) / (np.linalg.norm(np.gradient(B, axis=1), axis=2) + 1e-6)
    q = lambda i: (int(min(UV[i][1] * N, N - 1)), int(UV[i][0] * N))
    ref = np.median([b[q(i)] for i in (50, 280, 205, 425)])
    z = cv2.fillPoly(np.zeros((N, N), np.uint8), [(UV[[98, 97, 2, 326, 327, 391, 393, 287, 0, 57, 167, 165]] * N).astype(np.int32)], 1)
    w = (np.clip(b / ref, 1, 2.2) - 1) * g(cv2.dilate(z, np.ones((15, 15))).astype(np.float32), 8. * Q)
    if w.max() < .02:
        return np.zeros((N, N), np.float32)
    lap = np.gradient(w, axis=0)
    k = 2 * np.cos(np.pi * np.arange(N) / N) - 2
    den = k[None] + k[:, None]
    den[0, 0] = 1
    f = sf.dctn(lap, norm="ortho") / den
    f[0, 0] = 0
    f = sf.idctn(f, norm="ortho")
    f -= np.median(f)
    d, c = np.gradient(f, axis=0), w > .5 * w.max()
    f *= float(np.clip(w[c].mean() / max(d[c].mean(), 1e-3), 1, 3))
    return (f / N).astype(np.float32)


# ---- the whole thing ----

def follow(pictures, w, h, count, quick=False, say=lambda share, words: None, stopped=lambda: False, least=SMALLEST):
    """-> a Track for every face in the shot, the biggest first; None when stopped. count: pictures in it.
    pictures(width, height, start, count): exactly that many pictures of the shot from `start` on, as RGB, softened properly when they get smaller.
    least: a lower face is left out."""
    closer = min(max(max(w, h) / 1920, 1.), 4.)         # the smallest face that counts is a smaller part of a bigger picture
    k = min(1., 960 * closer / max(w, h))
    sw, sh = max(int(w * k) // 2 * 2, 2), max(int(h * k) // 2 * 2, 2)
    with few_threads(), ThreadPoolExecutor(12) as pool:
        runs = find_faces(pictures(sw, sh, 0, count), lambda s: say(.25 * s, "looking for faces"), count, stopped, closer, least * sh / h)
        if runs is None:
            return None
        tracks = []
        for run in runs:
            run["points"] = run["points"] * [w / sw, h / sh, w / sw]
        runs = [r for r in runs if len(r["points"]) >= min(6, count) and np.median(np.ptp(r["points"][:, :468, 1], axis=1)) > least]
        for i, run in enumerate(runs):
            part = lambda s, words: say(.25 + .75 * (i + s) / len(runs), words)
            t = _follow_one(pictures, w, h, run, quick, pool, part, stopped)
            if t is None:
                return None
            tracks.append(t)
    return sorted(tracks, key=lambda t: -float(np.mean(t.face_wide)) * t.n)


def pieces(n):
    """[(first, after the last)]: neighbours share OVER pictures, and none is very short"""
    spans, at = [], 0
    while n - at > PIECE + 2 * OVER:
        spans.append((at, at + PIECE))
        at += PIECE - OVER
    return spans + [(at, n)]


def _follow_one(pictures, w, h, run, quick, pool, say, stopped):
    P, first = run["points"], run["start"]
    lo, hi = P[:, :468, :2].min(1), P[:, :468, :2].max(1)
    mid = (lo + hi) / 2 - [0, 1] * (hi - lo) * .07                                    # a little higher, because the forehead goes on
    size = np.maximum((hi - lo)[:, 1] * 1.20, (hi - lo)[:, 0] * 1.12) * 1.10
    size, mid = (gaussian_filter1d(a, s, axis=0, mode="nearest") for a, s in ((size, 6.), (mid, 4.)))
    win = np.c_[size / SIDE, mid[:, 0] - size / 2, mid[:, 1] - size / 2]                # first: dots of the clip in one dot of the window
    spans, done = pieces(len(P)), []
    for i, (a, b) in enumerate(spans):
        piece = _follow_piece(pictures, w, h, first + a, P[a:b], win[a:b], quick, pool, lambda s, words: say((i + s) / len(spans), words), stopped)
        if piece is None:
            return None
        done.append(piece)
    return _joined(done, spans, first)


def _joined(tracks, spans, first):
    """One track out of the pieces of a long shot. Each piece lined its pictures up by itself, so its map can sit some dots beside the map of the one before.
    Where they share pictures it is moved onto that one, and from there it goes back to its own place, so slowly that nobody sees it. What is left flows from the
    one into the other. Everything in a track may be mixed like that, because all pieces look through the same window."""
    if len(tracks) == 1:
        return tracks[0]
    for old, new in zip(tracks, tracks[1:]):
        beside = np.mean([old.x(old.n - OVER + i) - new.x(i) for i in range(OVER)], axis=0)
        beside = cv2.resize(beside, new.rest.shape[2:0:-1], interpolation=cv2.INTER_AREA)
        back = 1 - soft_step((np.arange(new.n, dtype=np.float32) - OVER) / (new.n - OVER))
        new.rest = new.rest + beside[None] * back[:, None, None, None]
    n = spans[-1][1]
    share = np.zeros((n, len(tracks)), np.float32)
    for i, (t, (a, _)) in enumerate(zip(tracks, spans)):
        share[a:a + t.n, i] = 1
        if i:
            ramp = soft_step((np.arange(OVER, dtype=np.float32) + 1) / (OVER + 1))
            share[a:a + OVER, i] = ramp
            share[a:a + OVER, i - 1] = 1 - ramp

    def mixed(name):
        parts = [getattr(t, name) for t in tracks]
        out = np.zeros((n, *parts[0].shape[1:]), np.float32)
        for i, (part, (a, _)) in enumerate(zip(parts, spans)):
            out[a:a + len(part)] += part * share[a:a + len(part), i].reshape(-1, *[1] * (part.ndim - 1))
        return out
    values = {name: mixed(name) for name in ("win", "P", "one", "rest", "face_wide", "size", "light", "lamp", "scale", "open")}
    values["win"] = values["win"].astype(np.float64)
    values["lamp"] /= np.linalg.norm(values["lamp"], axis=1, keepdims=True)
    values["open"] = np.rint(values["open"]).astype(np.uint8)
    return Track(start=first, still=np.concatenate([t.still for t in tracks]), share=share, **values)


def _follow_piece(pictures, w, h, first, P, win, quick, pool, say, stopped):
    n, k = len(P), win[:, 0]
    smooth = lambda a, s: gaussian_filter1d(a, s, axis=0, mode="nearest")
    shrink = max(float(np.percentile(k, 30)), 1.)
    sw, sh = max(int(w / shrink) // 2 * 2, 2), max(int(h / shrink) // 2 * 2, 2)
    frames = []
    for t, im in enumerate(pictures(sw, sh, first, n)):
        fx, fy = sw / w, sh / h
        s, ox, oy = win[t]
        m = np.float32([[s * fx, 0, (ox + .5 * s) * fx - .5], [0, s * fy, (oy + .5 * s) * fy - .5]])
        frames.append(cv2.warpAffine(im, m, (SIDE, SIDE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        if stopped():
            return None
    say(.1, "reading the face")
    reader = Reader.get()
    inside = lambda t: np.c_[(P[t][:, :2] + .5 - win[t, 1:]) / win[t, 0] - .5, P[t][:, 2] / win[t, 0]]
    again = list(pool.map(lambda t: reader.points(frames[t], reader.around(inside(t)), 3 if quick else 5), range(n)))
    pts = np.stack([a[0][:468] for a in again])
    raw = smooth(pts, 1.2) if n > 1 else pts
    raw = np.stack([with_crown(p) for p in raw])
    turn = np.array([min(np.linalg.norm(p[1, :2] - p[234, :2]), np.linalg.norm(p[1, :2] - p[454, :2])) / max(np.linalg.norm(p[234, :2] - p[454, :2]), 1) for p in raw])
    key = int(np.argmax(turn - .002 * np.abs(np.arange(n) - n / 2)))
    say(.2, "lining the skin up")
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    lock = _Lock(gray, frames, raw, key, pool)
    if n > 2:
        list(pool.map(lambda s: lock.outward(s, stopped), (1, -1)))
        say(.55, "lining the skin up")
        if not stopped():
            lock.neighbours(stopped)
    if stopped():
        return None
    say(.8, "working out the light")
    points, one, rest = _calm(raw, lock.X, lock.W)
    scale = []
    b = (V[:468] - V[:468].mean(0)) * 10
    for p in points:
        a = p[:468] - p[:468].mean(0)
        scale.append(np.sqrt((b ** 2).sum() / (a ** 2).sum()))
    wide = np.linalg.norm(P[:, 234, :2] - P[:, 454, :2], axis=1)
    track = Track(start=first, win=win, P=points.astype(np.float32), one=one.astype(np.float32), rest=rest, face_wide=wide.astype(np.float32), size=np.full(n, lock.size, np.float32),
                  light=None, lamp=None, still=None, share=np.ones((n, 1), np.float32), scale=np.array(scale, np.float32), open=None)
    _study(track, frames, pool)
    say(1., "working out the light")
    return track
