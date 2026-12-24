"""Places: where a photo was taken, worked out offline from the latitude and longitude 1.13.0 keeps for it.

Nothing about places is stored in the library. A position is turned into a place when it is needed and kept in
memory (one answer per exact latitude and longitude), from assets/places.tsv.gz: the capitals and the towns of the
world with 15,000 people or more (GeoNames, see tools/build_places.py).

The rule, for one position:
    * The town with the smallest (distance in km - 0.005 * sqrt(people)) is picked: a big town wins a little over a
      small one that is a few km nearer.
    * If that town is 50 km away or less, the photo is "in" it. Up to 250 km, only its country is known ("Away from
      towns"). Further than that the photo is "Far from any town".

No Qt in here: the window, the scanner threads and the tests all use it. Only numpy is needed.
"""
from __future__ import annotations

import gzip
import math
import re
import threading
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from . import config

CREDIT = "Place names: GeoNames (geonames.org), CC BY 4.0, reduced to capitals and towns with 15,000 people or more"
WINDOW_LIMIT = 20_000  # more positions than this to work out: the window leaves it to the background work
HEADER = "#rulz-places\t1"
EARTH_KM = 6371.0088
NEAR_KM = 50.0         # up to here the photo is in the town
AWAY_KM = 250.0        # up to here only the country is known
BONUS = 0.005          # km taken off the distance for each sqrt(person) of a town
BIG_TOWN = 100_000     # towns this big also find the photos taken around them (see LibraryPlaces.photos_for)
AWAY_NAME = "Away from towns"
FAR_NAME = "Far from any town"
MAX_CACHE = 1_500_000  # positions kept; past this the cache starts again (a library that big is rare)
CHUNK = 20_000         # positions worked out between two looks at the stop flag
_CELLS = 2_000_000     # at most this many (position, town) pairs in one block of the distance table


@dataclass(frozen=True)
class Place:
    """Where a photo was taken. Towns are told apart by their GeoNames id, never by their name: "Paris" in Texas and
    in France are two places."""
    kind: str            # "town", "away" (only the country is known) or "far"
    town: int = 0        # the GeoNames id, for a town
    country: str = ""    # the ISO code, for a town and for "away"

    @property
    def key(self) -> str:
        return {"town": f"t:{self.town}", "away": f"a:{self.country}"}.get(self.kind, "f")

    @staticmethod
    def from_key(key: str) -> "Place | None":
        d = _get()
        if key == "f":
            return Place("far")
        kind, _, rest = key.partition(":")
        if kind == "a" and rest:
            return Place("away", 0, rest)
        if kind == "t" and rest.isdigit() and d is not None and int(rest) in d.index_of:
            return Place("town", int(rest), d.cc[d.index_of[int(rest)]])
        return None


FAR = Place("far")


# ---- the data file ------------------------------------------------------------------------------------------------
class _Data:
    pass


_lock = threading.RLock()
_data: _Data | None = None
_status = ""            # "", "ok", "missing" or "damaged"
_cache: dict = {}       # (lat, lon) -> Place
_cells: dict = {}       # (cell, radius) -> the towns near that cell of one degree
_snapshots: dict = {}   # library file -> (its position rows, LibraryPlaces made from exactly those rows)


def _data_path():
    return config.resource_path("assets", "places.tsv.gz")


def reset() -> None:
    """Forget the loaded file and every worked-out position (for tests, which swap the file)."""
    global _data, _status
    with _lock:
        _data, _status = None, ""
        _cache.clear()
        _cells.clear()
        _snapshots.clear()


def _read(path) -> _Data:
    """The file as arrays. Raises when it is not a good file: the caller turns that into "damaged"."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    if not lines or lines[0] != HEADER:
        raise ValueError("not a places file")
    d = _Data()
    d.countries, d.states = {}, {}
    rows = []
    seen = set()
    for ln in lines[1:]:
        if not ln:
            continue
        c = ln.split("\t")
        if c[0] == "C" and len(c) == 3 and c[1] and c[2].strip():
            d.countries[c[1]] = c[2]
        elif c[0] == "S" and len(c) == 4 and c[1] and c[2] and c[3].strip():
            d.states[(c[1], c[2])] = c[3]
        elif c[0] == "T" and len(c) == 9:
            gid, pop = int(c[1]), int(c[8])
            lat, lon = float(c[6]), float(c[7])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("a position out of range")
            if gid <= 0 or gid in seen or pop < 0 or not c[2].strip() or not c[4]:
                raise ValueError("a town that can't be")
            seen.add(gid)
            rows.append((gid, c[2], c[3] or c[2], c[4], c[5], lat, lon, pop))
        else:
            raise ValueError("an unknown line")
    if not rows or any(r[3] not in d.countries for r in rows):
        raise ValueError("no towns, or a town of a country the file doesn't have")
    d.gid = [r[0] for r in rows]
    d.name = [r[1] for r in rows]
    d.ascii = [r[2] for r in rows]
    d.cc = [r[3] for r in rows]
    d.a1 = [r[4] for r in rows]
    d.lat = np.array([r[5] for r in rows], dtype=np.float64)
    d.lon = np.array([r[6] for r in rows], dtype=np.float64)
    d.pop = np.array([r[7] for r in rows], dtype=np.int64)
    d.bonus = BONUS * np.sqrt(d.pop.astype(np.float64))
    d.index_of = {g: i for i, g in enumerate(d.gid)}
    d.xyz = _unit(d.lat, d.lon).T.copy()                      # (3, towns)
    d.order = np.argsort(d.lat, kind="stable")                # for looking up a band of latitudes
    d.lat_sorted = d.lat[d.order]
    d.town_places = [None] * len(d.gid)                       # the Place of each town, made when first needed
    d.away = {cc: Place("away", 0, cc) for cc in set(d.cc)}
    d.names = None                                            # the name index, built when a search first needs it
    d.max_words = 1
    return d


def _get() -> "_Data | None":
    """The places data, loaded on first use (None when the file is missing or damaged)."""
    global _data, _status
    if _status:
        return _data
    with _lock:
        if not _status:
            try:
                _data = _read(_data_path())
                _status = "ok"
            except FileNotFoundError:
                _data, _status = None, "missing"
            except Exception:  # a cut-off gzip, a bad line, a file that isn't ours
                _data, _status = None, "damaged"
    return _data


def status() -> str:
    """"ok", "missing" or "damaged": whether places can be worked out at all."""
    _get()
    return _status


def available() -> bool:
    return _get() is not None


def loaded() -> bool:
    """True when the file is read already (asking never reads it, so it never makes the window wait)."""
    return _status == "ok"


# ---- working out a place --------------------------------------------------------------------------------------------
def _unit(lat, lon) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _hav(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km (haversine), arrays or numbers in degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def valid(lat, lon) -> bool:
    try:
        return math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180
    except TypeError:
        return False


def _near_cell(d: _Data, cell: int, radius_km: float) -> np.ndarray:
    """The towns that can be within ``radius_km`` of any point of one cell (one degree of latitude by one of
    longitude). A box that is certain to hold them all, never smaller: the box of a circle around a point is wider
    in longitude the nearer the point is to a pole, and it wraps over the 180 degree line, or takes in every
    longitude when the circle holds a pole."""
    key = (cell, radius_km)
    got = _cells.get(key)
    if got is not None:
        return got
    la0, lo0 = cell // 360 - 90, cell % 360 - 180
    rho = math.degrees(radius_km / EARTH_KM) * 1.001 + 1e-6        # the circle's radius in degrees, a little wider
    lo_lat, hi_lat = la0 - rho, la0 + 1 + rho
    i0 = int(np.searchsorted(d.lat_sorted, lo_lat, "left"))
    i1 = int(np.searchsorted(d.lat_sorted, hi_lat, "right"))
    idx = d.order[i0:i1]
    if lo_lat > -90 and hi_lat < 90:
        s = math.sin(math.radians(rho)) / math.cos(math.radians(max(abs(la0), abs(la0 + 1))))
        if s < 1:
            half = math.degrees(math.asin(s))
            if 1 + 2 * half < 360:
                t = (d.lon[idx] - (lo0 - half)) % 360.0
                idx = idx[t <= 1 + 2 * half]
    idx = np.sort(idx)
    if len(_cells) > 50_000:
        _cells.clear()
    _cells[key] = idx
    return idx


def _stage(d: _Data, lat, lon, cells, pending, radius, limit, kind, pick, stop) -> np.ndarray:
    """One round of looking for the town of each pending position. ``radius``: the towns looked at are all those
    that can lie within it of the position's cell. A position whose nearest town is not within ``limit`` stays
    pending. Fills ``kind`` (1 town, 2 away, 3 far) and ``pick`` (the town index).

    Why the town picked is certain to be among those looked at: its score is at most the nearest town's, and a score
    is the distance less a bonus that is never negative, so its distance is at most the nearest distance plus the
    largest bonus in the candidates. The radius is ``limit`` plus the largest bonus anywhere."""
    codes = cells[pending]
    order = np.argsort(codes, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    left = []
    for g in groups:
        if stop is not None and stop():
            raise _Stopped()
        rows = pending[g]
        cand = _near_cell(d, int(codes[g[0]]), radius)
        if cand.size == 0:
            left.append(rows)
            continue
        t_xyz = d.xyz[:, cand]
        bonus_max = float(d.bonus[cand].max())
        step = max(1, _CELLS // cand.size)
        for s in range(0, len(rows), step):
            part = rows[s:s + step]
            ql, qo = lat[part], lon[part]
            dots = _unit(ql, qo) @ t_xyz                                   # (positions, towns): cos of the angle
            j = dots.argmax(axis=1)
            near = cand[j]
            dn = _hav(ql, qo, d.lat[near], d.lon[near])
            ok = dn <= limit
            if not ok.all():
                left.append(part[~ok])
            sel = np.flatnonzero(ok)
            if not sel.size:
                continue
            # Towns that could still beat the nearest: score <= its score, so distance <= nearest distance - its
            # bonus + the largest bonus among the candidates. A little wider on purpose (the dot product's rounding).
            reach = dn[sel] - d.bonus[near[sel]] + bonus_max + 0.01
            thr = np.cos(np.minimum(reach / EARTH_KM, math.pi)) - 1e-12
            sub = dots if sel.size == len(part) else dots[sel]
            r, c = np.nonzero(sub >= thr[:, None])
            t = cand[c]
            dist = _hav(ql[sel][r], qo[sel][r], d.lat[t], d.lon[t])
            score = dist - d.bonus[t]
            o = np.lexsort((t, score, r))                                  # per position: best score, then town
            r_o = r[o]
            first = np.ones(len(o), dtype=bool)
            first[1:] = r_o[1:] != r_o[:-1]
            w = o[first]
            win_t, win_d = t[w], dist[w]
            k = np.where(win_d <= NEAR_KM, 1, np.where(win_d <= AWAY_KM, 2, 3))
            kind[part[sel]] = k
            pick[part[sel]] = win_t
    return np.concatenate(left) if left else np.empty(0, dtype=np.int64)


class _Stopped(Exception):
    pass


def _resolve(d: _Data, lat: np.ndarray, lon: np.ndarray, stop=None) -> list[Place]:
    """The place of each (valid) position, worked out together: positions of one cell share their candidate towns."""
    n = len(lat)
    kind = np.zeros(n, dtype=np.int8)
    pick = np.zeros(n, dtype=np.int64)
    cells = (np.clip(np.floor(lat + 90).astype(np.int64), 0, 179) * 360
             + np.clip(np.floor(lon + 180).astype(np.int64), 0, 359))
    bonus_max = float(d.bonus.max())
    pending = np.arange(n)
    pending = _stage(d, lat, lon, cells, pending, NEAR_KM + bonus_max + 0.1, NEAR_KM, kind, pick, stop)
    if pending.size:  # no town within 50 km: look as far as 250 km; what is still left has none within that
        kind[_stage(d, lat, lon, cells, pending, AWAY_KM + bonus_max + 0.1, AWAY_KM, kind, pick, stop)] = 3
    out = []
    for k, p in zip(kind.tolist(), pick.tolist()):
        if k == 1:
            town = d.town_places[p]
            if town is None:
                town = d.town_places[p] = Place("town", d.gid[p], d.cc[p])
            out.append(town)
        else:
            out.append(d.away[d.cc[p]] if k == 2 else FAR)
    return out


def resolve_many(points, stop=None) -> list["Place | None"]:
    """The place of each (lat, lon), None for a position that is not a position (not a number, out of range) or when
    there is no places file. Positions worked out before come from the cache. ``stop()`` true: the work ends early
    (raises ``Stopped``)."""
    pts = list(points)
    out: list[Place | None] = [None] * len(pts)
    d = _get()
    if d is None:
        return out
    cache = _cache
    miss: dict = {}
    for i, p in enumerate(pts):
        got = cache.get(p)
        if got is not None:
            out[i] = got
        elif p not in miss and valid(p[0], p[1]):
            miss[p] = None
    if miss:
        keys = list(miss)
        if len(cache) + len(keys) > MAX_CACHE:
            cache.clear()
        try:
            for s in range(0, len(keys), CHUNK):
                part = keys[s:s + CHUNK]
                arr = np.array(part, dtype=np.float64)
                for key, place in zip(part, _resolve(d, arr[:, 0], arr[:, 1], stop)):
                    cache[key] = miss[key] = place
        except _Stopped:
            raise Stopped() from None
        for i, p in enumerate(pts):
            if out[i] is None:
                out[i] = miss.get(p)
    return out


class Stopped(Exception):
    """The work was cut short because the window is closing."""


def place_at(lat, lon) -> "Place | None":
    """The place of one position (None: no position, or no places file)."""
    return resolve_many([(lat, lon)])[0]


# ---- what a place is called -----------------------------------------------------------------------------------------
def country_name(code: str) -> str:
    d = _get()
    return d.countries.get(code, code) if d else code


def town_name(place: Place) -> str:
    d = _get()
    return d.name[d.index_of[place.town]] if d and place.town in d.index_of else ""


def state_name(place: Place) -> str:
    """The state or province of a town ("" when the file doesn't know one)."""
    d = _get()
    if not d or place.kind != "town" or place.town not in d.index_of:
        return ""
    i = d.index_of[place.town]
    return d.states.get((d.cc[i], d.a1[i]), "")


def place_name(place: Place) -> str:
    return town_name(place) if place.kind == "town" else AWAY_NAME if place.kind == "away" else FAR_NAME


def place_where(place: Place) -> str:
    """"Île-de-France, France": the state (left out when it is the town's own name, or unknown) and the country."""
    if place.kind == "far":
        return ""
    parts = []
    state = state_name(place)
    if state and state != town_name(place):
        parts.append(state)
    parts.append(country_name(place.country))
    return ", ".join(parts)


def place_line(place: Place) -> str:
    """The whole place in one line, for the viewer: "Paris, Île-de-France, France"."""
    return ", ".join(x for x in (place_name(place), place_where(place)) if x)


# ---- names, for searching -----------------------------------------------------------------------------------------
_FOLD = str.maketrans({"ø": "o", "đ": "d", "ł": "l", "æ": "ae", "œ": "oe", "þ": "th", "ð": "d", "ı": "i"})
_APOS = "'’ʻʼ`´"
_ASCII_WORD = re.compile(r"&|[^\W_]+(?:['`][^\W_]+)*")


def _word_char(c: str) -> bool:
    return c.isalnum() or unicodedata.category(c)[0] == "M"  # a combining mark belongs to its letter


def _fold(word: str) -> str:
    s = "".join(c for c in word if c not in _APOS).casefold().translate(_FOLD)
    if not s.isascii():
        s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return "".join(c for c in s if c.isalnum())


def words(text: str) -> list[tuple[int, int, str]]:
    """The words of a text as (start, end, normalized word): lower case, without accents, apostrophes or other
    punctuation, "&" as "and". The one place that cuts a text into words, for the names of the index and for what is
    typed, so that both make the same keys."""
    out = []
    if text.isascii():
        for m in _ASCII_WORD.finditer(text):
            w = "and" if m.group() == "&" else _fold(m.group())
            if w:
                out.append((m.start(), m.end(), w))
        return out
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "&":
            out.append((i, i + 1, "and"))
            i += 1
        elif not _word_char(c):
            i += 1
        else:
            j = i + 1
            while j < n and (_word_char(text[j]) or (text[j] in _APOS and j + 1 < n and _word_char(text[j + 1]))):
                j += 1
            w = _fold(text[i:j])
            if w:
                out.append((i, j, w))
            i = j
    return out


def norm(text: str) -> str:
    """Words of a name, lower case, without accents or punctuation: "São Paulo" is "sao paulo", "Saint-Denis" is
    "saint denis" and "Coeur d'Alene" is "coeur dalene"."""
    if text.isascii():  # most names are plain letters, spaces and hyphens: nothing to look at one by one
        parts = text.replace("-", " ").split(" ")
        if "".join(parts).isalpha():
            return " ".join(p for p in parts if p).lower()
    return " ".join(w[2] for w in words(text))


def _collapse(key: str) -> str:
    """"washington d c" as "washington dc": runs of single letters written together."""
    out, run = [], []
    for t in key.split():
        if len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            out.append("".join(run))
            run = []
        out.append(t)
    if run:
        out.append("".join(run))
    return " ".join(out)


# Other names for countries and a few places. "us" is not one of them: it is also a word.
_ALIASES = {
    "usa": ("c", "US"), "united states of america": ("c", "US"), "america": ("c", "US"),
    "uk": ("c", "GB"), "great britain": ("c", "GB"), "britain": ("c", "GB"),
    "holland": ("c", "NL"),
    "washington dc": ("s", ("US", "DC")), "washington d c": ("s", ("US", "DC")),
}
_NYC = 5128581  # GeoNames id of New York City: "new york" means the city as well as the state


def _names(d: _Data) -> dict:
    """name -> [("t", town index) | ("s", (country, state)) | ("c", country)], built once."""
    if d.names is not None:
        return d.names
    with _lock:
        if d.names is None:
            idx: dict = {}

            def add(key, entry):
                if key:
                    lst = idx.setdefault(key, [])
                    if entry not in lst:
                        lst.append(entry)

            for i in range(len(d.gid)):
                e = ("t", i)
                k = norm(d.name[i])
                add(k, e)
                k2 = _collapse(k)
                if k2 != k:
                    add(k2, e)
                if d.ascii[i] != d.name[i]:
                    add(norm(d.ascii[i]), e)
            for st, name in d.states.items():
                add(norm(name), ("s", st))
            for cc, name in d.countries.items():
                add(norm(name), ("c", cc))
                if name.lower().startswith("the "):
                    add(norm(name[4:]), ("c", cc))
            for key, (kind, ref) in _ALIASES.items():
                if (kind == "c" and ref in d.countries) or (kind == "s" and ref in d.states):
                    add(key, (kind, ref))
            if _NYC in d.index_of:
                add("new york", ("t", d.index_of[_NYC]))
            d.max_words = max((k.count(" ") + 1 for k in idx), default=1)
            d.names = idx
    return d.names


def prepare() -> bool:
    """Load the file and build the name index now (the window does this in the background). False: no places."""
    d = _get()
    if d is not None:
        _names(d)
    return d is not None


# ---- the photos of a library ----------------------------------------------------------------------------------------
def has_positions(db) -> bool:
    return db.one("SELECT 1 FROM photos WHERE lat IS NOT NULL AND lon IS NOT NULL LIMIT 1") is not None


def position_rows(db, ordered: bool = False) -> list[tuple]:
    """(id, lat, lon) of every photo that has a position; ``ordered``: newest first, as the pages show photos."""
    cur = db.conn.cursor()
    cur.row_factory = None
    return cur.execute("SELECT id, lat, lon FROM photos WHERE lat IS NOT NULL AND lon IS NOT NULL"
                       + (" ORDER BY taken_at DESC, id DESC" if ordered else "")).fetchall()


class LibraryPlaces:
    """The photos of a library with a position, filed under their places. ``rows``: (id, lat, lon)."""

    def __init__(self, rows: list[tuple], stop=None):
        self.d = _get()
        self.towns: dict[int, list[int]] = {}    # GeoNames id -> photo ids, in the order of ``rows``
        self.away: dict[str, list[int]] = {}     # country -> photo ids away from towns
        self.far: list[int] = []
        self.unplaced = 0                        # photos whose position is no position
        self._rows = rows
        points = list({(r[1], r[2]) for r in rows})
        places = dict(zip(points, resolve_many(points, stop)))
        for r in rows:
            p = places.get((r[1], r[2]))
            if p is None:
                self.unplaced += 1
            elif p.kind == "town":
                self.towns.setdefault(p.town, []).append(r[0])
            elif p.kind == "away":
                self.away.setdefault(p.country, []).append(r[0])
            else:
                self.far.append(r[0])
        self._places = places
        self._by_state: dict | None = None
        self._by_country: dict | None = None
        self._arr: np.ndarray | None = None
        self._around_of: dict[int, set[int]] = {}

    @property
    def placed(self) -> int:
        return len(self._rows) - self.unplaced

    def ids(self, place: Place) -> list[int]:
        """The photos filed exactly under this place."""
        if place.kind == "town":
            return self.towns.get(place.town, [])
        return self.away.get(place.country, []) if place.kind == "away" else self.far

    def _group(self) -> None:
        if self._by_state is not None:
            return
        d = self.d
        by_state: dict = {}
        by_country: dict = {}
        for gid, ids in self.towns.items():
            i = d.index_of[gid]
            by_country.setdefault(d.cc[i], []).extend(ids)
            if d.a1[i]:
                by_state.setdefault((d.cc[i], d.a1[i]), []).extend(ids)
        for cc, ids in self.away.items():
            by_country.setdefault(cc, []).extend(ids)
        self._by_country, self._by_state = by_country, by_state

    def arrays(self) -> np.ndarray:
        """(id, lat, lon) of the photos that have a place, as numbers (made once)."""
        if self._arr is None:
            good = [r for r in self._rows if self._places.get((r[1], r[2])) is not None]
            self._arr = np.array(good, dtype=np.float64).reshape(-1, 3)
        return self._arr

    def _around(self, i: int) -> set[int]:
        """Photos within 0.01 * sqrt(people) + 3 km of a big town, whichever town they are filed under (the Las
        Vegas strip is in Paradise, Heathrow in Feltham)."""
        got = self._around_of.get(i)
        if got is not None:
            return got
        d = self.d
        a = self.arrays()
        out: set[int] = set()
        if len(a):
            reach = 0.01 * math.sqrt(float(d.pop[i])) + 3
            near = _hav(a[:, 1], a[:, 2], d.lat[i], d.lon[i]) <= reach
            out = set(a[near, 0].astype(np.int64).tolist())
        self._around_of[i] = out
        return out

    def photos_for(self, entries: list) -> set[int]:
        """The photos of these name entries ("t" town, "s" state, "c" country): a town's own, and for a town of
        100,000 people or more also those taken around it; a state's and a country's are those filed under
        their towns (a country's also the ones away from towns)."""
        d = self.d
        out: set[int] = set()
        for kind, ref in entries:
            if kind == "t":
                out.update(self.towns.get(d.gid[ref], ()))
                if d.pop[ref] >= BIG_TOWN:
                    out |= self._around(ref)
            else:
                self._group()
                out.update((self._by_state if kind == "s" else self._by_country).get(ref, ()))
        return out

    def names(self) -> list[str]:
        """The names of the towns, states and countries the library has photos from (for the search box's list)."""
        d = self.d
        out = set()
        for gid in self.towns:
            i = d.index_of[gid]
            out.add(d.name[i])
            if d.a1[i] and (d.cc[i], d.a1[i]) in d.states:
                out.add(d.states[(d.cc[i], d.a1[i])])
            out.add(d.countries.get(d.cc[i], d.cc[i]))
        out.update(d.countries.get(cc, cc) for cc in self.away)
        return sorted(out, key=lambda s: (norm(s), s))


def library_places(db, ordered: bool = False, stop=None) -> "LibraryPlaces | None":
    """The library's photos by place, or None when there is no places file."""
    if _get() is None:
        return None
    return LibraryPlaces(position_rows(db, ordered), stop)


class NotReady(Exception):
    """The positions of a big library are not worked out yet and the caller asked not to do that itself."""

    def __init__(self, unresolved: int):
        super().__init__(f"{unresolved} positions are not worked out yet")
        self.unresolved = unresolved


def snapshot(db, stop=None, limit: int | None = None) -> "LibraryPlaces | None":
    """What a search reads: ``library_places`` (not ordered) of the library's positions as they are now.

    The snapshot is made of exactly the rows it was made from, and nothing else decides whether it is still good:
    - A connection that looked before keeps what it saw as long as SQLite says nothing changed (PRAGMA data_version
      moves when another connection changed the file; total_changes moves for this connection's own changes; both
      are read BEFORE the rows). Then nothing is read at all.
    - Otherwise the rows are read in one SELECT and compared with the snapshot kept for the library file (shared by
      every connection, so the background work's result is used). Equal rows: it is kept. Else a new one is made.
    - Inside an open transaction the rows may be rolled back: the snapshot is used or made, never kept.
    ``limit``: when more positions than this still have to be worked out, raise ``NotReady`` instead of doing it."""
    if _get() is None:
        return None
    look = (db.conn.execute("PRAGMA data_version").fetchone()[0], db.conn.total_changes)
    seen = getattr(db, "_places_seen", None)
    shared = _snapshots.get(db.path)
    in_transaction = db.conn.in_transaction
    if not in_transaction and seen is not None and seen[0] == look and shared is not None and seen[1] is shared[1]:
        return seen[1]
    rows = position_rows(db)
    if shared is not None and shared[0] == rows:
        lib = shared[1]
    else:
        if limit is not None:
            todo = sum(1 for p in {(r[1], r[2]) for r in rows} if p not in _cache and valid(p[0], p[1]))
            if todo > limit:
                raise NotReady(todo)
        lib = LibraryPlaces(rows, stop)
        if not in_transaction:
            with _lock:
                if len(_snapshots) > 8:
                    _snapshots.clear()
                _snapshots[db.path] = (rows, lib)
    if not in_transaction:
        db._places_seen = (look, lib)
    return lib


def warm(db, stop=None) -> list[str] | None:
    """Work out the place of every position in the library, so a search finds them ready. Returns the names for
    the search box's list (None: there is no places file, or ``stop()`` ended the work)."""
    if not has_positions(db):
        return []
    if _get() is None:
        return None
    try:
        prepare()
        lib = snapshot(db, stop)
        lib.arrays()  # a search of a big town needs them: not in the middle of the first one
        return lib.names()
    except Stopped:
        return None


# ---- searching ------------------------------------------------------------------------------------------------------
@dataclass
class Span:
    start: int              # where the name is in the text
    end: int
    key: str                # the name as the index spells it
    photos: set[int]        # photos of the library from that place


class Searcher:
    """Finds place names in text, for the places the library has photos from. Made by ``for_search``. The library's
    photos are read when a name in the text is a place name at all, once."""

    def __init__(self, db, limit: int | None = None):
        self.db = db
        self.d = _get()
        self.limit = limit      # more positions than this to work out: raise NotReady (the window's searches)
        self._lib: LibraryPlaces | None = None

    @property
    def lib(self) -> LibraryPlaces:
        if self._lib is None:
            self._lib = snapshot(self.db, limit=self.limit)
        return self._lib

    def multiword_spans(self, text: str) -> list[tuple[int, int]]:
        """Where in the text stand names of several words of places the library has photos from ("Mar del Plata"):
        like a person's whole name, their words are not dates."""
        return [(sp.start, sp.end) for sp in self.find(text) if " " in sp.key]

    def exact(self, text: str) -> set[int] | None:
        """The photos from the place that is called exactly this (any place of that name, with photos), or None."""
        key = " ".join(w[2] for w in words(text))
        entries = _names(self.d).get(key)
        if not entries:
            return None
        return self.lib.photos_for(entries) or None

    def find(self, text: str, reject=None, protected=()) -> list[Span]:
        """The place names in a text, longest first, none overlapping, only those the library has photos from.
        ``reject(text, key)``: this one is not wanted. ``protected``: parts of the text that are someone's name."""
        idx = _names(self.d)
        ws = words(text)
        toks = [w[2] for w in ws]
        found = []
        for n in range(min(self.d.max_words, len(toks)), 0, -1):
            for s in range(len(toks) - n + 1):
                key = " ".join(toks[s:s + n])
                if key in idx:
                    found.append((n, s, key))
        used = [False] * len(toks)
        out = []
        for n, s, key in found:
            if any(used[s:s + n]):
                continue
            a, b = ws[s][0], ws[s + n - 1][1]
            if any(a < pb and b > pa for pa, pb in protected):
                continue
            if reject is not None and reject(text[a:b], key):
                continue
            photos = self.lib.photos_for(idx[key])
            if not photos:
                continue
            for i in range(s, s + n):
                used[i] = True
            out.append(Span(a, b, key, photos))
        return sorted(out, key=lambda sp: sp.start)


def for_search(db, limit: int | None = None) -> "Searcher | None":
    """Something to find place names with, or None when the library has no positions or there is no places file.
    ``limit``: see ``Searcher``."""
    try:
        if not has_positions(db) or _get() is None:
            return None
    except Exception:  # a library that can't be read: the search says so itself
        return None
    return Searcher(db, limit)


# ---- the Places page ------------------------------------------------------------------------------------------------
@dataclass
class Tile:
    place: Place
    name: str
    where: str            # the state, to tell two towns of one name in a country apart
    count: int
    cover_id: int
    cover_path: str


@dataclass
class Group:
    country: str          # the ISO code, "" for "Far from any town"
    name: str
    tiles: list[Tile]

    @property
    def count(self) -> int:
        return sum(t.count for t in self.tiles)


@dataclass
class Overview:
    status: str = "ok"                    # "ok", "missing" or "damaged"
    groups: list[Group] = field(default_factory=list)
    total: int = 0                        # photos in the library
    located: int = 0                      # photos with a place
    unread: int = 0                       # photos whose position has not been read yet (a scan reads it)

    @property
    def no_location(self) -> int:
        return max(0, self.total - self.located - self.unread)

    @property
    def places(self) -> int:
        return sum(len(g.tiles) for g in self.groups)


def overview(db, stop=None) -> Overview:
    """Everything the Places page's overview shows, worked out on a pool thread."""
    ov = Overview(status=status())
    row = db.one("SELECT COUNT(*), COALESCE(SUM(meta_done=0 AND error IS NULL AND lat IS NULL), 0) FROM photos")
    ov.total, ov.unread = row[0], row[1]
    if ov.status != "ok":
        return ov
    lib = library_places(db, ordered=True, stop=stop)
    ov.located = lib.placed
    d = lib.d
    covers = {}
    for p, ids in [(Place("town", g, d.cc[d.index_of[g]]), ids) for g, ids in lib.towns.items()] \
            + [(d.away[cc], ids) for cc, ids in lib.away.items()] + ([(FAR, lib.far)] if lib.far else []):
        covers[p] = ids
    wanted = [ids[0] for ids in covers.values()]
    paths = {}
    for s in range(0, len(wanted), 500):
        chunk = wanted[s:s + 500]
        paths.update({r[0]: r[1] for r in db.q(
            f"SELECT id, path FROM photos WHERE id IN ({','.join('?' * len(chunk))})", chunk)})
    by_country: dict[str, list[Tile]] = {}
    for p, ids in covers.items():
        tile = Tile(p, place_name(p), state_name(p), len(ids), ids[0], paths.get(ids[0], ""))
        by_country.setdefault(p.country if p.kind != "far" else "", []).append(tile)
    for tiles in by_country.values():
        names: dict[str, int] = {}
        for t in tiles:
            if t.place.kind == "town":
                names[t.name] = names.get(t.name, 0) + 1
        for t in tiles:
            if t.place.kind != "town" or names[t.name] < 2:
                t.where = ""
        # Biggest first; "Away from towns" last in its country.
        tiles.sort(key=lambda t: (t.place.kind == "away", -t.count, norm(t.name), t.place.town))
    for cc, tiles in by_country.items():
        ov.groups.append(Group(cc, country_name(cc) if cc else FAR_NAME, tiles))
    ov.groups.sort(key=lambda g: (g.country == "", norm(g.name), g.country))
    return ov


def place_photos(db, place: Place, stop=None):
    """The photos filed under this place, newest first, as the pages show photos (db.Photo). ``stop()`` true: the
    work ends early (raises ``Stopped``)."""
    from .db import PHOTO_COLS, Photo

    if _get() is None:
        return []

    def check() -> None:
        if stop is not None and stop():
            raise Stopped()

    check()
    cur = db.conn.cursor()
    cur.row_factory = None
    points = cur.execute("SELECT DISTINCT lat, lon FROM photos WHERE lat IS NOT NULL AND lon IS NOT NULL").fetchall()
    check()
    here = {p for p, at in zip(points, resolve_many(points, stop)) if at == place}
    if not here:
        return []
    check()
    # Only the photos of the box around those positions are read whole, not those of the whole library.
    lats, lons = [p[0] for p in here], [p[1] for p in here]
    rows = cur.execute(f"SELECT lat, lon, {PHOTO_COLS} FROM photos "
                       "WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ? ORDER BY taken_at DESC, id DESC",
                       (min(lats), max(lats), min(lons), max(lons))).fetchall()
    check()
    out = []
    for i, r in enumerate(rows):
        if i % 4000 == 0:  # also when every position came from the cache
            check()
        if (r[0], r[1]) in here:
            i, path, taken, w, h, size, fav, kind, ms, user, dated = r[2:]
            out.append(Photo(i, path, taken or 0, w or 0, h or 0, size or 0, bool(fav), kind, ms, user, bool(dated)))
    check()
    return out
