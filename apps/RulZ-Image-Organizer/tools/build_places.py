"""Makes assets/places.tsv.gz, the offline list of towns that the Places feature looks photo positions up in.

    python tools/build_places.py <folder with the GeoNames files>

The folder holds three files from https://download.geonames.org/export/dump/ (nothing is downloaded here):
    cities15000.zip         towns with 15,000 people or more, and capitals (the zip with cities15000.txt in it)
    admin1CodesASCII.txt    the names of states and provinces
    countryInfo.txt         the names of countries

Only what the app uses is kept: every town with 15,000 people or more, and every capital (PPLC) whatever its size,
that is not a historical, abandoned, destroyed or section-of-a-town feature (PPLX, PPLH, PPLQ, PPLW), the states
and countries those towns are in, and nothing else. The output is the same
bytes on every run (sorted, gzip time 0, no file name in the header), so a changed file in a pull request means
the data changed.

Lines (tab separated, UTF-8), after the first line "#rulz-places 1":
    C  country code, name
    S  country code, state code, name
    T  GeoNames id, name, ascii name (empty when it is the same), country code, state code, latitude, longitude,
       people

Place names: GeoNames (geonames.org), CC BY 4.0, reduced to capitals and towns with 15,000 people or more.
"""
from __future__ import annotations

import gzip
import io
import sys
import zipfile
from pathlib import Path

LEFT_OUT = {"PPLX", "PPLH", "PPLQ", "PPLW"}   # a section of a town, historical, abandoned, destroyed
OUT = Path(__file__).resolve().parent.parent / "assets" / "places.tsv.gz"
HEADER = "#rulz-places\t1"
MIN_PEOPLE = 15_000


def read(folder: Path) -> list[str]:
    """The lines of the new file, sorted: countries, then states, then towns."""
    with zipfile.ZipFile(folder / "cities15000.zip") as z:
        text = z.read("cities15000.txt").decode("utf-8")
    states = {}
    for line in (folder / "admin1CodesASCII.txt").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 2 and "." in cols[0]:
            states[cols[0]] = cols[1]
    names = {}
    for line in (folder / "countryInfo.txt").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if line and not line.startswith("#") and len(cols) > 4:
            names[cols[0]] = cols[4]

    towns, used_countries, used_states = [], set(), set()
    for line in text.splitlines():
        c = line.split("\t")
        if len(c) < 15 or c[7] in LEFT_OUT or c[8] not in names:
            continue
        people = int(c[14] or 0)
        if people < MIN_PEOPLE and c[7] != "PPLC":  # the source file also holds some small towns of other kinds
            continue
        gid, name, ascii_name, cc, a1 = int(c[0]), c[1].strip(), c[2].strip(), c[8], c[10].strip()
        if a1 in ("", "00") or f"{cc}.{a1}" not in states:
            a1 = ""
        towns.append((gid, name, "" if ascii_name == name else ascii_name, cc, a1, f"{float(c[4]):.4f}",
                      f"{float(c[5]):.4f}", people))
        used_countries.add(cc)
        if a1:
            used_states.add((cc, a1))
    out = [HEADER]
    out += [f"C\t{cc}\t{names[cc]}" for cc in sorted(used_countries)]
    out += [f"S\t{cc}\t{a1}\t{states[f'{cc}.{a1}']}" for cc, a1 in sorted(used_states)]
    out += ["T\t" + "\t".join(str(v) for v in t) for t in sorted(towns)]
    return out


def build(folder: Path, target: Path = OUT) -> int:
    """Write the file; returns the number of towns in it."""
    lines = read(folder)
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as z:
        z.write(("\n".join(lines) + "\n").encode("utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw.getvalue())
    return sum(1 for ln in lines if ln.startswith("T\t"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    n = build(Path(sys.argv[1]))
    print(f"{n:,} towns, {OUT.stat().st_size:,} bytes -> {OUT}")
