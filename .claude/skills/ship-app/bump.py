"""Raise an app's version in every file .claude/ship.json lists for it, and versionCode by 1 in an Android app.

    python .claude/skills/ship-app/bump.py list                    # the app ids and their versions
    python .claude/skills/ship-app/bump.py quantization-optimizer  # its version, tag, files and wiki pages
    python .claude/skills/ship-app/bump.py quantization-optimizer 0.8.0

Only the version changes: every other byte stays, line endings included. When a file can't be changed, none is.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION_CODE = re.compile(r"(\bversionCode\s*=?\s*)(\d+)")


def spans(text: str, spec: dict) -> list[tuple[int, int]]:
    """Where the version stands in the file."""
    if "regex" in spec:
        found = [m.span(1) for m in re.finditer(spec["regex"], text, re.MULTILINE)]
        want = spec.get("count", 1)
        if len(found) < want:
            raise ValueError(f"{spec['path']}: the version is there {len(found)} time(s), not {want}")
        return found[:want]
    keys = spec["json"] if isinstance(spec["json"], list) else [spec["json"]]
    value = json.loads(text)
    for k in keys:
        value = value[k]
    # The file's own version is its first "version"; packages[""] of a lock file is the first one after "packages".
    start = text.index('"packages"') if len(keys) > 1 else 0
    m = re.compile(r'"version"\s*:\s*"([^"]+)"').search(text, start)
    if not m or m.group(1) != value:
        raise ValueError(f"{spec['path']}: the version is not where it is expected")
    return [m.span(1)]


def read(path: str) -> str:
    return (ROOT / path).read_bytes().decode("utf-8")


def versions(app: dict) -> dict[str, str]:
    """The version in each place, by file."""
    return {f"{f['path']} ({i})": read(f["path"])[a:b]
            for i, f in enumerate(app["version"]["files"]) for a, b in spans(read(f["path"]), f)}


def bump(app: dict, new: str) -> list[str]:
    """Write the new version; the changed files."""
    texts: dict[str, str] = {}
    for f in app["version"]["files"]:
        text = texts.get(f["path"]) or read(f["path"])
        for a, b in reversed(spans(text, f)):
            text = text[:a] + new + text[b:]
        texts[f["path"]] = text
    for path, text in texts.items():
        if "build.gradle" in path:
            texts[path] = VERSION_CODE.sub(lambda m: m.group(1) + str(int(m.group(2)) + 1), text, count=1)
    for path, text in texts.items():
        (ROOT / path).write_bytes(text.encode("utf-8"))
    return list(texts)


def main(argv: list[str]) -> int:
    ship = json.loads(read(".claude/ship.json"))
    apps = {c["id"]: c for c in ship["components"]}
    if argv == ["list"]:
        for name, app in apps.items():
            print(name, " / ".join(sorted(set(versions(app).values()))))
        return 0
    if not argv or len(argv) > 2 or argv[0] not in apps:
        print(f"usage: bump.py list | APP [VERSION]\nAPP is one of: {', '.join(apps)}", file=sys.stderr)
        return 2
    app = apps[argv[0]]
    now = set(versions(app).values())
    if len(argv) == 1:
        pattern = app.get("tag", {}).get("pattern", ship["tag"]["pattern"])
        print("version:", " / ".join(sorted(now)), "(the files disagree)" if len(now) > 1 else "")
        print("tag:    ", pattern.replace("{id}", app["id"]))
        print("files:  ", ", ".join(dict.fromkeys(f["path"] for f in app["version"]["files"])))
        print("wiki:   ", ", ".join(app["wiki"]["pages"]))
        print("notes:  ", app.get("notes", "-"))
        return 0
    new = argv[1]
    if not re.fullmatch(r"\d+\.\d+\.\d+", new):
        print(f"{new} is not a version like 1.2.3", file=sys.stderr)
        return 2
    if any(tuple(map(int, new.split("."))) <= tuple(map(int, v.split("."))) for v in now):
        print(f"{new} is not above {' / '.join(sorted(now))}", file=sys.stderr)
        return 1
    print("\n".join(bump(app, new)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
