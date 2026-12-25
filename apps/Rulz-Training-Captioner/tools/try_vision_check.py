"""Go or no-go test of "Check against image" (2.14.0) with a real model. For developers: not in the app's menus.

    python tools/try_vision_check.py prepare FOLDER NEW_FOLDER
    python tools/try_vision_check.py run NEW_FOLDER --url http://127.0.0.1:8090

`prepare` copies 60 images that have a caption out of FOLDER into NEW_FOLDER and proposes one wrong detail for 30 of
them in NEW_FOLDER/wrong-details.txt. Look that list over and correct it. FOLDER is only read, never written to.
`run` puts those wrong details into the captions it sends (the caption files of the copies stay as they are), has the
model of a server that is already running check all 60, and says how many it found and how many good captions it
flagged. It starts no server. Everything goes into NEW_FOLDER/results.txt as well.
"""
import argparse
import os
import random
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run as a file

from PySide6.QtCore import QCoreApplication, Qt  # noqa: E402
from PySide6.QtGui import QImageReader  # noqa: E402

from captioner import backend, check, config, jobs, vision_check  # noqa: E402
from captioner.model import read_caption  # noqa: E402

COUNT = 60                            # images, half of them with a wrong detail
FIND, FALSE = 6, 2                    # of 10: find at least, wrongly flag at most
LEAST = 20                            # of each kind (wrong detail, good caption): fewer say too little
UNREAD = 1                            # of 10: answers that can't be read, at most
LIST, RESULTS = "wrong-details.txt", "results.txt"

# what a word is swapped for, by kind: the kinds take turns, so not every wrong detail is a colour
SWAPS = {
    "colour": {"red": "blue", "blue": "red", "green": "red", "yellow": "purple", "purple": "yellow", "pink": "green",
               "orange": "blue", "black": "white", "white": "black", "brown": "blue", "gray": "red", "grey": "red",
               "blonde": "black", "blond": "black"},
    "number": {"two": "five", "three": "six", "four": "two", "five": "two"},
    "who": {"man": "woman", "woman": "man", "men": "women", "women": "men", "boy": "girl", "girl": "boy",
            "cat": "dog", "dog": "cat", "horse": "cow", "bird": "fish"},
    "pose": {"sitting": "standing", "seated": "standing", "standing": "sitting", "walking": "sitting",
             "running": "sleeping", "lying": "standing", "smiling": "crying", "kneeling": "jumping"},
    "place": {"indoors": "outdoors", "outdoors": "indoors", "beach": "forest", "forest": "beach", "street": "beach",
              "kitchen": "bathroom", "bedroom": "kitchen", "snow": "sand", "mountains": "skyscrapers"},
    "thing": {"day": "night", "night": "day", "sunny": "rainy", "long hair": "short hair", "short hair": "long hair",
              "car": "bicycle", "bicycle": "car", "dress": "suit", "hat": "helmet", "shirt": "coat", "jacket": "dress",
              "guitar": "violin", "book": "sword", "cup": "knife", "tree": "tower", "trees": "towers"},
}
HEAD = """\
# One line per picture that gets a wrong detail:  picture | words in its caption | wrong words to put there
#
# Look at each picture. The new words must be clearly wrong for it. Change them, or delete the line, where they are not.
# The words in the middle must stand in the caption exactly like that.
# Pictures that are not listed keep their caption. It has to be right: correct its .txt file here where it is not.
"""


def swaps(caption, fixed=""):
    """[(kind, words of the caption, wrong words)] that can be planted in `caption`. Words of `fixed` (trigger word,
    prefix, suffix) are left alone: the check is told to ignore those."""
    out = []
    for kind, table in SWAPS.items():
        for old, new in table.items():
            hits = list(check.word_regex([old]).finditer(caption))
            if len(hits) != 1 or check.has_word(caption, new) or check.has_word(fixed, old):
                continue  # only where the caption doesn't give it away by itself
            before = caption[:hits[0].start()].split()[-1:]
            if before and before[0].lower() in ("a", "an") and (before[0].lower() == "an") != (new[0] in "aeiou"):
                continue
            words = hits[0].group()
            out.append((kind, words, new.capitalize() if words[0].isupper() else new))
    return out


def plant(caption, old, new):
    """(caption with `new` for the first `old`, where `new` starts, where it ends), or None when `old` isn't in it."""
    hit = check.word_regex([old]).search(caption)
    if not hit:
        return None
    return caption[:hit.start()] + new + caption[hit.end():], hit.start(), hit.start() + len(new)


def images_in(folder, deep=False):
    return sorted(p for p in (folder.rglob("*") if deep else folder.iterdir())
                  if p.suffix.lower() in config.IMAGE_EXTS and p.is_file())


# ------------------------------------------------------------------ prepare
def prepare(source, target, count=COUNT, seed=1, fixed=""):
    """Copy `count` images with their captions to the new folder `target` and write the list of wrong details."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_dir():
        sys.exit(f"There is no folder {source}")
    if target == source or source in target.parents:
        sys.exit("The new folder can't be the folder with your images, or inside it: that one is never written to.")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        sys.exit(f"{target} is already there and not empty. Name a new folder.")
    half, rnd = count // 2, random.Random(seed)
    rows = [(p, read_caption(str(p))[0].strip()) for p in images_in(source, deep=True)]
    rows = [row for row in rows if row[1]]
    rnd.shuffle(rows)
    wrong, good, used = [], [], Counter()
    for p, text in rows:
        options = swaps(text, fixed) if len(wrong) < half else []
        if options and QImageReader(str(p)).canRead():
            rnd.shuffle(options)
            kind, old, new = min(options, key=lambda o: used[o[0]])
            used[kind] += 1
            wrong.append((p, text, old, new))
    taken = {row[0] for row in wrong}
    for p, text in rows:
        if len(good) < half and p not in taken and QImageReader(str(p)).canRead():
            good.append((p, text, None, None))
    if len(wrong) < half or len(good) < half:
        sys.exit(f"{source} has {len(rows)} images with a caption. {len(wrong)} of them have a word this script can "
                 f"swap, and {len(good)} others are left. It needs {half} of each: use a larger folder, or --count.")
    mixed = wrong + good
    rnd.shuffle(mixed)
    target.mkdir(parents=True, exist_ok=True)
    lines = [HEAD]
    for n, (p, text, old, new) in enumerate(mixed, 1):
        copy = target / f"{n:0{len(str(count))}} {p.name}"
        shutil.copyfile(p, copy)
        copy.with_suffix(".txt").write_text(text, encoding="utf-8", newline="\n")
        if old:
            lines.append(f"{copy.name} | {old} | {new}\n#     {' '.join(text.split())}\n")
    (target / LIST).write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"Copied {len(mixed)} images to {target}\nNow look over {target / LIST}, then use: run")


# ------------------------------------------------------------------ run
def read_list(folder):
    """{picture name: (words in the caption, wrong words)} of the list the user looked over."""
    out = {}
    for n, line in enumerate((folder / LIST).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not all(parts):
            sys.exit(f"{LIST}, line {n}: it needs  picture | words in its caption | wrong words")
        if parts[0] in out:
            sys.exit(f"{LIST}, line {n}: {parts[0]} is listed twice")
        out[parts[0]] = (parts[1], parts[2])
    return out


def load_test(folder):
    """[(path, caption to send, (start, end, old, new) of the wrong detail or None)] of a prepared folder."""
    if not (folder / LIST).is_file():
        sys.exit(f"{folder} has no {LIST}. Make the folder with: prepare")
    listed, rows = read_list(folder), []
    for p in images_in(folder):
        text = read_caption(str(p))[0].strip()
        if not text:
            sys.exit(f"{p.name} has no caption")
        swap = listed.pop(p.name, None)
        if swap is None:
            rows.append((str(p), text, None))
            continue
        planted = plant(text, *swap)
        if planted is None or planted[0] == text:
            sys.exit(f"{LIST}: \"{swap[0]}\" is not in the caption of {p.name}, or nothing changes there")
        rows.append((str(p), planted[0], (*planted[1:], *swap)))
    if listed:
        sys.exit(f"{LIST}: not in the folder: {', '.join(listed)}")
    return rows


def ask(rows, endpoints, s):
    """Check every row on the server. Returns ({path: Finding or None}, {path: error}, why it stopped or "")."""
    got, failed, done = {}, {}, threading.Event()
    engine = backend.CaptionEngine()
    engine.checked.connect(lambda path, text, finding: got.__setitem__(path, finding), Qt.DirectConnection)
    engine.failed.connect(lambda path, why: failed.__setitem__(path, why), Qt.DirectConnection)
    engine.progress.connect(lambda n, total: print(f"\rChecked {n}/{total}", end="", flush=True), Qt.DirectConnection)
    engine.finished.connect(done.set, Qt.DirectConnection)
    engine.start_check([(path, text) for path, text, _ in rows], endpoints, s)
    stopped = ""
    try:
        while not done.wait(0.2):  # (Ctrl+C can't end a wait without a limit on Windows)
            pass
    except KeyboardInterrupt:
        stopped = "Stopped."
        engine.cancel()
        print("\nStopping after the requests that are under way...")
        while not done.wait(0.2):
            pass
    print()
    return got, failed, engine.stop_reason or stopped


def judge(rows, got, failed):
    """The lines of the result, and True (go), False (no-go) or None (the test is not complete)."""
    count, notes = Counter(), {"missed": [], "false": [], "unread": [], "failed": []}
    for path, text, planted in rows:
        name, finding = os.path.basename(path), got.get(path)
        what = f"\"{planted[3]}\" for \"{planted[2]}\"" if planted else ""
        count["planted" if planted else "good"] += 1
        if path not in got:
            notes["failed"].append(f"{name}: {failed.get(path, 'not asked')}")
            continue
        said = "; ".join(f"{words} ({why})" for words, why in finding.wrong) if finding else ""
        if finding is None:
            count["unread planted" if planted else "unread good"] += 1
            notes["unread"].append(name)
        elif planted:
            start, end = planted[:2]
            if any(a < end and start < b for words, _ in finding.wrong for a, b in vision_check.places(words, text)):
                count["found"] += 1
            else:
                count["other"] += bool(said)
                notes["missed"].append(f"{name}: {what}" + (f". It named something else: {said}" if said else ""))
        elif said:
            count["false"] += 1
            notes["false"].append(f"{name}: {said}\n        {text}")
    planted, answered = count["planted"], count["good"] - count["unread good"]
    lines = [
        f"Wrong details found: {count['found']} of {planted} (needed: {FIND} of 10)",
        f"Missed: {planted - count['found']} ({count['other']} of them flagged for something else, "
        f"{count['unread planted']} with an answer that couldn't be read)",
        f"Good captions wrongly flagged: {count['false']} of {answered} (allowed: {FALSE} of 10)"
        + (f", {count['unread good']} more couldn't be read" if count["unread good"] else ""),
    ]
    for key, title in (("missed", "Missed"), ("false", "Wrongly flagged (is the caption really right? If not, correct "
                                              "its .txt file here and run again)"),
                       ("unread", "Answers that couldn't be read"), ("failed", "Not checked")):
        if notes[key]:
            lines += ["", title + ":"] + ["    " + note for note in notes[key]]
    if notes["failed"] or not planted or not answered:
        return lines + ["", "NOT COMPLETE: run it again before you decide."], None
    if planted < LEAST or count["good"] < LEAST:
        return lines + ["", f"NOT COMPLETE: this needs at least {LEAST} captions with a wrong detail and {LEAST} good "
                            f"ones, and has {planted} and {count['good']}."], None
    if len(notes["unread"]) * 10 > len(rows) * UNREAD:  # else false alarms could hide among them
        return lines + ["", f"NO-GO: {len(notes['unread'])} of {len(rows)} answers couldn't be read (allowed: {UNREAD} "
                            "of 10)."], False
    go = count["found"] * 10 >= planted * FIND and count["false"] * 10 <= answered * FALSE
    return lines + ["", "GO" if go else "NO-GO"], go


def run(folder, url, model="", key="", slots=1, trigger=None, yes=False):
    """Returns the exit code: 0 go, 1 no-go, 2 not complete."""
    folder = Path(folder).resolve()
    rows = load_test(folder)
    s = jobs.read_settings()
    s = dict(s, api_key=key, folder_settings={}, external_urls=url, external_model=model, slots_per_server=slots,
             trigger=s["trigger"] if trigger is None else trigger)
    endpoints = backend.external_endpoints(s)
    if not endpoints:
        sys.exit("--url is empty")
    print("Wrong details that will be put in:")
    for path, _, planted in rows:
        if planted:
            print(f"    {os.path.basename(path)}: \"{planted[3]}\" for \"{planted[2]}\"")
    print(f"From the app's settings: longest side {s['max_image_side']} px, trigger word \"{s['trigger']}\", "
          f"prefix \"{s['prefix']}\", suffix \"{s['suffix']}\"")
    print(f"{len(rows)} images go to {', '.join(ep['url'] for ep in endpoints)}, which works on its GPU for them.")
    if not yes and input("Did you look the list over, and may it start? [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit("Nothing was sent.")
    began = time.monotonic()
    got, failed, stopped = ask(rows, endpoints, s)
    lines, go = judge(rows, got, failed)
    lines = [f"{len(rows)} images in {time.monotonic() - began:.0f} seconds"] + ([stopped] if stopped else []) + lines
    print("\n".join(lines))
    (folder / RESULTS).write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return {True: 0, False: 1, None: 2}[go]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="copy images and propose wrong details")
    p.add_argument("source", help="folder with images and good captions (only read)")
    p.add_argument("target", help="new folder for the copies")
    p.add_argument("--count", type=int, default=COUNT, help=f"images to copy, half get a wrong detail ({COUNT}; at least {2 * LEAST} for a verdict)")
    p.add_argument("--seed", type=int, default=1, help="another number picks other images")
    r = sub.add_parser("run", help="have the running server check the copies")
    r.add_argument("folder", help="the folder made with prepare")
    r.add_argument("--url", required=True, help="the server, for example http://127.0.0.1:8090")
    r.add_argument("--model", default="", help="model name, when the server wants one")
    r.add_argument("--key", default="", help="API key, when the server wants one")
    r.add_argument("--slots", type=int, default=1, help="requests at once (1)")
    r.add_argument("--trigger", help="trigger word to ignore (else the one in the app's settings)")
    r.add_argument("--yes", action="store_true", help="don't ask before it starts")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # a console that can't show a character doesn't end the test
    app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])  # noqa: F841  the image plug-ins need one
    backend.allow_large_images()
    if a.command == "prepare":
        if a.count < 2:
            ap.error("--count needs at least 2")
        s = jobs.read_settings()
        return prepare(a.source, a.target, a.count, a.seed, " ".join((s["trigger"], s["prefix"], s["suffix"]))) or 0
    return run(a.folder, a.url, a.model, a.key, max(1, a.slots), a.trigger, a.yes)


if __name__ == "__main__":
    sys.exit(main())
