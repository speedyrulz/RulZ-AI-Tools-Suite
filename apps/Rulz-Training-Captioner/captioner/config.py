r"""Settings and saved system prompts, stored as JSON in %APPDATA%\RulzCaptioner.

Set the RULZ_CAPTIONER_DIR environment variable to use a different folder (portable installs, testing).
"""
import copy
import json
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import filelock

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
# video clips (2.0.0): the six types RulZ Trainer reads; frames are cut with ffmpeg (video.py)
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS
VIDEO_SYSTEM = ("You caption short video clips for training text-to-video models. "
                "You are shown frames from one clip in time order.")
VIDEO_USER = "Write one caption for the whole clip: the subject, what happens, and how the camera moves."

# llama-server options that hold a secret, in a command line written to a log
SECRET_ARGS = re.compile(r"((?:--(?:api-key|api-key-file|hf-token)|(?<!\S)-hft)\s+)\S+", re.I)
APP_DIR = (Path(os.environ["RULZ_CAPTIONER_DIR"]) if os.environ.get("RULZ_CAPTIONER_DIR")
           else Path(os.environ.get("APPDATA", str(Path.home()))) / "RulzCaptioner")
SETTINGS_FILE = APP_DIR / "settings.json"
PROMPTS_FILE = APP_DIR / "prompts.json"


def background_mode() -> bool:
    """RULZ_BACKGROUND=1 (also true/yes/on): an agent is testing the app, so its window opens minimized on
    the taskbar and nothing raises or activates it. Unset, or any other value: off."""
    return os.environ.get("RULZ_BACKGROUND", "").strip().lower() in ("1", "true", "yes", "on")

DEFAULT_SETTINGS = {
    # backend: "managed" (app launches llama-server) or "external" (OpenAI-compatible URLs)
    "backend": "managed",
    "llama_server": "",
    "model": "",
    "mmproj": "",
    "gpu_mode": "parallel",  # "parallel" = one server per GPU, "split" = one server across GPUs
    "gpus": [],  # selected GPU indices
    "tensor_split": "",  # e.g. "1,1" or "16,12"; blank = even
    "ctx_size": 4096,
    "ngl": 99,
    "slots_per_server": 1,
    "extra_args": "",
    "base_port": 8090,
    "external_urls": "http://127.0.0.1:1234/v1",
    "external_model": "",
    "api_key": "",
    "temperature": 0.4,
    "max_tokens": 400,
    "max_image_side": 1024,
    "video_frames": 4,  # still frames sent with each clip, 1-8 (video.py)
    "video_max_side": 768,  # long side of a clip's frames (the smaller of this and max_image_side is used)
    "video_system": VIDEO_SYSTEM,  # a clip uses these two instead of the main prompt and any folder's own
    "video_user": VIDEO_USER,
    "skip_existing": True,
    "revise_existing": False,  # the model corrects each image's caption instead of writing a new one (2.6.0)
    "prefix": "",
    "suffix": "",
    "trigger": "",  # fills {trigger} in prompts, prefix, suffix and required words
    "folder_settings": {},  # per folder system/user/prefix/suffix/trigger overrides (folder_settings.py)
    "trainer_dir": "",  # RulZ Trainer's folder (has rulztrainer/config.py); blank = look next to this app
    "export": {},  # Export dataset: parent folder, metadata, leave_out_flagged, leave_out_unchecked, repeats
    "single_line": True,
    "disable_thinking": True,
    "thinking_budget": 1024,  # max thinking tokens when thinking is enabled; -1 = unlimited
    "flag_words": "",   # caption check: words and phrases to flag, comma separated
    "required_words": "",  # caption check: words a caption must have (placeholders allowed), comma separated
    "banned_words": "",    # caption check: words a caption must not have; Edit > Remove banned words, comma separated
    "review_skip": "",  # caption check: the checks switched off (codes from check.CHECKS, comma separated)
    "token_limit": 0,  # caption check: flag captions over about this many tokens (Training for); 0 = off
    "thumb_size": 180,
    "last_dir": "",
    "last_prompt": "Natural language",
    "second_prompt": "",  # the saved prompt every image is also asked about (2.13.0), by name; "" = off
    "second_mode": "refine",  # what is done with the two answers: one of SECOND_MODES
    "theme": "",  # "dark" or "light"; blank until the first-run "Choose your look" prompt is answered
    "ui": "old",  # "old" or "new": the new look is a preview (2.4.0); "old" is not written to the file
    "page_size": 90,  # the new look's page size in percent (75 to 110 in steps of 5); 90 is not written
    "prompt_folded": False,  # the new look's prompt panel is folded to a strip; False is not written
    "vast_api_key": "",  # Caption on vast.ai; blank = VAST_API_KEY or the vastai CLI's key file
    "hf_token": "",      # optional: looks up a custom model's size on Hugging Face, and goes into the instance's environment
}

DEFAULT_PROMPTS = [
    {
        "name": "Natural language",
        "system": "You are an expert image captioner creating training data for text-to-image models. "
                  "Describe only what is visible. Do not mention that this is an image or photo. "
                  "Output a single paragraph with no preamble, lists or markdown.",
        "user": "Write a detailed caption for this image.",
    },
    {
        "name": "Short caption",
        "system": "You write concise captions for image datasets. Output one sentence under 30 words, "
                  "no preamble.",
        "user": "Caption this image.",
    },
    {
        "name": "Booru tags",
        "system": "You tag images for diffusion model training. Output only comma-separated lowercase "
                  "tags describing subject, attributes, clothing, pose, setting, style and composition. "
                  "No sentences, no preamble.",
        "user": "Tag this image.",
    },
    {
        "name": "Character / person LoRA",
        "system": "You caption images for training a character LoRA. Describe clothing, expression, pose, "
                  "background and lighting in one paragraph. Do not describe permanent features of the "
                  "subject such as hair colour or face shape. No preamble.",
        "user": "Write the training caption for this image.",
    },
    {
        "name": "Style LoRA",
        "system": "You caption images for training a style LoRA. Describe the content: the subjects, what they "
                  "are doing, the objects, the setting and the composition, in one paragraph. Never describe the "
                  "style itself: no art style, medium, technique, colour treatment or visual effects. No preamble.",
        "user": "Write the training caption for this image.",
    },
    {
        "name": "Object LoRA",
        "system": "You caption images for training an object LoRA. Name the object briefly, then describe its "
                  "surroundings, its pose and position, the camera angle and the lighting in one paragraph. Do not "
                  "describe the object's fixed features such as its shape, colour, material or markings. "
                  "No preamble.",
        "user": "Write the training caption for this image.",
    },
]

# What a saved prompt can remember besides its texts (never the trigger word: it belongs to the dataset).
SET_KEYS = ("prefix", "suffix", "max_tokens", "temperature", "single_line", "max_image_side", "required_words")
SET_RANGES = {"temperature": (0, 2), "max_tokens": (16, 8192), "max_image_side": (256, 4096)}  # as in Settings


# "second_mode": the second answer is the caption, or both are joined with the named prompt's answer first
SECOND_MODES = ("refine", "join_first", "join_second")
# A job's own second prompt (backend.check_second). The window hands it to the engine for one run; in the file it
# would make every run ask twice, so it is neither read nor written.
NEVER_SAVED = ("second",)
# Settings that only fit each other: what the window itself shows, and how the model is run. When two open windows
# changed some of them, all of a group come from the one that saved last, never one's trigger word with the other's
# prefix.
TOGETHER = (("prefix", "suffix", "trigger", "last_prompt", "second_prompt", "second_mode", "revise_existing",
             "skip_existing"),
            ("backend", "llama_server", "model", "mmproj", "gpu_mode", "gpus", "tensor_split", "ctx_size", "ngl",
             "slots_per_server", "extra_args", "base_port", "external_urls", "external_model", "api_key"))

MISSING = object()  # _load(): there is no file
BAD = object()      # _load(): the file can't be used (set aside, or protected)
_protected = set()  # files not to save over during this run: unreadable (locked?) or not set aside
_copied = set()     # files already copied aside during this run (settings are loaded twice at start)
_held = {}          # file -> what this window last read from it or saved: what differs from that is its own change


def _set_aside(path, copy=False):
    """Move (or copy) a file that can't be used, or not all of it, to <name>.bad-<time>.json, so saving
    the defaults doesn't destroy it: a hand edit gone wrong is easier to repair than to retype. Never
    over an earlier copy. When it fails, the file is protected instead: _save() leaves it alone."""
    if copy and path in _copied:
        return True
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for n in range(1, 100):
            dest = path.with_name(f"{path.stem}.bad-{stamp}{f'-{n}' if n > 1 else ''}{path.suffix}")
            if not dest.exists():
                break
        else:
            raise FileExistsError(dest)
        if copy:
            shutil.copy2(path, dest)
            _copied.add(path)
        else:
            os.rename(path, dest)  # unlike os.replace, never overwrites (on Windows)
        return True
    except OSError:
        _protected.add(path)
        return False


def _load(path):
    """The file's JSON, MISSING when there is no file, or BAD when it can't be used. A broken file is
    set aside; one that can't be read at all (locked by a virus scanner or a backup, say) is likely
    fine, so it is only protected from being saved over during this run."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except FileNotFoundError:
        return MISSING
    except ValueError:  # not JSON, or not text
        _set_aside(path)
        return BAD
    except OSError:
        _protected.add(path)
        return BAD


REPLACE_TRIES = 5     # another program reading the file (RulZ Image Organizer) blocks replacing it
REPLACE_WAIT = 0.05   # meanwhile; this runs on the UI thread, so the wait is short


def _save(path, data):
    """Write `data` as JSON. Returns False, writing nothing, for a file that is protected during this
    run (see _load): it may hold settings worth keeping. Also False when it can't be written (the
    file is held open by another program, a full disk): the old file stays as it was, and a quitting
    app is not stopped by an error."""
    if path in _protected:
        return False
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if attempt + 1 == REPLACE_TRIES:
                    raise
                time.sleep(REPLACE_WAIT)
    except (OSError, ValueError, TypeError):
        return False
    finally:
        try:
            os.remove(tmp)  # gone after a good replace; left behind by a failed one
        except OSError:
            pass


SHARE_WAIT = 1.0      # seconds a save waits for another window's, which takes milliseconds (UI thread: short)


@contextmanager
def _one_at_a_time(path):
    """Two windows that save `path` at the same moment (both are closed) don't drop each other's change. Where no lock
    can be made, or the other window holds it too long, the save goes on without it."""
    fd, end = None, time.monotonic() + SHARE_WAIT
    while True:
        try:
            fd = filelock.take(path.with_suffix(".lock"))
            break
        except filelock.Held:
            if time.monotonic() > end:
                break
            time.sleep(0.02)
    try:
        yield
    finally:
        filelock.release(fd)


def _read_now(path):
    """The file's JSON as it is at this moment, MISSING when it is gone or broken: nothing in it to keep. An OSError is
    raised when it can't be read: what it holds is unknown."""
    for attempt in range(REPLACE_TRIES):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except (FileNotFoundError, ValueError):
            return MISSING
        except OSError:  # another window is replacing it
            if attempt + 1 == REPLACE_TRIES:
                raise
            time.sleep(REPLACE_WAIT)


def _save_changes(path, own, combine):
    """Save `own`, but keep what another open window of the app saved in the file since it was read here: writing all
    of `own` took the prompts and folder settings saved there away again. combine(held, now) gives what to write: held
    is what this window last read or saved, now the file's JSON (MISSING: there is nothing to keep)."""
    if path in _protected:
        return False
    with _one_at_a_time(path):
        held = _held.get(path, MISSING)
        try:
            now = MISSING if held is MISSING else _read_now(path)
        except OSError:
            return False  # not written over
        if not _save(path, combine(held, now)):
            return False
        _held[path] = copy.deepcopy(own)  # not what was written: this window still shows its own values
        return True


def _merge(held, own, now):
    """The table `now` with the changes that were made from `held` to `own`: added, changed and deleted keys."""
    out = {k: v for k, v in now.items() if k in own or k not in held}
    out.update((k, v) for k, v in own.items() if held.get(k, MISSING) != v)
    return out


MAX_INT = 2**31 - 1  # what a number box in Settings can hold: a larger one kept Settings from opening


def _fits(value, default):
    """True when a stored setting has the type its default has (bool is not taken for a number)."""
    if isinstance(default, bool) or isinstance(value, bool):
        return isinstance(value, bool) and isinstance(default, bool)
    if isinstance(value, int) and isinstance(default, (int, float)) and abs(value) > MAX_INT:
        return False
    if isinstance(default, float):
        return isinstance(value, (int, float))
    if isinstance(default, list):
        return isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    return isinstance(value, type(default))


def load_settings():
    """Defaults, overlaid with the saved settings that have the right type. A value of the wrong type
    (a hand edit, a file from another program) stopped the app from starting at all."""
    saved = _load(SETTINGS_FILE)
    s, rejected = _settings_in(saved)
    if rejected:  # the next save drops those values: keep a copy of the file as it was
        _set_aside(SETTINGS_FILE, copy=True)
    elif not isinstance(saved, dict) and saved is not MISSING and saved is not BAD:
        _set_aside(SETTINGS_FILE)  # valid JSON, but not settings (a list, null…)
    _held[SETTINGS_FILE] = copy.deepcopy(s)
    return s


def _settings_in(saved):
    """(all settings, as the JSON `saved` of a settings file gives them; whether a value of it was left out)."""
    s, rejected = dict(DEFAULT_SETTINGS), False
    for k, v in saved.items() if isinstance(saved, dict) else ():
        if k not in DEFAULT_SETTINGS or _fits(v, DEFAULT_SETTINGS[k]):
            s[k] = v
        else:
            rejected = True
    for k in NEVER_SAVED:
        s.pop(k, None)
    if s["second_mode"] not in SECOND_MODES:
        s["second_mode"] = DEFAULT_SETTINGS["second_mode"]
    if s["ui"] not in UI_LOOKS:
        s["ui"] = "old"
    s["page_size"] = clean_page_size(s["page_size"])
    return s, rejected


UI_LOOKS = ("old", "new")
PAGE_MIN, PAGE_MAX, PAGE_STEP, PAGE_DEFAULT = 75, 110, 5, 90


def clean_page_size(value):
    """A page size the new look can use: a whole 5% step from 75 to 110 (90 for anything else)."""
    if isinstance(value, bool):
        return PAGE_DEFAULT
    try:
        number = int(round(float(value) / PAGE_STEP)) * PAGE_STEP
    except (TypeError, ValueError, OverflowError):
        return PAGE_DEFAULT
    return min(PAGE_MAX, max(PAGE_MIN, number))


def save_settings(s):
    own = {k: v for k, v in s.items() if k not in NEVER_SAVED}

    def combine(held, now):
        data = dict(own)
        if isinstance(now, dict):
            now = _settings_in(now)[0]
            data = _merge(held, own, now)
            for keys in TOGETHER:
                if any(k in own and own[k] != held.get(k, MISSING) for k in keys):
                    data.update((k, own[k]) for k in keys if k in own)
            k = "folder_settings"  # each folder by itself
            data[k] = _merge(held.get(k) or {}, own.get(k) or {}, now[k])
        if data.get("ui") == "old":  # the defaults of the look switch are not written
            data.pop("ui")
        if data.get("page_size") == PAGE_DEFAULT:
            data.pop("page_size")
        if data.get("prompt_folded") is False:
            data.pop("prompt_folded")
        return data
    return _save_changes(SETTINGS_FILE, own, combine)


def _prompt(x):
    """A saved prompt as {name, system, user}, or None when it isn't one."""
    if not isinstance(x, dict) or not isinstance(x.get("name"), str) or not x["name"].strip():
        return None
    out = {"name": x["name"]}
    for k in ("system", "user"):
        v = x.get(k, "")
        if not isinstance(v, str):
            return None
        out[k] = v
    settings = prompt_settings(x.get("settings"))
    if settings:
        out["settings"] = settings
    return out


def prompt_settings(x):
    """The remembered settings of a prompt: the SET_KEYS of `x` whose value fits (the type, and the range the
    Settings dialog allows). Anything else is left out."""
    if not isinstance(x, dict):
        return {}
    out = {}
    for k in SET_KEYS:
        if k not in x or not _fits(x[k], DEFAULT_SETTINGS[k]):
            continue
        low, high = SET_RANGES.get(k, (None, None))
        if low is None or low <= x[k] <= high:
            out[k] = x[k]
    return out


def missing_builtins(prompts):
    """Copies of the built-in prompts whose name is not among `prompts`."""
    names = {p["name"] for p in prompts}
    return [copy.deepcopy(p) for p in DEFAULT_PROMPTS if p["name"] not in names]


def load_prompts():
    """Saved prompts, or the built-in ones. A prompts file that can't be used is set aside instead of
    being replaced by the defaults, which lost every prompt the user had saved."""
    p = _load_prompts()
    _held[PROMPTS_FILE] = copy.deepcopy(p)
    return p


def _load_prompts():
    saved = _load(PROMPTS_FILE)
    if isinstance(saved, list):
        p = [q for q in map(_prompt, saved) if q]
        if p:
            # some entries aren't prompts, or a remembered setting doesn't fit: keep the whole file as a copy,
            # then save the good ones (once, instead of a new copy at every start)
            lost = len(p) < len(saved) or any("settings" in x and x["settings"] != _prompt(x).get("settings", {})
                                              for x in saved if _prompt(x))
            if lost and _set_aside(PROMPTS_FILE, copy=True):
                _save(PROMPTS_FILE, p)
            return p
        if saved:  # entries, none of them a prompt
            _set_aside(PROMPTS_FILE)
    elif saved is not MISSING and saved is not BAD:
        _set_aside(PROMPTS_FILE)  # valid JSON, but not a list
    p = copy.deepcopy(DEFAULT_PROMPTS)
    if not PROMPTS_FILE.exists():  # never save over a file that couldn't be set aside
        _save(PROMPTS_FILE, p)
    return p


def save_prompts(p):
    def combine(held, now):
        now = [q for q in map(_prompt, now) if q] if isinstance(now, list) else []
        if not now or now == held:  # nothing in it, or nothing new: the list as it is
            return p
        held, own, now = _by_name(held), _by_name(p), _by_name(now)
        data = _merge(held, own, now)
        for key, q in now.items():  # saved as a new prompt of one name in both windows: nobody was asked, so keep both
            if key in own and key not in held and q != own[key]:
                n = 2
                while (f"{q['name']} ({n})", 0) in data:
                    n += 1
                data[f"{q['name']} ({n})", 0] = dict(q, name=f"{q['name']} ({n})")
        return list(data.values())
    return _save_changes(PROMPTS_FILE, p, combine)


def _by_name(prompts):
    """{(name, number): prompt}. The number is 0, unless the list has a name more than once (a hand edit)."""
    out = {}
    for p in prompts:
        n = 0
        while (p["name"], n) in out:
            n += 1
        out[p["name"], n] = p
    return out


def find_llama_server(base=None):
    """llama-server.exe in a llama.cpp folder next to the app or beside its folder, else on PATH; "" when it is
    nowhere. `base` is the app's folder (where main.py is). No widgets: Settings and the job command both use it."""
    base = os.path.abspath(base or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for d in (os.path.join(os.path.dirname(base), "llama.cpp"), os.path.join(base, "llama.cpp")):
        p = os.path.join(d, "llama-server.exe")
        if os.path.isfile(p):
            return p
    return shutil.which("llama-server") or ""


_gpus = None


def detect_gpus():
    """Return [(index, name, mem_mib)] using nvidia-smi; empty if unavailable. Asked once per run
    (nvidia-smi takes about 0.3 s, and Settings asked every time it opened); an empty answer isn't
    kept, so a driver that wasn't ready yet is asked again."""
    global _gpus
    if not _gpus:
        _gpus = _query_gpus()
    return list(_gpus)


def _query_gpus():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=0x08000000,
        ).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                mem = int(float(parts[2]))
            except ValueError:  # "[N/A]" on some cards: Settings then wouldn't open at all
                mem = 0
            gpus.append((int(parts[0]), parts[1], mem))
    return gpus
