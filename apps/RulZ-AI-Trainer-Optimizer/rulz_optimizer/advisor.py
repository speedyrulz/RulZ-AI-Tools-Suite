"""Ask an AI coding CLI (Claude Code, Codex, Grok Build, Antigravity) about the knowledge, dataset, recommendation and
run analysis, read-only. The context goes into advisor_context.md in a fresh temp folder that is the CLI's working
folder; the CLI is told to read it and answer. Nothing here edits the user's files.

Call ask() from a worker thread (nicegui run.io_bound): it blocks until the CLI finishes.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _proc
from .recommend import CLIP_MODELS, JSON_CAPTION_MODELS
from .trainer_keys import MODEL_KEYS

PROVIDERS = ("claude", "codex", "grok", "agy")
PROVIDER_LABELS = {"claude": "Claude Code", "codex": "Codex", "grok": "Grok Build", "agy": "Antigravity (agy)"}
# whose servers a prompt (and any image) goes to
PROVIDER_COMPANY = {"claude": "Anthropic", "codex": "OpenAI", "grok": "xAI", "agy": "Google"}
CONTEXT_FILE = "advisor_context.md"

# No quotes or shell characters in it: on Windows a .cmd shim goes through cmd.exe.
INSTRUCTION = ("Read advisor_context.md in the working directory. Answer the question at its end. "
               "Do not edit or create files.")

IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*\.(?:png|jpg|jpeg|webp)", re.I)


def image_instruction(names: list[str]) -> str:
    """The instruction for an ask with images (same shell-safety rule as INSTRUCTION)."""
    return ("Read advisor_context.md in the working directory. Then look at the image files " + " ".join(names) +
            " in the same folder. Answer the question at its end. Do not edit or create files.")


SETUP_HINT = {
    "claude": "Install Claude Code and sign in (run `claude` once).",
    "codex": "Install the Codex CLI and sign in (run `codex login`).",
    "grok": "Install Grok Build and sign in (run `grok` once).",
    "agy": "Install the Antigravity CLI and sign in (run `agy` once).",
}

PRESET_QUESTIONS = (
    "Review these starting settings for my dataset. What would you change, and why?",
    "Why did this run lose likeness and what should I change?",
    "Which checkpoint should I pick, and how should I judge it?",
    "What is the biggest risk in this recipe for my dataset?",
)


@dataclass
class AdvisorResult:
    provider: str
    ok: bool
    text: str
    command: list[str]
    seconds: float


AVAILABLE_SECONDS = 30.0  # how long available() remembers its answer: a newly installed CLI shows up after this
_available_lock = threading.Lock()
_available: tuple[float, tuple[str | None, str | None], dict[str, Path | None]] | None = None


def available() -> dict[str, Path | None]:
    """Where each CLI is (shutil.which resolves Windows .cmd and .exe shims), None when it is not installed.
    Remembered for AVAILABLE_SECONDS while PATH stays the same: looking through a long PATH takes about 100 ms and one
    page load asks twice. ask() looks for itself, so it never runs on an old answer."""
    global _available
    path_now = (os.environ.get("PATH"), os.environ.get("PATHEXT"))
    with _available_lock:
        if _available is not None:
            at, path_then, found = _available
            if path_then == path_now and time.monotonic() - at < AVAILABLE_SECONDS:
                return dict(found)
        found = {}
        for name in PROVIDERS:
            path = shutil.which(name)
            found[name] = Path(path) if path else None
        _available = (time.monotonic(), path_now, found)
        return dict(found)


def forget_available() -> None:
    """Makes the next available() look again."""
    global _available
    with _available_lock:
        _available = None


# ---------------------------------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------------------------------

def _g(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default) if obj is not None else default


def _fmt_value(value: Any) -> str:
    text = repr(value) if not isinstance(value, str) else value
    return text if len(text) <= 120 else text[:117] + "..."


# settings that name folders or files on this PC (a Hugging Face id among them stays as it is)
_LOCAL_KEYS = {"datasets", "dataset_dir", "path", "face_refs", "body_refs", "control_dir", "reg_dir", "output_dir",
               "cache_dir", "models_dir"}
_ABSOLUTE = re.compile(r"[A-Za-z]:[\\/]|[\\/]|~")


# the endings that make the last part of a path a file; anything else is taken for a folder
_FILE_NAME = re.compile(r"\.(?:safetensors|sft|gguf|pt|pth|bin|ckpt|ya?ml|jsonl?|txt|caption|log|py|csv|png|jpe?g|webp|bmp|gif"
                        r"|tiff?|avif|heic|mp4|mov|mkv|webm|avi|m4v)(?!\w)", re.I)


def _last_part(path: str) -> str:
    """A path as an AI may see it: the file's name, or "(local folder)"."""
    name = re.split(r"[\\/]", path.rstrip("\\/"))[-1]
    return name if _FILE_NAME.search(name) else "(local folder)"


def _scan_warning(text: str, folders: list[str]) -> str:
    """A dataset scan's warning without folder names. Most are "<path>: <reason>", and the reason may repeat the path; a
    relative path has nothing scrub_paths could know it by."""
    path, colon, reason = text.partition(": ")
    if colon and (path in folders or re.search(r"[\\/]", path)):
        name = _last_part(path)
        for form in (repr(path)[1:-1], path):
            reason = reason.replace(form, name)
        text = f"{name}: {reason}"
    return scrub_paths(text)


def _without_folders(value: Any, local: bool = False) -> Any:
    """A setting's value as an AI may see it: a path on this PC becomes its file name, or "(local folder)" when it is a
    folder (its name is often a person's). local: a value that is always a path here, also when it is a relative one."""
    if isinstance(value, dict):
        return {k: _without_folders(v, k in _LOCAL_KEYS) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_folders(v, local) for v in value]
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return value
    text = str(value).strip()
    if not local and not _ABSOLUTE.match(text):
        return value
    return _last_part(text)


# ---------------------------------------------------------------------------------------------------------------------
# Privacy: what the context says about the user's own data holds no local path and no name of the person
# ---------------------------------------------------------------------------------------------------------------------

TRIGGER_PLACEHOLDER = "<trigger>"
TRIGGER_LINE = ("In the dataset, recommendation and run sections, <trigger> stands for the trigger word or the "
                "person's name (as in the dataset folder name), left out for privacy.")
_FOLDER_KEYS = ("datasets", "dataset_dir", "face_refs", "body_refs")
_REPO_ID = re.compile(r"[\w.\-]+(?:/[\w.\-]+)?(?:#[\w\-]+)?")  # a Hugging Face model id: public, sent as it is
_FILE_KEYS = ("cache_dir", "merge_loras", "resume_state", "finetune_resume")
# words of folder names and captions that name nobody
_NOT_NAMES = frozenset((
    "subject character lora data dataset datasets set train training photo photos pic pics picture pictures image "
    "images img imgs face faces body bodies ref refs reference references full portrait woman man girl boy person "
    "people the and new old final good best all selected crop crops cropped raw input inputs captions video videos "
    "clip clips folder files my of a an close closeup upper headshot headshots test misc other version "
    "documents desktop downloads home users root srv mnt media data tmp var ai high low res resolution quality big small "
    "red blue green black white dress studio outdoor outdoors indoor sdxl flux krea qwen zimage wan ltx minimax "
    "lokr model models trainer output configs project projects").split())
_NAME_SPLIT = re.compile(r"[\s_.\-]+")


def _paths_in(value: Any) -> list[str]:
    """The strings of a setting's value (a datasets entry: its path)."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        value = [value["path"]] if "path" in value else list(value.values())
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _paths_in(v)]
    return []


def _name_words(name: str) -> list[str]:
    """A name and its words, without those that name nobody."""
    words = [w for w in _NAME_SPLIT.split(name) if w]
    telling = [w for w in words if w.lower() not in _NOT_NAMES and not re.fullmatch(r"v?\d+(?:px|x\d+|k|mp)?", w, re.I)]
    if not telling:
        return []
    return [name] + [w for w in telling if len(w) >= 3]


class _Private:
    """Takes the local paths, the trigger word and the dataset folder names out of the user's own data."""

    def __init__(self, scan: Any, rec: Any, run: Any) -> None:
        choices = _g(rec, "choices", {}) or {}
        config = _g(run, "config", {}) or {}
        settings = {key: _g(c, "value") for key, c in choices.items()}
        triggers = [_g(_g(rec, "goals"), "trigger"), settings.get("trigger_word"), config.get("trigger_word")]
        folders = [str(f) for f in _g(scan, "folders", []) or []]
        for source in (settings, config):
            for key in _FOLDER_KEYS:
                folders += _paths_in(source.get(key))
            entries = source.get("datasets")
            triggers += [d.get("trigger") for d in entries if isinstance(d, dict)] \
                if isinstance(entries, list) else []
        names: list[str] = []
        for trigger in triggers:
            for piece in str(trigger or "").split(","):
                piece = piece.strip()
                if piece and piece.lower() not in ("subject", "character"):
                    names += [piece] + [w for w in _name_words(piece)[1:]]
        names += _name_words(str(_g(scan, "trigger_found") or ""))
        for folder in folders:
            # The person's folder may hold others (jane/v2/images), so the last three parts all count. "10_name" is a
            # name with repeats. The home folder's own name is no dataset, and scrub_home hides it.
            home = str(Path.home())
            inside = folder[len(home):] if folder.startswith(home) else folder
            parts = [p for p in re.split(r"[\\/]", inside) if p not in ("", ".", "..") and not p.endswith(":")]
            for part in parts[-3:]:
                names += _name_words(re.sub(r"^\d+_", "", part))
        patterns = set()
        for name in names:
            if words := [w for w in _NAME_SPLIT.split(name) if w]:
                patterns.add(r"[\s_.\-]*".join(map(re.escape, words)))
        self.pattern = re.compile(r"(?<![^\W\d_])(?:" + "|".join(sorted(patterns, key=lambda p: (-len(p), p)))
                                  + r")(?![^\W\d_])", re.I) if patterns else None
        self.folders = sorted({f.rstrip("\\/") for f in folders if re.search(r"[\\/]", f.rstrip("\\/"))},
                              key=len, reverse=True)

    def text(self, text: Any) -> str:
        text = str(text)
        for folder in self.folders:  # a known folder may lie anywhere: what is left is the file's name
            for form in dict.fromkeys((folder, folder.replace("\\", "/"), folder.replace("/", "\\"),
                                       folder.replace("\\", "\\\\"))):
                text = re.sub(re.escape(form) + r"(?:[\\/]+|(?![\w]))", "", text, flags=re.I)
        return self.pattern.sub(TRIGGER_PLACEHOLDER, text) if self.pattern else text

    def value(self, key: str, value: Any) -> Any:
        """A setting's value as it may be sent: a path as its file name or "(local folder)", names as <trigger>."""
        paths = _paths_in(value)
        files = key in MODEL_KEYS or key in _FILE_KEYS or key.endswith(("_path", "_file", "_dir"))
        repo = key not in _FILE_KEYS and all(_REPO_ID.fullmatch(p) and not _FILE_NAME.search(p) for p in paths)
        if files and paths and repo:
            return value
        return self._texts(_without_folders(value, key in _LOCAL_KEYS or key in _FOLDER_KEYS or files))

    def _texts(self, value: Any) -> Any:
        if isinstance(value, (str, Path)):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self._texts(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._texts(v) for v in value]
        return value


def _choice_confidence(c: Any) -> str:
    """A recommendation row's confidence column: the code, or "your run <job>" for a setting copied from one of the
    user's runs (yourruns.apply_recipe: origin your_run, confidence None)."""
    if _g(c, "origin") == "your_run":
        job = str(_g(c, "run_job") or "").replace("|", "/").replace("\n", " ").strip()
        return f"your run {job}" if job else "your run"
    conf = _g(c, "confidence")
    return "" if conf is None else str(conf)


def _src(k: Any, model_id: str, ids: list[str]) -> str:
    if not ids:
        return ""
    try:
        from . import knowledge
        return "; ".join(knowledge.source_text(k, model_id, s) for s in ids)
    except Exception:  # noqa: BLE001
        return ", ".join(ids)


def _setting_line(k: Any, model_id: str, key: str, s: Any) -> str:
    op = f" ({s.op})" if _g(s, "op") else ""
    return (f"- `{key}` = {_fmt_value(_g(s, 'value'))}{op} [{_g(s, 'confidence', '?')}] {_g(s, 'why', '')} "
            f"(sources: {_src(k, model_id, list(_g(s, 'sources', []) or [])) or 'none'})")


def _flaw_lines(k: Any, model_id: str, flaws: list[Any]) -> list[str]:
    lines: list[str] = []
    for fl in flaws:
        lines.append(f"- **{fl.symptom}**" + (f" (causes: {', '.join(fl.causes)})" if fl.causes else ""))
        for fix in fl.fixes:
            parts = [f"{key}={_fmt_value(s.value)}" + (f" ({s.op})" if s.op else "")
                     for key, s in (fix.set or {}).items()]
            text = "; ".join(parts + ([fix.action] if fix.action else []))
            lines.append(f"  - {text} [{fix.confidence}] {fix.why or ''}".rstrip())
    return lines


PROBE_LINES = 50  # about the most probe lines an AI gets


def _captions_line(scan, model_id: str) -> str:
    """How many files have a caption, counted as the model reads them (clips, .json captions)."""
    ok = scan.captions_ok(json=model_id in JSON_CAPTION_MODELS, videos=model_id in CLIP_MODELS)
    parts = [f"{_g(scan, 'captioned', 0)} images"]
    if json_only := _g(scan, "json_only", 0):
        parts.append(f"{json_only} images with a .json caption only")
    if videos := len(_g(scan, "videos", []) or []):
        parts.append(f"{_g(scan, 'videos_captioned', 0)} of {videos} videos")
        if json_only := _g(scan, "videos_json_only", 0):
            parts.append(f"{json_only} videos with a .json caption only")
    return f"- captioned: {', '.join(parts)} (has captions: {ok})"


def _sampled(probes: list, most: int) -> list:
    """At most about `most` probes spread over the run, always with the best and the last one."""
    step = max(1, math.ceil(len(probes) / max(1, most)))
    keep = set(range(0, len(probes), step)) | {len(probes) - 1}
    scored = [i for i, p in enumerate(probes) if p.combined is not None]
    if scored:
        keep.add(max(scored, key=lambda i: probes[i].combined))
    return [probes[i] for i in sorted(keep)]


def build_context(k: Any, model_id: str, *, scan: Any = None, rec: Any = None, run: Any = None,
                  findings: list[Any] | None = None, proposals: list[Any] | None = None, question: str = "") -> str:
    """Markdown for the AI: the model's knowledge, the dataset summary, the recommendation, the run analysis.
    The user's own data is sent without folder paths (a path is cut to its file name) and with <trigger> in place of the trigger word and the dataset
    folder names (the knowledge text and the typed question are sent as they are)."""
    private = _Private(scan, rec, run)
    out: list[str] = ["# RulZ AI Trainer Optimizer: context", "",
                      "You are helping choose settings for a character (single person) LoRA in RulZ AI Trainer. "
                      "Confidence ratings: CONF = two or more independent sources or numbers agree, REP = one source, "
                      "DISP = sources disagree, MEAS = measured in our own runs, DOC = official documentation, "
                      "GUESS = no evidence. Say when you disagree with a rating and why.", ""]
    if private.pattern and any(x is not None for x in (scan, rec, run)):
        out += [TRIGGER_LINE, ""]
    m = (_g(k, "models", {}) or {}).get(model_id)
    if m is not None:
        out += [f"## Model: {m.name} (`{m.id}`, {m.kind})", "", (m.summary or "").strip(), ""]
        if m.facts:
            out += ["### Facts", ""]
            out += [f"- [{f.get('confidence', '?')}] {f.get('text', '')} "
                    f"(sources: {_src(k, model_id, list(f.get('sources') or [])) or 'none'})" for f in m.facts]
            out.append("")
        if m.base:
            out += ["### Base recipe", ""] + [_setting_line(k, model_id, key, s) for key, s in m.base.items()] + [""]
        if m.evaluate:
            out += ["### How to evaluate", ""]
            for key, val in m.evaluate.items():
                if isinstance(val, list):
                    out += [f"- {key}:"] + [f"  - {v}" for v in val]
                else:
                    out.append(f"- {key}: {val}")
            out.append("")
        flaws = list(m.flaws) + list(_g(k, "general_flaws", []) or [])
        if flaws:
            out += ["### Known flaws and fixes", ""] + _flaw_lines(k, model_id, flaws) + [""]
        if m.open_questions:
            out += ["### Open questions (nobody has settled these)", ""] + [f"- {q}" for q in m.open_questions] + [""]
    else:
        out += [f"## Model: `{model_id}` (no knowledge file found)", ""]

    if scan is not None:
        out += ["## Dataset", "",
                f"- images: {_g(scan, 'image_count', len(_g(scan, 'images', []) or []))}, "
                f"videos: {len(_g(scan, 'videos', []) or [])}",
                _captions_line(scan, model_id),
                f"- median megapixels: {round(float(_g(scan, 'median_mp', 0) or 0), 2)}, "
                f"shortest side: {_g(scan, 'min_side', 0)} px",
                f"- aspect buckets: {_g(scan, 'aspect_buckets', {})}",
                f"- near-duplicate pairs: {len(_g(scan, 'duplicates', []) or [])}, "
                f"images under 512 px: {len(_g(scan, 'small', []) or [])}",
                f"- trigger word found in captions: {private.value('', _g(scan, 'trigger_found', None))}"]
        out += [f"- warning: {private.text(_scan_warning(str(w), [str(f) for f in (_g(scan, 'folders', []) or [])]))}"
                for w in (_g(scan, "warnings", []) or [])] + [""]

    if rec is not None:
        goals = _g(rec, "goals")
        out += ["## Recommendation", "", f"- for the model: {_g(rec, 'model_id')}",
                f"- goal: {_g(goals, 'goal')}, focus: {_g(goals, 'focus')}, target: {_g(goals, 'target')}, "
                f"vram_gb: {_g(goals, 'vram_gb')}, steps: {_g(rec, 'steps')}", "",
                "| key | value | confidence | why |", "| --- | --- | --- | --- |"]
        for key, c in (_g(rec, "choices", {}) or {}).items():
            why, conf = scrub_paths(str(c.why or "")), _choice_confidence(c)  # from the knowledge, but for a run's own
            if _g(c, "origin") == "your_run":
                why, conf = private.text(why), private.text(conf)
            elif _g(c, "origin") == "other_run":
                why, conf = "Copied from another run, chosen by the user.", ""  # its job name is never sent
            elif _g(c, "origin") == "race_side" and _g(c, "confidence") is None:
                why, conf = "Chosen by the user.", ""  # nothing from races.json is sent
            why = why.replace("|", "/").replace("\n", " ")
            out.append(f"| {key} | {_fmt_value(private.value(key, c.value))} | {conf} | {why} |")
        out += [""] + [f"- warning: {private.text(scrub_paths(str(w)))}" for w in (_g(rec, "warnings", []) or [])]
        out += [f"- note: {scrub_paths(str(n))}" for n in (_g(rec, "notes", []) or [])] + [""]

    if run is not None:
        out += ["## Run analysis", "", f"- job: {private.text(_g(run, 'job'))}, arch: {_g(run, 'arch')}, "
                f"finished: {_g(run, 'finished')}",
                f"- probe points: {len(_g(run, 'probes', []) or [])}, checkpoints: {len(_g(run, 'checkpoints', []) or [])}"]
        cfg = _g(run, "config", {}) or {}
        shown = {key: cfg[key] for key in ("learning_rate", "optimizer", "lora_rank", "lora_alpha", "steps",
                                          "batch_size", "network_type", "lr_scheduler", "timestep_sampling",
                                          "gradient_accumulation") if key in cfg}
        if shown:
            out.append(f"- settings: {shown}")
        probes = list(_g(run, "probes", []) or [])
        if probes:
            racers = list(dict.fromkeys(_g(p, "racer", "") or "" for p in probes))
            named = any(racers)  # a race: its rows share step numbers, so each line says whose it is
            out += ["", ("| racer " if named else "") + "| step | face | body | combined |",
                    ("| --- " if named else "") + "| --- | --- | --- | --- |"]
            for racer in racers:
                for p in _sampled([p for p in probes if (_g(p, "racer", "") or "") == racer], PROBE_LINES // len(racers)):
                    out.append((f"| {racer or '(after the race)'} " if named else "")
                               + f"| {p.step} | {_num(p.face)} | {_num(p.body)} | {_num(p.combined)} |")
        if findings:
            out += ["", "### Findings (detected from the numbers)", ""]
            out += [f"- [{f.severity}] {f.symptom}: {private.text(f.detail)}" for f in findings]
        if proposals:
            out += ["", "### Proposed fixes", ""]
            for pr in proposals:
                fix = pr.fix
                parts = [f"{key}={_fmt_value(private.value(key, s.value))}"
                         + (f" ({s.op})" if s.op else "")
                         for key, s in (fix.set or {}).items()]
                out.append(f"- for {pr.symptom}: " + "; ".join(parts + ([fix.action] if fix.action else []))
                           + f" [{fix.confidence}]")
        out.append("")

    # the question goes as typed, but for the home folder
    return scrub_home("\n".join(out)) + "\n" + "\n".join(["## Question", "", scrub_home(question.strip()) or "(none given)", ""])


# the rest of a path: up to ": ", a quote or a table line; an apostrophe between two letters belongs to a name (O'Brien)
_REST = r"(?:(?!: |[\"`|]|'(?!(?<=\w')\w)).)*"
_WIN_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]" + _REST)
_UNC_PATH = re.compile(r"(?<!\\)\\\\+[^\s\\/'\"`|]+[\\/]" + _REST)  # a network share or a WSL folder; doubled backslashes too
# any absolute path of two parts or more, where a word would start: not "3/4", "face / body", "org/model" or a web address
_POSIX_PATH = re.compile(r"(?<![^\s'\"`(\[{=,])/[^\s\\/'\"`|]+[\\/]" + _REST)
# the usual roots also right after a sign (file:///home/..., dir:/home/...), but not inside a web address
_ROOT_PATH = re.compile(r"(?<![\w.~%-])/(?:home|Users|root|mnt|media|tmp|var)/" + _REST)


def scrub_paths(text: str) -> str:
    """Cut every file path in a text down to its file name (a folder to "(local folder)"), and hide the home folder."""
    for pattern in (_WIN_PATH, _UNC_PATH, _POSIX_PATH, _ROOT_PATH):
        text = pattern.sub(lambda match: _last_part(match.group(0)), text)
    return scrub_home(text)


def scrub_home(text: str) -> str:
    """The user's home folder as ~, also with doubled backslashes (Python's repr of a path) or forward slashes."""
    parts = [p for p in re.split(r"[\\/]+", str(Path.home())) if p]
    if not parts:
        return text
    windows = re.fullmatch(r"[A-Za-z]:", parts[0]) is not None
    pattern = ("" if windows else r"(?<![\\/])[\\/]+") + r"[\\/]+".join(re.escape(p) for p in parts) + r"(?!\w)"
    return re.sub(pattern, "~", text, flags=re.I if windows else 0)


def _num(v: Any) -> str:
    return "" if v is None else f"{v:.3f}"


# ---------------------------------------------------------------------------------------------------------------------
# Running the CLIs
# ---------------------------------------------------------------------------------------------------------------------

def build_command(provider: str, exe: str, model: str | None = None, images: list[str] | None = None) -> list[str]:
    """The exact command line for a provider, read-only (see docs/DESIGN.md). images are file names in the working
    folder: the instruction names them, and codex also gets -i per image and -- before the instruction."""
    names = [Path(str(i)).name for i in (images or [])]
    for n in names:
        if not IMAGE_NAME.fullmatch(n):
            raise ValueError(f"Image file name {n!r} is not a plain png, jpg or webp name.")
    instruction = image_instruction(names) if names else INSTRUCTION
    model = (model or "").strip() or None
    # The npm CLIs are .cmd shims that Windows runs through cmd.exe, so a typed model name must not carry cmd
    # metacharacters (& | < > ^ % " and spaces). Real model ids only use these characters.
    if model and not re.fullmatch(r"[A-Za-z0-9._:/\-\[\]]+", model):
        raise ValueError(f"Model name {model!r} has characters a model id never uses.")
    if provider == "claude":
        cmd = [exe, "-p", instruction, "--permission-mode", "plan", "--output-format", "text"]
        return cmd + (["--model", model] if model else [])
    if provider == "codex":
        cmd = [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check"]
        cmd += ["-m", model] if model else []
        for n in names:
            cmd += ["-i", n]
        return cmd + (["--"] if names else []) + [instruction]
    if provider == "grok":
        cmd = [exe, "-p", instruction, "--permission-mode", "plan", "--output-format", "plain"]
        return cmd + (["-m", model] if model else [])
    if provider == "agy":
        cmd = [exe, "-p", instruction, "--mode", "plan", "--output-format", "text"]
        return cmd + (["--model", model] if model else [])
    raise ValueError(f"Unknown provider {provider!r}")


_AUTH = re.compile(r"not logged in|please log ?in|sign in|signin|login required|unauthori[sz]ed|authenticat|api key|"
                   r"invalid credentials|401|oauth", re.I)
_QUOTA = re.compile(r"quota|rate.?limit|usage limit|too many requests|429|exhausted|limit reached|credit", re.I)


def explain_failure(provider: str, code: int | None, text: str) -> str:
    """A plain explanation for a failed run, ahead of the CLI's own output."""
    label = PROVIDER_LABELS.get(provider, provider)
    if code == -1:
        return f"{label} did not finish in time."
    if _QUOTA.search(text):
        return f"{label} reports a quota or rate limit. Try again later or choose another provider."
    if _AUTH.search(text):
        return f"{label} is not signed in. {SETUP_HINT.get(provider, '')}".strip()
    return f"{label} failed (exit code {code})."


def ask(provider: str, context: str, question: str, model: str | None = None, timeout: int = 600,
        images: list[Path] | None = None) -> AdvisorResult:
    """Write the context to a fresh temp folder as advisor_context.md and run the CLI there, read-only. images
    (already prepared files) are copied into that folder under their own names first."""
    started = time.time()
    if provider not in PROVIDERS:
        return AdvisorResult(provider, False, f"Unknown provider {provider!r}.", [], 0.0)
    exe = shutil.which(provider)
    if not exe:
        return AdvisorResult(provider, False,
                             f"{PROVIDER_LABELS[provider]} is not installed (`{provider}` not found on PATH). "
                             f"{SETUP_HINT[provider]}", [], 0.0)
    try:
        command = build_command(provider, exe, model, [Path(p).name for p in images or []])
    except ValueError as e:
        return AdvisorResult(provider, False, str(e), [], 0.0)
    q = scrub_home(question.strip())  # as build_context does: what is sent is what the preview showed
    # build_context already ends with the question when it was given there; add it only when it is not.
    full = context if (not q or context.rstrip().endswith(q)) else context.rstrip() + "\n\n## Question\n\n" + q + "\n"
    env = dict(os.environ, PYTHONUTF8="1")
    # ignore_cleanup_errors: a CLI's last child may still hold the folder for a moment (Windows)
    with tempfile.TemporaryDirectory(prefix="rulz-advisor-", ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / CONTEXT_FILE).write_text(full, encoding="utf-8")
        try:
            for img in images or []:
                shutil.copyfile(img, Path(tmp) / Path(img).name)
        except OSError as e:
            return AdvisorResult(provider, False, f"Could not copy an image: {e}", command, time.time() - started)
        try:
            # run_capture kills the whole process tree on a timeout (the npm .cmd shims start node as a child)
            done = _proc.run_capture(command, cwd=tmp, timeout=timeout, env=env)
        except OSError as e:
            return AdvisorResult(provider, False, f"Could not start {exe}: {e}", command, time.time() - started)
    if done.timed_out:
        partial = done.stdout or ""
        text = explain_failure(provider, -1, "") + (f"\n\nPartial output:\n{partial}" if partial.strip() else "")
        return AdvisorResult(provider, False, text, command, time.time() - started)
    out = (done.stdout or "").strip()
    err = (done.stderr or "").strip()
    seconds = time.time() - started
    if done.returncode == 0 and out:
        return AdvisorResult(provider, True, out, command, seconds)
    detail = "\n".join(x for x in (out, err) if x)
    reason = explain_failure(provider, done.returncode, detail)
    if done.returncode == 0:
        reason = f"{PROVIDER_LABELS[provider]} returned no answer."
    return AdvisorResult(provider, False, f"{reason}\n\n{detail}".strip(), command, seconds)
