"""Recipes of the new UI's Guided view (release 3a, plan A8; docs/new-ui-contract.md, "Recipes"): a recipe is a set of
settings without anything bound to one run, to start the next run from.

- Built in: the three goals (character, style, object): applying one runs the Guide's set-up for that goal
  (Draft.guide_setup_checked with builtin=True). They have no file.
- The owner's own: one YAML file each, <app-data>/recipes/<slug>.yaml, where app-data is storage.home_dir() (it follows
  RULZ_TRAINER_HOME; default ~/.rulz_trainer), read at every call. A file holds {"version": 1, "name", "created" (UTC,
  ISO 8601), "settings": {draft key: value}}: the draft's values that differ from a fresh draft's on this machine, less
  the run-bound keys (run_bound: the job, its folders and files, the datasets, the trigger word and what the subject is,
  the references, the held-out photos, resume and link, the race rows, any path to the owner's files) and the two
  one-off switches (the soup and the noise check). Never a token: no draft key holds one, and a value that looks like a
  Civitai or Hugging Face token is left out all the same (looks_like_token). The prompts are settings, the trigger word
  in them is the run's: it is saved as {trigger} (PROMPTS), and "trigger_slots": true says that was done. A file
  without it (an older one, or a run without a trigger word) goes through for_next_run.

A slug is the name in lower case, every run of other characters than a-z and 0-9 one "-", at most 64 characters; a
built-in id, a Windows device name (con, nul, com1 ...) or an empty slug is refused (as the config Save refuses a name
no file may have). A path is always <recipes>/<slug>.yaml, never a name from the browser."""
from __future__ import annotations

import datetime
import json
import os
import re
from pathlib import Path

import yaml

from rulztrainer import storage
from rulztrainer.sampleprompts import SLOT, map_text

from . import guide as G

VERSION = 1
BUILTIN = tuple(G.WIZARD_GOALS)  # character, style, object
SLUG_MAX = 64
NAME_MAX = 120
SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
DEVICE_NAMES = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))})
# keys bound to one run (plan A8), whatever their control: kept from the draft when a recipe is applied, never saved
RUN_KEYS = frozenset({
    "job_name", "output_dir", "datasets", "trigger_word", "isolation_class", "isolation_kind", "probe_subject",
    "face_refs", "body_refs", "holdout_images", "resume_from",
    "resume_state", "resume_force", "finetune_resume", "transformer_link", "race_configs", "merge_loras",
    "transformer_file", "transformer_file_2", "text_encoder_file", "vae_file", "tokenizer_path", "training_adapter",
    "turbo_lora", "turbo_lora_2", "sample_lora", "guidance_lora", "reg_dir", "cfg_path", "wizard_cfg_path", "sample_start_images",
    "sample_end_images", "sample_reference_images", "soup_files", "noise_files", "ema_files", "experiment",
    "experiment_arm"})
# one-off actions, never part of a recipe (the soup pick and the noise check: Start trains nothing with either on)
ONE_OFF = frozenset({"soup_run", "noise_run"})
# the texts that may name the run's subject. A run fills {trigger} in by itself in its sample prompts and its crop
# captions; the others are used as they are written, so applying a recipe fills it in there (Draft.apply_recipe_checked)
FILLED_PROMPTS = ("probe_face_prompt", "probe_body_prompt", "selftrain_prompts", "reward_prompts")
PROMPTS = ("sample_prompts", *FILLED_PROMPTS, "crop_face_caption", "crop_bust_caption")
# a model by repo id is a setting; a model by path is the owner's file
REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
PATH_OR_REPO = ("model_path", "sample_model_path")
KEY_NAMED = "(a file whose name looks like a key)"  # what listing() shows for such a file, never its name
TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b|\b[0-9a-fA-F]{32}\b")


class RecipeError(ValueError):
    """A recipe request refused: `code` (bad_request, exists, not_found, builtin) and the text."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def recipes_dir() -> Path:
    return storage.home_dir() / "recipes"


def run_bound(spec_kinds: dict[str, str] | None = None) -> frozenset[str]:
    """RUN_KEYS, and every control whose kind (the schema's controls[key]["kind"]) is a file, a folder, a row editor
    or the datasets picker."""
    extra = {k for k, kind in (spec_kinds or {}).items()
             if kind in ("file", "folder", "datasets", "race_rows", "merge_rows")}
    return frozenset(RUN_KEYS | extra)


def looks_like_token(value) -> bool:
    return isinstance(value, str) and bool(TOKEN_RE.search(value))


def slug_of(name: str) -> str:
    """The file name a recipe name gives (the module's rules); RecipeError when it gives none that may be used."""
    if not isinstance(name, str) or not name.strip():
        raise RecipeError("bad_request", "Give the recipe a name.")
    if looks_like_token(name):  # (a key pasted into the wrong box: never written, never echoed back)
        raise RecipeError("bad_request", "That name looks like an access token or key: pick another name.")
    if len(name) > NAME_MAX:
        raise RecipeError("bad_request", f"A recipe name has at most {NAME_MAX} characters.")
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:SLUG_MAX].strip("-")
    check_slug(slug)
    return slug


def check_slug(slug: str) -> None:
    if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug):
        raise RecipeError("bad_request", "A recipe name needs a letter or a digit (a-z, 0-9).")
    if looks_like_token(slug):  # (a file named after a key: never read, written, deleted or echoed)
        raise RecipeError("bad_request", "That recipe id looks like an access token or key.")
    if slug in BUILTIN:
        raise RecipeError("builtin", f"{slug} is a built-in recipe: pick another name.")
    if slug in DEVICE_NAMES:  # (con.yaml is a device on Windows too)
        raise RecipeError("bad_request", f"{slug} is a name Windows keeps for a device: pick another name.")


def path_of(slug: str) -> Path:
    check_slug(slug)
    folder = recipes_dir()
    p = folder / f"{slug}.yaml"
    if p.resolve().parent != folder.resolve():  # (a slug that passed check_slug cannot leave it; checked all the same)
        raise RecipeError("bad_request", "Not a recipe name.")
    return p


def settings_of(values: dict, fresh: dict, bound: frozenset[str]) -> dict:
    """A recipe's settings: the draft's values that differ from a fresh draft's, less the run-bound and one-off keys, a
    model by path (not a repo id) and any text that looks like a token."""
    out = {}
    for key, value in values.items():
        if key in bound or key in ONE_OFF or key not in fresh:
            continue
        if key == "preview_recipe":  # always kept: a recipe without it was saved before it and renders the old way
            out[key] = value
            continue
        if json.dumps(value, sort_keys=True, default=str) == json.dumps(fresh[key], sort_keys=True, default=str):
            continue
        if key in PATH_OR_REPO and isinstance(value, str) and value.strip() and not REPO_ID.fullmatch(value.strip()):
            continue
        if looks_like_token(value):
            continue
        out[key] = value
    return out


def _slotted(key: str, text: str, word: str) -> str:
    """A prompt box's text with {trigger} for the trigger word `word`: a text the app wrote for it, or for a run without
    one, as the app writes it; in any other text each whole word `word` (not in a sample prompt's flags)."""
    for goal in G.WIZARD_GOALS if key in G.APP_PROMPTS else ():
        own = G.reworded(key, text, word, SLOT, goal)
        if own is not None:
            return own
    if not word:
        return text
    whole = re.compile(rf"(?<![\w{{]){re.escape(word)}(?![\w}}])")
    return "\n".join(map_text(line, lambda t: whole.sub(lambda _m: SLOT, t)) if whole.search(line) else line
                     for line in text.split("\n"))


def _with_slots(settings: dict, word: str) -> dict:
    return {k: _slotted(k, v, word) if k in PROMPTS and isinstance(v, str) else v for k, v in settings.items()}


def _told_word(settings: dict) -> str:
    """The trigger word a recipe without "trigger_slots" was saved with, where its prompts tell for sure: two or more of
    the prompts the app itself writes hold the same one in the trigger word's place, and none of them another. One
    alone, or a description there ("a blonde woman"), may be the owner's own wording. "" when they do not tell."""
    found = {(key, *G.word_in(key, settings.get(key), goal)) for key in G.APP_PROMPTS for goal in G.WIZARD_GOALS}
    words = {word for _key, word, _n in found if word}
    word = words.pop() if len(words) == 1 and sum(n for *_, n in found) > 1 else ""
    return "" if word.lower().startswith(("a ", "an ", "the ")) else word


def for_next_run(recipe: dict) -> tuple[dict, list[str]]:
    """(the settings of a recipe read() gave, with {trigger} where its prompts named the subject it was saved with; the
    prompts of an older one that may still name it: it does not say the word and they do not tell it)."""
    settings = recipe["settings"]
    if recipe["trigger_slots"]:
        return settings, []
    word = _told_word(settings)
    settings = _with_slots(settings, word)
    return settings, [] if word else [k for k in PROMPTS if str(settings.get(k) or "").strip()
                                      and SLOT not in str(settings[k])]


def builtin_list() -> list[dict]:
    return [{"id": goal, "name": title, "text": text, "icon": icon, "builtin": True, "goal": goal}
            for goal, (icon, title, text) in G.WIZARD_GOALS.items()]


def read(slug: str) -> dict:
    """A recipe file: {"id", "name", "created", "trigger_slots", "settings"}; RecipeError not_found / bad_request (a file
    that is not a recipe)."""
    p = path_of(slug)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise RecipeError("not_found", f"There is no recipe {slug}.") from e
    except (OSError, yaml.YAMLError, ValueError) as e:  # (ValueError: not UTF-8, or a date that does not exist)
        raise RecipeError("bad_request", f"The recipe {slug} could not be read: {e}") from e
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("settings"), dict) \
            or not isinstance(data.get("name"), str) or looks_like_token(data.get("name")):
        raise RecipeError("bad_request", f"{p.name} is not a recipe of this version.")
    return {"id": slug, "name": data["name"], "created": str(data.get("created") or ""),
            "trigger_slots": data.get("trigger_slots") is True,
            "settings": {str(k): v for k, v in data["settings"].items()}}


def listing() -> dict:
    """{"recipes": built-in first, then the owner's by name ({"id", "name", "created", "builtin": false, "count"}),
    "unreadable": [file names that are not recipes]}. A file whose name looks like an access token or key is never
    named: it is listed as KEY_NAMED, once for each such file."""
    own, bad = [], []
    folder = recipes_dir()
    if folder.is_dir():
        for p in sorted(folder.glob("*.yaml")):
            slug = p.stem
            if looks_like_token(p.name):
                bad.append(KEY_NAMED)
                continue
            try:
                r = read(slug)
            except RecipeError:
                bad.append(p.name)
                continue
            own.append({"id": slug, "name": r["name"], "created": r["created"], "builtin": False,
                        "count": len(r["settings"])})
    own.sort(key=lambda r: (r["name"].lower(), r["id"]))
    return {"recipes": builtin_list() + own, "unreadable": bad}


def save(name: str, settings: dict, replace: bool = False, word: str = "") -> dict:
    """Write a recipe: RecipeError exists (409) when its file is there and not `replace`. `word`: the run's trigger word,
    saved as {trigger} in the prompts. The file is written to a temporary name and moved over (no half-written recipe).
    {"id", "name", "created", "builtin": false, "count"}."""
    slug = slug_of(name)
    p = path_of(slug)
    if p.exists() and not replace:
        raise RecipeError("exists", f"A recipe named {slug} is there already. Replace it?")
    created = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
    clean = {k: v for k, v in settings.items() if not looks_like_token(v)}
    if word:
        clean = _with_slots(clean, word)
    text = yaml.safe_dump({"version": VERSION, "name": name.strip(), "created": created,
                           **({"trigger_slots": True} if word else {}), "settings": clean},
                          sort_keys=False, allow_unicode=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return {"id": slug, "name": name.strip(), "created": created, "builtin": False, "count": len(clean)}


def delete(slug: str) -> None:
    if slug in BUILTIN:
        raise RecipeError("builtin", "A built-in recipe cannot be deleted.")
    p = path_of(slug)
    try:
        p.unlink()
    except FileNotFoundError as e:
        raise RecipeError("not_found", f"There is no recipe {slug}.") from e
