"""Every name that makes the vast.ai scripts RulZ Music Trainer's rather than RulZ AI Trainer's (not a copy).

The scripts beside this file are copies of RulZ AI Trainer's `scripts/vast/` (see COPIED.json); they take their app
name, state folder, labels, ports, install folder, template and recognition from here, so the two apps can share one
PC and one vast.ai account without adopting each other's instances, rentals, sends or locks.

Recognition must never match RulZ AI Trainer's own rules (any env name starting `RULZ_`, a provisioning script with
"rulz" and "provision.sh", or "rulztrainer" in an instance's env or image), and RulZ AI Trainer's discovery skips
instances this module calls ours (its `rulz_fleet.py` checks `LABEL_PREFIX` and `ENV_PREFIX`). Standard library only.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

APP = "RulZ Music Trainer"

STATE_ENV = "RULZMUSIC_VAST_HOME"
STATE_DEFAULT = "~/.rulz_music_vast"  # never RulZ AI Trainer's ~/.rulz_vast: rentals, intents, sends and locks stay apart

LABEL_PREFIX = "rulz-music-"  # rentals are labelled rulz-music-<8 hex>
USER_AGENT = "rulz-music-trainer"

REPO = "https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git"
BRANCH = "app/music-trainer"  # the app on its own (the folder apps/rulz-music-trainer at the branch's root)
REMOTE_DIR = "/workspace/RulzMusicTrainer"
PROVISIONED_MARK = ".provisioned"  # written last by provision_music.sh inside REMOTE_DIR

PORT = 7880  # the WebUI's port (RulZ AI Trainer uses 7870)
PORTAL_INTERNAL_PORT = 17880  # the WebUI listens here on an instance; the Instance Portal serves it on PORT
PORTAL_NAME = "RulzMusic"
SERVICE = "rulzmusic"  # supervisor program of the WebUI on an instance
WATCH_SERVICE = "rulzmusic-watch"  # supervisor program of the watchdog

# The boot timer of a rental's start command (rulz_boot.py). RulZ AI Trainer has its own on the instances it rents; both
# apps can be on one instance, so folder and mark differ and neither is part of the other.
BOOT_FOLDER = "/root/.rulz-music-boot"  # on the container's disk: it survives a stop and start
BOOT_MARK = ".rulz-music-boot"  # in our start command, and in the command line of the running program
RT_BOOT_FOLDER = "/root/.rulz-boot"  # RulZ AI Trainer's: only its `contact` file is ever touched, nothing else

ENV_PREFIX = "RULZMUSIC_"  # template env names: RULZMUSIC_REPO, RULZMUSIC_BRANCH, RULZMUSIC_SUBDIR
PROVISION_SCRIPT = "provision_music.sh"
PROVISION_URL = ("https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/"
                 f"{BRANCH}/scripts/vast/{PROVISION_SCRIPT}")
BUCKET_PREFIX = "rulz-music"
HF_HOME = "/workspace/.hf_home"

TEMPLATE_IMAGE = "vastai/pytorch"
TEMPLATE_TAG = "cuda-12.8.1-auto"  # the image the 0.7.0 GPU checks ran on

# PC-side overrides of what the install step clones (for testing a branch before it is merged).
INSTALL_BRANCH_ENV = "RULZMUSIC_INSTALL_BRANCH"
INSTALL_SUBDIR_ENV = "RULZMUSIC_INSTALL_SUBDIR"


SONGS_VERSION = "0.29.0"  # the first app version that reads `exclude` and `trim` in a run config


def songs_too_old(config: dict, version) -> str:
    """Why an instance whose app has this version cannot take this run config: one that leaves out or trims songs is
    refused by a version before SONGS_VERSION. "" when it can, or when the version is not known."""
    if not (isinstance(config, dict) and (config.get("exclude") is not None or config.get("trim") is not None)):
        return ""
    numbers = [tuple(int(n) for n in m.groups()) for m in (re.match(r"(\d+)\.(\d+)\.(\d+)", str(v or ""))
                                                           for v in (version, SONGS_VERSION)) if m]
    if len(numbers) < 2 or numbers[0] >= numbers[1]:
        return ""
    return (f"the run leaves out or trims songs, which {APP} can do from version {SONGS_VERSION} on, and the instance has "
            f"{version}. Update {APP} on the instance first.")


def state_home() -> Path:
    """The PC's state folder of the vast.ai scripts (rentals, sends, locks, the Fleet's records)."""
    return Path(os.environ.get(STATE_ENV) or STATE_DEFAULT).expanduser()


def install_source() -> dict[str, str]:
    """What an install on an instance clones: {"repo", "branch", "subdir"} (subdir "" for the app branch)."""
    branch = os.environ.get(INSTALL_BRANCH_ENV, "").strip() or BRANCH
    subdir = os.environ.get(INSTALL_SUBDIR_ENV, "").strip().strip("/")
    if branch != BRANCH and not subdir:
        subdir = "apps/rulz-music-trainer"  # any other branch is a suite branch: the app sits in its folder
    return {"repo": REPO, "branch": branch, "subdir": subdir}


def _env_names(extra_env) -> list[str]:
    """The names of an instance's or template's env: a dict, a list of [name, value] pairs, a JSON string of either,
    or a docker-style "-e NAME=value" string. Values are never kept."""
    if isinstance(extra_env, str):
        text = extra_env.strip()
        try:
            extra_env = json.loads(text) if text[:1] in "[{" else None
        except ValueError:
            extra_env = None
        if extra_env is None:
            names = []
            for part in text.replace("-e ", " ").split():
                name = part.split("=", 1)[0]
                if name:
                    names.append(name)
            return names
    if isinstance(extra_env, dict):
        return [str(k) for k in extra_env]
    if isinstance(extra_env, (list, tuple)):
        names = []
        for item in extra_env:
            if isinstance(item, (list, tuple)) and item:
                names.append(str(item[0]))
            elif isinstance(item, str):
                names.append(item.split("=", 1)[0])
        return names
    return []


def is_music_marks(extra_env=None, image: str = "", label: str = "", onstart: str = "") -> bool:
    """True for an instance or template that sets RulZ Music Trainer up: a label of ours, an env name starting
    ENV_PREFIX, or a provisioning script / onstart naming PROVISION_SCRIPT. Nothing else (no fallback)."""
    if str(label or "").startswith(LABEL_PREFIX):
        return True
    names = _env_names(extra_env)
    if any(n.upper().startswith(ENV_PREFIX) for n in names):
        return True
    text = " ".join([str(onstart or ""), str(image or "")])
    if isinstance(extra_env, dict):
        text += " " + " ".join(str(v) for k, v in extra_env.items() if str(k).upper() == "PROVISIONING_SCRIPT")
    return PROVISION_SCRIPT in text


# RulZ AI Trainer's own marks (its scripts/vast/rulz_remote.py is_rulztrainer, and its rental labels): an instance with
# them belongs to RulZ AI Trainer. The Music Trainer may install beside it, but never stops, destroys or relabels it.
RT_APP = "RulZ AI Trainer"  # the other app, as user text names it
RT_LABEL_PREFIX = "rulz-trainer-"
RT_ENV_PREFIX = "RULZ_"
RT_IMAGE_MARK = "rulztrainer"


def is_rulz_trainer_marks(extra_env=None, image: str = "", label: str = "") -> bool:
    """True for an instance RulZ AI Trainer takes as its own: a label starting "rulz-trainer-", an env name starting
    "RULZ_" (RULZMUSIC_ does not), or "rulztrainer" anywhere in its env (names or values) or image."""
    if str(label or "").startswith(RT_LABEL_PREFIX):
        return True
    if any(n.upper().startswith(RT_ENV_PREFIX) for n in _env_names(extra_env)):
        return True
    try:
        marks = json.dumps(extra_env or "", default=str)
    except (TypeError, ValueError):
        marks = str(extra_env or "")
    return RT_IMAGE_MARK in (marks + " " + str(image or "")).lower() or '"RULZ_' in marks


VAST_KEY_ENV = "RULZMUSIC_VAST_KEY"  # the ssh private key the app connects with (and whose .pub must be on vast.ai)
