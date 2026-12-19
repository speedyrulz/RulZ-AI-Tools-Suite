"""Read credentials: the process environment, then the project .env file, then the keys RulZ AI Tools Suite's
launcher saves (Settings > Keys).

A key that is set at one place wins, even when it is set to nothing: ``HF_TOKEN=`` in .env (or the environment)
keeps a token saved in the launcher out of mqo. A Hugging Face or Civitai token that only the launcher holds is used
on this PC but never copied to a vast.ai rental (``secret_sources`` says where each key is from), as in the suite's other apps that rent: to send
one, put it in .env. The launcher's files are the standard ones the other tools read:

- vast.ai: ``$XDG_CONFIG_HOME/vastai/vast_api_key``, ``~/.config/vastai/vast_api_key``, the old ``~/.vast_api_key``
- Hugging Face: ``$HF_TOKEN_PATH``, else ``$HF_HOME/token``, else ``~/.cache/huggingface/token`` (huggingface_hub's
  rule; ``HUGGING_FACE_HUB_TOKEN`` in the environment counts as ``HF_TOKEN``)
- Civitai: ``~/.rulztrainer/civitai_token.json`` (``{"token": "..."}``)
"""
import json
import os
import re
from pathlib import Path

KEYS = ("VAST_API_KEY", "HF_TOKEN", "CIVITAI_TOKEN")
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_ALIASES = {"HF_TOKEN": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}


def _home() -> Path:
    return Path.home()


def _read(path: Path) -> str:
    """A file's text, stripped; '' when it is missing, unreadable or not UTF-8 (UnicodeDecodeError is a ValueError)."""
    try:
        return Path(path).read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError):
        return ""


_VAR = re.compile(r"%([^%]+)%|\$\{([^}]+)\}|\$([A-Za-z0-9_-]+)")


def _expand(p: str) -> str:
    """As the launcher (src/main/keys.ts): ``~`` first, then %VAR%, ${VAR} and $VAR; unknown variables stay."""
    if p == "~":
        p = str(_home())
    elif p.startswith(("~/", "~\\")):
        p = str(_home() / p[2:])
    return _VAR.sub(lambda m: os.environ.get(next(g for g in m.groups() if g is not None), m.group(0)), p)


def _dotenv() -> dict:
    values = {}
    if ENV_FILE.is_file():
        for line in _read(ENV_FILE).splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, sep, value = line.partition("=")
            key = key.strip()
            if sep and key in KEYS:
                values[key] = value.strip().strip('"\'')
    return values


def hf_token_file() -> Path:
    if os.environ.get("HF_TOKEN_PATH"):
        return Path(_expand(os.environ["HF_TOKEN_PATH"]))
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or "~/.cache", "huggingface")
    return Path(_expand(hf_home)) / "token"


def _saved(key: str) -> str:
    """The key as the launcher saved it, or ''."""
    home = _home()
    if key == "VAST_API_KEY":
        files = [home / ".config" / "vastai" / "vast_api_key", home / ".vast_api_key"]
        if os.environ.get("XDG_CONFIG_HOME"):
            files.insert(0, Path(_expand(os.environ["XDG_CONFIG_HOME"])) / "vastai" / "vast_api_key")
        return next((v for v in map(_read, files) if v), "")
    if key == "HF_TOKEN":
        return _read(hf_token_file())
    if key == "CIVITAI_TOKEN":
        try:
            data = json.loads(_read(home / ".rulztrainer" / "civitai_token.json") or "{}")
        except ValueError:
            return ""
        token = data.get("token") if isinstance(data, dict) else None
        return token.strip() if isinstance(token, str) else ""
    return ""


def secret_sources() -> dict:
    """Each key's value and where it came from: ``{key: (value, "environment" | ".env" | "launcher" | None)}``."""
    dotenv = _dotenv()
    out = {}
    for key in KEYS:
        name = next((n for n in _ALIASES.get(key, (key,)) if n in os.environ), None)
        if name:
            out[key] = (os.environ[name].strip(), "environment")  # blank counts as set, to nothing
        elif key in dotenv:
            out[key] = (dotenv[key], ".env")
        else:
            value = _saved(key)
            out[key] = (value, "launcher" if value else None)
    return out


def load_secrets():
    return {key: value for key, (value, _) in secret_sources().items()}
