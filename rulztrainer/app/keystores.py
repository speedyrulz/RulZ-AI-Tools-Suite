"""The keys the new UI's Settings page shows and changes on this PC (phase 7; keyroutes.py serves them): the
Hugging Face token, the Civitai token and the vast.ai API key. Each store has status(), save(value) and clear();
webui.new_ui_hooks hands the real ones over (real_stores), tests and scripts/demo_runs.py fakes or these classes
pointed at a temporary home. The API never builds one itself (Hooks.key_stores).

What no store ever does: return, log or put into an exception's text a key's value; contact the network; touch git's
credentials. status() reads where the key comes from (the environment wins, as in every reader of these keys), never
the value beyond "is there one". Writes are owner-only files written whole (a temporary file replaced), as the
libraries that own them write them:
- Hugging Face: the token file huggingface_hub reads (huggingface_hub.constants.HF_TOKEN_PATH, normally
  ~/.cache/huggingface/token; HF_HOME and HF_TOKEN_PATH move it), the token alone, as login() leaves it, but without
  login()'s whoami call (a network check) and without its git credential. HF_TOKEN / HUGGING_FACE_HUB_TOKEN in the
  environment win over the file, and cannot be removed here. huggingface_hub's other saved logins (stored_tokens, its
  `hf auth list`) are not touched.
- Civitai: webui's own save and removal (modellink's ~/.rulztrainer/civitai_token.json); CIVITAI_TOKEN wins.
- SaladCloud (only where it is switched on, rulztrainer/salad.py): scripts/vast/rulz_salad.py's file ~/.rulz_salad/api_key;
  SALAD_API_KEY wins. It cannot be removed while a machine there is open: the app could not stop that one any more.
- vast.ai: scripts/vast/rulz_market.py's reader order (VAST_API_KEY, ~/.config/vastai/vast_api_key, the old
  ~/.vast_api_key); save writes the vastai CLI's key file (~/.config/vastai/vast_api_key, as `vastai set api-key`
  does); removal deletes that file and says when the old file or the environment still give a key."""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Callable, Mapping

NAMES = ("hf", "civitai", "vast")
TITLES = {"hf": "Hugging Face token", "civitai": "Civitai token", "vast": "vast.ai API key", "salad": "SaladCloud API key"}


POSIX = os.name != "nt"  # (file and folder modes exist; on Windows they live in the user's profile, as the classic files do)


class KeyRefused(Exception):
    """A save or removal the store refuses, with an HTTP status, a code and a text that never holds the value."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def write_secret(path: Path, text: str) -> None:
    """Write `text` to `path` whole: a new owner-only temporary file beside it, then replaced over it (no partial key
    file is ever left, and an earlier file's looser mode is not kept). A key file that is a symbolic link is written
    through: the file it points to is replaced and the link stays. A folder is made owner-only only when this call
    made it (never one that was there, such as ~/.cache/huggingface or a shared folder)."""
    target = Path(os.path.realpath(Path(path)))  # (a link's target; the path itself when it is no link)
    parent = target.parent
    missing = []
    probe = parent
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    parent.mkdir(parents=True, exist_ok=True)
    if POSIX:
        for made in missing:
            try:
                os.chmod(made, 0o700)
            except OSError:
                pass
    tmp = target.with_name(f".{target.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, target)
        if POSIX:
            os.chmod(target, 0o600)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _has_text(path: Path) -> bool:
    """Whether a key file holds anything but white space (read only to answer that; the text is dropped at once)."""
    try:
        return bool(Path(path).read_text(encoding="utf-8", errors="replace").strip())
    except OSError:
        return False


def _remove(path: Path) -> str | None:
    """Remove the key file as given: a symbolic link itself, never the file it points to. "file", "link" (what was
    removed) or None (nothing was there)."""
    path = Path(path)
    kind = "link" if path.is_symlink() else "file"
    try:
        path.unlink()
        return kind
    except FileNotFoundError:
        return None


LINK_NOTE = " (It was a link: the link was removed, the file it pointed to is kept.)"


# ---------------------------------------------------------------- Hugging Face

def hf_token_path(env: Mapping[str, str] | None = None) -> Path:
    """The token file huggingface_hub reads, from huggingface_hub.constants (read when asked: HF_HOME / HF_TOKEN_PATH
    are taken at its import); without the library, the same rule it follows."""
    if env is None:
        try:
            from huggingface_hub import constants

            return Path(constants.HF_TOKEN_PATH)
        except Exception:  # noqa: BLE001 - not installed: the library's own rule below
            env = os.environ
    if env.get("HF_TOKEN_PATH"):
        return Path(os.path.expandvars(os.path.expanduser(env["HF_TOKEN_PATH"])))
    home = env.get("HF_HOME") or os.path.join(env.get("XDG_CACHE_HOME") or "~/.cache", "huggingface")
    return Path(os.path.expandvars(os.path.expanduser(home))) / "token"


class HfStore:
    ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

    def __init__(self, token_path: Callable[[], Path] = hf_token_path, env: Mapping[str, str] | None = None):
        self.token_path = token_path
        self.env = os.environ if env is None else env

    def _env_name(self) -> str | None:
        return next((n for n in self.ENV if (self.env.get(n) or "").strip()), None)

    def status(self) -> dict:
        name = self._env_name()
        if name:
            return {"set": True, "from": "env", "line": f"Hugging Face token: from {name}"}
        if _has_text(self.token_path()):
            return {"set": True, "from": "saved", "line": "Hugging Face token: saved on this PC"}
        return {"set": False, "from": None, "line": "Hugging Face token: not set"}

    def save(self, value: str) -> str:
        if value.startswith("api_org"):  # (login() refuses these too)
            raise KeyRefused(400, "invalid", "That is an organization token: use your personal access token.")
        try:
            write_secret(self.token_path(), value)
        except OSError:
            raise KeyRefused(409, "save", "The Hugging Face token could not be saved on this PC.") from None
        message = "Hugging Face token saved on this PC (not checked online)."
        name = self._env_name()
        if name:
            message += f" {name} in the environment is still used instead of it."
        return message

    def clear(self) -> str:
        name = self._env_name()
        if name:
            raise KeyRefused(409, "env", f"The Hugging Face token comes from {name} in the environment; it cannot be "
                                         "removed here. Remove that variable where it is set.")
        try:
            removed = _remove(self.token_path())
        except OSError:
            raise KeyRefused(409, "save", "The saved Hugging Face token could not be removed.") from None
        if not removed:
            return "No saved Hugging Face token to remove."
        return "Saved Hugging Face token removed." + (LINK_NOTE if removed == "link" else "")


# ---------------------------------------------------------------- Civitai (webui's own actions)

class CivitaiStore:
    """webui's Civitai token actions (the classic token box's): status from modellink.civitai_token_status and
    webui.civitai_token_line, save and removal through webui.save/clear_civitai_token_action (remote False: the route
    has already checked that the browser is on this PC)."""
    SAVE_FAILED = "The token could not be saved on this PC."  # (webui.save_civitai_token_action's text)

    def __init__(self, status: Callable[[], dict], line: Callable[[], str] | None,
                 save: Callable[[str, bool], tuple], clear: Callable[[bool], tuple]):
        self._status, self._line, self._save, self._clear = status, line, save, clear

    def status(self) -> dict:
        found = self._status() or {}
        line = self._line() if self._line is not None else ""
        if not line:
            line = ("Civitai token: from CIVITAI_TOKEN" if found.get("from") == "env" else
                    "Civitai token: saved on this PC" if found.get("set") else "Civitai token: not set")
        return {"set": bool(found.get("set")), "from": found.get("from"), "line": str(line)}

    def save(self, value: str) -> str:
        try:
            ok, message = self._save(value, False)
        except Exception:  # noqa: BLE001 - its text could hold the value
            raise KeyRefused(409, "save", "The Civitai token could not be saved on this PC.") from None
        message = str(message or "")
        if not ok:
            if message == self.SAVE_FAILED:
                raise KeyRefused(409, "save", "The Civitai token could not be saved on this PC.")
            raise KeyRefused(400, "invalid", message or "That does not look like a Civitai API key.")
        if (self._status() or {}).get("from") == "env":
            message += " CIVITAI_TOKEN in the environment is still used instead of it."
        return message

    def clear(self) -> str:
        if (self._status() or {}).get("from") == "env":
            raise KeyRefused(409, "env", "The Civitai token comes from CIVITAI_TOKEN in the environment; it cannot be "
                                         "removed here. Remove that variable where it is set.")
        try:
            ok, message = self._clear(False)
        except Exception:  # noqa: BLE001
            raise KeyRefused(409, "save", "The saved Civitai token could not be removed.") from None
        if not ok:
            raise KeyRefused(409, "save", "The saved Civitai token could not be removed.")
        return str(message or "")


# ---------------------------------------------------------------- vast.ai

class VastStore:
    ENV = "VAST_API_KEY"

    def __init__(self, home: Callable[[], Path] = Path.home, env: Mapping[str, str] | None = None):
        self.home = home
        self.env = os.environ if env is None else env

    def cli_file(self) -> Path:
        """The vastai CLI's key file (`vastai set api-key` writes it)."""
        return Path(self.home()) / ".config" / "vastai" / "vast_api_key"

    def old_file(self) -> Path:
        """The CLI's old key file, still read (and copied to cli_file by the CLI when that is missing)."""
        return Path(self.home()) / ".vast_api_key"

    def _env(self) -> bool:
        return bool((self.env.get(self.ENV) or "").strip())

    def status(self) -> dict:
        if self._env():
            return {"set": True, "from": "env", "line": f"vast.ai API key: from {self.ENV}"}
        if _has_text(self.cli_file()):
            return {"set": True, "from": "saved", "line": "vast.ai API key: saved on this PC (the vastai CLI's key file)"}
        if _has_text(self.old_file()):
            return {"set": True, "from": "saved", "line": "vast.ai API key: saved on this PC (the old ~/.vast_api_key)"}
        return {"set": False, "from": None, "line": "vast.ai API key: not set"}

    def save(self, value: str) -> str:
        try:
            write_secret(self.cli_file(), value)
        except OSError:
            raise KeyRefused(409, "save", "The vast.ai API key could not be saved on this PC.") from None
        message = "vast.ai API key saved on this PC (the vastai CLI's key file; not checked online)."
        if self._env():
            message += f" {self.ENV} in the environment is still used instead of it."
        return message

    def clear(self) -> str:
        if self._env():
            raise KeyRefused(409, "env", f"The vast.ai API key comes from {self.ENV} in the environment; it cannot be "
                                         "removed here. Remove that variable where it is set.")
        try:
            removed = _remove(self.cli_file())
        except OSError:
            raise KeyRefused(409, "save", "The saved vast.ai API key could not be removed.") from None
        message = ("Saved vast.ai API key removed: the vastai CLI and the other RulZ apps no longer have it."
                   + (LINK_NOTE if removed == "link" else "") if removed else "No saved vast.ai API key to remove.")
        if _has_text(self.old_file()):
            message += (" The old key file ~/.vast_api_key still holds a key, which the vastai CLI and the RulZ apps "
                        "still use: delete that file to remove it too.")
        return message


# ---------------------------------------------------------------- SaladCloud


class SaladStore:
    """`path`: rulz_salad.key_file(). `left`: whether a machine there still needs the app (rulztrainer/salad.py)."""

    ENV = "SALAD_API_KEY"

    def __init__(self, path: Path, left: Callable[[], bool], env: Mapping[str, str] | None = None):
        self.path, self.left = path, left
        self.env = os.environ if env is None else env

    def _env(self) -> bool:
        return bool((self.env.get(self.ENV) or "").strip())

    def status(self) -> dict:
        if self._env():
            return {"set": True, "from": "env", "line": f"SaladCloud API key: from {self.ENV}"}
        if _has_text(self.path):
            return {"set": True, "from": "saved", "line": "SaladCloud API key: saved on this PC"}
        return {"set": False, "from": None, "line": "SaladCloud API key: not set"}

    def save(self, value: str) -> str:
        try:
            write_secret(self.path, value)
        except OSError:
            raise KeyRefused(409, "save", "The SaladCloud API key could not be saved on this PC.") from None
        message = "SaladCloud API key saved on this PC (not checked online)."
        if self._env():
            message += f" {self.ENV} in the environment is still used instead of it."
        return message

    def clear(self) -> str:
        if self._env():
            raise KeyRefused(409, "env", f"The SaladCloud API key comes from {self.ENV} in the environment; it cannot be "
                                         "removed here. Remove that variable where it is set.")
        if self.left():
            raise KeyRefused(409, "open", "A machine at SaladCloud may still run, and without this key the app could not "
                                          "stop it. Stop it first. (Another key can be saved over this one.)")
        try:
            removed = _remove(self.path)
        except OSError:
            raise KeyRefused(409, "save", "The saved SaladCloud API key could not be removed.") from None
        if not removed:
            return "No saved SaladCloud API key to remove."
        return "Saved SaladCloud API key removed." + (LINK_NOTE if removed == "link" else "")


def real_stores(civitai_status: Callable[[], dict], civitai_line: Callable[[], str] | None,
                civitai_save: Callable[[str, bool], tuple], civitai_clear: Callable[[bool], tuple]) -> dict[str, Any]:
    """The stores webui.new_ui_hooks hands over: the real home, the real environment, huggingface_hub's token path."""
    return {"hf": HfStore(), "civitai": CivitaiStore(civitai_status, civitai_line, civitai_save, civitai_clear),
            "vast": VastStore()}
