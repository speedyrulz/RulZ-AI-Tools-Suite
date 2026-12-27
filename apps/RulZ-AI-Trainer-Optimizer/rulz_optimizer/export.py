"""Build and atomically write trainer configuration files."""
import os
import re
import sys
from pathlib import Path
import tempfile
import yaml
from .knowledge import load_yaml
from .recommend import Recommendation, coerce, kept_settings
from .trainer_keys import KEYS


def build_config(rec: Recommendation, job_name: str, base_config: dict | None = None, extra: dict | None = None) -> dict:
    cfg = rec.config()
    # what the recommendation itself says for a kept setting is the base config's value already, unless it was made
    # without this base config
    recipe = {k: c.value for k, c in rec.choices.items() if c.origin != 'base_config'}
    cfg.update(kept_settings(base_config or {}, rec.model_id, recipe)[0])
    cfg.update({k: v for k, v in (extra or {}).items() if k in KEYS})
    cfg['job_name'] = job_name
    return {k: coerce(k, v) for k, v in cfg.items()}


def to_yaml(cfg: dict, header: str) -> str:
    comments = ''.join('# ' + line.lstrip('# ').rstrip() + '\n' for line in header.splitlines())
    return comments + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)


def _publish_new(temp: str, path: Path) -> None:
    """Move the finished temp file to path without replacing a file that appeared after the early exists() check."""
    message = f'{path} already exists; it was not replaced.'
    try:
        os.link(temp, path)  # fails with FileExistsError atomically; the caller removes temp afterwards
        return
    except FileExistsError:
        raise FileExistsError(message) from None
    except OSError:
        pass  # hard links are not supported here (some network shares, FAT)
    if sys.platform.startswith('win'):
        try:
            os.rename(temp, path)  # on Windows rename refuses an existing target
        except FileExistsError:
            raise FileExistsError(message) from None
    else:
        _publish_new_posix(temp, path, message)


def _publish_new_posix(temp: str, path: Path, message: str) -> None:
    """Reserve the name atomically (O_EXCL), then replace only our own empty placeholder with the finished file."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    except FileExistsError:
        raise FileExistsError(message) from None
    try:
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def write(cfg: dict, path: Path, header: str, overwrite: bool = True) -> Path:
    """Write the config atomically. With overwrite=False an existing file is never replaced: FileExistsError (the
    default job name repeats, and the default folder is the trainer's own configs folder, where a hand-made
    <job>.yaml may already be)."""
    path = Path(path)
    if not overwrite and path.exists():
        raise FileExistsError(f'{path} already exists; it was not replaced.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent,
                                         delete=False, suffix='.tmp') as handle:
            temp = handle.name
            handle.write(to_yaml(cfg, header))
        if overwrite:
            os.replace(temp, path)
        else:
            _publish_new(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)
    return path


# A line at the left edge that is no setting, list item or comment: a config not laid out as the trainer writes it.
_OTHER_LAYOUT = re.compile(r'^(?![A-Za-z_]\w*:(?:\s|$)|[ #\n]|- )', re.M)


def _load_only(text: str, keys: tuple[str, ...]) -> dict | None:
    """These settings of a config.yaml, without parsing the others; None when that cannot be done safely."""
    text = text.rstrip('\n') + '\n'
    if _OTHER_LAYOUT.search(text[:-1]):
        return None
    # a setting and what belongs to it: the lines after it that are indented, list items, comments or empty
    blocks = re.finditer(r'^(?:%s):.*\n(?:(?:[ #]|- ).*\n|\n)*' % '|'.join(map(re.escape, keys)), text, re.M)
    try:
        value = load_yaml(''.join(block.group() for block in blocks))
    except yaml.YAMLError:  # a reference to a value of another setting, for one
        return None
    return value if isinstance(value, dict) else None


def load_trainer_config(path: Path, only: tuple[str, ...] = ()) -> dict:
    """The settings of a config.yaml, {} when it cannot be read. only: the settings the caller uses, the others may be
    left out. The trainer writes all of its 460 into every run, and parsing them is most of the time a read takes."""
    try:
        text = Path(path).read_text(encoding='utf-8')
        value = _load_only(text, only) if only else None
        if value is None:
            value = load_yaml(text)
        return value if isinstance(value, dict) else {}
    except (OSError, yaml.YAMLError, UnicodeError):
        return {}
