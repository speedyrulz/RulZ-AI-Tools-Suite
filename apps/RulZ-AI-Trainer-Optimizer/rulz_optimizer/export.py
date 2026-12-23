"""Build and atomically write trainer configuration files."""
import os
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


def load_trainer_config(path: Path) -> dict:
    try:
        value = load_yaml(Path(path).read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, yaml.YAMLError, UnicodeError):
        return {}
