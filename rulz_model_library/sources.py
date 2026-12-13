"""Finding the default folders to list: ComfyUI in WSL, RulZ AI Trainer output, LLM Suite models, HF caches."""
from __future__ import annotations

import json
import logging
import ntpath
import os
import posixpath
from pathlib import Path

from . import wsl
from .config import Root, Settings, WorkflowFolder

log = logging.getLogger(__name__)

FORBIDDEN = ('c:\\ai\\comfyui',)  # an install nobody wants scanned or touched
DISCOVERY_IDLE = 30.0  # a discovery run (find-comfyui, find-hf-cache) that prints nothing this long is killed


def _forbidden(path: str) -> bool:
    norm = os.path.normpath(path).lower().rstrip('\\/')
    return any(norm == f or norm.startswith(f + '\\') or norm.startswith(f + os.sep) for f in FORBIDDEN)


def _appdata() -> Path | None:
    env = os.environ.get('APPDATA')
    return Path(env) if env else None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def agent_lines(distro: str, args: list[str], cancel=None) -> list[dict]:
    """All lines one agent command printed (errors included). A run that goes silent for DISCOVERY_IDLE seconds, or
    that `cancel` stops, is killed."""
    out: list[dict] = []
    wsl.run_agent(distro, args, out.append, cancel, idle_timeout=DISCOVERY_IDLE)
    return out


def pick_distro(settings: Settings, cancel=None) -> str:
    """settings.wsl_distro, else the distro that holds a ComfyUI folder, else the default one ('' = no WSL).
    When `cancel` is set the search stops and gives ''."""
    if settings.wsl_distro:
        return settings.wsl_distro
    # cancellable, and a wsl.exe that does not answer raises wsl.WslTimeout ("WSL did not answer"), not []
    names = wsl.distros(cancel, raise_timeout=True)
    for name in names:
        if cancel is not None and cancel.is_set():
            return ''
        try:
            if any(line.get('type') == 'comfyui' for line in agent_lines(name, ['find-comfyui'], cancel)):
                return name
        except Exception:  # one broken distro must not hide the others
            log.exception('looking for ComfyUI in %s failed', name)
    if cancel is not None and cancel.is_set():
        return ''
    return names[0] if names else ''


def _wsl_roots(settings: Settings, cancel=None) -> list[Root]:
    try:
        distro = pick_distro(settings, cancel)
    except wsl.WslTimeout:
        log.warning('WSL did not answer: WSL folders not detected')
        return []
    if not distro or (cancel is not None and cancel.is_set()):
        return []
    roots: list[Root] = []
    comfy = [line['path'] for line in agent_lines(distro, ['find-comfyui'], cancel)
             if line.get('type') == 'comfyui']
    for i, base in enumerate(comfy):
        models = base.rstrip('/') + '/models'
        roots.append(Root(id='wsl-comfyui' if i == 0 else 'wsl-comfyui-%d' % (i + 1),
                          label='ComfyUI models (WSL)' if i == 0 else 'ComfyUI models %d (WSL)' % (i + 1),
                          side='wsl', path=models, kind='comfyui'))
    if cancel is not None and cancel.is_set():
        return []
    hf = [line['path'] for line in agent_lines(distro, ['find-hf-cache'], cancel) if line.get('type') == 'hf_cache']
    for i, path in enumerate(hf):
        roots.append(Root(id='wsl-hf-cache' if i == 0 else 'wsl-hf-cache-%d' % (i + 1),
                          label='Hugging Face cache (WSL)' if i == 0 else 'Hugging Face cache %d (WSL)' % (i + 1),
                          side='wsl', path=path, kind='hf_cache'))
    return roots


def _trainer_root() -> Root | None:
    appdata = _appdata()
    if not appdata:
        return None
    data = _read_json(appdata / 'RulZ AI Tools Suite' / 'installed.json')
    entry = data.get('rulz-trainer') if isinstance(data, dict) else None
    folder = entry.get('dir') if isinstance(entry, dict) else None
    if not isinstance(folder, str) or not folder:
        return None
    out = Path(folder) / 'output'
    if out.is_dir():
        return Root(id='win-trainer', label='RulZ AI Trainer output', side='win', path=str(out), kind='trainer')
    return None


def _llm_root() -> Root | None:
    appdata = _appdata()
    models = 'C:\\LLM'
    if appdata:
        data = _read_json(appdata / 'RulZ LLM Suite' / 'settings.json')
        if isinstance(data, dict) and isinstance(data.get('modelsDir'), str) and data['modelsDir'].strip():
            models = data['modelsDir'].strip()
    if os.path.isdir(models):
        return Root(id='win-llm', label='LLM Suite models', side='win', path=models, kind='llm')
    return None


def _win_hf_roots() -> list[Root]:
    candidates = []
    for var in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.environ.get(var):
            candidates.append(os.environ[var])
    if os.environ.get('HF_HOME'):
        candidates.append(os.path.join(os.environ['HF_HOME'], 'hub'))
    candidates.append(str(Path.home() / '.cache' / 'huggingface' / 'hub'))
    roots: list[Root] = []
    seen = set()
    for c in candidates:
        if not os.path.isdir(c):
            continue
        real = os.path.normcase(os.path.realpath(c))
        if real in seen:
            continue
        seen.add(real)
        n = len(roots)
        roots.append(Root(id='win-hf-cache' if n == 0 else 'win-hf-cache-%d' % (n + 1),
                          label='Hugging Face cache (Windows)' if n == 0
                          else 'Hugging Face cache %d (Windows)' % (n + 1),
                          side='win', path=c, kind='hf_cache'))
    return roots


def detect_roots(settings: Settings, wsl: bool = True, cancel=None) -> list[Root]:
    """Every default folder that exists (wsl=False: Windows folders only). One source failing does not stop the
    others. A set `cancel` (the app is closing) stops the WSL discovery runs."""
    roots: list[Root] = []
    wsl_source = (lambda: _wsl_roots(settings, cancel)) if wsl else (lambda: [])
    for source in (wsl_source, lambda: [_trainer_root()], lambda: [_llm_root()], _win_hf_roots):
        try:
            for r in source():
                if r is not None and not (r.side == 'win' and _forbidden(r.path)):
                    roots.append(r)
        except Exception:
            log.exception('a folder source failed')
    return roots


# ------------------------------------------------------------------ workflow folders (0.7.0)

WORKFLOW_SUBFOLDERS = (('workflows', 'workflows'), ('subgraphs', 'subgraphs'))


def _comfy_base(root: Root) -> str:
    """The ComfyUI folder above a detected models folder ('' when the folder is not called models)."""
    if root.side == 'wsl':
        path = root.path.rstrip('/')
        return posixpath.dirname(path) if posixpath.basename(path).lower() == 'models' else ''
    path = root.path.rstrip('\\/')
    return ntpath.dirname(path) if ntpath.basename(path).lower() == 'models' else ''


def detect_workflow_folders(roots, distro: str = '') -> list[WorkflowFolder]:
    """For each ComfyUI folder in `roots` (kind comfyui): the user/<name>/workflows and user/<name>/subgraphs folders
    that exist. Nothing else is looked at (no drive search). A WSL folder is looked at through its \\\\wsl.localhost
    path, so `distro` is needed for those. Ids are placeholders: the Library gives the real ones when it adds them."""
    found: list[WorkflowFolder] = []
    for root in roots:
        if root.kind != 'comfyui':
            continue
        base = _comfy_base(root)
        if not base:
            continue
        if root.side == 'wsl':
            if not distro:
                continue
            user_dir = wsl.unc_path(distro, base.rstrip('/') + '/user')
        else:
            if _forbidden(base):
                continue
            user_dir = os.path.join(base, 'user')
        try:
            names = sorted(n for n in os.listdir(user_dir) if os.path.isdir(os.path.join(user_dir, n)))
        except OSError:
            continue
        where = 'WSL' if root.side == 'wsl' else 'Windows'
        for name in names:
            for sub, word in WORKFLOW_SUBFOLDERS:
                local = os.path.join(user_dir, name, sub)
                if not os.path.isdir(local):
                    continue
                path = base.rstrip('/') + '/user/%s/%s' % (name, sub) if root.side == 'wsl' \
                    else os.path.join(base, 'user', name, sub)
                label = 'ComfyUI %s (%s)' % (word, where) if name == 'default' \
                    else 'ComfyUI %s, %s (%s)' % (word, name, where)
                found.append(WorkflowFolder(id='wf-found-%d' % (len(found) + 1), label=label, side=root.side,
                                            path=path))
    return found
