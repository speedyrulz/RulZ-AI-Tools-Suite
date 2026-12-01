"""Discover custom node packs and select the files safe to transfer."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

LIMIT = 400 * 1024 * 1024
_KEY = re.compile(r'''(?<![\w.-])["']?([A-Za-z_][\w.-]*)["']?\s*[:=]\s*(?:"([^"\n]*)"|'([^'\n]*)'|([^,}\]\n]*))''')
_EXT = {'.yaml', '.yml', '.json', '.toml', '.ini', '.cfg', '.conf', '.env'}


def _safe_rel(value):
    p = PurePosixPath(value.replace('\\', '/'))
    return bool(value) and not any(ord(c) < 32 for c in value) and not p.is_absolute() and not re.match(r'^[A-Za-z]:', value) and '..' not in p.parts


def _secret(path, rel):
    name = Path(rel).name.lower()
    patterns = ('.env', '.env.*', '*.pem', '*.key', '*.p12', '*.pfx', 'id_rsa*', 'id_ed25519*',
                '*credentials*.json', '*secret*.json', '*secret*.yaml', '*secret*.yml', '*secret*.toml')
    if any(fnmatch.fnmatchcase(name, p) for p in patterns):
        return True
    if 'example' in name or path.suffix.lower() not in _EXT or path.stat().st_size > 1024 * 1024:
        return False
    try:
        text = path.read_text(encoding='utf-8-sig', errors='replace')
        if path.suffix.lower() == '.json':
            try:
                def contains(value):
                    if isinstance(value, dict):
                        return any((isinstance(v, str) and _secret_key(k) and _secret_value(v)) or contains(v)
                                   for k, v in value.items())
                    return isinstance(value, list) and any(contains(v) for v in value)
                return contains(json.loads(text))
            except ValueError:
                pass
        for line in text.splitlines():
            for match in _KEY.finditer(line):
                value = next((v for v in match.groups()[1:] if v is not None), '')
                if _secret_key(match.group(1)) and _secret_value(value):
                    return True
    except OSError:
        pass
    return False


_SECRET_LAST = {'key', 'apikey', 'token', 'secret', 'password', 'passwd'}
_SECRET_ANY = {'api', 'apikey', 'access', 'auth', 'secret', 'token', 'password', 'passwd', 'client', 'private', 'bearer'}


def _secret_key(name):
    """A key that names a credential: its last word is key/token/secret/password (``hf_token``, ``openai_api_key``),
    not a setting that merely mentions one (``max_tokens``, ``token_limit``, ``vae_key``)."""
    parts = [p for p in re.split(r'[_\-\s]+|(?<=[a-z])(?=[A-Z])', name) if p]
    parts = [p.lower() for p in parts]
    if not parts or parts[-1] not in _SECRET_LAST:
        return False
    if len(parts) == 1:  # a bare "key" is a widget name in example workflows, not a credential
        return parts[0] != 'key'
    return parts[-1] != 'key' or any(p in _SECRET_ANY for p in parts[:-1])


def _secret_value(value):
    """A value that could be a real credential: text of 8+ characters, not a number, boolean or placeholder."""
    v = value.strip()
    low = v.lower()
    if len(v) < 8 or low in ('null', 'none', 'true', 'false'):
        return False
    if re.fullmatch(r'[-+]?\d+(\.\d+)?([eE][-+]?\d+)?', v):
        return False
    return not low.startswith(('your', '<', '${', 'xxx', 'changeme', 'sk-...', 'replace', 'insert', 'example'))


def pack_files(path):
    """Return (method, relative files, problem); file contents are never included in problems."""
    path = Path(path).absolute()
    name = path.stem if path.is_file() else path.name
    if path.is_file():
        method, candidates, root = 'file', [path.name], path.parent
    elif path.is_dir():
        root = path
        env = os.environ.copy()
        for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_CEILING_DIRECTORIES'):
            env.pop(key, None)
        try:
            result = subprocess.run(['git', '-C', str(path), 'rev-parse', '--show-toplevel'], capture_output=True, text=True, encoding='utf-8', check=False, env=env)
        except OSError:
            result = None
        if result is not None and result.returncode == 0 and Path(result.stdout.strip()).resolve() == path.resolve():
            method = 'git'
            try:
                result = subprocess.run(['git', '-C', str(path), 'ls-files', '-z'], capture_output=True, text=True, encoding='utf-8', check=False, env=env)
            except OSError:
                if (path / '.tracking').is_file():
                    method = 'tracking'
                    candidates = [s.strip() for s in (path / '.tracking').read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.strip().startswith('#')]
                else:
                    return None, [], f'{name} has no file list (not a git repository and no .tracking file), so it is not sent.'
                result = None
            if result is not None and result.returncode:
                return None, [], f'{name} could not list its tracked files.'
            if result is not None:
                candidates = [s for s in result.stdout.split('\0') if s]
        elif (path / '.tracking').is_file():
            method = 'tracking'
            candidates = [s.strip() for s in (path / '.tracking').read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.strip().startswith('#')]
        else:
            return None, [], f'{name} has no file list (not a git repository and no .tracking file), so it is not sent.'
    else:
        return None, [], f'{name} does not exist.'
    files = []
    for rel in sorted(set(candidates)):
        if not _safe_rel(rel):
            return method, [], f'{name} has an unsafe file path: {rel}'
        parts = PurePosixPath(rel.replace('\\', '/')).parts
        if '.git' in parts or '__pycache__' in parts or rel.lower().endswith('.pyc'):
            continue
        source = root.joinpath(*parts)
        if not source.is_file() or not source.resolve().is_relative_to(root.resolve()):
            continue
        files.append('/'.join(parts))
    for rel in files:
        if _secret(root / rel, rel):
            return method, files, f'{name} contains a possible secret in {rel}.'
    size = sum((root / rel).stat().st_size for rel in files)
    if size > LIMIT:
        return method, files, f'{name} is {size / 1024 / 1024:.1f} MB, over the 400 MB a pack may have.'
    return method, files, None


def make_archive(path, method, files, dest_file):
    path = Path(path).absolute()
    root = path.parent if method == 'file' else path
    with tarfile.open(dest_file, 'w:gz') as tar:
        for rel in sorted(files):
            if not _safe_rel(rel):
                raise ValueError('unsafe archive member')
            source = root / rel
            if not source.is_file() or not Path(os.path.realpath(source)).is_relative_to(root.resolve()):
                raise ValueError(f'pack file changed: {rel}')
            with source.open('rb') as stream:
                if not Path(os.path.realpath(source)).is_relative_to(root.resolve()):
                    raise ValueError(f'pack file changed: {rel}')
                info = tar.gettarinfo(fileobj=stream, arcname=rel)
                if not info.isfile():
                    raise ValueError(f'not a regular file: {rel}')
                tar.addfile(info, stream)


def discover(root, workflow, mappings):
    if not isinstance(workflow, dict) or any(not isinstance(n, dict) or not isinstance(n.get('class_type'), str) or not isinstance(n.get('inputs'), dict) for n in workflow.values()):
        raise ValueError('workflow must be an API-format workflow')
    classes = sorted({n['class_type'] for n in workflow.values()})
    grouped, missing, builtin = {}, [], 0
    for cls in classes:
        node = mappings.get(cls)
        if node is None:
            missing.append(cls)
            continue
        module = getattr(node, 'RELATIVE_PYTHON_MODULE', '') or ''
        if not module.startswith('custom_nodes.') or not module[len('custom_nodes.'):]:
            builtin += 1
            continue
        name = module[len('custom_nodes.'):]
        grouped.setdefault(name, []).append(cls)
    result = []
    for name, node_classes in sorted(grouped.items()):
        path = Path(root).resolve() / 'custom_nodes' / name
        file_path = path.parent / (name + '.py')
        if not path.is_dir() and file_path.is_file():
            path = file_path
        method, files, problem = pack_files(path)
        base = path.parent if method == 'file' else path
        result.append(dict(name=name, path=str(path), method=method, files=len(files),
                           bytes=sum((base / f).stat().st_size for f in files), classes=node_classes, problem=problem))
    return dict(schema='mqo/1', kind='node-packs', packs=result, missing=missing, builtin=builtin)


def read_workflow(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'cannot read workflow: {exc}') from exc
