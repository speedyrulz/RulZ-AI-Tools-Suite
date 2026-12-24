"""ComfyUI workflow files: which models they name, and which of your model files those names point at.

Standard library only and Python 3.8 compatible: wsl_agent.py imports this file and runs inside WSL, where the distro's
own python3 may be old. Nothing here writes to disk, and nothing here sends a request: the links it builds are only
shown to the user.

Three parts:
  * reading: parse(data, name) turns one workflow file (UI JSON, API JSON, or a ComfyUI picture) into a list of refs
    (the model names it uses), scan_folder() lists a folder's *.json files and parses the changed ones;
  * matching: RecordIndex finds the model files a ref points at, used_by_map() works out the "Used by" list of every
    model file, check_refs() answers "which of this workflow's models do I have", unmet_refs() lists what all the
    workflows name and ComfyUI cannot load;
  * links: missing_links() builds the search links shown for a model that is missing.
"""
from __future__ import annotations

import json
import os
import re
import stat
import struct
import zlib
from urllib.parse import quote

try:  # the app imports this as a module of the package, the WSL agent as a plain module next to headers.py
    from . import headers as _headers
except ImportError:  # pragma: no cover - the agent
    import headers as _headers  # type: ignore

MAX_BYTES = 32 * 1024 * 1024  # a larger file is not read
PARSER_VERSION = 2  # raise it when parse() finds more: stored files are then read once more
UNREADABLE = 'The file could not be read'  # the error of a file that could not be opened starts so: it is tried again
NOT_A_WORKFLOW = 'This is not a ComfyUI workflow.'  # the error of other JSON: it names no model, nothing is lost
MAX_REFS = 2000  # at most this many refs of one file
MAX_FILES = 10000  # at most this many *.json files of one folder
MODEL_EXTENSIONS = ('.safetensors', '.sft', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx')
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
MTIME_TOLERANCE = 0.002  # the same rule as index.same_stat (the agent cannot import the index)

# ComfyUI's model folders that FOLDER_KINDS does not list, so a file under them still matches a name
EXTRA_MODEL_DIRS = ('style_models', 'gligen', 'hypernetworks', 'photomaker', 'ipadapter', 'instantid', 'pulid',
                    'insightface', 'sams', 'ultralytics', 'model_patches', 'audio_encoders', 'latent_upscale_models',
                    'vae_approx', 'diffusers', 'configs')
MODEL_DIRS = frozenset(set(_headers.FOLDER_KINDS) | set(EXTRA_MODEL_DIRS))
ALSO_READ = {'controlnet': 't2i_adapter'}  # model folder -> a second one ComfyUI reads for it

# node type -> model folder, used only as a hint
NODE_DIRS = {
    'CheckpointLoaderSimple': 'checkpoints', 'CheckpointLoader': 'checkpoints',
    'ImageOnlyCheckpointLoader': 'checkpoints',
    'LoraLoader': 'loras', 'LoraLoaderModelOnly': 'loras',
    'VAELoader': 'vae',
    'CLIPLoader': 'text_encoders', 'DualCLIPLoader': 'text_encoders', 'TripleCLIPLoader': 'text_encoders',
    'UNETLoader': 'diffusion_models',
    'ControlNetLoader': 'controlnet',
    'UpscaleModelLoader': 'upscale_models',
    'CLIPVisionLoader': 'clip_vision',
    'StyleModelLoader': 'style_models',
}

LINK_HOSTS = ('huggingface.co', 'civitai.com', 'github.com')
# The start of an address on one of them, as plain text: a parser and a browser can disagree about the host (a browser
# reads https://evil.example\@huggingface.co/x as evil.example), so nothing but the host may stand there.
LINK_START = re.compile(r'https://((?:[a-z0-9-]+\.)*(?:%s))(?::443)?(?=[/?#]|\Z)' % '|'.join(map(re.escape, LINK_HOSTS)),
                        re.IGNORECASE | re.ASCII)
LINK_REFUSED = re.compile(r'[\x00-\x1f\x7f\\]')  # browsers drop or rewrite these


# ------------------------------------------------------------------ reading one file

def _is_model_name(text) -> bool:
    return isinstance(text, str) and text.lower().endswith(MODEL_EXTENSIONS)


def _norm(name: str) -> str:
    return name.replace('\\', '/')


class _Refs:
    """The refs of one file, with the duplicates folded together (same name and directory: listed once) and the cap
    on their number. Lookups are by a dict, so a file with very many names costs time in step with its size."""

    def __init__(self) -> None:
        self.items = []  # type: list
        self.full = False
        self._seen = {}  # type: dict

    def add(self, name, node, directory, url) -> None:
        if self.full or not isinstance(name, str) or not name.strip():
            return
        directory = directory if isinstance(directory, str) else ''
        url = url if isinstance(url, str) else ''
        node = node if isinstance(node, str) else ''
        key = (_norm(name), directory)
        r = self._seen.get(key)
        if r is not None:
            r['url'] = r['url'] or url
            r['node'] = r['node'] or node
            return
        if len(self.items) >= MAX_REFS:
            self.full = True
            return
        r = {'name': name, 'node': node, 'directory': directory, 'url': url}
        self._seen[key] = r
        self.items.append(r)


def _model_names(value):
    """Every model name in a node's widget values (a list or a dict), in document order: its strings, and the string
    values of the dicts in it at any depth (rgthree's Power Lora Loader stores {'on': true, 'lora': 'x.safetensors',
    ...}). A plain list of strings inside it is a widget's list of choices, not a choice. No recursion."""
    stack = [(value, True)]
    while stack:
        v, strings = stack.pop()
        if isinstance(v, dict):
            stack.extend((x, True) for x in reversed(list(v.values())))
        elif isinstance(v, list):
            stack.extend((x, v is value) for x in reversed(v))
        elif strings and _is_model_name(v):
            yield v


def _ui_refs(obj: dict, refs: _Refs) -> None:
    groups = [obj.get('nodes')]
    defs = obj.get('definitions')
    subs = defs.get('subgraphs') if isinstance(defs, dict) else None
    if isinstance(subs, list):
        for sub in subs:
            if isinstance(sub, dict):
                groups.append(sub.get('nodes'))
    for nodes in groups:
        if not isinstance(nodes, list):
            continue
        for node in nodes:
            if refs.full:
                return
            if not isinstance(node, dict):
                continue
            ntype = node.get('type')
            ntype = ntype if isinstance(ntype, str) else ''
            hint = NODE_DIRS.get(ntype, '')
            values = node.get('widgets_values')
            if isinstance(values, (dict, list)):
                for v in _model_names(values):
                    if refs.full:
                        return
                    refs.add(v, ntype, hint, '')
            props = node.get('properties')
            models = props.get('models') if isinstance(props, dict) else None
            if isinstance(models, list):
                for m in models:
                    if refs.full:
                        return
                    if isinstance(m, dict) and isinstance(m.get('name'), str):
                        refs.add(m['name'], ntype, m.get('directory'), m.get('url'))


def _is_api(obj) -> bool:
    return isinstance(obj, dict) and any(isinstance(v, dict) and 'class_type' in v for v in obj.values())


def _api_refs(obj: dict, refs: _Refs) -> None:
    for node in obj.values():
        if refs.full:
            return
        if not isinstance(node, dict):
            continue
        ctype = node.get('class_type')
        ctype = ctype if isinstance(ctype, str) else ''
        inputs = node.get('inputs')
        if not isinstance(inputs, dict):
            continue
        for v in _model_names(inputs):
            if refs.full:
                return
            refs.add(v, ctype, NODE_DIRS.get(ctype, ''), '')


def _decode_text(raw: bytes) -> str:
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('latin-1')


def _inflate(raw: bytes):
    """zlib data to bytes, at most MAX_BYTES of it; None when it is damaged or larger."""
    try:
        d = zlib.decompressobj()
        out = d.decompress(raw, MAX_BYTES + 1)
    except zlib.error:
        return None
    return out if len(out) <= MAX_BYTES else None


def _png_texts(data: bytes) -> dict:
    """{'workflow': text, 'prompt': text} from the tEXt, iTXt and zTXt chunks of a PNG, up to IEND."""
    found = {}  # type: dict
    pos, n = len(PNG_SIGNATURE), len(data)
    while pos + 8 <= n and len(found) < 2:
        length, ctype = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if len(body) < length:
            break  # cut off
        pos += 12 + length
        if ctype == b'IEND':
            break
        if ctype not in (b'tEXt', b'iTXt', b'zTXt'):
            continue
        keyword, sep, rest = body.partition(b'\x00')
        if not sep:
            continue
        key = keyword.decode('latin-1')
        if key not in ('workflow', 'prompt') or key in found:
            continue
        if ctype == b'tEXt':
            raw = rest
        elif ctype == b'zTXt':
            raw = _inflate(rest[1:]) if rest[:1] == b'\x00' else None
        else:  # iTXt: flag, method, language tag, translated keyword, text
            if len(rest) < 2:
                continue
            flag, rest = rest[0:1], rest[2:]
            parts = rest.split(b'\x00', 2)
            if len(parts) < 3:
                continue
            raw = _inflate(parts[2]) if flag == b'\x01' else parts[2]
        if raw is not None:
            found[key] = _decode_text(raw)
    return found


def _loads(text: str):
    """(object, '') or (None, why)."""
    try:
        return json.loads(text), ''
    except RecursionError:
        return None, 'The JSON is nested too deeply to read.'
    except ValueError as e:  # also a text that is not JSON at all
        return None, 'The file is damaged or is not JSON (%s).' % str(e)[:120]
    except MemoryError:
        return None, 'The file is too large to read.'


def parse(data: bytes, name: str = '') -> dict:
    """{'kind': 'ui' | 'api' | 'png' | 'unknown', 'refs': [{'name', 'node', 'directory', 'url'}], 'error': str}.
    Never raises."""
    out = {'kind': 'unknown', 'refs': [], 'error': ''}
    try:
        if not isinstance(data, (bytes, bytearray)):
            out['error'] = 'The file could not be read.'
            return out
        if len(data) > MAX_BYTES:
            out['error'] = 'The file is larger than %d MB, so it was not read.' % (MAX_BYTES // (1024 * 1024))
            return out
        data = bytes(data)
        is_png = data.startswith(PNG_SIGNATURE)
        if is_png:
            out['kind'] = 'png'
            texts = _png_texts(data)
            text = texts.get('workflow')
            if text is None:
                text = texts.get('prompt')
            if text is None:
                out['error'] = 'This picture has no ComfyUI workflow in it.'
                return out
        else:
            try:
                text = data.decode('utf-8-sig')
            except UnicodeDecodeError:
                out['error'] = 'The file is damaged or is not JSON (it is not UTF-8 text).'
                return out
        obj, why = _loads(text)
        if why:
            out['error'] = why
            return out
        refs = _Refs()
        if isinstance(obj, dict) and isinstance(obj.get('nodes'), list):
            kind = 'ui'
            _ui_refs(obj, refs)
        else:
            if isinstance(obj, dict) and not _is_api(obj) and _is_api(obj.get('prompt')):
                obj = obj['prompt']
            if _is_api(obj):
                kind = 'api'
                _api_refs(obj, refs)
            else:
                kind = 'unknown'
                out['error'] = NOT_A_WORKFLOW
        if not is_png:
            out['kind'] = kind
        elif kind == 'unknown':
            out['error'] = 'This picture has no ComfyUI workflow in it.'
        out['refs'] = refs.items
        if refs.full and not out['error']:
            out['error'] = 'Only the first %d model names are listed.' % MAX_REFS
    except Exception as e:  # never raises, whatever the file holds
        out = {'kind': 'unknown', 'refs': [], 'error': 'The file could not be read (%s).' % str(e)[:120]}
    return out


# ------------------------------------------------------------------ listing and scanning a folder

def _is_link(path: str) -> bool:
    """A symbolic link, or on Windows any reparse point (a junction too). Not readable counts as a link."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, 'st_file_attributes', 0) & 0x400)


def same_stat(size_a, mtime_a, size_b, mtime_b) -> bool:
    if size_a is None or size_b is None or mtime_a is None or mtime_b is None:
        return False
    return int(size_a) == int(size_b) and abs(float(mtime_a) - float(mtime_b)) < MTIME_TOLERANCE


def _list_json(folder: str, on_error, cancel=None):
    """(files, complete): the *.json files below `folder` as (path, size, mtime), links not followed, at most
    MAX_FILES. `complete` is False when the walk did not see everything (an error, the limit, a cancel)."""
    files = []  # type: list
    state = {'complete': True}

    def onerror(e: OSError) -> None:
        state['complete'] = False
        on_error(getattr(e, 'filename', None) or folder, str(e))

    if not os.path.isdir(folder):
        on_error(folder, 'folder not found')
        return files, False
    for dirpath, dirnames, filenames in os.walk(folder, onerror=onerror):
        if cancel is not None and cancel.is_set():
            return files, False
        dirnames[:] = sorted(d for d in dirnames if not _is_link(os.path.join(dirpath, d)))
        for fname in sorted(filenames):
            if not fname.lower().endswith('.json'):
                continue
            path = os.path.join(dirpath, fname)
            try:
                st = os.lstat(path)
            except OSError as e:
                state['complete'] = False
                on_error(path, str(e))
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or (
                    getattr(st, 'st_file_attributes', 0) & 0x400):
                continue
            if len(files) >= MAX_FILES:
                state['complete'] = False
                on_error(folder, 'more than %d workflow files: the rest are not read' % MAX_FILES)
                return files, False
            files.append((path, st.st_size, st.st_mtime))
    return files, state['complete']


def read_workflow(path: str, size: int) -> dict:
    """parse() of one file on disk: {'kind', 'refs', 'error'}. A file over the size limit is not read."""
    if size > MAX_BYTES:
        return {'kind': 'unknown', 'refs': [],
                'error': 'The file is larger than %d MB, so it was not read.' % (MAX_BYTES // (1024 * 1024))}
    try:
        with open(path, 'rb') as f:
            data = f.read(MAX_BYTES + 1)
    except OSError as e:
        return {'kind': 'unknown', 'refs': [], 'error': UNREADABLE + ' (%s).' % str(e)[:120]}
    return parse(data, os.path.basename(path))


def scan_folder(folder: str, known, on_row, on_same, on_error, cancel=None) -> tuple:
    """Walk one folder. `known`: {path: (size, mtime)} of the files already stored. For each file: on_same(path, size,
    mtime) when its size and mtime are the stored ones, else on_row({'path', 'size', 'mtime', 'kind', 'refs',
    'error'}) after parsing it (the error starts with UNREADABLE when the file could not be opened). Returns (files seen,
    complete)."""
    files, complete = _list_json(folder, on_error, cancel)
    count = 0
    for path, size, mtime in files:
        if cancel is not None and cancel.is_set():
            return count, False
        count += 1
        old = known.get(path) if known else None
        if old is not None and same_stat(size, mtime, old[0], old[1]):
            on_same(path, size, mtime)
            continue
        res = read_workflow(path, size)
        on_row({'path': path, 'size': size, 'mtime': mtime, 'kind': res['kind'], 'refs': res['refs'],
                'error': res['error']})
    return count, complete


# ------------------------------------------------------------------ matching names to model files

def clean_name(name: str) -> str:
    """A ref's name for comparing: "\\" -> "/", no leading "./" or "/"."""
    s = _norm(name or '')
    while s.startswith('./') or s.startswith('/'):
        s = s[2:] if s.startswith('./') else s[1:]
    return s


def _same_dir(wanted: str, folder: str, ci: bool) -> bool:
    """Is the model-type folder `folder` the hint `wanted`, or one that FOLDER_KINDS maps to the same kind?"""
    wanted = _norm(wanted or '').strip('/')
    if not wanted:
        return True
    if ci:
        wanted, folder = wanted.lower(), folder.lower()
    if wanted == folder:
        return True
    kinds = _headers.FOLDER_KINDS
    return wanted in kinds and kinds.get(wanted) == kinds.get(folder)


def utf8_text(text: str) -> str:
    """text with every character UTF-8 cannot hold (a lone surrogate, from JSON or a file name) as '?'."""
    return text.encode('utf-8', 'replace').decode('utf-8')


def workflow_title(name: str) -> str:
    """The file name without .json."""
    return name[:-5] if name.lower().endswith('.json') else name


class RecordIndex:
    """The model records, looked up by file name, to find the files a ref points at."""

    def __init__(self, records) -> None:
        self._by_name = {}  # type: dict
        for r in records:
            path = _norm(r.get('path') or '')
            base = path.rsplit('/', 1)[-1]
            if not base:
                continue
            ci = r.get('side') == 'win'
            key = (r.get('side'), base.lower() if ci else base)
            self._by_name.setdefault(key, []).append((r, path.lower() if ci else path))

    def under(self, ref: dict, root_ids) -> list:
        """The records of the sources `root_ids` (the ComfyUI ones) that fit a ref by a model folder find() does not
        know: the ref's own folder when that is not one of MODEL_DIRS, a second folder ComfyUI reads for it
        (ALSO_READ), or, for a ref that gives no folder, any folder outside MODEL_DIRS (inside those, a file one folder
        deeper has another name)."""
        name = clean_name(ref.get('name') or '')
        hint = _norm(ref.get('directory') or '').strip('/')
        wanted = ALSO_READ.get(hint.lower()) or (hint if hint not in MODEL_DIRS else '')
        if not name or not root_ids or (hint and not wanted):
            return []
        base = name.rsplit('/', 1)[-1]
        out = []
        for side in ('win', 'wsl'):
            ci = side == 'win'
            tail = '/' + (name.lower() if ci else name)
            folder = wanted.lower() if ci else wanted
            for rec, path in self._by_name.get((side, base.lower() if ci else base), ()):
                if rec.get('root_id') not in root_ids or not path.endswith(tail):
                    continue
                before = path[:len(path) - len(tail)]
                if folder:
                    if before.endswith('/' + folder):
                        out.append(rec)
                elif not any(f in MODEL_DIRS for f in before.rsplit('/models/', 1)[-1].split('/')):
                    out.append(rec)
        return out

    def find(self, ref: dict) -> tuple:
        """(exact, possible): lists of records. A record is an exact match when its path ends with
        /<model-type folder>/<name> (the folder must fit the ref's directory, when it has one); possible matches (the
        bare file name only) are given only when there is no exact one."""
        name = clean_name(ref.get('name') or '')
        if not name:
            return [], []
        base = name.rsplit('/', 1)[-1]
        hint = ref.get('directory') or ''
        exact, loose = [], []
        for side in ('win', 'wsl'):
            ci = side == 'win'
            cands = self._by_name.get((side, base.lower() if ci else base))
            if not cands:
                continue
            tail = '/' + (name.lower() if ci else name)
            for rec, path in cands:
                loose.append(rec)
                if not path.endswith(tail):
                    continue
                folder = path[:len(path) - len(tail)].rsplit('/', 1)[-1]
                if folder in MODEL_DIRS and _same_dir(hint, folder, ci):
                    exact.append(rec)
        if exact:
            return exact, []
        return [], loose


def used_by_map(rows, records) -> dict:
    """{record key: [{'workflow', 'side', 'path', 'folder_id', 'match': 'yes' | 'possible'}]} for the workflow rows
    (dicts with 'name', 'side', 'path', 'folder_id', 'refs'), sorted by workflow name. Each workflow is listed once
    per file; 'yes' wins over 'possible'."""
    index = RecordIndex(records)
    answers = {}  # type: dict  # (name, directory) -> (exact, possible): many workflows name the same model
    flows = {}  # type: dict  # (side, path) -> (row, {record key: 'yes' | 'possible'})
    for row in rows:
        matches = flows.setdefault((row['side'], row['path']), (row, {}))[1]
        for ref in row.get('refs') or []:
            asked = (ref.get('name') or '', ref.get('directory') or '')
            if asked not in answers:
                answers[asked] = index.find(ref)
            exact, loose = answers[asked]
            for rec in exact:
                matches[rec['key']] = 'yes'
            for rec in loose:
                matches.setdefault(rec['key'], 'possible')
    # The workflows are sorted once, not again for each file. The entries of one workflow are shared between its files
    # (read only): a name like lora.safetensors can match thousands of them.
    listed = [(workflow_title(row.get('name') or ''), row, matches) for row, matches in flows.values()]
    listed.sort(key=lambda w: (w[0].lower(), w[0], w[1]['path']))
    out = {}  # type: dict
    for title, row, matches in listed:
        entries = {how: {'workflow': title, 'side': row['side'], 'path': row['path'],
                         'folder_id': row.get('folder_id') or '', 'match': how} for how in ('yes', 'possible')}
        for key, how in matches.items():
            out.setdefault(key, []).append(entries[how])
    return out


# ------------------------------------------------------------------ the models that are missing

# folder names ComfyUI still reads for the folder that has another name now
LEGACY_DIRS = {'lora': 'loras', 'unet': 'diffusion_models', 'clip': 'text_encoders'}


def unmet_refs(rows, records, comfy_sides=(), comfy_roots=()) -> list:
    """The models the workflow rows (as for used_by_map) name and ComfyUI cannot load from `records`, one entry per
    model: {'name', 'directory', 'url', 'workflows': [{'workflow', 'side', 'path', 'folder_id'}] sorted by title,
    'exact': [records], 'loose': [records]}.

    A ref with an exact match (RecordIndex.find) is met, unless ComfyUI is detected on one side only and every exact
    match is on the other one. A file of the sources `comfy_roots` (the ids of the ComfyUI folders) that
    RecordIndex.under finds counts as a match too: ComfyUI has model folders that are not in MODEL_DIRS. name, directory, url and the titles hold no lone surrogates ('?' instead). Entries are grouped by the
    cleaned name (case kept: WSL tells files apart by it) and the kind of the folder; refs that give no folder join the
    entry of that name that has one, when there is just one. 'exact' is filled only for a model that is on the wrong
    side; 'url' is the first address missing_links() would show."""
    index = RecordIndex(records)
    sides = set(comfy_sides or ())
    roots = set(comfy_roots or ())
    answers = {}  # type: dict  # (name, directory) -> (exact, loose, matches that can meet it)
    groups = {}  # type: dict  # (cleaned name, folder kind; '' for none) -> entry
    ordered = sorted(rows, key=lambda r: (workflow_title(r.get('name') or '').lower(),
                                          workflow_title(r.get('name') or ''), r.get('path') or ''))
    for row in ordered:
        flow = {'workflow': utf8_text(workflow_title(row.get('name') or '')), 'side': row['side'], 'path': row['path'],
                'folder_id': row.get('folder_id') or ''}
        for ref in row.get('refs') or []:
            name, directory = ref.get('name') or '', ref.get('directory') or ''
            cleaned = clean_name(name)
            if not cleaned.rsplit('/', 1)[-1]:
                continue
            asked = (name, directory)
            if asked not in answers:
                exact, loose = index.find(ref)
                answers[asked] = exact, loose, exact + index.under(ref, roots)
            exact, loose, met = answers[asked]
            if met and not (len(sides) == 1 and all(r.get('side') not in sides for r in met)):
                continue
            folder = _norm(directory).strip('/').lower()
            key = (cleaned, _headers.FOLDER_KINDS.get(folder, '/' + folder) if folder else '')
            group = groups.get(key)
            if group is None:
                group = groups[key] = {'name': name, 'directory': directory, 'url': '', 'workflows': {},
                                       'exact': {}, 'loose': {}}
            elif LEGACY_DIRS.get(group['directory']) == directory:
                group['directory'] = directory
            group['workflows'][(flow['side'], flow['path'])] = flow  # one entry per file, shared (read only)
            group['exact'].update((r['key'], r) for r in met)
            group['loose'].update((r['key'], r) for r in loose)
            url = ref.get('url') or ''
            if not group['url'] and _link_start(url) is not None:
                group['url'] = url
    named = {}  # type: dict  # cleaned name -> its keys that have a folder
    for name, kind in groups:
        if kind:
            named.setdefault(name, []).append((name, kind))
    for name, keys in named.items():
        if len(keys) == 1 and (name, '') in groups:
            # what was found for it is the entry's own answer already (same file name)
            bare, group = groups.pop((name, '')), groups[keys[0]]
            group['workflows'].update(bare['workflows'])
            group['url'] = group['url'] or bare['url']
    out = []
    for group in groups.values():
        flows = sorted(group['workflows'].values(), key=lambda w: (w['workflow'].lower(), w['workflow'], w['path']))
        out.append(dict(group, name=utf8_text(group['name']), directory=utf8_text(group['directory']),
                        workflows=flows, exact=list(group['exact'].values()), loose=list(group['loose'].values())))
    return out


# ------------------------------------------------------------------ "Check a workflow"

def _link_start(url: str):
    """The LINK_START match of an address that may be shown as a link, else None. An address that does not encode to
    UTF-8 (a lone surrogate) is never one."""
    return None if LINK_REFUSED.search(url) or utf8_text(url) != url else LINK_START.match(url)


def missing_links(ref: dict) -> list:
    """The links shown for a model that is missing: [{'label', 'url'}]. The ref's own address when it is https on
    huggingface.co, civitai.com or github.com (see LINK_START), else a Civitai and a Hugging Face search for the file
    name. Only shown; nothing is requested."""
    url = ref.get('url') or ''
    start = _link_start(url)
    if start is not None:
        return [{'label': 'Open the download page (%s)' % start.group(1).lower(), 'url': url}]
    base = clean_name(ref.get('name') or '').rsplit('/', 1)[-1]
    stem = base.rsplit('.', 1)[0] if '.' in base else base
    q = quote(utf8_text(stem), safe='')
    return [{'label': 'Search on Civitai', 'url': 'https://civitai.com/search/models?query=' + q},
            {'label': 'Search on Hugging Face', 'url': 'https://huggingface.co/models?search=' + q}]


def check_refs(refs, records, comfy_sides=()) -> list:
    """One answer per ref: {'name', 'node', 'directory', 'url', 'status': 'have' | 'possible' | 'missing',
    'have': [{'key', 'name', 'side', 'path', 'match'}], 'not_same_place': bool, 'links': [...]}.
    not_same_place: ComfyUI is detected on one side only and every file found is on the other side."""
    index = RecordIndex(records)
    sides = set(comfy_sides or ())
    out = []
    for ref in refs:
        exact, loose = index.find(ref)
        found = [(r, 'yes') for r in exact] + [(r, 'possible') for r in loose]
        item = {'name': utf8_text(ref.get('name') or ''), 'node': utf8_text(ref.get('node') or ''),
                'directory': utf8_text(ref.get('directory') or ''), 'url': utf8_text(ref.get('url') or ''),
                'status': 'have' if exact else ('possible' if loose else 'missing'),
                'have': [{'key': r['key'], 'name': r.get('name') or '', 'side': r.get('side') or '',
                          'path': r.get('path') or '', 'match': how} for r, how in found],
                'not_same_place': bool(found) and len(sides) == 1 and all(r.get('side') not in sides
                                                                           for r, _ in found),
                'links': []}
        if not found:
            item['links'] = missing_links(ref)
        out.append(item)
    return out
