# RulZ Model Library: module contract (0.2.2)

This file has four parts: the 0.1.x base (this part), `# 0.2.0` (file actions), `# 0.2.1: safety fixes` and
`# 0.2.2: speed and small fixes`. Where a later part changed a rule of an older part, the older text says "(changed in
0.2.1: see below)" or "(changed in 0.2.2: see below)" and the later part is the truth.

The app lists the AI model files on this PC (Windows folders and the WSL distro's folders), reads what is inside them,
hashes them in the background, finds duplicates and damaged copies, names them from Civitai and the Hugging Face
cache, and links LoRAs to the RulZ AI Trainer run that made them. **0.1.0 changes nothing on disk** except its own
data folder: its only file actions are *Open folder* and *Copy path*. Rename, move and delete come in 0.2.0
(`fileops.py`, not part of this contract).

Python 3.11+ (changed in 0.2.2: 3.10 was named before, but NiceGUI 4 does not install there), NiceGUI 4 (like
`apps/RulZ-Huggingface-Manager`). Package `rulz_model_library` in
`apps/RulZ-Model-Library`. Port 8785, bound to 127.0.0.1, with HF Manager's Host-header check.

## Layout and owners

| File | Owner | What |
| --- | --- | --- |
| `rulz_model_library/__init__.py` | backend | `__version__ = '0.2.1'`, `APP_NAME = 'RulZ Model Library'` |
| `rulz_model_library/config.py` | backend | settings, data folder, roots; since 0.2.1 `read_settings` and the settings backup |
| `rulz_model_library/instance.py` | backend | 0.2.1: the one-running-copy lock on `<data>/app.lock` |
| `rulz_model_library/headers.py` | backend | **stdlib only**: header readers, classify; imported by `wsl_agent.py` too |
| `rulz_model_library/wsl_agent.py` | backend | **stdlib only, Python 3.8+**: runs inside WSL; scan and hash commands |
| `rulz_model_library/wsl.py` | backend | runs the agent from Windows, lists distros, path conversion |
| `rulz_model_library/sources.py` | backend | detects the default roots |
| `rulz_model_library/scan.py` | backend | walks roots (Windows directly, WSL through the agent) |
| `rulz_model_library/index.py` | backend | SQLite index |
| `rulz_model_library/hashing.py` | backend | background hash queue |
| `rulz_model_library/civitai.py` | backend | Civitai lookup by SHA-256 |
| `rulz_model_library/runs.py` | backend | RulZ AI Trainer run records and links |
| `rulz_model_library/service.py` | backend | `Library`: the only thing the UI calls |
| `rulz_model_library/hostcheck.py` | backend | copy of HF Manager's, env var `RULZ_ML_ALLOWED_HOSTS` |
| `tests/test_*.py` (backend files) | backend | pytest, no network, no real model folders, no WSL needed (mock the agent runner) |
| `rulz_model_library/__main__.py`, `main.py` | UI | entry point like HF Manager's `main.py` |
| `rulz_model_library/ui/*.py` | UI | theme, pages |
| `start-windows.bat`, `start-linux.sh`, `requirements.txt`, `pyproject.toml`, `README.md`, `LICENSE`, `LOGO-NOTICE.md` | UI | like HF Manager's |
| `tests/test_ui_*.py` | UI | import/smoke tests of the pages with a fake `Library` |
| `assets/icon.png`, `assets/icon.ico`, catalog, workflows, ship.json | orchestrator | |

## Data types (`config.py` / `service.py`)

```python
Side = Literal['win', 'wsl']
RootKind = Literal['comfyui', 'trainer', 'llm', 'hf_cache', 'custom']

@dataclass
class Root:
    id: str            # stable slug, e.g. 'wsl-comfyui', 'win-llm', 'custom-1'
    label: str         # 'ComfyUI models (WSL)'
    side: Side
    path: str          # Windows path for 'win', POSIX path inside the distro for 'wsl'
    kind: RootKind
    enabled: bool = True
    detected: bool = True   # False for ones the user added

@dataclass
class Settings:
    host: str = '127.0.0.1'
    port: int = 8785
    dark: bool = True
    wsl_distro: str = ''         # '' = detect (the distro that holds a ComfyUI folder, else the default one)
    roots: list[Root] = field(default_factory=list)   # empty = run sources.detect_roots() on first start (changed in 0.2.1: see below)
    hash_auto: bool = True       # hash new or changed files after each scan
    civitai_auto: bool = False   # look up every hashed file on Civitai (sends only the SHA-256)
```

Data folder: `%APPDATA%\RulZ-Model-Library` on Windows, `~/.config/rulz-model-library` elsewhere; env
`RULZ_ML_HOME` overrides (tests use it). Files: `settings.json`, `index.sqlite`, `app.log`, and since 0.2.0
`actions.log`; since 0.2.1 also `app.lock`, `settings.json.bak`, and after a problem `settings.json.broken-<time>` and
`index.sqlite.broken-<time>` (with `-wal` / `-shm`), see the 0.2.1 part. `Settings.holding_days` (0.2.0) is part of the
dataclass.

## A file record (what `Library.files()` returns, one dict per file)

```python
{
  'key': 'wsl:/home/u/ComfyUI/models/loras/x.safetensors',  # f'{side}:{path}', unique
  'side': 'wsl', 'path': '...', 'name': 'x.safetensors', 'folder': '...',
  'root_id': 'wsl-comfyui', 'root_label': 'ComfyUI models (WSL)', 'rel': 'loras/x.safetensors',
  'size': 123, 'mtime': 1733000000.0,
  'format': 'safetensors' | 'gguf' | 'ckpt' | 'pt' | 'pth' | 'bin' | 'sft' | 'onnx',
  'kind': 'lora' | 'checkpoint' | 'diffusion_model' | 'vae' | 'text_encoder' | 'clip_vision' | 'controlnet'
          | 'upscaler' | 'llm' | 'embedding' | 'other',
  'base_model': 'FLUX.2 Klein 9B' | '' ,   # best guess, '' when unknown
  'meta': {...},            # parsed header metadata: ss_* keys, modelspec.*, gguf general.* (strings, trimmed)
  'tensors': 812,           # tensor count when known, else None
  'header_ok': True,        # False = the header could not be read ("damaged?")
  'error': '',              # why header_ok is False
  'is_link': False,         # the path is a symlink (shown, never hashed twice)
  'real_path': '...',       # resolved path; duplicates of the same real file are not duplicates
  'sha256': 'ab12...' | None,
  'hash_state': 'none' | 'queued' | 'hashing' | 'done' | 'stale' | 'error',
  'hash_error': '',         # why the last hash failed (hash_state 'error'), else ''
  'hf': {'repo': 'org/name', 'file': 'path/in/repo', 'expected_sha256': '...', 'ok': True|False|None} | None,
  'civitai': {'model': '...', 'version': '...', 'base_model': '...', 'url': 'https://civitai.com/models/1?modelVersionId=2',
              'checked_at': 1733000000.0} | {'not_found': True, 'checked_at': ...} | None,
  'run': {'run_id': '...', 'job': '...', 'started': 1733000000.0, 'trigger_word': '...', 'arch': '...',
          'how': 'folder' | 'hash'} | None,
  'flags': ['damaged?', 'copies differ', 'hash mismatch', 'duplicate'],  # short status words for badges, see below
  'actions_allowed': False,  # False in 0.1.x; since 0.2.0 True except under hf_cache roots (see 0.2.0)
}
```

Flags:

- `damaged?`: `header_ok` is False (the header could not be read, or the link is broken).
- `duplicate`: the same SHA-256 on two or more different real files (`real_id`, see 0.13.2); a link and its target are
  one file, not a duplicate.
- `hash mismatch`: an HF cache file whose SHA-256 differs from its `expected_sha256`.
- `copies differ`: two hashed files that look like copies of one file but have different SHA-256. Candidates are grouped by
  Hugging Face repo, file name, size and header signature `sig` for files in an HF cache, and by lower-cased name,
  size and `sig` for all others (the HF cache keeps several revisions of one file, so repo and file alone would pair
  different revisions; the size and `sig` tell them apart). Two files of a group are flagged when they are in different sources (roots) or in
  folders with the same parent-folder name. Same-named files in different folders of one source are not copies (the
  Trainer's `state_000200/lora.safetensors` and `state_000805/lora.safetensors`).

A broken symlink (an unfinished download) is listed with `header_ok` False, size 0 and an `error` that says the link
points to a missing file; the hash queue skips it (there are no bytes to read), so it has no hash and no
`hash_error`. A link to an indexed file is hashed once: the hash goes to every
row with the same real path. When a file action takes a file from its place, the links to it that are in the index become
broken in the same step (size 0, `header_ok` False, `error` `index.LINK_LOST`), and whole again when a file of that size
and time comes back there (`Library._links_follow`): not only at the next rescan, or the link would count as a copy.

Model file extensions: `.safetensors .sft .gguf .ckpt .pt .pth .bin .onnx`. `.bin`/`.pt`/`.pth` under 1 MB are
skipped (configs, optimizer bits). Folders skipped everywhere: `.git`, `__pycache__`, `node_modules`, `.venv*`,
`.rulz-model-trash`, and under a trainer root `_crops`. Under an HF cache root only `snapshots/` entries are listed
(each a symlink to `blobs/<sha256>` in WSL, a real file or symlink on Windows); the blob name is
`expected_sha256`.

## `headers.py` (stdlib only)

```python
def read_safetensors(path) -> dict   # {'metadata': {...}, 'tensors': {name: {'dtype','shape'}}}; raises HeaderError
def read_gguf(path) -> dict          # {'metadata': {general.* and *.context_length etc, strings/ints only}, 'tensor_count': n}; raises HeaderError
def classify(rel_path: str, fmt: str, header: dict | None) -> tuple[str, str]   # (kind, base_model)
class HeaderError(Exception)
```

Safetensors: 8-byte little-endian header length, refuse lengths over 100 MB or past the file size, then JSON.
GGUF: magic `GGUF`, version 2 or 3, read KV pairs up to a 16 MB budget, skip arrays longer than 64 items.
`classify` uses the ComfyUI model-type folder in `rel_path` first (`loras`, `checkpoints`, `diffusion_models`/`unet`,
`vae`, `text_encoders`/`clip`, `clip_vision`, `controlnet`, `upscale_models`, `embeddings`, `LLM`), then tensor names
(`lora_A`/`lora_down`/`lokr_`/`oft_`/`_lora.down.` -> lora; `decoder.`/`encoder.` only -> vae, but not the layers of a
transformer text encoder: `encoder.block.<n>.layer.`, `encoder.layer.<n>.attention.`), then GGUF -> llm.
Base model from `ss_base_model_version`, `ss_base_model`, `modelspec.architecture`, GGUF `general.name` /
`general.architecture`, else ''.

## `wsl_agent.py` (stdlib only, run inside WSL)

`python3 wsl_agent.py <command> [args]`, writing one JSON object per line to stdout, flushed:

- `ping` -> `{"ok": true, "python": "3.12.3", "home": "/home/u"}`
- `scan <root>...` -> per model file `{"type":"file","root":r,"path","size","mtime","is_link","real_path",
  "format","header":{...}|null,"error":""}`, then `{"type":"done","count":n}`. `os.walk(followlinks=False)`.
- `hash <path>` -> `{"type":"progress","done":bytes,"total":bytes}` every 0.5 s from a heartbeat thread (so it also
  prints while a `read()` is stuck, and a closed pipe is noticed and ends the process), then
  `{"type":"hash","sha256":...,"size":...,"mtime":...}`. 8 MiB reads. `done` only grows when a read returns.
- `scan` also prints `{"type":"progress","files":n}` every 0.5 s, with the files listed so far.
- `find-comfyui` -> `{"type":"comfyui","path":"/home/u/ComfyUI"}` per `~/ComfyUI`, `/home/*/ComfyUI` that has `models/`.
- Errors: `{"type":"error","path":p,"message":m}`; exit code 0 unless the command itself is malformed.

It imports `headers` from its own folder (`sys.path.insert(0, dirname(__file__))`).

## `wsl.py`

```python
def distros(cancel=None, raise_timeout=False) -> list[str]  # `wsl -l -q`, UTF-16 decoded, NULs stripped; [] when no
                                                 # WSL or cancelled; raise_timeout: WslTimeout after 15 s
def to_wsl_path(win_path: str) -> str            # C:\a b\c -> /mnt/c/a b/c
def unc_path(distro: str, posix: str) -> str     # \\wsl.localhost\<distro>\home\u\x
def agent_command(distro: str, args: list[str]) -> list[str]
def run_agent(distro, args, on_line: Callable[[dict], None], cancel: threading.Event | None = None,
              idle_timeout: float | None = None, stall_timeout: float | None = None, cancel_grace: float = 0) -> int
```

`agent_command` on Windows is `wsl.exe -d <distro> --exec python3 -B <to_wsl_path(agent)> <args>`. It uses `--exec`
and not `--`: with `--` wsl.exe hands the line to the distro's shell, and a model file named `x $(cmd).safetensors`
ran `cmd`. `--exec` starts `python3` directly, so file names are plain arguments. `-B` keeps `__pycache__` from being
written into the Windows install folder. Elsewhere it is `python3 -B <agent> <args>`.

`run_agent` starts that with no shell, a hidden window on Windows (`CREATE_NO_WINDOW`), reads stdout lines as JSON
(lines that are not JSON objects are ignored), keeps the last 4 KB of stderr, and returns the exit code. It returns -1
when it could not start (an `error` line goes to `on_line` first), when `cancel` was set (the process is killed), or
when it killed the process for one of two timeouts (an `error` line goes to `on_line` first):

- `idle_timeout`: no output at all for that many seconds ("the WSL helper stopped responding"). The helper prints a
  heartbeat every 0.5 s, so this means the helper or its pipe is gone. 120 s for both `scan` and `hash`.
- `stall_timeout`: the progress did not grow for that many seconds ("the WSL helper stopped reading (no progress for
  5 minutes)"). The heartbeat goes on while `read()` is stuck on a dead drive, so it does not count; progress is the
  `done` (hash) or `files` (scan) of a progress line, and any line that is not a progress line (a file, an error) also
  counts as progress. 300 s for `hash` (`hashing.WSL_STALL_TIMEOUT`), 600 s for `scan` (`scan.WSL_STALL_TIMEOUT`; one
  header read never takes minutes). A stalled hash is an error result, not retried.

On a nonzero exit code `on_line` also gets `{"type":"stderr","code":n,"message":<last lines of stderr>}`.

## `sources.py`

`detect_roots(settings) -> list[Root]`: WSL ComfyUI `models` (via `find-comfyui`); RulZ AI Trainer `output` folder
(from `%APPDATA%\RulZ AI Tools Suite\installed.json` -> `rulz-trainer.dir`); LLM Suite `modelsDir` (from
`%APPDATA%\RulZ LLM Suite\settings.json`, default `C:\LLM`); HF cache `hub` folders on both sides (`HF_HUB_CACHE`,
`HF_HOME/hub`, `~/.cache/huggingface/hub`). Only folders that exist. Never `C:\AI\ComfyUI`. Each source is wrapped
so one failure does not stop the rest.

## `index.py`

SQLite (WAL, one connection per thread). Opening checks the file and may move a damaged one aside (changed in 0.2.1:
see below). Table `files` keyed by `key`, columns for every field of the record (dicts
as JSON text), plus `seen_scan` (scan id) and `sha_size`/`sha_mtime` (the size/mtime the hash was made at: a hash
is `stale` when they differ; a new row of a second path to an already hashed file takes that hash, see 0.2.1). Table
`civitai(sha256 PK, json, checked_at)`. Table `scans(id, started, finished,
roots_json)`. A finished scan of a root deletes rows of that root not seen in it (rows only: files are never
touched).

Table `meta(k TEXT PRIMARY KEY, v TEXT)` holds one key: `wsl_distro`, the distro the WSL rows were scanned in
(`get_meta`, `set_meta`). `delete_side(side)` drops all rows of one side, `count_side(side)` counts them.

`upsert_file` keeps an existing hash and marks it `stale` when the size or mtime changed (back to `done` when they
match again). `set_hash(side, real_path, sha256, size, mtime) -> keys` stores the hash on every row that is that real
file and whose current size and mtime are the ones the hash was made at; it is one statement,
`UPDATE ... RETURNING key` (SQLite 3.35+, `index.USE_RETURNING`), so the returned keys are exactly the rows that took
the hash. On older SQLite it runs the same as one `BEGIN IMMEDIATE` transaction. `set_hash_error` stores the message
(300 characters) as `hash_error` with state `error`.

## `runs.py`

Reads RulZ AI Trainer run records: `*.json` in `<trainer dir>/output/_history/` (and the history folder set in the
trainer's settings if it names another one), keys `id`, `job`, `job_dir`, `started`, `arch`, `config_all`
(`trigger_word` in it). `link(record_paths_by_hash)`: a file under a record's `job_dir` links with `how: 'folder'`;
any other file with the same SHA-256 as a linked file links with `how: 'hash'`.

## `civitai.py`

`lookup(sha256) -> dict` with `GET https://civitai.com/api/v1/model-versions/by-hash/<sha256>`, `urllib`, 15 s
timeout, User-Agent `RulZ-Model-Library/<version>`, no token, at most 1 request a second. 404 -> `not_found`.
Cached in the index; a cached answer is reused for 30 days. Every other failure is a `CivitaiError` that now carries
`code` and `retry_after` (changed in 0.2.1: see below).

## `hashing.py`

One background worker thread, one file at a time, smallest first. Windows files hashed in-process (8 MiB reads),
WSL files through `run_agent(... 'hash' ...)`. Pause, resume and cancel (`cancel()` drops the queue and stops the file being
hashed; `wait_idle(timeout)` waits for the worker to end). Before hashing, re-check size and mtime; after hashing,
store with the size/mtime it was made at. When an HF blob hash differs from its expected SHA-256 the file gets the
`hash mismatch` flag. A file that cannot be hashed (missing, changed while hashed, unreadable, helper stalled) gets
state `error` and the reason in `hash_error`, and is tried again by the next *Hash all*. `start(keys=None, root_ids=None)` (changed in 0.2.1: see
below) takes the `root_ids` argument, and a job releases its path on every way out. A WSL job asks the Library
for the distro (which waits for startup to finish) and uses it for the whole job: the distro never changes while the
app runs, so a hash cannot land on a row of another distro. Logs to `app.log`.

## `service.py`: `class Library` (the UI calls only this)

```python
class Library:
    def __init__(self, settings: Settings | None = None, data_dir: Path | None = None): ...
    # settings and roots
    def settings(self) -> Settings
    def save_settings(self, s: Settings) -> None        # writes first, publishes after; a new wsl_distro only reaches settings.json
    def update_settings(self, **fields) -> None          # change single fields on the current settings, under the lock
    def set_wsl_distro(self, name: str) -> None          # saved for the next start ('' = auto); the distro in use stays
    def set_root_enabled(self, root_id: str, enabled: bool) -> None
    def add_detected_roots(self, found: list[Root]) -> int   # adds those not overlapping a listed folder
    def roots(self) -> list[Root]
    def detect_roots(self) -> list[Root]                 # fresh detection, not saved
    def add_root(self, side: Side, path: str, label: str = '') -> Root   # ValueError: missing, or overlaps a root
    def remove_root(self, root_id: str) -> None          # forgets the root and its index rows only
    def wsl_distros(self) -> list[str]
    def active_distro(self) -> str                       # the WSL distro in use ('' = none); fixed until restart
    def distro_restart_needed(self) -> bool              # saved wsl_distro differs from the one this run started with
    # scanning (background thread; starts hashing afterwards when hash_auto)
    def rescan(self, root_ids: list[str] | None = None) -> None
    def cancel_scan(self) -> None       # stops a running scan; the root being scanned counts as incomplete
    def scan_status(self) -> dict   # {'running','root','files','errors':[str],'finished_at'}
    # reading
    def files(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '',
              flag: str = '', linked_only: bool = False) -> list[dict]
    def file(self, key: str) -> dict | None
    def facets(self) -> dict        # {'kinds': {k: n}, 'base_models': {b: n}, 'roots': {id: n}, 'flags': {f: n}}
    def totals(self) -> dict        # {'files','bytes','hashed','duplicate_bytes'}
    def duplicates(self) -> list[dict]   # [{'sha256','size','count','wasted','files':[record,...]}], biggest waste first
    def problems(self) -> list[dict]     # records with a flag other than 'duplicate'
    # hashing
    def start_hashing(self, keys: list[str] | None = None) -> None   # keys=None: only files of sources that are on (0.2.1)
    def pause_hashing(self) -> None
    def hash_status(self) -> dict   # {'running','paused','current','done_bytes','total_bytes','queue','errors'}
    # lookups
    def civitai_lookup(self, key: str) -> dict           # updates the record; raises when not hashed yet
    def civitai_lookup_all(self) -> None                 # background
    def civitai_status(self) -> dict                     # {'running','done','total','errors','stopped'} ('stopped': 0.2.1)
    # helpers for the UI
    def open_folder(self, key: str) -> None   # Explorer at the file (WSL files through unc_path)
    def windows_path(self, key: str) -> str   # what Copy path copies (UNC path for WSL files)
    def close(self) -> None
    # 0.2.1: settings_status(), settings_use_backup(), settings_reset(), notices(), dismiss_notice(id); see 0.2.1
```

### Rules the Library keeps

**Roots must not overlap.** A file row has one root, so two roots on the same side that are the same folder, or one
inside the other, would take each other's files. `add_root` refuses them with a `ValueError` ("already in the list",
"inside X, which is already scanned", "contains X, which is already scanned"; Windows paths compare case-insensitively,
a Windows folder is never inside a WSL one), and `detect_roots` leaves out detected folders that overlap a listed one
or an earlier detected one.

**A scan** (`rescan`) runs in one background thread over the enabled roots. A root's rows that the scan did not see are
dropped only when the whole root was seen: not cancelled, no error, and for WSL the agent's `done` line arrived.
Otherwise the old rows stay. Unchanged Windows files (same size and mtime, good header) reuse the stored header.
`scan_status()['errors']` holds the first 50 problems. After a scan the runs are linked and, with `hash_auto`, hashing
starts (for the sources that are on). Records are written in short batches, not in one long transaction (changed in
0.2.1: see below).

**The WSL distro is fixed for the life of the process.** When the `Library` is constructed, a background "startup"
thread resolves the distro once: `Settings.wsl_distro` when set, else auto-detect (`sources.pick_distro`: the distro
holding ComfyUI, else the default one; `wsl.exe -l` can take seconds, hence the thread). Still on that thread, before
any WSL job may run, it compares the distro with the one stored in the index's `meta` table (`wsl_distro`): when they
differ (or none is stored and WSL rows exist) it deletes all `side='wsl'` rows (rows only, never files) and stores the
new name; then it sets the `_ready` event (always, in a `finally`). Every WSL job waits for `_ready` first: a scan when
it reaches its first WSL root (Windows roots do not wait), a WSL hash (the worker waits *before* it reads the row, and
skips a row that is gone), `add_root` of a WSL folder, and `detect_roots` (which looks in the distro in use; with no
distro it detects Windows folders only, `sources.detect_roots(settings, wsl=False)`). If no distro resolves (no WSL),
WSL roots are reported as "WSL is not available" by scans and nothing is dropped.

The wait is bounded. The distro search uses `sources.pick_distro(settings, cancel)`: every discovery run
(`find-comfyui`, `find-hf-cache`) has an idle timeout of `sources.DISCOVERY_IDLE` = 30 s, and the whole search is
cancelled after `service.DISCOVERY_TIMEOUT` = 30 s (`wsl -l` itself times out at 15 s). On timeout no distro is
resolved, scans report "WSL did not answer" and `add_root` raises `ValueError('WSL did not answer.')`. Waiters also give
up after `STARTUP_WAIT_MAX` = 90 s, and at once on shutdown. `close()` sets a separate `_shutdown` event (waiters
return '', startup does not sync, no WSL work starts), cancels the search, cancels the scan and the hash queue, joins
the action thread (10 s), the scan thread (10 s) and the startup thread (at most 5 s) and only then closes the index.
A scan re-checks its cancel right after waiting for the distro. The distro search is cancellable (`wsl.distros(cancel)`)
and a `wsl -l` that times out counts as "WSL did not answer" (`wsl.WslTimeout`), not as "no WSL". The first-start
detection stops on shutdown, and publishes the detected roots only after `settings.json` was written (as do
`add_root` and `remove_root`). The first-start detection runs only when the settings file read cleanly or was missing
with no backup (changed in 0.2.1: see below). Detected roots get unique ids (`win-llm`, `win-llm-2`, ...). The hash worker asks for
the distro once per WSL job, gives up the wait when the queue is cancelled, and never writes to a row while the
startup has not finished. `windows_path` waits at most 1 s for the startup and
re-reads the row afterwards (`ValueError` when the startup dropped it); if the startup is not ready in time it uses the
distro stored in the index meta. `active_distro()` returns the result (read only, '' until resolved or when there is none). The resolved
distro never changes while the process runs, so there is no generation token, no cancel-and-wait and no live switch.

`save_settings` with a different `wsl_distro` only writes `settings.json` (and, since 0.2.1, `settings.json.bak`); the
rows, the index and the distro in use are untouched. Settings are written first and published only when the write
succeeded. Every method that writes settings raises `ValueError` while the Library is inert (changed in 0.2.1: see
below). The Settings tab changes single
fields through `set_wsl_distro`, `update_settings`, `set_root_enabled` and `add_detected_roots` (each applies the change
to the current settings under the lock, so it cannot overwrite another change) and shows "Restart RulZ Model Library to use this distro." beside the dropdown while `distro_restart_needed()` is true; the
new distro is read at the next start.

**Locks.** `Library._lock` guards small in-memory state only and is never held while waiting for SQLite (the scan
thread holds SQLite's write lock while it takes `_lock`).

All methods are safe to call from NiceGUI handlers (no long work on the caller's thread; long work runs in the
background and is read back through the `*_status` methods). `add_root` of a WSL folder and `detect_roots` wait for
the startup thread (a few seconds at most, once): the UI calls them off the event loop.

## UI (0.1.0)

One page with a top bar like HF Manager's (R mark, AI TOOLS SUITE label, search, Rescan, Hash all / Pause, theme,
settings) and tabs:

- **Library:** filter chips (source, kind, base model, flags, "From a RulZ run"), totals line (files, size, hashed),
  a table (name, kind, base model, size, source, hash state, run, flags) and a detail panel for the selected row:
  path, every metadata key, Civitai info and a *Look up on Civitai* button, HF repo, run (job, date, trigger word),
  *Open folder*, *Copy path*.
- **Duplicates:** groups by hash, biggest waste first, each copy's path and source. Text says nothing is deleted.
- **Problems:** damaged headers, copies that differ, HF hash mismatches, with the plain note that files are only
  reported, never removed, and may be damaged copies.
- **Settings:** roots (detected and added, with on/off and *Add folder* for Windows or WSL), WSL distro, auto hash,
  Civitai auto lookup (says that only the SHA-256 is sent) and, since 0.2.1, a status line for the lookup run, theme. The distro dropdown is filled when the background
  distro lookup finishes (it is polled while the list is empty and on each visit to the tab) and goes back to the
  saved value when saving fails; a saved choice that is not the distro in use shows the restart note.

Design: the RulZ design guide's tokens, applied the way HF Manager's `ui/theme.py` does (copy and adapt it).

# 0.2.0: file actions (rename, move, delete, holding folder)

0.2.0 adds the first actions that change model files. A wrong step here loses the owner's model files (up to 1 TB,
some 30+ GB each, some possibly damaged by a RAM fault before 2026-12-01), so the rules below are strict. Nothing is
ever removed for good except by **Empty** (the owner's confirmed action) and by the **30-day auto-empty** of the
holding folder (the owner's choice, 2026-12-03). Nothing is ever removed because of a hash mismatch.

## Owner's decisions (2026-12-03)

- Delete moves the file to a **holding folder**, not the Recycle Bin. Held entries older than `Settings.holding_days`
  (default **30**, 0 = never) are removed for good once at each app start (after the startup thread is ready), but only
  when `settings.json` was read cleanly at that start (changed in 0.2.1: see below); the Holding tab says when each
  entry will go.
- After a verified copy to another drive or the other side, the **source goes to holding** (space freed only after
  Empty or the auto-empty).
- **Side files travel with the model** (rename, move, delete, restore), listed in every confirm dialog.
- One file at a time (detail panel) plus a per-copy *Delete this copy* button in the Duplicates tab. No multi-select.

## New and changed files

| File | Owner | What |
| --- | --- | --- |
| `rulz_model_library/fsops.py` | backend (Opus) | **stdlib only, Python 3.8+**: every primitive that changes a file; imported by `fileops.py` and `wsl_agent.py` (one code path) |
| `rulz_model_library/fileops.py` | backend (Opus) | Windows-side ops in-process, WSL-side ops through the agent's `fileop` command; same result dicts for both |
| `rulz_model_library/wsl_agent.py` | backend (Opus) | new `fileop <json>` command |
| `rulz_model_library/service.py`, `index.py`, `hashing.py`, `config.py` | backend (Opus) | Library methods below, index row moves, hash hold-off, `holding_days` |
| `rulz_model_library/hostcheck.py` | backend (Opus) | also refuse a foreign `Origin` (below) |
| `rulz_model_library/ui/*` | UI (Sonnet) | buttons, dialogs, Holding tab |

## Names, side files, folders (`fsops.py`)

- **Model file name check** (`check_name(name, keep_ext)`), the same on both sides so a later cross-side move works:
  a plain name (no `/`, `\`, NUL, control characters, none of `< > : " | ? *`), not `.`/`..`, no leading or trailing
  space, no trailing dot, at most 255 UTF-8 bytes, stem not a Windows reserved name (`CON PRN AUX NUL COM1-9
  LPT1-9`, any case, with or without an extension), and it must end with the **same model extension** as before
  (case-insensitive), so the file stays in the index.
- **Side files** of `<dir>/<stem>.<ext>`: the regular files (not links, not folders) in the same folder named
  `<stem>` + one of `SIDE_SUFFIXES` = `.preview.png .preview.jpg .preview.jpeg .preview.webp .png .jpg .jpeg .webp
  .json .yaml .yml .txt .md .civitai.info .info .metadata.json .sha256` (case-insensitive compare). Never another
  model file, never a `.rulz-partial-*` file. They follow the model: rename maps `<stem><suffix>` to
  `<newstem><suffix>`. If any target name of the model **or** a side file exists, the whole action is refused before
  anything changes. When another model file in the folder has the same stem (`x.safetensors` and `x.gguf`), the side
  files belong to both: none are carried, and `plan_action` warns that they stay where they are. (Changed in 0.2.2: a
  folder that cannot be listed refuses the action; see below.)
- **Move target folder**: a root id (enabled, not `hf_cache`, same or other side) plus a relative folder: segments
  checked like names (minus the extension rule), no `..`, not absolute, no drive; created with `makedirs` if missing;
  after creation its real path must still be inside the root's real path.

## No-overwrite rename (`fsops.rename_noreplace(src, dst)`)

The one call every same-filesystem change goes through. Never replaces an existing `dst`.

- Linux: `renameat2(AT_FDCWD, src, AT_FDCWD, dst, RENAME_NOREPLACE)` through ctypes (glibc 2.28+). Only when that
  call is **not supported** (ENOSYS, EINVAL, EOPNOTSUPP/ENOTSUP, or the symbol is missing) fall back to
  `os.link(src, dst, follow_symlinks=False)` + `os.unlink(src)`. **EEXIST is never a reason to fall back**; it is
  `FileExistsError`. If the link fallback is not supported either (EPERM/EOPNOTSUPP on some drvfs mounts), refuse
  with "this drive cannot rename without the risk of overwriting".
- Windows: `os.rename` (refuses an existing target). A case-only rename of the same file is allowed (`samefile`).
- A symlink is renamed as a link; its target is never touched. Hard links: only the name moves.

## Copy with verification (`fsops.copy_verify`)

Used for every move to another filesystem (another Windows drive, Windows <-> WSL). Arguments: source, destination
folder, final name, **partial path chosen by the caller** (`<final name>.rulz-partial-<op id>`, op id = 12 hex), an
**expected SHA-256**, the source size+mtime from the index, cancel.

1. The expected hash must be independent of this copy: the stored hash when the row's hash is `done` and its
   size/mtime match the file now; otherwise the Library first hashes the source in a separate pass (the normal hash
   path) and uses that. `copy_verify` never runs without an expected hash.
2. Re-check the source size/mtime; check free space on the destination >= size + 1 GiB.
3. Copy into the partial path (open with `O_EXCL` / `'xb'`), hashing the bytes read; flush and `fsync`.
4. Re-read the partial from disk and hash it again. Since 0.4.1 the re-read skips the OS file cache: on Windows the
   partial is opened with `FILE_FLAG_NO_BUFFERING` (whole-sector reads into a page-aligned buffer), falling back to a
   normal read only when the drive refuses the flag before the first byte; elsewhere `posix_fadvise(DONTNEED)` drops
   the cached pages first (best effort). On a network drive this bypasses only this PC's cache: the server may still
   answer from its own.
5. Source-read hash, re-read hash and expected hash must all be equal; the source size/mtime must be unchanged after
   the copy. Then set the partial's mtime to the source's (`os.utime`) and `rename_noreplace` it to the final name.
6. On any mismatch, error or cancel: delete **only the partial path**, keep the source, report. A mismatch is reported
   as "the copy does not match (possible disk or memory damage); the original is kept"; the UI offers *Hash the
   original again* (a stored hash may itself be from the RAM-fault period) and then a retry.
7. Progress counts the bytes of both passes (`done` grows to 2 x size), so `run_agent`'s stall timeout sees steady
   progress; the stall timeout for `fileop` is 900 s (covers the fsync of a large file).

Side files of a cross-filesystem move are copied the same way (with their own fresh hash pass: they are small).
Every file (side files first, the model last) is copied and verified into its partial before any partial is renamed
to its final name; a failure in that rename phase puts the renamed ones back to their partial names and removes all
partials.
After a successful copy the **source side** moves the source (and its side files) to its own holding folder with
reason `move-source`. The destination row is stored with the verified hash and the destination's size/mtime **read
on the destination's own side**, so it is `done`, not `stale`.

If the app or helper dies mid-copy the partial stays behind under a name that is not a model file (not indexed, not
listed by ComfyUI, which filters by extension). The Library removes partials it started (`cleanup-partial` with the
exact path, which must match `*.rulz-partial-[0-9a-f]{12}`) when the action ends in failure, and at start it logs
(does not delete) partials found in the action log without an end line.

## Holding folder

Name `.rulz-model-trash` (already skipped by scans). Location per file, which must be on the **same filesystem** as
the file (checked with `st_dev`) and **not inside any root** (checked by real path):

- Windows: `<drive>:\.rulz-model-trash` for a file on drive `<drive>:`, or on the local drive a junction in its path leads
  to (0.13.8). UNC and network paths: delete refused ("no
  holding folder for network paths").
- WSL: `~/.rulz-model-trash` when the file's real folder is on the home folder's filesystem;
  `/mnt/<x>/.rulz-model-trash` when the file's real folder (links resolved) is under `/mnt/<x>/`; anything else
  refused ("no holding folder on this drive").
- Tests: env `RULZ_ML_HOLDING_WIN` (Windows) and `RULZ_ML_HOLDING_WSL` (passed to the agent as `holding` in the op
  JSON) replace the location; the same-filesystem, not-inside-a-root and privacy checks still apply.

**Private to the user** (fix round 1, S2). A holding folder is created private and is used only while it is:

- Windows: made with `CreateDirectoryW` and a protected ACL: full control for the user, SYSTEM and Administrators,
  inherited by everything inside, nothing inherited from the drive root; owner = the user. An existing folder is used
  only when (fix round 2) its ACL is present (not NULL) and protected, **every allow entry that grants any right to
  change it** (add file or folder, write data/attributes/EA, delete child, DELETE, WRITE_DAC, WRITE_OWNER, generic
  write/all, maximum allowed) is for the user, SYSTEM or Administrators (deny entries are fine; read-only entries for
  others are fine; any other entry type refuses), and its owner is the user, or Administrators when the user is a member of
  that group, elevated or not (the token's groups are read; a non-elevated admin's deny-only entry counts). That is
  the owner `_win_mkdir_private` falls back to when Windows refuses the user as owner in an elevated run, so a
  folder made elevated stays usable when the same user later runs the app normally (fix round 3).
- Linux: `mkdir` mode `0700`; an existing folder only when owned by the user with **no group/other bits at all**
  (`mode & 0o077 == 0`). Entry folders are made `0700`. Empty also checks the opened folders (`fstat` of the
  `O_NOFOLLOW` descriptors): the holding folder private, the entry folder the user's with no group/other write.
- WSL's drive mounts (`/mnt/<x>`) are recognised by the real mount (`/proc/self/mountinfo`, fstype `9p`, `drvfs` or
  `v9fs`, for the mount that holds the folder's real path), never by the name. There ownership means nothing, so the
  Library creates and checks the folder from the Windows side (`<X>:\.rulz-model-trash`) before the agent uses it.
- A link, a Windows junction or other reparse point is never a holding folder or an entry folder.
- A folder that fails these checks is not used: hold is refused (code `unsafe`), its entries are listed with a
  `problem`, and restore, Empty and the auto-empty refuse them.

Layout of one entry (`<id>` = `YYYYMMDDTHHMMSSZ-<8 hex>`, pattern `^\d{8}T\d{6}Z-[0-9a-f]{8}$`):

```
<holding>/<id>.json          journal, written (atomically: temp + rename) before the first file moves
<holding>/<id>/<name>        the model file and its side files, original names
```

Journal: `{"version": 1, "id", "side": "win"|"wsl", "state": "moving"|"held", "reason": "delete"|"move-source",
"held_at": <unix time>, "root_id", "files": [{"orig_path", "name", "size", "mtime", "sha256": str|null, "is_link",
"model": bool, "ident": {"size", "mtime_ns", "ino", "dev"}}]}`. `ident` is the file's `lstat` at hold time (a hold is
a rename on one filesystem, so it stays); the auto-empty binds to it (see "Holding entries" in `# 0.3.0`). State goes `moving` -> `held` after every file is in. Each side lists, restores and empties only
entries with its own `side`; WSL ignores `/mnt/*` entries made by Windows and the other way round.

- **List** (`held-list`): every entry of this side with its files present/missing; an entry stuck in `moving` or with
  files missing is shown with a `problem` text, never cleaned up automatically. Also shown with a `problem` (and
  `state` `damaged` / `orphan`, files listed from the folder, never touched): a journal that cannot be read or is not
  valid, and an entry folder with files but no journal. Only a valid journal of the other side is left out.
- **Restore** (`restore`): every file back to its `orig_path` (or the model under a new checked name, side files
  following it) with `rename_noreplace`. **Every target must be inside an enabled root** (S1): its folder's real path,
  links and junctions resolved, and the target itself; a journal's `orig_path` is never trusted alone. Refused as a
  whole when any target exists; a missing parent folder is recreated inside its root. Then the journal and the empty
  entry folder are removed.
- **Empty** (`empty`), the only permanent delete: the entry id must match the pattern; the journal must parse and its
  `side` match; the real path of `<holding>/<id>` must be directly inside the real holding folder and be a plain
  folder; each name in the journal must be one plain name (no separators, on Windows no `:` or drive) and its joined
  path must lie directly inside the entry folder; each is removed with `os.unlink` never following a link (`lstat`
  first; a folder there, or a link the journal did not record as one, refuses the whole entry before the first
  unlink). On Linux every `lstat`/`unlink` is relative to a descriptor of the entry folder opened with `O_NOFOLLOW`.
  Then `os.rmdir` of the entry folder (fails if anything else is in it: reported, left alone, journal kept) and
  unlink of the journal. **No `rmtree` anywhere.**
- **Auto-empty**: once per app start, after `_ready`, and only when `settings.json` read cleanly at that start
  (changed in 0.2.1: see below), entries in state `held` with `held_at` older than
  `holding_days` days are emptied the same way; each is logged to `actions.log`. Entries with a `problem` are skipped.
  The listing is only the first filter: the `empty` op gets `older_than` (the cutoff) and checks the journal again at
  the moment of deleting (still `held`, `held_at` before the cutoff and not in the future, every file present), else
  leaves the entry alone (code `changed`). (Changed in 0.3.0: each file must also be the very file that was held,
  journal size, mtime_ns and inode; see "Holding entries" in `# 0.3.0`.) Times must be finite, non-negative numbers: a journal with `NaN` or
  `Infinity` cannot be read (listed as `damaged`), and a non-finite `older_than` is refused. A journal that lists one
  name twice (on Windows in any case) is not valid either.

## WSL agent: `fileop <json>`

`python3 wsl_agent.py fileop '<json>'` (one argument, through `--exec`, so no shell). JSON:
`{"op": ..., "roots": [<real POSIX root paths the app allows for this op>], "holding": <override or absent>, ...}`.
Ops: `stat` (path -> size, mtime, st_dev, is_link, exists), `rename` (path, new_name, expect_size, expect_mtime),
`move` (path, dest_dir, expect_size, expect_mtime; same filesystem only), `copy` (copy_verify args), `hold` (path,
expect_size, expect_mtime, sha256, root_id, reason), `held-list`, `restore` (id, holding, new_name), `empty` (ids,
holding, `older_than`, `expect`; a result per id, progress after each id), `cleanup-partial` (path), `cleanup-dirs` (paths), `free` (path -> free bytes). Every path
argument must be absolute with **no `..` segment** (a lexical `..` after a link would be judged in the wrong folder;
on Windows also a drive or UNC share must be given (`\models\x` is relative to the current drive), no `:` past
it, and no `\\?\` or `\\.\` device form) and inside one of `roots` by real path (for a file or link: its own folder
resolved; for a folder such as `dest_dir`: the folder itself resolved, so a linked or junctioned folder counts where it
leads), except holding-folder paths and the Windows end of a cross-side copy (`/mnt/<x>/...`, which must be inside a
root of the other side, given in `dest_roots`); `stat` and `free` check their paths too. Lines: `{"type":"progress",
"done","total","phase"}`, `{"type":"result", ...}`, `{"type":"error","message","code"}` (`code`: `exists`,
`changed`, `outside`, `nospace`, `mismatch`, `cancelled`, `unsupported`, `invalid`, `cross`, `unsafe`, `os`;
`cross` = a `move` whose folder is on another filesystem, so the Library plans a verified copy instead; `unsafe` = a
holding folder that is not private). Before changing anything every op re-checks `expect_size`/`expect_mtime`
against the file (`changed` if they differ). Every op takes `"dry_run": true`: all checks, the file list and
targets, nothing changed (`plan_action` uses it, so the dialog and the action run the same checks).

Heartbeat and cancel (fix round 1): **every** op prints a progress line every 0.5 s, so the app's 120 s idle timeout
only ends a helper that is really gone. A closed pipe never ends the agent half way (no `os._exit` during an op): it
only sets the cancel event, which a copy obeys before its commit; every other op runs to its end. A copy is started
with `"cancel_on_eof": true` and the app keeps the agent's stdin open: a cancel closes stdin, the agent stops by
itself and removes its own partials and the folders it made; only after 30 s (`fileops.CANCEL_GRACE`) is it killed.
A copy prints `{"type": "partial-created" | "partial-removed" | "dir-created" | "dir-removed", "path"}` as it makes
and removes them (`partial-created` also carries `dev` and `ino`, the identity of the file the copy made); after a
failed copy the Library waits 2 s and removes only what was reported created and not removed (`cleanup-partial`
with that `dev`/`ino`, then `cleanup-dirs`, `os.rmdir` only, deepest first), never every planned partial.
`cleanup-partial` and the copy's own rollback remove a partial only while `lstat` still shows that identity: a
file someone put at that name since is left and reported (code `changed`); a partial reported without an identity
is never removed. (Changed in 0.2.2: the identity also carries the inode generation `gen`; see below.) A copy refuses to
start when a file with a planned partial name already exists, and an exclusive-create collision never deletes that
file. A copy into the source's own folder is refused.

Extra fields as built: `stat` also returns `side_files`, `shared` and `dev` (st_dev of the nearest existing folder of
each path in `dev_of`); `hold` takes `all_roots` (every root of that side, for the not-inside-a-root check of the
holding folder) and `verify` (below); `held-list` takes `holdings` (a list) or `holding` or derives the candidates
from `roots`/`all_roots`; `copy` takes `op_id` (12 hex, the partial suffix) and answers `partials` in a dry run, and
when done `copied` (each file's destination path, size, mtime, sha256) and `sources` (each source file's name, size,
mtime_ns, ino, dev as read before its copy).

**The hold after a copy takes exactly the verified files** (fix round 1, Codex 3): the Library passes the copy's
`sources` as the hold's `verify`. The files found next to the model must then be exactly those names, each with the
same size and `mtime_ns` (and inode/device when the copy ran on the same side); checked before the journal is written
and again right before each file moves. A side file that appeared, vanished or changed refuses the hold (`changed`):
nothing goes to holding and both copies stay.

## Library (service.py) additions

```python
def plan_action(self, op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
                entry: str = '') -> dict
    # dry run for the confirm dialog: {'ok', 'refusal': str, 'files': [{'path','size','model','ident'}],
    #  'target': str, 'cross': bool (copy + verify), 'needs_hash': bool, 'warnings': [str], 'fingerprint': str}.
    #  Warnings: other indexed rows that are links to this file (rows_by_real), a Trainer run linked by folder,
    #  "ComfyUI workflows that name this file need the new name", "Delete frees no space until the holding folder is
    #  emptied or the entry is 30 days old".
def rename(self, key: str, new_name: str, fingerprint: str | None = None) -> None   # each of these starts the
def move(self, key: str, root_id: str, folder: str, fingerprint: str | None = None) -> None  # action in the
def delete(self, key: str, fingerprint: str | None = None) -> None                         # background
def held(self) -> list[dict]   # [{'entry': '<side>|<holding>|<id>', 'side', 'id', 'reason', 'state', 'held_at',
                               #   'expires_at'|None, 'root_id', 'size', 'files': [{'name','orig_path','size','present'}],
                               #   'problem': str}]  newest first; 'size' counts the files present; state is 'held',
                               #   'moving', or 'damaged'/'orphan' (no usable journal: listed, never restorable/emptiable)
                               #   0.3.0: 'emptiable' (state 'held' and a private holding folder); 'moving' entries
                               #   can be restored, never emptied (see "Holding entries" in # 0.3.0)
def restore(self, entry: str, new_name: str = '', fingerprint: str | None = None) -> None
def empty(self, entries: list[str], fingerprint: list[str] | str | None = None) -> None
    # entries must be ones the latest held() listing returned; fingerprint: one per entry, in order
def plan_empty_entries(self, entry_ids: list[str]) -> list[dict]  # 0.2.2
    # plan_action('empty', entry=e) for each entry, in order, the same answer each (refusal, files, fingerprint);
    # each holding folder is listed once for the whole call
def action_status(self) -> dict  # {'running','op','name','phase','done','total','message','error','error_code',
                                 #  'last': {'op','ok','message','time','key','from_key'} | None}
                                 #  key = the file's new key after a rename or move (from_key the old one), else None
def cancel_action(self) -> None
```

**The plan fingerprint** (fix round 2, Codex 1 + 3). `plan_action` returns `fingerprint`: a SHA-256 over the op and
its inputs, the target, and every listed file with its size and identity (`ident`: lstat size, mtime_ns, inode,
device); for Empty over the entry's journal file list with what is present now (each Empty plan lists the entry's
holding folder afresh; changed in 0.2.2: `plan_action`, `plan_empty_entries` and `empty()` list each holding folder
once per call, however many of its entries the call plans, and share that listing only inside the call; the confirm
never reuses the dialog's listing, so what is removed is checked against the disk as it is at confirm time). The UI keeps the fingerprint and the exact inputs of the plan on screen and passes both
with the action; Confirm stays off while an input change waits for its new plan. The Library plans again at once and
refuses with `PlanChanged` (a `ValueError`, `code = 'changed'`): "The files changed since you looked: check the new
list and confirm again." The dialog then plans again, shows the new list and needs a new confirm. The operation
itself is bound too: rename, move, the copy, the hold of Delete and restore get `verify` (the plan's files with their
identity; the files found must be exactly those, unchanged, checked again right before each file moves), and Empty
gets `expect` (the confirmed files present, name + identity; checked before the first unlink). Restore's `verify`
also carries each file's confirmed destination (`dest`): a journal that now sends a file elsewhere refuses the
restore (fix round 3). Code `changed` when anything differs; nothing is changed.

Empty re-checks **each file right before its own delete** (fix round 3): on Windows it opens the file itself
(`FILE_FLAG_OPEN_REPARSE_POINT`, `DELETE` access), compares size, mtime_ns, inode and device through that handle
with the confirmed identity, and deletes that very handle (`FileDispositionInfo`), so a file swapped in after the
check is never deleted; on Linux it compares `fstatat(entry_fd, name, AT_SYMLINK_NOFOLLOW)` with the confirmed
identity, then unlinks relative to the same descriptor. A mismatch stops the Empty there (`changed`; the journal
stays, so the entry stays listed). Remaining race, accepted: on Linux a process running as the same user could swap
the file in the microseconds between that `fstatat` and the `unlink`; the holding folder is private (0700), so no
other user can, and the same user can delete the file anyway. The UI always passes the fingerprint; `None` (tests, internal use) skips only
the Library's comparison. The auto-empty does not use fingerprints: it has its own `older_than` re-check.

Rules:

- One action at a time, on one worker thread. `rename/move/delete/restore/empty` raise `ValueError` with a plain
  message when an action or a scan is running, the key is unknown, the root is `hf_cache` or disabled, the row is a
  broken link, or `plan_action` refuses. `rescan` is refused (`ValueError`) while an action runs.
- Before an action touches a file the hash queue lets go of it: queued keys of that real file are dropped, and if
  that file is being hashed the job is cancelled **and waited for** (an open handle blocks a Windows rename).
- The browser only ever sends keys, root ids, entry ids and names; every path is derived on the server.
- `actions_allowed` in a record is True unless the root is `hf_cache`, the row is a broken link, or the side's
  distro is not available.
- Index after success: rename/move keep the row (new key, path, name, folder, rel, root; header data, hash and
  hash state carried over: the bytes are the same or verified); delete removes the row; restore does not add rows
  (the next scan finds the file; the UI suggests a rescan of that root). `index.move_row(old_key, new_fields)`,
  `index.delete_key(key)`.
- Every action, its result and every auto-empty entry are appended as one JSON line to `<data dir>/actions.log`
  (time, op, side, paths, sizes, result, error). Start lines and end lines, so an interrupted action is visible.
- `Settings.holding_days: int = 30` (0 = never auto-empty), shown in Settings. A value the app does not accept
  becomes 0, not 30 (changed in 0.2.1: see below).

### As built (backend notes for the UI)

- **Blocking calls.** `plan_action`, `plan_empty_entries` (0.2.2), `rename`, `move`, `delete`, `restore`, `empty`
  (they plan first) and `held()` run the WSL agent once for a WSL file or the WSL holding folders (for Empty: once
  per WSL holding folder in the call), and may wait for the startup thread: call them off the UI loop
  (`run.io_bound`), like `add_root`.
- **Refusals.** `rename/move/delete/restore/empty` raise `ValueError` with the plan's refusal text. `rescan` raises
  `ValueError` while a user action runs (the UI's *Rescan* button must catch it; `main.py`'s start-up rescan
  begins 2 seconds after the server is up (0.13.5) and is tried again later when it meets one).
- **Auto-empty and scans.** (The auto-empty is not started at all when the settings did not read cleanly: 0.2.1.) The auto-empty shows in `action_status()` as op `auto-empty` and blocks other file
  actions while it runs, but scans may run beside it (it only touches holding folders, which scans skip).
- **Cancel** stops a copy or the hash pass before it (the partial is removed, the original stays). Other steps (a
  rename, a hold, a restore, an empty) run to their end, so a holding entry is never left half moved by a cancel.
- **`action_status()['error_code']`** is one of the agent codes above, or `busy` (the hash worker did not let go of
  the file within 120 s).
- **A cross move whose original cannot be held** after a verified copy (including a side file that changed during the
  copy) ends with an error that says both copies are there; the index keeps the source row and adds the destination
  row.
- **A copy that changes size after its final rename** (owner's decision, 2026-12-03): the source is kept and so is the
  verified copy (not held, not deleted, not indexed); the error message and `actions.log` name its path (code
  `changed`).
- **Holding usability is checked at plan time.** A dry-run hold whose holding folder does not exist yet checks that
  a private folder can be made on that drive (Windows: `GetVolumeInformationW` must report `FILE_PERSISTENT_ACLS`;
  FAT/exFAT do not). Delete is then refused up front ("This drive cannot hold deleted files (no file permissions on
  exFAT drives); delete is not available here."), and so is a cross move whose **source** cannot be held ("The
  original could not go to the holding folder afterwards, so it cannot be moved to another drive: ..."), before
  anything is hashed or copied. Same-drive moves and renames need no holding folder.
- **`held()` entries carry `note`**: "Restore needs the source '<label>' to be listed and on." when the entry's root
  is removed, off or a Hugging Face cache (restore would be refused, S1). It does not block anything: the entry is
  listed and still expires under the auto-empty. The Holding tab shows it.
- **After a rename or move** `action_status()['last']` carries `key` (the new key) and `from_key`, so the Library tab
  keeps the file selected under its new key.
- **Restore** puts back the files present in the entry; files missing from it are skipped (listed in the plan's
  warnings). Refused when none are present. When the entry folder cannot be removed afterwards (other files in it),
  the journal stays, so the entry stays listed.
- **Empty** refuses an entry (before the first unlink) when a listed file is a folder, or is a link although the
  journal recorded a regular file; a held link row (journal `is_link`) is unlinked as the link. When `os.rmdir` of
  the entry folder fails the journal is kept, so the entry stays listed.
- **Journal updates** (`moving` -> `held`) replace the entry's own journal with `os.replace` (temp file, fsync); model
  files only ever move with `rename_noreplace`.
- **Holding folders listed by `held()`:** Windows `<drive>:\.rulz-model-trash` for the drive of every Windows root,
  by its path or by where a junction leads (or `RULZ_ML_HOLDING_WIN`); WSL `~/.rulz-model-trash` plus `/mnt/<x>/.rulz-model-trash` for every WSL root under
  `/mnt/<x>`, by its path or by where a link leads (or `RULZ_ML_HOLDING_WSL`), and every folder in
  `holding-folders.json` (0.13.2: the holding folders used before, whose drive may have no source now). A mapped network drive on Windows has no holding folder either.
- **Side files with a case-variant sibling model** (`flux.safetensors` and `FLUX.safetensors` on Linux): the side
  files count as shared and stay.
- **Case-only renames** work on Windows; on WSL's `/mnt/<x>` (drvfs, case-insensitive) they are refused as
  `exists` (kept so: owner's decision 2026-12-03). Checked on this PC (2026-12-03): on drvfs `renameat2(RENAME_NOREPLACE)` answers `EINVAL` for a new name
  (the link fallback runs and works) and `EEXIST` for an existing one; mtimes read through `/mnt/c` equal the
  Windows ones to the nanosecond.
- **Hash hold-off** keeps the file blocked in the hash queue until the action ends, so a scan's auto-hash cannot
  queue it again in between.
- **A link with a relative target** (`x.safetensors -> ../blobs/y`) is not moved to another folder (it would point to
  the wrong place there); renaming it in its folder is allowed.
- **Empty and auto-empty** run one operation (one agent run on WSL) per entry, so a long list cannot outlast the
  agent's idle timeout or the Windows command-line length. (Changed in 0.2.2: in batches of at most 25 ids; see "Empty
  in batches" below.)

## `hostcheck.py`

Besides the Host header, an `Origin` header that is present must name an allowed host (same `allowed()` rule) for
websocket and HTTP requests; otherwise 403 / websocket close 1008. Requests with no `Origin` header pass as before.

## UI (0.2.0)

- Detail panel: *Rename*, *Move*, *Delete* (disabled with a tooltip when `actions_allowed` is False; HF cache says
  "Hugging Face cache files are look-only").
- Each opens a dialog that first shows `plan_action`'s result: every file with its size, the target, warnings, and the
  refusal (no OK button then). Delete's dialog says the file goes to the holding folder, frees no space yet, and is
  removed for good after `holding_days` days.
- A progress bar with *Cancel* while an action runs (cross-side copies take minutes; two passes).
- Duplicates tab: *Delete this copy* on each copy (same dialog), never on the last remaining copy of a group.
- New **Holding** tab (both sides): entry, original path, size, reason, held date, "removed for good on <date>",
  problem text; *Restore* (with a new-name field when the original name is taken) and *Empty* per entry and *Empty
  all*, each behind a confirm dialog listing files and the total size, saying it cannot be undone. (Changed in 0.2.1:
  *Empty all* skips entries that cannot be emptied, and damaged or orphan rows have both buttons off; see below.)
- Settings: "Keep deleted files for N days (0 = until I empty them)".

# 0.2.1: safety fixes

0.2.1 changes no file action. It makes the app stop doing anything destructive or wasteful when its own state is not
trustworthy: settings that cannot be read, a damaged index, a second copy of the app, a hash queue that forgets paths,
a scan that holds the database too long, and a Civitai run that gives up on a busy server. Where this part and an
older part differ, this part is right.

| File | What changed |
| --- | --- |
| `instance.py` (new), `main.py` | one running copy per data folder; the port check runs before the `Library` is built |
| `config.py`, `service.py`, `ui/app_page.py`, `ui/settings_tab.py` | `read_settings`, the inert state, the backup, the two ways out, notices |
| `index.py`, `service.py`, `ui/app_page.py` | a damaged index is detected and moved aside; `upsert_files`; a new row takes the hash of its real file |
| `ui/actions.py`, `ui/holding_tab.py` | `plan_empty`: *Empty all* skips what cannot be emptied |
| `hashing.py`, `service.py` | a job always releases its path; `start(keys, root_ids)`; a finished hash is stored with retries |
| `service.py` (`_scan_worker`) | scan records are written in short batches |
| `civitai.py`, `service.py`, `ui/settings_tab.py` | `CivitaiError.code` / `retry_after`, waits on 429 / 503, `stopped`, a status line |
| `service.py` (`_join`), `sources.py` | Linux host: slashes for this machine's own files; `_forbidden` accepts `os.sep` |
| `tests/conftest.py` | every test gets a temp home folder |

## One running copy (`instance.py`, `main.py`)

```python
LOCK_NAME = 'app.lock'
class AlreadyRunning(Exception)
class InstanceLock:  fd: int; path: Path; close() -> None
def acquire(folder) -> InstanceLock | None   # raises AlreadyRunning; None = the lock file cannot be opened or locked
def release() -> None                        # tests only: drops the lock this process holds
```

`acquire` opens `<folder>/app.lock` (created if missing) and takes an exclusive, non-blocking lock that the operating
system holds on that open handle: `msvcrt.locking(fd, LK_NBLCK, 1)` on Windows, `fcntl.flock(fd, LOCK_EX | LOCK_NB)`
elsewhere (`flock`, so a second open in the same process is refused too). The handle stays open for the life of the
process (`instance._held`); the OS drops the lock when the process ends, also after a crash. The file is never deleted
and its existence means nothing; only the lock counts. Only `errno` values in `HELD_ERRNOS` (EACCES, EDEADLK,
EAGAIN, EWOULDBLOCK) mean "another handle holds it" and raise `AlreadyRunning`. A lock file that cannot be opened, or a
file system that cannot lock it, returns `None` with a logged warning: the app goes on without a lock.

`main()` order:

1. `config.data_dir()`, then `instance.acquire`.
2. `AlreadyRunning`: another copy uses this data folder. `config.read_settings` (reads only) gives the port; then
   `_find_running(host, port) -> int | None` looks for a running copy on that port and the next 29
   (`_port_candidates`, never above 65535), asking again for up to `RUNNING_WAIT` = 10 s in rounds of `ROUND_TIME` = 2 s
   because the first copy may still be starting. The settings port is asked first in every round; another port is asked
   only when something listens on it. Found: print "already running at <url> - opening it.", open the browser unless
   `--no-browser`, return. Not found: print that a copy is running or starting for this data folder but did not answer,
   and `sys.exit(1)`. **No `Library` is built in this branch**: nothing is scanned, hashed or emptied by a second copy.
3. `acquire` returned `None`: log a warning, go on.
4. Port check (unchanged rules, now **before** `Library()`): the port busy and answering the ping = a copy with another
   data folder: open it and return; else the first free port among the next 29. Then `Library()` and `rescan()` as before.

## Settings that cannot be read (`config.py`, `service.py`)

```python
@dataclass
class SettingsStatus:
    state: str                 # 'ok' | 'missing' | 'unreadable' | 'damaged' | 'invalid'
    detail: str = ''           # the error text
    invalid_fields: list[str]  # names of known keys whose value was not accepted
    backup_at: float | None    # mtime of a clean settings.json.bak, else None
    backup_state: str          # 'none' (definitely not there) | 'ok' | 'damaged' | 'invalid' | 'unreadable'
    backup_exists -> bool      # property: backup_state != 'none'
    problem -> bool            # property, see below
    first_start -> bool        # property, see below

def read_settings(folder=None) -> tuple[Settings, SettingsStatus]   # no side effects: never moves or writes a file
def load_settings(folder=None) -> Settings                          # read_settings(...)[0]; changes nothing on disk
def read_backup(folder=None) -> tuple[Settings, bytes, float] | None  # the backup's settings, bytes, mtime when it reads as 'ok'
def backup_path(folder=None) -> Path                                # settings.json.bak
def ensure_backup(folder=None) -> None
def settings_use_backup(folder=None) -> Path | None                 # ValueError when there is no clean backup now
def settings_reset(folder=None) -> Path | None
```

**States.** `missing`: only from `FileNotFoundError` on the first try while no directory entry is there either
(`os.path.lexists` is false; never from `path.exists()`). `unreadable`: any other `OSError`, after `READ_TRIES` = 5
tries `READ_RETRY_DELAY` = 0.3 s apart (a file that was there and then vanishes is `unreadable`, not `missing`; so is
a link whose target is missing). `damaged`: not UTF-8/JSON, or not a JSON object. `invalid`: a JSON object in
which a key the app knows is present with a value it does not accept: `host` or `wsl_distro` not a string, `port` not
an int in 1..65535, `dark`, `hash_auto` or `civitai_auto` not a bool, `holding_days` not an int in 0..36500 (a bool
does not count), `roots` not a list or an entry that `Root.from_dict` rejects. Unknown and absent keys are fine (a file
with no `holding_days` key is `ok`: 30). Each invalid field falls back to its default, **except `holding_days`, which
becomes 0 (never)**: an unreadable number of days must not turn the permanent removal on (`settings_from_dict` does
the same). A repeated root id is dropped silently and is not a problem. (Changed in 0.2.2: it is still dropped and
still not a problem, but logged and named once on the Settings tab; see "Smaller fixes" in `# 0.2.2`.)

**`SettingsStatus.problem`** is true for `unreadable`, `damaged`, `invalid` with `roots` among the fields, and
`missing` while **any backup file exists**, clean or not (a backup proves this is not a new install, and a first start
would save the defaults over it). The backup counts as absent only on a definite `FileNotFoundError` with no
directory entry there (`os.path.lexists` is false); a backup that is there but held by another program, or that is a
link whose target is missing, is `unreadable` and counts as existing.
**`first_start`** is true for `ok`, and for `missing` with no backup file at all; never for `invalid`, which only the
user's own action may rewrite.

**The inert state.** `Library.__init__` reads the file with `read_settings` (settings injected as `Library(settings=...)`
count as `ok`, with no backup written). When `status.problem` is true the Library is **inert for the life of the
process** (`_inert`):

- in-memory settings are `Settings(roots=[])`;
- nothing is written: `save_settings`, `update_settings`, `set_wsl_distro`, `set_root_enabled`, `add_detected_roots`,
  `add_root`, `remove_root` and `detect_roots` raise `ValueError(Library.SETTINGS_PROBLEM)`; so do `rescan`,
  `start_hashing`, `civitai_lookup`, `civitai_lookup_all`, `plan_action` and through it `rename`, `move`, `delete`,
  `restore`, `empty` (`_plan` and `_check_idle` refuse first). `_start_hash` returns without queueing;
- no first-start detection, no automatic emptying, no scan, no hashing, no Civitai run; the startup thread still
  resolves the WSL distro but does not call `_sync_wsl_rows` (no index row is dropped);
- `held()` reports with `days = 0`, so no entry shows a removal date (the real number of days is not known);
- the index is opened with `repair=False` (below), and `notices()` is empty (the settings banner says it all).

**When the automatic emptying may run** (`_may_auto_empty`): only when the status is `ok` (a clean file, or injected
settings) and the Library is not inert. Not for `missing`, `invalid`, `unreadable` or `damaged`, and not when a backup
stood in. Neither `Library._auto_empty` nor the thread that starts it runs otherwise (a warning goes to `app.log`).
The first-start detection runs only when `settings.roots` is empty and `status.first_start` is true and the Library is
not inert.

**`state == 'invalid'` without `roots`**: usable and changeable, but no automatic emptying and no first-start
detection in this run. The page shows a notice naming the fields. When `holding_days` was one of them the Settings tab's
days field treats a save of the shown value (0) as the user's confirmation and rewrites the file; the next start
reads it as `ok`. That holds until the first successful settings save of the run, on any page
(`settings_status()['rewritten']`: every settings writer saves through `Library._write_settings`, which sets it; the
whole file is then written from memory, so every field in it is valid). `state`, `invalid_fields` and `auto_empty`
stay as they were read at start.

**The backup.** `save_settings` writes `settings.json` (temp file, flush, `os.fsync`, `os.replace` with the existing
retry), then `settings.json.bak` with the same bytes the same way; a failed backup write is logged and never fails the
save. `ensure_backup` runs on a start whose state is `ok` (not for injected settings) and writes the backup when it is
missing or differs. A damaged or invalid `.bak` is never used (`read_backup` returns `None` unless it parses as `ok`).

**Library methods (new).**

```python
def settings_status(self) -> dict
    # {'state','detail','invalid_fields','backup_at','backup_roots','backup_holding_days','problem','resolved',
    #  'auto_empty': bool, 'index_damaged': bool, 'backup_exists': bool, 'backup_state': str, 'rewritten': bool}
    # backup_roots / backup_holding_days: folder count and days of a clean backup (inert only), else None
    # index_damaged: inert only; the index looked damaged or could not be checked and was left alone
    # rewritten: a settings save went through in this run
    # resolved: '' | 'backup' | 'reset' once the user picked a way out (a restart is needed)
def settings_use_backup(self) -> None   # only when inert; the bad settings.json is kept as settings.json.broken-<YYYYmmdd-HHMMSS>
def settings_reset(self) -> None        # same, and the new settings.json holds only {"holding_days": 0}
def notices(self) -> list[dict]
def dismiss_notice(self, notice_id: str) -> None   # per process, not per page
```

The two ways out exist only in the inert state and only once (`ValueError`: "nothing to repair", "Already done:
restart"). `unreadable` offers neither (`ValueError`: close the other program and start again; nothing was changed).
Both write the new `settings.json` to a temp file first and swap it in with `os.replace`, so there is never a moment
without a `settings.json`; the old file is first kept under `settings.json.broken-<time>` (a hard link, else a copy;
a taken name gets `-2`, `-3`, ... and is never overwritten; nothing to keep when the file was missing, also where the
file system refuses hard links). A failed swap removes the kept copy again, and the temp file is removed on every
failure; the swap is retried on `PermissionError` like every settings write. `use_backup` refuses when there is no
clean backup, and leaves the backup file as it is.

**`reset` and the backup.** Before it writes anything, `reset` copies whatever backup file exists (clean, damaged,
invalid or unreadable, with or without a `settings.json`) to `settings.json.bak.broken-<time>`: a hard link first
(on Windows that works even while another program holds the file, when reading, copying and renaming all fail), else
a copy of the bytes. **The backup keeps its own name.** A backup that vanished, or that is a link whose target is
missing, is nothing to keep. When no copy can be made for another reason, `ValueError` ("The backup of the settings
could not be kept aside ...") and nothing is changed. If writing the new `settings.json` then fails, the copy is
removed again. Two rules follow: after any way out, failed or not, a folder that had a `settings.json` or a backup
still has at least one of them (with neither, the next start would be a new install with the 30-day default); and no
way out discards earlier settings content without a copy next to it. The next clean start's `ensure_backup` replaces
`settings.json.bak` by temp file + `os.replace`, which leaves the hard-linked copy with the old bytes.

**Neither takes effect in the running process**: the page says to restart, and everything
normal (detection, backup read, emptying) happens at the next start, which reads a file the user confirmed. `reset`
writes `holding_days: 0` and not an empty file: an empty file would bring back the default of 30 days, and the start
after next would empty on it. The folders are then detected again on that next start; automatic removal stays off until
the user sets the days on the Settings tab.

**UI.** `ui/app_page.py` renders, above the tabs and from `settings_status()` and `notices()` (the page's timer
refreshes it): for `problem` an `rz-banner err` naming the state, saying nothing was removed or changed, with the
buttons "Use the backup from <date>" (only when `backup_at` is set; the confirm shows the folder count and days of
the backup) and "Start with default settings", each behind a confirm dialog; after either, an `rz-banner info`
"Restart RulZ Model Library."; for `unreadable` only the instruction to close the other program. For `missing` the
title names the backup's date when it is clean, else "The settings file is missing, and its backup could not be read."
with only "Start with default settings". Whenever the backup's state is `unreadable` (with a missing, damaged or
invalid `settings.json`), a line says the backup could not be opened and advises closing the other program and
starting again, because a restart may make the backup usable. The confirm dialog of "Start with default settings"
says that a copy of the backup is kept as `settings.json.bak.broken-<date>` whenever a backup file exists. For
`invalid`
without `roots` an `rz-banner info` naming the fields (closable per page). While `problem`, *Rescan* and *Hash all* are
off, and every control of the Settings tab is off (with a banner at its top).

## A damaged index (`index.py`, `service.py`)

`Index(path, repair: bool = True)`. `Index._open` checks the file before the schema script runs. The check
(`_probe`) is `PRAGMA quick_check` on a **read-only** connection (`file:...?mode=ro`, timeout `PROBE_TIMEOUT` = 5 s;
closing a read-write connection to a damaged file would make SQLite delete its `-wal` and `-shm`, which are to be
kept). Result `ok`, `damaged` or `unknown` (no file, or the check could not run for another reason: the read-write
open then checks as well).

- **Damage** is SQLite's "not a database" (error code 26) or "malformed" (11) (`_is_damage`; `sqlite_errorcode` on
  Python 3.11+, else the message text `file is not a database` / `malformed`), or a `quick_check` answer other than
  `ok`. **Never damage:** "database is locked", "unable to open database file", "disk I/O error", "readonly": those
  are raised as they were and the app does not start.
- **Second check.** A damaged answer is checked again on a fresh connection (this PC has had unreliable reads). If the
  second check is clean the index is used and a warning is logged; the file is not moved.
- **Damaged twice:** the file is moved aside, never deleted: `index.sqlite` to `index.sqlite.broken-<YYYYmmdd-HHMMSS>`,
  `-wal` to `...broken-<time>-wal`, `-shm` to `...broken-<time>-shm`. A taken name gets `-2`, `-3`, ... after the time.
  All connections are closed first (Windows cannot rename an open file). If one rename fails, the ones done are undone
  and `IndexMoveError` (an `OSError`) is raised: nothing else changes. Then a new index is created and
  `Index.rebuilt = {'reason', 'kept': <path of the kept file>, 'at': <unix time>}` (None otherwise).
- **`repair=False`** never moves or rebuilds: a damaged file raises `IndexDamaged` and nothing on disk changes (the
  read-only check leaves `-wal` and `-shm` alone). A file that exists but that the read-only check could not verify
  (`unknown`) raises `IndexDamaged` too and is **not** opened read-write. Only a file the check called `ok` is opened
  (read-write, as usual), and a missing file is created empty. The Library uses `repair=False` while inert: on
  `IndexDamaged` it runs on an empty scratch index in a temp folder (removed in `close()`),
  `settings_status()['index_damaged']` is true, and the page says the index could not be checked or looks damaged and
  is checked again at the next start.
- **Consequences.** Every hash is gone: with `hash_auto` the next scan hashes everything again, otherwise *Hash all*
  does. Stored Civitai answers are gone and are fetched again when `civitai_auto` is on. `notices()` returns one
  `{'id': 'index-rebuilt', 'kind': 'info', 'reason', 'kept', 'at', 'civitai_auto', 'hash_auto'}` until
  `dismiss_notice('index-rebuilt')` (the page shows an `rz-banner info` naming the kept file). Not in 0.2.1: salvaging
  hashes from the damaged file, and damage that appears while the app runs (the next start catches it).

## "Empty all" with entries that cannot be emptied (`ui/actions.py`, `ui/holding_tab.py`)

What the Library refuses to delete is unchanged. `Library.empty` still plans every id again (since 0.2.2 with one
listing per holding folder for the confirm) and refuses the whole call at the first unusable one, so the UI sends only
usable ids.

```python
def plan_empty(library, entry_ids: list[str], names: dict[str, str] | None = None) -> dict
# {'ok', 'refusal', 'files', 'target', 'cross', 'needs_hash', 'warnings',
#  'fingerprint': [one per usable entry, in order], 'entry_ids': [the usable ones, in order],
#  'skipped': [{'entry', 'name', 'reason'}], 'title'?, 'summary'?}
```

It runs `library.plan_empty_entries(entry_ids)` when the library has it (0.2.2: one call, each holding folder listed
once, the same answer per entry as `plan_action`; an exception from it, or a list of the wrong length, counts as a
refusal of every entry), else `library.plan_action('empty', entry=...)` per entry (an exception counts as a refusal of
that entry), keeps the entries that
are `ok` and collects the others in `skipped`. `ok` is true when at least one entry is usable; then `title` is "Remove
for good" (one) or "Remove N held entries for good", and with skipped entries `summary` is "N of M held entries will
be removed for good. ...". With none usable `ok` is false and `refusal` is the entry's own reason for a single entry,
else "None of these held entries can be removed." The confirm calls `library.empty(plan['entry_ids'],
plan['fingerprint'])`, never the list the dialog was opened with. `PlanDialog.render` shows `summary`, the title from
the plan, and a "Left as they are (n)" list of the skipped names and reasons. Every count shown is the number that will
really be removed.

Holding tab rows: for `state` `damaged` or `orphan`, *Restore* and *Empty* are off with `problem` as the tooltip.
(0.3.0: *Empty* is also off, *Restore* on, for any entry with `emptiable` false, such as one stuck in `moving`: tooltip
"The move into holding did not finish: use Restore.", or the `problem` text otherwise.) The
date line says "Not removed automatically" when the state is not `held` or there is a `problem` (the automatic emptying
skips it), else "Removed for good on <date>" or "Kept until you empty it".

## Hash queue (`hashing.py`, `service.py`)

- **A path is released on every way out of a job.** `_run` pops the job's key from `_pending` and `_rows_real` and
  frees `_pending_real[real_path]` in the `finally` (when it still names this key), whatever the job did: skipped (row
  gone, no WSL distro), failed, cancelled or done. Before, a skipped job left the path reserved and `start()` ignored
  that file until restart.
- **`HashQueue.start(keys: list[str] | None = None, root_ids: set[str] | None = None) -> int`.** With `keys=None` it
  queues the files without a current hash (no hash, `stale` or `error`) whose `root_id` is in `root_ids` (None = every
  file). Explicit `keys` are queued as given, whatever their source. `Library.start_hashing(None)` and the hashing
  after a scan pass the ids of the roots that are turned on (`_enabled_ids()`), so files of sources that are off are not
  hashed.
- **A finished hash is not thrown away for a lock.** `_store_hash(side, real, result)` calls `index.set_hash`; on
  `sqlite3.OperationalError` whose text contains "locked" or "busy" it waits `LOCK_RETRY_PAUSE` = 2.0 s and tries again,
  at most `LOCK_RETRIES` = 5 times; the wait ends at once when the queue is closed, and then the caught error is
  raised without another `set_hash` call. Any other error is raised at once.
- **In `_run`'s failure branch:** when the queue is closed the error is only logged and **not** written to the row
  (the file hashed fine; shutdown cut the write short, so the row stays as it is and the file is hashed at the next
  start). When the write of the error (`set_hash_error`) itself fails, that is logged and the worker goes on with the
  next file; the queue still ends normally and the after-hashing hook runs.
- **A new row takes the hash of its real file.** `Index.upsert_file`, when no row with the record's `key` exists, looks
  for another row with the same `side` and `real_path` (the record's, else its `path`) in state `done` with a
  `sha256` whose `sha_size` / `sha_mtime` match the record's `size` / `mtime` by `same_stat`. If one exists the new row
  takes its `sha256`, `sha_size`, `sha_mtime` and state `done`; otherwise it starts without a hash. A row whose key
  exists behaves as before.

## Scan commits (`service.py` `_scan_worker`, `index.py`)

```python
Index.upsert_files(recs: list[dict], scan_id: int) -> None   # one short transaction: BEGIN IMMEDIATE, all rows or none
service.SCAN_BATCH = 50; service.SCAN_FLUSH_SECONDS = 0.5
```

The scan no longer keeps one write transaction open across the files. `emit` appends the record to an in-memory batch
and writes the batch (`upsert_files`) when it holds `SCAN_BATCH` records or `SCAN_FLUSH_SECONDS` have passed since the
last write. The write lock is taken first (`BEGIN IMMEDIATE`), so the old hash a row carries over is read under it, and
it is never held while the next file's header is read: the hash thread can always write. A batch is cleared only after
its write went through. After a root's walk ends, by completion, cancel or exception, the batch is written **before**
`finish_root`, which deletes the rows of the root that this scan did not see: an unwritten record would lose its row and
its hash. A final write that fails is added to `scan_status()['errors']` and marks the root incomplete (the old rows
stay and `finish_root` is not called).

## Civitai runs (`civitai.py`, `service.py`, `ui/settings_tab.py`)

```python
class CivitaiError(Exception):  # (message, code: int | None = None, retry_after: float | None = None)
```

`fetch` raises `CivitaiError` with `code` = the HTTP status for an HTTP error (404 is still `not_found`), and
`retry_after` = the numeric `Retry-After` header in seconds (0 or more) for 429 and 503 only, else None. A
`http.client.HTTPException` is a `CivitaiError` with no code (it used to escape).

`_civitai_worker`, per file:

- **429 or 503** waits and tries the same file again, at most **3 times**: `min(retry_after, 300)` seconds when the
  header was given, else 30, 60 and 120 s. The wait is `self._shutdown.wait(wait)`, so `close()` ends it at once (the
  file is then not counted). The **4th** slow-down answer for one file stops the run, with that file counted as an
  error and as done.
- Any other `CivitaiError`, or any other exception from one lookup: one error, the next file. **Five failures in a
  row** (a success resets the count) stop the run; the file that was the fifth is counted done.
- **`civitai_status()['stopped']`** is `''` while all is well (reset at the start of each run) and otherwise a plain
  sentence: "Civitai asked to slow down three times. The lookup stopped; start it again later.", "Five lookups in a row
  failed. The lookup stopped; check the internet connection and start it again.", or, for an exception before the
  per-file loop (for example the index cannot be read), "The lookup stopped because of an error in the app. The details
  are in app.log." (not set while the Library is closing).
- **Status line.** The Settings tab polls `civitai_status()` every second: while running "Looked up X of Y" (with ", N
  failed"), after a run that stopped the `stopped` sentence in the warning style, else nothing. While the Library is
  inert the button is off.

## Linux host

`Library._join(side, folder, *parts)` joins with `posixpath` when the side is `wsl` **or the host is not Windows**
(`fsops.IS_WINDOWS` false), else `ntpath`: side `win` on a Linux host is this machine's own file system. Only `_join`
changed; the other `ntpath` uses for side `win` (`service.py`, `scan.py`) were not touched. `sources._forbidden` also
accepts `os.sep` after a forbidden folder.

## Tests

`tests/conftest.py` gives every test a temp data folder, a temp `HOME` / `USERPROFILE` (never this PC's real home,
Hugging Face cache or `~/.config`), and no real trainer, LLM Suite or Hugging Face settings. A test that builds a
`Library` without injected folders must stub `sources.detect_roots`. Tests that need a Windows host (a Windows to WSL
copy needs a drive-letter path) and one that needs a case-insensitive file system are skipped elsewhere.

**Known open items, for 0.2.2:**

- (Fixed in 0.2.2: `tests/test_review_fixes2.py::test_codex2_a_partial_replaced_by_another_file_is_left_alone`
  failed on Linux; see "A partial copy's identity" in `# 0.2.2`.)
- (Fixed in 0.2.2: on a Linux host `_norm_path('win', ...)` lower-cased paths, so two folders that differ only in
  case counted as one source; see "Smaller fixes" in `# 0.2.2`.)
- (Fixed in 0.2.2: a read-only `settings.json` on Windows made a way out fail and could leave an extra
  `settings.json.broken-<time>` hard link behind; see "Smaller fixes" in `# 0.2.2`.)
- The second-copy search asks the settings port always, but the other 29 ports, and the check for a copy with another
  data folder, still skip a port that looks free; on Windows that misses a copy started with `--host 0.0.0.0`.
- (Changed in 0.2.2: a duplicate folder id in `settings.json` is still dropped, but named once on the Settings tab.)

# 0.2.2: speed and small fixes

0.2.2 makes the app faster where the 2026-12-08 audit measured it slow, and fixes the small bugs that audit found. It
adds no feature except a *Rebuild index* button. No rule of `# 0.2.1: safety fixes` is weakened. Where this part and
an older part differ, this part is right.

## A partial copy's identity (`fsops.py`, `fileops.py`, `wsl_agent.py`, `service.py`)

**The identity of a partial is `(st_dev, st_ino, gen)`.** `gen` is the inode generation number, read with the Linux
`FS_IOC_GETVERSION` ioctl (`_IOR('v', 1, long)` = `0x80087601` on 64-bit Linux; computed for the CPU families with the
generic ioctl layout: x86, ARM, RISC-V; elsewhere no generation is read). The request is sent on Linux only
(`fsops.IS_LINUX`): on another POSIX system (macOS, BSD) the same number may mean something else, so no generation is
read there and device and inode decide, as on Windows. It is `None` where the file system keeps none: on Windows always (the file is never opened for it, and `fcntl` is not imported there), and on Linux when the
ioctl answers `ENOTTY`, `EOPNOTSUPP` (`ENOTSUP`) or `ENOSYS` (tmpfs, WSL's drvfs `/mnt/<x>`, 9p). Why: ext4 gives a
file made at a name right after an unlink the inode number of the file just removed (measured 20 of 20 in WSL), but
always a new generation (20 of 20 different); tmpfs, drvfs and NTFS did not reuse the number (0 of 20).

- **At creation** (`copy_verify`, right after `open(partial, 'xb')`): `fstat` and the generation are read from the
  open descriptor (`fsops._made_ident`). Any failure to read the generation gives `None` (the worst case is a partial
  left behind and named in the error). The triple is reported with `notify('partial-created', partial, ident)` and
  returned as `ident`.
- **At removal** (`remove_partial(path, ident)`): `os.lstat` (missing: `True`; not a regular file: `invalid`, left
  alone); device and inode must match; then, on Linux only, the file is opened `O_RDONLY | O_NOFOLLOW | O_NONBLOCK |
  O_CLOEXEC`, `fstat` must show the same device and inode as the `lstat`, and the generation is read from that
  descriptor (`fsops._generation_of`). Only `ENOTTY`, `EOPNOTSUPP`/`ENOTSUP` and `ENOSYS` from the ioctl mean "no
  generation here"; any other error of the open, `fstat` or ioctl leaves the file alone (`changed`, "could not be
  checked to be the partial copy this action made"). Then all three are compared, `None` meaning "this file system
  keeps none":
  - the file system gives a generation and the request carries the same one: removed;
  - the file system gives one and the request carries none or another one: left alone (`changed`);
  - the request carries one and the file system now reports none: left alone (`changed`);
  - both `None`: device and inode decide, as before.
  A `(st_dev, st_ino)` pair (an older caller) reads as gen `None`, so on ext4 it never removes anything.
- **The copy's own rollback** (`op_copy`) passes the identity `copy_verify` returned. A committed copy renamed back to
  its partial name keeps its inode and generation (a rename, or the link + unlink fallback, keeps the inode), so the
  identity still holds; it is reported again with `partial-created` and the same triple.
- **Across processes** (a killed WSL helper, cleaned up by the app): the agent's `partial-created` line carries `dev`,
  `ino` and, only when the generation is an int (not a bool), `gen`; a generation that is neither an int nor `None`
  sends no identity at all. `fileops.run_wsl` turns them into the triple
  (`gen` `None` when absent; no identity at all without int `dev` and `ino`, or with a `gen` that is there but not an
  int: such a line never lets device and inode decide). `Library._do_copy` keeps
  the triple as given; `Library._cleanup_after_copy` sends `cleanup-partial` with `dev`, `ino` and `gen` when it has
  one. `fsops.run_op`'s `cleanup-partial` builds the triple: `gen` absent means `None`; `gen` present but not an int
  (a string, a float, a bool, `null`, a list) means the request has no identity at all, and the file is left alone.
  `dev` and `ino` must be ints (bools are refused).

Not fixed, accepted: on a file system with no generation number that reuses inode numbers right away (overlayfs in a
container, FAT/exFAT, network or FUSE file systems), device and inode still decide; the partial's name holds a random
48-bit operation id, so another file at that exact name is unlikely. A file system whose ioctl answers another error
(for example `EINVAL`) counts as "cannot check": its partials are never removed automatically (they are named in the
error). The window between the check and `os.unlink` stays, as for Empty.

## A folder that cannot be listed (`fsops.side_files`)

When `os.scandir` of the model's folder (or reading its entries) raises `OSError`, `side_files` raises `OpError('os',
'The folder of this file cannot be read (<folder>: <reason>), so its side files cannot be checked. Nothing was
changed.')` instead of answering "no side files" (which let a rename, move, copy or delete go ahead with the model
alone and leave its side files behind). Rename, move, copy and hold refuse with it, in the dry run (the confirm dialog
shows it as the refusal) and in the real run, on both sides (the WSL agent answers an error line with code `os`).
Nothing changes: no file moves, no target folder is made, and `hold` lists the side files **before** it may create the
holding folder. A folder that lists fine without side files is unchanged; a single entry whose type or `lstat` cannot
be read while the folder lists is still skipped. The code is `os` because the UI acts only on `changed` (plan again)
and `mismatch` (hash again), and `cross` would make a move plan fall through to a copy plan. When the folder becomes
unreadable between a verified cross copy and the hold of the original, the message reads "Copied and verified, but
the original could not be moved to the holding folder (... Nothing was changed.). Both copies are there now."

## GGUF reader (`headers.py`)

A GGUF string array (a tokenizer's vocabulary or merges) is walked from blocks of 1 MiB (`GGUF_BLOCK`) held in memory:
the 8-byte length fields are taken from the block, and a new block is read only when the next length field is not
inside it, instead of a read and a seek per string. Results and errors are unchanged: a length field cut short, or a
string that ends past the end of the file, is `GGUF header is cut off`; a string that ends past `GGUF_BUDGET` stops the
read with what it has (the file position is the same as before); an array that ends exactly at `GGUF_BUDGET` is not
past it. Fixed-size arrays are still skipped with one seek; nested and unknown array types still raise `unsupported
GGUF array of type N`. Still stdlib only, Python 3.8 compatible. `tests/test_022_gguf_reader.py` compares the new
walker with a copy of the old loop on generated files cut at many positions around every block edge.

## WSL rescan reads only what changed (`scan.py`, `wsl.py`, `wsl_agent.py`, `headers.py`)

- A WSL root the index already has rows of is scanned in two passes. **Pass 1**: the helper command `scan-list` walks
  the root (same walk and order as `scan`) and prints every file line without a header (path, size, mtime, is_link,
  real_path, format, error = only the broken-link message), the same error lines and the same `done` line.
- The app applies the Windows skip rule to each listed file (`scan._unchanged`): an index row exists, the file lists
  without error, the row's header was read fine (`header_ok`) and size and mtime equal the row's (`same_stat`). Such a
  file's record is built from the row (kind, base model, meta, tensor count, sig). A broken link is recorded as `scan`
  records it.
- **Pass 2** runs only when some file needs its header: `scan-headers` reads one JSON line per file on standard input
  (`{"root", "path"}`; never on the command line, one per line because names can hold newlines), reads all of its
  input before it prints, then looks at each file fresh with the walker's own per-file rules
  (`headers.model_file_item`) and prints the same file line `scan` prints, with that moment's size, mtime and header.
  A file that is gone by then, or that is reached through a folder that is a link now (the walk does not follow
  folder links), prints nothing. Both passes print a progress heartbeat, so the idle and stall timeouts work as
  before.
- A root without rows (the first scan), or one whose index cannot be asked, is scanned in one pass with `scan`.
- The root counts as complete only when pass 1 and (when it ran) pass 2 both end with `done`, no error line was
  printed and no cancel happened. After a pass 1 that did not finish, pass 2 is not run and the changed files' rows
  are left as they were. A cancel in either pass ends the scan incomplete.
- The index after a rescan equals what a one-pass rescan leaves, with the blind spot the Windows side always had: a
  file whose content changed with the same size and mtime keeps its old row. As with any scan, each file is looked at
  once; a change after that is seen by the next scan.
- `wsl.run_agent(..., input_data=bytes)` writes the bytes to the helper's stdin from a thread of its own and closes
  it; not together with `cancel_grace`.

## A hash belongs to the file that was read (`hashing.py`, `wsl_agent.py`)

A hash is checked against the file that was opened: size and mtime from `fstat` of the handle before and after the
read, and the path must still name the same file (`os.path.samestat`: device and file index) before and after. Else
the hash is refused with "the file changed while it was hashed". Before, a file renamed over the path during the read
(same size and mtime) got the hash of the old bytes. Applies to the Windows hash (`HashQueue._hash_windows`) and the
WSL helper (`cmd_hash`).

## Empty in batches (`service.py`, `fsops.py`, `ui/actions.py`)

What is removed, and every check before it, is unchanged; only the number of helper starts changes.

- **Planning.** `plan_action`, the new `plan_empty_entries(entry_ids)` (used by the Empty all dialog) and `empty()`
  list each holding folder once per call and share that listing only inside the call (a failed listing refuses each
  entry of that folder with the same text, without asking again). The confirm (`empty()`) lists again itself, never
  reusing the dialog's listing, and still refuses the whole call at the first unusable entry with its own reason.
- **Removing.** Empty and the auto-empty remove in batches, one operation (one agent run on WSL) per batch of at most
  25 ids of one holding folder; on WSL each request (the one JSON argument, quoted as it goes on `wsl.exe`'s command
  line) is also at most 8,000 characters; an entry whose own request is longer goes alone, with its whole `expect`.
  The rest of the command line (`wsl.exe -d <distro> --exec python3 -B <helper> fileop`) adds a few hundred, so a
  batch stays far under Windows' limit of 32,767 characters; 8,000 is a margin, not that limit. Each id still carries its own
  `expect` (Empty) or the `older_than` re-check (auto-empty), checked at the moment of deleting.
- **One id at a time inside a batch.** The operation empties and reports each id on its own and reports progress
  after each id, so the agent's stall timer runs per entry; one id's error of any kind never stops the others (an
  error other than the agent codes is reported for that id as "bad request: ...", code `invalid`).
- **A batch that fails as a whole** (the helper did not answer, timed out or was killed) gives each of its ids that
  error, and the next batch still runs; an id the operation did not answer for counts as not emptied ("No result came
  back for this entry: refresh the Holding tab."). Such a batch is not tried again id by id: a dead or stuck helper
  would only fail again, each time after its own timeout. Nothing is removed that was not confirmed: an entry not
  emptied stays held, and the next Empty or auto-empty tries it again. (0.3.0: an Empty by hand of a `held` entry
  with files missing removes what is there, then the journal, so a half-finished Empty can be retried; the
  auto-empty leaves an entry with files missing alone. An entry stuck in `moving` is not emptied, see
  0.13.8 for the one exception.) An entry the helper removed just before it
  died is reported as not emptied; the Holding tab's next listing shows it gone. Shutdown is checked between batches.
- **Helper starts** (counted around `wsl.run_agent`) for N entries of one WSL holding folder: plan, confirm and
  removal once each (3) instead of 3N, plus one removal run per further 25 ids or 8,000 characters. Measured: N = 10,
  30 starts before, 3 after; 3 + 2 entries in two holding folders, 15 before, 6 after; 60 entries with long names,
  180 before, 7 or 8 after; the auto-empty of 30 old entries, 30 removal runs before, 2 after. The Windows side (no
  helper) for 5 entries: 15 operations before, 3 after.

## Rebuild index (`service.py`, `index.py`, `main.py`, `ui/settings_tab.py`, `ui/app_page.py`)

The one new feature of 0.2.2: a clean index when the user asks for one. The index is never swapped while the app
runs (two reviews of a first, live version found it unsafe: other threads use the index at any moment). The button
records the request; the next start that holds the instance lock acts on it, before anything uses the index.

- `Library.request_index_rebuild()` writes `index.rebuild-requested` in the data folder (`INDEX_REBUILD_MARKER`; JSON
  `{"requested_at": <time>}`; temp file, fsync, `os.replace`). Nothing else changes now.
  `Library.cancel_index_rebuild()` removes that file (none there: nothing). `Library.index_rebuild_pending() -> bool`:
  the file is there. Both changes are refused (`ValueError`, the settings problem) while the Library is inert, and
  `Library.rebuild_blocker() -> str` gives that reason then, else `''` (0.17.0: also an open repair). Nothing else that
  runs now (a scan, hashing, a Civitai run, a file action) stands in the way.
- **At start.** `Library(..., allow_index_rebuild=False)` by default; `main.py` passes `allow_index_rebuild=lock is not
  None`, so only the process that holds the instance lock acts (a Library built any other way, tests included, never
  does). An inert start leaves the request file and the index untouched: the request waits for a start without the
  settings problem. Otherwise, before the index is opened:
  1. The request is taken: the file is read (one that cannot be read or parsed still counts, and is logged) and
     removed **first**, so a crash or a failed move never makes a following start rebuild again. A file that cannot
     be removed means no rebuild at this start (else every start would rebuild) and the failure notice below. A file
     that is gone when it is removed was cancelled meanwhile (from another copy): no request, no notice. The
     price of this order: a kill in the moment between removing the request and the move loses the request without a
     notice (the old index stays in use, and the button is there again); the other order could rebuild twice, and
     every file would be hashed again twice.
  2. `Index(path, repair=True, rebuild=True)` moves `index.sqlite` and its `-wal` / `-shm` aside with the same
     `_move_aside` as a damaged index, label `before-rebuild`: `index.sqlite.before-rebuild-<YYYYmmdd-HHMMSS>` (`-2`,
     `-3` ... when taken; never overwritten, never deleted), makes a new, empty index and sets `Index.replaced =
     {'kept', 'at'}`. The start-up scan fills it; every file is hashed again (automatically when hash_auto is on, else
     with Hash all) and the Civitai answers are fetched again (automatic lookup, or by hand).
  3. A move that fails and is undone changes nothing: the old index is opened as usual and `Index.rebuild_failed`
     says why. A move that cannot be undone stops the start (`IndexMoveIncomplete`, below).
  4. When the new index cannot be made after the move, whatever it left on the index's names is moved aside as
     `index.sqlite.failed-rebuild-<time>` (never deleted), the old files are moved back with `os.replace` onto names
     that do not exist (never overwritten; a failed rename undoes the ones before it), the old index is opened, and
     `rebuild_failed` says "the new index could not be made (...)". If even that fails, `IndexMoveIncomplete` naming
     the kept file is raised and the app does not start; nothing is deleted.
  5. A damaged index at the same start takes the damaged-index path (`index-rebuilt`), not a second move; a failed
     request before it is then not reported as well (`rebuild_failed` is cleared when that path moved the file).
- **A half-undone move (rebuild and damaged index alike).** `Index._move_aside(label)` renames `index.sqlite`, then
  its `-wal` and `-shm`; when a rename fails it undoes the ones done, in reverse order. Undo complete: `IndexMoveError`
  "... could not be moved aside (...). Nothing was changed. ..." ("is damaged and" only for the label `broken`). Undo
  not complete: `IndexMoveIncomplete` (a subclass), whose message never says "Nothing was changed" but names each file
  that could not be put back and its present name, and the files that kept their names; "Nothing was deleted ... give
  them back their names by hand, and start the app again." Nothing catches it on the way (not `_rebuild`, not
  `_rebuild_on_purpose`, not the Library, not `main.py`), so the app does not start: opening the index's name then
  would make a new index next to the old one's `-wal`.
- `Library.notices()` has `{'id': 'index-replaced', 'kind': 'info', 'kept', 'at', 'civitai_auto', 'hash_auto'}` after
  a start that rebuilt the index (banner: "The library index was rebuilt as you asked.", what is scanned, hashed and
  fetched again, and "The old index was kept as <name>."), and `{'id': 'index-rebuild-failed', 'kind': 'warn',
  'reason'}` when a request was taken but nothing was changed ("The index could not be rebuilt: <reason>. Nothing was
  changed; you can ask again in Settings."). Both are closable with `dismiss_notice`.
- **The Settings tab** has an *Index* section. *Rebuild index* asks first: the confirm dialog says what it costs
  (every file is hashed again, with the library's size and file count from `totals()`; the Civitai details are
  fetched again), that the current index is kept as `index.sqlite.before-rebuild-<date>`, that files on disk are not
  touched, and that it happens when the app is started again; its button reads *Rebuild at the next start*. While a
  request waits, the section says "The index will be rebuilt when you restart the app." and has *Cancel the rebuild*
  instead. Both buttons are off while the settings have a problem. Requests and cancels run off the page's thread.
- A run without the instance lock (a second copy that could not take it) can still ask from its Settings tab; the
  request waits for a start that holds the lock, and the pending line stays until then.

## Smaller fixes (`index.py`, `service.py`, `scan.py`, `hashing.py`, `config.py`, `ui/settings_tab.py`)

- **Index connections (B8).** `Index.release_thread()` closes the calling thread's connection and forgets it (twice,
  or after `close()`: nothing; the thread may use the index again, a new connection is made then). Every background
  thread calls it as its last step: the scan, file-action and Civitai workers and the startup thread
  (`Library._release_index()`), and the hash worker (`HashQueue._run`, after its `on_idle` hook, which uses the index
  too). The page's own thread(s) keep theirs. The number of open connections no longer grows with each scan, action,
  hash run or Civitai run (measured before: 6 after 5 scans; now 2). Transactions are unchanged.
- **The scan asks the index cheaply (P3).** `Index.has_rows(root_id)` is `SELECT 1 FROM files WHERE root_id=? LIMIT
  1`; `Library._scan_worker` passes `has_known=lambda rid=root.id: self._index.has_rows(rid)` to `scan.scan_root`, so
  a WSL root with rows is rescanned in two passes and a first scan in one, without listing every key.
  `scan._root_has_rows` keeps a fallback for callers that pass nothing (`known.__self__.has_rows`, else
  `keys_for_root`). When the index cannot say (an exception from any of them), it answers False and the root is
  scanned in one pass, which is always right; a warning is logged. A fake `scan_root` in a test must accept the
  `has_known` keyword.
- **A removed source gets no rows back (B11).** Before, a source removed while a scan ran could have its rows written
  again by that scan. `Library._write_lock` (a plain lock, held only around one index write and never taken while
  `_lock` is held) guards "is this source still listed? then write its rows": the scan takes it around each batch
  write and around `finish_root`, `remove_root` around `delete_root` (after the source is out of the settings). A
  source counts as still listed only with the same side and path as when the scan took its list (an id removed and
  given to another folder is not it). Once `remove_root` has returned and the scan has ended, the removed source has
  no rows, whatever the timing. Remove always works; the scan drops that source's batches and runs on.
- **A cancelled scan is not a finished one (B12).** `scans.finished` and `scan_status()['finished_at']` are set only
  by a scan that went through its list of sources without a cancel (the user's, or the app closing) and without an
  error that ended the whole scan. A source that came back incomplete does not stop the scan from counting as
  finished (its rows are kept; the errors are in `scan_status()['errors']`). A scan that ends while the app is closing
  (`close()` has set `_shutdown` but not yet cancelled the scan) is not recorded as finished either. Nothing in the
  app decided anything from these values; the record is now true.
- **`actions.log` is bounded (B13).** `ACTIONS_LOG_MAX` = 5 MB. `_log_action` (under `_log_lock`) rotates first when
  `actions.log` has passed it. `actions.log` is never moved and never absent: (1) `actions.log.new` is written with
  the `start` lines of every action that has not ended (read from the current file as a stream), flushed to disk;
  (2) `actions.log.1` is made a copy of the current file without moving it: a hard link under the temp name
  `actions.log.1.part` (a copy of the bytes, flushed, where links fail), then `os.replace` onto `actions.log.1` (one
  older generation; an earlier `.1` is replaced; a `.1.part` left by a kill is removed first); (3) one
  `os.replace(actions.log.new, actions.log)`, the only swap of the current file. Before step 3 `actions.log` holds
  everything, after it the carried start lines, so a kill at any step or a failure leaves every unfinished action
  in `actions.log`. A failure leaves the current file untouched (`.new` and `.1.part` are removed) and the rotation
  is tried again after 10 % more growth; after a rotation the file is not rotated again before it has grown by
  `ACTIONS_LOG_MAX` more. No record is lost either way. The start-up check (`_note_unfinished_actions`, which only
  logs) reads `actions.log` alone, as a stream; `actions.log.1` is history only and never read by the app.
- **Side `win` on a Linux host (B20).** `_norm_path('win', p)` on a non-Windows host (`fsops.IS_WINDOWS` false) is
  `posixpath.normpath(p)`: case-sensitive, a backslash is a name character; `_is_inside('win', ...)` uses `/` there.
  Windows is unchanged. (The Settings tab's `_path_key`, which lower-cases Windows paths when it filters detected
  folders, is unchanged.)
- **Read-only settings files on Windows.** A read-only file cannot be replaced, and a hard link kept of it shares
  its attributes, so a copy made first could not be removed again after a failure. So the read-only attribute is
  lifted **before any copy is made**, and a file whose attribute is set but cannot be lifted is refused at once
  (`ValueError`: "... is read-only, and that could not be changed (...). Remove the read-only attribute and try
  again. Nothing was changed."), with no copy made and no file changed.
  - `config._replace_bad_file` (*Use the backup*, and the swap of *Start with default settings*) lifts the attribute
    of `settings.json`, keeps the old file as `settings.json.broken-<time>` (hard link, else a copy) and swaps in the
    new file. After a swap that worked the kept copy gets the attribute back (it is the file as the user had it);
    after one that failed the kept copy is removed first, then the attribute goes back on `settings.json`. The kept
    copy is removed only while the swap has not happened (its temp file is still there): a swap stopped by any
    exception after the new file is in place keeps `settings.json.broken-<time>`, then the only copy of the old
    settings.
  - `config.settings_reset` (*Start with default settings*) lifts the attribute of `settings.json.bak` first, then of
    `settings.json` (a refusal of the second puts the first back), before the copy `settings.json.bak.broken-<time>`
    is made. A swap that fails removes that copy before the backup's attribute goes back. The backup's attribute is
    always put back as it was; `settings.json`'s as `_replace_bad_file` does.
  - So both ways out work on read-only files, and every rule of `# 0.2.1` holds: never a moment without a
    `settings.json`, nothing discarded without a copy, a failed way out leaves no extra copy. Each lifted attribute is
    put back; should Windows refuse that (it allowed lifting it a moment before), it is logged and that file stays
    writable.
- **A repeated folder id.** Still dropped (the first entry stays) and still not a problem (state `ok`, not inert,
  auto-empty as usual). `SettingsStatus.duplicate_roots` lists the dropped ids; the Library logs a warning naming each;
  `settings_status()['duplicate_roots']`; `Library.settings_notes()` gives one line per id ("A second folder with the
  id X in settings.json was ignored."), shown on the Settings tab with a close button
  (`dismiss_notice('duplicate-roots')`) and gone after the first settings save of the run (the file is then written
  without the entry). The Settings tab redraws its notes right after each save (a folder switched on or off, the WSL
  distro, the number fields, the switches, and the theme, also when the header's theme button saved it), so the line
  goes at once.
- **`Library.empty` refuses an empty iterable** ("Choose an entry.") as it refuses an empty list: the entries are made
  a list before the check.

## The page (`ui/app_page.py`, `ui/library_tab.py`, `ui/actions.py`, `ui/settings_tab.py`)

- **Redraw only what changed.** `Library.view_version()` is a cheap value that changes whenever anything `files()`,
  `file()`, `facets()` or `totals()` return may have changed: the index revision, the enabled roots, the WSL state,
  the roots, and a counter of the hash queue (`HashQueue.version`, bumped when a file is queued, picked, finished,
  cancelled or released). The status poll (every second) updates the progress strip; it redraws data only when
  `view_version()` differs from the value at the last draw, or when a scan or a hash run has just ended (a Library
  without `view_version` is compared on every tick). Hash progress bytes are not part of it. A redraw from the poll is
  per part, each compared with what is drawn: source and kind chips, the base-model select (replaced only when its
  options change; its value follows the filter), flag chips and *Clear filters*, the table's page (sent only when it
  differs), the totals line, the detail panel (selected key, the selected record, the reason actions are off). So an
  open drop-down list stays open while files are hashed. An explicit refresh (a filter, a source change,
  `LibraryTab.refresh()`) redraws all parts as before. An ended file action redraws once: the parts that differ, and the
  detail panel. (0.13.3) Opening the Library tab, saving a note, tag or
  favourite, a Civitai lookup of one file and closing the sheet send the table only when its rows differ. While a scan,
  hashing or a file action runs, a poll redraw that took over 0.2 s is followed by a pause of 5 times its length (at
  most 15 s) before the next one; the last change is always drawn, at the latest when the job ends. A rescan bumps the
  index revision only for rows that differ. The Duplicates and Problems cards are drawn when their tab is opened.
- **A big library is read off the UI loop.** From `Library.READ_AHEAD_FILES` files on, `records_to_read()` is true when
  the next look at the list would read all records again. The page then calls `read_records()` in a worker thread and
  redraws inside `shown_from(records)`, which answers that thread from these records, also when a running job has changed
  the index since. A smaller library is read and drawn in the same poll. One thread at a time reads the records.
  A click goes through `ui/common.py` `LongList`: what it shows comes from `last_records()`, the list as it was read
  last (the poll draws what is new), or from `recent_records()` in a worker thread while that list is being read. What
  the user just changed, and the ticked files an action is about to use, come from a new read, in a worker thread too.
- **The Library table has one page of the list** (`LibraryTab._draw_page`): it is sorted and cut on the server, by the
  rule Quasar uses in the browser (numbers by value, text in lower case, equal values in the library's order), and the
  browser asks for another page or order with the table's `request` event. `picked` and *Select all shown* cover the
  whole filtered list.
- **Long lists are drawn 100 at a time** (`ui/common.py` `Pages`, *Show more*): the lists of the batch, Inbox, Backup
  and Keep one copy dialogs, the Holding, Duplicates and Problems tabs; the Runs tab draws 20 runs at a time. Counts,
  sizes and the action always cover the whole list. When one of the batch dialogs or the Problems tab has more than 100
  entries, those that need a look come first.
- **Search** applies 0.35 s (`common.DEBOUNCE_SECONDS`) after the last keystroke, on the server (each keystroke
  starts the wait again); Enter and an emptied box apply at once.
- ***Clear filters*** shows whenever any filter or a search is set and clears all of them, the search box included.
- **Dialogs.** A dialog closed while its plan is still being worked out draws nothing more. One action dialog at a
  time: a second open (a double click) does nothing; `ActionDialogs.dialogs` holds only open dialogs. After an
  unexpected error when starting an action (not a plain refusal), Confirm stays off for that dialog, also after a new
  plan, and the dialog says to close it and open it again.
- **"Keep deleted files for N days"** is saved only by Enter or the Save button: never while typing, on leaving the
  field, or after a pause (a half-typed "1" on the way to "14" would make the next start remove everything held for
  more than a day). While the field differs from the saved number the page shows "Not saved" with Save and Undo. The
  0.2.1 rule stays: with an invalid `holding_days` in the file, Enter or Save on the shown 0 rewrites the file. The
  Settings tab shows the Library's current values when it is shown and after each save (showing writes nothing; a
  number being typed is left alone). *Remove folder* runs off the page's thread. *Detect folders* compares WSL paths
  with case, Windows paths without.

## Linux CI

`.github/workflows/apps.yml` has a `model-library-linux` job: the app's whole test suite on `ubuntu-latest` with
Python 3.11 (the oldest the app supports: NiceGUI 4 needs it), where the tests of WSL-side file actions (POSIX
permissions, links, inode reuse on ext4, 0700 holding folders) run instead of being skipped. The release does not wait
for it; a pull request shows it as a check.

## Known open items after 0.2.2

- The second-copy search asks the settings port always, but the other 29 ports, and the check for a copy with another
  data folder, still skip a port that looks free; on Windows that misses a copy started with `--host 0.0.0.0`.
- A WSL rescan does not see a file whose content changed with the same size and mtime (the Windows rescan never did):
  the first scan after *Rebuild index* (a new, empty index) does.
- An Empty batch that the helper fails as a whole (it hung or was killed) reports each of its entries as not emptied,
  also one it had removed just before; the Holding tab's next listing shows the truth.
- After a half-undone move of the index (`IndexMoveIncomplete`) the app stops and names each file. Started again
  without renaming them by hand, it finds no `index.sqlite` and makes a new one next to the old index's leftover
  `-wal`. In `_put_back` a failed undo is only logged, so its message's "kept as" can be wrong about the main file.
- In the settings swap, the byte-copy branch (used where hard links fail) removes its copy again only on an `OSError`;
  an interrupt in that moment can leave `settings.json.broken-<time>` (around the final replace any exception cleans
  up, as long as the swap has not happened). The ways out run in a worker thread, where Python delivers no Ctrl+C.

# 0.3.0: trigger words, previews, notes, pickle check, small conveniences

Owner's decisions (2026-12-09): Civitai pictures only behind a setting that is off by default, stored in the data
folder; notes keyed by file content (SHA-256), stored outside the index; all four F10 conveniences; the app's existing
styles (the design guide could not be read).

## Notes, tags, favourites (`notes.py`, `service.py`, `ui/library_tab.py`)

- `notes.json` in the data folder: `{"version": 1, "items": {<sha256>: {note, tags, favourite, updated_at}}}`.
  Every entry must have exactly those keys with the right types; anything else makes the whole file `damaged`.
- Writes are atomic under one lock; `notes.json.bak` gets the previous content first, and a save whose backup
  cannot be written is refused with nothing changed.
- A damaged file, or one still unreadable after 3 tries, makes the store read-only and the file is never touched.
  The page shows the `notes-problem` notice; **Use the backup** (only for `damaged` with a clean backup) keeps the
  old file as `notes.json.broken-<time>`.
- Nothing is stored by path: a file without a hash cannot have notes. Notes overlay the records by SHA-256, so they
  follow renames, moves and copies, and survive **Rebuild index**. Search, the Favourites filter, the tag filter and
  the CSV columns read them.
- The page does not rebuild the detail panel while a note or tag has unsaved text; tag changes for one file run one
  at a time on the latest list.

## Pickle check (`picklescan.py`, `index.py`, `service.py`)

- Only `.ckpt`, `.pt`, `.pth`, `.bin`. Opcodes are walked with `pickletools.genops`; nothing is ever unpickled or
  imported. Zip layouts (every `.pkl` entry), raw layouts (any protocol, several streams in a row) and
  PyTorch's old tar layout (0.13.8) are read.
- One byte budget of 64 MiB per file. A file is a pickle when a walk reaches `STOP`, starts with `PROTO`, or met a
  reference or a call before it broke; a failed probe is read again with the full budget before a file is called
  `not-pickle`. Bytes behind the last clean stream are raw storage only when the broken walk recorded nothing at all.
- Verdicts: `danger` (a reference that can run commands: `os`, `subprocess`, `builtins.eval/exec`, `torch.load`, ...;
  wins even when the scan was cut off), `warn` (unknown references), `unknown` (cut off, too large, unreadable),
  `ok`. `danger` adds the flag `unsafe pickle`, which puts the file in **Problems**.
- A background thread checks files after scans, hashing and file actions are idle; results are cached in the
  `pickle_scans` table by path, size and mtime. An unreadable file is retried once at the next scan. A file action
  waits up to 60 s for the check to let go of its file. In the settings-problem state the table is not created.

## Preview pictures (`previews.py`, `service.py`, `ui/app_page.py`)

- Order: a picture next to the model with its name, then the linked run's `samples/` and `probes/` pictures (newest
  first, at most 12), then the cached Civitai picture. Links (symlinks, junctions) and anything resolving outside its
  folder are skipped.
- `GET /preview/{n}?key=<file key>` serves the n-th picture the Library lists for that key: the browser never sends a
  path. The file is opened once, checked (picture by magic bytes, at most 20 MiB) and sent from those bytes;
  anything else is a 404.
- Civitai pictures: only with `civitai_previews` on (default off). https on `civitai.com` or a subdomain, every
  redirect checked (at most 3), at most 10 MiB, 20 s, saved atomically as `<data>/previews/<sha256>.<ext>`. Downloads
  are paced in a background worker; a download that finishes after close or after **Remove downloaded previews** is
  thrown away. Removal refuses when `previews` is a link or outside the data folder.

## Conveniences (F10: `config.py`, `service.py`, `ui/*`)

- **Rescan** per folder; `auto_rescan_minutes` (0 = off, else 5-1440; a bad value is an invalid field, never a
  settings problem). The timer thread never starts a scan in the first 60 s, while inert or closing, or while a scan,
  file action, hashing or an index-rebuild request is pending.
- Holding tab: the free-space line counts exactly what **Empty all** removes; search over names and original paths.
- `action_history()` reads `actions.log.1` and `actions.log` (last 500, bad lines skipped, never writes). Empty's start
  line now carries `entries`.
- `export_csv()`: UTF-8 with BOM, every field quoted, CRLF; a value starting with `=`, `+`, `-`, `@`, tab or CR gets a
  leading `'`.

## Holding entries (0.3.0 audit: `fsops.py`, `service.py`, `ui/holding_tab.py`)

- **Empty refuses an entry stuck in `moving`** (the move into the holding folder did not finish): `fsops.empty`
  raises code `incomplete`, `held()` reports `emptiable` false, `plan_action('empty')` refuses ("The move into the
  holding folder did not finish for this entry, so Empty is switched off for it. Restore puts back the files that are
  there."), and Empty all skips it. *Restore* stays on: it puts back the files present and skips missing ones.
  (0.13.8: with none of its files present there is nothing to restore, and Empty by hand takes the entry off the list.)
- **An entry in state `held` with files missing** (or with no files or no entry folder left) can be emptied by hand:
  Empty removes what is there, then the journal. The auto-empty leaves it alone.
- **The auto-empty binds each file to its journal identity**: size, mtime_ns and inode must match the journal's
  `ident` (not the device: on WSL2 the distro disk can come back as another device after a restart). The check
  right before each delete then uses the journal's size, mtime_ns and inode with the device of the file as found
  now, so it still binds to that very file. A file that does not match, or a journal without a complete `ident`,
  leaves the entry alone (code `changed`). `held-list` gives such entries a `problem` ("Files in this entry changed
  since they were held: ..." / "This entry was held by an older version, ..."), so they say "Not removed
  automatically". Empty by hand stays bound to the identity the user confirmed (`expect`), as before.
- **A hold whose final journal update failed** (the entry stays `moving`) still counts as done, but the action's
  message says so and names the entry (Delete and the cross-drive Move); the result carries `warning`.
- **A cross-drive copy** checks each side file against the identity the user confirmed (`verify`) before, during
  (the opened handle) and after its own hash pass (`sha256_file(want=...)`); a swapped file refuses the copy
  (`changed`) and nothing is copied.
- **real_path after a file action**: rename, move and copy return `real_path` (the real path of the new folder + the
  name, worked out on the file's own side, as `headers.model_file_item` stores it). A non-link row gets that; a
  Windows file without one is resolved locally; a WSL file seen from Windows without one keeps the row's previous
  real_path (the next scan sets it right). A link row keeps its target's.

# 0.6.0: Space overview and disk health re-check

Two features, both read-only for model files. The only things written are the app's own index, `settings.json` and
`notes.json` (Accept the new contents, below).

## Space tab (`space.py`, `ui/space_tab.py`)

`space.py` is pure: functions over the records `Library` already assembles (`_assemble()`), no disk access, no index
writes. `Library.space()` returns:

```python
{
  'total': {'files': int, 'bytes': int},           # each real file once (`real_id`), as totals() counts
  'by_source': [{'root_id', 'label', 'side', 'files', 'bytes'}],   # biggest first
  'by_kind':   [{'kind', 'files', 'bytes'}],                       # biggest first
  'by_base':   [{'base_model', 'files', 'bytes'}],                 # '' is shown as "Unknown"; biggest first
  'biggest':   [{'key', 'name', 'side', 'path', 'kind', 'size'}],  # the 20 biggest real files
  'duplicates': {'bytes': int, 'groups': int, 'top': [{'sha256', 'name', 'count', 'wasted'}]},  # top 10 by wasted
  'holding': {'bytes': int, 'entries': int},       # exactly what Empty all would remove (the Holding tab's number)
}
```

- Every sum counts a real file once, so a link (symlink, junction) to another indexed file adds 0 bytes, and two links
  to one file are not a duplicate (the same rule as `totals()` and `duplicates()`). Hard links are separate real
  paths and count as copies: a known limit, said in the README.
- A file in several groups (a source and a kind) counts once in each group; groups within one list never overlap.
- Only the sources that are turned on are counted (the same records as the Library).
- `holding` reuses what the Holding tab shows; it lists the holding folders (one WSL agent run when WSL folders are
  on), so `space()` may block: call it off the UI loop, like `held()`.
- The tab: a totals line, then the three lists as rows with a bar (share of the total), file count and size; the 20
  biggest files (click: open the file in the Library detail panel, as Duplicates and Problems do); the duplicates
  line with its top 10 groups and a link to the Duplicates tab; the Holding line with a link to the Holding tab. It
  redraws when the index revision changes, like the other tabs. Nothing on it changes a file.

## Disk health re-check (`verify.py`, `hashing.py`, `wsl_agent.py`, `index.py`)

Purpose: find files whose bytes changed on disk while their size and modified time did not (disk or memory damage).

### Which files

A file is due for a re-check when its row has a current hash (`hash_state == 'done'`, `sha_size == size`, `sha_mtime`
within `HASH_MTIME_TOLERANCE` of `mtime`), it is in a source that is turned on, and it is not a link to another
indexed file (the real file is checked once, through its own row). Files are taken oldest check first (never checked
= oldest), then smallest first, until the run's byte budget is used up; the file that crosses the budget is still
checked whole. The next run carries on with the files that were not reached.

### How a file is checked

- It is read again **from the disk, not the operating system's file cache**: on Windows through
  `fsops._UncachedReader` (falling back to a normal read only when the drive refuses unbuffered reads, as the copy
  check does); in WSL by the agent's `hash` command with a new optional flag `--nocache`, which calls
  `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` before reading (best effort; the agent stays standard-library only and
  Python 3.8 compatible). A plain `hash` call without the flag behaves exactly as before.
- The same stability checks as hashing: the opened file must be the path's file, and size and mtime must be the same
  before and after. A file that changed while it was read gives an error result, not "changed".
- The read happens in the hash worker (`HashQueue`), as a second kind of job: re-check jobs run only when no hash job
  is queued (a hash job queued later goes first at the next file), share Pause and cancel with hashing, and show in
  `hash_status()` as `{'mode': 'verify', ...}` so the UI can say "Re-checking" instead of "Hashing". A file a file
  action has blocked is skipped, as for hashing.
- **A re-check never calls `set_hash`.** It never changes `sha256`, `hash_state`, `sha_size` or `sha_mtime`.

### What is stored

A new table, added like `pickle_scans` (only when the index is opened with repair, i.e. not in the inert state):

```sql
CREATE TABLE IF NOT EXISTS verify (side TEXT, real_path TEXT, checked_at REAL, size INTEGER, mtime REAL,
    expected TEXT, found TEXT, state TEXT, error TEXT, PRIMARY KEY (side, real_path));
```

- `state`: `ok` (found == expected), `changed` (found != expected, and size and mtime were still the row's), `error`
  (could not be read: `error` says why).
- A row is only written when the file's size and mtime at the read are still the index row's; otherwise nothing is
  stored (a rescan will see the change and the file is hashed again the normal way).
- A verify row whose (size, mtime) no longer match the file row, or whose `expected` is no longer the row's sha256, is
  ignored (stale) and replaced at the next check.
- `meta` keys: `verify_last_start` (time the last scheduled or manual run started).

### What the user sees

- A file whose valid verify row is `changed` gets the flag **`changed on disk`** (label "Changed on disk", danger
  tone), after `damaged?` in `FLAG_ORDER`. It shows in Problems and in the Library flag filter. The record gets
  `verify: {'state', 'checked_at', 'expected', 'found', 'error'}` (or None).
- The Library detail panel shows "Last re-checked: <date>" (or "Never re-checked") for files with a current hash, and
  for a changed file both hashes.
- Problems, on a changed file:
  - **Hash again**: re-checks just this file now (a re-check job, first in line among re-check jobs). Useful to rule
    out a one-off read error.
  - **Accept the new contents**: after a confirm that says what happens, stores `found` as the file's hash
    (`Index.set_hash` with the verify row's size and mtime, so it only takes when the file is unchanged since), marks
    the verify row `ok`, and **copies** the notes, tags and favourite of the old hash to the new one when the new hash
    has none (the old hash keeps its notes: other copies may still have the old, good contents). If the new hash
    already has notes, nothing is copied and the message says so. Civitai details are looked up again only as usual.
  - **Repair from a healthy copy** (0.17.0, see that section), when the user asks for it. The text says plainly that a
    re-check itself only reports.
- A re-check never deletes, moves or rewrites a model file. Since 0.17.0 the user can start a repair of a file it
  flagged: the damaged file is then moved to Holding and a verified copy gets its name.

### Settings and schedule

- `Settings.verify_days: int = 0` (0 = never; otherwise 1..365) and `Settings.verify_budget_gb: int = 200`
  (10..100000). Read like `auto_rescan_minutes`: an unreadable value falls back to its default and is reported the
  same way.
- The background timer that runs the automatic rescan also looks at the re-check: due when `verify_days > 0` and
  `verify_last_start` is missing or older than `verify_days` days. It starts only when the automatic rescan would be
  allowed to start (same busy rules: no scan, file action, hashing or queued hash, index rebuild request, start-up,
  first minute after start, inert, closing). `verify_last_start` is set when a run starts, so a run that is stopped is
  not retried sooner than the number of days.
- Settings, new section **Disk health re-check**: the two numbers, a **Re-check now** button (starts a run with the
  budget now, under the same busy rules except the schedule; refused with a message when something is running), and
  a status line: last run (date, files checked, GB read, changed found) or "Never run", and the next due date.
- `Library.verify_status()`: `{'running': bool, 'done': int, 'total': int, 'bytes_done': int, 'bytes_total': int,
  'last': {'started', 'files', 'bytes', 'changed', 'errors'} | None, 'next_due': float | None}`.
- `Library.start_verify()`, `Library.verify_again(key)`, `Library.accept_new_contents(key)`; all refuse while inert
  (`_refuse_if_inert`).

## As built (0.6.0 reviews and 0.6.1): where the code differs from the text above

- **The automatic rescan is not held back by a re-check** (it can run for hours): while the worker is re-checking,
  `_auto_rescan_busy` counts only queued hash jobs (`hash_status()['hash_queue']`, reported in verify mode), an
  index rebuild request and a paused re-check (0.13.2: the hashing after a scan would resume it). A hash job queued during a re-check still runs first at the next file.
- **Accept the new contents checks the file on the disk first**: Windows `os.stat`, WSL a new agent command
  `stat <path>` (one line `{"type": "stat", "size", "mtime"}` or an error line; standard library only). It refuses
  ("The file changed since the re-check: use Hash again first.") unless size and mtime match the verify row by
  `same_stat` (2 ms, like every other disk-versus-index check). 0.6.0 compared the mtime exactly; 0.6.1 went back to
  `same_stat`, because the verify row holds the index row's mtime, which a rescan keeps when the disk differs by less
  than 2 ms, so an exact compare could refuse Accept forever for such a file. Left as is: a change in the moment
  between that stat and the hash being stored is not caught (a change that moves the mtime is seen by the next scan).
- **The Windows re-check checks the opened file's identity**: `fsops._UncachedReader.identity()` gives the open file's
  (volume, file index), from `GetFileInformationByHandleEx(FileIdInfo)`, else `GetFileInformationByHandle` (FAT/exFAT:
  32-bit volume serial), else `os.fstat` after a fallback to a normal read; `hashing.same_identity` compares it with
  `os.stat`'s `(st_dev, st_ino)` on the low 32/64 bits, after opening and again after the read loop. A mismatch is an
  error result.
- **Nothing of a re-check touches the index once `HashQueue.close()` has started** (`_store_guard`), and
  `Library._verify_done` writes nothing once the Library is closing. A result stored during `Library.close()`'s wait
  for a file action, before the queue is closed, is allowed (the index is still open).
- **Meta keys:** `verify_last_start` (as above) and `verify_last` (JSON: `started`, `files`, `bytes`, `changed`,
  `errors` of the last finished run).
- A run that only re-checked does not run the after-hashing hook (relink, Civitai, pickle check).

# 0.7.0: "Used by" workflows and Check a workflow (read-only)

The app reads ComfyUI workflow files to show which workflows use each model, and checks a workflow you give it for
models you have or are missing. **Read-only:** no workflow file and no model file is ever changed; the app makes no
network request for this feature (links are only shown).

## Workflow folders (`config.py`, `sources.py`, settings UI)

- `Settings.workflow_folders: list[WorkflowFolder]`, a list of its own (not `roots`: the model scan never walks these).
  `WorkflowFolder(id: str, label: str, side: Side, path: str, enabled: bool = True, detected: bool = True)`, ids
  `wf-<n>` stable like root ids. Read like `roots`: a damaged entry is skipped and reported the same way; an unknown
  key is kept out.
- Detected on the first start that has none (and by a **Find workflow folders** button): for each ComfyUI install
  the app already detects (WSL `find-comfyui`, and any ComfyUI root on Windows), its `user/<name>/workflows` folders
  and `user/<name>/subgraphs` folders that exist. Nothing else is detected (no drive search).
- Settings, new section **Workflow folders**: the list (label, side, path, on/off switch, **Rescan**, **Remove**),
  **Add a folder** (side + path, like adding a model folder), **Find workflow folders**. Removing only forgets the
  folder.

## Reading workflows (`workflows.py`, stdlib only, Python 3.8 compatible: imported by `wsl_agent.py`)

`parse(data: bytes, name: str) -> {'kind': 'ui' | 'api' | 'png' | 'unknown', 'refs': [ref], 'error': str}`, never
raises. A ref is `{'name': str, 'node': str, 'directory': str, 'url': str}`.

- **UI format** (`nodes`, `links`, ...): every node in `nodes` and in `definitions.subgraphs[*].nodes`. From each node:
  - every string in `widgets_values` (a list, or the values of a dict, and the values of dicts inside it at any depth;
    not the strings of a list inside it, which are a widget's choices) that ends with a model extension (`.safetensors`,
    `.sft`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`, `.onnx`, case-insensitive): `name` = that string, `node` = the
    node's `type`, `directory` = '' unless known from the node type (table below);
  - every entry of `properties.models` (a list of dicts with `name`, `directory`, `url`): taken as a ref too, with its
    `directory` and `url`.
  Muted and bypassed nodes count like the others.
- **API format** (a dict of `{id: {'class_type', 'inputs'}}`): every string input value with a model extension, also inside dict values.
- **PNG** (ComfyUI output pictures): the `tEXt`, `iTXt` and `zTXt` chunks named `workflow` (UI format) or `prompt`
  (API format), read with `zlib`/`struct` only, stopping at `IEND`; `workflow` wins when both are there.
- Limits: files over 32 MB are not read (`error`); JSON nested deeper than Python's limit gives `error`, not a crash;
  at most 2,000 refs per file. Duplicate refs in one file (same name and directory) are listed once.
- Node type to directory (used only as a hint): `CheckpointLoaderSimple`/`CheckpointLoader`/`ImageOnlyCheckpointLoader`
  -> `checkpoints`; `LoraLoader`/`LoraLoaderModelOnly` -> `loras`; `VAELoader` -> `vae`; `CLIPLoader`/
  `DualCLIPLoader`/`TripleCLIPLoader` -> `text_encoders`; `UNETLoader` -> `diffusion_models`; `ControlNetLoader` ->
  `controlnet`; `UpscaleModelLoader` -> `upscale_models`; `CLIPVisionLoader` -> `clip_vision`; `StyleModelLoader` ->
  `style_models`. Anything else: ''.

## Workflow index (`index.py`, `wsl_agent.py`, `service.py`)

- New table, added like `pickle_scans` (only with repair):
  `CREATE TABLE IF NOT EXISTS workflows (side TEXT, path TEXT, folder_id TEXT, name TEXT, size INTEGER, mtime REAL,
  kind TEXT, refs TEXT, error TEXT, seen INTEGER, PRIMARY KEY (side, path));` (`refs` is JSON).
- **Scanning** a workflow folder lists its `*.json` files (recursive, links not followed, at most 10,000 files per
  folder) and parses only the files whose size or mtime changed (`same_stat`); files gone are removed from the table.
  Windows folders are read directly; WSL folders by a new agent command `workflows <folder>...` that walks, stats and
  parses inside WSL and prints one line per file (`{"type": "workflow", "path", "size", "mtime", "kind", "refs",
  "error"}`; files known unchanged are passed on stdin as `{"path", "size", "mtime"}` lines and answered with
  `{"type": "same", "path"}`, so they are not parsed again).
- Workflow folders are scanned at each scan (start-up, **Rescan** at the top of the page, the automatic rescan) after the model folders,
  and by their own **Rescan**. A folder that is off or removed has its rows dropped. A scan of workflow folders never
  blocks file actions longer than a model scan does (same scan slot).

## Matching refs to model files (`workflows.py` pure functions, `service.py`)

A ref's `name` is cleaned: `\` -> `/`, leading `./` and `/` removed, compared case-sensitively on WSL files and
case-insensitively on Windows files. For each model record:

1. **Match:** the record's path ends with `/<model-type folder>/<name>` where `<model-type folder>` is one of
   `workflows.MODEL_DIRS`: the keys of `headers.FOLDER_KINDS` plus ComfyUI's other model folders (`style_models`,
   `gligen`, `hypernetworks`, `photomaker`, `ipadapter`, `instantid`, `pulid`, `insightface`, `sams`, `ultralytics`,
   `model_patches`, `audio_encoders`, `latent_upscale_models`, `vae_approx`, `diffusers`, `configs`). So
   `flux/x.safetensors` under `loras` matches `.../loras/flux/x.safetensors`. When the ref has a `directory`, the
   model-type folder must be that directory, or one that `FOLDER_KINDS` maps to the same kind (`clip` and
   `text_encoders`, `unet` and `diffusion_models`, `lora` and `loras`).
2. **Possible match:** no record matched by rule 1 for this ref, and the bare file name equals the record's name.
   Marked as possible.

A record's `used_by` is `[{'workflow': <file name without .json>, 'side', 'path', 'folder_id', 'match': 'yes' |
'possible'}]`, sorted by workflow name, from the workflow folders that are on. It is worked out in `_assemble` from
the table (cached on the index revision like the rest), not by reading files.

## What the user sees

- **Library detail panel:** "Used by N workflows" with the names (and "possible" for possible matches), or "Not used by
  any workflow in your workflow folders", or nothing when no workflow folder is on.
- **Library filter:** a chip **Never used** (files with no match and no possible match), shown only when at least one
  workflow folder is on and has been scanned. Its tooltip says it only knows the workflow folders listed in
  Settings, and not models named only in prompt text or loaded by custom nodes that use other file names.
- **CSV export:** a new column `used_by` (the number of workflows).
- **Rename, Move and Delete plans:** when the file has matches or possible matches, the warning names up to 10
  workflows ("These workflows use this file and will not find it after the rename: A, B, C (and 3 more).");
  otherwise the general line stays as before.
- **Check a workflow** (a button on the Library tab): pick a `.json` or `.png` file (at most 32 MB, read in memory,
  never saved, parsed off the UI loop). A dialog lists each ref: name, node, and either
  - **Have:** each matching file with its side and path, and "possible" where it applies. When ComfyUI is detected
    only in WSL and the model is only on Windows (or the other way round), the line says "Not in the same place as
    ComfyUI".
  - **Missing:** a link to the ref's `url` when it is `https` on `huggingface.co`, `civitai.com` or `github.com`;
    otherwise a Civitai search link for the file name (`https://civitai.com/search/models?query=<stem>`) and a Hugging
    Face search link (`https://huggingface.co/models?search=<stem>`). Links open in a new tab; the app itself sends
    nothing.
  A file that cannot be read says why. Nothing is changed.

## As built (0.7.0 reviews)

- A folder counts as **read** only after a complete scan with no problems: a `workflow_scanned(folder_id, side)` row
  (added with repair only) is set then, and cleared when the folder is removed, turned off, read only in part, or its
  WSL rows are dropped after a distro change (WSL workflow rows are dropped with the WSL model rows).
- Records carry `used_by` (a list when any enabled folder is read or has rows, else None) and `used_by_complete`
  (at least one enabled folder read fully). **Never used**, its count and its chip need `used_by_complete`; with only
  a partial read, the detail panel says "Not found in the workflows read so far".
- Refs are deduplicated only on identical (name, directory); a ref without a directory is kept beside one with a
  directory. Parsing stops collecting at 2,000 refs and walks no further once a new ref is refused.


# 0.8.0: Civitai "Update available" (opt-in)

The app tells you when Civitai has a newer version of a model you have, for files it already matched on Civitai.

## Setting and privacy

- New setting `civitai_updates: bool = False` in `config.Settings` (saved and loaded like `civitai_auto`), shown in
  Settings next to the other Civitai switches as **Check Civitai for newer versions**, with the help line
  "Sends the Civitai model number of files already found on Civitai to civitai.com, at most once a day per model."
- Off by default. While it is off, no update request is ever sent and no update flag is shown (stored results are
  kept but not shown).
- README "Privacy and safety" changes: the Civitai bullet says that with **Check Civitai for newer versions** on, the
  Civitai model number of files already matched is also sent (never names, paths or contents).

## Where the model and version numbers come from

- No new lookups and no index migration of the `civitai` table: the numbers are read from the stored answer's `url`
  (`https://civitai.com/models/<model_id>?modelVersionId=<version_id>`), both positive integers, else the file is
  skipped. `civitai.parse` also stores them from now on as `model_id` and `version_id` (ints) in the JSON; readers
  prefer those fields and fall back to the URL.

## The check (`updates.py`)

- New table `civitai_updates(model_id INTEGER PRIMARY KEY, json TEXT, checked_at REAL)` (additive, created with the
  other tables; repair rules as for every other table).
- One request per distinct model id: `GET https://civitai.com/api/v1/models/<model_id>`, same User-Agent, same
  `_wait_turn` spacing, same same-site redirect rule and timeout as `civitai.fetch`, body cap 8 MB (the models answer
  carries every version). 404 is stored as `{'not_found': True}`; other errors raise `CivitaiError` and store nothing.
- A model is asked again only when its stored result is older than 24 hours (`UPDATE_HOURS = 24`).
- Stored per model: the list of versions in Civitai's order (newest first), each `{id, name, base_model, date}` with
  `date` = `publishedAt` else `createdAt` (ISO string kept as given), skipping versions whose `availability` is
  present and not `Public` and versions without an integer id. At most 200 versions kept.
- **Update available** for a file when its version id is in that list and at least one version stands before it.
  The update shown is the first (newest) version; `newer_count` = how many stand before it. When the file's version
  is not in the list (removed or private), there is no flag.
- A version with a different base model than the file's still counts, and the record says so (`other_base: True`).

## When it runs

- After a Civitai lookup run ends (automatic or **Look up all**) and once a day while the app is open (first check no
  earlier than 2 minutes after start), only when the setting is on and the index is not inert. Never two runs at
  once; it never runs during a Civitai lookup run (they share Civitai's rate limits). **Check for updates now** in
  Settings starts it (refused with a message while the setting is off).
- 429/503: the same slow-down handling as the lookup run (Retry-After capped at 300 s, else 30/60/120 s, stop after
  three for one model; five other failures in a row stop the run). `close()` ends any wait at once.
- Status like `civitai_status()`: `updates_status()` -> `{running, done, total, errors, stopped, last_run}`;
  Settings shows a progress line and the last run's time and result.

## What the user sees

- Records carry `update`: None, or `{version, version_id, date, base_model, other_base, newer_count, url}` with
  `url` = `https://civitai.com/models/<model_id>?modelVersionId=<new id>`. None whenever the setting is off.
- Library tab: an **Update available** filter chip with its count (shown only when the setting is on and the count is
  above 0), and the facet `update` for `files()`.
- Detail panel, in the Civitai part: "Newer version on Civitai: <name> (<date as YYYY-MM-DD>)", "+N more" when
  newer_count > 1, "Different base model: <base>" when other_base, and a link **Open the new version** (new tab).
- Export CSV: new last column `update_version` (the new version's name, empty when none).
- Nothing is downloaded and no file is changed: the user downloads the new version themselves.

## As built (0.8.0 review)

- Turning the setting off stops a running check before its next request (status: "The check stopped because it was
  turned off.").
- A Civitai lookup run that ends while a check is going makes the check run once more when it ends, so models matched
  by that lookup are asked about the same day (models with a fresh result are skipped).
- "Never during a lookup run" means: a check does not start while a lookup run is going and holds back between models
  while one runs. A lookup started in the middle of a model's request can overlap that one request; both still share
  the one-request-per-second spacing in `civitai._wait_turn`, so Civitai never gets more than one request a second.
- A manual **Check for updates now** during a lookup run is refused with a message. The last run is kept in index
  meta (`updates_last_run`). `other_base` compares with the base model of the stored Civitai answer.


# 0.9.0: Batch move to Holding, Keep one copy of each, LoRA run view (level 3)

Deletes many files at once, so every rule below is checked again just before each file. Everything goes to Holding
(reversible), never removed for good. No hard links are made (owner's choice).

## Batch core (`batch.py`, thin methods in `service.py`)

Only Delete (move to Holding). No batch rename or move.

### Planning: `plan_batch(keys, keep=None, include_no_space=())` (dry run, off the UI loop)

- Each key is planned with the single-file Delete plan (same refusals: source turned off or not listed, Hugging
  Face cache look-only, broken link, WSL unavailable). A refused file is listed with its reason and left out.
- Each item carries the single Delete's warnings (links that point at the file, workflows that use it).
- `keep`: map key to delete -> keeper key (Keep one copy of each). For each pair:
  - the keeper must be in the index with `hash_state` done and the same SHA-256 as the file;
  - the keeper must not be in the delete set, not be a link, be in a turned-on folder, and carry no problem flag
    (`damaged?`, `changed on disk`, `hash mismatch`, `unsafe pickle`); `duplicate` and `copies differ` are allowed;
  - **same physical file check**: both paths are turned into one physical form and compared. Windows
    `\\wsl.localhost\<distro>\x` and `\\wsl$\<distro>\x` become WSL `/x` (only for the configured distro, case kept);
    WSL `/mnt/<d>/x` becomes Windows `<D>:\x`; Windows paths compare case-insensitively. When file and keeper
    are the same physical file (also via `real_path`), the file is refused: "This is the kept file seen through
    another path."
  - a file sharing device and inode with its keeper (same side only, from the plan's `ident`) is a hard link: marked
    `frees_no_space` and left out unless its key is in `include_no_space`.
- Answer: `{'items': [{key, name, path, side, size, keeper_key, frees_no_space, refusal, warnings, model_ident}],
  'total_bytes', 'fingerprint'}`. The batch fingerprint is a SHA-256 over, per included item in order: key, model
  file path, size and ident, keeper key, plus the keeper's size and mtime. **Side files are not in the batch
  fingerprint**: side files belong to a model only by exact stem, and while two same-stem models are both in the
  folder their side files are shared and stay where they are (the plan warns "shared ... stay where they are").
  Each file is planned again right before its hold, so once one same-stem model has gone to Holding the side files
  are no longer shared and move with the other one when (and if) it is held. The dialog says side files move with
  their model unless shared.
- WSL: the dry run for many WSL files is one agent run, through a new list-taking op (`hold` dry runs for a list of
  requests, each answered or refused on its own). Windows files are planned in this process.

### Running: `delete_many(keys, keep=None, include_no_space=(), fingerprint=None)`

- `_check_idle`; plan everything again (same rules); a different batch fingerprint raises `PlanChanged`.
- One action slot (`_take_slot('batch', ...)`) and one worker thread for the whole batch. Per file, in order:
  1. Stop when Cancel was pressed or the app is closing (checked between files only; a file in progress finishes).
  2. For a keep pair: re-check the keeper now: index row there, hash done, same SHA-256, no problem flag, and its
     size and modified time on disk still match the index (`same_stat`). A failed re-check stops the batch.
  3. The per-file body shared with single actions (pulled out of `_action_worker`, not copied): its own action id,
     start/end lines in `actions.log` (with a `batch` field naming the batch id), hash-queue release and unblock
     for that file, the pickle-idle wait, `_do_hold` (which refuses a file whose size or modified time changed). Each
     file becomes its own Holding entry.
  4. For a keep pair: after the hold, check the keeper exists on disk. If it is gone, restore that file's entry at
     once and stop the batch: "The kept copy disappeared when the other was moved: they were the same file. It was
     put back."
- The first failure stops the batch; files already done stay in Holding. A batch start and end line (op `batch`, own
  id) go to `actions.log`; History shows the batch and its files.
- Status: `_act` shows op `batch`, `done`/`total` in files and the current file's name; `_current_aid` is the
  current file's id. At the end `last` = `{'op': 'batch', 'ok', 'message', 'time', 'done': [names], 'not_done':
  [names], 'key': None, 'from_key': None}`. Running is cleared, the pickle check restarted and the index released
  once, at the end of the batch.

## Keep one copy of each (Duplicates tab)

- `keep_one_plan(rule, root_id='')` -> one entry per duplicate group: `keeper_key`, `delete_keys`, `left_alone`
  (members never deleted: Hugging Face cache, turned-off folders, links, flagged files, and same-physical-file
  aliases of the keeper, each with a reason).
- The keeper is chosen among members that may be keepers (rules above). Rules: `folder` (members under `root_id`
  first, then oldest), `oldest` and `newest` (modified time), `shortest` (path length); ties by key. A group with no
  possible keeper, or nothing to delete, is listed as skipped with the reason.
- UI: choose the rule (and the folder for `folder`); groups listed with a tick each (all ticked); per group the kept
  file and the ones going to Holding; hard-link copies listed unticked with "frees no space"; warnings shown; total
  to free. Confirm -> `delete_many` with the dialog's fingerprint; progress with Cancel; at the end, what was and was
  not done.

## LoRA run view

- `runs_view()` -> runs with at least two linked files: run id, job, started, trigger word, files (epoch or step
  from the file name when present, size, modified time, key, side, a preview picture next to the file when there is
  one). Sample pictures from the trainer's job folder only where the trainer's layout is confirmed in
  `apps/RulZ-AI-Trainer`; otherwise none.
- UI: a Runs view listing the runs; tick the epochs to keep; at least one stays ticked; Confirm -> `plan_batch` of
  the unticked ones -> `delete_many`. Same dialog, progress and result as above.

## As built (0.9.0 core review)

Review fixes (each has a test in `tests/test_090_*.py` that fails on the code before the review):

- **Closing during a batch**: no new file starts once closing has begun (checked between files, again right
  before the hold, and in the `before` hook after the hash and pickle waits, so a hold never starts after closing
  began). The file in progress finishes its after-move steps (keeper check, Holding look-up, put-back) with the
  distro the batch started with, even though `_wsl_distro()` answers nothing while closing. `close()` waits for a
  batch's worker up to `BATCH_CLOSE_WAIT`: the sum of the real limits of every step the current file may still take
  (hash release 120 s, two pickle waits of 60 s, six WSL agent runs at the 120 s idle limit, plus 60 s: 1080 s).
  If the worker is still alive after that, the index is **not** closed (the process ends with it open; an error is
  logged).
- **"Not checked" lives in the Holding journal (round 3, replaces the actions.log mark as the safety)**: a keep
  pair's hold request carries `check_pending: true` (next to the nonce); `fsops.hold` writes it into the entry's
  journal in its first write, before any file moves, and keeps it in the `held` update. held-list returns
  `check_pending` (an older journal without the key reads as not pending; a key with any value but `false` reads as
  pending). The flag is cleared only by the new fsops op **`confirm-held`** (holding, id, nonce, keeper path,
  expected size and mtime, the keeper's identity from the plan): in one run it checks that the entry is this
  hold's (nonce) and finished, that the keeper is a plain file at its path (not a link) with that size, mtime and
  inode, and only then rewrites the journal without the flag, answering what it saw (`exists`, `size`, `mtime`,
  `confirmed`, `cleared`). A WSL keep pair costs no extra agent run (the keeper look and the clear are that run); a
  keeper on the other side than the entry is looked at there first (round 4: with `keeper-look`, identity
  included, judged by `confirm-held`). A kill or crash at any point, a failed look, a changed or missing keeper, a put-back that fails or a
  journal write that fails all leave the flag set. A hard link of the held file is not compared (the user may have
  chosen to hold one).
  - **Auto-empty** skips any entry whose listing says `check_pending` (a listing without the key counts as
    pending), and `fsops.empty(..., older_than)` itself refuses such an entry (code `pending`): it does not depend
    on actions.log at all.
  - **Empty all** (`plan_empty_entries(..., empty_all=True)`, `empty(..., empty_all=True)`) refuses pending entries
    (EMPTY_ALL_PENDING), so the dialog leaves them out and says how many and why. **A single Empty** of a pending
    entry carries the warning "This file's kept copy was never confirmed after the move. It may be the only copy."
    first, with the normal confirm. The Empty fingerprint covers the flag (an entry that turns pending changes it;
    fingerprints of entries without the flag are as before).
  - **Holding tab**: a pending entry shows a "Not checked" badge (icon `help_outline`) and "Not removed
    automatically"; "Emptying all would free" leaves pending entries out.
  - The `batch-check` lines in actions.log stay, only for the startup note and History: the next start logs the
    file, the Holding folder and the entry id of an unfinished check; History shows "Check after move (batch)",
    unfinished, from the old path to `<holding>\<id>`. A file whose put-back failed has no end line (it stays an
    unfinished check). Checks that passed are not shown. An entry the batch could not identify ("may have been
    moved") was still born pending, so it is never removed automatically either.
- **A hold that moved the file and then failed**: `_do_hold` records the hold's answer on the plan right after the
  move. Each batch hold also carries a random token (`nonce`, 32 hex characters) that `fsops.hold` writes into the
  entry's journal and held-list returns (additive, stdlib, older journals have none). When the per-file body fails
  without an answer, the batch lists the holding folder and takes only the entry with its own token, and only when
  that entry finished (state held, no problem) and holds the model file from that path: then the keeper check and
  put-back run and the file is reported as moved ("was moved to the holding folder, but then: ..."). An entry with
  its token in any other state (still `moving`, files missing), or no entry while the file is gone from its place,
  is reported as "may have been moved ... check the Holding tab" and **nothing is put back**. No entry and the file
  still in place: "was not moved". Any error in the after-move check counts as "could not be looked at" and the
  file is put back.
- **Path spellings** (`physical`): `\\?\`, `\\?\UNC\`, `\\.\`, `\\.\UNC\` prefixes; `/` and repeated separators;
  trailing dots and spaces of each Windows segment; a doubled leading `//` and repeated `/` on WSL;
  `wsl$` and `wsl.localhost` are one host for any distro (compared without case): only the active distro (the
  one the WSL rows belong to) maps to `('wsl', /x)`; any other one, the configured one included while a distro
  change waits for a restart, maps to `('wsl:<distro>', /x)`; `/mnt/<d>/` seen through any distro is the Windows
  drive. An existing 8.3 short name is made long (`GetLongPathNameW`, only for paths with `~`). Known gap: a short
  name of a path that does not exist, and bind mounts or other aliases nothing can name; the hard-link check
  (device + inode) and the after-move keeper check stay the safety net.
- **Source re-check before each file**: the index row is still there with the planned size and mtime; a file whose
  hash was done when planned (always for a keep pair) still has that SHA-256 with state done; a keep pair's file has
  a current hash and no problem flag. Flags do not stop a plain (no keeper) delete, as in its plan.
- **Settings changed during the waits**: right after the hash-queue release and the pickle wait, immediately before
  the hold, `_refusal(row)` is checked again with the current settings (`_run_one(before=...)`, batch only).
- **Keeper re-check** redoes every keeper rule: not in the delete set, not a link, same-physical-file, source on,
  hash, flags, and size and mtime on disk.
- **Reporting**: `last.done` / `last.not_done` are `[{name, path, key}]`; `done_names` / `not_done_names` keep the
  names. Messages name the file by its path. The batch end line's `result` carries the same lists.
- **Fingerprint**: `delete_many` with a non-empty keep map needs a fingerprint (ValueError without one).

Safer choices made where the text above is silent:

- A Hugging Face cache copy is never a keeper (the cache can remove it by itself). Owner to confirm.
- The file's own problem flags also block a keep pair; both hashes must be finished and current.
- The same-file refusal applies to any file of the batch that is any keeper seen through another path, to a file that
  is itself a keeper in the list, and to a second name of one file in one batch; `keep_one_plan` leaves a second
  alias of a deleted copy alone.
- Only the active distro is untagged in the UNC form (second review: the configured one alone could make two
  different files compare equal).
- The after-hold check also compares size and mtime; a look that fails counts as gone (the file is put back). After a
  put-back the index row is not re-inserted: the message says to rescan.
- `total_bytes` counts model files only, without hard links of their keeper.
- Additions: `included` on each plan item, `fileop -` (JSON on stdin, `hold-plan` only), `batch` on every History
  row, `keep` in the batch start line.
- Each file is planned again right before its hold (same-stem side files, see above); a WSL keep pair costs four
  agent runs per file (keeper stat, dry run, hold, keeper stat), the plan one run for the whole list.
- Runs view: the Trainer lives in `apps/RulzTrainer` (not `apps/RulZ-AI-Trainer`); samples only for the Trainer's
  own `<job>_<step:06d>` names and unprefixed `samples/step<step:06d>_<i>.png`. `runs_view` returns picture paths:
  the UI must serve them through a route that checks each picture again.

Round 3 (other findings):

- **Runs view, how a file was found**: each file has `found` ("in the run folder" for how `folder`, "same file
  elsewhere" for how `hash`: a copy outside the run folder with the same SHA-256) and `shared_folder` (the job
  folder is named by several run records, so runs.link gave the file to this run by its modified time; the row
  says so). A copy found elsewhere is never in "Move the others" unless the user ticks "Move this copy too" on it
  (default: kept); the epoch ticks (at least one stays ticked) cover the run-folder files only.
- **Epoch and step numbers**: only the Trainer's `<job>_<step:06d>` (and `_<6 digits>` at the very end of the stem),
  kohya's `-<6 digits>` epoch, an epoch word at the very end after a separator (`_e4`, `-ep4`, `.epoch4`) and a
  `state_<n>` folder are read. Any other number in a name (`furry_e621_v3`, `style_s1024_final`, `char_v1_1024`,
  `mylora_v2_000`, also `face_step2500`) gives no number; such rows sort by modified time after the numbered ones.
- **A Cancel is not an error**: the batch's `last` now carries `code`; `cancelled` (Cancel or the app closing)
  shows a neutral "Stopped" with an info icon in the batch dialog and the page's result strip.
- **Result strip**: "Not moved" names at most 5 files, then "and N more".
- **Keep one copy -> batch**: the batch dialog opens first (the Keep dialog is allowed as its opener); the Keep
  dialog closes only when it opened, otherwise it stays with its ticks and shows the reason.
- **Test isolation**: `tests/conftest.py` sets `RULZ_ML_TEST_ROOT` (the temp folder pytest's tmp_paths are made
  in) at import, not through monkeypatch. While it is set, fsops refuses to list, use, empty, restore or confirm a
  holding folder outside it (code `unsafe`), and `config.data_dir()` raises for a data folder outside it, even when
  a test undid its fixtures; a session fixture checks the guard is on. Normal runs never set it.

Turned down (round 3):

- **Picture route, a parent junction swapped between realpath and lstat**: needs a local process that can already
  read those files, on a localhost-only route that only serves PNG/JPEG/WebP up to 32 MB. Not fixed.

Round 4 (Codex and Antigravity reviews of round 3):

- **`confirm-held` fails closed**:
  - **One look, judged in one place**: the keeper look is `fsops.keeper_look` (lstat: exists, plain = a regular
    file that is not a link nor a Windows reparse point, size, mtime and identity `{size, mtime_ns, ino}`), also a
    read-only op **`keeper-look`** (path, roots). A same-side keeper is looked at inside `confirm-held`; a keeper on
    the other side than the entry is looked at on its own side with `keeper-look`, and that answer goes to
    `confirm-held` as `keeper_look`, judged by the same rules. `keeper_seen` is gone: a request with neither
    `keeper` nor `keeper_look` is refused (code `invalid`) and clears nothing.
  - **The plan must be complete**: `keeper_ident` is required (all of size, mtime_ns, ino as ints, not bools) and
    `expect_size` an int and `expect_mtime` a finite time; a look without a readable identity counts the same. Then
    the answer is not confirmed with `unverifiable` and the reason "Kept copy not confirmed: ..."; the flag stays.
    A keeper that is gone, not plain, of another size or time, or another inode is not confirmed either and the
    file is put back, as before.
  - `confirm-held` checks `holding_problem` (a holding folder that is not private) before anything, like hold,
    restore and empty (code `unsafe`).
  - **A journal held by a scanner**: an update of an entry's own journal tries the replace again on a Windows
    PermissionError (5 tries, 0.1 to 0.4 s apart, as `config._replace_retrying`); elsewhere it is final at once.
  - **Not checked is never a silent success**: an unverifiable keeper, or a confirmation whose clear still failed,
    makes the batch's after-move check end as `unchecked`: the file stays in Holding (nothing is put back), its
    entry stays Not checked, and the batch stops there (the first non-clean file stops a batch, as before) with
    code `unchecked` and a message that names the entry and says to check the kept copy. `last.not_checked` (and the
    batch end line's `result.not_checked`) lists such files as `{name, path, key}`; the file is also in `done`. The
    batch dialog shows a "Not checked (n)" list and the result strip "Not checked: names". The `batch-check` end
    line has `ok: false`, code `unchecked`; History shows that row with the result "Not checked: ...".
- **Test guard**:
  - `wsl.run_agent` refuses to start a command line whose program is `wsl.exe` while `RULZ_ML_TEST_ROOT` is set,
    unless `RULZ_ML_TEST_ALLOW_WSL=1`: an error line with code `unsafe`, exit -1, nothing started. Fakes (a patched
    `agent_command` running a local python, a patched `run_agent`) are not affected. `wsl.distros()` (`wsl.exe -l`,
    read only) is not guarded: the conftest already replaces the Library's distro lookups, and its tests patch
    `subprocess`.
  - `fsops.ensure_holding` (before it makes the parent) and `fsops.make_holding` call the guard, and so does
    `Library._win_holding_problem(create=True)` (WSL's `/mnt/<x>` holding made from Windows): under the tests no
    `<X>:\.rulz-model-trash` is ever made.
  - `held_list`: a holding entry that is not a valid path is skipped first, as in a normal run; a valid folder
    outside the test root still raises (code `unsafe`) rather than being skipped quietly.
- **Runs**: the count of runs per job folder is keyed by the folder as `_run_dir` gives it (`_local_dir`: a WSL job
  folder is a `\\wsl.localhost` path on Windows), so `shared_folder` is found for translated folders too. "Move the
  others" needs at least one run-folder file kept: a run whose rows are all "same file elsewhere" has the button off
  with "No file of this run is in its run folder, so none can be kept", and `_move_others` refuses by the same rule.
- **Space**: `space.holding_total` leaves Not checked entries out of what Empty all would free (one rule,
  `space.not_checked`, shared with the Holding tab's `empty_all_size`) and returns `not_checked` and
  `not_checked_bytes`; the Space tab's Holding card names them ("N not checked (size): their kept copy was never
  confirmed, so Empty all leaves them out").

Round 5 (Codex and Antigravity reviews of round 4):

- **Only a look that positively says so puts a file back**: a keeper look that is not a complete answer (`exists`
  missing or not true/false, or `plain` missing or not true/false for a keeper that is there) is `unverifiable`
  (`exists` answered as unknown), never "gone" or "changed". An error from `keeper-look` or `confirm-held` (a WSL
  helper timeout, an unsafe holding folder, any exception) is also `unchecked`: no put-back is tried, the file stays
  in Holding, its entry stays Not checked, it is listed in `not_checked`, and History says "Not checked" (the
  round-3 "could not be looked at ... It was put back" is gone). Only `exists: false`, a keeper that is not a plain
  file, of another size or time, or another inode leads to a put-back.
- **An inode of 0 is not an identity** (`fsops._ident_ok`, as `batch._same_inode`): Windows' lstat fallback and some
  network or FUSE mounts give it. A plan or a look with it is unverifiable, never a match.
- **WSL /mnt/<x> holding**: before `keeper-look` and `confirm-held` for a WSL entry, `Library._win_holding_problem`
  (create=False) checks the folder from the Windows side, as hold, restore, empty and held-list do; a problem
  raises `unsafe`, which ends as `unchecked` (nothing confirmed, nothing put back).
- **Plan**: the batch fingerprint covers each keeper's identity (size, mtime_ns, inode), so a keeper swapped for
  another file of the same size and time between the dialog and the run (or changed on disk at all) raises
  PlanChanged. A keep pair whose keeper has no complete identity at plan time (the WSL hold-plan run failed: its
  error is named; or the identity did not come back or reads an inode of 0) is refused with "The kept copy cannot
  be checked (...), so after the move this file could only stay Not checked in Holding: it is left out."
  `_wsl_dry_runs` returns the failed run's error as a third value.

Turned down (round 5):

- **A keeper removed in the instant between keeper-look and confirm-held**: a confirmation is a point-in-time check;
  a keeper deleted a day after a clean check is the same case, and no design prevents it.

# 0.10.0: Downloads inbox (level 3)

The owner's Downloads folder becomes an inbox: the app notices finished model downloads, hashes them, looks them up
on Civitai (only when the automatic lookup is on), suggests the ComfyUI folder for each, and moves the ones the owner
ticks after one plan and one confirm. **It never moves anything on its own.** Core in `inbox.py`; `service.py` has
thin methods; the Inbox tab is UI work on top of them.

## Owner's decisions (2026-12-14)

- Poll every 30 s (`inbox.POLL_SECONDS`), no file-watcher library. A file is finished when unchanged for 60 s
  (`inbox.STABLE_SECONDS`) and no partial-download name or side file is there. Never moves on its own.

## Settings (`config.py`)

- `Settings.inbox_path: str = ''` ('' = off, the default; a Windows folder) and `Settings.inbox_target_root: str = ''`
  (root id of a turned-on `comfyui` source; '' = automatic when exactly one exists). Both are top-level keys of
  `settings.json`, apart from `roots` (like `workflow_folders`). A value that is not a string is an invalid field and
  falls back to '' (inbox off), never a settings problem.
- **Older versions ignore them**: `_check_settings` has always read only the keys it knows ("Unknown and absent keys
  are fine"), so 0.9.0 reads a 0.10.0 file as `ok` with the same `roots` (checked by loading such a file through
  0.9.0's `config.py`). An older version that saves its settings writes the file without the two keys (the inbox is
  then off until it is set again); nothing else is lost.
- `downloads` is a root kind the code knows (`config.RootKind`, `config.INBOX_KIND`) but it is **not** in
  `config.ROOT_KINDS`, so a root saved with that kind loads as `custom`, and the inbox is never saved in `roots`. The id
  `inbox.ROOT_ID` = `downloads-inbox` is reserved: a source with that id in `settings.json` keeps the inbox off (with
  an error in `inbox_status()`), and `add_root` never makes it (it makes `custom-<n>`).
- **Refused inbox folders** (`inbox.check_path`, `Library.set_inbox`): not a full Windows path, not an existing
  folder, a drive root, the same as / inside / containing any listed source of either side (a WSL source under
  `/mnt/<d>/` counts as the Windows folder `<D>:\...`), any Holding folder (`.rulz-model-trash` as a segment, the
  holding folder of its drive, `RULZ_ML_HOLDING_WIN`), the app's data folder, or a workflow folder. The other way round,
  `add_root`, `add_detected_roots`, `detect_roots` and `add_workflow_folder` treat the inbox as taken (same folder,
  inside or containing it, also a WSL `/mnt/<d>/` folder). `update_settings` refuses the two keys: only `set_inbox` and
  `set_inbox_target` change them.
- `inbox.downloads_folder()`: the real Downloads folder from `SHGetKnownFolderPath(FOLDERID_Downloads)` (ctypes), else
  `%USERPROFILE%\Downloads`; for a "Use my Downloads folder" button. It only reads.

## The inbox root (in memory, never in `roots()`)

`Library._inbox_root()` is a `Root(id='downloads-inbox', label='Downloads inbox', side='win', path=<inbox_path>,
kind='downloads', enabled=True, detected=False)` while the inbox is on, the Library is not inert and the path is
still accepted; else None. `Library._roots_all()` = the settings roots + that root. Its rows live in the index like
any other file's (key `win:<path>`, `root_id` `downloads-inbox`), so hashing, Civitai, Duplicates and Delete work.

Decisions for every place that reads the sources:

| Place | Inbox? | Why |
| --- | --- | --- |
| `roots()` (Settings source list, Move dialog destinations, the Library's source chips from `roots()`) | no | it is not a source the user manages; `inbox_settings()` describes it |
| `_root_by_id` | yes | `_refusal` and every plan resolve the row's root; `_still_listed` style checks |
| `_action_roots('win')` | yes | fsops `require_inside` of the source, the cross copy's `dest_roots`, Restore's target check |
| `_all_roots('win')` | yes | the holding folder of the Downloads drive is listed by `held()` (move-source entries show) and holds check "not inside a root" |
| `_enabled_ids()` | yes | `_assemble` (Library, Duplicates, Problems, Space, facets, CSV), Hash all, the pickle check |
| `_assemble` / `view_version` signature | yes | root kinds and labels of the inbox count (`actions_allowed` is true for inbox rows) |
| `_scan_worker` (`rescan()` with or without ids, the automatic rescan, the first scan) | **never** | only `settings.roots` are walked; the inbox is read only by its own scan of ready files |
| Move destination (`_plan_move`) | **refused** | "Files cannot be moved into the Downloads inbox." |
| Keep one copy of each (`batch.keeper_problem`, `_member_problem`) | **left alone** | never the kept copy (`keeper_problem` refuses it: the file is about to be sorted, the inbox is not a place to keep), and never a copy that goes (a Downloads file is sorted from the Inbox tab, where `already_have` offers Move to Holding; Keep one copy deleting from Downloads behind the user's back while the inbox shows the same file would be two tools on one file) |
| Batch move to Holding (`plan_batch`, Delete, Duplicates' Delete this copy) | allowed | the normal Delete of one file; the Inbox tab uses it for `already_have` rows |
| Hash all | yes | inbox rows are only ever ready files |
| Disk health re-check (`verify.due_rows`) | no | transient files about to move: not worth re-reading |
| Space | yes | its own source line "Downloads inbox" |
| Library source filter / facets | yes | facet `roots['downloads-inbox']`; the UI labels it from `inbox_settings()` |
| Runs view | yes, read only | a copy with a run's SHA-256 links by hash like any file |
| Workflows "Used by" | yes, by the normal rules | a Downloads path never matches rule 1 (no model-type folder), only "possible" by bare name when no real match exists |
| `remove_root('downloads-inbox')`, `set_root_enabled` of it | refused | `set_inbox('')` turns it off |
| Rebuild index | nothing special | the new index has no inbox rows; the next inbox scan (after the 60 s settle) adds them |
| WSL distro change (`_sync_wsl_rows`) | not touched | the inbox is Windows only |

When the inbox is turned off or its path changes (`set_inbox`), its rows leave the index (`delete_root`, rows only;
files on disk untouched). The path the rows belong to is kept in index meta `inbox_path`; a start whose inbox path
differs (changed while the app was closed, turned off, refused now) drops them too. `set_inbox` is refused while an
Inbox move runs.

## Readiness (`inbox.Poller`)

- Top level of the inbox folder only (never a sub-folder), model extensions only (the scanner's list, with its
  "`.bin`/`.pt`/`.pth` under 1 MB are skipped" rule). A `.bin` is listed only when its header reads as a model
  (`headers.bin_is_model`: a zip holding a `.pkl` entry, a pickle protocol 2-5 start, GGUF magic, or a safetensors
  header that reads with at least one tensor); the answer is cached per (size, mtime_ns). Links are never candidates.
- Each candidate is looked at **by path** (`os.stat`), never from the `scandir` entry (Windows directory entries lag
  for a file another program has open). State in memory only: `{path: (size, mtime_ns, stable_since)}`; a new or
  changed (size, mtime_ns) sets `stable_since` to the poll's time. After a restart every file needs 60 s again.
- **Ready** = size and mtime_ns unchanged for >= 60 s, size > 0, its own name has no partial extension (`.part`,
  `.crdownload`, `.tmp`, `.download`, `.aria2` at the end of the stem or the name), no partial sibling
  (`<name>.part`, `<name>.crdownload`, `<name>.aria2`, `<name>.download`, `<name>.tmp`, any case), and no `*.crdownload`
  / `*.part` file in the folder is new or changed (size or mtime_ns) since the last poll (Chrome writes `Unconfirmed
  N.crdownload` and renames at the end; Firefox makes the final name at 0 bytes plus `<name>.part`).
- `inbox_waiting()` lists what is seen but not ready, with a reason: `changing` (changed in the last 60 s; `since`
  says when it last changed), `partial` (a partial name, or its partial side file is there), `empty` (0 bytes),
  `download` (another download in the folder is still being written). Files named like a partial download of a model
  (`x.safetensors.part`, `Unconfirmed 1.crdownload`) are listed as `partial` too.
- A folder that cannot be listed: nothing changes (no file becomes ready or leaves), the error is in `inbox_status()`.

## The inbox scan

- Only the ready files are ever indexed: `scan.scan_root(root, ..., only=<ready paths>)` for kind `downloads` lists
  exactly those top-level paths (each looked at again by path: `headers.model_file_item`, `bin_is_model` for `.bin`)
  and nothing else. Without `only` it emits nothing and answers "not complete" (rows kept), so no caller can index a
  half-written file through the scan path. A complete inbox scan drops the inbox rows it did not see.
- The poller thread (`ml-inbox`) polls at once and then every 30 s while the app is open, only when the inbox is on and
  the Library is not inert; never started under the test guard (`RULZ_ML_TEST_ROOT`) unless `Library.INBOX_THREAD_IN_TESTS`
  is set (tests drive `Library._inbox_tick(now)` with an injected clock instead). `close()` stops and joins it before
  anything else closes; `set_inbox` replaces it.
- The scan of ready files runs when the ready set differs from the one last applied, or the inbox rows in the index
  differ from what that scan left (Rebuild index, rows of an earlier run), and only:
  - after the poller has existed 60 s (so rows of a restart keep their hashes until the files settle again);
  - when the app is idle by the automatic rescan's rule: no scan, no file action, the startup finished, no index rebuild
    request, and no hashing of other files (hashing of inbox files does not hold it back; a re-check only holds it back
    through queued hash jobs). Otherwise it waits for the next tick.
  It holds `_inbox_scanning`, which file actions respect (`_take_slot`, `_check_idle`: "The Downloads inbox is being
  read: try again in a moment."); it does not use or change `scan_status()`. Its writes are under `_write_lock` and
  only while the inbox is still on with the same path.
- Then hashing of the new or changed inbox rows is queued (always, whatever `hash_auto` says: a move needs the hash;
  like any `start_hashing`, this resumes a paused hash queue); when hashing ends, `_after_hashing` runs the Civitai
  lookup **only when `civitai_auto` is on**.

## Suggestions: `inbox_list()`

Rows: the index rows of the inbox whose path is ready **now** (with the same size and mtime as the poller sees), each:

```python
{'key', 'name', 'path', 'size', 'mtime', 'kind' (header kind), 'format', 'base_model',
 'civitai': {'model', 'version', 'type', 'base_model', 'url'} | None, 'hash_state' ('none'|'queued'|'hashing'|'done'|...),
 'sha256', 'suggest_kind' ('loras', ... | ''), 'suggest_from' ('civitai' | 'header' | ''),
 'suggest_root_id', 'suggest_root_label', 'suggest_folder' (the kind folder, '' = none),
 'side_files': [names that travel with it], 'shared': name of a same-stem model ('' = none),
 'already_have': [{'key', 'path', 'root_label'}], 'maybe_unfinished': bool, 'ticked_by_default': bool,
 'why_not_ticked': text ('' when ticked)}
```

- Kind: the Civitai model type when known (`LORA`, `LoCon`, `DoRA`, `LyCORIS` -> `loras`; `Checkpoint` ->
  `checkpoints`, but `diffusion_models` when the header shows a diffusion-model-only file; `VAE` -> `vae`;
  `TextualInversion` -> `embeddings`; `Controlnet` -> `controlnet`; `Upscaler` -> `upscale_models`), else the header
  kind (`lora`, `checkpoint` (same diffusion-only override), `vae`, `text_encoder` -> `text_encoders`,
  `diffusion_model`, `clip_vision`, `controlnet`, `upscaler` -> `upscale_models`, `embedding`). `llm`, `other` and
  unknown: no suggestion (the row needs the user to pick).
- **Diffusion-model-only** (`headers.tensor_facts`, key `diffusion_only`): a GGUF file; or a safetensors file with tensors, no LoRA marker,
  and no VAE or text-encoder tensors (names starting with `first_stage_model.`, `cond_stage_model.`, `conditioner.`,
  `vae.`, `text_encoders.`, `text_model.`, `encoder.`, `decoder.`). The tensor names are read from the file when needed
  (cached per path, size and mtime); the index keeps no tensor names.
- Target: `inbox_target_root` when it names a turned-on `comfyui` source, else the only turned-on `comfyui` source,
  else none ("Choose the ComfyUI folder for the inbox in Settings.").
- `already_have`: rows of other turned-on sources with the same finished SHA-256. `maybe_unfinished`: the header could
  not be read (`damaged?`; "shorter than its header says" is the usual one: curl and wget write the final name
  directly, and a stalled one passes the 60 s rule). `ticked_by_default` = a suggestion, hash done, not
  `already_have`, not `maybe_unfinished`; `why_not_ticked` says which.

## Moving: `inbox_plan_moves(items)` / `inbox_move_many(items, fingerprint)` (`inbox.plan`, `inbox.move_many`)

`items = [{'key', 'root_id', 'folder'}]` (the user's choice per file; the UI fills them from the suggestion).

- **One plan** over all files: each file is planned with the single Move plan (`Library._plan('move', ...)`, the same
  dry runs and refusals) plus the inbox rules. A refused file is listed with its reason and left out; the plan says
  how many. Refused: not an inbox row; not ready now; no finished, current hash ("Wait until it is hashed": a cross
  move needs the hash, and the plan binds it); `already_have` (the plan offers nothing: Move to Holding is the
  existing Delete); `maybe_unfinished`; a destination that is not a turned-on, non-HF source, or is the inbox; a
  target name another file of the list already takes; not enough free space (below).
- **Free space**, cross moves only (same-drive moves are renames): the files of the list are summed per destination
  source in order; a file is refused when the destination's free space (`fileop free`: in this process for Windows,
  the WSL helper for WSL) is less than the sum so far + 1 GiB (`fsops.FREE_MARGIN`).
- Answer: `{'items': [{'key', 'name', 'path', 'size' (model + side files), 'root_id', 'folder', 'target', 'cross',
  'files': [{'path', 'size', 'model'}], 'refusal', 'warnings', 'included'}], 'included': n, 'refused': n,
  'total_bytes', 'warnings', 'fingerprint'}`. `warnings` says, when any move is cross: "The originals go to the holding
  folder after each copy is verified: the space in Downloads (C:) is freed only when the holding folder is emptied."
- **The fingerprint** is a SHA-256 over, per included file in order: key, target root and folder, target path, cross,
  the row's SHA-256, and every file of its plan (path, size, identity: size, mtime_ns, inode, device). The copy's
  random `op_id` and partial names are not in it (they are new at every plan).
- `inbox_move_many`: refused while inert or when an action or scan runs; a fingerprint is required; everything is
  planned again and a different fingerprint raises `PlanChanged`. One action slot (op **`inbox-batch`**) and one worker
  thread. Per file, in order:
  1. Stop on Cancel or closing (between files).
  2. Still ready now (the poller), then `Library._plan('move', key, root_id=..., folder=...)` again; the model's path,
     size, identity and SHA-256, the target and cross must be the confirmed ones, and so must the side files, with one
     exception: a file whose side files were shared at plan time (a same-stem model in Downloads, also in the list) takes
     the side files that are its alone once the other has moved. Any other difference stops the batch (`changed`).
  3. `Library._run_one(info, batch=<id>, before=still_allowed)`: the shared per-file body (start/end lines with
     `batch`, hash-queue release, pickle wait, `_do_move` or `_do_copy`); `still_allowed` refuses when closing began or
     the row is refused now. After a move the row's kind follows its new folder (`set_kind`, from `FOLDER_KINDS`).
  The first failure stops the batch; files already moved stay moved. A **cross move that dies between the copy and
  the hold** of the original is a failed file (`_do_copy`: "Copied and verified, but the original could not be moved
  to the holding folder ... Both copies are there now."), so it stops the batch.
- **Cancel**: checked between files; a copy that is running obeys Cancel as a single Move's copy does (its partial is
  removed, the original stays) and the batch stops there. Steps after the copy (the hold of the original) run to their
  end.
- `batch=` works for a move: `_run_one` only adds the `batch` field to the log lines; `held_answer`, `_where` and the
  keeper checks are Holding-batch things that the inbox batch does not use. The start line of a copy carries its
  `partials`, so the startup check (`_note_unfinished_actions`) names a half copy of an inbox move like any other.
- Status: `action_status()` has `op` `inbox-batch`, `name` = the current file, and `batch_done` / `batch_total` (files)
  while it runs (`done` / `total` are the current copy's bytes, as for a single move). At the end `last` = `{'op':
  'inbox-batch', 'ok', 'code', 'message', 'time', 'done': [{name, path, key, to}], 'not_done': [{name, path, key,
  why}], 'refused': [{name, path, key, why}], 'total', 'key': None, 'from_key': None}`. A `not_done` entry's `why` is
  the refusal or failure text for the file that stopped the batch, and "Not started: the batch stopped before this
  file." for the files after it ("Not started: cancelled." / "Not started: the app is closing." when Cancel or
  closing stopped it before that file began). `refused` lists the rows the confirmed plan refused (never started),
  with the plan's refusal. The end line in `actions.log` carries the same `done`, `not_done` and `refused`.
- `actions.log`: a start and end line with op `inbox-batch` (paths, sizes, targets) and one start/end per file (op
  `move`, `batch` = its id). History: "Move from Downloads (batch)", the batch's id in `batch`; the startup note says
  "a Downloads inbox move did not finish", never a Holding batch. `close()` waits for it like a Holding batch
  (`BATCH_CLOSE_WAIT`; the copy itself is cancelled by close).

## Library API (for the UI)

```python
inbox_settings() -> {'path', 'on', 'target_root', 'target_root_effective', 'target_why',
                     'target_choices': [{'id', 'label', 'side'}], 'error'}
set_inbox(path: str) -> None          # '' = off; ValueError with the refusal; saves, drops old rows, (re)starts polling
set_inbox_target(root_id: str) -> None  # '' = automatic; ValueError unless a turned-on comfyui source
downloads_folder() -> str             # the real Downloads folder ('' when none)
inbox_status() -> {'on', 'path', 'polling', 'last_poll' (wall time | None), 'ready', 'waiting', 'scanning', 'error'}
inbox_list() -> list[dict]            # see "Suggestions"
inbox_waiting() -> [{'name', 'path', 'size', 'reason', 'why', 'since'}]
inbox_plan_moves(items) -> dict       # blocks (WSL free space, dry runs): off the UI loop
inbox_move_many(items, fingerprint) -> None   # starts the batch; follow action_status()
inbox_check_now() -> None             # a poll at the next moment (the thread wakes)
```

Every method that changes something refuses while inert (`SETTINGS_PROBLEM`).

## Test guard

While `RULZ_ML_TEST_ROOT` is set, an inbox folder outside the test root is refused (`set_inbox`, at start, and in the
poller's listing itself), and so is the real Downloads folder (`SHGetKnownFolderPath`, which ignores the tests'
`USERPROFILE`, and `%USERPROFILE%\Downloads` of the real profile) by name.

## Index

Additive only: index meta `inbox_path`; a new method `Index.set_kind(key, kind)` (rows after an inbox move). No new
table, no new column. Each inbox scan adds a row to `scans` that is never finished (`last_finished` is unchanged).
The 0.9.0 loader was run on a 0.10.0 `settings.json` (both inbox keys set): state `ok`, `roots` unchanged.

## Not tested for real

- No run against the owner's real Downloads folder or a real browser download (Chrome, Firefox, curl): the sequences
  are simulated on temp folders with a fake clock.
- The cross-side move Downloads -> WSL ComfyUI runs with the WSL helper mocked (copy, free); the Windows -> Windows
  cross-drive move runs for real on temp folders with `same_fs` patched.
- `SHGetKnownFolderPath` is only read (its answer is not checked against a known value on another PC).
- The poller thread itself runs only in one test that turns it on; the others drive the tick with a fake clock.
- Review fixes: the WSL `mtime_ns` of a side file is assumed to match Windows `lstat` for `shared_sides` (the WSL agent
  is mocked); no real quantized GGUF was measured (fake Q4_K and F32 files only); `set_inbox` / `add_root` / `close`
  run one after another in the tests, not truly at once; after close only the pin of the distro is checked, not a
  real WSL partial's cleanup; OneDrive placeholders are simulated by patching `fsops._is_reparse`.

## As built (0.10.0 core reviews: Codex, Antigravity, Grok)

1. **Fresh look before a plan and each move** (`Poller.fresh_problem`, used by `_ready_row`): the poll can be 30 s old,
   so the plan and `still_allowed` (right before `_run_one`) look again by path: `os.stat` equals the ready snapshot,
   no partial own name or partial sibling exists now, and no `.crdownload` / `.part` in the folder differs from the
   last poll. Otherwise the file is refused ("It started downloading again: ..." or "Another download ... is being
   written now") and the poller forgets it (`Poller.forget`: not ready, the minute starts again).
2. **Shared side files are bound**: a file whose side files a same-stem model shared at plan time records
   `shared_with_key` and `shared_sides` (`[name, size, mtime_ns]` of `<stem>` + side suffix, sorted; in the
   fingerprint). At the move, a different side-file set is accepted only when that same-stem model was moved earlier
   in this batch and the side files now taken are exactly the bound ones; otherwise "its side files changed".
3. **Overlaps on real locations**: `check_path` and `overlap_refusal` compare every folder as written and resolved
   (`os.path.realpath`: links and junctions followed; WSL folders by their `/mnt/<d>` Windows form) against the
   sources, workflow folders, holding override and the app's data folder, both ways (also `detect_workflow_folders`,
   `add_detected_*`). A folder whose real location cannot be told is refused. `overlap_refusal` also counts the saved
   `settings.inbox_path` (set_inbox saves before configure runs). Decision on a junction inbox: it is resolved and
   compared, and then refused anyway (item 16).
4. **Inbox rows not ready now are left alone** (`inbox.not_ready`): `_refusal` refuses every action on them, Hash all
   skips them (explicit keys too), and the pickle check and Civitai (`civitai_lookup`, the lookup run) skip them.
   Their rows and hashes stay; `inbox_list` lists only ready ones as before.
5. **Scan re-stat**: `_scan_ready` stats each file again after its header read and emits it only when size and
   mtime_ns still equal the ready snapshot.
6. **Result details**: see `last` above (`not_done[].why`, `refused`).
7. **set_inbox and the poller lifecycle**: `set_inbox` refuses while any file action runs (except the auto-empty) and
   while a stopped poller thread is still finishing. `set_inbox`, `configure`, `start_thread`, `stop_thread` and
   close's stop run under `Library._inbox_cfg_lock`; the check and save of `set_inbox` run under `Library._lock`, as
   the overlap checks of `add_root` / `add_workflow_folder` do. `configure` creates the poller and starts the thread
   only while `_closed` is false (checked under `_lock`); a running thread is kept across a folder change (each tick
   reads the current root; `apply` drops a scan of the old folder) and is stopped only when the inbox goes off.
8. **WSL distro pinned**: `run_moves` takes `lib._active` at the start and pins it (`batch._pinned`) around each
   file's `_run_one`, so a copy cancelled by close still cleans its WSL partial up.
9. **Cancel and destination**: after the re-plan the worker checks Cancel; `still_allowed` checks Cancel, the row's
   hash still valid, and the destination still listed, turned on, `comfyui` and not the inbox (`_dest_problem`, which
   the plan uses too: inbox files go to ComfyUI sources only).
10. **No settle time while waiting**: a file waiting as `partial`, `empty` or `download` gets `stable_since = now` at
    every poll, so the minute starts only once nothing writes (aria2 pre-allocates and keeps size and mtime steady).
11. **Suggestions**: a Civitai type with no folder here (MotionModule, Hypernetwork, Other, any unknown type) gives no
    suggestion, not a header guess. The Library's kind (`classify`) is unchanged; only the suggestion reads the tensor
    names (`headers.tensor_facts`, cached): a header `lora` with no LoRA marker and `model.diffusion_model.` tensors
    (classify's own diffusion hint) is suggested as a checkpoint (then `diffusion_models` when it is diffusion only);
    an adapter with `ss_*` metadata and no known marker (GLoRA, IA3) stays `loras`. `NOT_DIFFUSION_PREFIXES` gained
    `text_encoder.` and `text_encoder_2.`.
12. **Free space per disk**: the plan asks free space at each file's destination folder and sums per file system
    (side + device number of that folder from the side's `stat` op with `dev_of`; the folder itself when no device
    is known), so two sources on one disk share it.
13. **Small races**: the tensor cache is read and written under a lock and the computed value is returned.
    `save_settings` refuses roots with the inbox id or kind `downloads`, and keeps the current `inbox_path` and
    `inbox_target_root` (only `set_inbox` / `set_inbox_target` change them).
14. **Whole-file proof for inbox files** (`headers.inbox_unfinished`, inbox scan only): safetensors (length check),
    GGUF (`gguf_data_end`: the whole key table and tensor table parsed, the data start aligned by `general.alignment`,
    the last tensor's offset + size by `GGML_TYPES` within the file; a type not in the table counts by offset;
    `GGML_TYPES` was checked against llama.cpp's `gguf-py` `GGML_QUANT_SIZES`; string arrays are skipped without the
    16 MB budget, so a large tokenizer is not taken for damage),
    zips (torch.save `.ckpt` / `.pt` / `.pth` / `.bin`: a readable end-of-central-directory record with entries), a
    `.bin` holding safetensors or GGUF. Anything else (a pickle `.ckpt` / `.pt` / `.bin`, `.onnx`) cannot be proved and
    is `maybe_unfinished`. Such a file is shown, never ticked, refused in the plan ("may be an unfinished download",
    checked before the hash), and **not hashed** (not queued by the inbox scan, Hash all or `start_hashing(keys)`;
    `inbox.no_hash`): it can never be moved
    from the inbox, and hashing would read a file that may still be growing. Files outside the inbox are judged as
    before.
15. **Poller thread lifetime**: `stop_thread` keeps the handle while the thread lives (`STOP_WAIT` 10 s) and returns
    False; no second thread starts while one lives; `close()` then leaves the index open, as for the batch thread. The
    inbox scan watches `lib._shutdown` between files (not the poller's own stop event: a turn-off lets the tick end
    and `apply` drops its rows), and every header read is bounded in size (100 MB safetensors header, 16 MB GGUF key
    budget; `gguf_data_end` skips arrays without reading them). The poll's `.bin` check and a zip's central-directory
    read watch neither event; they read the start of the file or the zip's directory only.
16. **Reparse points**: an inbox folder that is not a plain folder (a link, junction or other reparse point,
    `fsops._plain_dir`) is refused after the overlap checks. The poller and the inbox scan skip any entry whose lstat
    has `FILE_ATTRIBUTE_REPARSE_POINT` (OneDrive placeholders read as regular files to `os.stat`; a move would
    download them), as the holding folder does.

### Codex re-review of the fixes

- A. `gguf_data_end`: a tensor of a type not in `GGML_TYPES`, or whose element count is not a whole number of blocks,
  makes the file unproven (`headers.Unproven` -> `maybe_unfinished`); a tensor whose offset + size is past the end of
  the file (nonsense dims included) is "cut off".
- B. `inbox.not_ready` now also takes the fresh look (`Poller.fresh_problem`: lstat and stat of the file, partials,
  active downloads) wherever an inbox row is acted on: `_refusal` (Move, Delete, Rename and their plans),
  `start_hashing` (Hash all and explicit keys), the pickle check, `civitai_lookup` and the Civitai run. A pass over
  many rows shares one listing of the inbox folder (`inbox.Look`, `Poller.look`).
- C. `save_settings` and `update_settings` check, under `self._lock`, every new or changed source and workflow folder
  against the inbox with `overlap_refusal` (the `add_root` / `add_workflow_folder` rule), besides the reserved id and
  kind (`Library._check_inbox_sources`).
- D. The poller resets a file's settle start whenever another download in the folder is active, whatever reason it
  shows (a file in its first minute earns no time while a `.crdownload` / `.part` grows).
- E. The zip proof (`headers.zip_whole`) no longer trusts `zipfile`: the end record must end the file; a central
  directory over 64 MB or 200,000 entries is unproven without being read; each entry's local header signature must
  be at its offset and its local header, name, extra and compressed size must end before the directory (zip64 sizes
  and offsets read from the zip64 extra field). Only the end of the file, the directory and 30 bytes per entry are
  read.
- F. `fresh_problem` lstats the file too and refuses it when it is now a link or reparse point ("a link or a cloud
  placeholder now"), as the poller skips such entries.

### Grok review of the fixes

- G. An inbox row that is ready but unproven (`header_ok` false: a pickle `.ckpt`, `.onnx`, an unfinished GGUF or
  zip; `inbox.unproven`) is refused for Move and Rename in `_plan` (so `plan_action` and the action itself) with
  "may be an unfinished download ... Move it by hand if you know it is complete", so a cross-drive or WSL move never
  hashes it. Delete (to Holding, no hash) stays allowed; its plan's first warning says the file may still be
  downloading. Each Library record has a new field `move_allowed` (False for such rows; `actions_allowed` is
  unchanged and still covers Delete): the UI should hide Move and Rename when it is False.
- H. For a same-stem pair, the side files the second file takes after its sibling moved are compared by names and
  sizes with the plan's bound `shared_sides`, and their mtimes by the same Windows look that bound them
  (`_stem_side_files`), not by the idents of a plan made through the WSL agent (Linux whole-second mtimes of `/mnt`
  paths on drvfs).

## Known items after 0.10.0

- A move outside the inbox (the single Move) still carries the old row's kind until a scan reads the header again
  (the scan reuses a row's kind while its size and mtime are unchanged); only inbox moves set the kind from the new
  folder.

# 0.13.2: fixes from an audit

- **One id per real file.** Each record has `real_id` (`batch.physical` of its side and real path, without a look at the
  disk): `D:\x` and a WSL link that leads to `/mnt/d/x` are one file. `totals()`, `duplicates()`, the `duplicate` flag and
  `space()` count by it. Rename, Move and Delete warn about the rows of the other side with the same `real_id`.
- **The re-check result follows a rename or a move** (`Index.move_row(carry_verify=True)`), so a file found changed on
  disk keeps its flag. After a cross-drive copy it does not: those bytes were just checked.
- **`holding-folders.json`** in the data folder (`{'win': [...], 'wsl': [...]}`) names the holding folders in use. It is
  written when a file is held, when a listing finds entries, and before a source or the inbox folder leaves the settings
  (only a folder that exists).
  Only full paths that end in `.rulz-model-trash` are read from it. `held-list` takes them as `also`.
- **Workflow files:** one that cannot be opened (`workflows.UNREADABLE`) is shown as an error of the scan and tried again
  at the next one. What an earlier scan read from it stays, and while there is such a file no model counts as never used
  because of that folder. `workflows.PARSER_VERSION` is stored per folder (meta `workflow_parser:<folder id>`): when it
  is raised, every file is read once more (`Index.reread_workflows`).
- **A damaged header costs one file:** a GGUF tensor count over 1,000,000 is refused, and text the index cannot store is
  made storable.
- `remove_root` refuses while a file action runs. `add_root` and `add_workflow_folder` refuse a Windows path that is not
  a full path (`D:` means `D:\`).
- A re-check run leaves out WSL rows while WSL is not available. A file action frees one file from a paused queue without
  starting the next one. Files hashed during a Civitai run get a run of their own after it. The pickle check starts again
  after the automatic emptying.
- **Page:** a dialog is made in the page's own layout (`common.page_slot`), never in a list or panel that is redrawn; a
  background task shows a message in its tab's slot (`common.in_slot`).
- The tray and the start look for a running copy without the user's proxy.
- **Known:** the kind of a file indexed before 0.13.2 stays until the file changes (the scan reuses it). A Pause pressed
  while an automatic scan is already running is undone when that scan ends and starts hashing.

# 0.13.3: less work for the same result

- **The index revision moves only when a row differs.** `upsert_file` writes only `seen_scan` for a row that is the same
  (returns False), `finish_root` bumps only when it dropped a row, `put_update` only when the answer (without
  `checked_at`) differs. The end of a scan bumps the page's own counter once, because previews and samples next to the
  files are not in the index.
- **`_plan(warnings=False)`** in a running batch leaves out the dialog texts (they need the whole library view, which each
  moved file resets). Every check, dry run and identity comparison stays.
- `side_files(path, entries)` and `local_candidates(path, by_name)` take a folder listing the caller made for that one
  call. Only lists that show names do that; a plan or a file action always looks at the folder itself.
- The pickle check stops at the first 64 KiB when the walk of the whole file would end there too.
- **Page:** see "Redraw only what changed". One background read at a time on the Space and Runs tabs; a change during a
  read is read after it. `busy` switches the buttons of the Duplicates and Holding tabs without drawing the lists again.
  The three status lines in Settings are polled only while that tab is open.

# 0.13.5: speed (start, scan, hashing, plans)

- **Start.** The launchers run `rulz_model_library.depcheck` (metadata and files of the libraries, nothing imported; any
  doubt = pip runs) instead of `import nicegui`. `main.start_rescan` begins the rescan of every start 2 seconds after
  the server is up and tries again every 5 seconds while a file action or another scan runs (`rescan` returns whether it started). When
  pip fails but NiceGUI imports, the launchers start with what is installed.
- **Reading ahead.** `blocks.read_blocks(f, size)` gives a file's 8 MiB blocks; from 32 MiB on a thread reads the next
  ones (three buffers) while the caller hashes. Always inside `contextlib.closing`: closing it ends the thread before
  the file is closed. A block is only valid until the next one is asked for. Used by the hash and the re-check on both
  sides; the checks of the opened file before and after the read are unchanged.
- **`wsl_agent.py`** imports `fsops` and `headers` only in the commands that need them: hashing starts one process per
  file, without a bytecode cache.
- **One listing per plan.** `fsops.FolderIndex` answers `side_files` for many files of a folder. It is used by lists that
  show names and by the dry runs of one `hold-plan` (now for Windows files too), and one `inbox.Look` serves one inbox
  plan. **A real action never gets either**: `run_op` drops `listings` unless `dry_run` is set, and the re-plan and
  `_ready_row` right before each move look at the folder again.
- **Index.** `light_rows()` = `all_files()` without the headers' metadata, for the run links, the re-check planner and the
  pickle list. The JSON values of `all_files()` are shared between calls: read only. `set_workflow_scanned` writes
  nothing when the marker is there, so a rescan that finds nothing new leaves the library view as it is.
- **`runs.load_runs`** keeps the run records it parsed and reads a file again when its size, time or identity differs, or
  when it was written less than 5 seconds before it was read.
- **Page.** At page open the Holding entries are counted, and drawn when the tab is opened. Opening the LoRA runs tab
  draws the runs again only when one differs; **Refresh** always does. Only sample pictures of steps with a listed file are
  opened.
- A close during a scan does not link the runs any more (the next start's rescan does); a cancelled scan still does.

# 0.13.6: less memory (same results)

- **One library view at a time.** `_assemble()` drops `_cache`, `_dup_cache` and `_real_cache` before it reads the rows, and
  lets each row go once its record is made. A long worker (the Civitai lookup, the update check) must not keep the list
  of records while it runs.
- **Index.** `all_files()` finds a JSON text it parsed before by the SHA-256 of the text, and files share equal metadata names
  and short values (not through `sys.intern`: Python 3.12 never frees those). `iter_light_rows()` gives `light_rows()` one
  at a time: read it to the end before writing to the index. `unhashed_for_queue()` is what "Hash all" reads.
- **Headers.** The signature in `compact()` is still the SHA-1 of `json.dumps([meta, body], default=str)`, hashed in slices.
- **Pickle check.** When the first 64 KiB do not decide, a file whose first pickle ends there is tried on 1 MiB before up to
  64 MiB are read. The verdict and `checked_bytes` are those of the whole read.
- **`action_history`** parses a line again only for the rows it returns. **`records_csv`** encodes while it writes.
- **Page.** The Library table's rows are held once per browser tab (`_drawn_rows`; the table's page has the same dicts:
  never edit them).

# 0.13.7: links from workflows

- `missing_links` accepts a ref's `url` only when its raw text starts with `https://`, one of `LINK_HOSTS` or a subdomain of
  it, and then `/`, `?`, `#`, `:443` or the end, with no backslash or control character anywhere. Do not go back to
  `urlsplit` for this: it and a browser can name different hosts for one address. Anything else gets the search links.

# 0.13.8: fixes of an audit

- **Index writes** are `with conn:` or roll back by hand. A write that gives up on a lock must never leave its transaction
  open: the thread would read old rows and fail every later write.
- **Index write after a file operation** (`_index_row`): code `index`, and the message says what did happen to the file. A
  batch adds its own "was moved to the holding folder, but then"; the inbox counts the file as moved.
  A copy whose original could not be held keeps the hold's own code: `index` always means the whole action worked.
- **`held()`** still returns the side it could list. `held_problems()` names the sides it could not, and `space()` has them
  in `holding.unread` (only when there are any). The Holding tab never says "Nothing" while there is one.
- **An entry in `moving` with none of its files present** is `emptiable`: `fsops.empty` checks that itself, by hand only
  (never with `older_than`). The entry folder is removed first, so anything in it keeps the journal.
- **Windows junctions** (`_linked_drive`): the drive a file is really on is used only when its volume differs from the one in
  its path. A `subst` drive keeps its own letter; a network drive still has no holding folder.
- **A verified copy's plan** asks the destination's file system whether the partial's longer name fits.
  Windows says it with error 123, 206 or 3, not ENAMETOOLONG.
- **Pickle check, `RULES_VERSION` 3:**
  - Zip: the directory must be where the end record (or the zip64 record its locator names) says. `zipfile` finds it by its
    size, PyTorch by the offset. Otherwise `unknown`.
  - Zip: an entry counts by both its names (`filename` can come from extra field 0x7075, which PyTorch ignores).
  - Tar with the members `storages`, `tensors` or `pickle`: walked for `danger`, never better than `unknown`. The same file
    is walked as a raw pickle too.
- **Messages after an await in a dialog** go to the page's layout (`page_slot()`, `in_slot(self.page)`), as the dialog may be
  deleted by then.
- **Start scripts:** the environment is looked at only when depcheck failed, and made again only when its Python is gone or
  too old, or when it has neither NiceGUI nor a working pip. The base Python is checked before anything is removed.
- **Listening:** an address that cannot be used has its own message. The tray watches 127.0.0.1, so it refuses an IPv6
  address; `--console` accepts one.

# 0.14.0: missing models and "Needed by"

- **`workflows.unmet_refs(rows, records, comfy_sides, comfy_roots)`** is pure: the models the workflows name and ComfyUI
  cannot load, one entry per cleaned name and folder kind. Met means an exact `RecordIndex.find` match, unless ComfyUI is
  on one side only and every match is on the other. `RecordIndex.under` adds the ComfyUI folders that are not in
  `MODEL_DIRS`: a file in the folder the ref names (`frame_interpolation`), in `t2i_adapter` for `controlnet`, or, for a
  ref that gives no folder, in any such folder (`animatediff_models`). Names keep their case (WSL). No text it, `check_refs` or `missing_links` returns holds a lone surrogate: NiceGUI cannot send one.
- **`Library._unmet()`** runs it over the turned-on workflow folders and the library, without the Downloads inbox and
  without links whose target is gone. It is cached (the inbox asks every few seconds) and keeps small dicts, at most
  `MISSING_FILES` per model and shared between models, never the records.
- **`Library.missing_models()`** gives each entry one reason, first match wins: `other_side`, `holding` (held from that
  exact place), `inbox` (a complete download that is not a copy of a library file), `elsewhere`, `holding_elsewhere`,
  `not_found`. The page never says a file is deleted. `notes` say what makes the list incomplete. It lists the holding
  folders, so it runs off the UI loop. `missing_version()` is cheap and does not change with hash progress: the page
  reads again only when it changed, on opening and on **Refresh**.
- **`held()`** entries have `restorable`: whether Restore accepts them.
- **Restored files:** Restore adds no index row, so the restored model paths are kept in memory and count as present until
  a complete scan of their source, or until they are held, moved or removed.
- **Read marks:** the index's `meta` table has one mark per source, tied to its side and path, set by a complete scan and
  cleared by one that failed or was cancelled. An index of an older version marks, once, the sources its finished scans
  listed.
- **Inbox rows** have `needed_by`, `needed_total`, `needed_folders` and `needed_note`, and `suggest_from` can be
  `workflow`. `inbox.ref_folder` checks the raw name before `clean_name`: a leading slash, a drive letter, `..`, a skipped
  folder, more than 4 folders or a name `fsops.check_segment` refuses gives no suggestion. A row is not ticked when the
  workflows disagree, when the folder does not fit the header or Civitai kind, or when neither knows the kind. The move
  plan, its fingerprint and the move are unchanged.

# 0.15.0: true free space for WSL

WSL keeps its files in a virtual disk (`ext4.vhdx`) on a Windows drive, and reports that disk's own (large) free
figure although the Windows drive may be nearly full. This release reports the drive and warns. It never shrinks the
file, stops WSL or runs a `wsl` command for this, stores nothing and sends nothing.

## `wslhost.py` (Windows side only; `wsl_agent.py` never imports it)

- `distro_disk(distro) -> dict | None`: `{'vhdx', 'vhdx_bytes', 'host_label', 'host_free', 'host_total'}`. It reads
  `HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss\{guid}`: `DistributionName` (compared without case),
  `BasePath` (a leading `\\?\` taken off, `%VAR%` expanded), `VhdFileName` (default `ext4.vhdx`, a plain file name
  only) and `Version` (1 gives `None`). `vhdx_bytes` is the size on disk (`GetCompressedFileSizeW`), as the file may be
  sparse. The host figures are `shutil.disk_usage` of `BasePath`. `None` off Windows and on anything unreadable or odd;
  it never raises, and one bad subkey does not hide the others. Under `RULZ_ML_TEST_ROOT` the real registry is not read.
- `shortfall(nbytes, host, where)`: the warning text, or `''` when `nbytes + fsops.FREE_MARGIN <= host_free` or
  `host` is `None`.

## Library

- `wsl_disk() -> None | {'distro', 'vhdx', 'vhdx_bytes', 'used', 'free_inside', 'host_label', 'host_free',
  'host_total', 'held_back'}` for the active distro. `used` and `free_inside` are `disk_usage` of the distro's root over
  `\\wsl.localhost` (with the trailing backslash Windows wants on a share); `held_back = max(0, vhdx_bytes - used)`, an estimate. `None` when no turned-on WSL folder is on
  WSL's own disk (not under `/mnt/<x>`). It can start the distro: call it off the UI loop.
- `space()` adds `'wsl_disk'` only when there is one.
- `disk_space()` chooses the WSL folder among those not under `/mnt/<x>` (these count for the drive `X:`), and the `WSL` entry also has `host_label`,
  `host_free` and `host_total` when they are known.

## Warnings (never a refusal)

- A single move that copies into a WSL folder not under `/mnt/<x>` warns when all moved bytes plus `FREE_MARGIN`
  exceed `host_free`. Not with `warnings=False`.
- The inbox plan has no such warning per item, but one line in its `warnings` for the summed bytes of the included
  copies into WSL's own disk.
- The drive is read at most once per plan. The warnings are in neither fingerprint, so changing free space never
  causes `PlanChanged`. All refusals and free-space checks are unchanged.

## Pages

- Space tab (both looks): a **WSL disk** card when `space()` has `wsl_disk`, also on the empty library; **Low space**
  (icon and words) when `host_free / host_total < 0.10`.
- New look: the WSL meter also says `C: N free` (`, low` under 10%, and then the bar is marked low). `host_label` and
  `host_free` are part of the meter's change check.
- The Space lists wrap in a narrow window, and under 700 px the new look's page is never wider than the window.

Not tested for real: the registry layout and `GetCompressedFileSizeW` on a running distro's disk file.

# 0.16.0: verified backup (level 3)

Copies of chosen model files in a folder on another drive, checked, and copied back on request. `backups.py` (all the
logic), thin methods in `service.py`, `ui/backup_tab.py`. Built and tested with temp folders as drives and a fake WSL
helper. **Not tried on a real USB drive or with a real WSL disk.**

## Promises

- An original is only ever read.
- Nothing on the backup drive is overwritten or deleted by the app, except the partial copies `fsops.op_copy` made
  itself during a copy that failed, and an empty folder it just made. A damaged marker or manifest is renamed to
  `.broken-<time>`.
- **Backed up** (state `ok`) means: copied, read back, flushed, and seen again under its final name on the right drive.
- A drive that is not connected never turns a result into `missing` or `changed`.
- No backup file ever becomes an index row.

## The folder and the marker

- Settings `backup_path` (the full local path of the `RulZ-Model-Backup` folder, `''` = off) and `backup_id` (32 hex).
  Both good, or off. `save_settings` carries them over and `update_settings` refuses them.
- `set_backup_folder(parent)` makes `<parent>/RulZ-Model-Backup`, or takes that folder when it is given itself, with the
  marker `rulz-backup.json`: `{"version": 1, "id": <32 hex>}`. A good marker is taken over.
- Refused: while an action runs; a UNC path; a network or CD drive; a folder inside a backup folder; a link, junction or
  non-folder anywhere in the path; a holding folder; overlap in either direction with a source, a workflow folder, the
  inbox, the data folder or a holding folder; a folder of that name with other content and neither a marker nor
  manifests; a marker of a newer version.
- A marker that is missing or damaged in a folder with good manifests gives `needs_marker`: `use_backup_folder()` writes
  it again. A marker with the right id on another volume than the one remembered gives `copied_drive`:
  `use_backup_folder(new=True)` gives that drive its own id, and its manifests are read as a new backup folder.
- `turn_off_backup()` forgets the two settings only. Nothing on the drive or in `backups.json` changes.

## On the drive

- One folder per content: `<first 16 hex of the SHA-256>`, or with `-2` to `-9`. In it the model, its side files and
  `backup.rulz-manifest`.
- Manifest (at most 1 MiB): `{version: 1, sha256, name, size, files: [{name, size, sha256}], kind, origin: {side, path},
  mtime_ns, copied_at, app}`. A new one is written under a temporary name, flushed and renamed without overwriting.
- Everything read from the drive is untrusted: small plain files only, folder names of that form, a manifest's SHA-256
  must fit its folder, names must be plain (no path, no partial name, not the marker or manifest), at most 64 side files.

## `backups.json` (data folder)

`{version: 1, places: {<backup_id>: {volume: st_dev or null, items: {<sha256>: {folder, name, size, files, kind,
origin, copied_at, checked_at, state, uncached, finished, error}}, partials: ["<folder>/<partial name>"]}}}`

- Item `state`: `ok`, `unconfirmed`, `unchecked`, `missing`, `changed`, `error`.
- Every write is atomic, with the previous content kept as `backups.json.bak` first.
- A file that cannot be read, is damaged or is from a newer version is never written over. New backups are refused;
  Check and Copy back work from the manifests, with results kept in memory only. For a damaged or newer file:
  `restore_backup_store()` (the `.bak`) or `rebuild_backup_store()` (from the manifests of the current folder, every
  entry `unchecked`), both keeping the old file as `backups.json.broken-<time>`.
- A backup folder the list does not know is read into it from its manifests, as `unchecked`. Choosing the folder again
  and **Check the backups** also add backups on the drive that the list does not have (made by another PC, or not
  readable before). Known records stay.
- `finished` False: the last steps of the backup did not end. Whatever a check says, only backing up again makes it `ok`.

## States

- Folder (`backup_look()['state']`): `off`, `connected`, `not_connected`, `other_drive` (no marker and no manifests, or
  another id), `copied_drive`, `needs_marker`, `read_only` (only after a write failed: the app never writes to find out;
  a later backup may still try). `connected` and `read_only` count as usable.
- List (`status`): `none`, `backed_up` (state `ok`), `unconfirmed`, `unchecked`, `missing`, `changed`, `error`.

## Library methods

A refusal is a `ValueError` whose text can be shown. `PlanChanged`: show a new plan.

- `backup_look() -> {state, message, path, free, total, leftovers: [{path, size}], store: {state: ok|missing|unreadable|
  damaged, detail, read_only, backup_ok}}`. Changes nothing. Blocks.
- `set_backup_folder(parent)`, `use_backup_folder(new=False)` (both answer like `backup_look`), `turn_off_backup()`,
  `restore_backup_store()`, `rebuild_backup_store()`.
- `backup_list() -> {state, connected, message, store, items}`. One item per SHA-256 of the library and the stored
  backups (`in_library` False when no file has it), and one per file without a current hash (`sha256` `''`). Item keys:
  `sha256, key, name, path, side, size, kind, copies, in_library, reason` (`trained`, `favourite`, `not_on_civitai`,
  `not_looked_up`, `other`), `favourite, default, why_not, status, backup_name, folder, origin, copied_at, checked_at,
  uncached, error`. `path` is the file in the library now, `origin` where the backup was made from. `default`: trained or favourite, no `why_not`, no `ok` record. Blocks.
- `backup_plan(shas) -> {items, included, refused, total_bytes, free, warnings, fingerprint}`; item: `sha256, key, name,
  path, side, size, target, files: [{path, size, model}], already_there, refusal, warnings, included`. Blocks.
- `backup_run(shas, fingerprint)`: in the action slot, op `backup-batch`. `last`: `{op, ok, code, message, time, total,
  done: [{sha256, name, path, to, adopted, note}], not_done: [{sha256, name, path, why}], refused}`.
- `backup_check(shas=None)`: op `backup-check`. `last`: `{op, ok, code, message, time, done: [sha256],
  bad: [{sha256, name, state, error}], total}`.
- `copy_back_plan(sha, root_id, folder, new_name='')` (the answer of `plan_action`) and `copy_back(..., fingerprint)`:
  op `copy-back`.
- `missing_models()`: reason `backup`, and every item has `backup`: `None` or `{sha256, name, size, state, copied_at,
  checked_at, connected}`. `missing_version()` includes the store revision, the last seen state and the id.

## Plan and run

- Refused per content: already `ok`; only in the Downloads inbox or gone; a file no action may touch; a hash that is not
  current; a problem flag other than **Unsafe pickle** (a warning); a link without a model file name; a size that
  differs from the index; a name the list could not hold (over 255 bytes, also as a partial); the same volume or drive letter as the backup folder, or WSL's disk file on that drive; a
  file of 4 GiB or more on FAT; a date outside 1980 to 2107 on FAT or exFAT; the sum so far plus 1 GiB not fitting; no
  free folder name.
- A Hugging Face cache only file has `why_not` in the list.
- A model file of the same size already in a folder of this content is reported as `already_there`; the plan does not
  hash it. The run reads it first: equal, it is adopted (record, and a manifest where there is no good one); else a new
  copy goes to the next folder. It can be adopted even when there is no room for a new copy.
- A `changed` record's folder is left alone: the new copy takes another name.
- The fingerprint covers the backup id and path, and per content the file, its identity, the side files, the target
  folder and the files that would be read. Not free space, operation ids or partial names.
- The run takes one file at a time, plans it again, and stops at the first failure, on Cancel or on closing. Finished
  backups stay recorded. Scans and other file actions are refused meanwhile (the automatic emptying aside).

### Order per file, and what a crash leaves

| Step | A crash here leaves | Next time |
| --- | --- | --- |
| 1. The right drive is there; `mkdir` of the content folder (never its parents) | An empty folder | It is skipped, the next name is used |
| 2. Partial names recorded in `backups.json` | The same, with names recorded | As above |
| 3. `op_copy`: every file to a partial, read back, then renamed (side files first, the model last) | Partials, maybe some side files under their final names | Partials are listed as leftovers |
| 4. Recorded as `unconfirmed` (`finished` False), its partials taken off the list; manifest written | A complete copy, `unconfirmed`, with or without a manifest | Read, compared and adopted |
| 5. Files flushed (folders too on Linux) | A complete copy with a manifest, `unconfirmed` | Adopted |
| 6. The right drive again, every file seen with its size | The same | Adopted |
| 7. Recorded as `ok` | Recorded | Nothing to do |

- A failure in steps 4 to 6 leaves the record `unconfirmed` and stops, also when the drive is gone.
- A failed copy (step 3): the folder is removed only when empty. `op_copy`'s word that a partial is gone counts only when
  the right drive can be looked at afterwards.
- A copy that does not match the SHA-256 (`backup-mismatch`) records nothing; the page offers a re-check of the original,
  never **Hash the original again**.
- An action without an end line is logged at the next start; nothing on the drive is removed.
- The app's own `.new` temporary files of the marker or manifest can stay after a crash; they are not listed.

## Check

Reads every file of a backup with `fsops._open_verify` and compares size and SHA-256, never times. A result that is not
good is read a second time, and stored only when the right drive is still there. `missing` is for the model; a side file
that is gone or differs gives `changed`. A read error never replaces `changed`. An `unconfirmed` backup stays
`unconfirmed` when it matches: only backing it up again finishes it. Oldest check first.
Results are written to the list at most every 5 seconds and at the end. Can be cancelled. Writes nothing
to the drive.

## Copy back

- No index row. The source is the backup, hashed while it is copied against its SHA-256; any record state may be tried
  when the model is there with its size.
- The destination is checked like a move target (a turned-on source that takes files, not a backup folder). The model is
  never overwritten; a side file whose name exists is left out and named. `new_name` renames model and side files.
- The copied model gets the manifest's `mtime_ns`.
- A WSL destination runs in the agent with the source as `/mnt/<x>`. When the agent does not see the file, the plan is
  refused and names `wsl --shutdown`. Nothing is written over `\\wsl.localhost`. A destination on WSL's own disk keeps
  the 0.15.0 free-space warning.
- A crash leaves a partial (and perhaps some side files) in the destination; the action log names the partials.
- After success the model counts as present for **Missing** until the source is scanned; the page offers the rescan.
- `op_copy` gained optional fields, used only here and by the backup: `skip_existing_sides`, `new_name`,
  `dest_must_exist`, `mtime_ns`, and the result `uncached`. `uncached` False means a drive refused unbuffered reads on
  Windows; on Linux it is best effort.

## Protection from scans and actions

- `headers.in_backup(path)`: a path segment named `RulZ-Model-Backup`, in any case. Such folders are skipped, as are
  folders holding `rulz-backup.json` (renamed copies), roots and folders that really lead into one, and link files whose
  target is in one.
- A backup folder is refused as a source (added or detected), the inbox, a workflow folder, the target of a move or copy
  back (also an inbox move), and as part of a folder suggested for an inbox file from a workflow. A file listed by an
  older version inside one is refused for every action and as the kept copy, and leaves the list at the next scan.

## Missing view

Reason `backup` comes after `elsewhere` and before `holding_elsewhere` and `not_found`. It matches the name on the drive
or the original name without case, with the same folder kind when both are known; `missing` and `changed` records are
left out.

## Errors

Codes: `not_connected`, `changed`, `cancelled`, `nospace`, `read_only`, `backup-mismatch`, `unconfirmed`, `store`,
`exists`, `os`, `invalid`, `busy`, `backup-bad` (a check found bad backups). History labels: **Back up**,
**Back up (batch)**, **Check backups**, **Copy back from backup**.

## Limits

- Two partitions of one physical disk count as two drives. A sector-by-sector clone cannot be told from the original.
- WSL's disk file is found through the registry; when that cannot be read, a WSL file on the backup's drive is not
  refused.
- Not scheduled. No network drives. No way in the app to delete a backup or to forget its record.
- A stray `rulz-backup.json` in or above a source folder hides that folder from scans.
- A backup whose library file changes stays under its old hash; the new contents are a new, not backed up entry.

# 0.17.0: repair from a healthy copy (level 3)

A file flagged **Changed on disk** is replaced by a verified copy of its healthy twin, from the library or the backup.
`repairs.py` (all the logic), thin methods in `service.py`, `fsops.op_repair_stage` and `fsops.op_repair_swap`.
Built and tested on Linux, the WSL side with the real helper as a local process. **Not tried on Windows, with a real WSL
disk, with a model that ComfyUI has open, or with a real power cut.**

F = the damaged file, D = the healthy copy, E = the SHA-256 F should have, X = the one the re-check found.

## Promises

- Nothing is ever overwritten. F's damaged bytes go to Holding and are never emptied automatically or by **Empty all**.
- D and the backup drive are only read.
- F is not touched before a complete replacement, read back and equal to E, lies next to it and the record is on disk.
- After a crash, a kill or a lost WSL answer the app finishes, undoes, or says what is where. It says "repaired" or
  "in its place, as it was" only after having looked.
- While a repair is open, E and the flag cannot be lost.

## The two operations (`fsops`, on the side of F)

- `repair-stage` (long, can be cancelled, F and D are only read). F and D must be plain files (no link, no cloud file)
  and the ones that were planned (size, mtime_ns, inode), D of F's size. F is read from the disk: equal to E gives
  `healthy` and nothing is written; neither E nor X is refused (`unstable`). D is copied to
  `<F>.rulz-repair.rulz-partial-<12 hex>` next to F, read back and compared with E (`repair-donor` when it differs). The
  copy gets F's mtime_ns (and mode on Linux); a drive that does not keep the time is refused. Any failure or cancel
  removes only this call's own partial.
- `repair-swap` (short, never cancelled, can always run again with the same request). F goes to Holding alone
  (`hold(model_only=True)`: reason `repair`, `check_pending` True, the repair's nonce, sha256 X), then the staged copy
  gets its name, both with `rename_noreplace`. It judges what is there by size, mtime_ns and inode (never the device
  number), else by SHA-256. Right before every unlink and before the hold it looks again; when something changed while
  a file was read (minutes for a large model), it starts from the beginning and then judges every file by its SHA-256.
  After five such rounds it stops with an error and everything stays. On Windows a rename refused because a program has
  the file open is tried again for 2 s. On POSIX one runs at a time (`flock` on `~/.rulz-model-library-repair.lock`, or
  in the temp folder; code `busy`).
  Before every result the file that now has F's name (else the held one) and, on POSIX, the folders are flushed.
- `repair-swap` results: `repaired`; `undone` (F has its name, `why` says what stopped it); `put-back` (someone put F
  back); `name-taken` (another file has the name, F is in Holding); `other-file` (another file has the name, nothing
  was moved); `moved-away` (only in a later run: no file has F's name, the staged copy is gone and F is in Holding, so
  the repair probably finished and the user moved the repaired file; nothing is changed); `stuck` (what is left is at
  `held` and `partial`); `unclear` (see the next point; nothing was held, moved or removed); `unreachable` (the folder
  is not there). An error means that nothing is known.
- The Holding entries of this repair are found by its nonce. A journal that cannot be read is tried three times. When it
  stays so, is gone while its file is there, or when the file in this repair's entry is not the damaged one, nobody may
  say "not in Holding": the answer has the reason in `unsure`, and without the good file at F's name it is `unclear`.
  `others` in the request (ids that could not be read when the staged copy was made) and entries that name another nonce
  do not count.
- F is put back from Holding while the staged copy is still there (it is bad or unreadable, or its rename fails), and
  also when the copy is gone but it is known that it never got F's name: in the first run, and in a later one with
  `not_placed`. That is part of every answer: True when the last step failed. So a known failure is `undone` or `stuck`,
  never `moved-away`.
- `repair-stop` (long: it reads F unless size, mtime_ns and inode show that it is the damaged file) gives a repair up:
  `stopped` with `found`: `good` (E), `damaged` (X), `other`, `unread` (`found_why`) or `gone`. The staged copy goes
  only when F is `good` or `damaged`, or is `other` with the damaged file found in Holding; `removed` says that it
  went. With `gone` or `unread` it stays, so a stop that could not end leaves a repair that can still finish.

## `repairs.json` (data folder)

`{version: 1, repairs: [{id, nonce, side, distro, volume (Windows, else null), root_id, root_path, key, keys, path,
real_path, expected, found, ident, size, mtime, partial, partial_ident: {size, mtime_ns, ino, dev, gen}, holding, donor,
others, time, result: {state, why, held, partial, holding_id?, size?, mtime?, unsaved?, not_placed?}}]}`

- Written after the staged copy is complete and before F is touched. When it cannot be written, the staged copy is
  removed and the repair stops. Removed only after every index write succeeded.
- When its removal cannot be written, the record stays in memory too (`unsaved` has the reason), and with it everything
  that is refused while a repair is open. Try again and the next scan only try the removal again; the next start looks
  at the record as at any other.
- `not_placed` True is written as False before `repair-swap` runs again: that run may finish and its answer get lost.
- `path` is spelled as in the library list, `partial` is normalised; they are compared normalised.
- Every write is atomic and flushed (on Windows the file once more after its replace), with the previous content kept
  as `repairs.json.bak` first. A file that cannot be read, is damaged or is from a newer version is never written over:
  no repair starts, and `notices()` has
  `{id: 'repairs-problem', kind: 'warn', state, detail, path}`.

## Run (op `repair` in the action slot)

1. Plan again; another fingerprint is `PlanChanged`.
2. Every row of the physical file is kept out of the hash queue and the re-check; WSL is kept awake.
3. Stage; the last look at Cancel and closing; the record; the swap.
4. For every row of the file (seen from Windows and from WSL, links to it too) with the size and time it has on disk:
   `set_hash(E)` where it differs, `put_verify(E, E, 'ok')`, and its pickle result is dropped. Never `set_verify_ok`.
5. The record is removed and the Holding folder remembered.

A WSL `/mnt/<x>` file that is also listed as a Windows file is repaired on the Windows side. Closing the app waits for
the short part, as for a batch.

| What fails | What is left | What the app says |
| --- | --- | --- |
| F or D changed since the plan | Nothing changed | A new plan |
| D is damaged too, disk full, or cancel | Staged copy removed, F untouched | Why |
| F is open in another program (Windows) | F untouched, staged copy removed | Close that program (`in-use`) |
| Another file takes F's name | F in Holding, staged copy removed, nothing overwritten | Both paths (`name-taken`) |
| The last rename fails otherwise | F put back from Holding | Why |
| Putting it back fails too | F in Holding, staged copy, the record | Both paths (`stuck`) |
| Killed before the record is written | F untouched, maybe a partial | The action shows as unfinished |
| Killed after it, at any point | The record; F in its place or in Holding | Finished at the next start, before scans |
| No clear answer (the WSL helper stops) | Everything, and the record | Not known; Try again (`unclear`) |
| The index cannot be written | F is good, the record | Repaired, the flag is not cleared yet (`index`) |

## Where a healthy copy can come from

1. Library files with the current SHA-256 E and no problem flag (**Unsafe pickle** is a warning), in a source that is
   turned on, not the Downloads inbox or a backup folder, and not F through a link, a hard link or another path. A
   Hugging Face cache file may be used. Order: F's side first, then those whose last re-check was fine, the cache
   last.
2. The backup of E when the right drive is connected, in any state but `missing`, when its model is a plain file of the
   right size. A WSL file reads it through `/mnt/<x>`, when the helper sees it there.
3. A Windows file whose only healthy copy is on WSL's own disk is not repaired from there: back up that copy first.

F is refused when it is a link or a cloud file, no file action may touch it, Holding is not possible, there is no valid
`changed` result, a repair of it is open, the record file cannot be used, a rebuild of the index waits, or this process
does not hold the instance lock. Warnings: other hard links of F (they keep the damaged contents), an unsafe pickle, a
backup whose last check was not fine, little room for WSL's disk file.

A read that the drive did not allow past its memory (`uncached` False) is never called proof: a `healthy` answer from it
does not clear the flag, and a repair says that the read-back may have come from memory.

## After a crash, Try again, Stop tracking

- At start, with the instance lock and records there, the action slot is taken as `repair` before the inbox and every
  other thread. A worker waits for the distro, runs `repair-swap` for each record, then the index step. Scans and
  actions are refused until then.
- `undone` and `put-back`: the rows say E and `changed` with X again, whatever a scan stored meanwhile, and the record
  is closed. `name-taken` closes it when the staged copy is gone, `moved-away` always. The others stay open. Before
  these two (and a file that another program changed first) close, the stored SHA-256 and re-check result of all rows
  are dropped (`Index.forget_contents`), so **Accept** cannot store X for other contents. If that cannot be written, the
  repair stays open.
- A record that says `repaired` or `index` is known to be finished: only the index step runs, never `repair-swap`, so a
  file the user moved since is not put back.
- What the start found is `action_status()['last']`, several repairs in one message, with `at_start` True. A page opened
  later shows it too, until the user closes it (`dismiss_notice('repairs-at-start')` takes `at_start` away).
- Not reachable (another or no distro, another volume, folder not there, no answer): everything is kept.
- A look that sees nothing (`unreachable`, `unclear`, `busy`) keeps what an earlier one found, and names the holding
  folder.
- No row shows the file (the index was built new): the record waits for a scan that lists it, or that read the source
  completely and shows that the file is not there any more.
- `repair_try_again(id)` does the same for one record.
- `repair_stop(id)` gives it up. State `repaired` or `index`: the index step first, without a read. Otherwise
  `repair-stop` reads F: `good` runs the index step as for a repair and says so; `damaged` keeps E and the flag;
  anything else, or a place that cannot be looked at, drops the SHA-256 and the re-check result of all rows and says
  what is not known (the file is hashed anew by itself when automatic hashing is on). When the index cannot be written
  the repair stays open, and its record says what this look found. The message has E and every place, says when the staged copy was removed, and says that the
  damaged file is in Holding only when it was found there; when Holding could not be read it names the folder and the
  reason.

## While a repair is open

- Its rows stay, whatever a scan, a look at the Downloads inbox or a change of the distro finds.
- Refused with one text: every file action on F or its twins, **Accept**, re-check, hash, Restore and Empty of its
  Holding entry, Rebuild the index, and removing, moving or turning off its source (for a file in the
  Downloads inbox: `set_inbox`). A rebuild asked for earlier waits.
- The page switches off what is refused (Hash again, Accept, the file actions, Rebuild index), with that text as the
  tooltip.
- Another holding folder may be chosen: the record keeps the one that was used.

## Also changed

- `start_hashing` leaves out a file with a valid `changed` result: a new hash would replace E.
- **Accept** takes the action slot, so it is refused while a file action runs and none can start in between.
- Holding: a `repair` entry has `expires_at` None and is skipped by the automatic emptying and by Empty all. Emptying it
  alone works, with a warning.
- Every plan dialog: Cancel while the plan is made again calls `cancel_action()` once the action has started.

## Library methods

- `repair_donors(key) -> {ok, refusal, file: {key, name, path, side, size}, donors: [{id, kind: library|backup, path,
  source, side, status, warnings, failed?}], none_text}`. Blocks. `file` is the row that would be repaired. `failed`
  True: this very file (size, mtime_ns, inode) gave wrong contents to a repair since the app started. It is listed last,
  the dialog does not preselect it, and it can still be chosen.
- `repair_plan(key, donor_id) -> {ok, refusal, code, from, target, holding, size, free, warnings, steps, fingerprint}`.
  Changes nothing. Blocks. `code` `donor-gone`: that copy cannot be used any more and there are others; the dialog then
  looks the copies up again.
- `repair(key, donor_id, fingerprint)`: `PlanChanged`, `DonorGone` (code `donor-gone`) or `ValueError`.
  `action_status()`: `phase` is `check`, `copy`, `verify`, `place` or `record`, and `look` (with an amount, no Cancel)
  while an open repair is looked at or given up; `last`: `{op, ok, code, message, time, key, from_key, holding_id,
  held_path, at_start?}`.
- `repair_open() -> [{id, name, path, held_path, state, text, can_try}]`, from memory; the one being worked on is left
  out. States: `waiting`, `unclear`, `busy`, `unreachable`, `stuck`, `other-file`, `name-taken`, `repaired` (waits for
  a scan), `undone`, `put-back`, `index`, `moved-away`, `unsaved` (ended, but its record cannot be removed).
- `repair_try_again(id)`, `repair_stop(id)`: start or raise `ValueError`; op `repair` too.
- `problems()` rows have `repairable` (flagged, and nothing known without a look at a drive refuses a repair),
  `repair_refusal` (the reason for a flagged file) and `repair_blocker` (the text while a repair of it is open).
  `repair_blocker(rec)` and `repair_refusal(rec)` give the same for any record, from memory.
- `rebuild_blocker()` has the reason while a repair is open or running, unless a rebuild is already asked for (it can be
  cancelled then).
- `action_history()` rows have `unchanged` (a repair that ended `healthy`). `space()['holding']` has `repairs` and
  `repairs_bytes` when there are damaged files of repairs; they are not in `not_checked`.

Codes: `''`, `healthy` (with `ok` True: nothing was changed), `stopped` (with `ok` True: `repair_stop`), `moved-away`,
`several` (the look at the start found different results for several repairs), `unstable`, `repair-donor`, `in-use`,
`name-taken`, `cancelled`, `unclear`, `changed`, `stuck`, and `index`, `not_connected`, `nospace`, `unsupported`,
`invalid`, `exists`, `unsafe`, `busy`, `os`. History label: **Repair from a healthy copy**, from D to F; its text names
the Holding folder.

## Limits

- Only for **Changed on disk**: the other flags have no trusted SHA-256.
- A kill before the record is written can leave the staged copy next to F. As for every copy, it is not removed:
  `app.log` names it at the next start, and the action log has it.
- The time a rename is repeated is the only wait for a program that has F open; a program that has the damaged file
  loaded keeps using it until it is restarted.
- Flushing is as good as the drive's word for it.

# 0.18.0: base model and kind

## `family.py` (pure, standard library only)

- `FAMILIES`: the known labels, in display order. `match(text)`, `from_civitai`, `from_modelspec`, `from_arch`: the
  label a text names, or ''. A label never says more than its text; a text naming two families gives ''. Only the first
  500 characters count; nothing raises on odd input.
- `derive(row_kind, meta, civ, run, override, raw=None) -> (label, source)`. Order: override (`you`), Civitai's base
  model (`civitai`; an unknown one that is not Other or Unknown is shown as written), `modelspec.architecture`
  (`modelspec`), the run's arch (`run`), `rz_family` (`layers`), `ss_base_model_version`, `ss_base_model`,
  `general.architecture`, `general.name` (`header`), else the stored raw text (`raw`) or ''. A final kind `llm` keeps
  its raw text unless overridden.
- After the override and Civitai the texts are weighed together: a label the layers disprove (`_PROVABLE`: the families
  the layer rules tell apart in models and LoRAs) is passed over, and a later label of the same family replaces a more
  general one (`_joined`; the parts of two Wan labels are put together). `source` is that of the last text that did.

## `headers.py`

- `FAMILY_RULES` (1), `layer_family(...)`: the label proven by layer names and shapes, or ''.
- `compact` adds `rz_v` and, when found, `rz_family` to the metadata after the sig is made (the sig is unchanged); keys
  starting `rz_` that came from the file are dropped. `file_meta(meta)` gives the metadata without them.
- `folder_kind(rel)`. New folder kinds: `style_model`, `model_patch`, `latent_upscaler`, `audio_encoder`,
  `hypernetwork`, `gligen`, `photomaker`, `ipadapter`.
- `scan.py`: a safetensors or GGUF row without the current `rz_v` is read once more. Hashes and results are kept.

## `overrides.py`: `overrides.json`

`{"version": 1, "items": {sha256: {"kind": str, "base_model": str, "updated_at": float}}}`; '' is automatic, and an entry
with both '' is removed. The guarantees of `notes.json` (atomic, `.bak` first, damaged, newer or unreadable = read-only,
never overwritten). A base model is at most 60 characters, one printable line. `notes.json` is not touched.

## Records and Library methods

- `kind`, `base_model`: the final values. `kind_auto`, `kind_from` (`you`, `folder`, `header`), `base_model_auto`,
  `base_model_from` (`you`, `civitai`, `modelspec`, `run`, `layers`, `header`, `raw`, ''), `base_model_raw`,
  `override_ok` (the hash is current). `meta` still holds the `rz_` keys: show `headers.file_meta(meta)`.
- `set_override(key, kind=None, base_model=None)`: None leaves a field, '' makes it automatic. `ValueError` with a
  sentence (not hashed, read-only, bad value). `family_choices()`, `overrides_status()`, `restore_overrides_backup()`.
- `notices()` may hold `overrides-problem`. `view_version()` includes the store's revision. Search finds the raw text.
- The user's kind counts for the filter, facets, search, CSV, Space, the lists and the Inbox suggestion (`suggest_from`
  `you`). The index, backup manifests and `for_missing` keep the automatic kind.
- **Accept** copies the choice to the new hash when that hash has none; a failed copy does not fail Accept.

## UI

- Detail panel, **Base model and kind** (drawn when the Library has `set_override`): a select with free text for the
  base model and one for the kind, each with its source line. A change saves at once off the UI loop with only that
  field; a refusal is said once and the panel is drawn again. While a select has focus or its list is open, the poll does
  not redraw the panel; it catches up after the user leaves.
- A kind or base-model filter whose value no file has any more is cleared (only while there
  are files and no scan is running).
- The banner for `overrides-problem` offers **Use the backup** for a damaged file with a clean backup.

# 0.19.0: likeness scores on the Runs tab

## `runs.py`

- `load_runs` records have `scores`: None, or `{'series': {step: (combined, face, body)}, 'racers': {name: {...}},
  'names', 'race', 'relay', 'lookahead', 'early_pull', 'people'}`, a compact form of the record's smoothed
  `probes` (nothing else of the scores is read or computed). `series` is empty for a race, whose top-level series mixes the configurations;
  `racers['winner']` holds the probes after the race. A step without a combined score is left out; a later entry for a
  step wins. A value that is not a plain number within +-1000 (NaN, text, bool, huge) is no score.
- The scores stay in memory with the record. Nothing new goes into the index or a file record.

## `batch.py`

- `likeness_for(name, folder, meta, job, scores) -> (score or None, may be the highest)`, pure; never raises.
  `score` is `{'combined', 'face', 'body', 'step', 'from': 'run'|'file', 'person', 'note'}`; `combined` is None for a
  face-only or body-only value.
- Only names the Trainer gives have a score: `<job>[_<racer>][_reward]` followed by nothing, `_<6 digits>`,
  `_best[_face|_body][_<person>]`, `_holdout_best`, `_final` or `_dropped`, then optionally `_r<rank>`, `_finetune` and
  `_high_noise` / `_low_noise`. Not in a `state_<step>` folder.
- Step: the header's `ss_steps`, else the six digits of the name. No probe at that step: no score.
- A best file shows the header's `likeness_best` (`_face`, `_body`). The record's face and body are added when its
  combined at that step is within 0.06 of it, and then its rounding is shown. Without the key (a fine-tune, the
  held-out best) the record's score at the step is shown.
- A race file uses its racer's series; an untagged step or final file `racers['winner']`, else the racer named in
  `rulztrainer_race`. An untagged `_best` takes the one racer that matches its value, else shows its value alone.
- No score: `_switch` files (saved after a lookahead pull), the final, `_final` and `_dropped` saves of a run with
  `keel_lookahead` (a pull can follow the last probe), and `_dropped` in a relay race (a racer can hold the leader's
  weights before it trains). With `early_pull` (lookahead with `keel_lookahead_holdout` or `probe_async`) also every
  step and held-out best file: the pull can come between the save and the probe of one step. Not seen: a remote render
  helper, which the record does not name.
- May not be the highest: face-only, body-only, per-person and held-out best files, a best file of a run without
  scores, one whose value the record contradicts at its step, and an untagged race best whose racer is not known.

## `runs_view` and the UI

- A file with a score has `likeness` and `likeness_top`; a file without one has neither. `likeness_top`: the highest
  `combined` among the run's listed files that may have it, on every file with that value. A file linked by hash has
  the score of the run-folder file with its SHA-256.
- `Library._run_record(run_id)`: the cached record (read again after `RUNS_CACHE_SECONDS`).
- The Runs tab shows the line (`ui/runs_tab.likeness_text`), the note, the badge **Highest likeness** and, when any
  file has a score, one help line. No percent sign. No tick depends on a score.

# 0.20.0: keep both on purpose

## `keeps.py`: `keep-both.json`

`{"version": 1, "items": {sha256: {"locations": [[kind, path], ...], "marked_at": float}}}`. A location is a record's
`real_id` (`batch.physical`: `kind` is `win`, `wsl` or `wsl:<distro>`), two or more per entry. The guarantees of
`notes.json` (atomic, `.bak` first, damaged, newer or unreadable = read-only, never overwritten, `restore_backup`).
`notes.json` and `overrides.json` are not touched, and nothing here or below changes a model file.

## The one rule

A duplicate group (two or more real files with one SHA-256, sources that are on) is **kept** while every one of its
locations is stored for that SHA-256. A copy at any other place (new, moved, renamed) makes the whole group count again; the
mark does not follow a rename or move, neither one made in the app. A link adds no location. A read-only store keeps nothing.

`Library._assemble` decides it once: each record has `kept_copies` (bool), and a kept group has no `duplicate` flag
(no other flag replaces it, so **Problems** does not list it). Everything else reads that answer:

- `duplicates()`: every group, each with `kept` (bool).
- `totals()['duplicate_bytes']` and `space()['duplicates']` (`bytes`, `groups`, `top`) leave kept groups out;
  `space()['duplicates']['kept']` is their number. `space()['total']` is unchanged.
- `keep_one_plan`: a kept group has `keeper_key` '', `delete_keys` [], every member in `left_alone` ("Kept on purpose.")
  and `skipped` "You chose to keep these copies.".
- `plan_batch` and `delete_many` with a keep map refuse a file of a kept group with that sentence, so a group marked
  after the plan was drawn is not moved. A plain Delete, and the Runs view's batch, are not affected.
- The badge counts the groups that are not kept.

## Library methods

- `keep_copies(sha, keys)`: keys are the file keys the user was shown. `ValueError` "The copies of this file changed
  since the list was drawn. Look at it again." unless they are exactly the group's files at this moment; also
  while a file action runs, for a read-only store or a failed save. `delete_many` with a keep map raises `PlanChanged`
  when a mark changed since its own plan: a batch and a mark never cross. Stores the group's current locations, replacing an earlier mark.
- `unkeep_copies(sha)`: removes the mark; no mark is not an error. `ValueError` as above.
- `keeps_status()`, `restore_keeps_backup()`, as for the notes. All that change something refuse on an inert Library.
- `notices()` may hold `keeps-problem` (`state`, `detail`, `backup_ok`). `view_version()` includes the store's revision.

## UI

- Duplicates tab (drawn when the Library has `keep_copies`): **Keep these on purpose** on each group; kept groups under
  **Kept on purpose (N)**, closed at first and left as the user has it by a redraw, each with **Stop keeping**. **Delete
  this copy** is in both. A call runs off the UI loop and the list is drawn again after it. With a read-only store the
  buttons are off and a line says why.
- With kept groups only, the tab says "No extra copies to sort out.", not "No duplicate files found.".
- Detail panel: "Extra copies kept on purpose". Space tab: how many kept groups are not counted.
- The banner for `keeps-problem` offers **Use the backup** for a damaged file with a clean backup.

# 0.21.0: tick several files

Favourite, unfavourite, add a tag, remove a tag and Move to Holding for several ticked files of the Library. No bulk
move, rename or note editing.

## `NotesStore.set_many(shas, favourite=None, add_tags=(), remove_tags=()) -> {'changed', 'over_limit'}`

One lock and one save for all of them, so `notes.json.bak` is the state before the whole action. Unlike `set`, the tags
are added to and taken from what each entry has (removed first, then added). Tags match without case; an entry keeps the
spelling it has and a new one is added in the spelling another entry uses. An entry that would get more than 20 tags is
not changed at all and is listed in `over_limit`; the others are saved. An invalid SHA-256, tag or flag, a read-only
store or a failed save raises `ValueError` and nothing is written. Nothing changed: nothing is written.

## `Library.set_notes_many(keys, favourite=None, add_tags=None, remove_tags=None)`

`{'changed': int, 'others': int, 'skipped': [{'key', 'name', 'reason'}]}`. `favourite` is set or cleared, never toggled.
`changed`: files of `keys` whose notes changed; `others`: files not in `keys` with the same content, which changed with
them. `skipped`: "Not in the library any more.", "Not hashed yet.", "It would have more than 20 tags.". Refused
(`ValueError`) on an inert Library and with read-only notes.

## The batch: `last_copy`

Every `plan_batch` item has `last_copy`; when it is not '', its sentence is the item's first warning:

- `only`: the app knows no other copy ("This is the only copy the app knows.", or that its other listed paths are links
  to this file).
- `last`: it knows others and none counts ("No healthy copy would be left: ..." with why, or "No other
  healthy copy could be confirmed: ..." when one could not be looked at, such as a WSL link to a file outside the sources).
- `unknown`: the file has no current hash.

A copy counts only when it is another physical file (not a link to, a hard link of or another listed path of the file),
is not in the batch, is in a turned-on source (a turned-off one is not looked at, so it is warned about), has
`hash_state` done and none of `batch.PROBLEM_FLAGS` under any of its paths, and is on disk with the size and time the
index has (WSL files: from the batch's one agent run). A copy in the Hugging Face cache or the Downloads inbox counts.
Not seen: a hard link between a Windows path and the same file reached through WSL's `/mnt`.

Nothing is said on a file whose kept copy stays (Keep one copy of each) or on a link (only the link moves). It is a
warning and refuses nothing. It applies to every batch, the Runs view's too. A `last_copy` that is set is part of the
batch fingerprint, so a copy that stops counting between the dialog and the click raises `PlanChanged`.

## UI

- The Library table has a tick per row (`selection='multiple'`); the header box ticks or unticks the rows of the page on
  screen. The page sizes are 10 to 250, without "All": the browser never gets all of a big library. A
  click in the tick column does not open the detail panel.
- The ticks are pruned to the rows the filters and the search show at every refresh and again at the click on an action
  (and at the confirm of its dialog). They are kept in memory only and are not carried across a look switch.
- The bar (shown while something is ticked): "N selected" and their size, **Favourite**, **Unfavourite**, **Add tag**,
  **Remove tag** (when the Library has `set_notes_many`), **Move to Holding** (when it has `plan_batch` and
  `delete_many`; off while a file action runs), **Select all N shown**, **Clear**. It is under the table and sticks to
  the bottom of the window: the rows never move when it appears. For that the Library's
  tab panel is no scroll box any more, so the new look's detail panel now stays in view too, as its style always said. With read-only notes the four notes
  buttons are off and a line says why. **Unfavourite** and **Remove tag** ask first.
- **Move to Holding** opens the batch dialog of 0.9.0 with exactly the ticked keys. Above its list it says of how many
  files the app knows no other healthy copy, and of how many the app cannot tell.

