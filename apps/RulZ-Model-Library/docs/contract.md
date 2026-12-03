# RulZ Model Library: module contract (0.1.1)

The app lists the AI model files on this PC (Windows folders and the WSL distro's folders), reads what is inside them,
hashes them in the background, finds duplicates and damaged copies, names them from Civitai and the Hugging Face
cache, and links LoRAs to the RulZ AI Trainer run that made them. **0.1.0 changes nothing on disk** except its own
data folder: its only file actions are *Open folder* and *Copy path*. Rename, move and delete come in 0.2.0
(`fileops.py`, not part of this contract).

Python 3.10+, NiceGUI 4 (like `apps/RulZ-Huggingface-Manager`). Package `rulz_model_library` in
`apps/RulZ-Model-Library`. Port 8785, bound to 127.0.0.1, with HF Manager's Host-header check.

## Layout and owners

| File | Owner | What |
| --- | --- | --- |
| `rulz_model_library/__init__.py` | backend | `__version__ = '0.1.1'`, `APP_NAME = 'RulZ Model Library'` |
| `rulz_model_library/config.py` | backend | settings, data folder, roots |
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
    roots: list[Root] = field(default_factory=list)   # empty = run sources.detect_roots() on first start
    hash_auto: bool = True       # hash new or changed files after each scan
    civitai_auto: bool = False   # look up every hashed file on Civitai (sends only the SHA-256)
```

Data folder: `%APPDATA%\RulZ-Model-Library` on Windows, `~/.config/rulz-model-library` elsewhere; env
`RULZ_ML_HOME` overrides (tests use it). Files: `settings.json`, `index.sqlite`, `app.log`.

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
  'actions_allowed': False,  # always False in 0.1.0; True later except under hf_cache roots
}
```

Flags:

- `damaged?`: `header_ok` is False (the header could not be read, or the link is broken).
- `duplicate`: the same SHA-256 on two or more different real files (`(side, real_path)`); a link and its target are
  one file, not a duplicate.
- `hash mismatch`: an HF cache file whose SHA-256 differs from its `expected_sha256`.
- `copies differ`: two hashed files that look like copies of one file (same HF repo and file, or same lower-cased name,
  size and header signature `sig`) but have different SHA-256, and are either in different sources (roots) or in
  folders with the same parent-folder name. Same-named files in different folders of one source are not copies (the
  Trainer's `state_000200/lora.safetensors` and `state_000805/lora.safetensors`).

A broken symlink (an unfinished download) is listed with `header_ok` False, size 0 and an `error` that says the link
points to a missing file; the hash queue skips it (there are no bytes to read), so it has no hash and no
`hash_error`. A link to an indexed file is hashed once: the hash goes to every
row with the same real path.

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
(`lora_A`/`lora_down`/`lokr_`/`oft_` -> lora; `decoder.`/`encoder.` only -> vae), then GGUF -> llm.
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
def distros() -> list[str]                      # `wsl -l -q`, UTF-16 decoded, NULs stripped; [] when no WSL
def to_wsl_path(win_path: str) -> str            # C:\a b\c -> /mnt/c/a b/c
def unc_path(distro: str, posix: str) -> str     # \\wsl.localhost\<distro>\home\u\x
def agent_command(distro: str, args: list[str]) -> list[str]
def run_agent(distro, args, on_line: Callable[[dict], None], cancel: threading.Event | None = None,
              idle_timeout: float | None = None, stall_timeout: float | None = None) -> int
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

SQLite (WAL, one connection per thread). Table `files` keyed by `key`, columns for every field of the record (dicts
as JSON text), plus `seen_scan` (scan id) and `sha_size`/`sha_mtime` (the size/mtime the hash was made at: a hash
is `stale` when they differ). Table `civitai(sha256 PK, json, checked_at)`. Table `scans(id, started, finished,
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
Cached in the index; a cached answer is reused for 30 days.

## `hashing.py`

One background worker thread, one file at a time, smallest first. Windows files hashed in-process (8 MiB reads),
WSL files through `run_agent(... 'hash' ...)`. Pause, resume and cancel (`cancel()` drops the queue and stops the file being
hashed; `wait_idle(timeout)` waits for the worker to end). Before hashing, re-check size and mtime; after hashing,
store with the size/mtime it was made at. When an HF blob hash differs from its expected SHA-256 the file gets the
`hash mismatch` flag. A file that cannot be hashed (missing, changed while hashed, unreadable, helper stalled) gets
state `error` and the reason in `hash_error`, and is tried again by the next *Hash all*. A WSL job asks the Library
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
    def start_hashing(self, keys: list[str] | None = None) -> None
    def pause_hashing(self) -> None
    def hash_status(self) -> dict   # {'running','paused','current','done_bytes','total_bytes','queue','errors'}
    # lookups
    def civitai_lookup(self, key: str) -> dict           # updates the record; raises when not hashed yet
    def civitai_lookup_all(self) -> None                 # background
    def civitai_status(self) -> dict                     # {'running','done','total','errors'}
    # helpers for the UI
    def open_folder(self, key: str) -> None   # Explorer at the file (WSL files through unc_path)
    def windows_path(self, key: str) -> str   # what Copy path copies (UNC path for WSL files)
    def close(self) -> None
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
starts.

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
the startup thread (at most 5 s) and only then closes the index. `windows_path` waits at most 1 s for the startup and
re-reads the row afterwards (`ValueError` when the startup dropped it); if the startup is not ready in time it uses the
distro stored in the index meta. `active_distro()` returns the result (read only, '' until resolved or when there is none). The resolved
distro never changes while the process runs, so there is no generation token, no cancel-and-wait and no live switch.

`save_settings` with a different `wsl_distro` only writes `settings.json`; the rows, the index and the distro in use are
untouched. Settings are written first and published only when the write succeeded. The Settings tab changes single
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
  Civitai auto lookup (says that only the SHA-256 is sent), theme. The distro dropdown is filled when the background
  distro lookup finishes (it is polled while the list is empty and on each visit to the tab) and goes back to the
  saved value when saving fails; a saved choice that is not the distro in use shows the restart note.

Design: the RulZ design guide's tokens, applied the way HF Manager's `ui/theme.py` does (copy and adapt it).
