# The engine worker

The pose engine runs in its own background process, the **worker**, behind one interface. The
calling program sends image file paths and gets back the people found. A model crash only ends
the worker, ending the worker frees all VRAM, the card is chosen by name, and "not enough VRAM"
is a clear, structured error. The command line's `index` and `rank` use the worker by default
(`--in-process` runs the engine inside the command). The phase 3 window uses the same client
class, `posematch.engine.worker_client.EngineWorker`, unchanged. This file is the specification.

Code: `posematch/engine/worker.py` (the child), `worker_client.py` (`EngineWorker`), `wire.py`
(frames), `errors.py` (exceptions and the out-of-memory test), `runner.py` (`analyse_path`,
`FileAnalysis`, `InProcessRunner`). `InProcessRunner(engine, device)` has the same methods and
the same exceptions as `EngineWorker`, so a caller does not care which one it has.

## 1. The interface

```python
class EngineWorker:
    def __init__(self, engine_name, device, *, python=None, idle_unload_s=None,
                 start_timeout_s=60, load_timeout_s=600, analyse_timeout_s=180)
    engine_id: str          # from create_engine(engine_name) in the parent: loads nothing
    has_joint_conf: bool
    load_s: float | None    # the last load time, from the worker
    is_loaded: bool         # read-only: a process is alive and has loaded the engine
    def ensure_loaded(self, *, on_event=None) -> None   # start if needed and load (a window's preload)
    def analyse_file(self, path, *, boxes=None, thumbnail=False, on_event=None,
                     next_path=None) -> FileAnalysis
    def unload(self) -> None             # end the process now; the next call starts again
    def close(self) -> None              # unload; later calls raise; safe twice
    # context manager: __exit__ calls close()
```

`FileAnalysis`: `width`, `height`, `people` (`list[Person]`, in the engine's order: sort by
prominence yourself), `analyse_s`, `thumbnail_jpeg` (`bytes` or `None`). The parent runs
`validate_person` on every decoded person.

- `device` is `"cpu"` (any case) or a card name as `posematch.gpu.find_card` understands it (a
  full name, part of a name, or a `GPU-...` UUID).
- `python` defaults to `sys.executable`; a later phase may point it at another environment.
- The worker starts on the first call that needs it. An index of an unchanged library never
  starts it.
- `thumbnail=True` returns the JPEG bytes `posematch.library.thumbs.thumbnail_jpeg` makes, the
  same bytes the library has always written.
- `boxes` is a list of `(x0, y0, x1, y1)` pixel boxes, passed to `engine.analyse`.
- `next_path` is the file the caller will ask for next (an index run gives it). While the engine
  works, the worker reads that image and makes its thumbnail on another thread, one image at most.
  It starts after the model is loaded, skips images over 50 megapixels, and lets go of an image
  nobody asked for within 30 seconds.
  It is used only if the file's size and modified time are still the same when its turn comes;
  otherwise, or when reading it failed, the image is read again in the normal way. An engine with
  `read_ahead = False` (RTMW3D-x, which uses every processor core) switches this off. When the
  worker crashes or the engine runs out of memory on an image that had a `next_path`, the index run tries that
  image once more without it, because reading the next image may have been the cause. It does not
  when the run was asked to stop.

## 2. The process

The parent starts `[python, "-m", "posematch.engine.worker"]` with `stdin`, `stdout` and
`stderr` as pipes and, on Windows, `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP`. Only the three
standard handles are inherited (`close_fds=True`).

In the portable build the command is `posematch.exe worker` (the console exe next to the window
exe). On Windows, when the window runs under `pythonw.exe` and there is a `python.exe` beside it,
that `python.exe` is used. An explicit `python=` always wins.

Environment: a copy of the parent's, plus

- `PYTHONPATH`: the folder that contains the `posematch` package first, so the child imports
  the same code;
- `PYTHONUTF8=1`;
- the card: for `"cpu"`, `CUDA_VISIBLE_DEVICES=-1`. For anything else the parent resolves the
  name with `gpu.find_card` **before** starting the child and sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`
  and `CUDA_VISIBLE_DEVICES=<the card's UUID>`. The device string the child passes to
  `engine.load()` is the resolved UUID, not the name. An unknown name fails at first need with
  an `EngineLoadError` (type name `GpuError`) that lists the cards; no process is started.
  A child started right after that lookup also gets the card's facts in `POSEMATCH_CARD`, so that
  NLF need not run `nvidia-smi` again. They are used once and only within 15 seconds; NLF asks
  again before it refuses a card for too little free memory;
- The parent never imports torch.
- `POSEMATCH_EXTRA_ENGINES` (comma-separated module names, each with an `ENGINE_FACTORIES`
  dict) adds engines to the registry in the parent and the child. Tests use it.

On Windows, a virtual environment's `Scripts\python.exe` is a launcher: the pid `Popen` returns
is the launcher's, and the real interpreter runs as its child. Killing the launcher ends that
child too. Observed here: after the full test suite no process with `posematch.engine.worker` in
its command line was left, and in a real NLF run the card's memory came back after `close()`,
although the pid `nvidia-smi` listed on the card was the interpreter's, not the launcher's. So do
not match a process by the pid of the `Popen` object (for example against `nvidia-smi` output);
match by the command line (`posematch.exe worker` in the portable build), or by the memory coming
back.

The child:

- ignores SIGINT, so Ctrl+C in a console reaches only the parent;
- protects the frame stream before it imports anything heavy: it keeps a copy of the original
  standard output for frames, points file descriptor 1 at standard error (the C runtime's `dup2`
  also repoints the Win32 standard output handle) and sets `sys.stdout = sys.stderr`. Anything
  rtmlib, torch or C code prints goes to standard error. Test: a Win32 `WriteFile` on the
  standard output handle after the redirect lands on standard error, not in a frame;
- reads standard input in a reader thread that ends the process at once (exit 0) when the pipe
  closes or a frame is broken, so the worker dies with its parent, also while its main thread
  is busy loading a model. It does not watch the parent by process id;
- sends a `hello` frame first.

## 3. Frames

Both ways: a 4-byte little-endian unsigned length, then that many bytes of UTF-8 JSON (one
object). At most 64 MiB; a longer, cut-off or non-object frame is a protocol error. Streams are
binary. No pickle anywhere.

Arrays (`joints3d` (17,3), `conf` (17,), `joints2d` (17,2)) travel as base64 of little-endian
float32 bytes: exact, NaN included. `bbox` is a list of four JSON numbers and `det_score` a JSON
number (Python floats). Thumbnails travel as base64 of the JPEG bytes.

Every request has an integer `id`; every event and reply echoes it. A frame with another id is a
protocol error and the parent kills the worker.

## 4. Messages

Child to parent, first: `{"type":"hello","protocol":1,"pid":N,"python":"3.12..."}`. A different
`protocol` is a start failure.

Requests (parent to child):

| `type` | Fields | Does |
| --- | --- | --- |
| `load` | `engine`, `device` | `create_engine(engine)`, then `engine.load(device)` |
| `analyse` | `engine`, `device`, `path`, `boxes` (list of 4-number lists, or null), `thumbnail` (bool), `next_path` (or null) | See below |
| `shutdown` | | unloads the engine, replies, exits |

`engine` and `device` are on every request, so the child needs no earlier state.

`analyse`, in this order:

1. read the image (`imageio.load_image`). Unreadable: error `unreadable`. The model is **not**
   loaded for an unreadable file;
2. when `thumbnail` is true, make the thumbnail JPEG. A failure here is an `engine_error` for
   this image, never a load failure;
3. if the engine is not loaded yet: event `loading`, load, event `loaded`;
4. `engine.analyse(rgb, boxes)` and `validate_person` on each person.

Replies and events (child to parent), all with the request's `id`:

- event `{"type":"event","name":"loading"}`;
- event `{"type":"event","name":"loaded","engine_id","has_joint_conf","load_s"}`;
- reply to `load`: `{"type":"reply","engine_id","has_joint_conf","load_s"}`;
- reply to `analyse`: `{"type":"reply","width","height","people":[...],"analyse_s",
  "thumbnail_b64"}`; a person is `{"joints3d","conf","joints2d","bbox","det_score"}`;
- reply to `shutdown`: `{"type":"reply"}`;
- errors, `{"type":"error","kind":...}`:

| `kind` | Fields | Meaning |
| --- | --- | --- |
| `unreadable` | `message`, `temporary` (bool; a missing value counts as false) | the image could not be read; `temporary` when the cause is not its content (a locked file, a network error, too little memory, no pillow-heif), so a later try may work |
| `load_failed` | `type_name`, `message` | creating the engine or the load raised |
| `not_enough_vram` | `phase` (`load` or `analyse`), `message`, `card_name`, `free_mib`, `need_mib` (null when unknown) | see section 6 |
| `engine_error` | `type_name`, `message`, `width`, `height`, `thumbnail_b64`, `stage` (`engine` or `thumbnail`; a missing value counts as `engine`) | `engine.analyse` raised, or a person failed `validate_person`, or the thumbnail failed |

Only creating the engine and the load itself are load failures; anything else in an `analyse`
request is an `engine_error` for that image.

## 5. Exceptions (module `posematch.engine.errors`)

| Exception | When |
| --- | --- |
| `EngineWorkerError` | base class |
| `EngineLoadError` (`type_name`, `message`, `engine_load_failure` = the engine id) | the load failed, or the worker crashed, timed out or broke the protocol before it was loaded, or it would not start, or the card name is unknown, or the worker's `engine_id` differs from the parent's (type name `EngineIdMismatch`: saved results are keyed by engine id and must never mix) |
| `NotEnoughVramError` | see section 6 |
| `EngineAnalyseError` (`type_name`, `message`, `width`, `height`, `thumbnail_jpeg`, `stage` = `engine` or `thumbnail`) | the engine failed on one image |
| `WorkerCrashed`, `WorkerTimeout` (subclasses of `EngineAnalyseError`) | the process ended or did not answer during an image. The message has the exit code and the last error-output lines |
| `WorkerProtocolError` (subclass of `WorkerCrashed`) | a broken frame during an image |
| `WorkerStopped` | `unload()` or `close()` ended a call in flight |
| `posematch.imageio.ImageReadError` | the image cannot be read; its attribute `temporary` is the field of the frame |

`str()` of `EngineLoadError` and `EngineAnalyseError` is `TypeName: message`. Calls after
`close()` raise `EngineWorkerError`.

**Phases.** A crash or timeout between `loading` and `loaded`, during `ensure_loaded`, or while
starting is an `EngineLoadError`; after `loaded` it is `WorkerCrashed` or `WorkerTimeout`.

**What happens next.**

- After a *load failure* (including not enough VRAM at load) the worker is ended and every later
  call raises the same error again without retrying, as `EngineSession` does. A window retries
  by making a new `EngineWorker`.
- After a crash, timeout or protocol error during an image, and after not enough VRAM during an
  image, the worker is ended; the next call starts a fresh worker and loads again.
- After `unreadable` or `engine_error` the worker stays up with its model loaded.
- Except after an `engine_error` from the engine that says CUDA itself failed (`errors.is_cuda_failure`:
  a driver reset, a failed kernel). Every later call in that process would fail too, so the worker is
  ended and the next call starts a fresh one. The image keeps its `engine_error`.

## 6. Not enough VRAM

One shared function, `errors.classify_vram_failure`, decides, for both runners: a
`gpu.NotEnoughVram` (raised by `NlfEngine.load` when the card has too little free memory), a
`torch.cuda.OutOfMemoryError` / `torch.OutOfMemoryError` (looked up through `sys.modules`; torch
is never imported by it), or any exception whose message contains "out of memory" (case
insensitive), because out-of-memory inside a TorchScript model can arrive as a plain
`RuntimeError` or `torch.jit.Error`. The cause chain is searched.

`NotEnoughVramError` has `phase`, `message`, `card_name`, `free_mib`, `need_mib` (None when
unknown) and `cards`: a list of `(name, free MiB)` for every card from `gpu.list_cards()`, or
None when that fails, so a window can offer the other card. The parent adds `cards` itself; the
child's frame has only `card_name`, `free_mib` and `need_mib`. After any out-of-memory error the parent ends the worker. At load
it also sets `engine_load_failure`.

## 7. Waiting, timeouts, threads

- One reader thread decodes the child's frames into a queue; one thread drains standard error
  into a ring of the last 200 lines.
- The caller's thread waits in slices of 0.2 s, for the reply and for the request lock, so
  Ctrl+C in the main thread is handled at once. **Any exception that leaves a request in
  flight, `KeyboardInterrupt` included, kills the worker**, so a half-read reply is never read
  by the next request. A timeout kills the worker.
- Timeouts: `start_timeout_s` (process start until `hello`), `load_timeout_s` (a `load` request,
  and from the `loading` event until `loaded`), `analyse_timeout_s` (an `analyse` request, and
  from `loaded` onward). The clock restarts at each event.
- One lock serialises requests. `unload()` and `close()` may be called from another thread at
  any time and end the process at once: a polite `shutdown` with a short grace (3 s) only when
  no request is in flight, otherwise a kill; a call in flight raises `WorkerStopped`.
- Idle unload: with `idle_unload_s` set, a daemon timer thread ends the worker after that many
  seconds with no request. It re-checks "idle and nothing in flight" under the request lock
  before ending it. The window passes the idle minutes from Settings times 60 (300 by
  default); the command line passes None. `set_idle_unload(seconds)`
  changes the time while the worker runs (None switches it off), without touching the process.
- Killing: `kill()`, `wait()`, join the threads, close the pipes.
- A stop request is never lost while the worker is being started: every `unload()`, `close()`
  and idle end bumps a stop generation under the state lock. `_start` reads it before it
  resolves the card, and checks it before launching, right after publishing the child, and after
  `hello`. If it changed, or the worker is closed, the child is killed and the call raises
  `WorkerStopped`. The generation is read once per request, right after the request lock is
  taken, so a stop request that comes before `_start` is seen too. A card-resolution or launch
  failure that happens during a stop request is `WorkerStopped` (nothing cached), not a sticky
  `EngineLoadError`. `close()` may return while another thread is still launching a worker; that
  thread sees the stop, kills its own child and raises `WorkerStopped` (and the child also exits
  when the parent's pipe closes).
- `InProcessRunner` and `EngineSession`: a failed load is sticky. Later calls raise the first
  failure again (the runner) or a marked `RuntimeError` caused by it (the session); both carry
  `engine_load_failure`. A reload after `unload()` that fails resets `load_s`, so the engine is
  never used as if it were loaded.
- Only the engine's own `load` and `analyse` failures can be "not enough VRAM". A failure making
  the thumbnail is always an `EngineAnalyseError` (`stage == "thumbnail"`), whatever its text.

### Load status: `on_event` and `is_loaded`

- `on_event` is an optional `Callable[[str], None]` on `ensure_loaded` and `analyse_file`. It is
  called with `"loading"` just before the engine is loaded by that call and with `"loaded"` once
  the load succeeded; a call that finds the engine already loaded calls it never. A load that
  fails gives `"loading"` and no `"loaded"`. In `analyse_file` the two come from the worker's
  `loading` and `loaded` events; `ensure_loaded` sends no events itself, so the client calls
  `"loading"` just before its `load` request (after the process is started) and `"loaded"` after
  the reply.
- The callback runs on the thread that made the request, while the request lock is held: keep it
  short (post a signal to the UI thread; do not call the worker from it). An exception it raises
  is ignored and one line goes to stderr; the worker is not ended.
- `is_loaded` is true when a process is alive and has loaded the engine. It takes no lock, never
  blocks and never starts anything, so it is best effort: it is false after `unload()`,
  `close()` or a crash (once the process has ended), and false before the first load.
- `InProcessRunner` has the same keyword and the same property.

## 8. What the window does

- Makes one `EngineWorker` for the chosen engine and card on first use. It does not preload: the model
  loads with the first search or analysis. Calls `analyse_file` from one thread at a time (a second caller waits).
- Shows `NotEnoughVramError` with `cards` (offers the other card), `EngineLoadError`,
  `WorkerCrashed` and `WorkerTimeout` (offers a retry; the next call restarts the worker).
- To stop at once, calls `unload()` or `close()` on a background thread (directly only when the window
  closes): the call in flight raises `WorkerStopped`.
- Passes the idle time from Settings as `idle_unload_s`, to free the card when nothing is
  happening. Calls `close()` when the
  window closes (the worker also ends by itself when the window's process dies).
- Uses a worker that is kept across runs with `index_library(..., runner=worker)`: the library
  code never closes a runner it was given.
