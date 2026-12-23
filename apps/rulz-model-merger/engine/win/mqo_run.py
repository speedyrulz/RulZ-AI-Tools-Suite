"""mqo_run: runs the bundled Quantize engine on Windows, exactly like ``python -m mqo <args>``.

    python mqo_run.py <exactly the args of python -m mqo>

The engine (engine/mqo, hash-pinned, never edited) is run from the outside with these additions:

1. Memory guard witness. The engine has its own Windows memory guard (mqo.ramguard, since mqo 0.2.0): it prints
   "RAM guard: stop at ..." and ends the run with exit 86. Its numbers are used as they are. Do not replace them with
   psutil's memory_info().private (PrivateUsage), as this wrapper once did: safetensors maps a model copy-on-write and
   Windows charges the whole file to that number as soon as it is opened. Measured with a 4.1 GB model opened and
   nothing read: private 4.95 GB, the engine's PrivateWorkingSetSize 0.30 GB.
   The wrapper is the app's only witness that the guard runs. It wraps mqo.ramguard.start: when the engine's
   start returns None (guard off) it prints "mqo_run: memory guard did not start" and exits 88; when it returns a
   running guard it prints one line on STDERR, "RULZ_GUARD_OK limit=<bytes> floor=<bytes>" (the app accepts nothing
   else, so model output on stdout cannot pass for it). And for a command that loads models (calibrate, measure,
   verify, build, run; not --dry-run, and for run not target vast without --force-local, as cli.py _start_ram_guard
   decides) a CLI that claims success (exit 0) without the guard having started ends with exit 88 instead. A CLI
   that failed by itself (a malformed job, say: exit 2 with its message) keeps its own code and message.
2. GPU check. With RULZ_EXPECT_GPU set and a GPU device, right after comfy_env.setup returns (before any model is
   loaded) torch's name for cuda:0 must equal RULZ_EXPECT_GPU; otherwise "mqo_run: wrong GPU: expected <x>, got <y>"
   and exit 87. With RULZ_EXPECT_GPU_UUID set too (nvidia-smi's "GPU-..."), torch's
   get_device_properties(0).uuid must be that card (compared as 32 hex digits), so two cards of one model are told
   apart; a torch without .uuid falls back to the name check and says so on stderr, unless RULZ_GPU_NAME_SHARED=1
   (another card has this name, so the name proves nothing): then exit 87. A CPU run is not checked.
3. ComfyUI user folder. With RULZ_MQO_USER_DIR set, comfy_env.setup gets ``--user-directory <dir>`` as an extra
   argument (the folder is created), so ComfyUI and custom nodes never write into the install's own user folder.
4. Ctrl+C: the console handler that winhost.py leaves "ignore Ctrl+C" is switched back on, so ctrlc.py's Ctrl+C
   reaches Python as KeyboardInterrupt (the engine exits 130). stdout and stderr are unbuffered UTF-8.
5. A stop before anything is rented (``run`` with a job whose target is vast). The engine imports torch first, for
   seconds, and import code there catches a KeyboardInterrupt here and there and goes on (seen: numpy). winhost.py sends
   only one Ctrl+C, so such a run would go on and rent. So until run_vast begins, Ctrl+C ends the process at once
   (exit 130), and a run that was stopped never sends the request that rents, whatever became of the interrupt.
6. When a machine was asked for. One line each on STDERR, for the app only: "RULZ_RENT_ASKED" right before the engine's
   one request that rents, "RULZ_RENT_ID <id>" when it gave a machine, "RULZ_RENT_REFUSED" when vast.ai definitely refused
   (the engine's own words, REFUSED below). A run that ends by itself without the first line rented nothing.
7. The model's checksum. For ``build`` with RULZ_SHA_CACHE set, build.build_model gets that file as its sha_cache: the
   app has just checksummed the model. The engine still hashes the model itself unless path, size and time all match.
8. No torch for ``inspect``. It reads only a file's header and asks torch for nothing but the byte size of a type, but
   importing torch takes a second or more. So it gets a small stand-in (TorchSizes); when the engine asks for anything
   else, the command is run again with the real torch. inspect prints only at its end, so nothing comes twice.

Exit codes of its own: 87 wrong GPU, 88 engine changed / guard did not start (86 comes from the engine's guard).
Limit: the guard is a polled soft cap (a thread, every 0.25 s). A native call that holds the GIL, or a machine that
is already thrashing, can delay it. Standard library only.
"""
from __future__ import annotations

import contextlib
import ctypes
import inspect
import io
import json
import os
import re
import runpy
import signal
import sys
import types
from pathlib import Path

EXIT_WRONG_GPU = 87
EXIT_ENGINE_CHANGED = 88
ENGINE_DIR = Path(__file__).resolve().parent.parent  # <app>/engine
GUARD_OK = "RULZ_GUARD_OK"
GUARD_NOT_STARTED = "memory guard did not start"
RENT_ASKED, RENT_REFUSED, RENT_ID = "RULZ_RENT_ASKED", "RULZ_RENT_REFUSED", "RULZ_RENT_ID"
# engine/mqo/remote/vast.py _create_instance: the RuntimeError for "no machine was rented", and for nothing else.
REFUSED = "Vast refused the rental request"

# Set once the engine's guard runs (the marker has been printed).
guard_started = False


# --- patches -------------------------------------------------------------------------------------------------
def _refuse(message: str) -> None:
    print(f"mqo_run: {message}", file=sys.stderr, flush=True)
    sys.exit(EXIT_ENGINE_CHANGED)


def install_ramguard() -> None:
    """Watch the engine's own memory guard start; refuse to run when there is no such guard."""
    try:
        from mqo import ramguard
    except ImportError:
        _refuse("engine ramguard changed, refusing to run")
    if not callable(getattr(ramguard, "start", None)):
        _refuse("engine ramguard changed, refusing to run")
    install_guard_marker(ramguard)


def _exit_now(code: int) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    os._exit(code)


def install_guard_marker(ramguard) -> None:
    """Wrap ramguard.start: exit 88 when the guard does not start; print the RULZ_GUARD_OK marker when it does."""
    original = ramguard.start
    if getattr(original, "__rulz_marker__", False):
        return

    def start(*args, **kwargs):
        global guard_started
        g = original(*args, **kwargs)
        if g is None:
            print(f"mqo_run: {GUARD_NOT_STARTED}", file=sys.stderr, flush=True)
            _exit_now(EXIT_ENGINE_CHANGED)
        # A first check that failed has called on_breach (by default: exit 86); a guard with a breach never counts.
        if not guard_started and getattr(g, "breach", None) is None and g.is_alive():
            guard_started = True
            print(f"{GUARD_OK} limit={int(g.limit)} floor={int(g.floor)}", file=sys.stderr, flush=True)
        return g

    start.__wrapped__ = original
    start.__rulz_marker__ = True
    ramguard.start = start


def guard_required(argv: list[str]) -> bool:
    """Whether this command line must start the guard: the same decision as cli.py's _start_ram_guard.

    A command line the parser refuses, --help and --version load no model (the CLI answers them itself): False. A job
    that cannot be read counts as needing the guard (the CLI reports it; the run fails either way).
    """
    try:
        from mqo import cli
    except ImportError:
        _refuse("engine cli changed, refusing to run")
    guarded = getattr(cli, "GUARDED", None)
    build = getattr(cli, "build_parser", None)
    if not isinstance(guarded, tuple) or not callable(build):
        _refuse("engine cli changed, refusing to run")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = build().parse_args(argv)
    except SystemExit:
        return False
    command = getattr(args, "command", None)
    if command not in guarded or getattr(args, "dry_run", False):
        return False
    if command == "run" and not getattr(args, "force_local", False):
        try:
            job = json.loads(Path(args.job).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError):
            return True
        if isinstance(job, dict) and job.get("target") == "vast":
            return False
    return True


def is_cpu(device) -> bool:
    return device is None or str(device).strip().lower() in ("cpu", "")


def uuid_key(value) -> str | None:
    """A card's UUID as 32 lower-case hex digits: nvidia-smi's "GPU-xxxxxxxx-xxxx-...", torch's uuid (its text form,
    or 16 raw bytes). None when it is not one."""
    if value is None:
        return None
    raw = getattr(value, "bytes", None)  # torch's _CUuuid has .bytes (16; bytes or a list of ints) and a str() form
    if raw is not None and not isinstance(raw, (str, int)):
        try:
            raw = bytes(raw)
        except (TypeError, ValueError):
            raw = None
        if raw is not None and len(raw) == 16:
            value = raw
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).hex() if len(value) == 16 else bytes(value).decode("ascii", "replace")
    else:
        text = str(value)
    text = text.strip().lower()
    if text.startswith("gpu-"):
        text = text[4:]
    if not re.fullmatch(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", text):
        return None
    return text.replace("-", "")


def _wrong_gpu(expected: str, got: str) -> None:
    print(f"mqo_run: wrong GPU: expected {expected}, got {got}", file=sys.stderr, flush=True)
    try:
        sys.stdout.flush()
    finally:
        os._exit(EXIT_WRONG_GPU)


def check_gpu(expected: str, expected_uuid: str | None = None) -> None:
    """Exit 87 unless torch's name for cuda:0 equals ``expected`` (after CUDA_VISIBLE_DEVICES was applied) and, when
    ``expected_uuid`` is given (two cards of one model share a name), its UUID is that one. A torch that cannot report
    the UUID falls back to the name check, and says so on stderr."""
    expected = expected.strip()
    got = "no CUDA device"
    got_uuid = None
    try:
        import torch

        if torch.cuda.is_available():
            got = str(torch.cuda.get_device_name(0)).strip()
            if expected_uuid:
                try:
                    got_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
                except Exception:  # an older torch: no properties or no uuid; the name check below still holds
                    got_uuid = None
    except Exception as exc:  # torch missing or broken: nothing to compare, so the run must not go on
        got = f"no CUDA device ({type(exc).__name__}: {exc})"
    if got != expected:
        _wrong_gpu(expected, got)
    if not expected_uuid:
        return
    want, have = uuid_key(expected_uuid), uuid_key(got_uuid)
    if (want is None or have is None) and os.environ.get("RULZ_GPU_NAME_SHARED") == "1":
        _wrong_gpu(f"{expected} ({expected_uuid.strip()})", f"{got}, a name two cards share, without the ID that tells them apart")
    if want is None or have is None:
        print("mqo_run: this torch does not report the card's UUID; the GPU was checked by its name only", file=sys.stderr, flush=True)
        return
    if want != have:
        _wrong_gpu(f"{expected} ({expected_uuid.strip()})", f"{got} (GPU-{have[:8]}-{have[8:12]}-{have[12:16]}-{have[16:20]}-{have[20:]})")


def install_comfy_env(expect_gpu: str | None, user_dir: str | None, expect_uuid: str | None = None) -> None:
    """Wrap mqo.comfy_env.setup: add ``--user-directory`` and check the GPU right after the original setup."""
    if not expect_gpu and not user_dir:
        return
    try:
        from mqo import comfy_env
    except ImportError:
        _refuse("engine comfy_env changed, refusing to run")
    original = getattr(comfy_env, "setup", None)
    if not callable(original):
        _refuse("engine comfy_env changed, refusing to run")
    if user_dir:
        user_dir = os.path.abspath(user_dir)

    def setup(*args, **kwargs):
        if user_dir:
            os.makedirs(user_dir, exist_ok=True)
            extra = list(kwargs.get("extra_args") or ())
            if "--user-directory" not in extra:
                extra += ["--user-directory", user_dir]
            kwargs["extra_args"] = extra
        result = original(*args, **kwargs)
        device = kwargs["device"] if "device" in kwargs else (args[1] if len(args) > 1 else "cpu")
        if expect_gpu and not is_cpu(device):
            check_gpu(expect_gpu, expect_uuid)
        return result

    setup.__wrapped__ = original
    comfy_env.setup = setup


def install_sha_cache(argv: list[str], cache: str | None) -> None:
    """Give ``build`` the app's checksum file. An engine without that argument simply hashes the model itself."""
    if not cache or argv[:1] != ["build"]:
        return
    from mqo import build

    original = getattr(build, "build_model", None)
    if not callable(original) or "sha_cache" not in inspect.signature(original).parameters:
        return

    def build_model(*args, **kwargs):
        kwargs.setdefault("sha_cache", cache)
        return original(*args, **kwargs)

    build_model.__wrapped__ = original
    build.build_model = build_model


def is_rental(argv: list[str]) -> bool:
    """``run <job>`` with a job for vast.ai. Reads only the job file: this must be known before anything is imported."""
    if argv[:1] != ["run"] or "--force-local" in argv:
        return False
    for path in (a for a in argv[1:] if not a.startswith("-")):
        try:
            job = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return False
        return isinstance(job, dict) and job.get("target") == "vast"
    return False


_open_line = False   # the last text on stderr did not end its line (a progress bar)


def _watch_lines() -> None:
    """Notes after every write to sys.stderr whether its line is finished, also for who holds that stream already."""
    write = sys.stderr.write

    def noted(text):
        global _open_line
        done = write(text)
        if text:
            _open_line = not text.endswith("\n")
        return done

    with contextlib.suppress(AttributeError, TypeError):
        sys.stderr.write = noted


def _mark(text: str) -> None:
    """One whole line of its own on stderr in one write."""
    sys.stderr.write(("\n" if _open_line else "") + text + "\n")
    sys.stderr.flush()


class RentalStop:
    """Ctrl+C for a rental, and the marks around its request: see 5. and 6. above."""

    def __init__(self) -> None:
        self.asked = False
        self.begun = False
        _watch_lines()
        signal.signal(signal.SIGINT, self._on_ctrl_c)

    def _on_ctrl_c(self, signum, frame) -> None:
        self.asked = True
        if not self.begun:
            _exit_now(130)
        raise KeyboardInterrupt

    def install(self) -> None:
        try:
            from mqo.remote import vast
        except ImportError:
            _refuse("engine vast changed, refusing to run")
        run, create = getattr(vast, "run_vast", None), getattr(vast, "_create_instance", None)
        if not callable(run) or not callable(create):
            _refuse("engine vast changed, refusing to run")

        def run_vast(*args, **kwargs):
            self.begun = True
            return run(*args, **kwargs)

        def create_instance(*args, **kwargs):
            if self.asked:
                raise KeyboardInterrupt
            _mark(RENT_ASKED)   # when this cannot be said, nothing is asked for
            try:
                instance = create(*args, **kwargs)
            except RuntimeError as exc:
                if str(exc) == REFUSED:
                    with contextlib.suppress(Exception):
                        _mark(RENT_REFUSED)
                raise
            # The machine exists: whatever is wrong with stderr must not keep its number from the engine.
            with contextlib.suppress(Exception):
                _mark(f"{RENT_ID} {instance}")
            return instance

        vast.run_vast, vast._create_instance = run_vast, create_instance


# --- process setup -------------------------------------------------------------------------------------------
def enable_ctrl_c() -> None:
    """winhost.py ignores Ctrl+C in itself; undo that here so ctrlc.py's Ctrl+C reaches this process."""
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetConsoleCtrlHandler.restype = ctypes.c_int
        k32.SetConsoleCtrlHandler(None, False)
    except (OSError, AttributeError):
        pass


def unbuffered_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", write_through=True)
        except (AttributeError, ValueError, OSError):
            pass


class NeedsTorch(BaseException):
    """The engine asked for more of torch than TorchSizes has. No Exception, so no handler of the engine takes it."""


class TorchType:
    """A dtype of TorchSizes: told apart by identity and printed like torch's own."""

    def __init__(self, name: str, size: int) -> None:
        self.__dict__.update(_text=f"torch.{name}", _size=size)

    def __repr__(self) -> str:
        return self._text

    def __getattr__(self, name: str):
        raise NeedsTorch(name)


class TorchSizes(types.ModuleType):
    """Stands in for torch during ``inspect``: see 8. above. Whatever is not here raises NeedsTorch, also the
    ``__path__`` that ``import torch.nn`` and ``from torch import ...`` look at."""

    BYTES = {"uint8": 1, "int8": 1, "float8_e4m3fn": 1, "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}

    def __init__(self) -> None:
        super().__init__("torch")
        for name, size in self.BYTES.items():
            setattr(self, name, TorchType(name, size))

    def __getattr__(self, name: str):
        raise NeedsTorch(name)

    def empty(self, shape, *, dtype):
        if shape != () or not isinstance(dtype, TorchType):
            raise NeedsTorch("empty")
        return types.SimpleNamespace(element_size=lambda: dtype._size)


def run_cli(argv: list[str]) -> None:
    """``python -m mqo <argv>``: mqo/__main__.py ends with sys.exit(code)."""
    if argv[:1] == ["inspect"] and "torch" not in sys.modules:
        before = set(sys.modules)
        sys.modules["torch"] = TorchSizes()
        try:
            runpy.run_module("mqo", run_name="__main__", alter_sys=True)
            return
        except NeedsTorch:
            # Forget what was imported since: those modules hold the stand-in. The ones patched above stay.
            for name in set(sys.modules) - before:
                if name.partition(".")[0] in ("torch", "mqo"):
                    del sys.modules[name]
                    parent, _, child = name.rpartition(".")
                    if parent in sys.modules:
                        vars(sys.modules[parent]).pop(child, None)
    runpy.run_module("mqo", run_name="__main__", alter_sys=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    enable_ctrl_c()
    unbuffered_utf8()
    rental = RentalStop() if is_rental(args) else None
    engine = str(ENGINE_DIR)
    if engine not in sys.path:
        sys.path.insert(0, engine)
    install_ramguard()
    if rental:
        rental.install()
    required = guard_required(args)
    install_comfy_env(os.environ.get("RULZ_EXPECT_GPU"), os.environ.get("RULZ_MQO_USER_DIR"), os.environ.get("RULZ_EXPECT_GPU_UUID"))
    install_sha_cache(args, os.environ.get("RULZ_SHA_CACHE"))
    sys.argv = ["mqo", *args]
    code: object = 0
    try:
        run_cli(args)
    except SystemExit as exc:
        code = exc.code
    # Only a claimed success needs the witness: a CLI that failed by itself keeps its own code and message.
    succeeded = code is None or code == 0
    if required and not guard_started and succeeded:
        print(f"mqo_run: {GUARD_NOT_STARTED} (the engine ended with exit code {code})", file=sys.stderr, flush=True)
        return EXIT_ENGINE_CHANGED
    raise SystemExit(code)


if __name__ == "__main__":
    sys.exit(main())
