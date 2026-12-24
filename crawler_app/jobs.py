"""The Image Crawler's job command: the `crawl` step of a workflow, without the page (docs/job-contract.md and
docs/workflow-steps.md, "Collect", in the suite repository).

    python -m crawler_app.jobs options --kind crawl
    python -m crawler_app.jobs check   --kind crawl --request REQ.json
    python -m crawler_app.jobs run     --kind crawl --request REQ.json --out DIR --watch-stdin

It uses the app's own RunManager, RunOptions and DetectionService inside this one program: no web server, no queue.json,
no history. Everything the search writes lies in DIR\\.work (CRAWLER_OUTPUT, CRAWLER_QUEUE, CRAWLER_CHECKLISTS and
CRAWLER_EXPORT_SETTINGS point there); the app's own sign-ins (CRAWLER_SESSIONS) and the model's answer cache
(CACHE_PATH) stay where the app keeps them. llama-server is found as start_llama_server.ps1 finds it
(LLAMA_SERVER_EXE, then the llama.cpp folder of the app, then LM Studio's). LLAMA_MODEL_DIR names a folder with the
model files when they are not in image_detection\\LLM (as -ModelDir of that script does).

How a step runs, in DIR\\.work:
  search/        one folder of the app's own kind for every start of the search, and `_seed`, the list of what is
                 finished that the next start skips (made from what the starts before it kept and judged.jsonl)
  judged.jsonl   the hashes of pictures the model said no to (matches.json holds those it said yes to)
  rule.json      the description turned into a rule once, so a Resume judges by the same one
  ids.json       the pictures in order with their ids, written before the first copy, so a cut-off copy resumes the same
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sys
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple

from . import __version__
from . import rulz_job as rj

APP_DIR = Path(__file__).resolve().parents[1]
# llama-server as image_detection/scripts/start_llama_server.ps1 starts it (a test compares the two)
MODEL_NAME = "Qwen3-VL-8B-Instruct-abliterated"
MODEL_FILE = f"{MODEL_NAME}.Q8_0.gguf"
MMPROJ_FILE = f"{MODEL_NAME}.mmproj-f16.gguf"
SERVER_CONTEXT = 8192
SERVER_PARALLEL = 2  # LLAMA_PARALLEL of the engine stays at its default, the same number
SERVER_KV_TYPE = "q8_0"
VISION_SIDE = 46  # llama-server's own largest picture for this model: 46 x 46 tokens (1472 px)
VRAM_MB = 11800  # about 11.5 GB with these flags
LOAD_WAIT_S = 900  # the longest wait for the model to load
# llama-server's port; the odd one after each stays held by the search that uses it. Below the ports Windows (from
# 49152) and Linux (from 32768) hand out by themselves, so no other program is given one by chance.
SERVER_PORTS = range(23200, 25200, 2)

READABLE = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff"})  # the Image Preparer's
MAX_PAGES, MAX_DEPTH = 200, 3
SEARCH_FACTOR, SEARCH_LIMIT = 20, 10000  # pictures looked at: at most 20 times `most`, never more than 10,000
DISK_MB_PER_PICTURE = 6  # a kept picture lies twice for a while (search folder and result), and others are looked at
SEED = "_seed"
NOTHING_FOUND = "No matching images were found."
NOTHING_LOADED = "None of the pictures that were found could be downloaded or read."
NOTHING_CHECKED = "The picture model could not check any of the pictures. The log of this step says more."
JPEG_NAMES = {".jpe": ".jpg", ".jfif": ".jpg"}  # JPEG under names the Training Captioner does not take
OWN_SENTENCES = ("No pages could be crawled.", "No images found in that folder.")  # runs.py's, said as they are
SOME_FAILED = "Some pages or pictures could not be read. The log of this step says which."


def server_args(model: Path, mmproj: Path, port: int) -> list[str]:
    return ["-m", str(model), "--mmproj", str(mmproj), "-ngl", "99", "-fa", "on", "--jinja",
            "-c", str(SERVER_CONTEXT), "--parallel", str(SERVER_PARALLEL), "-ctk", SERVER_KV_TYPE, "-ctv", SERVER_KV_TYPE,
            "--host", "127.0.0.1", "--port", str(port)]


def server_env(env: dict[str, str], max_edge: int) -> dict[str, str]:
    """`env` with room in VRAM for the pictures the engine sends (at most max_edge px, one token per 32x32 px) instead
    of up to 1472x1472 px (start_llama_server.ps1 sets the same). Left alone when the user set a largest size, or a
    smallest one: the two together change the resizing. In the environment, not as a flag: a llama-server too old to
    know it ignores it. LLAMA_ARG_CACHE_RAM=0 would save RAM too, but made searches with three descriptions 30% slower."""
    env = dict(env)
    side = -(-max_edge // 32)
    own = env.get("LLAMA_ARG_IMAGE_MAX_TOKENS") or env.get("LLAMA_ARG_IMAGE_MIN_TOKENS")
    if side < VISION_SIDE and not own:  # else its own limit: never shrink a picture
        env["LLAMA_ARG_IMAGE_MAX_TOKENS"] = str(side * side)
    return env


def find_server() -> tuple[str, list[str]] | None:
    """(program, folders for the front of PATH) of llama-server, searched as start_llama_server.ps1 does; None if none."""
    env = os.environ.get("LLAMA_SERVER_EXE")
    if env:
        return (env, []) if Path(env).is_file() else None
    bundled = APP_DIR / "llama.cpp" / "llama-server.exe"
    if bundled.is_file():
        return str(bundled), []
    backends = Path(os.environ.get("USERPROFILE") or "~").expanduser() / ".lmstudio" / "extensions" / "backends"
    best = None
    for d in backends.glob("llama.cpp-win-x86_64-nvidia-cuda12-avx2-*"):
        if (d / "llama-server.exe").is_file():
            version = tuple(int(x) for x in re.findall(r"\d+", d.name.rsplit("-", 1)[-1]))
            if best is None or version > best[0]:
                best = (version, d)
    if best is None:
        return None
    return str(best[1] / "llama-server.exe"), [str(best[1]), str(backends / "vendor" / "win-llama-cuda12-vendor-v2")]


def model_files() -> tuple[Path, Path]:
    d = Path(os.environ.get("LLAMA_MODEL_DIR") or APP_DIR / "image_detection" / "LLM" / f"{MODEL_NAME}.Q8_0")
    return d / MODEL_FILE, d / MMPROJ_FILE


def chromium_ready() -> bool:
    """Whether the Chromium this Playwright wants for a headless start is installed, found by looking at the
    folders: no browser and no driver is started."""
    import playwright

    try:
        browsers = json.loads((Path(playwright.__file__).parent / "driver" / "package" / "browsers.json")
                              .read_text(encoding="utf-8"))["browsers"]
    except (OSError, ValueError, KeyError):
        return False
    revisions = {b.get("name"): b.get("revision") for b in browsers if isinstance(b, dict)}
    name, folder = (("chromium-headless-shell", "chromium_headless_shell") if "chromium-headless-shell" in revisions
                    else ("chromium", "chromium"))
    if name not in revisions:
        return False
    env = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env == "0":
        base = Path(playwright.__file__).parent / "driver" / "package" / ".local-browsers"
    elif env:
        base = Path(env)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or "~").expanduser() / "ms-playwright"
    elif sys.platform == "darwin":
        base = Path("~/Library/Caches/ms-playwright").expanduser()
    else:
        base = Path("~/.cache/ms-playwright").expanduser()
    return (base / f"{folder}-{revisions[name]}" / "INSTALLATION_COMPLETE").is_file()


def _write(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _readable(entry: dict) -> bool:
    return Path(entry["file"]).suffix.lower() in READABLE


class _Everything:
    """Stands in for the model when `keep` is empty: every picture is a yes. No model, no card."""

    async def classify(self, images, tags, threshold=None):
        return {i.id: {"status": "ok", "cached": False,
                       "tags": {t.id: {"match": True, "confidence": 1.0, "evidence": "kept: no description was set"}
                                for t in tags}} for i in images}

    async def aclose(self) -> None:
        pass


class _Judged:
    """The model, and a list (judged.jsonl) of the pictures it said no to: a no is final the moment it is given, which
    is what lets a Resume skip such a picture even when the search was ended by force."""

    def __init__(self, inner, path: Path, threshold: float):
        self._inner, self._path, self._threshold = inner, path, threshold

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def classify(self, images, tags, threshold=None):
        out = await self._inner.classify(images, tags, threshold)
        no = []
        for img in images:
            r = out.get(img.id) or {}
            if r.get("status") == "skipped" or (r.get("status") == "ok" and not any(
                    t.get("match") and t.get("confidence", 0) >= self._threshold for t in (r.get("tags") or {}).values())):
                no.append(img.id)
        if no:
            with open(self._path, "ab") as f:
                f.write(("\n".join(no) + "\n").encode("ascii", "replace"))
        return out


def _hold(port: int) -> socket.socket:
    """A socket that has `port` of this PC for itself alone until it is closed. OSError when any program has it."""
    s = socket.socket()
    try:
        if sys.platform == "win32":  # there, others could share the port without this
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        s.bind(("127.0.0.1", port))
    except OSError:
        s.close()
        raise
    return s


def _server_port() -> tuple[int, socket.socket | None]:
    """A free port for llama-server, and the socket that keeps every other search off it while it is open. The port
    itself has to be let go before llama-server can take it, and a second search that finds it free in that moment ends
    up on it too: one model then judges the pictures of both, because any server there says that the model is ready. So
    a search first takes the port after it, keeps that as long as it has the model, and only then looks at the port."""
    for port in SERVER_PORTS:
        try:
            held = _hold(port + 1)
        except OSError:
            continue
        try:
            _hold(port).close()
        except OSError:
            held.close()
            continue
        return port, held
    return rj.free_port(), None  # none of them can be used on this PC


class _ModelServer:
    """llama-server on a free port of this PC, started by this command with the flags of the app's own script. It is in
    the command's job object, so it ends with the command, also when that is ended by force."""

    def __init__(self, program: str, path: list[str]):
        self.program, self.path = program, path
        self.port, self._held = _server_port()  # held as long as this object is, also over a second start
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def start(self) -> None:
        model, mmproj = model_files()
        from image_detection.config import Settings

        env = server_env(dict(os.environ), Settings().max_edge)
        if self.path:
            env["PATH"] = os.pathsep.join([*self.path, env.get("PATH", "")])
        try:
            self.proc = rj.spawn([self.program, *server_args(model, mmproj, self.port)], env=env)
        except OSError:
            raise rj.JobError("missing", "The program that runs the picture model could not be started.") from None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def healthy(self) -> bool:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{self.url}/health", timeout=3) as r:
                return r.status == 200
        except OSError:
            return False
        except ValueError:
            return False

    def wait_ready(self, job: rj.Job) -> None:
        job.progress("Loading the picture model")
        until = time.monotonic() + LOAD_WAIT_S
        while not self.healthy():
            if not self.alive():
                raise rj.JobError("failed", "The picture model stopped while it was loading.", retry=True)
            if time.monotonic() > until:
                raise rj.JobError("failed", "The picture model did not load in time.", retry=True)
            job.wait(0.5)

    def stop(self) -> None:
        if self.proc is None:
            return
        found = rj.program(self.proc.pid) if self.proc.poll() is None else None
        if found is not None:
            rj.end_program(found)
        try:
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass


def _attempts(search: Path) -> list[tuple[Path, "object"]]:
    """The folders of the earlier starts of the search, oldest first, with their matches read back."""
    from .storage import RunStorage

    found = []
    if search.is_dir():
        for d in search.iterdir():
            if d.is_dir() and d.name != SEED and (d / "matches.json").is_file():
                try:
                    found.append((d.stat().st_ctime_ns, d.name, d, RunStorage.load(d)))
                except (OSError, ValueError):
                    print(f"crawl: {d.name} has no readable matches.json; its pictures are searched for again",
                          file=sys.stderr)
    return [(d, st) for _, _, d, st in sorted(found, key=lambda x: x[:2])]


class _Picture(NamedTuple):
    folder: Path  # of the start that saved it
    entry: dict
    fp: object  # its neardup.Fingerprint, None when it has none (such a picture is unique)


def _merge(earlier: list[_Picture], folder: Path, entries: list[dict], near_to: dict[str, list[int]]) -> list[_Picture]:
    """`earlier` with the visible pictures of one more start. The new search does not know the pictures of the starts
    before it, so its resized copies of those are left out here, as one search does it: the larger one stays (but one the
    next steps can read before one they cannot), and of two equal ones the first. A larger copy takes the place of the
    one it stands for. `near_to` (by hash, the earlier pictures one is a copy of) is filled here and can be given again
    with the same `earlier` and more entries: the live count asks several times a second."""
    from .neardup import MAX_DISTANCE, Fingerprint, near
    from .storage import is_visible

    def rank(p: _Picture) -> tuple[bool, int]:
        return _readable(p.entry), p.fp.area

    out: list[_Picture | None] = list(earlier)
    known = {p.entry["sha256"] for p in earlier}
    for e in entries:
        if not is_visible(e) or e["sha256"] in known:
            continue
        known.add(e["sha256"])
        new = _Picture(folder, e, Fingerprint.from_json(e.get("dhash")))
        copies = near_to.get(e["sha256"])
        if copies is None:
            copies = near_to[e["sha256"]] = [] if new.fp is None else [
                k for k, p in enumerate(earlier) if p.fp is not None and near(new.fp, p.fp, MAX_DISTANCE["strict"])]
        if any(rank(earlier[k]) >= rank(new) for k in copies):
            continue
        there = [k for k in copies if out[k] is earlier[k]]
        for k in there:
            out[k] = None
        if there:
            out[there[0]] = new
        else:
            out.append(new)
    return [p for p in out if p is not None]


def _pictures(attempts) -> list[_Picture]:
    """The pictures all starts together kept, each one once."""
    found: list[_Picture] = []
    for folder, st in attempts:
        found = _merge(found, folder, st.entries_copy(), {})
    return found


def _count(pictures: list[_Picture]) -> int:
    return sum(1 for p in pictures if _readable(p.entry))


class Crawl(rj.Step):
    kind = "crawl"

    def needs_card(self, request: dict) -> bool:
        return bool(request["settings"]["keep"].strip())

    def options(self) -> dict[str, list[dict]]:
        return {}

    # ---- check ---------------------------------------------------------------------------------------------------

    def _problems(self, request: dict) -> list[tuple[str, str]]:
        from .folder import list_image_files
        from .urls import normalize_page_url

        s = request["settings"]
        src = s["source"]
        found: list[tuple[str, str]] = []
        if "website" in src:
            if not normalize_page_url(src["website"]):
                found.append(("bad-request", "That website address cannot be used."))
            elif s["signIn"]:
                from .config import AppSettings
                from .signin import has_session

                if not has_session(AppSettings().sessions_dir, normalize_page_url(src["website"])):
                    found.append(("missing", "There is no saved sign-in for this website: sign in once in the Image Crawler first."))
            if not chromium_ready():
                found.append(("missing", "The browser the Image Crawler uses (Chromium) is not installed yet: update the Image Crawler."))
        else:
            if s["signIn"]:
                found.append(("bad-request", "A saved sign-in can only be used with a website."))
            folder = Path(src["folder"])
            if not folder.is_dir():
                found.append(("missing", "The folder to look through was not found."))
            elif not list_image_files(folder, True, None, 1):
                found.append(("nothing-left", "That folder has no pictures in it."))
        if s["keep"].strip():
            if find_server() is None:
                found.append(("missing", "The program that runs the picture model (llama-server) was not found."))
            if not all(p.is_file() for p in model_files()):
                found.append(("missing", "The picture model is not downloaded yet: get it in the Image Crawler first."))
        return found

    def check(self, request: dict, source) -> rj.Check:
        s = request["settings"]
        return rj.Check(self._problems(request), VRAM_MB if s["keep"].strip() else 0, 50 + s["most"] * DISK_MB_PER_PICTURE)

    # ---- run -----------------------------------------------------------------------------------------------------

    def run(self, job: rj.Job) -> dict:
        work = job.work
        plan = _read(work / "ids.json")
        if not (isinstance(plan, dict) and plan.get("version") == 1):
            if job.finished:
                # .work goes only after result.json was written: this step was through and was cut off right before
                # it said so. Its finished pictures are the whole result; a new search would give them other ids.
                return {}
            plan = self._search(job)
        self._copy(job, plan)
        return {}

    def _search(self, job: rj.Job) -> dict:
        s = job.settings
        problems = self._problems(job.request)
        if problems:
            raise rj.JobError(*problems[0])
        out = job.out.resolve()
        folder = s["source"].get("folder")
        if folder:
            there = Path(folder).resolve()
            if there == out or there in out.parents or out in there.parents:
                raise rj.JobError("bad-request", "The folder to look through cannot be the result folder of this step.")
        search = job.work / "search"
        search.mkdir(exist_ok=True)
        attempts = _attempts(search)
        message, stats, earlier = "", {}, _pictures(attempts)
        if _count(earlier) < s["most"]:
            keep = s["keep"].strip()
            server = None
            if keep:
                program, path = find_server()
                server = _ModelServer(program, path)
                server.start()
            try:
                if server is not None:
                    server.wait_ready(job)
                message, stats = asyncio.run(self._attempt(job, search, attempts, earlier, server))
            finally:
                if server is not None:
                    server.stop()
            attempts = _attempts(search)
        plan = self._plan(attempts, s["most"])
        if not any(p["state"] == "done" for p in plan["pictures"]):
            self._tell_unused(job, stats)
            if plan["pictures"]:
                raise rj.JobError("nothing-left", "The pictures that matched are of types the next steps cannot read.")
            # Not when others were judged by an earlier start or were too small: the model works, one file is damaged.
            if stats.get("errors") and not any(stats.get(k) for k in ("classified", "seen_before", "skipped")):
                raise rj.JobError("failed", NOTHING_CHECKED, retry=True)
            if (stats.get("fetch_errors") or stats.get("images_blocked")) and not stats.get("images_fetched"):
                message = message or NOTHING_LOADED
            raise rj.JobError("nothing-left", message or NOTHING_FOUND)
        self._tell(job, plan, stats, message)
        _write(job.work / "ids.json", json.dumps(plan).encode("utf-8"))
        return plan

    async def _attempt(self, job: rj.Job, search: Path, attempts, earlier: list[_Picture], server) -> tuple[str, dict]:
        from image_detection import DetectionService, ModelError, ModelServerDown, Settings
        from .config import AppSettings
        from .runs import (DISK_FULL_MESSAGE, ENGINE_DOWN_MESSAGE, RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE, RunManager,
                           RunOptions, close_quietly)
        from .server import suggest_threshold
        from .urls import normalize_page_url

        s, work = job.settings, job.work
        keep = s["keep"].strip()
        for name, var in (("search", "CRAWLER_OUTPUT"), ("queue.json", "CRAWLER_QUEUE"),
                          ("checklists.json", "CRAWLER_CHECKLISTS"), ("export_settings.json", "CRAWLER_EXPORT_SETTINGS")):
            os.environ[var] = str(work / name)
        settings = AppSettings(output_dir=search, checklists_path=work / "checklists.json", queue_path=work / "queue.json",
                               export_settings_path=work / "export_settings.json", headless=True)
        url = normalize_page_url(s["source"]["website"]) if "website" in s["source"] else ""
        folder = str(Path(s["source"]["folder"]).resolve()) if "folder" in s["source"] else None
        svc, pw, browser, run = None, None, None, None
        try:
            if keep:
                real = DetectionService(Settings(llama_urls=[server.url], llama_parallel=SERVER_PARALLEL))
                rule = _read(work / "rule.json")
                if not (isinstance(rule, dict) and rule.get("keep") == keep):
                    try:
                        made = await real.expand_tag(keep)
                    except ModelServerDown:
                        await real.aclose()
                        raise rj.JobError("failed", "The picture model did not answer.", retry=True) from None
                    except (ModelError, ValueError):
                        await real.aclose()
                        raise rj.JobError("failed", "The picture model could not turn your description into a rule.") from None
                    rule = {"keep": keep, "id": made["id"], "rubric": made["rubric"],
                            "threshold": suggest_threshold(keep, made["rubric"])}
                    _write(work / "rule.json", json.dumps(rule).encode("utf-8"))
                svc = _Judged(real, work / "judged.jsonl", rule["threshold"])
                tag = {"id": rule["id"], "rubric": rule["rubric"], "threshold": rule["threshold"], "prompt": keep}
            else:
                svc = _Everything()
                tag = {"id": "all_pictures", "rubric": "Every picture is kept.", "threshold": 0.7, "prompt": ""}
            if url:
                from playwright.async_api import async_playwright

                try:
                    pw = await async_playwright().start()
                    browser = await pw.chromium.launch(headless=True)
                except Exception as e:  # noqa: BLE001
                    print(f"crawl: the browser could not be started: {e}", file=sys.stderr)
                    raise rj.JobError("missing", "The browser the Image Crawler uses (Chromium) could not be started.") from None
                job.note("robots.txt is not used, as in the Image Crawler's own default.")
            seeded = self._seed(search, attempts, work / "judged.jsonl")
            opts = RunOptions(
                url=url, folder=folder, recursive=True, tags=[tag], mode="any", near_duplicates="strict",
                threshold=tag["threshold"], max_pages=MAX_PAGES, max_depth=MAX_DEPTH,
                max_images=min(SEARCH_FACTOR * s["most"], SEARCH_LIMIT), respect_robots=False, stay_in_path=False,
                page_delay_s=1.0, prefer_originals=True, min_megapixels=0.0,
                skip_seen_from=SEED if seeded else None, use_signin=bool(url) and s["signIn"])
            run = RunManager(settings, svc, browser).create(opts)
            job.progress("Starting the search")
            restarts, shown, last, near_to, have, counted = 0, None, 0.0, {}, 0, -1
            while not run.finished:
                job.check_stop()
                await asyncio.sleep(0.2)
                entries = run.storage.entries_copy() if run.storage else []
                if len(entries) != counted:  # every save adds an entry, also one that hides another
                    counted = len(entries)
                    have = _count(_merge(earlier, search, entries, near_to))
                if have >= s["most"]:
                    run.cancel()
                    break
                if run.status == "paused":
                    if run.message == DISK_FULL_MESSAGE:
                        raise rj.JobError("failed", "The drive is full: free some space, then resume this step.", retry=True)
                    if run.message == ENGINE_DOWN_MESSAGE and server is not None:
                        restarts = await self._engine_back(job, run, server, restarts)
                st = run.stats
                key = (have, st["images_found"], st["pages_crawled"])
                if key != shown and time.monotonic() - last >= 1.0:
                    shown, last = key, time.monotonic()
                    where = f" on {st['pages_crawled']} pages" if url else ""
                    job.progress(f"Looked at {st['images_found']} pictures{where}, kept {have}",
                                 done=min(have, s["most"]), total=s["most"])
            await run.wait()
            if run.status == "failed":
                print(f"crawl: the search failed: {run.message}", file=sys.stderr)
                raise rj.JobError("failed", "The search stopped because of a problem. Its log says more.")
            if run.stats["errors"]:  # it may hold an address or a path: for the log only
                last_error = next((e for e in reversed(run.errors) if e.startswith(("classify ", "could not save "))), "")
                print(f"crawl: {run.stats['errors']} pictures could not be checked or saved, the last one: {last_error}",
                      file=sys.stderr)
            message = "" if run.status == "cancelled" else run.message
            if message and message not in (RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE, *OWN_SENTENCES):
                # the search's last error, made from an exception: it may hold an address or a path
                print(f"crawl: the search said: {message}", file=sys.stderr)
                message = SOME_FAILED
            return message, dict(run.stats)
        finally:
            if run is not None and not run.finished:
                run.cancel()
                await run.wait()
            if browser is not None:
                await close_quietly("browser", browser.close)
            if pw is not None:
                await close_quietly("Playwright driver", pw.stop)
            if svc is not None:
                await svc.aclose()

    async def _engine_back(self, job: rj.Job, run, server: _ModelServer, restarts: int) -> int:
        """The run is paused because the model does not answer: wait for it, or start it again once."""
        if server.alive():
            until = time.monotonic() + 120
            while not await asyncio.to_thread(server.healthy):
                if not server.alive():
                    return await self._engine_back(job, run, server, restarts)
                if time.monotonic() > until:
                    raise rj.JobError("failed", "The picture model stopped answering.", retry=True)
                job.check_stop()
                await asyncio.sleep(0.5)
        else:
            if restarts >= 1:
                raise rj.JobError("failed", "The picture model stopped again after it was started once more.", retry=True)
            job.note("The picture model stopped. Starting it again.", "warning")
            await asyncio.to_thread(server.start)
            await asyncio.to_thread(server.wait_ready, job)
            restarts += 1
        run.resume()
        return restarts

    def _seed(self, search: Path, attempts, judged: Path) -> bool:
        """`_seed`, a folder in the shape of a finished search whose seen list holds exactly what is finished: the
        pictures the earlier starts saved (address and hash) and those the model said no to (hash)."""
        from .seen import SeenSet

        seen, any_ = SeenSet(), False
        for _, st in attempts:
            for e in st.entries_copy():
                seen.add_sha(e["sha256"])
                seen.add_urls([e.get("url", "")])
                any_ = True
        try:
            for line in judged.read_text(encoding="ascii", errors="replace").splitlines():
                if re.fullmatch(r"[0-9a-f]{64}", line):
                    seen.add_sha(line)
                    any_ = True
        except OSError:
            pass
        if not any_:
            return False
        folder = search / SEED
        folder.mkdir(exist_ok=True)
        seen.write(folder)
        _write(folder / "matches.json", b'{"format": 2, "matches": []}')
        return True

    def _plan(self, attempts, most: int) -> dict:
        """Every picture with its id, in the order the searches saved them (the order of finding is not recorded): the
        first `most` that the next steps can read, and the unreadable ones among them as left out."""
        from .dataset_export import select_items

        items = {(folder, item.file): item for folder, st in attempts for item in select_items(st, 0.0, None)}
        pictures, done, extra = [], 0, 0
        for folder, entry, _ in _pictures(attempts):
            item = items.get((folder, entry["file"]))
            if item is None:
                continue
            if done >= most:
                extra += 1
                continue
            ext = Path(item.file).suffix.lower()
            p = {"id": f"{len(pictures) + 1:04d}", "attempt": folder.name, "file": item.file, "ext": ext,
                 "sha": entry["sha256"]}
            if item.path is None:
                p.update(state="left-out", reason="The saved copy of this picture is gone.")
            elif ext not in READABLE:
                p.update(state="left-out",
                         reason=f"Pictures of this type ({ext[1:].upper()}) cannot be read by the next steps.")
            else:
                p["state"] = "done"
                done += 1
            pictures.append(p)
        return {"version": 1, "pictures": pictures, "extra": extra}

    def _tell(self, job: rj.Job, plan: dict, stats: dict, message: str) -> None:
        from .runs import RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE

        s = job.settings
        kept = sum(1 for p in plan["pictures"] if p["state"] == "done")
        website = "website" in s["source"]
        if message:
            job.note(message, "warning")
        if kept < s["most"]:
            if stats.get("pages_crawled", 0) >= MAX_PAGES:
                why = f"the search stopped after {MAX_PAGES} pages"
            elif stats.get("images_found", 0) >= min(SEARCH_FACTOR * s["most"], SEARCH_LIMIT):
                why = f"the search stopped after looking at {min(SEARCH_FACTOR * s['most'], SEARCH_LIMIT)} pictures"
            elif message in (RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE, SOME_FAILED):
                why = "the search ended early"
            elif website:
                why = f"the whole website was searched, up to {MAX_DEPTH} links deep"
            else:
                why = "the whole folder was looked through"
            job.note(f"Kept {kept} of the {s['most']} pictures asked for: {why}.", "warning")
        if plan["extra"]:
            job.note(f"{plan['extra']} more matching pictures were found and are not kept, as you asked for {s['most']}.")
        self._tell_unused(job, stats)

    def _tell_unused(self, job: rj.Job, stats: dict) -> None:
        parts = [f"{stats[k]} {text}" for k, text in (
            ("pages_failed", "pages that did not load"), ("pages_blocked", "pages the website blocked"),
            ("fetch_errors", "pictures that could not be downloaded"), ("images_blocked", "pictures the website blocked"),
            ("skipped", "pictures that were too small"), ("errors", "pictures that could not be checked or saved")) if stats.get(k)]
        if parts:
            job.note("Not used: " + ", ".join(parts) + ".", "warning")

    def _copy(self, job: rj.Job, plan: dict) -> None:
        search = job.work / "search"
        pictures = plan["pictures"]
        for n, p in enumerate(pictures):
            job.check_stop()
            if p["id"] in job.finished:
                continue
            if p["state"] == "left-out":
                job.leave_out(p["id"], p["reason"])
            else:
                name = p["id"] + JPEG_NAMES.get(p["ext"], p["ext"])
                if job.place(name, search / p["attempt"] / p["file"]) != p["sha"]:
                    raise rj.JobError("failed", "A picture the search saved has changed on the disk.")
                job.done(p["id"], name)
            job.progress("Copying the pictures", done=n + 1, total=len(pictures))


if __name__ == "__main__":
    rj.main([Crawl], __version__)
