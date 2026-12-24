"""llama.cpp server management and the multi-worker captioning engine."""
import atexit
import base64
import ipaddress
import os
import queue
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from urllib.parse import urlsplit

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, Qt, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter

from . import check, decode_gate, folder_settings, placeholders, video, vision_check, winjob
from .config import SECRET_ARGS, VIDEO_SYSTEM, VIDEO_USER
from .lazy_requests import requests

CREATE_NO_WINDOW = 0x08000000
# Qt refuses to decode images that need more memory than this. Its default, 256 MB, rejects PNG/TIFF/
# WebP/BMP files over ~67 megapixels (an 8192x8192 upscale), for captioning and thumbnails alike.
# JPEGs are unaffected because they are scaled down while decoding.
IMAGE_MEMORY_LIMIT_MB = 1024


def allow_large_images():
    QImageReader.setAllocationLimit(IMAGE_MEMORY_LIMIT_MB)


def port_in_use(port, host="127.0.0.1"):
    """True when another socket already holds the port. A llama-server started there would fail to
    bind, and its health check would be answered by whatever holds the port instead."""
    with socket.socket() as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return True
    return False


class StartCancelled(RuntimeError):
    """Server start was stopped by the user (not a failure)."""


def is_loopback(url):
    """True for a server on this computer (localhost, 127.x.x.x, ::1)."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:  # "http://[::1:8080": raised here it killed the worker, and the job never ended
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def local_session(url="http://127.0.0.1"):
    """A requests session that, for a server on this computer, ignores proxy settings. requests
    takes the system proxy from Windows' settings or HTTP_PROXY, and Windows' "don't use the proxy
    for local addresses" doesn't cover 127.0.0.1 there, so every request to a local llama-server
    went to the proxy: the health check never passed and the app gave up after 15 minutes."""
    session = requests.Session()
    if is_loopback(url):
        session.trust_env = False
    return session


# --------------------------------------------------------------------------- servers
def _closing_quote(text, start, quote):
    """Where the argument opened by `quote` just before `start` ends, or -1. In "..." a \\" is a quote inside the
    argument, except in "C:\\models\\" (a folder), where it ends it: a space or the end follows, and the next quote
    opens another argument (or there is none)."""
    n = len(text)

    def ends(k):
        return k + 1 >= n or text[k + 1].isspace()

    i = text.find(quote, start)
    while i >= 0:
        if quote == "'" or i == start or text[i - 1] != "\\":
            return i
        if ends(i):
            j = text.find('"', i + 1)
            while j >= 0 and text[j - 1] == "\\":
                j = text.find('"', j + 1)
            if j < 0 or (text[j - 1].isspace() and not ends(j)):
                return i
        i = text.find(quote, i + 1)
    return -1


def split_args(text):
    """'Extra llama-server args' as a list. An argument in "..." or '...' may hold spaces and loses those quotes;
    other backslashes (paths) and quotes inside an unquoted argument ({"a":1}) stay as typed. shlex did
    one or the other: it broke "{\\"enable_thinking\\": false}" at the space."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
        elif text[i] in "\"'":
            quote = text[i]
            end = _closing_quote(text, i + 1, quote)
            if end < 0:
                raise RuntimeError("Extra llama-server args: a quote is not closed. Correct it in Settings ▸ Backend.")
            arg = text[i + 1:end]
            out.append(arg.replace('\\"', '"') if quote == '"' else arg)
            i = end + 1
        else:
            end = i
            while end < n and not text[end].isspace():
                end += 1
            out.append(text[i:end])
            i = end
    return out


class ServerManager:
    """Launches llama-server processes (one per GPU, or one spanning GPUs)."""

    def __init__(self):
        self.procs = []
        self.endpoints = []
        self._stop = False
        self._gen = 0          # bumped by every start/stop; a start whose number is stale gives up
        self._lock = threading.Lock()
        atexit.register(self.stop)

    @staticmethod
    def build_plan(s):
        """Return a list of (port, env_overrides, extra_cli_args) describing each server."""
        gpus = [str(g) for g in s["gpus"]]
        base = int(s["base_port"])
        if not gpus:
            return [(base, {}, [])]
        if s["gpu_mode"] == "split" and len(gpus) > 1:
            args = ["--split-mode", "layer"]
            ts = s["tensor_split"].strip()
            if ts:
                args += ["--tensor-split", ts]
            return [(base, {"CUDA_VISIBLE_DEVICES": ",".join(gpus)}, args)]
        return [(base + i, {"CUDA_VISIBLE_DEVICES": g}, []) for i, g in enumerate(gpus)]

    @staticmethod
    def server_env(env_over):
        """Environment for one llama-server. The GPU list in Settings uses nvidia-smi's numbering (PCI
        bus order), but CUDA numbers the fastest card first unless CUDA_DEVICE_ORDER says otherwise, so
        on mixed cards CUDA_VISIBLE_DEVICES=1 could pick nvidia-smi's GPU 0.

        llama-server copies every finished prompt into RAM, up to 8 GB per server, in case the same one comes back.
        Each image makes a new one, so here the copies only pile up (the start all prompts share is still reused).
        Said in the environment and not as an argument: a build from before the option ignores it instead of failing
        to start, and --cache-ram in the extra arguments, or the user's own variable, still wins."""
        env = dict(os.environ)
        env.setdefault("LLAMA_ARG_CACHE_RAM", "0")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env.update(env_over)
        return env

    def begin(self):
        """Claim the next start and return its ticket for start(). From here on, a Stop
        (cancel()/stop()) cancels that start. Call it where Stop is handled (the UI thread) before
        handing start() to another thread: resetting the stop flag inside start() wiped out a Stop
        pressed before that thread got going, or while the old servers were being killed (up to 10 s)."""
        with self._lock:
            self._stop = False
            self._gen += 1
            old, self.procs, self.endpoints = self.procs, [], []
            return self._gen, old

    def start(self, s, log, progress=None, ticket=None):
        """Start servers and block until all report healthy. Returns endpoint list.

        Raises StartCancelled when stop()/cancel() is called meanwhile (after begin(), when a ticket
        is passed). On any failure the processes this call launched are killed here, so the caller
        doesn't need to stop() (which could kill servers a newer start already launched)."""
        gen, old = ticket if ticket is not None else self.begin()
        self._kill([p for p, _ in old])  # the servers this start replaces
        procs, endpoints = [], []
        try:
            eps = self._start(s, log, progress, gen, procs, endpoints)
            with self._lock:
                if self._cancelled(gen):  # stopped after the last health check: don't report ready
                    raise StartCancelled("Cancelled")
            return eps
        except BaseException:
            self._kill([p for p, _ in procs])
            with self._lock:
                if self._gen == gen:
                    self.procs, self.endpoints = [], []
            raise

    def _cancelled(self, gen):
        return self._stop or self._gen != gen

    def _start(self, s, log, progress, gen, procs, endpoints):
        exe, model = s["llama_server"], s["model"]
        if not os.path.isfile(exe):
            raise RuntimeError("llama-server.exe not found: set its path in Settings.")
        if not os.path.isfile(model):
            raise RuntimeError("Model (.gguf) not found: set its path in Settings.")
        if s["mmproj"] and not os.path.isfile(s["mmproj"]):
            raise RuntimeError("mmproj file not found.")
        slots = max(1, int(s["slots_per_server"]))
        extra = split_args(s["extra_args"])
        if not s["mmproj"]:
            log("note: no vision projector (mmproj) is set; without it most models can't see the images "
                "and every image fails. Set it in Settings ▸ Backend.")
        plan = self.build_plan(s)
        busy = [port for port, _, _ in plan if port_in_use(port)]
        if busy:
            raise RuntimeError(f"Port {', '.join(map(str, busy))} is already in use by another program "
                               "(possibly a llama-server that is still running). Close it, or change "
                               "'First port' in Settings ▸ Backend.")

        for port, env_over, plan_args in plan:
            cmd = [exe, "-m", model, "-ngl", str(s["ngl"]), "-c", str(int(s["ctx_size"]) * slots),
                   "-np", str(slots), "--host", "127.0.0.1", "--port", str(port)]
            if s["mmproj"]:
                cmd += ["--mmproj", s["mmproj"]]
            if s["disable_thinking"]:
                cmd += ["--reasoning", "off"]
            else:
                cmd += ["--reasoning-budget", str(int(s["thinking_budget"]))]
            cmd += plan_args + extra
            env = self.server_env(env_over)
            tag = f"[:{port}"
            tag += f" GPU {env_over['CUDA_VISIBLE_DEVICES']}]" if env_over else "]"
            log(f"{tag} launching: " + SECRET_ARGS.sub(r"\1***", " ".join(cmd)))
            with self._lock:  # stop() can't miss a process launched while it runs
                if self._cancelled(gen):
                    raise StartCancelled("Cancelled")
                p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                                     cwd=os.path.dirname(exe) or None)
                p.job = winjob.adopt(p.pid)
                if p.job is None:
                    log(f"{tag} note: couldn't tie llama-server to the app; if the app crashes, end it in Task Manager")
                tail = []
                procs.append((p, tail))
                endpoints.append({"url": f"http://127.0.0.1:{port}/v1", "model": "default",
                                  "slots": slots, "name": tag.strip("[]")})
                self.procs, self.endpoints = list(procs), list(endpoints)
            threading.Thread(target=self._pump, args=(p, tag, log, tail), daemon=True).start()

        deadline = time.time() + 900
        pending = list(range(len(procs)))
        with local_session() as health:
            while pending:
                if self._cancelled(gen):
                    raise StartCancelled("Cancelled")
                if time.time() > deadline:
                    raise RuntimeError("Timed out waiting for llama-server to load the model.")
                for i in list(pending):
                    p, tail = procs[i]
                    if p.poll() is not None:
                        if self._cancelled(gen):  # killed by stop(), not a crash
                            raise StartCancelled("Cancelled")
                        raise RuntimeError("llama-server exited (code %s):\n%s" % (p.returncode, "\n".join(tail[-12:])))
                    url = endpoints[i]["url"].replace("/v1", "/health")
                    try:
                        if health.get(url, timeout=2).status_code == 200:
                            pending.remove(i)
                            log(f"[{endpoints[i]['name']}] ready")
                    except requests.RequestException:
                        pass
                if progress:
                    progress(len(procs) - len(pending), len(procs))
                if pending:
                    time.sleep(0.25)
        return list(endpoints)

    @staticmethod
    def _pump(p, tag, log, tail):
        try:
            for line in iter(p.stdout.readline, b""):
                text = line.decode("utf-8", "replace").rstrip()
                tail.append(text)
                del tail[:-50]
                log(f"{tag} {text}")
        except (OSError, ValueError):
            pass
        finally:
            try:
                p.stdout.close()
            except OSError:
                pass

    def cancel(self):
        self._stop = True

    def running(self):
        procs = self.procs
        return bool(procs) and all(p.poll() is None for p, _ in procs)

    @staticmethod
    def _kill(procs):
        for p in procs:
            job = getattr(p, "job", None)
            if job is not None and job.terminate():
                continue  # the server and anything it started, at once
            if p.poll() is None:  # not in a job: taskkill finds its child processes itself (~0.75 s)
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                               capture_output=True, creationflags=CREATE_NO_WINDOW)
        deadline = time.monotonic() + 10
        for p in procs:  # its port and VRAM are only free once it has exited; a restart needs both
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            job = getattr(p, "job", None)
            if job is not None:
                # and so has anything it started: a .cmd wrapper exits before the server inside it
                job.wait(max(0.1, deadline - time.monotonic()))
                job.close()

    def stop(self):
        with self._lock:
            self._stop = True
            self._gen += 1
            procs, self.procs, self.endpoints = self.procs, [], []
        self._kill([p for p, _ in procs])


def _default_scheme(address):
    """http or https for an address typed without one: http for a server on this PC or network (or with a port of
    its own), https for a hosted one, so the API key and the images never go there unencrypted."""
    try:
        parts = urlsplit("//" + address)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return "http"
    if port is not None:
        return "https" if port == 443 else "http"
    try:
        ip = ipaddress.ip_address(host)
        return "http" if ip.is_private or ip.is_loopback or ip.is_link_local else "https"
    except ValueError:
        local = "." not in host or host.endswith((".local", ".lan", ".localhost", ".home.arpa", ".internal"))
        return "http" if local else "https"


def external_endpoints(s):
    out = []
    for line in s["external_urls"].replace(",", "\n").splitlines():
        u = line.strip().rstrip("/")
        if u.endswith("/chat/completions"):  # the full request URL pasted from a server's docs
            u = u[:-len("/chat/completions")].rstrip("/")
        if u:
            if "://" not in u:  # "localhost:1234": requests has no way to send to it
                u = f"{_default_scheme(u)}://{u}"
            # a base URL that ends in a version of its own (.../api/v3, .../v1beta/openai) is used as it is; one with
            # a version further up (.../v2/<id>/openai) still needs its /v1
            if not re.search(r"/v\d+\w*$|/v\d+(alpha|beta)\w*/openai$", u.split("://", 1)[1]):
                u += "/v1"
            out.append({"url": u, "model": s["external_model"] or "default",
                        "slots": max(1, int(s["slots_per_server"])), "name": u})
    return out


# --------------------------------------------------------------------------- captioning
# formats every JPEG decoder reads the same way (3-channel colour, or grey)
JPEG_READY_FORMATS = (QImage.Format_RGB32, QImage.Format_RGB888, QImage.Format_Grayscale8)


def encode_image(path, max_side):
    """Load (honouring EXIF), downscale and return base64 JPEG."""
    r = QImageReader(path)
    r.setAutoTransform(True)
    sz = r.size()  # stored size; the EXIF rotation is applied after scaling, so the long side still matches
    scaled = None
    if sz.isValid() and max(sz.width(), sz.height()) > max_side:
        scaled = sz.scaled(max_side, max_side, Qt.KeepAspectRatio)
        r.setScaledSize(scaled)  # decoders like JPEG scale while decoding: far less work than a full decode
    img = decode_gate.read(r, sz, scaled)
    if img.isNull():
        raise RuntimeError("Could not read image: " + r.errorString())
    if max(img.width(), img.height()) > max_side:
        img = img.scaled(max_side, max_side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    if img.hasAlphaChannel():  # JPEG has no transparency: show see-through parts as white, not black
        flat = QImage(img.size(), QImage.Format_RGB32)
        flat.fill(QColor("white"))
        pt = QPainter(flat)
        pt.drawImage(0, 0, img)
        pt.end()
        img = flat
    elif img.format() not in JPEG_READY_FORMATS:
        # Qt 6.8+ reads CMYK JPEGs (print and stock photos) as CMYK and would save them that way, and
        # decoders disagree on CMYK JPEGs (stb_image, used by llama.cpp, expects Adobe's inverted ink
        # values), so the server could see other colours than the thumbnail shows. Send plain RGB.
        img = img.convertToFormat(QImage.Format_RGB32)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "JPEG", 92)
    return base64.b64encode(bytes(ba)).decode("ascii")


def clip_side(s):
    """The long side of a clip's frames: the smaller of 'Max image side' and 'Frame size' (Video clips), so
    several frames in one request do not overflow the context."""
    return max(16, min(int(s["max_image_side"]), int(s.get("video_max_side") or s["max_image_side"])))


def encode_clip(path, s, cancel=None):
    """A clip as a LIST of base64 JPEG frames, in time order (video.py cuts them with ffmpeg)."""
    return video.frames_b64(path, video.clamp_frames(s.get("video_frames", 4)), clip_side(s), cancel)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>", re.I)
_THINK_CLOSE = re.compile(r"</think>", re.I)

OUT_OF_TOKENS = ("Ran out of tokens before answering (the model was still thinking). "
                 "Tick 'Disable thinking' or raise 'Max new tokens' in Settings ▸ Generation.")
CUT_OFF = ("Caption cut off at 'Max new tokens' and saved as it is. Raise the limit in "
           "Settings ▸ Generation for full-length captions.")

MAX_ATTEMPTS = 4          # one try plus three retries
RETRY_STATUSES = {408, 429}  # plus every 5xx
# (connect, read) seconds. Connecting to a running server is instant; a reply can take minutes on a
# slow model, so only the read gets the long limit.
REQUEST_TIMEOUT = (10, 900)


class EndpointDown(RuntimeError):
    """The server refused or dropped the connection on every attempt: it isn't running."""


class Stopped(RuntimeError):
    """The job was stopped while a request waited to be retried."""


class OutOfTokens(RuntimeError):
    """The token limit was reached before the reply held a word of the answer."""

    def __init__(self):
        super().__init__(OUT_OF_TOKENS)


class HTTPStatusError(RuntimeError):
    def __init__(self, status, text, retry_after=None):
        super().__init__(f"HTTP {status}: {text}")
        self.status = status
        self.retry_after = retry_after


def is_retryable(exc):
    """Connection problems, 408/429 and 5xx are worth another go; other errors are not. Neither is a
    reply that took the whole 15-minute read timeout: three more tries could hold one image for an hour."""
    if isinstance(exc, MultiImageRefused):
        return False  # the same frames get the same answer
    if isinstance(exc, HTTPStatusError):
        return exc.status in RETRY_STATUSES or 500 <= exc.status <= 599
    # a 200 reply that isn't JSON (a web page at that URL) comes back the same every time; requests
    # files it under RequestException, so it was asked four times for each image
    if isinstance(exc, (requests.ReadTimeout, requests.exceptions.InvalidJSONError)):
        return False
    # an address that can't be used (a typo in Settings) never works, however often it is asked
    if isinstance(exc, (requests.exceptions.InvalidURL, requests.exceptions.InvalidSchema,
                        requests.exceptions.MissingSchema)):
        return False
    return isinstance(exc, requests.RequestException)


def retry_delay(attempt, retry_after=None):
    """Seconds to wait before retry number `attempt` (1-based): 1, 2, 4… capped at 30, or the
    server's Retry-After (seconds) when it sent one."""
    try:
        if retry_after is not None:
            return max(0.0, min(30.0, float(retry_after)))
    except (TypeError, ValueError):
        pass  # an HTTP date: fall back to the backoff
    return float(min(30, 2 ** (attempt - 1)))


def clean_reply(text, s):
    """The model's reply as a caption, without the prefix and suffix. Raises when the reply holds no caption."""
    text = _THINK.sub("", text)
    text = _THINK_CLOSE.split(text)[-1]  # the chat template opened <think> in the prompt
    if _THINK_OPEN.search(text):  # thinking that never finished: the token limit hit first
        raise RuntimeError(OUT_OF_TOKENS)
    text = text.strip()
    if s["single_line"]:
        text = " ".join(text.split())
    if not text:
        raise RuntimeError("Model returned an empty caption")
    return text


def clean_caption(text, s):
    """The model's reply as a caption, with the prefix and suffix added. Raises when the reply holds
    no caption, so a prefix alone or unfinished thinking is never saved as one."""
    return f"{s['prefix']}{clean_reply(text, s)}{s['suffix']}"


# Two prompts in one run (2.13.0): the job's settings carry "second" = {"system", "user", "mode", "order"}. Every image
# is then asked about twice and gets one caption. The window hands it over for one job; it is never a saved setting.
SECOND_MODES = ("refine", "join")    # the second reply is the caption, or both replies on one line
SECOND_ORDERS = ("first", "second")  # join: whose reply comes first


def check_second(second):
    """A copy of a job's "second" with everything filled in. Raises ValueError when it isn't one: guessing would
    write captions nobody asked for."""
    if not isinstance(second, dict):
        raise ValueError(f"not a second prompt: {second!r}")
    out = {"system": second.get("system") or "", "user": second.get("user") or "", "mode": second.get("mode"),
           "order": second.get("order") or "first"}
    if out["mode"] not in SECOND_MODES or out["order"] not in SECOND_ORDERS:
        raise ValueError(f"unknown mode or order of the second prompt: {out['mode']!r}, {out['order']!r}")
    if not isinstance(out["system"], str) or not isinstance(out["user"], str):
        raise ValueError("the second prompt is not text")
    return out


def second_refusal(path, s):
    """Why the image at `path` can't be captioned with two prompts ("" when it can). The window stops these
    before a run; quietly using one prompt instead would save a caption the user didn't ask for."""
    if video.is_video(path):
        return "A second prompt can't be used for clips. Set Second prompt to Off to caption this clip."
    if (s.get("revise_from") or {}).get(path):
        return "A second prompt can't be used together with Revise existing captions. Turn one of them off."
    return ""


_SENTENCE_ENDED = re.compile(r"[.!?…][\"'”’)\]]*$")


def join_replies(first, second):
    """Two cleaned replies as one line: ". " between them when the second starts with a capital, else ", " (tags),
    or just a space when the first already ends its sentence."""
    first, second = " ".join(first.split()).rstrip(" ,;:"), " ".join(second.split())
    if _SENTENCE_ENDED.search(first):
        return f"{first} {second}"
    return f"{first}{'. ' if second[:1].isupper() else ', '}{second}"


@contextmanager
def _named(which):
    """An error of one of the two requests says which prompt it was. A stop and a dead server stay what they are."""
    try:
        yield
    except (Stopped, EndpointDown):
        raise
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"{which} prompt: {e}") from e


# Revise existing captions (2.6.0, after Fizgig 2026-12-18): the image's caption goes to the model with the image, to be
# corrected rather than rewritten, so names and terms the model can't tell apart by itself survive a re-caption.
REVISE_RULE = ("This {kind} already has a caption: \"{caption}\"\n"
               "Correct that caption against the {kind}: change only the details that are wrong for it, and keep every "
               "correct detail, name, term and style word in the same words. Reply with the corrected caption only.")


def _in_word(raw_space, a, b):
    """True when a cut between `a` and `b` would split a word: the prefix or suffix was set with a space there
    ("photo "), but the caption has none ("photograph"). Set without one it is written glued to the text."""
    return bool(raw_space.isspace() and b and (a.isalnum() or a == "_") and (b.isalnum() or b in "_-'’"))


def caption_to_revise(text, prefix="", suffix="", trigger=""):
    """The part of a caption the model is asked to correct: without the caption prefix and suffix (the job adds them
    back) and without the trigger word at its start ("ohwx, ...") or end ("..., ohwx"). "" when nothing is left."""
    t = str(text or "").strip()
    p, x = str(prefix or "").strip(), str(suffix or "").strip()
    if p and t.startswith(p) and not _in_word(str(prefix)[-1], p[-1], t[len(p):len(p) + 1]):
        t = re.sub(r"^[.:;](?=\s)", "", t[len(p):])  # "Film still. A man": the stop belonged to the prefix
    if x and t.endswith(x) and not _in_word(str(suffix)[0], x[0], t[:-len(x)][-1:]):
        t = t[:-len(x)]
    t = t.strip().strip(",").strip()
    word = str(trigger or "").strip()
    if word:
        low, w = t.lower(), word.lower()
        if low == w:
            return ""
        if low.startswith(w) and low[len(w):].lstrip().startswith(","):
            t = t[len(word):]
        elif low.endswith(w) and low[:-len(w)].rstrip().endswith(","):
            t = t[:-len(word)]
        t = t.strip().strip(",").strip()
    return t


def fill_for_image(path, system, user, s, folder_prompts=True, previous=None):
    """(system, user, settings) for one image: the placeholders in the prompt and in the prefix and suffix
    replaced for that image (see placeholders.py). `s` is only copied when its prefix or suffix has one.
    `folder_prompts=False`: a folder's own prompts (1.13.0) do not replace `system` and `user` (Compare
    passes the prompts it compares); its prefix, suffix and trigger word still apply.
    `previous`: for the second of two prompts, the first one's cleaned reply, which {previous} stands for."""
    if video.is_video(path):
        # a clip (2.0.0) has its own system prompt and user message: they replace the main prompt and any
        # folder's own pair; the folder's prefix, suffix and trigger word still apply
        system = s.get("video_system", VIDEO_SYSTEM)
        user = (s.get("video_user") or "").strip() or VIDEO_USER
        folder_prompts = False
    if s.get("folder_settings"):  # the image's folder may have its own prompts, prefix, suffix, trigger word
        system, user, s = folder_settings.apply(path, system, user, s, s["folder_settings"], folder_prompts)
    trigger = s.get("trigger", "")
    prefix, suffix = s.get("prefix", ""), s.get("suffix", "")
    if placeholders.has_placeholder(prefix) or placeholders.has_placeholder(suffix):
        s = dict(s, prefix=placeholders.fill(prefix, path, trigger), suffix=placeholders.fill(suffix, path, trigger))
    system, user = placeholders.fill(system, path, trigger, previous), placeholders.fill(user, path, trigger, previous)
    old = (s.get("revise_from") or {}).get(path)
    if old:  # Revise existing captions: the job's snapshot of the caption, as the grid showed it
        # only a trigger word the prefix or suffix writes back is taken off; any other stays in the caption
        # (REVISE_RULE keeps it), or the revised caption would lose it
        word = str(trigger or "").strip()
        fixed = [s.get("prefix", ""), s.get("suffix", "")]
        old = caption_to_revise(old, *fixed, word if any(check.has_word(f, word) for f in fixed) else "")
        if old.lower() == word.lower():  # the trigger word alone says nothing to correct
            old = ""
    if old:  # (added after the placeholders are filled: a caption's own braces stay as written)
        clip = video.is_video(path)
        base = user or ("Describe this video clip." if clip else "Describe this image.")
        user = f"{base}\n\n" + REVISE_RULE.format(kind="clip" if clip else "picture", caption=old)
    return system, user, s


class MultiImageRefused(HTTPStatusError):
    """The server refused a request that holds several frames of one clip. It will refuse it again."""


_IMAGE_WORDS = re.compile(r"image|media|multimodal|mmproj|vision|picture|frame|visual", re.I)


def _read_reply(r):
    """(text, finish_reason) of a 200 reply. Some servers send an error, or nothing, with status 200: then the
    server's own words are raised, instead of "'choices'"."""
    try:
        data = r.json()
    except ValueError:  # a web page, or nothing: InvalidJSONError is not retried
        began = " ".join(str(getattr(r, "text", "") or "").split())[:200] or "(nothing)"
        raise requests.exceptions.InvalidJSONError(
            "The reply is not from an OpenAI-compatible server. Check the server's address (Endpoint URLs in "
            f"Settings ▸ Backend). It sent: {began}") from None
    choices = data.get("choices") if isinstance(data, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):  # text parts
        parts = [p.get("text") if isinstance(p, dict) else p for p in content]
        content = "".join(p for p in parts if isinstance(p, str))
    if not isinstance(message, dict) or not isinstance(content, (str, type(None))):
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            err = err.get("message") or err
        raise RuntimeError(f"The server sent no caption: {str(err or getattr(r, 'text', '') or data)[:300]}")
    return content or "", choice.get("finish_reason")


def request_caption(ep, image_b64, system, user, s, session, response_format=None):
    """POST one image, or the frames of one clip. `image_b64` is one base64 string or a list of them (a clip:
    one image part per frame, in time order). `response_format` (the image check only): the form the answer must have.
    Returns (reply text, finish_reason)."""
    frames = [image_b64] if isinstance(image_b64, str) else list(image_b64)
    msgs = []
    if system.strip():
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": [
        {"type": "text", "text": user or ("Describe this video clip." if len(frames) > 1 else "Describe this image.")},
        *({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}} for b64 in frames),
    ]})
    if not s["api_key"].isascii():  # it can't go into a request, and the error for that doesn't name the key
        raise RuntimeError("The API key in Settings ▸ Backend has a character no key has, such as … or •. It may be "
                           "the shortened key a web page shows: paste the whole key.")
    headers = {"Authorization": "Bearer " + s["api_key"]} if s["api_key"] else {}
    body = {"model": ep["model"], "messages": msgs, "temperature": float(s["temperature"]), "stream": False}
    budget = int(s["thinking_budget"])
    if s["disable_thinking"]:
        body["max_tokens"] = int(s["max_tokens"])
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif budget >= 0:
        body["max_tokens"] = int(s["max_tokens"]) + budget  # leave room for the answer after the thinking
    # else unlimited thinking: no cap at all, or the thinking would use up 'Max new tokens' by itself
    # (the context size still bounds the reply)
    if response_format is not None:
        body["response_format"] = response_format
    r = session.post(ep["url"] + "/chat/completions", json=body, headers=headers, timeout=REQUEST_TIMEOUT)
    if r.status_code != 200:
        if len(frames) > 1 and r.status_code in (400, 413, 415, 422, 500, 501) and _IMAGE_WORDS.search(r.text or ""):
            raise MultiImageRefused(r.status_code, f"the server refused {len(frames)} frames in one request; try "
                                    f"Frames per clip = 1 or a model that reads several images ({r.text[:300]})")
        raise HTTPStatusError(r.status_code, r.text[:300], r.headers.get("Retry-After"))
    content, finish = _read_reply(r)
    if not content.strip() and finish == "length":
        raise OutOfTokens()
    return content, finish


def request_with_retry(ep, image_b64, system, user, s, session, wait=time.sleep, **extra):
    """request_caption, retried with backoff on errors is_retryable() accepts. `extra` goes to request_caption.

    `wait(seconds)` does the pause and returns True to give up (e.g. threading.Event.wait
    for a cancel flag)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return request_caption(ep, image_b64, system, user, s, session, **extra)
        except Exception as e:  # noqa: BLE001
            if not is_retryable(e):
                raise
            if attempt == MAX_ATTEMPTS:
                kind = EndpointDown if isinstance(e, requests.ConnectionError) else RuntimeError
                raise kind(f"{ep['name']}: {e} (gave up after {MAX_ATTEMPTS} attempts)") from e
            if wait(retry_delay(attempt, getattr(e, "retry_after", None))):
                raise Stopped(f"{ep['name']}: {e} (stopped)") from e


class CaptionEngine(QObject):
    started = Signal(str)          # path: its request is on its way to a server
    requeued = Signal(str)         # path: handed back to the queue (its server stopped responding)
    captioned = Signal(str, str)   # path, caption (never from a check)
    checked = Signal(str, str, object)  # path, the caption text that was checked, vision_check.Finding or None
    failed = Signal(str, str)      # path, error
    warning = Signal(str, str)     # path ("" = about the whole job), message; not a failure
    progress = Signal(int, int)    # done, total
    finished = Signal()

    def __init__(self):
        super().__init__()
        self._q = queue.Queue()
        self._cancel = threading.Event()
        self._threads = []
        self._lock = threading.Lock()
        self._done, self._skipped = 0, 0
        self._total = 0
        self._running = 0
        self._names = set()   # every endpoint of the job
        self._down = set()    # endpoints that stopped responding
        self._dropped = set()  # paths taken off the list during the job: not worth the GPU time
        self._waste = 0       # how many of those are still in the queue
        self._held = 0        # images workers took off the queue and are not done with (current and prefetched)
        self._in_flight = 0   # requests sent and not answered yet (Stop can't call one back)
        self._plain = set()   # a check: endpoints that refuse or ignore the answer format
        self.checking = False  # the current (or last) job is a check, not captioning
        self.active = False
        self.stop_reason = ""  # set when the engine stopped the job itself (no server responding)

    def start(self, paths, endpoints, system, user, s):
        """Caption `paths`. `s` may carry "second" for a run with two prompts (see check_second)."""
        if self.active:
            return
        self.stop_reason = ""
        if not endpoints:
            return
        if s.get("second") is not None:
            s = dict(s, second=check_second(s["second"]))
        self.checking = False
        self._begin(paths, endpoints, s, partial(self._caption_image, system, user))

    def start_check(self, captions, endpoints, s):
        """Check captions against their images. `captions`: [(path, caption text)]; `s`: the settings a caption job
        would get. Every result comes by `checked`, an image that failed by `failed`; `captioned` is never emitted.
        Queue, retries, dead servers, Stop, drop() and progress are those of a caption job."""
        if self.active:
            return
        self.stop_reason = ""
        if not endpoints:
            return
        captions = dict(captions)
        self.checking, self._plain = True, set()
        self._begin(list(captions), endpoints, vision_check.settings(s), partial(self._check_image, captions))

    def _begin(self, paths, endpoints, s, work):
        """Start the workers. `work(ep, b64, path, s, session)` asks about one image and reports the result."""
        self._cancel.clear()
        self._q = queue.Queue()
        for p in paths:
            self._q.put(p)
        self._done, self._total, self._skipped = 0, len(paths), 0
        self._names, self._down, self._dropped = {ep["name"] for ep in endpoints}, set(), set()
        self._held = self._waste = 0
        self.active = True
        self.progress.emit(0, self._total)
        self._threads = []
        self._running = sum(ep["slots"] for ep in endpoints)
        for ep in endpoints:
            for _ in range(ep["slots"]):
                t = threading.Thread(target=self._worker, args=(ep, dict(s), work), daemon=True)
                self._threads.append(t)
                t.start()

    def cancel(self):
        self._cancel.set()
        video.kill_all("frames")  # an ffmpeg run cutting a clip's frames would otherwise finish first

    @property
    def stopping(self):
        """True while a stopped job still waits for its workers to finish."""
        return self.active and self._cancel.is_set()

    @property
    def in_flight(self):
        """How many requests are waiting for a server's answer. Stop only keeps new ones from going
        out: closing a connection from another thread does not wake a read that is waiting on Windows
        (measured with a server that never answers), so the job ends when the servers answer or the
        read timeout runs out."""
        return self._in_flight

    def drop(self, paths):
        """Skip `paths` if they are still waiting (they were removed from the list); requests already
        on their way finish, and the window ignores their results."""
        with self._lock:
            new = set(paths) - self._dropped
            self._waste += sum(p in new for p in self._q.queue)
            self._dropped |= new

    def is_dropped(self, path):
        """True when `path` was removed from the list during this job (its result is unwanted, even if
        the image was added again since)."""
        return path in self._dropped

    def skips(self):
        """(images counted as done that were skipped because they were removed, removed ones still waiting): the
        window's time left counts neither."""
        with self._lock:
            return self._skipped, self._waste

    def _take(self, pool, max_side, s=None):
        """Next queued path and a future encoding it (a base64 string, or for a clip a list of them), or None
        when done/cancelled."""
        while not self._cancel.is_set():
            with self._lock:  # taking and counting are one step: a waiting worker must not see neither
                try:
                    path = self._q.get_nowait()
                except queue.Empty:
                    return None
                dropped = path in self._dropped
                if dropped:
                    self._done += 1
                    self._skipped += 1
                    self._waste -= 1
                    done = self._done
                else:
                    self._held += 1
            if not dropped:
                why = second_refusal(path, s) if s is not None and s.get("second") else ""
                if why:  # nothing is encoded or sent for it
                    return path, pool.submit(self._refuse, why)
                if s is not None and video.is_video(path):
                    return path, pool.submit(encode_clip, path, s, self._cancel)
                return path, pool.submit(encode_image, path, max_side)
            self.progress.emit(done, self._total)
        return None

    @staticmethod
    def _refuse(why):
        raise RuntimeError(why)

    def _worker(self, ep, s, work):
        session = local_session(ep["url"])
        max_side = int(s["max_image_side"])
        last = False
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                while True:
                    if self._run(pool, ep, s, work, session, max_side):
                        return  # retired: _retire() already took this worker off the running count
                    with self._lock:
                        # a retiring worker can hand images back after this one found the queue empty;
                        # hand-backs happen under this lock, so looking again here can't miss one
                        empty = self._q.empty()
                        # a server known to be down gets no more images while others can take them
                        down = ep["name"] in self._down and self._running > 1
                        if self._cancel.is_set() or down or (empty and not self._held):
                            self._running -= 1
                            last = self._running == 0
                            break
                    if empty:  # an image another worker holds may come back (its server fails): stay for it
                        self._cancel.wait(0.05)
        finally:
            session.close()
            if last:  # last worker out reports completion
                self.active = False
                self.finished.emit()

    def _ask(self, ep, b64, path, system, user, s, session, **fill):
        """One request about `path`: (reply, finish_reason, the image's settings). `fill` goes to fill_for_image."""
        sys_p, user_p, s_p = fill_for_image(path, system, user, s, **fill)
        return *self._send(ep, b64, sys_p, user_p, s_p, session), s_p

    def _send(self, ep, b64, system, user, s, session, **extra):
        """One request with its retries, counted as in flight until it is answered: (reply, finish_reason)."""
        with self._lock:
            self._in_flight += 1
        try:
            got = request_with_retry(ep, b64, system, user, s, session, wait=self._cancel.wait, **extra)
            with self._lock:
                self._down.discard(ep["name"])  # it answers again (another of its workers had given up)
            return got
        finally:
            with self._lock:
                self._in_flight -= 1

    def _ask_twice(self, ep, b64, path, system, user, s, session):
        """The caption of `path` from two prompts, and whether a reply was cut off. All or nothing: any error, a
        stop between the two or a dead server leaves the image without a caption, never with the first reply alone."""
        second, join = s["second"], s["second"]["mode"] == "join"

        def reply(system, user, **fill):
            raw, finish, s_p = self._ask(ep, b64, path, system, user, s, session, **fill)
            text = clean_reply(raw, s_p)
            if join and not text.strip(" ,;:"):  # nothing left of it once joined
                raise RuntimeError("Model returned an empty caption")
            if join and check.unusable(text):
                raise RuntimeError(check.unusable(text))
            return text, finish == "length", s_p

        with _named("First"):
            one, cut_one, s_p = reply(system, user)
        if self._cancel.is_set():
            raise Stopped("stopped between the two prompts")
        with _named("Second"):  # a folder's own prompt stands in for the first one only
            two, cut_two, _ = reply(second["system"], second["user"], folder_prompts=False, previous=one)
        if join:
            two = join_replies(two, one) if second["order"] == "second" else join_replies(one, two)
        return f"{s_p['prefix']}{two}{s_p['suffix']}", cut_one or cut_two

    def _caption_image(self, system, user, ep, b64, path, s, session):
        """The work of a caption job: the only place that emits `captioned`."""
        if s.get("second"):
            text, cut = self._ask_twice(ep, b64, path, system, user, s, session)
        else:
            raw, finish, s_p = self._ask(ep, b64, path, system, user, s, session)
            text, cut = clean_caption(raw, s_p), finish == "length"
        self.captioned.emit(path, text)
        if cut:
            self.warning.emit(path, CUT_OFF)

    def _check_image(self, captions, ep, b64, path, s, session):
        """The work of a check (start_check)."""
        self.checked.emit(path, captions[path], self._find(ep, b64, path, captions[path], s, session))

    def _find(self, ep, b64, path, caption, s, session):
        """The Finding for `path` and its `caption`, or None when the model gave no answer that can be read."""
        if not caption.strip():
            raise RuntimeError("There is no caption to check")
        s = fill_for_image(path, "", "", s)[2]  # the folder's own prefix, suffix and trigger word, filled in
        ignore = [s.get(k, "") for k in ("trigger", "prefix", "suffix")]
        system, user = vision_check.messages(caption, ignore, video.is_video(path))
        try:
            if ep["name"] not in self._plain:
                try:
                    raw, finish = self._send(ep, b64, system, user, s, session,
                                             response_format=vision_check.RESPONSE_FORMAT)
                    if finish == "length":
                        return None
                    if vision_check.read(raw) is not None:
                        return vision_check.parse(raw, caption)
                except HTTPStatusError as e:
                    if not vision_check.format_refused(e.status, str(e)):
                        raise
                # refused, or answered in another form: this server is asked without it for the rest of the job
                with self._lock:
                    self._plain.add(ep["name"])
                if self._cancel.is_set():
                    raise Stopped("stopped before the caption was asked about again")
            raw, finish = self._send(ep, b64, system, user, s, session)
        except OutOfTokens:
            return None
        return None if finish == "length" else vision_check.parse(raw, caption)

    def _run(self, pool, ep, s, work, session, max_side):
        """Do `work` for queued images until the queue is empty or the job stops. Returns True when this
        worker retired because its endpoint is down and its images went back in the queue."""
        nxt = self._take(pool, max_side, s)
        while nxt is not None and not self._cancel.is_set():
            path, fut = nxt
            nxt = self._take(pool, max_side, s)  # encode the next image while this one is in flight
            try:
                b64 = fut.result()
                if isinstance(b64, list) and self._cancel.is_set():
                    raise video.Cancelled()  # Stop came while the last frame was being cut: nothing is sent
                self.started.emit(path)
                work(ep, b64, path, s, session)
            except (Stopped, video.Cancelled):
                pass  # stopped while waiting to retry (or between two prompts): back to idle, it didn't fail
            except EndpointDown as e:
                if self._endpoint_down(ep, e, path, nxt):
                    return True
            except Exception as e:  # noqa: BLE001
                self.failed.emit(path, str(e))
            with self._lock:
                self._held -= 1
                self._done += 1
                done = self._done
            self.progress.emit(done, self._total)
        if nxt is not None:  # cancelled with one encoded ahead: don't wait on it
            nxt[1].cancel()
            with self._lock:
                self._held -= 1
        return False

    def _endpoint_down(self, ep, err, path, nxt):
        """Decide what a dead endpoint means for the job. Returns True when this worker retires."""
        if self._cancel.is_set():
            return False  # the user stopped the job (and maybe the servers): not a failure
        with self._lock:
            self._down.add(ep["name"])
            all_down = self._down >= self._names
        if all_down:
            # nothing can caption the rest; stop now instead of failing every image after its retries
            what = "the check" if self.checking else "captioning"
            self.stop_reason = f"No server is responding, so {what} stopped.\n\nLast error: {err}"
            self._cancel.set()
            return False
        held = [path] + ([nxt[0]] if nxt is not None else [])
        # before the hand-back: once it is back in the queue another worker can report it started, and
        # a later "requeued" would arrive after that (the prefetched one never showed as started)
        self.requeued.emit(path)
        if self._retire(held):
            if nxt is not None:
                nxt[1].cancel()
            self.warning.emit("", f"{ep['name']} stopped responding; the other server(s) take over its images. ({err})")
            return True
        if self._cancel.is_set():
            # the last other server went down too and stopped the job meanwhile (it left, so the
            # hand-back above found nobody): the image stays uncaptioned, like the others
            return False
        # no other worker is left to hand this image to (they stay while this one holds an image, so this
        # is only for one that ended by an error of its own)
        self.failed.emit(path, str(err))
        return False

    def _retire(self, paths):
        """Put `paths` back in the queue and leave, if another worker is still running to take them."""
        with self._lock:
            if self._running <= 1:
                return False
            for p in paths:
                self._q.put(p)
                self._waste += p in self._dropped
            self._held -= len(paths)
            self._running -= 1
            return True
