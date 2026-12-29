"""Caption on vast.ai: models, offers, the instance's onstart script, the API, ssh/scp and the run state file.

No Qt here. The patterns come from the suite's live-tested vast.ai code: rulz-model-merger engine/mqo/remote/vast.py
(offer query and its local re-check, onstart packing, create with an unclear answer looked up by label, ssh options),
its reaper.py (destroy with confirmation), rulz-llm-suite src/main/remote/scripts.ts (llama.cpp release install,
CONTAINER_* lookup) and rulz-music-trainer's rulz_agent.py (an instance stopping itself with CONTAINER_API_KEY).
"""
import base64
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path

from . import config, filelock, vast_ignore, winjob
from .lazy_requests import requests

BASE = "https://console.vast.ai/api/v0/"
# vast.ai's own base image (it has python3), as rulz-llm-suite uses it. llama.cpp comes from a pinned release.
IMAGE = "vastai/base-image:@vastai-automatic-tag"
LLAMA_TAG = "b12407"  # the build rulz-llm-suite's tests use; run live with the 16 GB model only (README, vast.ai)
LLAMA_CUDA = "12.8"   # the release packages are built for CUDA 12.8: offers need cuda_max_good >= 12.8
REMOTE = "/root/cap"
ONSTART_LIMIT = 4000  # vast.ai limits onstart to 4048 characters
IDLE_MINUTES = 30     # the instance stops itself this long after the last contact, once captioning is over
RECOVERY_HOURS = 2    # after a restart the instance gets this long from boot (then stops itself again)
LABEL_PREFIX = "rulz-cap-"
MAX_INET_PER_GB = 0.02  # $ per GB of traffic, billed apart from $/h (100 GB of model is $2 at this price)
MIN_RELIABILITY = 0.95
MIN_INET_DOWN = 500     # Mbps: tens of GB of model come down first
MAX_GPUS = 4
DISK_EXTRA_GB = 20
MAX_OUTPUT = 8_000_000  # bytes this PC reads back from one ssh command (a poll asks for at most 4 MB of results)
UPLOAD_MB_PER_IMAGE = 0.4  # a 1024 px JPEG at quality 92 (an estimate for the disk size before encoding)
PORT = 18471  # llama-server on the instance, 127.0.0.1 only; vast.ai's base image keeps 8080 and others for itself
EXCLUDED_COUNTRIES = ("CN",)  # Hugging Face is blocked there
CREATE_NO_WINDOW = 0x08000000

GB = 1e9


def hf_url(repo, path):
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def _m(key, level, repo, file, mmproj, size, mmproj_size, kv_mb, sec):
    return {"key": key, "level": level, "label": f"Recommended for {level} GB: {file}", "repo": repo, "file": file,
            "mmproj": mmproj, "size": size, "mmproj_size": mmproj_size, "kv_mb": kv_mb, "sec_per_image": sec,
            "slots": 4 if level <= 48 else 2}


_Q9 = "llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF"
_Q27 = "mradermacher/Huihui-Qwen3.6-27B-abliterated-GGUF"
_Q122 = "llmfan46/Qwen3.5-122B-A10B-Uncensored-Heretic-Native-MTP-Preserved-GGUF"
_N122 = "Qwen3.5-122B-A10B-Uncensored-Heretic-Native-MTP-Preserved"
_MM27 = "Huihui-Qwen3.6-27B-abliterated.mmproj-f16.gguf"
_MM122 = f"mmproj/{_N122}-mmproj-BF16.gguf"
# kv_mb: KV cache per token of context (MB), an estimate on the high side for these hybrid-attention models.
# sec: seconds per image with the default number of parallel requests (a rough planning number).
MODELS = [
    _m("9b-q8", 16, _Q9, "Qwen3.5-9B-Ultra-Uncensored-Heretic-Q8_0.gguf", "Qwen3.5-9B-mmproj-BF16.gguf",
       9_527_501_344, 921_704_896, 0.06, 1.0),
    _m("27b-q4", 24, _Q27, "Huihui-Qwen3.6-27B-abliterated.Q4_K_M.gguf", _MM27, 16_547_399_808, 927_607_424, 0.1, 2.5),
    _m("27b-q6", 32, _Q27, "Huihui-Qwen3.6-27B-abliterated.Q6_K.gguf", _MM27, 22_082_529_408, 927_607_424, 0.1, 2.5),
    _m("27b-q8", 48, _Q27, "Huihui-Qwen3.6-27B-abliterated.Q8_0.gguf", _MM27, 28_595_763_328, 927_607_424, 0.1, 2.5),
    _m("122b-q3s", 72, _Q122, f"{_N122}-Q3_K_S.gguf", _MM122, 60_034_785_216, 912_263_328, 0.08, 2.0),
    _m("122b-q3l", 80, _Q122, f"{_N122}-Q3_K_L.gguf", _MM122, 70_000_451_520, 912_263_328, 0.08, 2.0),
    _m("122b-q4", 96, _Q122, f"{_N122}-Q4_K_M.gguf", _MM122, 85_282_201_280, 912_263_328, 0.08, 2.0),
]
CUSTOM_KV_MB = 0.25   # an unknown model: as if every layer had full attention
CUSTOM_SEC = 3.0


def model_by_key(key):
    return next((m for m in MODELS if m["key"] == key), None)


def custom_model(repo, file, mmproj, size, mmproj_size):
    m = _m("custom", 0, repo.strip(), file.strip(), mmproj.strip(), int(size), int(mmproj_size), CUSTOM_KV_MB,
           CUSTOM_SEC)
    m["label"] = f"Custom: {repo}/{file}"
    m["slots"] = 2
    return m


_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")


def valid_repo_path(repo, path):
    """A Hugging Face repo id (owner/name) and a file path in it, with no characters a URL or shell would read."""
    parts = repo.split("/")
    return (len(parts) == 2 and all(_SEGMENT.fullmatch(p) for p in parts)
            and bool(path) and all(_SEGMENT.fullmatch(p) and p not in (".", "..") for p in path.split("/")))


# --------------------------------------------------------------------------- VRAM fit, per GPU
# llama.cpp's --split-mode layer gives each GPU whole layers (an even share by default, as the cards are alike),
# and the vision projector (mmproj), the KV cache and the compute buffers sit on GPU 0. So the fit is checked per
# GPU, not on the total:
#   every GPU:  model bytes / n x SPLIT_SLACK (whole layers do not split evenly; 1.0 on one GPU) + PER_GPU_GB
#   GPU 0 also: mmproj bytes + KV (slots x ctx x kv_mb) + slots x SLOT_STATE_GB + GPU0_COMPUTE_GB
# and the need must be within USABLE of the GPU's reported gpu_ram (MB, counted as GB = 1000 MB, as vast.ai's
# "24 GB" card reports 24564 MB). With the defaults this keeps 85.3 GB on one 96 GB card (89.8 of 94.9 usable) and
# excludes 60 GB on 3x24 GB (GPU 0 needs 25.7 of 23.8 usable), which is too tight to run without offloading.
PER_GPU_GB = 0.8        # CUDA context and cuBLAS workspace on each card
GPU0_COMPUTE_GB = 2.0   # llama.cpp compute buffer plus the vision encoder's on GPU 0
SLOT_STATE_GB = 0.05    # recurrent state per parallel request (the linear-attention layers of Qwen3.5/3.6)
SPLIT_SLACK = 1.06
USABLE = 0.97


def need_per_gpu(model, n_gpus, ctx, slots):
    """(GPU 0 need, need on each other GPU) in GB."""
    n = max(1, int(n_gpus))
    share = model["size"] / GB / n * (SPLIT_SLACK if n > 1 else 1.0) + PER_GPU_GB
    kv = int(slots) * int(ctx) * model["kv_mb"] / 1000
    gpu0 = share + model["mmproj_size"] / GB + kv + int(slots) * SLOT_STATE_GB + GPU0_COMPUTE_GB
    return gpu0, share


def fits(model, n_gpus, gpu_ram_mb, ctx, slots):
    gpu0, _ = need_per_gpu(model, n_gpus, ctx, slots)  # GPU 0 always needs the most
    return gpu0 <= float(gpu_ram_mb) / 1000 * USABLE


def upload_gb(n_images, max_side=1024):
    """The images' upload size, estimated (it grows with the pixel count of 'Max image side')."""
    return n_images * UPLOAD_MB_PER_IMAGE * max(0.25, (int(max_side) / 1024) ** 2) / 1000


def disk_gb(model, n_images, max_side=1024):
    upload = upload_gb(n_images, max_side)
    return int(math.ceil((model["size"] + model["mmproj_size"]) / GB + 2 * upload + DISK_EXTRA_GB))


# --------------------------------------------------------------------------- key
def _key_files():
    homes = [Path.home()]
    files = []
    for h in homes:
        files += [h / ".config" / "vastai" / "vast_api_key", h / ".vast_api_key"]
    if xdg := os.environ.get("XDG_CONFIG_HOME"):
        files.insert(0, Path(xdg) / "vastai" / "vast_api_key")
    return files


def api_key(s):
    """(key, where it came from): Settings, else VAST_API_KEY, else the file `vastai set api-key` saved."""
    if k := str(s.get("vast_api_key") or "").strip():
        return k, "saved in this app"
    if k := os.environ.get("VAST_API_KEY", "").strip():
        return k, "VAST_API_KEY environment variable"
    for f in _key_files():
        try:
            raw = f.read_bytes()
            # a file made with PowerShell's > is UTF-16, one from Notepad may start with a byte order mark
            k = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig").strip()
        except (OSError, ValueError):
            continue
        if k:
            return k, f"vastai CLI ({f})"
    return "", ""


# --------------------------------------------------------------------------- API
class UnclearCreate(RuntimeError):
    """vast.ai's answer to the rental was unclear and no instance could be confirmed gone: one may exist."""


NO_RETRY = (401, 403)  # the key is wrong, expired or not allowed: the same call will not work a minute later


class VastError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class VastApi:
    """The account API. The key goes in a header only; no message carries it."""

    def __init__(self, key, http=None, sleep=time.sleep):
        self.key, self.http, self.sleep = key, http, sleep  # http None: requests.request, looked up when it is called

    def call(self, method, path, timeout=30, **kw):
        status = None
        try:
            r = (self.http or requests.request)(method, BASE + path, headers={"Authorization": "Bearer " + self.key}, timeout=timeout, **kw)
            status = r.status_code
            if status >= 400:
                raise VastError(f"vast.ai answered HTTP {status} to {method} {path}", status)
            return r.json() if (r.content or b"").strip() else {}
        except VastError:
            raise
        except Exception as e:  # noqa: BLE001
            raise VastError(f"vast.ai request failed: {method} {path} ({type(e).__name__})", status) from None

    def offers(self, query):
        data = self.call("POST", "bundles/", json=query)
        return data.get("offers", []) if isinstance(data, dict) else []

    def instance(self, ident):
        """The instance's fields, or None when vast.ai no longer has it."""
        try:
            data = self.call("GET", f"instances/{int(ident)}/")
        except VastError as e:
            if e.status == 404:
                return None
            raise
        info = data.get("instances", data.get("instance", data)) if isinstance(data, dict) else None
        if isinstance(info, list):
            info = info[0] if info else None
        if "instances" in (data if isinstance(data, dict) else {}) and not info:
            return None
        return info if isinstance(info, dict) else None

    def find_by_label(self, label):
        """Ids of instances with this label, or None when the list could not be read."""
        try:
            data = self.call("GET", "instances/")
        except VastError:
            return None
        items = data.get("instances", []) if isinstance(data, dict) else []
        if isinstance(items, dict):
            items = [items]
        return [i["id"] for i in items if isinstance(i, dict) and i.get("label") == label and "id" in i]

    def create(self, offer_id, payload, label):
        """PUT the rental. Returns the instance id. An unclear answer is resolved by looking the label up and
        destroying what carries it (then it raises): nothing may be left billing that the app does not know of."""
        try:
            data = self.call("PUT", f"asks/{int(offer_id)}/", timeout=90, json=payload)
        except VastError as e:
            # a definite refusal: nothing was rented. A 408 or a timeout is not: the rental may exist
            if e.status is not None and 400 <= e.status < 500 and e.status != 408:
                raise RuntimeError(f"vast.ai refused the rental (HTTP {e.status}); the offer may be gone.") from None
        else:
            if isinstance(data, dict) and data.get("success") is False:
                raise RuntimeError("vast.ai refused the rental: " + str(data.get("msg") or data.get("error") or "")[:200])
            contract = data.get("new_contract") if isinstance(data, dict) else None
            if isinstance(contract, str) and contract.isdecimal():
                contract = int(contract)
            if isinstance(contract, int) and not isinstance(contract, bool) and contract > 0:
                return contract
        listed = False
        for _ in range(6):
            found = self.find_by_label(label)
            listed = listed or found is not None
            if found:
                # destroyed what is visible now, but a late rental could still appear: the run stays unresolved
                gone = [i for i in found if self.destroy(i)]
                raise UnclearCreate(f"vast.ai's answer to the rental was unclear; destroyed instance(s) {gone} "
                                    f"labelled {label}" + ("" if len(gone) == len(found) else
                                                           f"; destroy {sorted(set(found) - set(gone))} on vast.ai now"))
            self.sleep(5)
        raise UnclearCreate("vast.ai's answer to the rental was unclear and " + (
            f"no instance labelled {label} was found" if listed else
            f"its list of instances could not be read (no internet, or a wrong key?), so instance {label} may exist")
            + "; check the vast.ai console and destroy it if it is there")

    def _gone(self, ident):
        try:
            info = self.instance(ident)
        except VastError:
            return False
        return info is None or str(info.get("actual_status") or "") in ("destroying", "destroyed")

    def destroy(self, ident, attempts=6, confirms=3):
        """DELETE with backoff, confirmed with GET (as the Merger's reaper). True when it is gone."""
        wait = 2.0
        for attempt in range(attempts):
            try:
                self.call("DELETE", f"instances/{int(ident)}/")
                for _ in range(confirms):
                    if self._gone(ident):
                        return True
                    self.sleep(2)
            except VastError as e:
                if e.status == 404:
                    return True
                if e.status in NO_RETRY:  # a bad or expired key: retrying only delays the warning
                    return False
            if attempt + 1 < attempts:
                self.sleep(wait)
                wait = min(wait * 2, 60)
        return False

    def set_state(self, ident, state, attempts=4, confirms=5):
        """PUT {"state": "stopped"|"running"} and confirm it with GET. True when vast.ai shows it."""
        for attempt in range(attempts):
            try:
                data = self.call("PUT", f"instances/{int(ident)}/", json={"state": state})
                if isinstance(data, dict) and data.get("success") is False:
                    raise VastError("refused")
                for _ in range(confirms):
                    info = self.instance(ident)
                    if info is None:
                        return state == "stopped"  # gone: nothing bills
                    if str(info.get("intended_status") or "") == state or (
                            state == "stopped" and str(info.get("actual_status") or "") in ("exited", "stopped")):
                        return True
                    self.sleep(3)
            except VastError as e:
                if e.status in NO_RETRY:
                    return False
            if attempt + 1 < attempts:
                self.sleep(5)
        return False

    def stop(self, ident):
        return self.set_state(ident, "stopped")

    def start(self, ident):
        return self.set_state(ident, "running")


def hf_size(repo, path, token="", http=None):
    """The file's size in bytes from a HEAD of its resolve URL (x-linked-size, else Content-Length)."""
    if not valid_repo_path(repo, path):
        raise ValueError(f"Not a valid Hugging Face repo and file: {repo} / {path}")
    headers = {"Authorization": "Bearer " + token} if token else {}
    url = hf_url(repo, path)
    try:
        http = http or requests.request
        r = http("HEAD", url, headers=headers, allow_redirects=False, timeout=30)
        size = r.headers.get("x-linked-size") or r.headers.get("X-Linked-Size")
        if not size and 300 <= r.status_code < 400:
            r = http("HEAD", url, headers=headers, allow_redirects=True, timeout=30)
            size = r.headers.get("Content-Length")
        elif not size and r.status_code == 200:
            size = r.headers.get("Content-Length")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not reach Hugging Face for {path} ({type(e).__name__})") from None
    if r.status_code in (401, 403):
        raise RuntimeError(f"{repo}/{path} needs a Hugging Face token (HTTP {r.status_code})")
    if r.status_code == 404 or r.status_code >= 400:
        raise RuntimeError(f"{repo}/{path} was not found on Hugging Face (HTTP {r.status_code})")
    try:
        n = int(size)
    except (TypeError, ValueError):
        raise RuntimeError(f"Hugging Face did not say how big {path} is") from None
    if n <= 0:
        raise RuntimeError(f"Hugging Face says {path} is empty")
    return n


# --------------------------------------------------------------------------- offers
def offer_query(model, ctx, slots, n_images, max_dph=None, max_side=1024):
    """The bundles/ query: a coarse filter (vast.ai's operators are not all trusted); offer_ok() decides."""
    disk = disk_gb(model, n_images, max_side)
    # the smallest card that could hold the model with 4 GPUs: fewer results to read
    floor = need_per_gpu(model, MAX_GPUS, ctx, slots)[0] / USABLE * 1000
    q = {"type": "ondemand", "limit": 1000, "order": [["dph_total", "asc"]],
         "num_gpus": {"lte": MAX_GPUS}, "gpu_ram": {"gte": floor},
         "inet_down_cost": {"lte": MAX_INET_PER_GB}, "inet_up_cost": {"lte": MAX_INET_PER_GB},
         "inet_down": {"gte": MIN_INET_DOWN}, "disk_space": {"gte": disk}, "allocated_storage": disk,
         "cuda_max_good": {"gte": float(LLAMA_CUDA)}, "reliability": {"gte": MIN_RELIABILITY},
         "cpu_arch": {"eq": "amd64"},  # the llama.cpp packages are x64 builds: arm64 hosts (GH200) can't run them
         "verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False},
         "geolocation": {"notin": list(EXCLUDED_COUNTRIES)}}
    if max_dph is not None:
        q["dph_total"] = {"lte": float(max_dph)}
    return q


def country(o):
    return str(o.get("geolocation") or "").split(",")[-1].strip().upper()


def reliability(o):
    """reliability2 when vast.ai reports it, else reliability."""
    return o["reliability2"] if o.get("reliability2") is not None else o["reliability"]


def offer_ok(o, model, ctx, slots, n_images, max_dph=None, max_side=1024):
    """Every field of the query checked again here, plus the per-GPU fit."""
    try:
        rel = reliability(o)
        price = float(o["dph_total"])
        n = int(o["num_gpus"])
        return (1 <= n <= MAX_GPUS and all(math.isfinite(float(o[k])) for k in (
                    "gpu_ram", "inet_down_cost", "inet_up_cost", "inet_down", "disk_space", "cuda_max_good"))
                and fits(model, n, float(o["gpu_ram"]), ctx, slots)
                and float(o["inet_down_cost"]) <= MAX_INET_PER_GB and float(o["inet_up_cost"]) <= MAX_INET_PER_GB
                and float(o["inet_down"]) >= MIN_INET_DOWN
                and float(o["disk_space"]) >= disk_gb(model, n_images, max_side)
                and float(o["cuda_max_good"]) >= float(LLAMA_CUDA)
                and str(o.get("cpu_arch") or "amd64").lower() == "amd64"
                and float(rel) >= MIN_RELIABILITY
                and (o.get("verified") is True or o.get("verification") == "verified")
                and o["rentable"] is True
                and not o.get("rented", False) and not o.get("is_bid", False)
                and country(o) not in EXCLUDED_COUNTRIES and country(o) != ""
                and math.isfinite(price) and price > 0
                and (max_dph is None or price <= float(max_dph)))
    except (KeyError, TypeError, ValueError):
        return False


def estimate(o, model, n_images, slots, max_side=1024):
    """(hours, dollars): a rough planning estimate, shown as such. Setup = llama.cpp + model download at about
    60% of the offer's download speed, plus loading the model; then the images."""
    down = max(1.0, min(float(o.get("inet_down") or MIN_INET_DOWN), 2000.0) * 0.6)  # Mbps really reached
    dl_gb = (model["size"] + model["mmproj_size"]) / GB + 1.0
    setup_s = dl_gb * 8000 / down + 180 + model["size"] / GB / 1.0  # download, install, load at ~1 GB/s
    per = model["sec_per_image"] * (model["slots"] / max(1, int(slots)))
    hours = (setup_s + n_images * per) / 3600
    traffic = (dl_gb + upload_gb(n_images, max_side)) * float(o.get("inet_down_cost") or 0)
    return hours, hours * float(o["dph_total"]) + traffic


def offer_row(o, model, n_images, slots, max_side=1024):
    n = int(o["num_gpus"])
    hours, cost = estimate(o, model, n_images, slots, max_side)
    rel = reliability(o)
    return {"id": int(o["id"]), "gpu": str(o.get("gpu_name") or "?"), "n": n, "vram": float(o["gpu_ram"]) / 1000,
            "total": float(o["gpu_ram"]) * n / 1000, "dph": float(o["dph_total"]), "where": country(o),
            "reliability": float(rel), "down": float(o["inet_down"]), "hours": hours, "cost": cost,
            "inet_cost": float(o.get("inet_down_cost") or 0),
            "machine_id": vast_ignore.machine_key(o.get("machine_id")),
            "host_id": vast_ignore.machine_key(o.get("host_id"))}


OfferSearch = namedtuple("OfferSearch", "rows hidden error")


def search_offers(api, model, ctx, slots, n_images, max_dph=None, max_side=1024):
    """OfferSearch(rows, hidden, error): rows of offers that hold the whole model on GPU, cheapest first (at equal
    price one GPU before several) without machines on the shared ignored list, favorite machines first (each row has
    a "favorite" flag; the order inside each group is unchanged); `hidden` are the rows dropped for
    that, same order; `error` is the message when the ignore list could not be read (then nothing is hidden).
    Every caller goes through here, so an automatic pick can't land on an ignored machine either."""
    offers = api.offers(offer_query(model, ctx, slots, n_images, max_dph, max_side))
    ok = [o for o in offers if offer_ok(o, model, ctx, slots, n_images, max_dph, max_side)]
    rows = [offer_row(o, model, n_images, slots, max_side) for o in ok]
    rows.sort(key=lambda r: (round(r["dph"], 4), r["n"]))
    ignored, favorites, error = vast_ignore.read_all()
    kept, hidden = vast_ignore.split(rows, set(ignored), set(favorites))
    return OfferSearch(kept, hidden, error)


# --------------------------------------------------------------------------- onstart
def _lf(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def watchdog_source():
    """vast_watchdog.py made small for the onstart limit: no module docstring, comment-only lines, blank lines or
    CRs (this repo checks files out as CRLF), and one space per indentation level instead of four."""
    text = _lf(Path(__file__).with_name("vast_watchdog.py").read_text(encoding="utf-8"))
    if text.startswith('"""'):
        text = text[text.index('"""', 3) + 3:]
    out = []
    for line in text.split("\n"):
        if not line.strip() or line.strip().startswith("#"):
            continue
        body = line.lstrip(" ")
        indent = len(line) - len(body)
        out.append(" " * (indent // 4) + " " * (indent % 4) + body)
    return "\n".join(out) + "\n"


def runner_source():
    return _lf(Path(__file__).with_name("vast_runner.py").read_text(encoding="utf-8"))


# The onstart script (every boot) is only the kill switch: the watchdog, a check that the instance can stop itself
# (retried with backoff), and halt() when it can't or the watchdog does not start. The deadline is computed on the
# instance from a number of seconds, so the PC's clock does not matter. A first boot gets the hour cap; a later boot
# (a restart to download captions) RECOVERY_HOURS. A status of "done" is never overwritten.
# Everything else (llama.cpp, the model, llama-server, the runner) is setup.sh, which the app uploads over ssh once
# the watchdog runs: onstart is limited to 4000 characters.
UA = "rulz-captioner-watchdog/1"
BOOTSTRAP = r"""W=@REMOTE@;mkdir -p $W;cd $W
st(){ grep -qx done status 2>/dev/null&&return;echo "${2:-}">message;echo "$1">status; }
ev(){ local v=${!1:-};[ -n "$v" ]||v=$(sed -n "s/^\(export \)\{0,1\}$1=//p" /etc/environment 2>/dev/null|head -1|tr -d "\"'");[ -n "$v" ]||v=$(tr '\0' '\n' </proc/1/environ 2>/dev/null|sed -n "s/^$1=//p"|head -1);printf %s "$v"; }
halt(){ local i=$(ev CONTAINER_ID);i=${i#C.};case "$i" in ''|*[!0-9]*) i=$(ev VAST_CONTAINERLABEL);i=${i#C.};;esac
if command -v curl>/dev/null;then printf 'header = "Authorization: Bearer %s"\n' "$(ev CONTAINER_API_KEY)"|curl -sS -m 30 -A @UA@ --config - -X PUT -H 'Content-Type: application/json' -d '{"state":"stopped"}' -o /dev/null "https://console.vast.ai/api/v0/instances/$i/";elif [ -n "${PY:-}" ];then $PY wd.py halt;fi; }
if [ -f booted ];then R=1;D=$(( $(date +%s)+@RECOVERY_S@ ));st failed "Restarted; captioning did not resume.";else R=0;touch booted;D=$(( $(date +%s)+@CAP_S@ ));st starting "Starting";fi
PY=$(command -v python3)||{ st failed "The image has no python3.";halt;exit 1; }
cat>wd.py<<'RZW'
@WATCHDOG@RZW
ok=0;for i in 1 2 3 4 5 6;do $PY wd.py check>>wd.log 2>&1&&{ ok=1;break; };sleep $((i*10));done
[ $ok = 1 ]||{ st failed "No working kill switch (CONTAINER_ID/CONTAINER_API_KEY)";halt;D=$(( $(date +%s)+120 )); }
setsid nohup $PY wd.py run $D>>wd.log 2>&1 </dev/null & echo $!>wd.pid
sleep 3;kill -0 $(cat wd.pid) 2>/dev/null||{ st failed "The watchdog did not start";halt; }
"""

# setup.sh: uploaded and started by the app over ssh after the watchdog is confirmed running. Values are baked in by
# setup_script() (checked there); the HF token, if any, comes from the instance's environment into a curl config
# on stdin, never argv. A download that stalls (under 10 kB/s for a minute) is ended and goes on where it was: dl()
# has no --retry, because curl's own retry starts again from where that curl began.
SETUP = r"""W=@REMOTE@;cd $W||exit 1;echo $$>setup.pid
st(){ grep -qx done status 2>/dev/null&&return;echo "${2:-}">message;echo "$1">status; }
fail(){ st failed "$1";exit 1; }
ev(){ local v=${!1:-};[ -n "$v" ]||v=$(sed -n "s/^\(export \)\{0,1\}$1=//p" /etc/environment 2>/dev/null|head -1|tr -d "\"'");[ -n "$v" ]||v=$(tr '\0' '\n' </proc/1/environ 2>/dev/null|sed -n "s/^$1=//p"|head -1);printf %s "$v"; }
PY=$(command -v python3)||fail "The image has no python3."
case "$(uname -m)" in x86_64|amd64) ;; *) fail "This machine has a $(uname -m) CPU; llama.cpp is installed as an x64 build.";;esac
TAG=@TAG@
st downloading "Installing llama.cpp $TAG"
need=;command -v curl>/dev/null||need="curl ca-certificates";ldconfig -p 2>/dev/null|grep -q 'libgomp\.so\.1'||need="$need libgomp1"
if [ -n "$need" ];then export DEBIAN_FRONTEND=noninteractive;{ apt-get update -qq&&apt-get install -y $need; }>apt.log 2>&1||fail "apt-get could not install $need";fi
CT="-fsSL --connect-timeout 30 --speed-limit 10000 --speed-time 60"
G=https://github.com/ggml-org/llama.cpp/releases/download/$TAG;mkdir -p eng
for a in llama cudart-llama;do
 curl $CT --retry 5 --retry-delay 3 -o $a.tgz "$G/$a-$TAG-bin-ubuntu-cuda-@CUDA@-x64.tar.gz"&&tar -xzf $a.tgz -C eng||fail "Could not get llama.cpp $TAG ($a)"
 rm -f $a.tgz
done
S=$(find $W/eng -name llama-server -type f|head -1);[ -n "$S" ]||fail "llama-server is not in the llama.cpp package"
chmod +x $S;export LD_LIBRARY_PATH=$(find $W/eng -name '*.so*' -printf '%h\n'|sort -u|tr '\n' ':')$(dirname $S):${LD_LIBRARY_PATH:-}
$S --version>ver.log 2>&1||fail "llama-server does not start: $(tail -n 2 ver.log|tr '\n' ' ')"
HF=$(ev HF_TOKEN)
dl(){ local i n
 for i in $(seq 15);do
  st downloading "Downloading $3 (try $i)"
  if [ -n "$HF" ];then printf 'header = "Authorization: Bearer %s"\n' "$HF"|curl $CT -C - --config - -o $3 "$1"
  else curl $CT -C - -o $3 "$1";fi
  n=$(stat -c%s $3 2>/dev/null||echo 0);[ "$n" = "$2" ]&&return 0;[ "$n" -gt "$2" ]&&rm -f $3;sleep 10
 done
 fail "Could not download $3 ($2 bytes)"; }
dl '@MODEL_URL@' @MODEL_SIZE@ model.gguf
dl '@MMPROJ_URL@' @MMPROJ_SIZE@ mmproj.gguf
st loading "Loading the model"
setsid nohup $S -m model.gguf --mmproj mmproj.gguf -ngl 999 -fit off -lv 4 --cache-ram 0 -c @CTX_TOTAL@ --parallel @SLOTS@ --host 127.0.0.1 --port @PORT@ @ARGS@ >server.log 2>&1 </dev/null & echo $!>server.pid
st waiting "Waiting for the images"
while [ ! -f ready ];do sleep 5;done
st running "Captioning"
$PY runner.py>>runner.log 2>&1
grep -qxE 'done|failed' status||st failed "The runner stopped: $(tail -n 3 runner.log|tr '\n' ' ')"
"""


def bootstrap(cap_s, recovery_s=None):
    """`recovery_s`: how long a later boot runs, for a workflow's rental (jobs_rent.py). Its script also writes the
    deadline (the instance's own clock) to the file `deadline`, which the poll reads. The window's runs leave it out."""
    text = BOOTSTRAP
    if recovery_s is not None:
        text = text.replace("setsid nohup $PY wd.py run $D", "echo $D>deadline;setsid nohup $PY wd.py run $D")
    recovery = RECOVERY_HOURS * 3600 if recovery_s is None else int(recovery_s)
    return (text.replace("@REMOTE@", REMOTE).replace("@RECOVERY_S@", str(recovery))
            .replace("@CAP_S@", str(int(cap_s))).replace("@UA@", UA).replace("@WATCHDOG@", watchdog_source()))


def onstart(cap_s, recovery_s=None):
    """The onstart command: the bootstrap, gzip+base64 packed, written out and started detached."""
    packed = base64.b64encode(gzip.compress(_lf(bootstrap(cap_s, recovery_s)).encode("utf-8"), 9)).decode("ascii")
    cmd = (f"mkdir -p {REMOTE};echo {packed}|base64 -d|gunzip>{REMOTE}/boot.sh;"
           f"nohup setsid bash {REMOTE}/boot.sh>{REMOTE}/boot.out 2>&1 </dev/null &")
    if len(cmd) > ONSTART_LIMIT:
        raise ValueError(f"The onstart script is {len(cmd)} characters; vast.ai allows {ONSTART_LIMIT}.")
    return cmd


def server_args(s):
    """llama-server's thinking flags, as backend.ServerManager passes them."""
    if s["disable_thinking"]:
        return "--reasoning off"
    return f"--reasoning-budget {int(s['thinking_budget'])}"


def check_model(model):
    for path in (model["file"], model["mmproj"]):
        if not valid_repo_path(model["repo"], path):
            raise ValueError(f"Not a valid Hugging Face repo and file: {model['repo']} / {path}")


def setup_script(model, n_gpus, slots, ctx, s):
    """setup.sh with every value checked: repo paths of safe characters only, whole numbers."""
    check_model(model)
    args = server_args(s) + (" --split-mode layer" if int(n_gpus) > 1 else "")
    return _lf(SETUP.replace("@REMOTE@", REMOTE).replace("@TAG@", LLAMA_TAG).replace("@CUDA@", LLAMA_CUDA)
               .replace("@MODEL_URL@", hf_url(model["repo"], model["file"]))
               .replace("@MMPROJ_URL@", hf_url(model["repo"], model["mmproj"]))
               .replace("@MODEL_SIZE@", str(int(model["size"]))).replace("@MMPROJ_SIZE@", str(int(model["mmproj_size"])))
               .replace("@CTX_TOTAL@", str(int(ctx) * int(slots))).replace("@SLOTS@", str(int(slots)))
               .replace("@PORT@", str(PORT)).replace("@ARGS@", args))


_TOKEN_BAD = re.compile(r"[\x00-\x20\"'\\\x7f]")


def valid_token(token):
    """An HF token goes into a curl config line: no blanks, quotes, backslashes or control characters."""
    return not _TOKEN_BAD.search(token or "")


def create_payload(model, cap_s, label, disk, hf_token="", recovery_s=None):
    """The rental request. Not secret, except HF_TOKEN, which goes only into the instance's environment (when
    set). The vast.ai key is never in it. `recovery_s`: see bootstrap()."""
    check_model(model)
    if hf_token and not valid_token(hf_token):
        raise ValueError("The Hugging Face token has characters a token can't have (spaces, quotes, backslashes).")
    env = {"HF_TOKEN": hf_token} if hf_token else {}
    return {"image": IMAGE, "disk": float(disk), "runtype": "ssh", "label": label, "onstart": onstart(cap_s, recovery_s),
            "env": env}


def new_label():
    return LABEL_PREFIX + uuid.uuid4().hex[:10]


# --------------------------------------------------------------------------- ssh / scp
def ssh_opts(known_hosts):
    # Seen live: Git for Windows' ssh (an MSYS program) refused 'UserKnownHostsFile="C:\...\known_hosts"' with
    # "invalid quotes" when Python started it: Python escapes the quotes as \" and MSYS keeps the backslashes
    # unless the argument has a space. So: forward slashes (both Windows ssh programs take C:/...), and quotes only
    # when the path has a space (ssh splits an unquoted value there).
    path = str(known_hosts).replace("\\", "/") if known_hosts else os.devnull
    value = '"%s"' % path if " " in path else path
    return ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=" + value]


_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
CANCELLED_RC = 130   # Remote._run: the command was killed because the run was cancelled (124 = timed out)
CANCEL_STEP_S = 0.5


def missing_ssh():
    """What to tell the user when ssh or scp is not on this PC, or "". Asked before anything is rented."""
    gone = [n for n in ("ssh", "scp") if not shutil.which(n)]
    if not gone:
        return ""
    return (f"{' and '.join(gone)} could not be found, and the app needs both to reach a rented instance. Add "
            "Windows' OpenSSH Client (Settings > System > Optional features), then restart the app. Nothing was "
            "rented.")


class Remote:
    """ssh/scp to one instance with the user's own key (registered on their vast.ai account) and the system's
    ssh. Output is bytes; no window flashes up."""

    def __init__(self, host, port, known_hosts):
        host, port = str(host), int(port)
        if not _HOST.fullmatch(host) or host.startswith("-") or not 1 <= port <= 65535:
            raise ValueError(f"vast.ai gave an ssh address the app does not use: {host}:{port}")
        self.host, self.port, self.known_hosts = host, port, str(known_hosts)

    def _run(self, args, timeout, data=None, cancel=None):
        """Run ssh/scp. The instance is someone else's machine, so this PC caps what it reads back: more than
        MAX_OUTPUT bytes on stdout or stderr kills the command (code 125) instead of filling memory.
        `cancel`: a callable looked at every CANCEL_STEP_S; when it is true the command is killed (CANCELLED_RC)."""
        try:
            p = subprocess.Popen(args, stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
        except OSError as e:
            return 127, b"", str(e).encode()
        # scp starts an ssh of its own: killing only scp left that ssh running, holding the output pipes (the
        # readers below then waited 5 s each). A Windows job takes the whole tree down.
        job = winjob.adopt(p.pid)

        def kill():
            if job is None or not job.terminate():
                p.kill()
        bufs, over = [bytearray(), bytearray()], threading.Event()

        def drain(stream, buf):
            try:
                while chunk := stream.read(65536):
                    if len(buf) + len(chunk) > MAX_OUTPUT:
                        over.set()
                        kill()
                        return
                    buf.extend(chunk)
            except (OSError, ValueError):
                pass

        readers = [threading.Thread(target=drain, args=(s, b), daemon=True) for s, b in zip((p.stdout, p.stderr), bufs)]
        for t in readers:
            t.start()
        if data is not None:
            try:
                p.stdin.write(data)
                p.stdin.close()
            except OSError:
                pass
        end = time.monotonic() + timeout
        try:
            while True:
                try:
                    p.wait(timeout if cancel is None else max(0.0, min(CANCEL_STEP_S, end - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel():
                        kill()
                        p.wait()
                        return CANCELLED_RC, b"", b"cancelled"
                    if cancel is None or time.monotonic() >= end:
                        kill()
                        p.wait()
                        return 124, b"", b"timed out"
        finally:
            for t in readers:
                t.join(5)
            if job is not None:
                job.close()
        if over.is_set():
            return 125, b"", b"the instance sent more output than this app accepts"
        return p.returncode, bytes(bufs[0]), bytes(bufs[1])

    def ssh(self, command, timeout=60, cancel=None):
        return self._run(["ssh"] + ssh_opts(self.known_hosts) + ["-p", str(self.port), "root@" + self.host, command],
                         timeout, cancel=cancel)

    def put(self, local, remote_path, timeout=6 * 3600, cancel=None):
        return self._run(["scp"] + ssh_opts(self.known_hosts) + ["-P", str(self.port), "--", str(local),
                                                                  f"root@{self.host}:{remote_path}"], timeout,
                         cancel=cancel)


def poll_command(offset=None, folder="", timer=False):
    """One ssh round: touch the heartbeat, report status/message/progress and whether the watchdog runs, then
    (when `offset` is given) results.jsonl from byte `offset` (at most 4 MB). `folder`: a later round's own folder in
    REMOTE (its status, message, progress and results are read there). `timer`: for a workflow's rental, also the
    deadline the onstart script wrote, the instance's clock, whether setup.sh (or a later round) still runs, and whether
    the round's pictures are there."""
    if folder and not re.fullmatch(r"[a-z][a-z0-9]{0,15}", folder):
        raise ValueError(f"not a round's folder: {folder}")
    d = folder + "/" if folder else ""
    tail = f"tail -c +{int(offset) + 1} {d}results.jsonl 2>/dev/null|head -c 4000000" if offset is not None else ""
    more = ("printf '@D %s\\n' \"$(cat deadline 2>/dev/null)\";printf '@C %s\\n' \"$(date +%s)\";"
            "printf '@A %s\\n' \"$(grep -q '^State:.[^Z]' /proc/$(cat setup.pid 2>/dev/null)/status 2>/dev/null"
            "&&echo 1||echo 0)\";"
            f"printf '@U %s\\n' \"$([ -f {d}ready ]&&echo 1||echo 0)\";") if timer else ""
    return (f"cd {REMOTE} 2>/dev/null&&touch hb;printf '@S %s\\n' \"$(cat {d}status 2>/dev/null)\";"
            f"printf '@W %s\\n' \"$(kill -0 $(cat wd.pid 2>/dev/null) 2>/dev/null&&echo 1||echo 0)\";"
            f"printf '@M %s\\n' \"$(head -c 600 {d}message 2>/dev/null|tr '\\n' ' ')\";"
            f"printf '@P %s\\n' \"$(tr -d '\\n' <{d}progress.json 2>/dev/null)\";" + more +
            f"printf '@L %s\\n' \"$(stat -c%s {d}results.jsonl 2>/dev/null||echo 0)\";echo @R;" + tail)


def parse_poll(out):
    """(fields, chunk): fields has status, message, progress (dict or None), size (int), watchdog (bool); chunk
    is the bytes of results.jsonl that came after the offset. Text before the markers (a login banner) is
    ignored. What poll_command(timer=True) adds is there only when it was asked for: deadline and clock (seconds, or
    None when the instance does not say), alive and ready (bool)."""
    if out.endswith(b"\n@R"):
        out += b"\n"
    head, sep, chunk = out.partition(b"\n@R\n")
    if not sep:
        if out.startswith(b"@R\n"):
            head, chunk = b"", out[3:]
        else:
            return None, b""
    fields = {"status": "", "message": "", "progress": None, "size": 0, "watchdog": False}
    for line in head.decode("utf-8", "replace").splitlines():
        tag, _, val = line.partition(" ")
        if tag == "@S":
            fields["status"] = val.strip()
        elif tag == "@W":
            fields["watchdog"] = val.strip() == "1"
        elif tag == "@M":
            fields["message"] = val.strip()
        elif tag == "@P":
            try:
                fields["progress"] = json.loads(val) if val.strip() else None
            except (ValueError, RecursionError):
                pass
        elif tag == "@L":
            try:
                fields["size"] = int(val.strip())
            except ValueError:
                pass
        elif tag in ("@D", "@C"):
            val = val.strip()
            fields["deadline" if tag == "@D" else "clock"] = (
                int(val) if val.isascii() and val.isdigit() and len(val) <= 11 else None)
        elif tag in ("@A", "@U"):
            fields["alive" if tag == "@A" else "ready"] = val.strip() == "1"
    return fields, chunk


def complete_lines(chunk):
    """The bytes of whole lines in `chunk` (up to the last newline)."""
    return chunk[:chunk.rfind(b"\n") + 1]


def records(data):
    """The JSON records of whole lines (bad lines skipped)."""
    out = []
    for line in data.splitlines():
        try:
            rec = json.loads(line)
        except (ValueError, RecursionError):  # (nested thousands deep)
            continue
        if isinstance(rec, dict) and "id" in rec:
            out.append(rec)
    return out


# --------------------------------------------------------------------------- run state (vast_runs.json)
def runs_file():
    return config.APP_DIR / "vast_runs.json"


def run_dir(run_id):
    return config.APP_DIR / "vast_runs" / run_id


_runs_lock = threading.Lock()


@contextmanager
def _runs_file_lock(wait=3.0):
    """Holds vast_runs.lock, so two windows that save at the same moment don't drop each other's run. After `wait`
    seconds, or where no lock can be made, the save goes on without it: a record is never lost to a lock."""
    fd, end = None, time.monotonic() + wait
    while True:
        try:
            fd = filelock.take(runs_file().with_name("vast_runs.lock"))
            break
        except filelock.Held:
            if time.monotonic() > end:
                break
            time.sleep(0.02)
    try:
        yield
    finally:
        unlock_run(fd)


def _read_runs():
    """The runs in vast_runs.json. Only a missing file means none; another error (the file locked for a moment)
    raises, so a save never drops other runs. A broken file is copied aside and counts as empty."""
    path = runs_file()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except ValueError:
        try:
            shutil.copy2(path, path.with_name(f"vast_runs.bad-{time.strftime('%Y%m%d-%H%M%S')}.json"))
        except OSError:
            raise OSError(f"{path} is broken and could not be copied aside") from None
        return []
    runs = data.get("runs") if isinstance(data, dict) else None
    return [r for r in runs if isinstance(r, dict) and r.get("run_id")] if isinstance(runs, list) else []


def load_runs():
    """The runs for showing; [] when the file can't be read now."""
    try:
        return _read_runs()
    except OSError:
        return []


def save_run(run, tries=5, wait=0.3):
    """Add or replace the run (by run_id) in vast_runs.json: written to a file of its own name, then swapped in.
    Retried while the file is locked; raises OSError when that does not pass. The other runs that are over for good
    lose their image lists: nothing reads those again, and 20 runs of 5,000 images made a file of 20 MB that was
    read at every start."""
    path = runs_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _runs_lock, _runs_file_lock():
        for attempt in range(tries):
            tmp = path.with_name(f"vast_runs.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                runs = [dict(r, ids={}, manifest=[]) if r.get("state") in ("closed", "forgotten") else r
                        for r in _read_runs() if r["run_id"] != run["run_id"]] + [run]
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"runs": runs}, f, indent=1, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
                return
            except OSError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                if attempt + 1 == tries:
                    raise
                time.sleep(wait)


def forget_run(run):
    """The user checked the vast.ai console and forgets an unresolved run: it is no longer offered."""
    save_run(dict(run, state="forgotten"))


def open_runs():
    """Runs that may still have an instance billing or captions to fetch (not closed, not stopped by choice)."""
    return [r for r in load_runs() if r.get("state") not in ("closed", "kept", "forgotten")]


class RunInUse(Exception):
    """Another open window (or a second start) of this app is working on the run."""


def lock_run(run_id):
    """Hold vast_runs/<run>/run.lock while a window works on the run; the system frees it when the app ends or
    crashes. Returns what unlock_run takes; None when no lock can be made here (that must never block a recovery).
    Raises RunInUse only when it is really held."""
    try:
        path = run_dir(run_id) / "run.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    try:
        return filelock.take(path)
    except filelock.Held:
        raise RunInUse(run_id) from None


def unlock_run(fd):
    filelock.release(fd)


def run_in_use(run_id):
    """True when another window works on this run right now (ask only for a run this window isn't working on)."""
    try:
        unlock_run(lock_run(run_id))
    except RunInUse:
        return True
    return False


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def caption_fingerprint(img_path):
    """The caption file as it is now: its text's hash, or None when there is none. Raises OSError when it can't
    be read."""
    from .model import read_caption
    text, exists = read_caption(img_path)
    return text_hash(text) if exists else None
