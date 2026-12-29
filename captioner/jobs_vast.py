"""`caption` on a rented vast.ai machine (docs/workflow-steps.md in the suite repository, "On a rented machine"; the rules are
docs/job-contract.md's "Long jobs" and "Rentals"). The way to the machine and its end are jobs_rent.py's.

Everything that makes a caption file is the step's own code for this PC (jobs._Captions); only who asks the model differs.
The machine downloads llama.cpp and a model of the Captioner's own list (vast.MODELS), gets the scaled pictures and the
prompts, and captions in up to two rounds: first every picture without a caption, then once more those whose caption looks
wrong. Its answers are written into the rental's folder on this PC before they are used, so a Resume plays them again first
and asks a machine only for what is left:

| job.json | The rental in it | Then |
| --- | --- | --- |
| open | none | Killed before the rent was recorded, so it was not sent: closed |
| open | `asked`, `unclear` | Looked for by its label for ten minutes; the rent is never sent again |
| open | any other | Its machine is followed. One that is at rest or gone is settled |
| ended | settled, but the user started the machine again | Its last captions are fetched, then it is ended as approved |
| ended | settled | A new machine under a new key, only when pictures still have no caption |"""
from __future__ import annotations

import base64
import io
import json
import math
import shutil
import tarfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import jobs
from . import jobs_rent as jr
from . import rulz_job as rj
from . import vast, vast_ignore

LOOK = 60.0  # seconds between two searches for an offer
POLL = 20.0  # seconds between two looks at the machine
READY = 1500.0  # seconds a machine gets until it answers
ARM = 360.0  # and then until its own timer is known to run
REST = 180.0  # seconds vast.ai may show a new machine as stopped: it does so for a while after a start
PRICE_WAIT = 300.0  # seconds a machine may stay without a price
LOST = 1500.0  # seconds without an answer from a machine that vast.ai shows as running
DEAD = 2  # looks in a row that say nothing works there any more
TOUCH = 60.0  # seconds between two signs of life while the pictures are made ready
RISE = 1.005  # an offer that got dearer than this since it was found is not taken
SLACK = 1e-9  # what adding up prices may be off
ENGINE_GB = 1.0  # llama.cpp and its libraries
BACK_GB = 0.05  # what the machine sends at most, besides the captions: logs over ssh
CTX, CTX_MOST = 4096, 65536  # tokens for one picture, as the vast.ai window starts with
USUAL_PICTURES = 300  # what the disk is reckoned for while the pictures are not known yet
CARDS = (8, 12, 16, 20, 24, 32, 48, 72, 80, 96)  # GB: the usual sizes
TRIES = 3
# A machine that downloads far too slowly is replaced (Download). vast.ai lists 500 Mbps and more for each (vast.MIN_INET_DOWN).
FAST = 20e6  # bytes per second a machine must manage: a third of the slowest that is listed, so a busy hour does not end it
SETTLE = 600.0  # seconds on top of that, for what is no download: programs to install, unpacking, a try that broke off
SPAN = 120.0  # seconds the speed that is shown is measured over at least
JUDGE = 300.0  # seconds of one file it is judged by at least: a good machine stood nearly still for two and a half minutes
LATE = 2  # looks in a row that must say it comes too late: one alone may be a bad moment
SIZES_EVERY = 30.0  # seconds between two looks at the sizes: each is an ssh connection of its own
NEARLY = 300.0  # seconds: a download with no more than that to go is not given up, another machine takes longer to get there
STILL = 300.0  # seconds without a download that are no pause between two files any more: unpacking takes a minute or two
REPLACE = 2  # machines one command rents in place of slow ones: with more, the fault is hardly theirs
# The most memory a card of this name has (vast.ai's names), in GB: enough to refuse a model that fits none of the approved
# cards before anything is searched for. A name that is not here is not judged.
VRAM = {"RTX 3060": 12, "RTX 3060 Ti": 8, "RTX 3070": 8, "RTX 3070 Ti": 8, "RTX 3080": 12, "RTX 3080 Ti": 12, "RTX 3090": 24,
        "RTX 3090 Ti": 24, "RTX 4060": 8, "RTX 4060 Ti": 16, "RTX 4070": 12, "RTX 4070S": 12, "RTX 4070 Ti": 12,
        "RTX 4070S Ti": 16, "RTX 4080": 16, "RTX 4080S": 16, "RTX 4090": 24, "RTX 5060": 8, "RTX 5060 Ti": 16, "RTX 5070": 12,
        "RTX 5070 Ti": 16, "RTX 5080": 16, "RTX 5090": 32, "RTX A4000": 16, "RTX A5000": 24, "RTX A6000": 48,
        "RTX 4000Ada": 20, "RTX 5000Ada": 32, "RTX 6000Ada": 48, "Tesla T4": 16, "Tesla V100": 32, "A10": 24, "A40": 48,
        "L4": 24, "L40": 48, "L40S": 48, "A100 PCIE": 80, "A100 SXM4": 80, "H100 PCIE": 80, "H100 SXM": 80, "H100 NVL": 96}


# ---- the models ----------------------------------------------------------------------------------------------------------


def identity(m: dict) -> dict:
    """What a workflow stores of a model, and what the user approves with it."""
    return {"key": m["key"], "repo": m["repo"], "file": m["file"], "mmproj": m["mmproj"], "size": m["size"],
            "mmprojSize": m["mmproj_size"]}


def card_gb(m: dict, ctx: int, slots: int) -> int | None:
    """The smallest usual card the model fits on alone, None when it fits on none. (A card reports a little less than its
    name says, so this counts 1000 MB for each GB.)"""
    return next((gb for gb in CARDS if vast.fits(m, 1, gb * 1000, ctx, slots)), None)


def model_name(m: dict) -> str:
    """For people, with what it needs: "Qwen3.5 9B, Q8 (16 GB card, about 31 GB disk)". The launcher shows only this. A saved
    workflow has the name of its day, so nothing may compare it."""
    size = "Qwen3.5 122B" if m["key"].startswith("122b") else "Qwen3.6 27B" if m["key"].startswith("27b") else "Qwen3.5 9B"
    quant = {"q8": "Q8", "q6": "Q6", "q4": "Q4", "q3l": "Q3 large", "q3s": "Q3 small"}[m["key"].split("-")[1]]
    return f"{size}, {quant} ({card_gb(m, CTX, m['slots'])} GB card, about {vast.disk_gb(m, USUAL_PICTURES)} GB disk)"


def model_options() -> list[dict]:
    return [{"name": model_name(m), "value": identity(m)} for m in vast.MODELS]


def the_model(rental: dict) -> dict:
    """The model of the approval, only when its value is one of the Captioner's own list, to the letter. JobError `missing`
    else. The name may be an older one."""
    value = rental["model"]["value"]
    for m in vast.MODELS:
        if value == identity(m) and not any(isinstance(v, bool) for v in value.values()):
            return m
    raise rj.JobError("missing", "The model this step was set up with is not in the Captioner's list any more. Choose another "
                                 "one for the rented machine.")


def context(prompt: dict) -> int:
    """Tokens for one picture with its prompt and its caption."""
    # (28 x 28 pixels and more go into a token; a prompt has about three characters in one)
    picture = min(16384, prompt["max_image_side"] ** 2 // 784)
    words = (len(prompt["system"]) + len(prompt["user"])) // 3 + 256
    think = 0 if prompt["disable_thinking"] else 8192 if prompt["thinking_budget"] < 0 else prompt["thinking_budget"]
    need = picture + words + think + prompt["max_tokens"]
    return max(CTX, min(CTX_MOST, math.ceil(need / 1024) * 1024))


# ---- the offer -----------------------------------------------------------------------------------------------------------


class Want:
    """What a machine has to do, against what was approved."""

    def __init__(self, approval: dict, model: dict, prompt: dict, pictures: int):
        self.a, self.model, self.pictures = approval, model, max(1, pictures)
        self.ctx, self.slots, self.side = context(prompt), model["slots"], prompt["max_image_side"]
        self.disk = vast.disk_gb(model, self.pictures, self.side)
        self.down = (model["size"] + model["mmproj_size"]) / vast.GB + ENGINE_GB + vast.upload_gb(self.pictures, self.side)
        self.up = BACK_GB + self.pictures * 0.00001
        self.cap = int(approval["hours"] * 3600) + jr.RESERVE  # seconds of the machine's own timer
        self.slow, self.slow_hosts = set(), set()  # machines this step found too slow, and who has them

    def leave_out(self, slow: list[dict]) -> None:
        self.slow = {x["machine"] for x in slow} - {None}
        self.slow_hosts = {x["host"] for x in slow} - {None}

    def worst(self, price: float) -> float:
        return price * self.cap / 3600 + self.a["mostTraffic"]

    def query(self) -> dict:
        q = vast.offer_query(self.model, self.ctx, self.slots, self.pictures, self.a["pricePerHour"], self.side)
        q.update(num_gpus={"eq": 1}, gpu_name={"in": list(self.a["gpus"])})
        q.pop("gpu_ram")  # (its floor is for several cards; problem() has the true one)
        for k in ("inet_down_cost", "inet_up_cost"):  # (the approval says what the traffic may cost)
            q.pop(k)
        return q

    def problem(self, o: dict, ignored) -> str:
        """Why this offer may not be rented within the approval, "" when it may. What vast.ai does not say does not fit.
        What is still free of the limit is not looked at here."""
        n = jr.number
        price, ram, size, cuda = (n(o.get(k)) for k in ("dph_total", "gpu_ram", "disk_space", "cuda_max_good"))
        down, up, speed, lasts = (n(o.get(k)) for k in ("inet_down_cost", "inet_up_cost", "inet_down", "duration"))
        rel = n(o.get("reliability2") if o.get("reliability2") is not None else o.get("reliability"))
        machine = vast_ignore.machine_key(o.get("machine_id"))
        if jr.whole(o.get("id")) is None and jr.whole(o.get("ask_contract_id")) is None:
            return "it has no number"
        if o.get("rentable") is not True or o.get("rented") or o.get("is_bid"):
            return "it cannot be rented now"
        if n(o.get("num_gpus")) != 1:
            return "it does not have exactly one card"
        if jr.text(o.get("gpu_name"), 80) not in self.a["gpus"]:
            return "its card is not an approved one"
        if machine is None:
            return "vast.ai does not say which machine it is, so the ignored list cannot be checked"
        if machine in ignored:
            return "the machine is on the ignored list"
        if machine in self.slow or jr.whole(o.get("host_id")) in self.slow_hosts:
            return "it was too slow for this step, or another machine of its host was"
        if ram is None or not vast.fits(self.model, 1, ram, self.ctx, self.slots):
            return "the model does not fit on its card"
        if size is None or size < self.disk:
            return "its disk is too small"
        if lasts is not None and lasts < self.cap:
            return "its host offers it for a shorter time than approved"
        if cuda is None or cuda < float(vast.LLAMA_CUDA) or str(o.get("cpu_arch") or "amd64").lower() != "amd64":
            return "llama.cpp does not run there"
        if rel is None or rel < vast.MIN_RELIABILITY or speed is None or speed < vast.MIN_INET_DOWN:
            return "it is not reliable or fast enough"
        if not (o.get("verified") is True or o.get("verification") == "verified"):
            return "vast.ai has not verified it"
        if vast.country(o) in (*vast.EXCLUDED_COUNTRIES, ""):
            return "the model cannot be downloaded in its country"
        if jr.storage_per_hour(o, self.disk) is None:
            return "vast.ai does not show the price of its disk"
        if down is None or up is None:
            return "vast.ai does not show its price for uploads and downloads"
        if down * self.down + up * self.up > self.a["mostTraffic"] + SLACK:
            return "its uploads and downloads would cost more than approved"
        if not price or price > self.a["pricePerHour"] + SLACK:
            return "it costs more per hour than approved"
        return ""


class Offer:
    def __init__(self, raw: dict, want: Want):
        self.id = jr.whole(raw.get("id")) or jr.whole(raw.get("ask_contract_id"))
        self.machine, self.host = vast_ignore.machine_key(raw["machine_id"]), jr.whole(raw.get("host_id"))
        self.gpu, self.price = jr.text(raw["gpu_name"], 60), jr.number(raw["dph_total"])
        self.disk = jr.storage_per_hour(raw, want.disk)
        self.most = math.inf  # what it may cost per hour, when it was not picked for its price


def marks() -> tuple[set, set]:
    """The ignored and the favorite machines. When the list cannot be read nothing is rented."""
    ignored, favorites, error = vast_ignore.read_all()
    if error:
        raise jr.NoAnswer("The list of ignored machines cannot be read, and nothing is rented without it")
    return set(ignored), set(favorites)


def choose(account: jr.Account, want: Want) -> tuple[Offer | None, float | None]:
    """The offer to rent, and what it can cost at most: the cheapest that fits, or a favorite that costs at most 15% more.
    JobError over-limit when machines fit, and the cheapest would go past what is still free of the limit."""
    ignored, favorites = marks()
    fits, why = [], {}
    for raw in account.offers(want.query()):
        p = want.problem(raw, ignored)
        why[p] = why.get(p, 0) + 1
        if not p:
            fits.append(Offer(raw, want))
    if not fits:
        jr.log(f"no offer fits: {why or 'vast.ai has none'}")
        return None, None
    rows = [{"offer": o, "dph": o.price, "n": 1, "favorite": o.machine in favorites} for o in fits
            if want.worst(o.price) <= want.a["mostCost"] + SLACK]
    if not rows:
        least = want.worst(min(o.price for o in fits))
        raise rj.JobError("over-limit", f"The cheapest machine that fits could cost ${rounded(least)} in all, and only "
                                        f"${want.a['mostCost']:.2f} of the workflow's limit is still free.")
    best, least = vast_ignore.pick(rows)["offer"], min(r["dph"] for r in rows)
    if best.price > least:  # (a favorite: the user's rule holds for the price it is rented at too)
        best.most = least * (1 + vast_ignore.FAVORITE_PRICE_MARGIN)
    return best, want.worst(best.price)


def rounded(dollars: float) -> str:
    """Rounded up to a cent, so it is never less than it is."""
    return f"{math.ceil(dollars * 100 - 1e-6) / 100:.2f}"


def again(account: jr.Account, want: Want, offer: Offer) -> bool:
    """The offer as it is right before the rent. vast.ai leaves some offers out of an answer, so it is asked twice."""
    query = {**want.query(), "ask_contract_id": {"eq": offer.id}}
    for _ in range(2):
        for raw in account.offers(query):
            if offer.id in (jr.whole(raw.get("id")), jr.whole(raw.get("ask_contract_id"))):
                now = Offer(raw, want) if not want.problem(raw, marks()[0]) else None
                if (now is None or now.machine != offer.machine or now.price > offer.price * RISE
                        or now.price > offer.most + SLACK or want.worst(now.price) > want.a["mostCost"] + SLACK):
                    return False
                offer.price, offer.disk = max(offer.price, now.price), now.disk
                return True
    return False


# ---- a machine that is too slow ------------------------------------------------------------------------------------------


class TooSlow(Exception):
    """The machine will not have its model in time. `rate`: bytes per second, None when its download did not work at all."""

    def __init__(self, rate: float | None = None):
        super().__init__("the rented machine downloads too slowly")
        self.why = "could not download llama.cpp or the model"
        if rate is not None:
            self.why = f"downloaded the model at {f'only {rate / 1e6:.1f}' if rate >= 0.1e6 else 'less than 0.1'} MB/s"


def not_loaded(fields: dict) -> bool:
    """The setup gave up because a download did not work (the words are vast.SETUP's)."""
    return fields["status"] == "failed" and fields["message"].startswith(("Could not get llama.cpp", "Could not download"))


class Download:
    """What the setup of a machine downloads, by the bytes that are there, and whether that is far too slow. It gets every look at
    the machine while it downloads; times are jr.clock()'s. What is not known never counts as slow."""

    def __init__(self, model: dict, hours: float, began: float):
        self.engine = ENGINE_GB * vast.GB
        self.sizes = {"model.gguf": model["size"], "mmproj.gguf": model["mmproj_size"]}
        self.need = self.engine + sum(self.sizes.values())
        self.most = min(SETTLE + self.need / FAST, hours * 3600 / 2)  # seconds it may take in all
        self.began, self.asked = began, None
        self.done, self.first = 0.0, 0  # bytes that are there, and those of llama.tgz: it is removed once it is unpacked
        self.known = False  # whether the last look said how much is there
        self.rate = self.last = None  # bytes per second now, and the last ones that were measured or judged by
        self.file, self.seen = None, deque()  # the file that comes now: (time, bytes) of the looks at it without a gap
        self.late = 0
        self.gap = self.idle = None  # since when it does not answer, and since when it has downloaded nothing

    def due(self, t: float) -> bool:
        if self.asked is not None and t - self.asked < SIZES_EVERY:
            return False
        self.asked = t
        return True

    def anew(self) -> None:
        self.seen.clear()
        self.rate, self.late = None, 0

    def unknown(self, t: float) -> None:
        """It did not answer, or not in a way that can be read: nothing is judged across that time, and it does not count."""
        self.anew()
        self.known, self.idle = False, None
        self.gap = t if self.gap is None else self.gap

    def look(self, t: float, there: dict[str, int], loads: bool) -> bool:
        """Takes the sizes of the files that are there and whether a download goes on. True when the machine is too slow."""
        self.known = True
        if self.gap is not None:
            self.began, self.gap = self.began + t - self.gap, None
        name = next((n for n in reversed(jr.LOADS) if n in there), None)
        size = there.get(name, 0)
        self.first = max(self.first, there.get("llama.tgz", 0))
        if name in self.sizes:
            before = self.sizes["model.gguf"] if name == "mmproj.gguf" else 0
            self.done = self.engine + before + min(size, self.sizes[name])
        elif name is not None:
            self.done = min(self.engine, self.first + there.get("cudart-llama.tgz", 0))
        over = t - self.began > self.most
        if not loads or (name in self.sizes and size >= self.sizes[name]):  # (between two files or two tries, or it unpacks)
            self.anew()
            self.idle = t if self.idle is None else self.idle
            return over and t - self.idle >= STILL
        self.idle = None
        if name != self.file or (self.seen and size < self.seen[-1][1]):  # (curl may begin a file again)
            self.anew()
        self.file = name
        self.seen.append((t, size))
        while len(self.seen) > 2 and t - self.seen[1][0] >= JUDGE:
            self.seen.popleft()
        now, long = self.rate_over(t, SPAN), self.rate_over(t, JUDGE)
        if now is not None:
            self.rate = self.last = now
        if long is None:  # (a file that just began is measured first, also when the time is over)
            return False
        self.last = max(now, long)  # (the better one: a pause may be over, or have just begun)
        left = self.left(self.last)
        self.late = self.late + 1 if t + left > self.began + self.most and left > NEARLY else 0
        return self.late >= LATE or (over and left > NEARLY)

    def rate_over(self, t: float, span: float) -> float | None:
        """Bytes per second of this file over the last `span` seconds, None while it was not looked at for so long."""
        since = next((x for x in reversed(self.seen) if t - x[0] >= span), None)
        return None if since is None else (self.seen[-1][1] - since[1]) / (t - since[0])

    def left(self, rate: float | None = None) -> float:
        """Seconds, at this speed or at the speed of now."""
        rate = self.rate if rate is None else rate
        return (self.need - self.done) / rate if rate else math.inf

    def speed(self, t: float) -> float:
        return self.last if self.last is not None else self.done / max(1.0, t - self.began)

    def text(self) -> str:
        words = "The rented machine downloads the model"
        if not self.known:
            return words
        words += f": {self.done / vast.GB:.1f} of {self.need / vast.GB:.1f} GB"
        if not self.rate:
            return words
        n = max(1, math.ceil(self.left() / 60))
        return f"{words}, about {n} minute{'' if n == 1 else 's'} left"


# ---- the check -----------------------------------------------------------------------------------------------------------


def account_problems(saved_key: str) -> list[tuple[str, str]]:
    """What a rent needs on this PC and on the account. A vast.ai that does not answer is no problem yet: the step asks again
    before it rents."""
    key, _ = vast.api_key({})
    if not key:
        own = " The one saved in the Captioner's own settings is not used by workflows." if saved_key else ""
        return [("missing", jr.NO_KEY + own)]
    if saved_key and saved_key != key:
        rj._say("note", level="warning", message="The Captioner's own settings have another vast.ai key. The workflow rents "
                                                 "with the key all RulZ apps of this PC share.")
    if shutil.which("ssh") is None or shutil.which("scp") is None:
        return [("missing", "The programs ssh and scp were not found on this PC. They are an optional feature of Windows (OpenSSH "
                            "Client).")]
    account = jr.Account(key)
    try:
        account.user()
        have = {" ".join(k.split()[:2]) for k in account.ssh_keys()}
    except jr.NoAnswer as e:
        if e.refused:
            return [("missing", "vast.ai refuses the key of this PC. Save another one in the RulZ AI Tools launcher.")]
        rj._say("note", level="warning", message="vast.ai does not answer just now, so its key could not be checked.")
        return []
    mine = []
    for name in ("id_ed25519", "id_ecdsa", "id_rsa"):
        try:
            mine.append(" ".join((Path.home() / ".ssh" / f"{name}.pub").read_text(encoding="utf-8").split()[:2]))
        except (OSError, ValueError):
            pass
    if not mine:
        return [("missing", "This PC has no ssh key to reach a rented machine with.")]
    if not have & set(mine):
        return [("missing", "The ssh key of this PC is not on your vast.ai account yet.")]
    return []


def check(request: dict, source, prompt: dict | None, settings: dict) -> rj.Check:
    """`prompt`: the checked prompt, None when it is not one the Captioner can use (that is said already)."""
    approval, problems = request["where"]["rental"], []
    pictures, size = len(source.items) if source is not None else USUAL_PICTURES, 0
    for i in source.items if source is not None else ():
        try:
            size += source.folder.joinpath(*i.file.split("/")).stat().st_size
        except OSError:
            pass
    try:
        model = the_model(approval)
    except rj.JobError as e:
        problems.append((e.code, e.message))
        model = None
    if model is not None and prompt is not None:
        want = Want(approval, model, prompt, pictures)
        cards = [VRAM.get(g) for g in approval["gpus"]]
        if not any(gb is None or vast.fits(model, 1, gb * 1024, want.ctx, want.slots) for gb in cards):
            need = card_gb(model, want.ctx, want.slots)
            size_text = f"a card with {need} GB of memory" if need else f"a card with more than {CARDS[-1]} GB of memory"
            problems.append(("over-limit", f"The model needs {size_text}, and none of the approved cards has that much."))
        if want.disk > approval["diskGb"]:
            at = "" if source is not None else f" (counted for {pictures} pictures)"
            problems.append(("over-limit", f"The rented machine needs about {want.disk} GB of disk for this{at}, and the "
                                           f"approval has {approval['diskGb']:g} GB."))
        what = f"{pictures} picture{'' if pictures == 1 else 's'}, made smaller," if source is not None else \
            "The pictures of the step before, made smaller,"
        name = " The name of the workflow goes with them, because the prompt asks for it." if any(
            "{folder}" in prompt[k] for k in ("system", "user")) else ""
        rj._say("note", level="info", message=f"Leaves this PC for the rented machine: {what} and the text of the prompt with the "
                                              f"trigger word. No names of your files, no keys.{name}")
        rj._say("note", level="info", message=f"The machine downloads about {math.ceil(want.down)} GB by itself (llama.cpp and the "
                                              "model). Only the captions come back.")
    problems += account_problems(str(settings.get("vast_api_key") or "").strip())
    # (the pictures are copied into the result folder, and the upload lies beside them for a while)
    return rj.Check(problems, vram_mb=0, disk_mb=math.ceil(size * 2.1 / 2 ** 20) + 64)


# ---- the step ------------------------------------------------------------------------------------------------------------


class Rented(jobs._Captions):
    def __init__(self, job: rj.Job, prompt: dict, trigger: str, s: dict):
        super().__init__(job, prompt, trigger, s)
        self.approval = job.request["where"]["rental"]
        self.model = the_model(self.approval)
        self.prompt = prompt
        self.r = jr.rentals(job)
        self.m: jr.Machine | None = None  # the machine that works for this step now
        self.mine: dict[str, tuple[float, float]] = {}  # rented by this command: (what was free for it, when: jr.clock())
        self.tried: set[str] = set()  # machines that before() or give_up() has ended, or could not end
        self.setup: dict[str, float] = {}  # when this command started their setup
        self.replaced = 0  # slow machines this command has given up, to rent another one
        self.spent = 0.0  # what those cost that it had rented itself, at most
        self.names = {f"{n:06d}": x.id for n, x in enumerate(job.source.items, 1)}  # name on the machine -> picture

    # -- the whole step

    def work(self) -> None:
        jr.resumed(self.job)
        jr.sweep()
        try:
            self.before()
        except (rj.JobError, OSError) as e:
            # (this PC cannot follow a machine without writing things down)
            if (isinstance(e, OSError) or self.r.unsaved) and self.job.long.key not in self.tried:
                self.wind_up(e)
            raise
        try:
            self._go()
        except rj.Stopped:
            raise
        except BaseException as e:
            self.void()
            if self.job.long.key not in self.tried:
                self.wind_up(e)
            raise
        self.wind_up()
        for key in [r["key"] for r in self.job.long.rentals if r["state"] in ("deleted", "none")]:
            self.r.folder(key).remove()  # (every picture is accounted for in items.jsonl)

    def before(self) -> None:
        """What earlier starts of this step left: an open job is followed, a machine the user started again is ended."""
        job, r, long = self.job, self.r, self.job.long
        if long.open and r.known(long.key) is None:  # (the rental is recorded before the rent is sent)
            r.folder(long.key).remove()
        for x in long.rentals:
            key, settled = x["key"], x["state"] in jr.SETTLED
            if x["state"] in ("deleted", "none"):
                continue
            r.learn(key, r.folder(key).take().rental)  # (rental-end may have ended it since, or found it)
            if r.known(key)["state"] in ("deleted", "none"):
                continue
            if r.known(key)["instance"] is None:
                r.adopt(key)
            state = r.look(key)[0] if settled else r.see(key)
            if state == "gone" or (settled and state != "up"):  # (one that is stopped is left as it is)
                continue
            if state == "up" and key == long.key and long.open and jr.is_slow(job, key):  # (killed before it was ended)
                self.give_up(key, "was too slow with its download")
                self.replaced += 1
                continue
            if settled:
                job.note("A rented machine of this step was started again. Its last captions are fetched, then it is ended.")
            elif state == "up" and key == long.key and not r.folder(key).has("ending"):
                long.started()
                self.m = jr.Machine(r, key)
                continue
            self.tried.add(key)
            missing = r.finish(key, self.approval["then"])  # (or an earlier start had begun to end it)
            if missing:
                job.note(r.files_missing(key, missing), "warning")
        for key in list(r.unsaved):
            r.recorded(key)
        if long.open and self.m is None:
            long.ended()

    def wind_up(self, error: BaseException | None = None) -> None:
        """The work is over: the machine is ended as it was approved. An error of the step is told after that, but a machine
        that may still run is worse news."""
        job, long, key = self.job, self.job.long, self.job.long.key
        if not long.open:
            return
        if error is not None:
            jr.log(f"the step ends with an error: {type(error).__name__}: {error}")
        if self.r.known(key) is None:  # (a rent that was never recorded was never sent)
            long.ended()
            return
        if self.r.known(key)["instance"] is None:  # (not known whether it was rented: only a Resume looks again)
            if self.r.known(key)["state"] == "none":
                long.ended()
            return
        missing = self.r.finish(key, self.approval["then"])
        self.m = None
        try:
            long.ended()
        except OSError as e:  # (job.json has the end of the machine; a Resume finds that nothing runs)
            if error is None:
                raise
            jr.log(f"job.json could not be written: {type(e).__name__}")
        if missing and error is None:
            raise rj.JobError("files-missing", self.r.files_missing(key, missing))
        if missing:
            job.note(self.r.files_missing(key, missing), "warning")

    def give_up(self, key: str, why: str) -> None:
        """Ends a machine that is too slow. It comes back only when that is over for certain, so that another one may be rented."""
        job, r, folder, then = self.job, self.r, self.r.folder(key), self.approval["then"]
        about = folder.read("rental.json")
        number = about.get("machine")
        jr.add_slow(job, key, number, about.get("host"))
        self.tried.add(key)
        self.m = None
        jr.log(f"machine {number} {why}")
        job.progress("The rented machine is too slow, so it is ended")
        missing = r.finish(key, then)
        deleted = r.known(key)["state"] == "deleted"
        if key in self.mine:
            self.spent += self.cost(key)
        job.long.ended()
        if missing:
            raise rj.JobError("files-missing", r.files_missing(key, missing))
        if not deleted and not (then == "stop" and folder.has_captions):
            raise rj.JobError("rental-left", f"The rented machine {r.known(key)['instance']} was too slow and should be deleted, "
                                             f"but vast.ai did not confirm that. It is stopped. {r.price_text(key)}")
        job.note(f"Machine {number} on vast.ai {why}. It is {'deleted' if deleted else 'stopped'}. Put it on the list of ignored "
                 "machines if no app should rent it again.", "warning")

    def cost(self, key: str) -> float:
        """What a machine that this command rented has cost by now, at most: whole minutes, and its traffic in full."""
        r = self.r.known(key)
        ran = max(jr.clock() - self.mine[key][1], jr.now() - r["startedAt"] / 1000)  # (this PC's clock may be set)
        return r["pricePerHour"] * math.ceil(ran / 60) / 60 + r["mostTraffic"]

    def void(self) -> None:
        """The step failed: what the model could not caption so far is asked again by a Resume, not taken as an answer."""
        for r in self.job.long.rentals:
            f = self.r.folder(r["key"])
            try:
                if f.path.is_dir():
                    f.write("void", {})
            except OSError as e:
                jr.log(f"the folder of the rental could not be written: {type(e).__name__}")

    # -- who asks the model

    def _stop_servers(self) -> None:  # (there is none on this PC)
        pass

    def _ask(self, recs: list, phase: str) -> list:
        """As on this PC. What a machine of this step has answered already is played first; only then one is asked."""
        run = {"pend": {str(self.job.out / x.img): x for x in recs}, "failed": [], "phase": phase, "old": {}}
        if phase == "first":  # (their files are made anew: what was known of an earlier caption does not count)
            for x in recs:
                x.asked = x.cut = False
        self.fresh = set()
        self.play(run)
        if not run["pend"]:
            return run["failed"]
        if phase == "first":
            self.rounds(run)
        elif self.m is None:
            self.job.note(f"{len(run['pend'])} of the captions look wrong and stay as they are: another machine would have to be "
                          "rented to write them again.")
        else:
            try:
                self.rounds(run)
            except rj.JobError as e:  # (each picture has a caption already)
                jr.log(e)
                self.job.note("The captions that look wrong were not all written again. The first ones were kept.", "warning")
        return run["failed"]

    def play(self, run: dict) -> None:
        """The answers of every machine of this step that are on this PC, oldest first. Playing them twice changes nothing."""
        for r in self.job.long.rentals:
            f = self.r.folder(r["key"])
            if not f.has("rental.json"):
                continue
            failed = not f.has("void") or (self.m is not None and self.m.key == r["key"])
            for x in f.rounds():
                if x.phase == run["phase"]:
                    self.take(x, f.results(x), run, failed)

    def take(self, x: jr.Round, data: bytes, run: dict, failed: bool = True) -> None:
        """Whole lines of results. A line that is damaged, is about another picture or came before is passed over."""
        from .vast_engine import VastEngine
        left = {y.item.id: (p, y) for p, y in run["pend"].items()}
        for answer in vast.records(data):
            pid = x.ids.get(answer["id"]) if isinstance(answer["id"], str) else None
            if pid not in left:
                continue
            path, rec = left.pop(pid)
            kind, words, cut = VastEngine.result(answer, self.s, path)
            if kind == "caption" and len(words) > jr.MAX_RESULT:
                kind, words = "failed", "it is far too long"
            if kind == "failed":
                if not failed:  # (another machine is asked)
                    left[pid] = path, rec
                else:
                    words = "Could not read image" if words.startswith("image missing") else words[:300]
                    self._event(("fail", path, words), run, None)
                continue
            del run["pend"][path]
            (self.first_caption if run["phase"] == "first" else self.second_caption)(rec, words, cut)

    def first_caption(self, rec, words: str, cut: bool) -> None:
        rec.cut = cut
        self._put(rec, words)
        if cut:
            self._save_state()
        self._save(rec)
        self.count += 1
        self._progress()

    def second_caption(self, rec, words: str, cut: bool) -> None:
        """Kept unless it has more problems than the one before. The state is saved before the item: when this PC goes off
        between the two, the item does not fit its file any more, and both are made again."""
        rec.asked = True
        if self._problems(rec, self._inspect(rec, words), cut) <= self._problems(rec, rec.info, rec.cut):
            rec.cut = cut
            self._put(rec, words)
            self._save_state()
            self._save(rec)
        else:
            self._save_state()

    # -- the machine

    def rounds(self, run: dict) -> None:
        """Has a machine caption what is left of `run`. One that is too slow with its model is ended, and another one rented."""
        while run["pend"]:
            try:
                return self.caption(run)
            except TooSlow as e:
                self.give_up(self.m.key, e.why)
                if self.replaced >= REPLACE:
                    raise rj.JobError("failed", f"{REPLACE + 1} rented machines, one after the other, were too slow with the "
                                                "download of the model. All of them are ended. A Resume looks for others.",
                                      retry=True) from None
                self.replaced += 1
                self.play(run)

    def caption(self, run: dict) -> None:
        """With the machine there is; rents one first when there is none."""
        if self.m is None:
            self.m = self.rent(len(run["pend"]))
        m = self.m
        self.ready(m)
        while run["pend"]:
            left = {y.item.id for y in run["pend"].values()}
            x = next((x for x in m.folder.rounds() if x.phase == run["phase"] and left & set(x.ids.values())
                      and not m.folder.has(f"over-{x.n}")), None)
            if x is None:
                x = m.folder.new_round(run["phase"], {n: pid for n, pid in self.names.items() if pid in left})
            self.send(m, x)
            self.follow(m, x, run)
            m.folder.write(f"over-{x.n}", {})
            for path, y in list(run["pend"].items()):  # (it says that it is through, and has no usable answer for these)
                if y.item.id in x.ids.values():
                    self._event(("fail", path, "the machine sent no answer for this picture"), run, None)

    def rent(self, pictures: int) -> jr.Machine:
        job, r = self.job, self.r
        free = max(0.0, self.approval["mostCost"] - self.spent)
        want = Want({**self.approval, "mostCost": free}, self.model, self.prompt, pictures)
        want.leave_out(jr.slow_ones(job))
        if want.disk > self.approval["diskGb"]:
            raise rj.JobError("over-limit", f"The rented machine needs about {want.disk} GB of disk for this, and the approval "
                                            f"has {self.approval['diskGb']:g} GB.")
        until, waits = jr.clock() + self.approval["lookHours"] * 3600, False
        while True:
            job.check_stop()
            why = "No machine on vast.ai fits the approval."
            try:
                if not waits:
                    job.progress("Looking for a machine on vast.ai")
                try:
                    if self.spent and want.worst(0) > free:
                        raise rj.JobError("over-limit", f"Only ${free:.2f} of the workflow's limit is still free.")
                    offer, worst = choose(r.account, want)
                except rj.JobError as e:
                    if e.code == "over-limit" and self.replaced:
                        e.message = f"The rented machine was too slow, and no money is left for another one. {e.message}"
                    raise
                if offer is not None and again(r.account, want, offer):
                    job.check_stop()  # (from here on nothing may come between the record and the rent)
                    m = self.take_offer(want, offer, worst)
                    if m is not None:
                        return m
                if offer is not None:
                    why = "The machine that fitted was not there any more."
            except jr.NoAnswer as e:
                jr.log(e)
                if e.refused:
                    raise rj.JobError("missing", jr.NO_KEY if str(e) == jr.NO_KEY else "vast.ai refuses the key of this PC. Save "
                                      "another one in the RulZ AI Tools launcher.") from None
                why = str(e) + "."
            if jr.clock() >= until:
                raise rj.JobError("no-offer", f"No machine within the approval could be rented in {self.approval['lookHours']:g} "
                                              f"hours. {why}", retry=True)
            if not waits:
                job.note(f"No machine fits the approval yet. {why} It is looked for again every minute.", "waiting")
                waits = True
            jr.pause(job, LOOK)

    def take_offer(self, want: Want, offer: Offer, worst: float) -> jr.Machine | None:
        """Rents it: one start key, one rent, sent once and only after job.json has it. None when vast.ai refused."""
        job, r, long = self.job, self.r, self.job.long
        r.make_room()
        key = long.ask()
        self.mine[key] = want.a["mostCost"], jr.clock()
        folder = r.folder(key).take()
        label = vast.new_label()
        payload = vast.create_payload(self.model, want.cap, label, want.disk, recovery_s=jr.RESTART_S)
        folder.write("rental.json", {"out": str(job.out), "account": r.account.mark, "user": r.account.who(),
                                     "machine": offer.machine, "host": offer.host, "hours": self.approval["hours"],
                                     "most": want.a["mostCost"]})
        # (when this cannot be written nothing is rented: the error ends the step)
        r.note(key, label=label, state="asked", instance=None, gpu=offer.gpu, pricePerHour=offer.price,
               diskPerDay=round(offer.disk * 24, 6), mostTraffic=self.approval["mostTraffic"],
               startedAt=int(jr.now() * 1000), timerEndsAt=None)
        jr.log(f"rents offer {offer.id} on machine {offer.machine} ({offer.gpu}, ${offer.price:.4f} per hour)")
        said, instance = r.account.rent(offer.id, payload)
        if said == "refused":
            r.note(key, state="none")
            long.ended()
            folder.remove()
            return None
        try:
            if said == "rented":
                r.note(key, instance=instance, state="starting")
                long.started()
            else:
                r.adopt(key)
        except OSError:
            # Its number cannot be written down, so it is known only here and now. Nothing was sent to it: it is deleted at
            # once, and wind_up() (or the end after a Stop) waits until it is gone.
            if said == "rented":
                with r.anyhow():
                    r.note(key, instance=instance, state="starting")
            if r.known(key)["instance"] is not None:
                r.unsent.add(key)
                r.account.delete(r.known(key)["instance"])
            raise
        job.note(f"Rented a machine ({offer.gpu}) for ${offer.price:.3f} per hour. It can cost ${rounded(worst)} at most.")
        return jr.Machine(r, key)

    def ready(self, m: jr.Machine) -> None:
        """Until the machine answers and its own timer is known to run. Nothing of the user's is sent before that."""
        job, r, began = self.job, self.r, jr.clock()
        answered = rests = unpriced = None
        fail = rj.JobError("failed", "The rented machine did not start as it should, so it is not used. A Resume rents "
                                     "another one.", retry=True)
        while True:
            state, row = r.look(m.key, settle=False)  # (it is not `stopped` for good yet)
            t = jr.clock()
            if state == "gone":
                raise rj.JobError("failed", "The rented machine does not exist any more.", retry=True)
            rests = (t if rests is None else rests) if state == "rests" else None
            if rests is not None and t - rests >= REST:
                raise rj.JobError("failed", "The rented machine is stopped.", retry=True)
            if row is not None:
                unpriced = self.price(m.key, row, t if unpriced is None else unpriced)
            if m.address(row):
                got = m.poll()
                if got is not None:
                    answered = t if answered is None else answered
                    if got[0]["status"] == "failed" and not m.folder.has("sent"):
                        jr.log(f"the machine says: {got[0]['message']}")
                        raise TooSlow() if not_loaded(got[0]) and unpriced is None else fail  # (what it cost must be known)
                    if r.timer(m.key, got[0]) and unpriced is None:  # (its price in the contract is known, and approved)
                        return
            if (answered is not None and t - answered >= ARM and unpriced is None) or (answered is None and t - began >= READY):
                raise fail
            job.progress("Starting the rented machine")
            jr.pause(job, jr.BEAT)

    def price(self, key: str, row: jr.Row, since: float) -> float | None:
        """The price in the contract. More than was approved ends the rental, and so does one that stays unknown. In all it
        may cost what was free of the limit when it was rented: the mostCost of a Resume is what is free besides it."""
        r = self.r.known(key)
        if not row.price:
            if jr.clock() - since >= PRICE_WAIT:
                raise rj.JobError("over-limit", "vast.ai does not show what the rented machine costs, so it is not used.",
                                  retry=True)
            return since
        if row.price > self.approval["pricePerHour"] + SLACK:
            raise rj.JobError("over-limit", f"The rented machine costs ${rounded(row.price)} per hour, more than the approved "
                                            f"${self.approval['pricePerHour']:.2f}. It is not used.")
        most = jr.number(self.r.folder(key).read("rental.json").get("most"))
        if most is None and key in self.mine:
            most = self.mine[key][0]
        total = row.price * self.r.most_left(key) / 3600 + (r["mostTraffic"] or 0)
        if most is not None and total > most + SLACK:
            raise rj.JobError("over-limit", f"The rented machine costs ${rounded(row.price)} per hour, more than it was offered "
                                            f"for. In all it could cost ${rounded(total)}, and only ${most:.2f} of the workflow's "
                                            "limit was free for it. It is not used.")
        disk = None if row.storage is None else round(row.storage * 24, 6)
        if row.price > r["pricePerHour"] or (disk is not None and disk > (r["diskPerDay"] or 0)):
            self.r.note(key, pricePerHour=max(row.price, r["pricePerHour"]), diskPerDay=max(disk or 0, r["diskPerDay"] or 0))
        return None

    def hours(self, m: jr.Machine) -> float:
        left = self.r.seconds_left(m.key)
        if left is not None and left <= 0:
            raise rj.JobError("over-limit", f"The time approved for the rented machine ({self.approval['hours']:g} h) is over, and "
                                          "pictures are left without a caption. A Resume rents another machine for those.")
        return self.approval["hours"] * 3600 if left is None else left

    # -- one round

    def send(self, m: jr.Machine, x: jr.Round) -> None:
        """The pictures and prompts of a round, once. Safe after a kill at any point: the machine says what it has."""
        job = self.job
        got = self.sure(m, lambda: m.poll(folder=x.folder))
        if x.n == 1 and not_loaded(got[0]):
            raise TooSlow()
        if x.n == 1 and not got[0].get("ready"):
            setup = m.folder.path / "setup.sh"
            setup.write_bytes((jr.UNLESS_CLOSED + vast.setup_script(self.model, 1, self.model["slots"], context(self.prompt),
                                                                    self.s)).encode())
            self.sure(m, lambda: m.put(setup, "setup.new", 300) and m.ssh(jr.SETUP, 90) is not None)
            self.setup[m.key] = jr.clock()
        if got[0].get("ready"):
            if x.n > 1:  # (unpacked by an earlier start; that its runner was started is not known)
                self.sure(m, lambda: m.ssh(jr.unpack(x), 300) is not None)
            return
        tar = m.folder.path / "upload.tar"
        try:
            self.pack(m, x, tar)
            m.folder.write("sent", {})  # (from here on the machine may have made something)
            size = tar.stat().st_size

            def upload():
                self.hours(m)
                job.progress(f"Uploading the pictures ({max(size / 1e6, 0.1):.1f} MB)")
                return m.put(tar, "upload.tar", max(60.0, self.hours(m))) and m.ssh(jr.unpack(x), 300) is not None
            self.sure(m, upload)
        finally:
            m.folder.drop("upload.tar")

    def sure(self, m: jr.Machine, act):
        """act() until it works, a few times: a dropped connection must not cost a machine that has its model."""
        for n in range(TRIES):
            got = act()
            if got:
                return got
            if n + 1 < TRIES:
                jr.pause(self.job, jr.BEAT)
                m.address(self.r.look(m.key)[1])
        raise rj.JobError("failed", "The pictures could not be sent to the rented machine. A Resume tries again.", retry=True)

    def pack(self, m: jr.Machine, x: jr.Round, tar: Path) -> None:
        from . import backend
        job, recs = self.job, {y.item.id: y for y in self.recs}
        old = set().union(*(y.ids for y in m.folder.rounds() if y.n < x.n)) if x.n > 1 else set()
        paths = {n: str(job.out / recs[pid].img) for n, pid in x.ids.items() if pid in recs}
        manifest = {"ids": list(x.ids), "system": self.system, "user": self.user, "slots": int(self.model["slots"]),
                    "settings": {k: self.s[k] for k in ("temperature", "max_tokens", "disable_thinking", "thinking_budget")},
                    "prompts": {n: list(backend.fill_for_image(p, self.system, self.user, self.s)[:2]) for n, p in paths.items()}}
        d = x.folder + "/" if x.folder else ""
        texts = {d + "manifest.json": json.dumps(manifest), d + "runner.py": vast.runner_source()}
        if x.folder:
            texts[d + "go.sh"] = jr.go_script(x)
        touched = time.monotonic()
        with tarfile.open(tar, "w") as t:
            def add(name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            for name, words in texts.items():
                add(name, words.encode("utf-8"))
            todo, ahead, done = deque((n, p) for n, p in paths.items() if n not in old), deque(), 0
            total = len(todo)
            with ThreadPoolExecutor(max_workers=4) as pool:
                try:
                    while todo or ahead:
                        while todo and len(ahead) < 8:
                            n, p = todo.popleft()
                            ahead.append((n, pool.submit(backend.encode_image, p, self.s["max_image_side"])))
                        n, made = ahead.popleft()
                        try:
                            add(f"images/{n}.jpg", base64.b64decode(made.result()))
                        except RuntimeError as e:  # (the machine then says that it is missing)
                            jr.log(f"picture {n} could not be made ready: {e}")
                        done += 1
                        job.check_stop()
                        if done % 25 == 0 or done == total:
                            job.progress(f"Making {total} pictures ready for the rented machine")
                        if time.monotonic() - touched >= TOUCH:
                            m.poll()
                            touched = time.monotonic()
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)

    def follow(self, m: jr.Machine, x: jr.Round, run: dict) -> None:
        """Takes the captions as they come, until the round is through. TooSlow while its model does not come in time."""
        job, quiet, dead = self.job, None, 0
        says = dict.fromkeys(("loading", "waiting"), "The rented machine loads the model")
        # (one that a Resume found is measured anew)
        load = Download(self.model, self.approval["hours"], self.setup.get(m.key, jr.clock()))
        mine = set(x.ids.values())
        while True:
            got = m.poll(x)
            t = jr.clock()
            if got is None:
                quiet = t if quiet is None else quiet
                load.unknown(t)
                state, row = self.r.look(m.key)
                if state in ("rests", "gone"):
                    what = "is stopped" if state == "rests" else "does not exist any more"
                    raise rj.JobError("failed", f"The rented machine {what}, and pictures are left without a caption. A Resume "
                                                "rents another one for those.", retry=True)
                if t - quiet >= LOST:
                    raise rj.JobError("failed", "The rented machine does not answer any more, so it is ended.", retry=True)
                m.address(row)
                job.progress("The rented machine does not answer. It is asked again")
            else:
                quiet = None
                fields, lines = got
                self.take(x, lines, run)
                if not any(y.item.id in mine for y in run["pend"].values()):
                    return
                over = fields["status"] in ("done", "failed")
                dead = 0 if fields.get("alive") or over else dead + 1
                if lines:
                    self.hours(m)
                    continue  # (there may be more: 4 MB come at a time)
                if fields["status"] == "done":
                    return
                if x.n == 1 and not_loaded(fields) and not m.folder.has_captions:
                    jr.log(f"the machine says: {fields['message']}")
                    raise TooSlow()
                if fields["status"] == "failed" or dead > DEAD:
                    jr.log(f"the machine says: {fields['message']}")
                    raise rj.JobError("failed", "The rented machine could not go on captioning. The log says why.", retry=True)
                if fields["status"] == "downloading":
                    if load.due(t):
                        self.measure(m, load)
                    self._loads()
                    job.progress(load.text())
                elif fields["status"] in says:
                    self._loads()
                    job.progress(says[fields["status"]])
                else:
                    self._progress()
            self.hours(m)
            jr.pause(job, POLL)

    def _loads(self) -> None:
        """The time until the model is there says nothing about how long the captions take."""
        if self.count == self.first:
            self.began = time.monotonic()

    @staticmethod
    def measure(m: jr.Machine, load: Download) -> None:
        there = m.sizes()
        t = jr.clock()
        if there is None:
            load.unknown(t)
        elif load.look(t, *there):
            jr.log(f"after {t - load.began:.0f} of {load.most:.0f} seconds {load.done / vast.GB:.2f} of "
                   f"{load.need / vast.GB:.2f} GB are there")
            raise TooSlow(load.speed(t))


def run(job: rj.Job, prompt: dict, settings: dict) -> dict:
    try:
        Rented(job, prompt, job.settings["trigger"], settings).work()
    except rj.Stopped:
        jr.rentals(job).end_unrecorded(lambda: end(job))
        raise
    return {}


def end(job: rj.Job) -> None:
    """After a Stop, also one that was there at the start: ends the machine of the open job, also when nothing can be written
    on this PC. Exit 3 only when that is certain and job.json says so. The captions it made are in the rental's folder: a
    Resume uses them."""
    r, long = jr.rentals(job), job.long
    if r.known(long.key) is None:  # (the rental is recorded before the rent is sent)
        r.folder(long.key).remove()
    since, then, errors = jr.stopped_at(job), job.request["where"]["rental"]["then"], []
    for key in r.keys():
        try:
            settled = r.known(key)["state"] in jr.SETTLED
            if not settled:
                r.learn(key, r.folder(key).take().rental)
            if settled or r.known(key)["state"] in ("deleted", "none"):
                r.recorded(key)
                continue
            if r.known(key)["instance"] is None:
                with r.anyhow():
                    r.adopt(key)
            missing = r.finish(key, then, within=jr.DELETE_BY - (jr.now() - since))
            if missing:
                job.note(r.files_missing(key, missing), "warning")
        except rj.JobError as e:  # (the others cost money too)
            errors.append(e)
    if errors:
        raise jr.worst(errors)
    long.ended()
