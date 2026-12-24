r"""A small client for RulZ LLM Suite's API (urllib only): models and their adapters, practice task sets, batch runs.

LLM Suite runs the unattended RE practice tasks (a model works on a program with tools, the answer is graded by the
kit). The routes used here are LLM Suite's `/v1/models`, `/v1/models/{id}/load-config`, `/v1/re/sets` and
`/v1/re/batches` (LLM Suite 0.49.0 or newer). Nothing here loads a model or touches a GPU; LLM Suite does that.

Connection: the base URL is `http://127.0.0.1:<port>` with the port and the API key read from LLM Suite's
`%APPDATA%\RulZ LLM Suite\settings.json` (`apiServer.port`, `apiServer.apiKey`) when that file is readable, else
`http://127.0.0.1:1234` and no key. Both can be given instead.

`compare(base_run, adapter_run)` pairs the per-task results of two finished runs and refuses (says why) to compare
runs whose task set, model, context length, tool-round limit or options differ: such numbers would measure
something other than the adapter.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rulzllm.webui.settings import suite_settings_path

DEFAULT_URL = "http://127.0.0.1:1234"
MAX_SCALE = 4.0  # LLM Suite clamps adapter strengths to +-4
# A POST that starts a run waits while LLM Suite loads the model (a few minutes for a big one at most).
START_TIMEOUT = 900.0
# wait_batch: how many polls in a row may fail before it gives up, and the longest wait between two tries.
POLL_FAILURES = 5
POLL_RETRY_MAX_WAIT = 30.0


class SuiteError(RuntimeError):
    """LLM Suite answered with an error. `status` is the HTTP status (None when it did not answer)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SuiteNotRunning(SuiteError):
    """LLM Suite could not be reached (not running, API server off, wrong port)."""


class SuiteTimeout(SuiteError):
    """LLM Suite is there but did not answer in time (a long model load, a stuck run)."""


class SuiteNotFound(SuiteError):
    """The model, adapter or set asked for is not there (or is not one thing)."""


class SuiteBusy(SuiteError):
    """Another batch run (or set generation) is going on in LLM Suite."""


def read_suite_settings(appdata: str | os.PathLike | None = None) -> dict:
    """LLM Suite's settings.json as a dict; {} when the file is missing, unreadable or not an object."""
    try:
        data = json.loads(suite_settings_path(appdata).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def suite_connection(appdata: str | os.PathLike | None = None) -> tuple[str, str]:
    """`(base_url, api_key)` from LLM Suite's settings.json; the defaults for anything not found."""
    api = read_suite_settings(appdata).get("apiServer")
    api = api if isinstance(api, dict) else {}
    port = api.get("port")
    ok_port = isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535
    key = api.get("apiKey")
    return (f"http://127.0.0.1:{port}" if ok_port else DEFAULT_URL), (key.strip() if isinstance(key, str) else "")


def model_name(entry: dict) -> str:
    """A model's file name without folder and .gguf, from its `path` (the library id) or its id."""
    raw = str(entry.get("path") or entry.get("id") or "")
    return raw.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".gguf")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """LLM Suite never redirects, and urllib would send the API key along to whatever host an answer names."""

    def redirect_request(self, *args, **kwargs):
        return None


def _clean_url(url: str) -> str:
    """The base URL with http:// put in front when it has no scheme; SuiteError for one that cannot be called."""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    try:
        parts = urllib.parse.urlsplit(url)
        ok = parts.scheme in ("http", "https") and bool(parts.hostname) and (parts.port is None or parts.port > 0)
    except ValueError:
        ok = False
    if not ok:
        raise SuiteError(f"{url} is not an address LLM Suite can be reached at; it looks like {DEFAULT_URL}")
    return url


class SuiteClient:
    """Calls LLM Suite's API. `opener` and `sleep` are for tests."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, *, timeout: float = 30.0,
                 appdata: str | os.PathLike | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        found_url, found_key = suite_connection(appdata)
        self.base_url = _clean_url(base_url or found_url)
        # The key LLM Suite's own settings hold goes to LLM Suite's own address only, never to a URL given on the
        # command line (use --api-key for that).
        local = self.base_url == found_url.rstrip("/")
        self.api_key = (found_key if local else "") if api_key is None else api_key
        self.timeout = timeout
        self.sleep = sleep
        self.clock = clock
        # A local LLM Suite is reached directly: urllib's default opener would send this call (and its Bearer key) to
        # the HTTP(S)_PROXY of the environment, which does not exempt 127.0.0.1 unless no_proxy says so.
        host = (urllib.parse.urlsplit(self.base_url).hostname or "").lower()
        direct = [urllib.request.ProxyHandler({})] if host in ("127.0.0.1", "localhost", "::1") else []
        self._opener = urllib.request.build_opener(*direct, _NoRedirect)

    # ---------- transport ----------

    def request(self, method: str, path: str, body: dict | None = None, *, timeout: float | None = None) -> Any:
        """One JSON call. Raises SuiteNotRunning when nothing answers, SuiteError (with the server's sentence) on an
        error status."""
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            try:
                answer = e.read()
            except (OSError, http.client.HTTPException):  # cut off half way: the status says enough
                answer = b""
            message = _error_message(answer, e.code)
            if e.code == 401 and not self.api_key:
                message = "LLM Suite needs its API key at this address: give it with --api-key."
            elif e.code == 401:
                message = ("LLM Suite refused the API key. Set the same key in LLM Suite's API server settings "
                           "(it is read from its settings.json).")
            raise SuiteError(message, e.code) from None
        except (TimeoutError, http.client.HTTPException) as e:
            if isinstance(e, TimeoutError):
                raise SuiteTimeout(f"LLM Suite did not answer {path} in time ({e or 'timed out'}).") from None
            raise SuiteError(f"LLM Suite sent an answer to {path} that could not be read ({e}).") from None
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, TimeoutError):
                raise SuiteTimeout(f"LLM Suite did not answer {path} in time.") from None
            raise SuiteNotRunning(
                f"RulZ LLM Suite is not running or its API server is off (nothing answers at {self.base_url}: "
                f"{reason}). Start LLM Suite and turn on its API server.") from None
        try:
            out = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            raise SuiteError(f"LLM Suite answered {path} with something that is not JSON.") from None
        if not isinstance(out, dict):  # every route used here answers with an object
            raise SuiteError(f"{self.base_url} answered {path} with something LLM Suite never sends: is another "
                             f"program using that port?")
        return out

    def health(self) -> dict:
        return self.request("GET", "/health")

    # ---------- models ----------

    def list_models(self) -> list[dict]:
        """The models LLM Suite offers (`id`, `path`, `state`, ...) with a `name` added (the file name)."""
        data = self.request("GET", "/v1/models").get("data")
        return [{**m, "name": model_name(m)} for m in (data if isinstance(data, list) else []) if isinstance(m, dict)]

    def find_model(self, ref: str) -> dict:
        """The model a name or id means: exact id or path, then exact name, then a part of its name (when unique).
        Raises SuiteError listing what is there."""
        models = self.list_models()
        full = ref.strip().lower()
        q = full.removesuffix(".gguf")
        if not q:
            raise SuiteNotFound("No model given.")
        for test in (lambda m: full in (str(m.get("id", "")).lower(), str(m.get("path", "")).lower()),
                     lambda m: m["name"].lower() == q,
                     lambda m: q in m["name"].lower()):
            hits = [m for m in models if test(m)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                names = ", ".join(m["name"] for m in hits[:8])
                raise SuiteNotFound(f"More than one LLM Suite model matches {ref!r}: {names}. Give the exact name.")
        names = ", ".join(m["name"] for m in models[:12]) or "none"
        raise SuiteNotFound(f"LLM Suite has no model called {ref!r}. Its models: {names}.")

    def adapter_choices(self, model_id: str) -> list[dict]:
        """The adapter files LLM Suite offers for a model (`name`, `id`, `size_bytes`, ...): GGUF adapters in its
        models folder with the model's architecture."""
        entry = self.request("GET", f"/v1/models/{urllib.parse.quote(model_id, safe='')}/load-config")
        choices = entry.get("adapter_choices") if isinstance(entry, dict) else None
        return [c for c in (choices if isinstance(choices, list) else []) if isinstance(c, dict)]

    # ---------- sets ----------

    def list_sets(self) -> list[dict]:
        """The kit's practice task sets: `id`, `label`, `count`, `families`, `seed`, `created`."""
        data = self.request("GET", "/v1/re/sets").get("data")
        return [s for s in (data if isinstance(data, list) else []) if isinstance(s, dict)]

    def start_set(self, label: str, per_family: int, families: list[str] | None = None, seed: int | None = None) -> str:
        """Starts generating a set; the job's id (see get_set)."""
        body: dict[str, Any] = {"label": label, "perFamily": int(per_family)}
        if families is not None:
            body["families"] = list(families)  # [] is sent as it is: LLM Suite refuses it, it does not mean "all"
        if seed is not None:
            body["seed"] = int(seed)
        try:
            return str(self.request("POST", "/v1/re/sets", body)["id"])
        except SuiteError as e:
            if e.status == 409 and "already being generated" in str(e):
                raise SuiteBusy("A task set is already being generated in LLM Suite. Wait for it to finish.", 409) from None
            raise

    def get_set(self, ident: str) -> dict:
        return self.request("GET", f"/v1/re/sets/{urllib.parse.quote(ident, safe='')}")

    def generate_set(self, label: str, per_family: int, families: list[str] | None = None, seed: int | None = None, *,
                     poll: float = 2.0, timeout: float = 3600.0,
                     on_progress: Callable[[dict], None] | None = None) -> dict:
        """Generates a set and waits for it (the generator compiles the tasks: minutes). Returns the new set's entry
        from list_sets; raises SuiteError with the generator's message when it fails."""
        _check_poll(poll)
        job_id = self.start_set(label, per_family, families, seed)
        deadline = self.clock() + timeout
        late = "Generating the task set took too long; it may still be running in LLM Suite."
        while True:
            job = self._poll(lambda: self.get_set(job_id), poll, deadline, late)
            if on_progress:
                on_progress(job)
            if job.get("status") == "done":
                set_id = str(job.get("setId") or "")
                found = next((s for s in self._poll(self.list_sets, poll, deadline, late)
                              if s.get("id") == set_id), None)
                return found or {"id": set_id, "label": label}
            if job.get("status") == "error":
                raise SuiteError(f"LLM Suite could not generate the task set: {job.get('error') or 'unknown error'}")
            if self.clock() >= deadline:
                raise SuiteTimeout(late)
            self.sleep(poll)

    # ---------- batch runs ----------

    def list_batches(self) -> dict:
        """`{active: id | None, data: [...]}`, newest first."""
        return self.request("GET", "/v1/re/batches")

    def active_batch(self) -> str | None:
        active = self.list_batches().get("active")
        return str(active) if active else None

    def start_batch(self, label: str, set_id: str, model_id: str, adapters: list[dict] | None = None,
                    options: dict | None = None) -> str:
        """Starts a run of every task of a set; returns its id once the model is loaded and the run has begun.
        `adapters` ([{name, scale}], [] = none) are this run's adapters only: LLM Suite does not save them. Raises
        SuiteBusy when another run goes on."""
        body = {"label": label, "setId": set_id, "modelId": model_id, "adapters": list(adapters or []),
                "options": dict(options or {})}
        try:
            return str(self.request("POST", "/v1/re/batches", body, timeout=START_TIMEOUT)["id"])
        except SuiteTimeout:
            # LLM Suite may still be loading the model and will then begin the run, with nobody to stop it: stop it if it
            # has begun already (LLM Suite also stops a run that begins after its caller has left).
            self._stop_stray(label)
            raise
        except SuiteError as e:
            if e.status == 409 and "already running" in str(e):
                raise SuiteBusy("Another batch run is already running in LLM Suite. Wait for it or stop it there first.",
                                409) from None
            raise

    def _stop_stray(self, label: str) -> None:
        """Best effort after a start that timed out: stops the run in progress when it is the one with this label."""
        try:
            active = self.active_batch()
            if active and self.get_batch(active).get("label") == label[:80]:
                self.stop_batch(active, "now")
        except SuiteError:
            pass

    def get_batch(self, ident: str) -> dict:
        return self.request("GET", f"/v1/re/batches/{urllib.parse.quote(ident, safe='')}")

    def stop_batch(self, ident: str, mode: str = "after") -> dict:
        """`after`: the tasks under way finish; `now`: they stop too (and go back to pending)."""
        return self.request("POST", f"/v1/re/batches/{urllib.parse.quote(ident, safe='')}/stop", {"mode": mode})

    def wait_batch(self, ident: str, *, poll: float = 5.0, timeout: float | None = None,
                   on_update: Callable[[dict], None] | None = None) -> dict:
        """Polls until the run is no longer `running`; returns its last state. A poll that fails for a moment (a
        timeout, a connection error, LLM Suite briefly not answering, an HTTP 5xx) is tried again, up to
        POLL_FAILURES in a row with waits growing to 30 s; a LLM Suite that stays away raises its last error
        (SuiteNotRunning: the run is saved there and can be read when it is back). Other errors (4xx) are not retried.
        Only this idempotent GET is retried, never a start."""
        _check_poll(poll)
        deadline = None if timeout is None else self.clock() + timeout
        while True:
            run = self._poll(lambda: self.get_batch(ident), poll, deadline, f"The run {ident} did not finish in time.")
            if on_update:
                on_update(run)
            if run.get("status") != "running":
                return run
            if deadline is not None and self.clock() >= deadline:
                raise SuiteTimeout(f"The run {ident} did not finish in time.")
            self.sleep(poll)


    def _poll(self, get: Callable[[], Any], poll: float, deadline: float | None, late: str) -> Any:
        """One GET, tried again while it fails for a moment (see wait_batch). `late`: what to say past the deadline."""
        failures = 0
        while True:
            try:
                return get()
            except SuiteError as e:
                failures += 1
                if not _transient(e) or failures >= POLL_FAILURES:
                    raise
                if deadline is not None and self.clock() >= deadline:
                    raise SuiteTimeout(late) from None
                self.sleep(min(POLL_RETRY_MAX_WAIT, poll * 2 ** (failures - 1)))


def _transient(e: SuiteError) -> bool:
    """A failed GET worth trying again: no answer, not reachable, an unreadable answer, or an HTTP 5xx."""
    if isinstance(e, (SuiteTimeout, SuiteNotRunning)):
        return True
    return type(e) is SuiteError and (e.status is None or e.status >= 500)


def _check_poll(poll: float) -> None:
    if not isinstance(poll, (int, float)) or not math.isfinite(poll) or poll <= 0:
        raise SuiteError(f"The polling interval must be above 0 seconds (got {poll!r}).")


def _error_message(raw: bytes, status: int) -> str:
    try:
        err = json.loads(raw.decode("utf-8")).get("error")
        text = err.get("message") if isinstance(err, dict) else err
        if isinstance(text, str) and text.strip():
            return text.strip()
    except (ValueError, AttributeError):
        pass
    return f"LLM Suite answered with HTTP {status}."


# ------------------------------------------------------------------------------------------------------------------
# Comparing two runs
# ------------------------------------------------------------------------------------------------------------------

OPTION_KEYS = ("family", "maxTasks", "attempts", "minutesPerTask", "skills", "onlyUnsolved")


def _option(run: dict, key: str) -> Any:
    opts = run.get("options") if isinstance(run.get("options"), dict) else {}
    value = opts.get(key)
    return bool(value) if key in ("skills", "onlyUnsolved") else value


def _adapters_of(run: dict) -> list[tuple[str, float]]:
    raw = run.get("adapters") if isinstance(run.get("adapters"), list) else []
    return [(str(a.get("name")), float(a.get("scale", 1.0))) for a in raw if isinstance(a, dict)]


# LLM Suite's isScored: the model had its chance. "cutoff" = its reply was cut off at the token limit (a failed try).
SCORED = ("solved", "wrong", "no-answer", "rounds", "timeout", "cutoff")


def incomparable_reasons(base: dict, adapter: dict, pairs: dict | None = None) -> list[str]:
    """Why two runs' numbers cannot be set side by side (empty = they can). Everything that must be equal must also be
    present; the base run has no adapters and the other exactly one, at a non-zero strength; every try is paired and
    scored in both runs."""
    why: list[str] = []
    for label, run in (("base", base), ("adapter", adapter)):
        if run.get("status") != "done":
            note = f" ({run['stopReason']})" if run.get("stopReason") else ""
            why.append(f"the {label} run did not finish: it is {run.get('status') or 'unknown'}{note}")
    for field, text in (("setId", "task sets"), ("modelId", "models"), ("contextLength", "context lengths"),
                        ("maxToolRounds", "tool-round limits")):
        a, b = base.get(field), adapter.get(field)
        if a is None or b is None:
            why.append(f"the {text} are not recorded ({a} vs {b})")
        elif a != b:
            why.append(f"different {text} ({a} vs {b})")
    for key in OPTION_KEYS:
        a, b = _option(base, key), _option(adapter, key)
        if a != b:
            why.append(f"different option {key} ({a} vs {b})")
    for label, run in (("base", base), ("adapter", adapter)):
        if _option(run, "onlyUnsolved"):
            why.append(f"the {label} run left out tasks the model had solved before (onlyUnsolved), so its tries are not a fair sample")
    base_ad, ad_ad = _adapters_of(base), _adapters_of(adapter)
    if base_ad:
        why.append("the base run used adapters")
    if len(ad_ad) != 1:
        why.append(f"the adapter run must use exactly one adapter (it used {len(ad_ad)})")
    elif not math.isfinite(ad_ad[0][1]) or ad_ad[0][1] == 0:
        why.append("the adapter run's strength is 0, so the adapter had no effect")
    p = pairs if pairs is not None else pair_tasks(base, adapter)
    if p["counts"]["unpaired"]:
        why.append(f"{p['counts']['unpaired']} tries are missing or unscored (error, stopped, pending) in one of the runs")
    if not p["paired"]:
        why.append("no try is scored in both runs")
    return why


def arm_summary(run: dict) -> dict:
    """One run's scoreboard in the shape the taskscores files carry: the totals and `perFamily`."""
    s = run.get("summary") if isinstance(run.get("summary"), dict) else {}
    per_family: dict[str, dict] = {}
    for f in s.get("families") or []:
        if isinstance(f, dict) and f.get("family"):
            score = f.get("score") if isinstance(f.get("score"), dict) else {}
            per_family[str(f["family"])] = {"solved": int(score.get("solved") or 0), "scored": int(score.get("scored") or 0),
                                            "rate": score.get("rate")}
    keep = ("solved", "scored", "rate", "total", "finished", "tasksSolved", "tasksScored", "counts", "medianRounds",
            "medianMs", "outputTokens", "denied")
    return {**{k: s.get(k) for k in keep if k in s}, "perFamily": per_family}


def arm_of(run: dict, label: str) -> dict:
    """What a taskscores file keeps of one run: its identity, how it was run, the scoreboard and every task's result."""
    return {"id": run.get("id"), "label": label, "status": run.get("status"), "stopReason": run.get("stopReason"),
            "modelId": run.get("modelId"), "modelName": run.get("modelName"), "adapters": run.get("adapters") or [],
            "contextLength": run.get("contextLength"), "maxToolRounds": run.get("maxToolRounds"),
            "setId": run.get("setId"), "options": run.get("options") or {}, "items": run.get("items"),
            "summary": arm_summary(run), "tasks": run.get("tasks") or []}


def _solved(task: dict | None) -> bool | None:
    return None if task is None else task.get("status") == "solved"


def pair_tasks(base: dict, adapter: dict) -> dict:
    """Pairs the two runs' results by (task id, attempt). `outcome` per pair: both (solved by both), neither,
    adapter_only, base_only, or unpaired (a try one run lacks, or one that is not scored there: error, stopped,
    pending, running; LLM Suite's isScored decides)."""
    def index(run: dict) -> dict[tuple[str, int], dict]:
        out: dict[tuple[str, int], dict] = {}
        for t in run.get("tasks") or []:
            if isinstance(t, dict):
                attempt = t.get("attempt")
                out[(str(t.get("taskId")), attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else -1)] = t
        return out

    b, a = index(base), index(adapter)
    rows: list[dict] = []
    counts = {"both": 0, "neither": 0, "adapter_only": 0, "base_only": 0, "unpaired": 0}
    for key in sorted(set(b) | set(a), key=lambda k: (k[0], k[1])):
        tb, ta = b.get(key), a.get(key)
        scored_b = tb is not None and tb.get("status") in SCORED
        scored_a = ta is not None and ta.get("status") in SCORED
        sb, sa = bool(scored_b and tb.get("status") == "solved"), bool(scored_a and ta.get("status") == "solved")
        if not (scored_b and scored_a):
            outcome = "unpaired"
        elif sb and sa:
            outcome = "both"
        elif sa:
            outcome = "adapter_only"
        elif sb:
            outcome = "base_only"
        else:
            outcome = "neither"
        counts[outcome] += 1
        rows.append({"taskId": key[0], "attempt": key[1], "family": (tb or ta or {}).get("family"),
                     "base": tb.get("status") if tb else None, "adapter": ta.get("status") if ta else None,
                     "outcome": outcome})
    return {"counts": counts, "paired": len(rows) - counts["unpaired"], "tasks": rows}


def compare(base_run: dict, adapter_run: dict) -> dict:
    """Compares a base run with a base + adapter run of LLM Suite (their GET /v1/re/batches/{id} answers).

    `{comparable, refusal_reason, reasons, base, adapter, pairs}`: when the runs differ in anything but the adapters
    (or one did not finish) `comparable` is False and `reasons` says why; the arms and the pairing are still given so
    they can be shown apart."""
    pairs = pair_tasks(base_run, adapter_run)
    reasons = incomparable_reasons(base_run, adapter_run, pairs)
    return {"comparable": not reasons,
            "refusal_reason": ("The two runs are not comparable: " + "; ".join(reasons) + ".") if reasons else None,
            "reasons": reasons, "base": arm_of(base_run, "Base"), "adapter": arm_of(adapter_run, "Base + adapter"),
            "pairs": pairs}


def models_dir_hint(appdata: str | os.PathLike | None = None) -> str:
    """Where LLM Suite looks for adapter files (its `modelsDir`), for messages; '' when not known."""
    value = read_suite_settings(appdata).get("modelsDir")
    return str(Path(value)) if isinstance(value, str) and value.strip() else ""
